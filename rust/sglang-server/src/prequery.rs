//! Read-only Mooncake object probes. No scheduler admission, KV buffers or collectives.
use pyo3::prelude::*;
use serde::Deserialize;
use std::sync::mpsc::{self, SyncSender};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

const BATCH: usize = 512;
// A short probe costs less in one RPC. Keep the first-object cold check
// for longer prompts and wider sharding to cap wasted work on a miss.
const SHORT_KEYS: usize = 64;
const SHORT_IDS: usize = 4096;
const WAITING: usize = 3;
const MAX_IDS: usize = 1 << 20;
const MAX_KEYS: usize = 1 << 18;

#[derive(Deserialize)]
struct Layout {
    page_size: usize,
    group_pages: usize,
    bigram: bool,
    pools: Vec<Pool>,
}

#[derive(Deserialize)]
struct Pool {
    prefix: String,
    suffix: String,
    // Zero means every object from the sequence head must be present.
    window: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Hit {
    Known(usize),
    Unknown(&'static str),
}

impl Hit {
    pub(crate) fn tokens(self) -> Option<usize> {
        match self {
            Self::Known(n) => Some(n),
            Self::Unknown(_) => None,
        }
    }

    pub(crate) fn status(self) -> &'static str {
        match self {
            Self::Known(_) => "ok",
            Self::Unknown(reason) => reason,
        }
    }
}

struct Job {
    ids: Vec<i64>,
    extra: Option<String>,
    salt: Option<String>,
    deadline: Instant,
    reply: oneshot::Sender<Hit>,
}

// The HTTP task waits for this after releasing its tokenizer worker.
pub(crate) enum Pending {
    Ready(Hit),
    Waiting {
        reply: oneshot::Receiver<Hit>,
        deadline: Instant,
    },
}

impl Pending {
    pub(crate) async fn resolve(self) -> Hit {
        match self {
            Self::Ready(hit) => hit,
            Self::Waiting { reply, deadline } => {
                match tokio::time::timeout_at(deadline.into(), reply).await {
                    Ok(Ok(hit)) => hit,
                    Ok(Err(_)) => Hit::Unknown("unavailable"),
                    Err(_) => Hit::Unknown("timeout"),
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Probe {
    tx: Option<SyncSender<Job>>,
    timeout: Duration,
}

impl Probe {
    pub(crate) fn start((config, callback, ms): (String, Option<Py<PyAny>>, u64)) -> Self {
        let timeout = Duration::from_millis(ms.clamp(1, 1000));
        let tx = callback.and_then(|lookup| {
            let layout: Layout = serde_json::from_str(&config).ok()?;
            if layout.page_size == 0
                || layout.page_size > MAX_IDS
                || !matches!(layout.group_pages, 1 | 2 | 4)
                || layout.pools.is_empty()
                || layout.pools.len() > BATCH
            {
                return None;
            }
            // Bound queued work even when the native store call outlives an HTTP request.
            let (tx, rx) = mpsc::sync_channel::<Job>(WAITING);
            std::thread::Builder::new()
                .name("moon-prequery".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let hit = layout.query(&job, |keys| {
                            Python::attach(|py| {
                                if job.expired() {
                                    return None;
                                }
                                lookup.call1(py, (keys,)).ok()?.extract::<Vec<i32>>(py).ok()
                            })
                        });
                        let _ = job.reply.send(hit);
                    }
                })
                .ok()?;
            Some(tx)
        });
        Self { tx, timeout }
    }

    pub(crate) fn submit(
        &self,
        started: Instant,
        mut ids: Vec<i64>,
        extra: Option<String>,
        salt: Option<String>,
        limit: Option<usize>,
    ) -> Pending {
        let Some(tx) = &self.tx else {
            return Pending::Ready(Hit::Unknown("unavailable"));
        };
        if ids.len() > MAX_IDS {
            return Pending::Ready(Hit::Unknown("limit"));
        }
        // Include upload, lane queueing and tokenization in the optional probe budget.
        let deadline = started + self.timeout;
        if Instant::now() >= deadline {
            return Pending::Ready(Hit::Unknown("timeout"));
        }
        // Reuse the worker's vector after serialization. Never copy IDs for a full queue.
        let n = ids.len().saturating_sub(1).min(limit.unwrap_or(usize::MAX));
        if n == 0 {
            return Pending::Ready(Hit::Known(0));
        }
        ids.truncate(n);
        let (reply, rx) = oneshot::channel();
        let job = Job {
            ids,
            extra,
            salt: salt.filter(|s| !s.is_empty()),
            deadline,
            reply,
        };
        match tx.try_send(job) {
            Ok(()) => Pending::Waiting {
                reply: rx,
                deadline,
            },
            Err(mpsc::TrySendError::Full(_)) => Pending::Ready(Hit::Unknown("busy")),
            Err(mpsc::TrySendError::Disconnected(_)) => Pending::Ready(Hit::Unknown("unavailable")),
        }
    }
}

impl Job {
    fn expired(&self) -> bool {
        self.reply.is_closed() || Instant::now() >= self.deadline
    }
}

// SGLang mem_cache.utils.storage_namespace_seed, including UTF-8 byte lengths.
fn seed(extra: Option<&str>, salt: Option<&str>) -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    if extra.is_none() && salt.is_none() {
        return None;
    }
    let mut h = Sha256::new();
    h.update(b"sglang-cache-namespace-v1");
    for part in [extra, salt] {
        if let Some(s) = part {
            h.update([1]);
            h.update((s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        } else {
            h.update([0]);
        }
    }
    Some(h.finalize().into())
}

impl Layout {
    fn query(&self, job: &Job, mut exists: impl FnMut(Vec<String>) -> Option<Vec<i32>>) -> Hit {
        use sha2::{Digest, Sha256};
        let width = self.page_size * self.group_pages;
        let objects = job.ids.len().saturating_sub(usize::from(self.bigram)) / width;
        let pools = self.pools.len();
        if objects > MAX_KEYS / pools {
            return Hit::Unknown("limit");
        }
        let short = objects * pools <= SHORT_KEYS && job.ids.len() <= SHORT_IDS;
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut digest = seed(job.extra.as_deref(), job.salt.as_deref());
        let mut last_miss = vec![0; pools];
        let mut best = 0;
        let mut keys = Vec::with_capacity(if short {
            (objects * pools).min(BATCH)
        } else {
            pools
        });
        let mut hash_buf = [0u8; 4096];
        let mut hex_buf = [0u8; 64];
        let mut start = 0;
        for object in 0..objects {
            if job.expired() {
                return Hit::Unknown("timeout");
            }
            // Grouped storage uses the final logical page's chained hash.
            for offset in (object * width..(object + 1) * width).step_by(self.page_size) {
                let mut h = Sha256::new();
                if let Some(previous) = digest {
                    h.update(previous);
                }
                let mut filled = 0usize;
                for i in offset..offset + self.page_size {
                    let end = i + usize::from(self.bigram);
                    for &id in &job.ids[i..=end] {
                        let Ok(token) = u32::try_from(id) else {
                            return Hit::Unknown("unsupported");
                        };
                        if filled + 4 > hash_buf.len() {
                            h.update(&hash_buf[..filled]);
                            filled = 0;
                        }
                        hash_buf[filled..filled + 4].copy_from_slice(&token.to_le_bytes());
                        filled += 4;
                    }
                }
                if filled > 0 {
                    h.update(&hash_buf[..filled]);
                }
                digest = Some(h.finalize().into());
            }
            for (idx, &b) in digest.unwrap().iter().enumerate() {
                hex_buf[idx * 2] = HEX[(b >> 4) as usize];
                hex_buf[idx * 2 + 1] = HEX[(b & 0x0f) as usize];
            }
            let hash = std::str::from_utf8(&hex_buf).unwrap();
            for p in &self.pools {
                let mut key = String::with_capacity(p.prefix.len() + 64 + p.suffix.len());
                key.push_str(&p.prefix);
                key.push_str(hash);
                key.push_str(&p.suffix);
                keys.push(key);
            }
            // Quick cold check, then amortize one RPC across many complete objects.
            if (short || object > 0) && object + 1 < objects && keys.len() + pools <= BATCH {
                continue;
            }
            if job.expired() {
                return Hit::Unknown("timeout");
            }
            let expected = keys.len();
            let values = exists(std::mem::take(&mut keys));
            if job.expired() {
                return Hit::Unknown("timeout");
            }
            let Some(values) = values else {
                return Hit::Unknown("error");
            };
            if values.len() != expected || values.iter().any(|&v| v != 0 && v != 1) {
                return Hit::Unknown("error");
            }
            for (i, row) in values.chunks_exact(pools).enumerate() {
                let count = start + i + 1;
                let mut valid = true;
                for (k, (&state, pool)) in row.iter().zip(&self.pools).enumerate() {
                    if state == 0 {
                        if pool.window == 0 {
                            return Hit::Known(best);
                        }
                        last_miss[k] = count;
                    }
                    // Sliding-window pools may become restorable again after a gap.
                    valid &= last_miss[k] <= count.saturating_sub(pool.window);
                }
                if valid {
                    best = count * width;
                }
            }
            start = object + 1;
        }
        Hit::Known(best)
    }
}

/// Let HTTP tests hold a prequery without sleeping or loading the Python SDK.
#[cfg(test)]
pub(crate) fn controlled_probe() -> (Probe, flume::Receiver<oneshot::Sender<Hit>>) {
    let (tx, rx) = mpsc::sync_channel::<Job>(WAITING);
    let (started, arrivals) = flume::unbounded();
    std::thread::spawn(move || {
        for job in rx {
            if started.send(job.reply).is_err() {
                break;
            }
        }
    });
    let probe = Probe {
        tx: Some(tx),
        timeout: Duration::from_secs(10),
    };
    (probe, arrivals)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job() -> (Job, oneshot::Receiver<Hit>) {
        let (reply, receiver) = oneshot::channel();
        (
            Job {
                ids: (1..=8).collect(),
                extra: Some("app".into()),
                salt: Some("盐".into()),
                deadline: Instant::now() + Duration::from_secs(2),
                reply,
            },
            receiver,
        )
    }

    fn layout(windows: &[usize]) -> Layout {
        Layout {
            page_size: 2,
            group_pages: 1,
            bigram: false,
            pools: windows
                .iter()
                .map(|&window| Pool {
                    prefix: "ns_".into(),
                    suffix: "_k".into(),
                    window,
                })
                .collect(),
        }
    }

    #[test]
    fn grouped_namespace_and_bigram_match_sglang_page_chains() {
        // Independently generated with Python hashlib and little-endian u32 words.
        for (bigram, hash) in [
            (
                false,
                "2b96f6e0d7626ed7c70a0681ecc8ecd8a7a0d86450bb669ba0e2ca03ce6b3f87",
            ),
            (
                true,
                "68658d621c49a239b0b36d59b4516c20b1742b99f64b2a488494ecceaea6a798",
            ),
        ] {
            let mut config = layout(&[0]);
            config.bigram = bigram;
            config.group_pages = 2;
            let (mut input, _rx) = job();
            input.ids.truncate(6);
            let hit = config.query(&input, |keys| {
                assert_eq!(keys, [format!("ns_{hash}_k")]);
                Some(vec![1])
            });
            assert_eq!(hit, Hit::Known(4));
        }
    }

    #[test]
    fn intersects_restorable_windows_across_shards() {
        let q = layout(&[0, 2, 1]);
        let (input, _rx) = job();
        let rows = vec![1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0];
        assert_eq!(q.query(&input, |_| Some(rows.clone())), Hit::Known(6));
        let rows = vec![1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        assert_eq!(q.query(&input, |_| Some(rows.clone())), Hit::Known(2));
    }

    #[test]
    fn short_probes_batch_and_long_cold_probes_stop_after_one_object() {
        let q = layout(&[0, 0]);
        let (mut input, rx) = job();
        let mut calls = Vec::new();
        assert_eq!(
            q.query(&input, |keys| {
                calls.push(keys.len());
                Some(vec![1; keys.len()])
            }),
            Hit::Known(8)
        );
        assert_eq!(calls, [8]);
        input.ids.resize(1100, 42);
        calls.clear();
        assert_eq!(
            q.query(&input, |keys| {
                calls.push(keys.len());
                Some(vec![0; keys.len()])
            }),
            Hit::Known(0)
        );
        assert_eq!(calls, [2]);
        calls.clear();
        assert_eq!(
            q.query(&input, |keys| {
                calls.push(keys.len());
                Some(vec![1; keys.len()])
            }),
            Hit::Known(1100)
        );
        assert_eq!(calls, [2, 512, 512, 74]);
        drop(rx);
        assert_eq!(q.query(&input, |_| panic!()), Hit::Unknown("timeout"));
    }

    #[test]
    fn errors_never_become_misses() {
        let q = layout(&[0]);
        let (mut input, _rx) = job();
        for bad in [
            None,
            Some(vec![]),
            Some(vec![1, 0]),
            Some(vec![-1; 4]),
            Some(vec![2; 4]),
        ] {
            assert_eq!(q.query(&input, |_| bad.clone()), Hit::Unknown("error"));
        }
        assert_eq!(q.query(&input, |_| Some(vec![0; 4])), Hit::Known(0));
        input.deadline = Instant::now();
        assert_eq!(q.query(&input, |_| panic!()), Hit::Unknown("timeout"));
    }

    #[tokio::test]
    async fn bounded_when_store_is_stalled_and_caps_logprob() {
        let (tx, rx) = mpsc::sync_channel(1);
        let probe = Probe {
            tx: Some(tx),
            timeout: Duration::from_millis(20),
        };
        let submit = |start, limit| probe.submit(start, vec![1, 2, 3], None, None, limit);
        let first = submit(Instant::now(), None);
        assert_eq!(
            submit(Instant::now(), None).resolve().await,
            Hit::Unknown("busy")
        );
        assert_eq!(first.resolve().await, Hit::Unknown("timeout"));
        let expired = rx.try_recv().unwrap();
        assert_eq!(expired.ids, [1, 2]);
        assert!(expired.expired());
        assert_eq!(
            submit(Instant::now(), Some(0)).resolve().await,
            Hit::Known(0)
        );
        assert_eq!(
            submit(Instant::now() - Duration::from_secs(1), None)
                .resolve()
                .await,
            Hit::Unknown("timeout")
        );
        assert!(rx.try_recv().is_err());
        let next = submit(Instant::now(), Some(1));
        let queued = rx.try_recv().unwrap();
        assert_eq!(queued.ids, [1]);
        drop(next);
        assert!(queued.expired());
        drop(rx);
        assert_eq!(
            submit(Instant::now(), None).resolve().await,
            Hit::Unknown("unavailable")
        );
    }
}
