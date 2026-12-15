//! Thread-group machinery: CPU-core partitioning and the pinned-thread
//! spawners (for [`Runnable`] stages) used by `runtime::start`.
//!
//! Adding a new thread group (encoder, weight loader, KV-cache offloader, …) is
//! three small steps and no spawn boilerplate:
//!   1. a struct implementing [`Runnable`];
//!   2. a core set for it (a field on [`CorePlan`] + a slice in [`plan_cores`]);
//!   3. one [`spawn_pool`] (N pinned workers) or [`spawn_stage`] (singleton) call.

use std::thread::JoinHandle;
use std::time::Duration;

use core_affinity::CoreId;

use super::runtime::Runnable;
use crate::message::config::RuntimeConfig;

/// Cores reserved for the two TokenizerManager router threads (`to-scheduler`,
/// `from-scheduler`) — light, latency-sensitive channel routers, so one core each.
///
/// TODO(tm-scaling): both TM threads are single-consumer serialization points,
/// each with its own ceiling. `to-scheduler` runs validate + `normalize_sampling_params`
/// for *every* request before fanning out to the (pooled) tokenizer workers, so a
/// high request-arrival / short-request workload is bounded by that one thread's
/// per-request cost (kept O(fields), see `sampling::normalize_sampling_params`).
/// Sharding to-scheduler by rid — like the tokenizer/detok pools — lifts that ceiling.
const TM_CORES: usize = 2;

/// Partition cores for the I/O-bound API pool, CPU-bound chat preparation,
/// tokenizer and detokenizer pools, and the two TM router
/// threads. Shares the assigned frontend cores if exclusive pinning is not
/// possible; never expands back onto the scheduler's reserved cores.
pub(super) struct CorePlan {
    pub(super) api: Vec<CoreId>,
    pub(super) prepare: Vec<CoreId>,
    pub(super) prompt: Vec<CoreId>,
    pub(super) tok: Vec<CoreId>,
    pub(super) detok: Vec<CoreId>,
    pub(super) tm: Vec<CoreId>,
    pub(super) utility: Vec<CoreId>,
}

pub(super) fn plan_cores(cfg: &RuntimeConfig, prepared: bool) -> Option<CorePlan> {
    // `cores` carries the pinning decision: `None`/empty → run unpinned. The
    // caller (Python `_partition_cores`) passes this rank's NUMA-local cores
    // minus the scheduler's reserved launch cores.
    let cores: Vec<CoreId> = match &cfg.rust_server_args.cores {
        Some(ids) if !ids.is_empty() => ids.iter().map(|&id| CoreId { id }).collect(),
        _ => return None,
    };
    let prompt_workers = if prepared {
        cfg.server_args.prompt_prepare_workers()
    } else {
        0
    };
    if cores.len()
        < cfg.rust_server_args.http_api_worker_num
            + cfg.server_args.chat_prepare_workers()
            + prompt_workers
            + cfg.server_args.tokenizer_workers()
            + cfg.server_args.detokenizer_worker_num
    {
        tracing::warn!(
            available = cores.len(),
            "frontend CPU budget below worker demand; sharing assigned cores"
        );
        let api = vec![cores[0]];
        let hot = if cores.len() > 1 {
            cores[1..].to_vec()
        } else {
            cores.clone()
        };
        return Some(CorePlan {
            api: api.clone(),
            tm: api,
            prepare: hot.clone(),
            prompt: if prepared { hot.clone() } else { vec![] },
            tok: hot.clone(),
            detok: hot.clone(),
            utility: hot,
        });
    }
    let mut it = cores.into_iter();
    let api: Vec<CoreId> = it
        .by_ref()
        .take(cfg.rust_server_args.http_api_worker_num)
        .collect();
    let prepare: Vec<CoreId> = it
        .by_ref()
        .take(cfg.server_args.chat_prepare_workers())
        .collect();
    let prompt = it.by_ref().take(prompt_workers).collect();
    let tok: Vec<CoreId> = it
        .by_ref()
        .take(cfg.server_args.tokenizer_workers())
        .collect();
    let detok = it
        .by_ref()
        .take(cfg.server_args.detokenizer_worker_num)
        .collect();
    // The two TM router threads get up to `TM_CORES` leftover cores; when none
    // are spare they fall back to the API set so they never float onto the
    // CPU-bound tokenizer/detok cores.
    let mut tm: Vec<CoreId> = it.by_ref().take(TM_CORES).collect();
    if tm.is_empty() {
        tm = api.clone();
    }
    let mut utility: Vec<_> = it.collect();
    if utility.is_empty() {
        utility = tok.clone();
    }
    Some(CorePlan {
        utility,
        api,
        prepare,
        prompt,
        tok,
        detok,
        tm,
    })
}

/// Pin the calling thread to `core` if one was assigned (no-op otherwise).
fn pin_current(core: Option<CoreId>) {
    if let Some(c) = core {
        core_affinity::set_for_current(c);
    }
}

/// Pick the pinned core for worker `i` from an optional pool core set.
pub(super) fn pool_core(cores: &Option<Vec<CoreId>>, i: usize) -> Option<CoreId> {
    cores
        .as_ref()
        .filter(|c| !c.is_empty())
        .map(|c| c[i % c.len()])
}

/// Spawn a single [`Runnable`] stage on a named thread, optionally pinned.
/// Used by [`spawn_pool`]; every group goes through the pool spawner now.
fn spawn_stage(
    name: &str,
    core: Option<CoreId>,
    stage: impl Runnable,
    threads: &mut Vec<JoinHandle<()>>,
) {
    let handle = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            pin_current(core);
            stage.run();
        })
        .expect("spawn stage");
    threads.push(handle);
}

/// Spawn a pool of `count` [`Runnable`] workers, each pinned to `cores[i]` (when
/// available) and named `{name}-{i}`. `build(i)` constructs worker `i` — cloning
/// shared handles, or moving a per-worker resource out of a captured iterator.
pub(super) fn spawn_pool<R, F>(
    name: &str,
    cores: Option<Vec<CoreId>>,
    count: usize,
    threads: &mut Vec<JoinHandle<()>>,
    mut build: F,
) where
    R: Runnable,
    F: FnMut(usize) -> R,
{
    for i in 0..count {
        let core = pool_core(&cores, i);
        spawn_stage(&format!("{name}-{i}"), core, build(i), threads);
    }
}

/// Join every handle, giving up after `timeout`.
pub(super) fn join_all_with_timeout(handles: Vec<JoinHandle<()>>, timeout: Duration) -> bool {
    if handles.is_empty() {
        return true;
    }
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        for h in handles {
            let _ = h.join();
        }
        let _ = done_tx.send(());
    });
    done_rx.recv_timeout(timeout).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::ServerArgs;
    use std::sync::Arc;

    #[test]
    fn independent_cpu_pools_are_disjoint_and_fall_back_when_undersized() {
        let mut cfg = RuntimeConfig {
            server_args: Arc::new(ServerArgs {
                tokenizer_worker_num: 1,
                rust_chat_prepare_workers: Some(2),
                rust_tokenizer_workers: Some(4),
                rust_prompt_prepare_workers: Some(3),
                rust_http_workers: Some(2),
                ..Default::default()
            }),
            ..Default::default()
        };
        cfg.rust_server_args.http_api_worker_num = cfg.server_args.http_api_worker_num();
        cfg.rust_server_args.cores = Some((10..26).collect());
        let disabled = plan_cores(&cfg, false).unwrap();
        assert!(disabled.prompt.is_empty());
        let plan = plan_cores(&cfg, true).unwrap();
        assert_eq!(plan.api.len(), 2);
        assert_eq!(plan.prompt.len(), 3);
        assert_eq!(plan.prepare.len(), 2);
        assert_eq!(plan.tok.len(), 4);
        let mut seen = std::collections::HashSet::new();
        for pool in [
            &plan.api,
            &plan.prepare,
            &plan.prompt,
            &plan.tok,
            &plan.detok,
            &plan.tm,
            &plan.utility,
        ] {
            for core in pool {
                assert!(seen.insert(core.id), "overlapping CPU pools");
            }
        }
        cfg.rust_server_args.cores = Some((0..10).collect());
        let plan = plan_cores(&cfg, true).unwrap();
        assert_eq!(plan.prompt, plan.prepare);
        for pool in [
            &plan.api,
            &plan.prepare,
            &plan.prompt,
            &plan.tok,
            &plan.detok,
            &plan.tm,
            &plan.utility,
        ] {
            for core in pool {
                assert!(core.id < 10);
            }
        }
        assert!(!plan.prepare.iter().any(|c| c.id == plan.api[0].id));
        cfg.rust_server_args.cores = Some(vec![41, 43]);
        let plan = plan_cores(&cfg, true).unwrap();
        assert_eq!(pool_core(&Some(plan.tok), 17).unwrap().id, 43);
        cfg.rust_server_args.cores = None;
        assert!(plan_cores(&cfg, true).is_none());
    }
}
