//! Keep PD control events outside token, tool and reasoning parsers.
use crate::api_server::core::PrefillReady;
use futures::{Stream, StreamExt, stream::FuturesUnordered};
use tokio::sync::oneshot;

/// Bias notifications over output if both are ready. Never wait for a
/// notification on errors, normal completion or a non-optimistic engine.
/// The typed Chat path can eagerly produce a synthetic assistant-role frame;
/// delay just that frame until READY or actual generation/error output.
pub(super) fn merge<S, F>(
    mut ready: FuturesUnordered<oneshot::Receiver<PrefillReady>>,
    stream: S,
    defer_role: bool,
    encode: F,
) -> impl Stream<Item = S::Item>
where
    S: Stream,
    F: Fn(String) -> S::Item,
{
    async_stream::stream! {
        futures::pin_mut!(stream);
        let mut hold = defer_role && ready.len() == 1;
        let mut role = None;
        while !ready.is_empty() {
            tokio::select! {
                biased;
                notice = ready.next(), if !ready.is_empty() => {
                    if let Some(Ok(frame)) = notice {
                        yield encode(serde_json::to_string(&frame).expect("serializable READY fields"));
                    }
                    hold = false;
                    if let Some(first) = role.take() { yield first; }
                }
                item = stream.next() => {
                    if let Some(first) = role.take() { yield first; }
                    let Some(item) = item else { return; };
                    if hold {
                        hold = false;
                        role = Some(item);
                    } else {
                        yield item;
                    }
                }
            }
        }
        // No per-token control-channel polling after READY, or on D.
        while let Some(item) = stream.next().await {
            yield item;
        }
    }
}

pub(super) fn sse(data: String) -> Result<axum::response::sse::Event, std::convert::Infallible> {
    Ok(axum::response::sse::Event::default()
        .event("READY")
        .data(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::{IntoResponse, Sse};
    use futures::stream;
    use std::time::Duration;

    fn notice() -> PrefillReady {
        PrefillReady::new(
            "pd-wire-chat-99dfba8203",
            1834135000467572237,
            Some("26.5.37.102".into()),
            8998,
            2,
        )
    }

    #[tokio::test]
    async fn pd_ready_wire_is_exact_and_does_not_close_sse() {
        let (tx, rx) = oneshot::channel();
        let ready = [rx].into_iter().collect();
        tx.send(notice()).unwrap();
        let normal = stream::iter([Ok(axum::response::sse::Event::default().data("[DONE]"))]);
        let reply = Sse::new(merge(ready, normal, false, sse)).into_response();
        let body = axum::body::to_bytes(reply.into_body(), 4096).await.unwrap();
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            concat!(
                "event: READY\ndata: ",
                r#"{"event":"READY","rid":"pd-wire-chat-99dfba8203","bootstrap_room":1834135000467572237,"bootstrap_host":"26.5.37.102","bootstrap_port":8998,"disagg_prefill_dp_rank":2,"meta_info":{"id":"pd-wire-chat-99dfba8203"}}"#,
                "\n\ndata: [DONE]\n\n"
            )
        );
    }

    #[tokio::test]
    async fn pd_ready_wakes_a_parked_chat_without_a_token() {
        let (tx, rx) = oneshot::channel();
        let raw = stream::once(async { "role".to_owned() }).chain(stream::pending());
        let events = merge([rx].into_iter().collect(), raw, true, |data| data);
        futures::pin_mut!(events);
        assert!(futures::poll!(events.next()).is_pending());
        tx.send(notice()).unwrap();
        let first = tokio::time::timeout(Duration::from_secs(1), events.next())
            .await
            .unwrap()
            .unwrap();
        assert!(first.starts_with(r#"{"event":"READY""#));
        assert_eq!(events.next().await.unwrap(), "role");
    }

    #[tokio::test]
    async fn pd_ready_does_not_mask_a_terminal_error_or_leak_on_drop() {
        let (tx, rx) = oneshot::channel();
        let raw = stream::iter(["error".to_owned()]);
        let events = merge([rx].into_iter().collect(), raw, false, |data| data);
        let output = tokio::time::timeout(Duration::from_secs(1), events.collect::<Vec<_>>())
            .await
            .unwrap();
        assert_eq!(output, ["error"]);
        assert!(tx.send(notice()).is_err());
    }
}
