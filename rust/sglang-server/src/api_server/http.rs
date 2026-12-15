pub(crate) mod app;
mod diagnostics;
mod dp_state;
mod info;
mod loads;
mod metrics;
mod native_api;
mod observability;
mod openai;
mod pd_ready;
mod request_headers;
mod weights;
pub(crate) mod work;

fn collect_ready<'a>(
    calls: impl IntoIterator<Item = &'a mut crate::api_server::core::CoreCall>,
) -> futures::stream::FuturesUnordered<
    tokio::sync::oneshot::Receiver<crate::api_server::core::PrefillReady>,
> {
    calls
        .into_iter()
        .filter_map(|call| call.take_ready())
        .collect()
}
