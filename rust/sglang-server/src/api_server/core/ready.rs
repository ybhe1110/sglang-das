//! Transport-independent control output for optimistic PD.
#[derive(Debug, serde::Serialize)]
pub(crate) struct PrefillReady {
    event: &'static str,
    rid: String,
    bootstrap_room: i64,
    bootstrap_host: Option<String>,
    bootstrap_port: u16,
    disagg_prefill_dp_rank: u32,
    meta_info: ReadyMeta,
}

#[derive(Debug, serde::Serialize)]
struct ReadyMeta {
    id: String,
}

impl PrefillReady {
    pub(crate) fn new(public: &str, room: i64, host: Option<String>, port: u16, rank: u32) -> Self {
        Self {
            event: "READY",
            rid: public.to_owned(),
            bootstrap_room: room,
            bootstrap_host: host,
            bootstrap_port: port,
            disagg_prefill_dp_rank: rank,
            meta_info: ReadyMeta {
                id: public.to_owned(),
            },
        }
    }
}
