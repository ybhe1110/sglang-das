//! OpenAI endpoints served through SGLang's native `/generate`, matching the
//! Python server's OpenAI layer (`python/sglang/srt/entrypoints/openai/`).
//!
//! A host lowers the OpenAI body into a `/generate` body, sends it, and feeds
//! the engine's response back to the returned responder. Requests whose
//! behavior is not reproduced here come back as [`Unsupported`], and the host
//! sends them to the engine's own OpenAI route.

mod chat;
mod completions;
mod kimi_k3_tag;
mod pieces;
mod request;
mod tool_meta;
mod wire;

use serde::Deserialize;

pub use chat::{
    ChatModel, ChatReplySpec, ChatResponder, ReasoningToggle, lower_chat, lower_chat_value,
};
pub use completions::{CompletionResponder, lower_completion};
pub use pieces::TokenPieces;
pub use tool_meta::{
    compact_tool_definitions, compact_tool_definitions_for_parser, compact_tool_parameters,
    strip_schema_prose,
};
pub use wire::Reply;

/// Resolve a response format for hosts whose typed fallback omits SGLang's
/// completion extensions. Shares validation and schema serialization with the
/// processor path; unsupported formats are never silently discarded.
pub fn response_format_schema(
    format: &serde_json::Value,
    renderer_handles_response_format: bool,
) -> Result<Option<String>, Unsupported> {
    let format: Option<request::ResponseFormat> =
        serde_json::from_value(format.clone()).map_err(|_| Unsupported("invalid_request"))?;
    request::format_json_schema(format.as_ref(), renderer_handles_response_format)
}

/// Builds the OpenAI response of a lowered request from the engine's `/generate` output.
pub enum Responder {
    Completion(Box<CompletionResponder>),
    Chat(Box<ChatResponder>),
}

impl Responder {
    /// The buffered `/generate` response; `None` passes the engine's reply through.
    pub fn unary(self, body: &[u8]) -> Option<Reply> {
        match self {
            Self::Completion(responder) => responder.unary(body),
            Self::Chat(responder) => responder.unary(body),
        }
    }

    /// One `/generate` SSE `data:` payload. `Err` replaces the whole stream,
    /// before anything was sent.
    pub fn stream_data(&mut self, data: &[u8]) -> Result<Vec<String>, Reply> {
        match self {
            Self::Completion(responder) => responder.stream_data(data),
            Self::Chat(responder) => responder.stream_data(data),
        }
    }

    /// Whether the OpenAI stream has ended, so the rest of `/generate` can be dropped.
    pub fn done(&self) -> bool {
        match self {
            Self::Completion(responder) => responder.done(),
            Self::Chat(responder) => responder.done(),
        }
    }

    /// A `/generate` response with an error status.
    pub fn rejected(body: &[u8]) -> Option<Reply> {
        wire::engine_error_reply(body)
    }
}

/// Engine server args that change its OpenAI layer, as `/server_info` reports them.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct OpenAiSettings {
    pub allow_auto_truncate: bool,
    /// The embedding server resolves Chat caps after tokenization. This is a
    /// local adapter policy, never a client or server-info override.
    #[serde(skip)]
    pub defer_chat_output_limit: bool,
    pub completion_template: Option<String>,
    /// `--context-length`; the model's own when unset.
    pub context_length: Option<u64>,
    pub default_chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    pub enable_cache_report: bool,
    /// Fallback for native generation frames without per-request weight metadata.
    pub weight_version: Option<String>,
    pub incremental_streaming_output: bool,
    pub reasoning_parser: Option<String>,
    pub return_input_ids: bool,
    pub return_output_ids: bool,
    pub sampling_defaults: Option<String>,
    pub stream_response_default_include_usage: bool,
    pub tokenizer_metrics_custom_labels_header: Option<String>,
    pub tokenizer_metrics_allowed_custom_labels: Option<Vec<String>>,
    pub tool_call_parser: Option<String>,
}

/// The request headers Python's OpenAI layer reads.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenAiHeaders<'a> {
    pub routing_key: Option<&'a str>,
    /// The value of `settings.tokenizer_metrics_custom_labels_header`.
    pub custom_labels: Option<&'a str>,
    /// `x-sglext-return-input-ids` or `x-sglext-return-output-ids` is `1`.
    pub sglext_ids: bool,
}

/// The tokenizer queries Python's OpenAI layer makes.
pub trait OpenAiTokenizer: Send + Sync {
    /// `tokenizer.decode(ids, skip_special_tokens=True)`.
    fn decode(&self, ids: &[u32]) -> Option<String>;
    /// The bytes of `tokenizer.convert_ids_to_tokens(id)` for a byte-level
    /// BPE tokenizer, else `None`.
    fn byte_level_bytes(&self, id: u32) -> Option<Vec<u8>>;
}

/// Why a request is left to the engine's own OpenAI route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsupported(pub &'static str);

/// A host may change adapters only for a capability gap, never for malformed
/// input or a failed dependency. Keep `Unsupported` for existing router hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringFailure {
    InvalidRequest,
    UnsupportedFeature,
    PreparationFailed,
}

impl Unsupported {
    pub fn failure(self) -> LoweringFailure {
        match self.0 {
            "invalid_request" | "unparsed_request" => LoweringFailure::InvalidRequest,
            "render" | "echo_decode" | "no_tokenizer" => LoweringFailure::PreparationFailed,
            _ => LoweringFailure::UnsupportedFeature,
        }
    }
}
