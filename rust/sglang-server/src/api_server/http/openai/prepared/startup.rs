//! Resolve preprocessing once per listener, before the listener can advertise itself.
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use super::super::{ChatFormatter, load_chat_support};
use super::{
    PreparedConfig, PreparedSettings, ServerArgs, Value, hex_digest, json, semantic_digest,
};
use crate::tokenizer_manager::tokenizer;
use sglang_processor::openai::TokenPieces;

/// File identities only detect replacement during startup. None of these local
/// paths, inode numbers or timestamps contribute to the published fingerprint.
#[derive(PartialEq)]
struct Source {
    path: PathBuf,
    inode: u64,
    len: u64,
    modified: std::time::SystemTime,
}

impl Source {
    /// Inspect a possible input. Return None only for an absent directory entry.
    /// Broken links, directories and permission failures are configuration errors.
    fn inspect(path: PathBuf) -> Result<Option<Self>, String> {
        match path.symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("checking {}: {e}", path.display())),
            Ok(_) => {}
        }
        let meta = path
            .metadata()
            .map_err(|e| format!("checking {}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("expected a regular file at {}", path.display()));
        }
        Ok(Some(Self {
            path,
            inode: meta.ino(),
            len: meta.len(),
            modified: meta.modified().map_err(|e| e.to_string())?,
        }))
    }

    /// Read a selected input as bytes, reporting file errors without its content.
    fn read(&self) -> Result<Vec<u8>, String> {
        fs::read(&self.path).map_err(|e| format!("reading {}: {e}", self.path.display()))
    }

    /// Parse the selected metadata object or return an error without printing model data.
    fn json(&self) -> Result<Value, String> {
        let data: Value = serde_json::from_slice(&self.read()?)
            .map_err(|_| format!("invalid JSON in {}", self.path.display()))?;
        if !data.is_object() {
            return Err(format!("expected a JSON object in {}", self.path.display()));
        }
        Ok(data)
    }
}

/// Resolve both tokenizer handles through their actual production resolvers.
/// The no-specials handle may use a separate tiktoken vocabulary.
#[derive(PartialEq)]
struct Sources {
    tokenizer: Source,
    alternate: Option<Source>,
    tokenizer_config: Option<Source>,
    special_tokens: Option<Source>,
    added_tokens: Option<Source>,
    model_config: Option<Source>,
    encoder: Option<Source>,
    bpe_config: Option<Source>,
}

impl Sources {
    /// Resolve the server arguments to required and optional files, retaining
    /// their startup metadata so inconsistent snapshots can be rejected.
    fn capture(args: &ServerArgs) -> Result<Self, String> {
        let path = &args.tokenizer_path;
        let revision = args.revision.as_deref();
        let file = tokenizer::resolve_model_file(path, revision, "tokenizer.json")
            .ok_or("prepared chat requires tokenizer.json")?;
        let tokenizer = Source::inspect(file.into())?.ok_or("missing tokenizer.json")?;
        let sibling = |name: &str| Source::inspect(tokenizer.path.with_file_name(name));
        let second = sglang_processor::resolve_tokenizer_file(path, revision)
            .ok_or("missing tokenizer for encoding without special tokens")?;
        let alternate = if Path::new(&second) != tokenizer.path {
            Some(Source::inspect(second.into())?.ok_or("missing alternate tokenizer")?)
        } else {
            None
        };
        let model = if args.model_path.is_empty() {
            path
        } else {
            &args.model_path
        };
        let model_file = |name: &str| {
            let root = Path::new(model);
            let file = if root.is_dir() {
                root.join(name)
            } else if root.is_file() {
                root.with_file_name(name)
            } else if let Some(file) = sglang_processor::resolve_model_file(model, revision, name) {
                file.into()
            } else {
                return Ok(None);
            };
            Source::inspect(file)
        };
        let model_config = model_file("config.json")?;
        let deepseek = args.chat_template.is_none()
            && args
                .model_config
                .model_type
                .as_deref()
                .is_some_and(|t| t.starts_with("deepseek_v4"));
        if deepseek && model_config.is_none() {
            return Err("DeepSeek prepared chat requires the model config.json".into());
        }
        Ok(Self {
            tokenizer_config: sibling("tokenizer_config.json")?,
            special_tokens: sibling("special_tokens_map.json")?,
            added_tokens: sibling("added_tokens.json")?,
            bpe_config: if alternate.is_some() {
                sibling("config.json")?
            } else {
                None
            },
            encoder: if deepseek {
                model_file("encoding/encoding_dsv4.py")?
            } else {
                None
            },
            tokenizer,
            alternate,
            model_config,
        })
    }

    /// Select token declarations from metadata. Skip paths, length buckets
    /// and inactive template sources. Return None for a missing optional file.
    fn tokens(file: Option<&Source>) -> Result<Option<Value>, String> {
        let Some(file) = file else { return Ok(None) };
        let mut value = file.json()?;
        value.as_object_mut().unwrap().retain(|key, _| {
            key.ends_with("_token")
                || key.ends_with("_token_id")
                || key.ends_with("_token_ids")
                || matches!(
                    key.as_str(),
                    "added_tokens_decoder"
                        | "special_tokens_map"
                        | "additional_special_tokens"
                        | "extra_special_tokens"
                        | "special_tokens"
                        | "added_tokens"
                )
        });
        Ok((value != json!({})).then_some(value))
    }

    /// Combine the same tokenizer JSON used by the codec with the resolved
    /// formatter and special-token declarations, returning path-free inputs.
    fn inputs(&self, tokenizer: Value, renderer: Value) -> Result<Value, String> {
        let alternate = self
            .alternate
            .as_ref()
            .map(|file| file.read().map(|data| hex_digest(&data)))
            .transpose()?;
        let bpe = self.bpe_config.as_ref().map(Source::json).transpose()?;
        Ok(json!({
            "tokenizer": semantic_digest(tokenizer),
            "tiktoken": alternate,
            "bpe_model_type": bpe.as_ref().and_then(|v| v.get("model_type")),
            "tokenizer_tokens": Self::tokens(self.tokenizer_config.as_ref())?,
            "special_tokens": self.special_tokens.as_ref().map(Source::json).transpose()?,
            "added_tokens": self.added_tokens.as_ref().map(Source::json).transpose()?,
            "model_tokens": Self::tokens(self.model_config.as_ref())?,
            "formatter": renderer,
        }))
    }
}

/// An enabled listener between the beginning and end of tokenizer construction.
/// Disabled listeners skip all additional checks and file reads.
pub(crate) struct PreparedStartup {
    settings: PreparedSettings,
    sources: Sources,
}

impl PreparedStartup {
    /// Enable the protocol from the boolean switch and begin tracking inputs.
    /// The deployment path has no JSON config or secret file to read.
    pub(crate) fn load(args: &ServerArgs) -> Result<Option<Self>, String> {
        if !crate::utils::environ::env_bool("SGLANG_ENABLE_RUST_PREPARED_CHAT", false) {
            return Ok(None);
        }
        if crate::utils::environ::env_bool("SGLANG_ENABLE_RUST_PREPARED_CHAT_V1", false) {
            tracing::warn!(
                "Prepared Chat v1 compatibility mode is enabled; migrate clients to the v2 MIME"
            );
        }
        Self::begin_builtin(args).map(Some)
    }

    /// Start with the built-in slim profile. No deployment file is read.
    pub(super) fn begin_builtin(args: &ServerArgs) -> Result<Self, String> {
        // The empty object selects all serde defaults and exists only as an
        // in-memory marker for the built-in profile. No file is read.
        let settings = PreparedSettings::parse(b"{}", args).map_err(str::to_owned)?;
        Ok(Self {
            settings,
            sources: Sources::capture(args)?,
        })
    }

    /// Validate mounted settings and snapshot the selected tokenizer files
    /// before loading the codecs. Return an error on invalid inputs.
    pub(super) fn begin(bytes: &[u8], args: &ServerArgs) -> Result<Self, String> {
        Ok(Self {
            settings: PreparedSettings::parse(bytes, args)?,
            sources: Sources::capture(args)?,
        })
    }

    /// Finish loading the server's chat inputs once both tokenizer handles exist.
    /// Return the cached identities, exact formatter and token pieces for the HTTP app.
    pub(crate) fn finish(
        self,
        args: &ServerArgs,
    ) -> Result<(PreparedConfig, ChatFormatter, TokenPieces), String> {
        let tokenizer = self.sources.tokenizer.json()?;
        let pieces = TokenPieces::from_tokenizer_json(&tokenizer);
        if let Some(encoder) = &self.sources.encoder {
            // The V4 profile selector otherwise silently defaults on an I/O error.
            fs::read_to_string(&encoder.path).map_err(|e| format!("reading V4 encoder: {e}"))?;
        }
        let (formatter, renderer) =
            load_chat_support(args, true)?.ok_or("prepared chat requires a chat formatter")?;
        let inputs = self.sources.inputs(tokenizer, renderer)?;
        if Sources::capture(args)? != self.sources {
            return Err("preprocessing files changed while loading prepared chat".into());
        }
        Ok((self.settings.resolve(args, inputs), formatter, pieces))
    }
}
