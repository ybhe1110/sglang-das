//! Startup and cross-listener tests with local files and the real tokenizer loaders.
use super::*;
use crate::api_server::http::work::{Dsv41Encoder, DynamoCodec};
use crate::message::config::DisaggregationMode;
use crate::tokenizer_manager::tokenizer;
use std::{fs, path::PathBuf};

struct Model {
    dir: PathBuf,
    args: ServerArgs,
    config: Value,
}

impl Model {
    /// Create a tiny WordLevel checkpoint and unsigned configuration inputs in a
    /// fresh directory. No arguments. Return the directory owner and launch settings.
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("sglang-prepared-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let path = dir.to_str().unwrap().to_owned();
        let model = Self {
            args: ServerArgs {
                model_path: path.clone(),
                tokenizer_path: path,
                served_model_name: "model".into(),
                chat_template: Some(dir.join("actual.jinja").to_str().unwrap().into()),
                ..Default::default()
            },
            dir,
            config: json!({"profile":"text"}),
        };
        model.write(
            "tokenizer.json",
            r#"{"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1},"unk_token":"[UNK]"}}"#,
        );
        model.write(
            "tokenizer_config.json",
            r#"{"bos_token":"<s>","chat_template":"shadowed"}"#,
        );
        model.write("actual.jinja", "hello");
        model
    }

    /// Write the supplied text to the named file in this test checkpoint.
    /// Returns nothing and fails the test on I/O errors.
    fn write(&self, name: &str, contents: &str) {
        fs::write(self.dir.join(name), contents).unwrap();
    }

    /// Begin startup from the fixture's serialized configuration. Return a
    /// snapshot or the same validation error as a mounted config.
    fn begin(&self) -> Result<PreparedStartup, String> {
        PreparedStartup::begin(&serde_json::to_vec(&self.config).unwrap(), &self.args)
    }

    /// Resolve this checkpoint and return its cached v1 and v2 fingerprints.
    fn identities(&self) -> Result<(String, String), String> {
        let (cfg, _, _) = self.begin()?.finish(&self.args)?;
        Ok((cfg.fingerprint, cfg.v2_fingerprint))
    }

    /// Load both tokenizer modes and the actual renderer, using a mock Core.
    /// Return a ready listener whose requests no longer require checkpoint files.
    fn listener(&self) -> Arc<AppState> {
        let startup = self.begin().unwrap();
        let path = Some(self.args.tokenizer_path.as_str());
        let with = tokenizer::load_tokenizer(path, None, false)
            .unwrap()
            .unwrap();
        let without = sglang_processor::load_tokenizer(path, None, false).unwrap();
        let (config, formatter, pieces) = startup.finish(&self.args).unwrap();
        let (mut state, _) = fixture_with_args(self.args.clone());
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.workers.prepared = Some(config);
        inner.codec = Some(Arc::new(DynamoCodec::new(
            Dsv41Encoder::load(&self.args).unwrap(),
            with,
            without,
            Some(pieces),
        )));
        inner.chat_formatter = Some(formatter);
        state
    }
}

impl Drop for Model {
    /// Remove only this fixture's files at scope exit. No return value.
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// The slim deployment path derives its settings from code and does not need
/// a mounted configuration file. Keep the defaults explicit so a future change does
/// not accidentally reintroduce a file or credential dependency.
#[test]
fn builtin_prepared_startup_has_stable_defaults_without_config_file() {
    let model = Model::new();
    let startup = PreparedStartup::begin_builtin(&model.args).unwrap();
    let (config, _, _) = startup.finish(&model.args).unwrap();
    assert_eq!(config.profile, "default");
    assert!(config.bearer_token.is_none());
    assert_eq!(config.short_prompt_workers, 0);
}

/// Compare equivalent P/D checkpoints without external inputs. Assert independence
/// from paths, role, rank, context, shadowed sources, order and old operator values.
#[test]
fn same_inputs_share_identity_across_mounts_and_buckets() {
    let mut p = Model::new();
    let mut d = Model::new();
    // The public name can coincide with the source on just one node.
    p.args.served_model_name = p.args.model_path.clone();
    d.args.served_model_name = p.args.served_model_name.clone();
    p.args.disaggregation_mode = DisaggregationMode::Prefill;
    d.args.disaggregation_mode = DisaggregationMode::Decode;
    d.args.deployment_info.dp_rank = Some(3);
    d.args.model_config.context_len *= 2;
    d.args.num_reserved_tokens = 17;
    d.write(
        "config.json",
        r#"{"num_reserved_tokens":17,"max_position_embeddings":32768}"#,
    );
    d.args.tokenizer_path = d.dir.join("tokenizer.json").to_str().unwrap().into();
    d.write(
        "tokenizer.json",
        r#"{"model":{"unk_token":"[UNK]","vocab":{"hello":1,"[UNK]":0},"type":"WordLevel"}}"#,
    );
    d.write("tokenizer_config.json", r#"{"chat_template":"ignored","model_max_length":123,"name_or_path":"/other","bos_token":"<s>"}"#);
    d.config["preprocess_fingerprint"] = json!("aa".repeat(32));
    d.config["bearer_token"] = json!(KEY);
    let original = p.identities().unwrap();
    assert_eq!(original, d.identities().unwrap());
    d.config["preprocess_fingerprint"] = json!("bb".repeat(32));
    assert_eq!(original, d.identities().unwrap());
    d.args.served_model_name = "another-service".into();
    assert_ne!(original, d.identities().unwrap());
    d.args.served_model_name = p.args.served_model_name.clone();
    // Legacy key_id and artifact_key are accepted and ignored.
    d.config["key_id"] = json!("rotated");
    d.config["artifact_key"] = json!(LEGACY_SIGNING_KEY);
    assert_eq!(original, d.identities().unwrap());
}

/// Use local checkpoint mutations to assert both cached fingerprints change
/// when tokenizer, special token, renderer or model-token inputs change.
#[test]
fn changed_materials_cannot_be_overridden_by_an_old_digest() {
    for (name, content) in [
        ("actual.jinja", "changed"),
        (
            "tokenizer.json",
            r#"{"model":{"type":"WordLevel","vocab":{"[UNK]":0,"other":1},"unk_token":"[UNK]"}}"#,
        ),
        ("tokenizer_config.json", r#"{"bos_token":"other"}"#),
        ("special_tokens_map.json", r#"{"pad_token":"<pad>"}"#),
        ("added_tokens.json", r#"{"<extra>":42}"#),
        ("config.json", r#"{"eos_token_id":7}"#),
    ] {
        let mut model = Model::new();
        model.config["preprocess_fingerprint"] = json!("ff".repeat(32));
        let before = model.identities().unwrap();
        model.write(name, content);
        let after = model.identities().unwrap();
        assert_ne!(before.0, after.0, "{name}");
        assert_ne!(before.1, after.1, "{name}");
    }
}

/// Check missing, broken and replaced sources with no external inputs.
/// Each case must stop startup even with an old hand-supplied digest.
#[test]
fn invalid_and_replaced_materials_are_rejected() {
    let mut model = Model::new();
    model.config["preprocess_fingerprint"] = json!("ff".repeat(32));
    let pending = model.begin().unwrap();
    model.write("special_tokens_map.json", "{}");
    assert!(pending.finish(&model.args).is_err());
    model.write("special_tokens_map.json", "{");
    assert!(model.identities().is_err());
    fs::remove_file(model.dir.join("special_tokens_map.json")).unwrap();
    std::os::unix::fs::symlink("missing", model.dir.join("added_tokens.json")).unwrap();
    assert!(model.identities().is_err());
    fs::remove_file(model.dir.join("added_tokens.json")).unwrap();
    model.write("tokenizer.json", "corrupt");
    assert!(model.identities().is_err());
    fs::remove_file(model.dir.join("tokenizer.json")).unwrap();
    assert!(model.begin().is_err());
}

/// Use real codecs in two independently initialized listeners. Assert discovery,
/// preparation and restore agree after files disappear, while a changed template
/// is rejected before execution. No external inputs or GPU are needed.
#[tokio::test]
async fn cached_identities_are_used_for_discovery_signing_and_admission() {
    let mut source = Model::new().listener();
    Arc::get_mut(&mut source)
        .unwrap()
        .workers
        .prepared
        .as_mut()
        .unwrap()
        .allow_v1 = false;
    let peer = Model::new().listener();
    let changed = Model::new();
    changed.write("actual.jinja", "other");
    let other = changed.listener();
    let cfg = source.workers.prepared.as_ref().unwrap();
    let discovery = cfg.discovery(&source.server_args);
    let caps = Request::get("/internal/v1/chat/capabilities")
        .body(Body::empty())
        .unwrap();
    let response = oneshot(routes().with_state(source.clone()), caps).await;
    let info = body_json(response).await;
    assert_eq!(info["fingerprint"], cfg.v2_fingerprint);
    assert_eq!(info["prepared_v2"]["fingerprint"], discovery["fingerprint"]);
    let plan = v2::build(&source, &chat(false), &HeaderMap::new(), 100).unwrap();
    let execute = |state: &AppState| {
        let exec = parse_execution_mode(state, r#"{"rid":"test"}"#, true).unwrap();
        v2::restore(state, &plan, exec, 101)
    };
    assert_eq!(execute(&peer).unwrap().0.input_ids.unwrap(), vec![1]);
    assert_eq!(
        execute(&other).err().unwrap().status(),
        StatusCode::CONFLICT
    );
    let wire = make_artifact(&source, &chat(false), 100).unwrap();
    assert!(decode_artifact(peer.workers.prepared.as_ref().unwrap(), &wire, 101).is_ok());
    assert_eq!(
        decode_artifact(other.workers.prepared.as_ref().unwrap(), &wire, 101)
            .err()
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
}
