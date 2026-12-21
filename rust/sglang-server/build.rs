//! Stamp local preprocessing code as well as locked renderer/tokenizer dependencies.
//! A checkout path, compiler timestamp or Git revision would split identical builds.
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

/// Collect Rust source paths under `dir` into `files`, propagating traversal errors.
/// Exclude standalone tests. Hash whole production files conservatively, including
/// any inline tests, so edits cannot silently omit a change to executable code.
fn sources(dir: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() && !path.ends_with("tests") {
            sources(&path, files)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") && !path.ends_with("tests.rs") {
            files.push(path);
        }
    }
    Ok(())
}

/// Read the checked-out processor and adapter sources in a stable order. Emit a
/// build-time digest for Rust and fail the build if any required input is unreadable.
fn main() -> io::Result<()> {
    let processor = Path::new("../sglang-processor/src");
    let mut files = vec![
        PathBuf::from("../Cargo.lock"),
        PathBuf::from("../sglang-processor/Cargo.toml"),
        PathBuf::from("src/api_server/http/openai.rs"),
        PathBuf::from("src/api_server/http/work.rs"),
        PathBuf::from("src/message/sampling.rs"),
    ];
    println!("cargo:rerun-if-changed={}", processor.display());
    sources(processor, &mut files)?;
    let adapter = Path::new("src/api_server/http/openai");
    for name in [
        "chat",
        "prepare",
        "ingress",
        "template",
        "template_legacy",
        "template_loader",
        "prepared",
        "prepared/v2",
        "tools",
    ] {
        files.push(adapter.join(name).with_extension("rs"));
    }
    files.sort();
    let mut hash = Sha256::new();
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        let bytes = fs::read(&file)?;
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    println!(
        "cargo:rustc-env=SGLANG_CHAT_PROCESSOR_DIGEST={:x}",
        hash.finalize()
    );
    Ok(())
}
