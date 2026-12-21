"""Exercise a real Rust listener against a disposable loopback Mooncake master."""

import argparse
import json
import os
import secrets
import socket
import struct
import tempfile
from array import array
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

from mooncake.store import MooncakeDistributedStore
from sglang.srt.rust_server.mooncake_prequery import _local, _merge


def post(port, path, body, headers=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(body),
            {"Content-Type": "application/json", **(headers or {})},
        )
        response = conn.getresponse()
        data = response.read()
        assert response.status == 200, (response.status, data[:120])
        return response.headers, data
    finally:
        conn.close()


def storage_layout(client, prefix, dcp):
    # Exercise the production adapter and SGLang key expansion without GPU buffers.
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore

    layouts, stores = [], []
    for rank in range(2):
        store = MooncakeStore.__new__(MooncakeStore)
        store.store = client
        store.config_prefix = prefix
        store.mem_pool_host = SimpleNamespace(
            kv_buffer=True, page_size=8 if dcp else 16
        )
        store.registered_pools = {}
        store.is_mla_backend = dcp
        store.should_split_heads = False
        store.mha_suffix = str(rank)
        store.mla_suffix = f"dcp{rank}_cp0"
        store.dcp_size = 2 if dcp else 1
        store.storage_config = SimpleNamespace(logical_page_size=16 if dcp else None)
        controller = SimpleNamespace(storage_backend=store, page_size=16)
        cache = SimpleNamespace(page_size=16, cache_controller=controller)
        scheduler = SimpleNamespace(
            page_size=store.mem_pool_host.page_size, tree_cache=cache
        )
        layout, callback = _local(scheduler)
        layouts.append(layout)
        stores.append(store)
    return (_merge(layouts), callback, 1000), stores


def listener(directory, probe):
    from sglang.srt.rust_extensions import load_rust_extension
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    ext = load_rust_extension("sglang.srt.rust_extensions._server", mode="never")
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "test": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(directory / "tokenizer.json"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    model = ext.ModelConfig(
        context_len=2048,
        vocab_size=128,
        is_multimodal=False,
        default_sampling_params=ext.DefaultSamplingParams(),
        model_type="llama",
    )
    args = ext.ServerArgs(
        model_path=str(directory),
        served_model_name="test",
        tokenizer_path=str(directory),
        revision=None,
        load_format=None,
        weight_version=None,
        host="127.0.0.1",
        port=port,
        grpc_port=None,
        log_level="error",
        log_level_http=None,
        chat_template="chatml",
        tool_call_parser=None,
        reasoning_parser=None,
        stream_response_default_include_usage=False,
        tokenizer_worker_num=1,
        detokenizer_worker_num=1,
        skip_tokenizer_init=False,
        skip_server_warmup=True,
        health_generate_headers={},
        default_priority_value=None,
        enable_request_header_overrides=False,
        incremental_streaming_output=False,
        disaggregation_mode=ext.DisaggregationMode.Null,
        model_config=model,
        preferred_sampling_params=None,
        lora_ids={},
        enable_strict_thinking=False,
        limit_mm_data_per_request={},
        allowed_media_domains=[],
        media_url_max_file_size_mb=1,
        allow_auto_truncate=False,
        enable_return_hidden_states=False,
        num_reserved_tokens=0,
        tokenizer_model_max_length=2048,
        bos_token_id=None,
        default_chat_template_kwargs="{}",
        utility_workers=1,
        utility_capacity=4,
        version="test",
        max_total_num_tokens=2048,
        deployment_info="{}",
        launch_server_info="{}",
        load_snapshot_path=None,
        load_snapshot_dp_size=0,
        load_snapshot_dp_rank=0,
        accelerator=None,
        num_accelerators=0,
        metrics=None,
        mooncake_prequery=probe,
    )
    server = ext.Server(args)
    server.set_engine_ready()
    return server, port


def exercise(store, directory, dcp):
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.utils import get_storage_hash_str

    request = dict(
        model="test",
        messages=[{"role": "user", "content": "test " * 64}],
        max_tokens=16,
        extra_key="app",
        cache_salt="盐",
    )
    path = directory / "prepared.json"
    path.write_text(
        json.dumps(dict(artifact_key=secrets.token_hex(32), profile="test"))
    )
    os.environ["SGLANG_RUST_PREPARED_CHAT_CONFIG"] = str(path)
    prefix = secrets.token_hex(12)
    probe, backends = storage_layout(store, prefix, dcp)
    server, port = listener(directory, probe)

    def tokenize(expected, **extra):
        _, data = post(port, "/v1/tokenize", {**request, **extra})
        result = json.loads(data)
        assert result["count"] == len(result["tokens"])
        assert result["cache_tokens"] == expected, (result["cache_tokens"], expected)
        assert result["cache_hit_info"]["status"] == "ok"
        return result["tokens"]

    try:
        ids = tokenize(0)
        assert len(ids) > 48
        radix = RadixKey(array("q", ids[:48]), extra_key="app", cache_salt="盐")
        hashes = get_storage_hash_str(radix, page_size=16)
        if dcp:
            suffixes = [f"dcp{rank}_cp0_k" for rank in range(2)]
        else:
            suffixes = [f"{rank}_{kind}" for rank in range(2) for kind in "kv"]
        pages = [
            [f"{prefix}_{digest}_{suffix}" for suffix in suffixes] for digest in hashes
        ]
        for key in pages[0] + pages[1][:-1] + pages[2]:
            assert store.put(key, b"fixture") == 0
        assert tokenize(16) == ids
        assert store.put(pages[1][-1], b"fixture") == 0
        assert all(backend.batch_exists(hashes) == 3 for backend in backends)
        assert tokenize(48) == ids
        tokenize(0, cache_salt="different")
        headers, data = post(
            port,
            "/internal/v1/chat/prepare",
            request,
            {
                "Accept": "application/vnd.sglang.prepared-chat.v2",
            },
        )
        assert headers["X-SGLang-Cache-Tokens"] == "48", dict(headers)
        assert headers["X-SGLang-Cache-Status"] == "ok"
        magic, size, count = struct.unpack_from("<8sII", data)
        assert magic == b"SGLPP002" and count == len(ids)
        assert list(struct.unpack_from(f"<{count}I", data, 16 + size)) == ids
        assert not server.recv_requests(1)
    finally:
        server.shutdown()
    print(f"PASS dcp={dcp} cache_tokens=0,16,48 isolated=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dcp",
        action="store_true",
        help="Probe two MLA shards with a doubled logical page",
    )
    args = parser.parse_args()
    client = MooncakeDistributedStore()
    assert (
        client.setup(
            "127.0.0.1",
            "P2PHANDSHAKE",
            64 << 20,
            16 << 20,
            "tcp",
            "",
            "127.0.0.1:50051",
        )
        == 0
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(client, Path(tmp), args.dcp)
    finally:
        client.close()
