"""Tests for the LLM client layer and the RAG store (all offline)."""

from __future__ import annotations

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from omnicopilot.reasoning.llm import LLMError, MockLLM, OpenAICompatibleClient, extract_json
from omnicopilot.reasoning.rag.store import HashingEmbedder, KnowledgeStore, chunk_text


# ── extract_json ────────────────────────────────────────────────────────────
def test_extract_json_plain_and_fenced_and_with_prose() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": {"b": [1, 2]}}\n```\nHope that helps') == {
        "a": {"b": [1, 2]}}


def test_extract_json_ignores_braces_inside_strings() -> None:
    assert extract_json('{"msg": "use {x} and \\"}\\" here", "n": 2}') == {
        "msg": 'use {x} and "}" here', "n": 2}


def test_extract_json_skips_garbage_before_the_object() -> None:
    assert extract_json('noise { not json } then {"ok": true}') == {"ok": True}


@pytest.mark.parametrize("text", ["", "no braces", "{unterminated", "[1, 2, 3]", "{'single': 1}"])
def test_extract_json_returns_none_when_there_is_no_object(text: str) -> None:
    assert extract_json(text) is None


# ── MockLLM ─────────────────────────────────────────────────────────────────
def test_mock_llm_replays_script_and_records_calls() -> None:
    m = MockLLM(["one", "two"])
    assert m.complete([{"role": "user", "content": "q1"}]) == "one"
    assert m.complete([{"role": "user", "content": "q2"}]) == "two"
    assert m.calls[1][0]["content"] == "q2"
    with pytest.raises(LLMError, match="exhausted"):
        m.complete([])


def test_mock_llm_callable() -> None:
    m = MockLLM(lambda msgs: msgs[-1]["content"].upper())
    assert m.complete([{"role": "user", "content": "hi"}]) == "HI"


# ── OpenAI-compatible client against a local server ────────────────────────
class _Handler(BaseHTTPRequestHandler):
    mode = "ok"
    last_body: dict = {}
    last_auth: str | None = None

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        type(self).last_body = json.loads(self.rfile.read(n))
        type(self).last_auth = self.headers.get("Authorization")
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if type(self).mode == "500":
            self.send_response(500)
            self.end_headers()
            return
        body = (b"not json" if type(self).mode == "garbage" else
                json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()
                if type(self).mode == "ok" else b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a) -> None:  # silence
        pass


@contextlib.contextmanager
def _server():
    """Local server that is fully torn down (thread joined, socket closed) on exit."""
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}/v1"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_client_round_trip_sends_model_messages_and_key() -> None:
    with _server() as url:
        _Handler.mode = "ok"
        c = OpenAICompatibleClient(url, "m1", api_key="secret", timeout_s=5)
        assert c.complete([{"role": "user", "content": "ping"}], max_tokens=7) == "pong"
        assert _Handler.last_body["model"] == "m1"
        assert _Handler.last_body["max_tokens"] == 7
        assert _Handler.last_body["messages"][0]["content"] == "ping"
        assert _Handler.last_auth == "Bearer secret"


@pytest.mark.parametrize("mode,match", [("500", "HTTP 500"), ("garbage", "non-JSON"),
                                        ("empty", "no choices")])
def test_client_maps_failures_to_llm_error(mode: str, match: str) -> None:
    with _server() as url:
        _Handler.mode = mode
        with pytest.raises(LLMError, match=match):
            OpenAICompatibleClient(url, "m", timeout_s=5).complete([])


def test_client_reports_unreachable_server() -> None:
    with pytest.raises(LLMError, match="failed"):
        OpenAICompatibleClient("http://127.0.0.1:9/v1", "m", timeout_s=2).complete([])


def test_client_rejects_bad_url() -> None:
    with pytest.raises(ValueError, match="http"):
        OpenAICompatibleClient("localhost:8000", "m")


# ── RAG ─────────────────────────────────────────────────────────────────────
def test_chunk_text_overlaps_and_covers_everything() -> None:
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_text(" ".join(words), chunk_words=20, overlap_words=5)
    assert chunks[0].split()[:1] == ["w0"] and chunks[1].split()[0] == "w15"
    assert "w49" in chunks[-1]
    assert chunk_text("   ") == []


def test_chunk_text_validates_parameters() -> None:
    with pytest.raises(ValueError, match="chunk_words"):
        chunk_text("a b c", chunk_words=5, overlap_words=5)


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    e = HashingEmbedder(128)
    a = e.embed(["black ice on the bridge"])
    assert np.allclose(a, e.embed(["black ice on the bridge"]))
    assert float(np.linalg.norm(a[0])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.linalg.norm(e.embed([""])[0])) == 0.0


def _store() -> KnowledgeStore:
    s = KnowledgeStore(chunk_words=40, overlap_words=5)
    s.add_text("Black ice forms on bridges and overpasses first because cold air circulates "
               "beneath them. Vehicles lose traction suddenly and several report wheel slip "
               "and abrupt deceleration at the same location.", "road_hazards.md")
    s.add_text("Where2comm shares spatial confidence maps so that vehicles transmit only the "
               "regions that matter, reducing communication volume while keeping detection "
               "accuracy for cooperative perception.", "where2comm.md")
    s.add_text("CSMA/CA collisions grow with vehicle density, collapsing V2X throughput; "
               "decentralized congestion control reduces the transmit rate as the channel "
               "busy ratio rises.", "v2x_congestion.md")
    return s


def test_search_returns_the_relevant_document_first() -> None:
    s = _store()
    assert s.search("vehicles slipping on a bridge, sudden deceleration", 3)[0].source == \
        "road_hazards.md"
    assert s.search("congestion control channel busy ratio", 1)[0].source == "v2x_congestion.md"
    assert s.search("spatial confidence maps communication", 1)[0].source == "where2comm.md"


def test_search_edge_cases() -> None:
    s = _store()
    assert KnowledgeStore().search("anything") == []
    assert s.search("   ") == []
    assert len(s.search("vehicles", top_k=2)) == 2
    with pytest.raises(ValueError, match="top_k"):
        s.search("x", top_k=0)


def test_index_documents_and_persistence_round_trip(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "a.md").write_text("Packet loss degrades cooperative perception recall at long range.")
    (docs / "sub" / "b.txt").write_text("Trust scores drop for agents that disagree with consensus.")
    (docs / "ignore.bin").write_bytes(b"\x00\x01")
    s = KnowledgeStore()
    assert s.index_documents(docs) == 2
    assert {r.source for r in s.search("consensus trust", 2)} == {"a.md", "sub/b.txt"}
    s.save(tmp_path / "idx")
    t = KnowledgeStore()
    t.load(tmp_path / "idx")
    assert t.search("consensus trust", 1)[0].source == s.search("consensus trust", 1)[0].source
    assert len(t) == len(s)


def test_load_rejects_mismatched_embedder(tmp_path: Path) -> None:
    s = _store()
    s.save(tmp_path / "idx")
    other = KnowledgeStore(HashingEmbedder(64))
    with pytest.raises(ValueError, match="does not match"):
        other.load(tmp_path / "idx")


def test_index_documents_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        KnowledgeStore().index_documents(tmp_path / "nope")
