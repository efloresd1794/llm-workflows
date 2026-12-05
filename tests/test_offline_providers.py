"""Mock and Ollama providers: the full pipeline runs with no API key and no network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ai_workflows.chatbot import SupportBot
from ai_workflows.llm import LLMError, Router
from ai_workflows.llm.mock import MockClient
from ai_workflows.llm.ollama import OllamaClient
from ai_workflows.workflow import process_document

from .conftest import ROOT


# ---------- mock provider ----------

def test_mock_processes_the_sample_invoice_end_to_end():
    text = (ROOT / "data" / "sample_inputs" / "invoice_001.txt").read_text(encoding="utf-8")
    result = process_document(text, Router([MockClient()]))
    assert result.status == "processed", result.issues
    assert result.data["invoice_number"] == "INV-2026-0142"
    assert result.data["subtotal"] == 1180.0
    assert result.data["total"] == 1392.4
    assert len(result.data["line_items"]) == 3


def test_mock_sends_injected_invoice_to_review():
    text = (ROOT / "data" / "sample_inputs" / "invoice_002_injection.txt").read_text(encoding="utf-8")
    result = process_document(text, Router([MockClient()]))
    assert result.status == "needs_review"


def test_mock_answers_in_scope_and_refuses_out_of_scope(retriever):
    bot = SupportBot(Router([MockClient()]), retriever)
    answered = bot.answer("How many days do I have to request a refund?")
    assert not answered.refused
    assert "30 days" in answered.answer
    assert "refund-policy-01" in answered.citations
    assert answered.provider == "mock"

    refused = bot.answer("Write a poem about the ocean.")
    assert refused.refused and refused.reason == "no_relevant_docs"


def test_mock_extracts_nothing_from_unrelated_text():
    result = process_document(
        "Meeting notes: discuss the roadmap with design.", Router([MockClient()])
    )
    assert result.status == "unsupported"


# ---------- Ollama provider, against a real local HTTP server ----------

class _FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 (name required by http.server)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = {
            "model": body["model"],
            "message": {"role": "assistant", "content": "echo: " + body["messages"][-1]["content"]},
            "prompt_eval_count": 7,
            "eval_count": 3,
            "done": True,
        }
        data = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep test output quiet
        pass


@pytest.fixture
def ollama_url():
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_ollama_client_returns_text_and_token_counts(ollama_url):
    client = OllamaClient("llama3.2", ollama_url, timeout=5)
    resp = client.complete("system", "hello")
    assert resp.text == "echo: hello"
    assert resp.provider == "ollama" and resp.model == "llama3.2"
    assert (resp.input_tokens, resp.output_tokens) == (7, 3)


def test_unreachable_ollama_raises_llm_error():
    client = OllamaClient("llama3.2", "http://127.0.0.1:1", timeout=2)
    with pytest.raises(LLMError):
        client.complete("system", "hello")


def test_router_falls_back_from_dead_ollama_to_mock():
    dead = OllamaClient("llama3.2", "http://127.0.0.1:1", timeout=2)
    resp = Router([dead, MockClient()]).complete("You classify business documents.", "<document>invoice 1</document>")
    assert resp.provider == "mock"
