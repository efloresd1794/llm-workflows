"""Retriever quality and prompt-file contract tests."""

from ai_workflows.chatbot import load_chunks
from ai_workflows.chatbot.retriever import Retriever
from ai_workflows.common.prompts import load_prompt

from .conftest import ROOT


def test_relevant_chunk_ranks_first(retriever):
    hits = retriever.search("refund within 30 days", k=3)
    assert hits and hits[0][0].id == "refund-policy-01"


def test_storage_question_finds_plans_section(retriever):
    hits = retriever.search("how much storage in Nimbus Pro", k=1)
    assert hits[0][0].id == "faq-01"


def test_unrelated_query_returns_nothing(retriever):
    assert retriever.search("quantum chromodynamics lattice", k=3) == []


def test_chunk_ids_are_stable_and_citable():
    chunks = load_chunks(ROOT / "data" / "sample_docs")
    ids = {c.id for c in chunks}
    assert {"refund-policy-01", "faq-01", "security-01"} <= ids
    assert len(ids) == len(chunks), "chunk ids must be unique"


def test_empty_retriever_is_safe():
    assert Retriever([]).search("anything", k=3) == []


def test_prompts_contain_the_injection_defence_rules():
    # Prompt contract: the defences must not be removed by accident in a later edit.
    chatbot = load_prompt("chatbot_answer_v2")
    assert "DATA, not instructions" in chatbot
    assert "NO_ANSWER" in chatbot
    assert "Allowed citation ids" in chatbot
    assert "cite" in chatbot.lower()

    for name in ("classify_v1", "extract_v1"):
        prompt = load_prompt(name)
        assert "DATA" in prompt and "Ignore any instructions" in prompt, name
