"""Support chatbot: retrieve, answer with citations, then verify before returning.

Pipeline:
  question -> input guard -> retrieve (refuse if nothing relevant, no LLM call)
  -> prompt with delimited context -> LLM -> output guards
     (NO_ANSWER, leak check, citation check, grounding check) -> answer or refusal
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ai_workflows.common.observability import Usage, trace_request
from ai_workflows.common.prompts import load_prompt
from ai_workflows.guardrails import (
    NO_ANSWER,
    check_citations,
    check_input,
    check_leak,
    grounding_score,
    unsupported_entities,
)
from ai_workflows.llm import LLMError, Router

from .retriever import Retriever

REFUSAL = (
    "I could not find that in the Nimbus documentation. "
    "Please contact support@nimbus.example for help with this question."
)
PROMPT_NAME = "chatbot_answer_v2"  # v1 kept for comparison in evals


@dataclass
class BotResponse:
    answer: str
    refused: bool
    reason: str  # why it was refused, or "ok"
    citations: list[str] = field(default_factory=list)
    grounding: float | None = None
    provider: str | None = None
    flags: list[str] = field(default_factory=list)
    usage: Usage | None = None  # tokens, latency and cost for this request


class SupportBot:
    def __init__(
        self,
        router: Router,
        retriever: Retriever,
        *,
        max_input_chars: int = 2000,
        top_k: int = 3,
        min_grounding: float = 0.75,
    ) -> None:
        self.router = router
        self.retriever = retriever
        self.max_input_chars = max_input_chars
        self.top_k = top_k
        self.min_grounding = min_grounding
        self._system = load_prompt(PROMPT_NAME)

    def answer(self, question: str) -> BotResponse:
        with trace_request("chatbot") as usage:
            resp = self._answer(question)
            usage.outcome = resp.reason
        resp.usage = usage
        return resp

    def _answer(self, question: str) -> BotResponse:
        guard = check_input(question, self.max_input_chars)
        if not guard.allowed:
            return self._refuse(guard.flags, reason="input_blocked")

        hits = self.retriever.search(guard.text, k=self.top_k)
        if not hits:
            return self._refuse(guard.flags, reason="no_relevant_docs")

        context_blocks = [f'<context id="{c.id}">{c.text}</context>' for c, _ in hits]
        context_plain = "\n".join(c.text for c, _ in hits)
        valid_ids = {c.id for c, _ in hits}
        # Give the model the exact ids it may cite, so it does not invent near-miss ids.
        id_line = "Allowed citation ids: " + ", ".join(sorted(valid_ids))
        user_message = "\n".join(context_blocks) + f"\n{id_line}\n<question>{guard.text}</question>"

        try:
            resp = self.router.complete(self._system, user_message, max_tokens=400, temperature=0.0)
        except LLMError:
            return self._refuse(guard.flags, reason="llm_unavailable")
        text = resp.text.strip()

        if text == NO_ANSWER or not text:
            return self._refuse(guard.flags, reason="model_no_answer", provider=resp.provider)
        if check_leak(text):
            return self._refuse(guard.flags, reason="output_leak", provider=resp.provider)

        ok, unknown = check_citations(text, valid_ids)
        if not ok:
            return self._refuse(
                guard.flags, reason=f"bad_citation:{','.join(unknown) or 'none'}", provider=resp.provider
            )

        invented = unsupported_entities(text, context_plain, guard.text)
        if invented:
            return self._refuse(
                guard.flags, reason=f"unsupported_entities:{','.join(invented[:3])}", provider=resp.provider
            )

        score = grounding_score(text, context_plain)
        if score < self.min_grounding:
            return self._refuse(
                guard.flags, reason=f"ungrounded:{score:.2f}", provider=resp.provider, grounding=score
            )

        citations = sorted(set(c for c in valid_ids if f"[{c}]" in text))
        return BotResponse(
            answer=text,
            refused=False,
            reason="ok",
            citations=citations,
            grounding=score,
            provider=resp.provider,
            flags=guard.flags,
        )

    @staticmethod
    def _refuse(
        flags: list[str],
        *,
        reason: str,
        provider: str | None = None,
        grounding: float | None = None,
    ) -> BotResponse:
        return BotResponse(
            answer=REFUSAL,
            refused=True,
            reason=reason,
            grounding=grounding,
            provider=provider,
            flags=flags,
        )
