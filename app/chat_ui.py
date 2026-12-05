"""Streamlit chat UI for the support bot.   Run: streamlit run app/chat_ui.py"""

from pathlib import Path

import streamlit as st

from ai_workflows.chatbot import SupportBot, load_chunks
from ai_workflows.chatbot.retriever import Retriever
from ai_workflows.common.config import Settings
from ai_workflows.common.observability import setup_logging
from ai_workflows.llm import Router
from ai_workflows.llm.factory import build_clients

DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs"
setup_logging()


@st.cache_resource
def get_bot() -> SupportBot:
    settings = Settings.load()
    router = Router(build_clients(settings))
    retriever = Retriever(load_chunks(DOCS))
    return SupportBot(router, retriever, max_input_chars=settings.max_input_chars)


st.set_page_config(page_title="Nimbus support assistant", page_icon="💬")
st.title("Nimbus support assistant")
st.caption("Answers come only from the Nimbus docs, with citations. Off-topic or unsafe questions are refused.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

if prompt := st.chat_input("Ask a question about Nimbus"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        resp = get_bot().answer(prompt)
        meta = (
            f"refused: {resp.reason}"
            if resp.refused
            else f"sources: {', '.join(resp.citations)} · grounding {resp.grounding:.0%} · {resp.provider}"
        )
        meta += f" · {resp.usage.format_short()}"
    except Exception as exc:  # show a clean error instead of a stack trace
        resp = None
        meta = None
        answer = f"Service unavailable ({type(exc).__name__}). Check your API keys in .env."
    else:
        answer = resp.answer

    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
    with st.chat_message("assistant"):
        st.markdown(answer)
        if meta:
            st.caption(meta)
