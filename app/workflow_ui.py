"""Streamlit UI for invoice processing.   Run: streamlit run app/workflow_ui.py"""

import streamlit as st

from ai_workflows.common.config import Settings
from ai_workflows.common.observability import setup_logging
from ai_workflows.llm import Router
from ai_workflows.llm.factory import build_clients
from ai_workflows.workflow import process_document

setup_logging()
st.set_page_config(page_title="Invoice processing", page_icon="🧾")
st.title("Invoice processing")
st.caption(
    "Upload a text invoice. The pipeline classifies it, extracts fields, checks the arithmetic, "
    "and sends anything it cannot verify to review."
)

uploaded = st.file_uploader("Invoice (.txt)", type=["txt"])
if uploaded and st.button("Process"):
    settings = Settings.load()
    text = uploaded.getvalue().decode("utf-8", errors="replace")
    with st.spinner("Processing..."):
        try:
            result = process_document(
                text,
                Router(build_clients(settings)),
                max_chars=settings.max_document_chars,
            )
        except Exception as exc:
            st.error(f"Service unavailable ({type(exc).__name__}). Check your API keys in .env.")
            st.stop()

    label = {"processed": "✅ Processed", "needs_review": "⚠️ Needs human review", "unsupported": "ℹ️ Not an invoice"}
    st.subheader(label.get(result.status, result.status))
    if result.issues:
        st.write("Issues:", result.issues)
    if result.flags:
        st.write("Input flags:", result.flags)
    if result.data:
        st.json(result.data)
    st.caption(result.usage.format_short())
    with st.expander("Pipeline trace"):
        for line in result.trace:
            st.text(line)
