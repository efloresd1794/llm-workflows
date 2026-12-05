# Image for the Streamlit apps. The same image runs the chat UI and the workflow UI.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so code changes do not invalidate this layer.
COPY pyproject.toml ./
COPY src ./src
RUN pip install ".[ui]"

COPY app ./app
COPY data ./data
COPY evals ./evals

EXPOSE 8501 8502

# Default: chat UI. The compose file overrides this for the workflow UI.
CMD ["streamlit", "run", "app/chat_ui.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
