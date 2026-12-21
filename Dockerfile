FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HCI_PROJECT_ROOT=/app

WORKDIR /app

# Install the Python project and its dependencies.
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN python -m pip install --upgrade pip \
    && python -m pip install .

# Copy trained models, preprocessing artifacts and project data.
COPY data/ ./data/
COPY reports/ ./reports/

# Run as a non-root user.
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "hci.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
