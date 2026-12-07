"""Test setup: fake embeddings + a scripted fake LLM, so tests run offline and free."""
import io
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EMBEDDING_PROVIDER", "fake")
os.environ.setdefault("DATA_DIR", str(ROOT / ".pytest_data"))


def make_pdf(pages: list[str]) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def pdf_bytes():
    return make_pdf(
        [
            "Fuzzy Logic\nA fuzzy set gives each element a membership degree between 0 and 1.",
            "Genetic Algorithms\nThe three genetic operators are selection, crossover and mutation.",
            "",  # blank page should be skipped
        ]
    )


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app.config import Settings
    from app.main import create_app

    settings = Settings(data_dir=tmp_path, embedding_provider="fake")
    responses = iter(
        [
            "Selection, crossover and mutation [notes.pdf, p. 2].",  # 1st answer
            "What are the genetic operators used for?",  # condense for follow-up
            "They create the next generation [notes.pdf, p. 2].",  # 2nd answer
        ]
    )
    app = create_app(settings, llm_factory=lambda: FakeListChatModel(responses=[next(responses)]))
    with TestClient(app) as c:
        yield c
