"""Quiz and flashcard generation as validated, structured JSON."""
from __future__ import annotations

import json
import re

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError, field_validator

from .rag import RAGService, format_context


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(description="Exactly 4 answer options")
    answer_index: int = Field(description="Index (0-3) of the correct option")
    explanation: str = Field(description="Why the answer is correct, 1-2 sentences")
    source: str | None = Field(default=None, description="File name the question is based on")
    page: int | None = Field(default=None, description="Page number the question is based on")

    @field_validator("options")
    @classmethod
    def four_options(cls, v):
        if len(v) != 4:
            raise ValueError("each question needs exactly 4 options")
        return v

    @field_validator("answer_index")
    @classmethod
    def valid_index(cls, v):
        if not 0 <= v <= 3:
            raise ValueError("answer_index must be 0-3")
        return v


class Quiz(BaseModel):
    title: str
    questions: list[QuizQuestion]


class Flashcard(BaseModel):
    front: str = Field(description="A term, concept or short question")
    back: str = Field(description="A short, exam-ready answer")
    source: str | None = None
    page: int | None = None


class FlashcardDeck(BaseModel):
    title: str
    cards: list[Flashcard]


QUIZ_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write exam-style multiple-choice questions from lecture notes. Use ONLY the "
            "context. Make {n} questions{topic_clause}. Each has exactly 4 options with one "
            "correct answer; wrong options must be plausible. Mix definitions, concepts and "
            "(if present) numericals. Fill in source and page from the passage headers.\n\n"
            "Context:\n{context}",
        ),
        ("human", "Generate the quiz."),
    ]
)

FLASHCARD_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You make revision flashcards from lecture notes. Use ONLY the context. Make {n} "
            "cards{topic_clause}. Front: a key term, formula name or short question. Back: a "
            "crisp answer a student could memorise (max ~40 words). Fill in source and page "
            "from the passage headers.\n\nContext:\n{context}",
        ),
        ("human", "Generate the flashcards."),
    ]
)


def _gather_context(rag: RAGService, topic: str | None, doc_ids, backend, k: int = 10) -> list[Document]:
    if topic:
        hits, _ = rag.retrieve(topic, k=k, doc_ids=doc_ids, backend=backend)
        return [d for d, _ in hits]
    # No topic: take chunks spread across the selected documents.
    index = rag.index(backend)
    docs: list[Document] = []
    for doc_id in doc_ids or []:
        chunks = index.chunks_for_doc(doc_id, limit=200)
        chunks.sort(key=lambda d: (d.metadata.get("page", 0), d.metadata.get("chunk_id", "")))
        step = max(1, len(chunks) // max(1, k // max(1, len(doc_ids))))
        docs.extend(chunks[::step])
    if not docs:  # nothing selected: fall back to a broad search
        hits, _ = rag.retrieve("key concepts, definitions and important formulas", k=k, backend=backend)
        docs = [d for d, _ in hits]
    return docs[:k]


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("model did not return JSON")
    return json.loads(m.group(0))


def _generate(rag: RAGService, schema: type[BaseModel], prompt: ChatPromptTemplate, n: int,
              topic: str | None, doc_ids, backend) -> BaseModel:
    docs = _gather_context(rag, topic, doc_ids, backend)
    if not docs:
        raise LookupError("No notes found. Upload a PDF first.")
    inputs = {
        "n": n,
        "topic_clause": f" about '{topic}'" if topic else "",
        "context": format_context(docs),
    }
    llm = rag.llm_factory()
    try:
        # Gemini supports native structured output: the reply is parsed into the Pydantic model.
        return (prompt | llm.with_structured_output(schema)).invoke(inputs)
    except (NotImplementedError, ValidationError, ValueError, TypeError):
        # Fallback: ask for raw JSON and validate it ourselves (one retry).
        schema_hint = json.dumps(schema.model_json_schema())
        raw = llm.invoke(
            prompt.format_messages(**inputs)
            + [("human", f"Reply with ONLY a JSON object matching this schema:\n{schema_hint}")]
        )
        return schema.model_validate(_extract_json(raw.content))


def make_quiz(rag: RAGService, n: int = 5, topic=None, doc_ids=None, backend=None) -> Quiz:
    quiz = _generate(rag, Quiz, QUIZ_PROMPT, n, topic, doc_ids, backend)
    quiz.questions = quiz.questions[:n]
    return quiz


def make_flashcards(rag: RAGService, n: int = 10, topic=None, doc_ids=None, backend=None) -> FlashcardDeck:
    deck = _generate(rag, FlashcardDeck, FLASHCARD_PROMPT, n, topic, doc_ids, backend)
    deck.cards = deck.cards[:n]
    return deck
