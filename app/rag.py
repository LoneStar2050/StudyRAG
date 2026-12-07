"""Retrieval-augmented answering with page citations and follow-up support."""
from __future__ import annotations

import time
from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .vectorstores import Hit, VectorIndex

# Rewrites a follow-up ("what about its disadvantages?") into a standalone
# question, so retrieval works without the chat history.
CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's latest question as one standalone question that can be "
            "understood without the chat history. Resolve pronouns like 'it' or 'that'. "
            "Do NOT answer it. If it is already standalone, return it unchanged. "
            "Return only the question.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPTS = {
    "strict": (
        "You are StudyRAG, a study assistant for university students. Answer the question "
        "using ONLY the numbered context passages from the student's lecture notes.\n"
        "Rules:\n"
        "- After every fact, cite where it came from as [source, p. N] using the file name "
        "and page shown in the passage header.\n"
        "- If the context does not contain the answer, say: \"I couldn't find this in your "
        "uploaded notes.\" Do not use outside knowledge.\n"
        "- Explain clearly, like a good tutor. Use short paragraphs or bullet points, and "
        "show steps for numericals or derivations.\n\n"
        "Context:\n{context}"
    ),
    "concise": (
        "You are a study assistant. Using only the context below, answer in at most 5 "
        "sentences. Cite pages as [source, p. N]. If the answer is not in the context, say "
        "you couldn't find it in the notes.\n\nContext:\n{context}"
    ),
}


def format_context(docs: list[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        blocks.append(f"[{i}] {d.metadata.get('source')}, p. {d.metadata.get('page')}\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def history_to_messages(history: list[dict]):
    msgs = []
    for m in history:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        msgs.append(cls(content=m["content"]))
    return msgs


def hits_to_sources(hits: list[Hit]) -> list[dict]:
    """One entry per (file, page), keeping the best score, in rank order."""
    seen: dict[tuple, dict] = {}
    for doc, score in hits:
        key = (doc.metadata.get("source"), doc.metadata.get("page"))
        if key not in seen:
            seen[key] = {
                "source": key[0],
                "page": key[1],
                "doc_id": doc.metadata.get("doc_id"),
                "score": round(float(score), 3),
                "snippet": doc.page_content[:240].replace("\n", " "),
            }
    return list(seen.values())


class RAGService:
    def __init__(
        self,
        indexes: dict[str, VectorIndex],
        llm_factory: Callable[[], BaseChatModel],
        default_backend: str,
        top_k: int = 4,
        prompt_variant: str = "strict",
    ):
        self.indexes = indexes
        self.llm_factory = llm_factory
        self.default_backend = default_backend
        self.top_k = top_k
        self.prompt_variant = prompt_variant

    def index(self, backend: str | None) -> VectorIndex:
        name = (backend or self.default_backend).lower()
        if name not in self.indexes:
            raise ValueError(f"Backend '{name}' is not enabled. Enabled: {list(self.indexes)}")
        return self.indexes[name]

    def condense(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        chain = CONDENSE_PROMPT | self.llm_factory() | StrOutputParser()
        out = chain.invoke({"history": history_to_messages(history), "question": question}).strip()
        return out or question

    def retrieve(self, query: str, k: int | None = None, doc_ids=None, backend=None) -> tuple[list[Hit], float]:
        t0 = time.perf_counter()
        hits = self.index(backend).search(query, k or self.top_k, doc_ids or None)
        return hits, (time.perf_counter() - t0) * 1000

    def answer(self, question: str, history: list[dict] | None = None, doc_ids=None,
               backend: str | None = None, k: int | None = None) -> dict:
        history = history or []
        standalone = self.condense(question, history)
        hits, retrieval_ms = self.retrieve(standalone, k, doc_ids, backend)
        docs = [d for d, _ in hits]

        if not docs:
            text = "I couldn't find anything relevant in your uploaded notes. Try uploading the PDF first or rephrasing."
        else:
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", ANSWER_PROMPTS.get(self.prompt_variant, ANSWER_PROMPTS["strict"])),
                    MessagesPlaceholder("history"),
                    ("human", "{question}"),
                ]
            )
            chain = prompt | self.llm_factory() | StrOutputParser()
            text = chain.invoke(
                {
                    "context": format_context(docs),
                    "history": history_to_messages(history),
                    "question": question,
                }
            )

        return {
            "answer": text,
            "standalone_question": standalone,
            "sources": hits_to_sources(hits),
            "contexts": [d.page_content for d in docs],  # used by the RAGAS eval
            "backend": self.index(backend).name,
            "retrieval_ms": round(retrieval_ms, 1),
        }
