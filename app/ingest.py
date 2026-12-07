"""Load PDFs and split them into chunks that keep their page numbers."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_pdf(path: Path, doc_id: str, filename: str) -> list[Document]:
    """One Document per page. Page numbers are 1-based so they match the PDF viewer."""
    reader = PdfReader(str(path))
    pages: list[Document] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:  # blank or scanned page with no text layer
            continue
        pages.append(
            Document(
                page_content=text,
                metadata={"doc_id": doc_id, "source": filename, "page": i + 1},
            )
        )
    return pages


def split_pages(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split pages into overlapping chunks. Splitting page by page means every
    chunk belongs to exactly one page, so citations stay exact."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['doc_id']}-{i}"
    return chunks


def pdf_to_chunks(path: Path, doc_id: str, filename: str, chunk_size: int, chunk_overlap: int):
    pages = load_pdf(path, doc_id, filename)
    return pages, split_pages(pages, chunk_size, chunk_overlap)
