import os
from typing import List, Tuple

from pypdf import PdfReader

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ollama import chat
from ollama import ChatResponse

from .config import settings
from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def ensure_dirs() -> None:
    os.makedirs(settings.chroma_dir, exist_ok=True)
    os.makedirs(settings.upload_dir, exist_ok=True)


def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = []
    for p in reader.pages:
        text = p.extract_text() or ""
        pages.append(text)
    return "\n".join(pages).strip()


def chunk_text(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text)


def build_vectorstore(chunks: List[str], collection_name: str) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)

    # Create / overwrite collection for each uploaded PDF session
    vectordb = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )

    # Clear old docs inside this collection (helps avoid mixing documents)
    # Chroma doesn't have a universal "truncate" in LangChain wrapper,
    # so simplest approach is a new unique collection_name per PDF.
    vectordb.add_texts(chunks)
    vectordb.persist()
    return vectordb


def retrieve_context(vectordb: Chroma, question: str, k: int) -> List[str]:
    docs = vectordb.similarity_search(question, k=k)
    return [d.page_content for d in docs]


def should_refuse(context_chunks: List[str]) -> bool:
    joined = "\n\n".join(context_chunks).strip()
    # Simple, practical refusal rule:
    # if retrieval returns too little usable text, likely not in doc
    return len(joined) < settings.min_chars_context


def answer_question(question: str, context_chunks: List[str]) -> Tuple[str, str]:
    """
    Returns (final_answer, used_context)
    """
    context = "\n\n---\n\n".join(context_chunks).strip()

    if not context or should_refuse(context_chunks):
        return "I cannot find the answer to that question in the provided document.", context

    prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)

    resp: ChatResponse = chat(
        model=settings.ollama_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )

    text = (resp.message.get("content") or "").strip()
    # Extra safety: if model tries to answer vaguely without citing context, we still keep it.
    # But if it returns empty, refuse.
    if not text:
        text = "I cannot find the answer to that question in the provided document."

    return text, context
