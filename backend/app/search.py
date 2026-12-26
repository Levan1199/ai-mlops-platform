import re
from functools import lru_cache
from pathlib import Path

from .database import list_risk_cards, replace_documents, search_documents

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
README_PATH = Path(__file__).resolve().parents[2] / "README.md"
MAX_CHUNK_CHARS = 800


@lru_cache(maxsize=1)
def get_embedding_model():
    # Imported here so the API and tests start fast when search is not used.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts):
    return get_embedding_model().encode(texts, normalize_embeddings=True).tolist()


def risk_card_chunks():
    return [
        (
            f"Risk card: {card['model_name']} v{card['model_version']}",
            f"Risk card for model {card['model_name']} version {card['model_version']}.\n"
            f"Intended use: {card['intended_use']}\n"
            f"Limitations: {card['limitations']}\n"
            f"Training data: {card['training_data']}\n"
            f"Metrics: {card['metrics']}",
        )
        for card in list_risk_cards()
    ]


def readme_chunks():
    text = README_PATH.read_text(encoding="utf-8")
    chunks = []

    # One section per heading, then split long sections by paragraph.
    for section in re.split(r"(?m)^(?=#{1,3} )", text):
        if not section.strip():
            continue

        heading, _, body = section.strip().partition("\n")
        heading = heading.lstrip("# ")
        current = ""

        for paragraph in body.split("\n\n"):
            if current and len(current) + len(paragraph) > MAX_CHUNK_CHARS:
                chunks.append((f"README: {heading}", f"{heading}\n{current.strip()}"))
                current = ""
            current += paragraph + "\n\n"

        if current.strip():
            chunks.append((f"README: {heading}", f"{heading}\n{current.strip()}"))

    return chunks


def rebuild_index():
    chunks = risk_card_chunks() + readme_chunks()
    embeddings = embed([content for _, content in chunks])
    replace_documents(
        [
            (source, content, embedding)
            for (source, content), embedding in zip(chunks, embeddings)
        ]
    )
    return len(chunks)


def search(question, limit=4):
    return search_documents(embed([question])[0], limit)