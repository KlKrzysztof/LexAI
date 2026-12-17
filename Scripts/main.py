
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz
import numpy as np
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ============================================================
# KONFIGURACJA
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = PROJECT_DIR / "Database" / "kodeks_cywilny.pdf"

MODEL_NAME = "intfloat/multilingual-e5-small"

MAX_CHUNK_CHARS = 1400
CHUNK_OVERLAP_CHARS = 180
DEFAULT_RESULTS = 8


# ============================================================
# STRUKTURA DANYCH
# ============================================================

@dataclass
class LegalChunk:
    article: str
    text: str
    page: int


# ============================================================
# TOKENIZACJA
# ============================================================

def tokenize(text: str) -> List[str]:

    return re.findall(
        r"[0-9A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+",
        text.lower()
    )


# ============================================================
# DZIELENIE TEKSTU NA FRAGMENTY
# ============================================================

def split_long_text(
    text: str,
    max_chars: int,
    overlap: int
) -> List[str]:

    text = re.sub(r"\s+", " ", text).strip()

    if len(text) <= max_chars:
        return [text] if text else []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + max_chars, len(text))

        if end < len(text):

            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("; ", start, end),
                text.rfind(", ", start, end)
            )

            if boundary > start + int(max_chars * 0.6):
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


# ============================================================
# ODCZYT PDF
# ============================================================

def extract_pdf_pages(pdf_path: Path):

    pages = []

    with fitz.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text", sort=True)

            if text.strip():
                pages.append((page_number, text))

    return pages


# ============================================================
# PARSOWANIE KODEKSU CYWILNEGO
# ============================================================

def build_legal_chunks(pdf_path: Path) -> List[LegalChunk]:

    pages = extract_pdf_pages(pdf_path)

    if not pages:
        raise ValueError(
            "Nie udało się odczytać tekstu z PDF. "
            "Plik może być skanem wymagającym OCR."
        )

    full_text_parts = []
    page_starts = []
    current_offset = 0

    for page_number, page_text in pages:

        page_starts.append((current_offset, page_number))

        full_text_parts.append(page_text)

        current_offset += len(page_text) + 1

    full_text = "\n".join(full_text_parts)

    # Rozpoznawanie nagłówków artykułów.

    article_pattern = re.compile(
        r"(?m)^[ \t]*Art\.\s*(\d+[a-zA-Z]?)\s*\.?"
    )

    matches = list(article_pattern.finditer(full_text))

    # Wariant awaryjny dla PDF-ów z nietypowym formatowaniem.

    if not matches:

        article_pattern = re.compile(
            r"(?<!\w)Art\.\s*(\d+[a-zA-Z]?)\s*\."
        )

        matches = list(article_pattern.finditer(full_text))

    if not matches:

        raise ValueError(
            "Nie rozpoznano nagłówków artykułów. "
            "Sprawdź strukturę PDF."
        )

    chunks = []

    for index, match in enumerate(matches):

        article_number = match.group(1)

        body_start = match.start()

        if index + 1 < len(matches):
            body_end = matches[index + 1].start()
        else:
            body_end = len(full_text)

        article_text = full_text[body_start:body_end].strip()

        article_text = re.sub(
            r"[ \t]+\n",
            "\n",
            article_text
        )

        article_text = re.sub(
            r"\n{3,}",
            "\n\n",
            article_text
        )

        # Ustalenie strony PDF.

        page_number = 1

        for offset, candidate_page in page_starts:

            if offset <= body_start:
                page_number = candidate_page
            else:
                break

        # Podział długich artykułów.

        article_pieces = split_long_text(
            article_text,
            MAX_CHUNK_CHARS,
            CHUNK_OVERLAP_CHARS
        )

        for piece in article_pieces:

            chunks.append(
                LegalChunk(
                    article=article_number,
                    text=piece,
                    page=page_number
                )
            )

    return chunks


# ============================================================
# MODEL EMBEDDINGOWY
# ============================================================

@st.cache_resource(show_spinner="Wczytuję model wyszukiwania...")
def load_embedding_model(model_name: str):

    return SentenceTransformer(
        model_name,
        device="cpu"
    )


# ============================================================
# BUDOWANIE INDEKSU
# ============================================================

@st.cache_resource(
    show_spinner="Odczytuję PDF i buduję indeks wyszukiwania..."
)
def load_search_index(
    pdf_path_string: str,
    pdf_mtime: float,
    model_name: str
):

    chunks = build_legal_chunks(
        Path(pdf_path_string)
    )

    model = load_embedding_model(model_name)

    # E5 wymaga prefiksu passage dla dokumentów.

    passages = [
        f"passage: {chunk.text}"
        for chunk in chunks
    ]

    embeddings = model.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32
    )

    # Indeks tekstowy BM25.

    tokenized_corpus = [
        tokenize(chunk.text)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return chunks, embeddings, bm25


# ============================================================
# WYSZUKIWANIE
# ============================================================

def search(
    query,
    chunks,
    embeddings,
    bm25,
    model,
    limit
):

    query_embedding = model.encode(
        [f"query: {query}"],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]

    # Wyszukiwanie semantyczne.

    semantic_scores = np.dot(
        embeddings,
        query_embedding
    )

    # Wyszukiwanie tekstowe.

    lexical_scores = np.asarray(
        bm25.get_scores(tokenize(query)),
        dtype=float
    )

    # Normalizacja wyników.

    def normalize(scores):

        minimum = float(scores.min()) if len(scores) else 0.0
        maximum = float(scores.max()) if len(scores) else 0.0

        if maximum - minimum < 1e-12:
            return np.zeros_like(scores, dtype=float)

        return (
            (scores - minimum)
            / (maximum - minimum)
        )

    semantic_norm = normalize(semantic_scores)
    lexical_norm = normalize(lexical_scores)

    # Wyszukiwanie hybrydowe.

    combined_scores = (
        0.65 * semantic_norm
        + 0.35 * lexical_norm
    )

    results = []

    ranked_indices = np.argsort(combined_scores)[::-1]

    for idx in ranked_indices:

        if len(results) >= limit:
            break

        if combined_scores[idx] <= 0:
            continue

        results.append({
            "chunk": chunks[int(idx)],
            "score": float(combined_scores[idx]),
            "semantic": float(semantic_norm[idx]),
            "lexical": float(lexical_norm[idx])
        })

    return results


# ============================================================
# INTERFEJS STREAMLIT
# ============================================================

st.set_page_config(
    page_title="LexAI – Kodeks cywilny",
    page_icon="⚖️",
    layout="wide"
)

st.title("LexAI – wyszukiwarka Kodeksu cywilnego")

st.caption(
    "Lokalna wyszukiwarka przepisów. "
    "Aplikacja wyszukuje fragmenty tekstu "
    "i nie generuje porad ani interpretacji prawnych."
)


# ============================================================
# SPRAWDZENIE PLIKU PDF
# ============================================================

if not PDF_PATH.exists():

    st.error(
        f"Nie znaleziono pliku PDF: {PDF_PATH}. "
        "Umieść kodeks_cywilny.pdf w katalogu Database."
    )

    st.stop()


# ============================================================
# PANEL BOCZNY
# ============================================================

with st.sidebar:

    st.header("Ustawienia")

    result_count = st.slider(
        "Liczba wyników",
        min_value=3,
        max_value=20,
        value=DEFAULT_RESULTS
    )

    st.markdown("---")

    st.caption("Źródło: Database/kodeks_cywilny.pdf")

    st.caption(f"Model: {MODEL_NAME}")

    st.caption("Obliczenia embeddingów: CPU")


# ============================================================
# INICJALIZACJA WYSZUKIWARKI
# ============================================================

try:

    chunks, embeddings, bm25 = load_search_index(
        str(PDF_PATH),
        PDF_PATH.stat().st_mtime,
        MODEL_NAME
    )

    embedding_model = load_embedding_model(
        MODEL_NAME
    )

except Exception as error:

    st.error(
        f"Nie udało się przygotować indeksu: {error}"
    )

    st.info(
        "Pierwsze uruchomienie wymaga internetu "
        "do pobrania modelu. Jeżeli PDF jest skanem, "
        "będzie potrzebne OCR."
    )

    st.stop()


st.sidebar.success(
    f"Zaindeksowano {len(chunks)} fragmentów."
)


# ============================================================
# HISTORIA CZATU
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


def render_results(results):

    for result in results:

        chunk = result["chunk"]

        title = (
            f"Art. {chunk.article} KC "
            f"· strona PDF {chunk.page} "
            f"· trafność {result['score']:.2f}"
        )

        with st.expander(title, expanded=True):

            st.write(chunk.text)

            st.caption(
                f"Semantyczne: {result['semantic']:.2f} "
                f"| tekstowe: {result['lexical']:.2f}"
            )


# Wyświetlenie wcześniejszych wiadomości.

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            render_results(message["results"])


# ============================================================
# OBSŁUGA NOWEGO ZAPYTANIA
# ============================================================

if prompt := st.chat_input(
    "Np. Kto odpowiada za wyrządzenie szkody?"
):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Wyszukuję powiązane przepisy..."):

            results = search(
                prompt,
                chunks,
                embeddings,
                bm25,
                embedding_model,
                result_count
            )

        if results:

            st.markdown(
                f"Znalezione fragmenty: **{len(results)}**"
            )

            render_results(results)

        else:

            st.warning(
                "Nie znaleziono dopasowań. "
                "Spróbuj użyć innych słów lub podać numer artykułu."
            )

    st.session_state.messages.append({
        "role": "assistant",
        "results": results
    })
