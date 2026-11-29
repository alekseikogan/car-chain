# poetry run python day5/3_vectors.py

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CARS = {
    "car1.txt": {
        "car_id": "toyota-camry-2020",
        "brand": "Toyota",
        "model": "Camry",
        "year": 2020,
    },
    "car2.txt": {
        "car_id": "volkswagen-golf-2018",
        "brand": "Volkswagen",
        "model": "Golf",
        "year": 2018,
    },
    "car3.txt": {
        "car_id": "mazda-cx5-2019",
        "brand": "Mazda",
        "model": "CX-5",
        "year": 2019,
    },
    "car4.txt": {
        "car_id": "skoda-octavia-scout-2021",
        "brand": "Skoda",
        "model": "Octavia Scout",
        "year": 2021,
    },
    "car5.txt": {
        "car_id": "hyundai-elantra-2017",
        "brand": "Hyundai",
        "model": "Elantra",
        "year": 2017,
    },
}

# Абзац короче лимита, поэтому один кусок — одна тема, один вектор.
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)


def load_chunks() -> list[Document]:
    chunks = []
    for filename, extra in CARS.items():
        loader = TextLoader(DATA_DIR / filename, encoding="utf-8")
        doc = loader.load()[0]
        doc.page_content = doc.page_content.strip()
        doc.metadata.update(extra)
        chunks.extend(SPLITTER.split_documents([doc]))
    return chunks


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = sum(a * a for a in left) ** 0.5
    norm_right = sum(b * b for b in right) ** 0.5
    return dot / (norm_left * norm_right)


def car_name(doc: Document) -> str:
    meta = doc.metadata
    return f"{meta['brand']} {meta['model']} {meta['year']}"


def preview(text: str, limit: int = 90) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit] + "..."


def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def rank(query_vector: list[float], chunks: list[Document], vectors: list[list[float]]) -> list[tuple[float, Document]]:
    scored = [
        (cosine(query_vector, vector), chunk)
        for vector, chunk in zip(vectors, chunks)
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def show_rank(scored: list[tuple[float, Document]], limit: int | None = None) -> None:
    rows = scored if limit is None else scored[:limit]
    for score, chunk in rows:
        print(f"{score:.3f}  {car_name(chunk)}  |  {preview(chunk.page_content)}")


def main() -> None:
    chunks = load_chunks()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])

    banner("1. ТЕКСТ СТАЛ ЧИСЛАМИ")
    sample = chunks[0]
    sample_vector = vectors[0]
    print(f"{car_name(sample)}")
    print(preview(sample.page_content, 140))
    print(f"длина вектора: {len(sample_vector)}")
    head = ", ".join(f"{value:.4f}" for value in sample_vector[:8])
    print(f"первые 8 чисел: {head}")

    banner("2. ПОХОЖИЙ СМЫСЛ — БЛИЗКИЕ ВЕКТОРА")
    fuel = embeddings.embed_query("какой расход бензина в городе")
    fuel_same = embeddings.embed_query("сколько литров на 100 км по городу")
    salon = embeddings.embed_query("цвет салона и подогрев сидений")
    print(f"расход vs литры на 100 км: {cosine(fuel, fuel_same):.3f}")
    print(f"расход vs салон:           {cosine(fuel, salon):.3f}")
    print("Ближе к 1 — смыслы ближе. Это косинус между двумя векторами.")

    banner("3. СРАВНЕНИЕ ЗАПРОСА СО ВСЕМИ КУСКАМИ")
    query = "какой расход бензина в городе"
    print("ЗАПРОС:", query)
    print()
    show_rank(rank(embeddings.embed_query(query), chunks, vectors))

    banner("4. ТО ЖЕ САМОЕ ДЕЛАЕТ VECTOR STORE")
    store = InMemoryVectorStore.from_documents(chunks, embeddings)
    print(f"в хранилище векторов: {len(store.store)}")
    print("ЗАПРОС:", query)
    print("k=3, хранилище само переводит вопрос в вектор и берёт три ближайших")
    print()
    for doc, score in store.similarity_search_with_score(query, k=3):
        print(f"{score:.3f}  {car_name(doc)}  |  {preview(doc.page_content)}")

    banner("5. ЗАПРОС ДРУГИМИ СЛОВАМИ")
    paraphrase = "дешёвые расходники и обслуживание дешевле немецких авто"
    print("ЗАПРОС:", paraphrase)
    print("В тексте Elantra нет слова «расходники», но есть дешёвые фильтры и колодки.")
    print()
    show_rank(rank(embeddings.embed_query(paraphrase), chunks, vectors), limit=3)

    print()
    vague = "чтобы зимой заезжать к дому по снегу и не цеплять днищем"
    print("РАЗМЫТЫЙ ЗАПРОС:", vague)
    print("Сходства сжались к 0.37, и первым вылез не тот кусок. Маленький разрыв — повод не доверять первому месту.")
    print()
    show_rank(rank(embeddings.embed_query(vague), chunks, vectors), limit=3)

    banner("6. ФИЛЬТР ПО METADATA РЕЖЕТ КАНДИДАТОВ ДО СРАВНЕНИЯ СМЫСЛА")
    fresh = "небольшой пробег и свежее состояние"
    print("ЗАПРОС:", fresh)
    print()
    print("без фильтра, k=3")
    for doc, score in store.similarity_search_with_score(fresh, k=3):
        print(f"{score:.3f}  {car_name(doc)}  |  {preview(doc.page_content)}")
    print()
    print("только year >= 2020")
    found = store.similarity_search_with_score(
        fresh,
        k=3,
        filter=lambda doc: doc.metadata["year"] >= 2020,
    )
    for doc, score in found:
        print(f"{score:.3f}  {car_name(doc)}  |  {preview(doc.page_content)}")


if __name__ == "__main__":
    main()
