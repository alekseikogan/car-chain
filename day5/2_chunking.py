# poetry run python day5/2_chunking.py

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_experimental.text_splitter import SemanticChunker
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

# Мелкий лимит режет фразу посередине. Ноль overlap не оставляет её в соседнем куске.
SMALL = RecursiveCharacterTextSplitter(chunk_size=160, chunk_overlap=0)

# Абзацы в объявлениях короче 400 символов, поэтому кусок чаще совпадает с абзацем.
BY_PARAGRAPH = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

# Родитель — около двух абзацев. Ребёнок — кусок, по которому ищем.
PARENT = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=50)
CHILD = RecursiveCharacterTextSplitter(chunk_size=180, chunk_overlap=20)


def load_ads() -> list[Document]:
    ads = []
    for filename, extra in CARS.items():
        loader = TextLoader(DATA_DIR / filename, encoding="utf-8")
        doc = loader.load()[0]
        doc.page_content = doc.page_content.strip()
        doc.metadata.update(extra)
        ads.append(doc)
    return ads


def car_name(doc: Document) -> str:
    meta = doc.metadata
    return f"{meta['brand']} {meta['model']} {meta['year']}"


def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def show_chunks(chunks: list[Document]) -> None:
    for index, chunk in enumerate(chunks, 1):
        print(f"[{index}] {len(chunk.page_content)} символов")
        print(chunk.page_content)
        print()


def show_split(splitter: RecursiveCharacterTextSplitter, ads: list[Document]) -> None:
    for ad in ads:
        chunks = splitter.split_documents([ad])
        print(f"--- {car_name(ad)} | кусков: {len(chunks)}")
        show_chunks(chunks)


def show_parent_tree(ad: Document) -> None:
    parents = PARENT.split_documents([ad])
    print(f"{car_name(ad)} | родителей: {len(parents)}")
    for parent_index, parent in enumerate(parents, 1):
        children = CHILD.split_documents([parent])
        print()
        print(f"РОДИТЕЛЬ {parent_index} | {len(parent.page_content)} символов")
        print(parent.page_content)
        print(f"  детей внутри: {len(children)}")
        for child_index, child in enumerate(children, 1):
            print(f"  ребенок {child_index} | {len(child.page_content)} символов")
            print(f"  {child.page_content}")


def main() -> None:
    ads = load_ads()
    camry = ads[0]

    banner("ИСХОДНЫЕ ОБЪЯВЛЕНИЯ")
    for ad in ads:
        print(f"{car_name(ad)} | {len(ad.page_content)} символов | {ad.metadata['car_id']}")

    banner("1. RECURSIVE, МЕЛКИЕ КУСКИ — Camry, chunk_size=160, overlap=0")
    print("Лимит меньше абзаца, поэтому фраза рвется. Искать по такому куску плохо.")
    print()
    show_chunks(SMALL.split_documents([camry]))

    banner("2. RECURSIVE ПО АБЗАЦАМ — все машины, chunk_size=400, overlap=50")
    print("Сплиттер сначала режет по пустой строке. Абзац короче лимита и остается целым.")
    print()
    show_split(BY_PARAGRAPH, ads)

    banner("3. SEMANTIC — все машины, percentile=70, min_chunk_size=200")
    print("Режет не по длине, а там, где соседние предложения расходятся по смыслу.")
    print("Порог 70 пропускает только заметный скачок. Куски короче 200 символов склеиваются с соседним.")
    print()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    semantic = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70,
        min_chunk_size=200,
    )
    for ad in ads:
        chunks = semantic.split_documents([ad])
        print(f"--- {car_name(ad)} | кусков: {len(chunks)}")
        show_chunks(chunks)

    banner("4. PARENT DOCUMENT — дерево Camry, потом поиск по всему каталогу")
    print("В индекс кладутся дети. На вопрос наружу отдается родитель.")
    print()
    show_parent_tree(camry)

    vectorstore = InMemoryVectorStore(embeddings)
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=InMemoryStore(),
        child_splitter=CHILD,
        parent_splitter=PARENT,
        search_kwargs={"k": 1},
    )
    retriever.add_documents(ads)

    queries = [
        "Что показал толщиномер и был ли кузов после ДТП?",
        "Где сколы на капоте и дорого ли обслуживать автомобиль?",
    ]
    for query in queries:
        print()
        print("-" * 72)
        print("ВОПРОС:", query)
        child, score = vectorstore.similarity_search_with_score(query, k=1)[0]
        parent = retriever.invoke(query)[0]
        print(f"НАЙДЕННЫЙ РЕБЕНОК | {car_name(child)} | {len(child.page_content)} символов | схожесть {score:.3f}")
        print(child.page_content)
        print()
        print(f"ОТДАННЫЙ РОДИТЕЛЬ | {car_name(parent)} | {len(parent.page_content)} символов")
        print(parent.page_content)


if __name__ == "__main__":
    main()
