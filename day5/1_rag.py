# poetry run python day5/1_rag.py

from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Поля, которых нет в файле. Загрузчик их не вычитает из текста.
CARS = {
    "car1.txt": {
        "car_id": "toyota-camry-2020",
        "brand": "Toyota",
        "model": "Camry",
        "year": 2020,
        "embedding": [],
    },
    "car2.txt": {
        "car_id": "volkswagen-golf-2018",
        "brand": "Volkswagen",
        "model": "Golf",
        "year": 2018,
        "embedding": [],
    },
    "car3.txt": {
        "car_id": "mazda-cx5-2019",
        "brand": "Mazda",
        "model": "CX-5",
        "year": 2019,
        "embedding": [],
    },
    "car4.txt": {
        "car_id": "skoda-octavia-scout-2021",
        "brand": "Skoda",
        "model": "Octavia Scout",
        "year": 2021,
        "embedding": [],
    },
    "car5.txt": {
        "car_id": "hyundai-elantra-2017",
        "brand": "Hyundai",
        "model": "Elantra",
        "year": 2017,
        "embedding": [],
    },
}

splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)
texts_to_embed = []
for filename, extra in CARS.items():
    loader = TextLoader(DATA_DIR / filename, encoding="utf-8")
    docs = loader.load()
    doc = docs[0]
    texts_to_embed.append(doc.page_content)
    # CARS[filename]["embedding"] = embeddings.embed_query(doc.page_content)
    # print(filename)
    # print("page_content:", doc.page_content)
    # print("metadata от загрузчика:", doc.metadata)
    # chunks = splitter.split_text(doc.page_content)
    # print("chunks:", len(chunks))
    # for chunk in chunks:
    #     print("---")
    #     print(chunk)
    #     print("---")


    # doc.metadata.update(extra)

    # print("metadata после добавления:", doc.metadata)
    print("------")

# for filename, extra in CARS.items():
#     print(filename)
#     print("embedding:", extra["embedding"][:5])
#     print("------")

embeddings = embeddings.embed_documents(texts_to_embed)
print(f'len embeddings: {len(embeddings)}')
print(f'type embeddings: {type(embeddings)}')
print(embeddings[0][:5])

# emb1 = CARS["car3.txt"]["embedding"]
# emb2 = CARS["car5.txt"]["embedding"]

# import numpy as np

# similarity = np.dot(emb1, emb2) / (
#     np.linalg.norm(emb1) * np.linalg.norm(emb2)
# )
# print(f'similarity: {similarity:.3f}')