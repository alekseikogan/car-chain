# poetry run python day5/1_rag.py

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Поля, которых нет в файле. Загрузчик их не вычитает из текста.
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

splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)

for filename, extra in CARS.items():
    loader = TextLoader(DATA_DIR / filename, encoding="utf-8")
    docs = loader.load()
    doc = docs[0]

    # print(filename)
    print("page_content:", doc.page_content)
    # print("metadata от загрузчика:", doc.metadata)
    chunks = splitter.split_text(doc.page_content)
    print("chunks:", len(chunks))
    for chunk in chunks:
        print("---")
        print(chunk)
        print("---")


    # doc.metadata.update(extra)

    # print("metadata после добавления:", doc.metadata)
    print("------")
