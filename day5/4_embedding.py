# poetry run python day5/4_embedding.py
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
import numpy as np

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

texts = [
    "BMW 320d оснащён дизельным двигателем объёмом 2.0 литра.",
    "BMW имеет дизельный мотор объёмом два литра.",
    "Сегодня солнечная погода, температура воздуха 25 градусов."
]

embed_texts = embedding_model.embed_documents(texts)

# def cosine_similarity(a, b):
#     a = np.array(a)
#     b = np.array(b)

#     return np.dot(a, b) / (
#         np.linalg.norm(a) * np.linalg.norm(b)
#     )

# print(cosine_similarity(embed_texts[0], embed_texts[1]))
# print(cosine_similarity(embed_texts[0], embed_texts[2]))
# print(cosine_similarity(embed_texts[1], embed_texts[2]))

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

ads = [
    Document(
        page_content=(
            "BMW 320d 2015 года, дизель, пробег 140000 км, цена 14000 евро. "
            "Мотор 2.0 хорошо тянет по трассе и расходует около 5 литров. "
            "Коробка автомат переключается плавно, подвеска мягкая. "
            "Салон без прокуров, сервисная история есть, последний раз меняли масло и колодки. "
            "Минус: зимой долго греется, а турбина на таком пробеге уже требует проверки."
        ),
        metadata={"model": "BMW 320d", "year": 2015, "fuel": "diesel"},
    ),
    Document(
        page_content=(
            "BMW 320i 2016 года, бензин, пробег 90000 км, цена 12000 евро. "
            "Мотор 2.0 бодрый в городе и расходует около 8 литров. "
            "Привод задний, коробка автомат. Кузов без окрасов, два владельца. "
            "Минус: расход выше дизеля, на трассе шумнее 320d."
        ),
        metadata={"model": "BMW 320i", "year": 2016, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "BMW 320xi 2017 года, бензин, полный привод, пробег 110000 км, цена 13000 евро. "
            "Зимой устойчивее заднего привода. Расход около 9 литров. "
            "Коробка автомат, климат двухзонный. Минус: сложнее и дороже обслуживание полного привода."
        ),
        metadata={"model": "BMW 320xi", "year": 2017, "fuel": "petrol"},
    ),
]

store = InMemoryVectorStore.from_documents(
    ads,
    embedding_model
)

query = "нужна машина BMW 320 с дизельным двигателем объёмом 2 литра"
# results = store.similarity_search(
#     query,
#     k=2,
#     # filter=lambda doc: doc.metadata.get("fuel") == "diesel"
# )

# print(f'type results: {type(results)}')
# print(f'len results: {len(results)}')
# print(results)

retriever = store.as_retriever(search_kwargs={"k": 2})

res = retriever.invoke(query)
print(f'type res: {type(res)}')
print(f'len res: {len(res)}')
for doc in res:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 100)