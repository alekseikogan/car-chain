# poetry run python day5/5_retrievers.py

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
spiltter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)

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

chunks = spiltter.split_documents(ads)
print(f'количество дкументов до разбивки: {len(ads)}')
print(f'количество дкументов после разбивки: {len(chunks)}')

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="cars"
)

# Similarity Search
query = "Какие повреждения встречаются у автомобилей?"
similarity_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

print("------ Similarity Search ------")
results = similarity_retriever.invoke(query)
print(f'type results: {type(results)}')
print(f'len results: {len(results)}')
for doc in results:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 100)

# mmr_retriever
print("------ mmr_retriever ------")
mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 2,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

results = mmr_retriever.invoke(query)
print(f'type results: {type(results)}')
print(f'len results: {len(results)}')
for doc in results:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 100)
