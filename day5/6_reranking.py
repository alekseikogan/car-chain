# poetry run python day5/6_reranking.py

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_classic.retrievers import (
    ContextualCompressionRetriever
)
from langchain_cohere import CohereRerank

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
spiltter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)

ads = [
    Document(
        page_content=(
            "BMW 320d 2015 года с двигателем B47, дизель, пробег 140000 км, цена 14000 евро. "
            "Мотор 2.0 хорошо тянет по трассе и расходует около 5 литров. "
            "Коробка автомат переключается плавно, подвеска мягкая. "
            "Салон без прокуров, сервисная история есть, последний раз меняли масло и колодки. "
            "Минус: зимой долго греется, а турбина на таком пробеге уже требует проверки."
        ),
        metadata={"model": "BMW 320d", "year": 2015, "fuel": "diesel"},
    ),
    Document(
        page_content=(
            "BMW 320i 2016 года с двигателем B47, бензин, пробег 90000 км, цена 12000 евро. "
            "Мотор 2.0 бодрый в городе и расходует около 8 литров. "
            "Привод задний, коробка автомат. Кузов без окрасов, два владельца. "
            "Минус: расход выше дизеля, на трассе шумнее 320d."
        ),
        metadata={"model": "BMW 320i", "year": 2016, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "BMW 320xi 2017 года с двигателем B46, бензин, полный привод, пробег 110000 км, цена 13000 евро. "
            "Зимой устойчивее заднего привода. Расход около 9 литров. "
            "Коробка автомат, климат двухзонный. Минус: сложнее и дороже обслуживание полного привода."
        ),
        metadata={"model": "BMW 320xi", "year": 2017, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "Toyota Camry 2019 года, бензин, пробег 85000 км, цена 21000 евро. "
            "Двигатель 2.5 литра, вариатор работает плавно. Привод передний. "
            "Адаптивный круиз-контроль и камера кругового обзора. "
            "Минус: шумоизоляция арок слабовата на трассе."
        ),
        metadata={"model": "Toyota Camry", "year": 2019, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "Volkswagen Passat 2018 года, дизель, пробег 160000 км, цена 15000 евро. "
            "Мотор 2.0 TDI экономичный, расход около 4.5 литров по трассе. "
            "Робот DSG, недавно менялось сцепление и мехатроник. "
            "Минус: большой пробег и дорогой ремонт DSG при поломке."
        ),
        metadata={"model": "Volkswagen Passat", "year": 2018, "fuel": "diesel"},
    ),
    Document(
        page_content=(
            "Tesla Model 3 2021 года, электро, пробег 40000 км, цена 32000 евро. "
            "Запас хода около 430 км, зарядка до 80 процентов за полчаса. "
            "Автопилот, один владелец, батарея без деградации. "
            "Минус: зимой запас хода заметно падает."
        ),
        metadata={"model": "Tesla Model 3", "year": 2021, "fuel": "electric"},
    ),
    Document(
        page_content=(
            "Mercedes-Benz E200 2016 года, бензин, пробег 120000 км, цена 23000 евро. "
            "Двигатель 2.0 турбо, задний привод, пневмоподвеска мягкая. "
            "Кожаный салон, люк, матричные фары. "
            "Минус: обслуживание пневмоподвески дорогое."
        ),
        metadata={"model": "Mercedes-Benz E200", "year": 2016, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "Kia Sportage 2020 года, дизель, полный привод, пробег 70000 км, цена 24000 евро. "
            "Мотор 2.0 CRDi, автомат, кроссовер для семьи и зимы. "
            "Подогрев руля и сидений, большой багажник. "
            "Минус: жестковатая подвеска на мелких неровностях."
        ),
        metadata={"model": "Kia Sportage", "year": 2020, "fuel": "diesel"},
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

print("------ BM25Retriever ------")
from langchain_community.retrievers import BM25Retriever

bm25_retriever = BM25Retriever.from_documents(
    documents=chunks,
    k=4
)

vectore_retriever = vector_store.as_retriever(
    serch_type="similarity",
    search_kwargs={"k": 4}
)

from langchain_classic.retrievers import EnsembleRetriever
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vectore_retriever],
    weights=[0.5, 0.5],
    c=60
)


query_1 = "BMW 320d B47 "
# query_2 = "автомобиль с дизельным мотором"
# query_3 = "автомобиль с дорогим ремонтом"

from langchain_classic.retrievers.document_compressors import (
    DocumentCompressorPipeline,
    LLMChainExtractor,
)
from langchain_openai import ChatOpenAI

compressor = DocumentCompressorPipeline(
    transformers=[
        CohereRerank(model="rerank-multilingual-v3.0", top_n=2),      # 8 -> 2 лучших
        LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini")),  # режем лишние строки
    ]
)

compressor_retriever = ContextualCompressionRetriever(
    base_retriever=hybrid_retriever,
    base_compressor=compressor)

results = compressor_retriever.invoke(
    query_1
)

i = 1
for doc in results:
    print(f'{i}. {doc.metadata}')
    print(f'{i}. {doc.page_content}')
    print("-" * 100)
    i += 1