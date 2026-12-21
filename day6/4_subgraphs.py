from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.types import interrupt, Command, Overwrite, Send
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

ads = [
    Document(
        page_content=(
            "BMW 320d 2015 года с двигателем B47, дизель, пробег 140000 км, цена 14000 евро. "
            "Мотор 2.0 хорошо тянет по трассе и расходует около 5 литров. "
            "Коробка автомат переключается плавно, подвеска мягкая. "
            "Салон без прокуров, сервисная история есть, последний раз меняли масло и колодки. "
            "Минус: зимой долго греется, а турбина на таком пробеге уже требует проверки."
        ),
        metadata={"id": 1, "model": "BMW 320d", "year": 2015, "fuel": "diesel"},
    ),
    Document(
        page_content=(
            "BMW 320i 2016 года с двигателем B47, бензин, пробег 90000 км, цена 12000 евро. "
            "Мотор 2.0 бодрый в городе и расходует около 8 литров. "
            "Привод задний, коробка автомат. Кузов без окрасов, два владельца. "
            "Минус: расход выше дизеля, на трассе шумнее 320d."
        ),
        metadata={"id": 2, "model": "BMW 320i", "year": 2016, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "BMW 320xi 2017 года с двигателем B46, бензин, полный привод, пробег 110000 км, цена 13000 евро. "
            "Зимой устойчивее заднего привода. Расход около 9 литров. "
            "Коробка автомат, климат двухзонный. Минус: сложнее и дороже обслуживание полного привода."
        ),
        metadata={"id": 3, "model": "BMW 320xi", "year": 2017, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "Toyota Camry 2019 года, бензин, пробег 85000 км, цена 21000 евро. "
            "Двигатель 2.5 литра, вариатор работает плавно. Привод передний. "
            "Адаптивный круиз-контроль и камера кругового обзора. "
            "Минус: шумоизоляция арок слабовата на трассе."
        ),
        metadata={"id": 4, "model": "Toyota Camry", "year": 2019, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "Volkswagen Passat 2018 года, дизель, пробег 160000 км, цена 15000 евро. "
            "Мотор 2.0 TDI экономичный, расход около 4.5 литров по трассе. "
            "Робот DSG, недавно менялось сцепление и мехатроник. "
            "Минус: большой пробег и дорогой ремонт DSG при поломке."
        ),
        metadata={"id": 5, "model": "Volkswagen Passat", "year": 2018, "fuel": "diesel"},
    ),
    Document(
        page_content=(
            "Tesla Model 3 2021 года, электро, пробег 40000 км, цена 32000 евро. "
            "Запас хода около 430 км, зарядка до 80 процентов за полчаса. "
            "Автопилот, один владелец, батарея без деградации. "
            "Минус: зимой запас хода заметно падает."
        ),
        metadata={"id": 6, "model": "Tesla Model 3", "year": 2021, "fuel": "electric"},
    ),
    Document(
        page_content=(
            "Mercedes-Benz E200 2016 года, бензин, пробег 120000 км, цена 23000 евро. "
            "Двигатель 2.0 турбо, задний привод, пневмоподвеска мягкая. "
            "Кожаный салон, люк, матричные фары. "
            "Минус: обслуживание пневмоподвески дорогое."
        ),
        metadata={"id": 7, "model": "Mercedes-Benz E200", "year": 2016, "fuel": "petrol"},
    ),
    Document(
        page_content=(
            "Kia Sportage 2020 года, дизель, полный привод, пробег 70000 км, цена 24000 евро. "
            "Мотор 2.0 CRDi, автомат, кроссовер для семьи и зимы. "
            "Подогрев руля и сидений, большой багажник. "
            "Минус: жестковатая подвеска на мелких неровностях."
        ),
        metadata={"id": 8, "model": "Kia Sportage", "year": 2020, "fuel": "diesel"},
    ),
]


def merge_cars(left: list[dict], right: list[dict]) -> list[dict]:
    by_id: dict[int, dict] = {}
    for item in left + right:
        current = by_id.get(item["id"])
        if current is None or (current["source"] != "sql" and item["source"] == "sql"):
            by_id[item["id"]] = item
    return list(by_id.values())


class CarExpertInput(TypedDict):
    query: str


class CarExpertOutput(TypedDict):
    selected_car: dict | None
    reservation_id: int | None
    status: str | None

import operator
class CarExpertState(CarExpertInput, CarExpertOutput):
    ranked_cars: list[dict] | None


class CarExpertContext(TypedDict):
    user_id: int


class SearchState(TypedDict):
    """Для субграфа поиска"""
    query: str
    cars: Annotated[list[dict], merge_cars]
    ranked_cars: list[dict] | None
    analyses: Annotated[list[dict], operator.add]
    status: str | None


class ReservationState(TypedDict):
    """Для субграфа бронирования"""
    car_to_reserve: dict
    reservation_id: int | None
    status: str | None


# обрабатываем данные и создаем векторное хранилище
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
spiltter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)

chunks = spiltter.split_documents(ads)
print(f'количество документов до разбивки: {len(ads)}')
print(f'количество документов после разбивки: {len(chunks)}')

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="cars"
)

vectore_retriever = vector_store.as_retriever(
    serch_type="similarity",
    search_kwargs={"k": 3}
)


def sql_search(
    state: SearchState,
) -> dict:
    """Обычный sql поиск"""

    new_list_of_cars = []
    for car in ads:
        if car.metadata["model"] == state["query"]:
            car_to_add = {
                **car.metadata,
                "source": "sql",
            }
            new_list_of_cars.append(car_to_add)

    return {"cars": new_list_of_cars}


def vector_search(
    state: SearchState,
) -> dict:

    # векторный поиск
    founded_cars = vectore_retriever.invoke(state["query"])
    new_list_of_cars = []
    for car in founded_cars:
        new_list_of_cars.append(
            {
                **car.metadata,
                "source": "vector",
            }
        )

    return {"cars": new_list_of_cars}


def select_car(
    state: CarExpertState
) -> Command[Literal["reservation_node", "__end__"]]:
    """Выбор машины для покупки"""

    car_to_book = interrupt({
        "question": "Укажи id машины для брони",
        "cars": state["ranked_cars"]
    })

    try:
        target_id = int(car_to_book)
    except (TypeError, ValueError):
        return Command(
                update={
                    "status": "car_not_selected"
                },
                goto="__end__",
            )

    for car in state["ranked_cars"]:
        if car["id"] == target_id:
            # если нашел машину - записи в state и иди в проверку прав
            print("Выбрана машина с id:", target_id)
            return Command(
                update={
                    "selected_car": car,
                    "status": "car_selected"
                },
                goto="reservation_node",
            )

    return Command(
                update={"status": "car_not_selected"},
                goto=END,
            )


allowed_user_id_to_book = [1,2,3]


def check_user_permission(
    state: ReservationState,
    runtime: Runtime[CarExpertContext]
) -> Command[Literal["confirm", "__end__"]]:
    """Запись права в state"""

    if runtime.context["user_id"] in allowed_user_id_to_book:
        return Command(update={}, goto="confirm")
    else:
        return Command(
            update={
                "status": "forbidden"
            },
            goto=END,
            )


def confirm(
    state: ReservationState,
) -> Command[Literal["create_reservation", "__end__"]]:
    """Спрашивает про бронирование машины в базе"""

    ask_for_reserve = interrupt(
        {"question": f"Хотите забронировать автомобиль: {state['car_to_reserve']['model']}? (yes/no)"}
    )

    print("Получен ответ:", ask_for_reserve)
    res = True if ask_for_reserve.lower() == "yes" else False
    if res:
        return Command(update={}, goto="create_reservation")
    else:
        return Command(
            update={
                "status": "user_not_confirm"},
            goto=END)


reservations = dict()

def create_reservation(
    state: ReservationState,
    config: RunnableConfig,
):
    """Добавляет id в reservations"""
    thread_id = config["configurable"]["thread_id"]
    id_car_to_book = state["car_to_reserve"]["id"]
    key = (thread_id, id_car_to_book)
    if key not in reservations:
        trans_id = len(reservations) + 1
        reservations[key] = trans_id
    else:
        trans_id = reservations[key]
    return {
        "reservation_id": trans_id,
        "status": "reserved",
    }


def clear_state(state: CarExpertState):
    """Чистит state перед новым запуском"""

    return {
        "status": None,
        "reservation_id": None,
        "selected_car": None,
        "ranked_cars": [],
    }


class CarAnswer(TypedDict):
    risk: Literal["low", "medium", "high"]
    summary: str


class AnalyzeCarInput(TypedDict):
    car: dict


from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4o-mini")

structured_model = model.with_structured_output(CarAnswer)


def join_search(state: SearchState) -> Command[Literal["analyze_car", "__end__"]]:
    """Узел: ждёт оба поиска, ничего не меняет"""
    if state["cars"]:
        return Command(
            update={"status": "car_found"},
            goto=[Send("analyze_car", {"car": car}) for car in state["cars"]]
    )

    return Command(
                update={"status": "car_not_found"},
                goto=END,
            )


def analyze_car(state: AnalyzeCarInput):
    car = state.get('car')
    ad_text = next(
        (doc.page_content for doc in ads if doc.metadata["id"] == car["id"]),
        None,  # если не нашли, вернётся None, а не исключение StopIteration
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Ты эксперт автомобильного аукциона. Оцени риск покупки по объявлению: "
                "low, medium или high. Учитывай пробег, возраст, известные минусы. "
                "summary: 1-2 предложения на русском."
            )
        },
        {
            "role": "user",
            "content": f"Машина: {car}\n\nТекст объявления:\n{ad_text}"
        },
    ]
    result = structured_model.invoke(messages)
    return {
        "analyses": [
            {
                "id": car["id"],
                "risk": result["risk"],
                "summary": result["summary"]
            }
        ]
    }


RISK_ORDER = {"low": 0, "medium": 1, "high": 2}

def rank_car(state: SearchState):
    analyses_by_id = {a["id"]: a for a in state["analyses"]}

    merged = [{**car, **analyses_by_id[car["id"]]} for car in state["cars"]]

    ranked = sorted(
        merged,
        key=lambda c: (
            RISK_ORDER.get(c["risk"], len(RISK_ORDER)),  # 1) риск: low выше
            -c["year"],                                   # 2) при равном риске новее выше
        ),
    )
    return {"ranked_cars": ranked}


def continue_search(state: CarExpertState):
    if state["ranked_cars"]:
        return "select_car"
    return END


def reservation_node(state: CarExpertState):
    print("reservation_node start")
    result = reserv.invoke({
        "car_to_reserve": state["selected_car"],
    })

    return {
        "reservation_id": result.get("reservation_id"),
        "status": result.get("status"),
    }


# опишем граф
builder = StateGraph(
    CarExpertState,
    input_schema=CarExpertInput,
    output_schema=CarExpertOutput,
    context_schema=CarExpertContext,
)

# субграф поиска
search_subgraph = StateGraph(
    SearchState
)

# субграф брони
reservation_graph = StateGraph(
    ReservationState,
    context_schema=CarExpertContext,
)

# 1 - настраиваю субграф поиска
search_subgraph.add_edge(START, "vector_search")
search_subgraph.add_edge(START, "sql_search")
search_subgraph.add_node("vector_search", vector_search)
search_subgraph.add_node("sql_search", sql_search)
search_subgraph.add_node("analyze_car", analyze_car)
search_subgraph.add_node("rank_car", rank_car)
search_subgraph.add_node("join_search", join_search)

search_subgraph.add_edge(["vector_search", "sql_search"], "join_search")

search_subgraph.add_edge("analyze_car", "rank_car")
search_subgraph.add_edge("rank_car", END)

subgraph = search_subgraph.compile()

# Настройка главного графа
builder.add_node("clear_state", clear_state)
builder.add_node("search_subgraph", subgraph)
builder.add_node("select_car", select_car)
builder.add_node("reservation_node", reservation_node)

builder.add_edge(START, "clear_state")
builder.add_edge("clear_state", "search_subgraph")
builder.add_conditional_edges("search_subgraph", continue_search, ["select_car", END])

# 2 - настраиваю субграф резервации
reservation_graph.add_edge(START, "check_user_permission")
reservation_graph.add_node("check_user_permission", check_user_permission)
reservation_graph.add_node("confirm", confirm)
reservation_graph.add_node("create_reservation", create_reservation)
reservation_graph.add_edge("create_reservation", END)
reserv = reservation_graph.compile()

builder.add_edge("reservation_node", END)

graph = builder.compile(checkpointer=InMemorySaver())

config = {
    "configurable": {
        "thread_id": "user-123"
    }
}
global_context = CarExpertContext(user_id=1)

import time
max_concurrency = 1
def run(query: str, max_concurrency: int | None = None) -> None:
    run_config = {**config, "max_concurrency": max_concurrency} if max_concurrency else config

    start = time.perf_counter()
    result = graph.invoke({"query": query}, run_config, context=global_context)
    print(f"Поиск + анализ заняли {time.perf_counter() - start:.2f} с")

    while result.get("__interrupt__"):
        print("\n=== Встретили __interrupt__ ===")
        payload = result["__interrupt__"][0].value
        for car in payload.get("cars", []):
            print(f'id={car["id"]}  {car["model"]}  {car["year"]}  {car["fuel"]}  ({car["source"]})')
            print(f'risk={car["risk"]}, summary = {car["summary"]}')

        answer = input(payload["question"] + "\n> ")
        result = graph.invoke(Command(resume=answer), run_config, context=global_context)

    print("\nFINAL RESULT:", result)
    print("FULL STATE:", graph.get_state(run_config).values)


run("BMW 320i")      # выбери 2, ответь yes
run("Toyota Camry")  # введи 999
run("Toyota Camry")  # выбери 4, ответь no

# poetry run python day6/4_subgraphs.py