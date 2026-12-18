from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.types import interrupt, Command, Overwrite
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


class CarExpertState(CarExpertInput, CarExpertOutput):
    cars: Annotated[list[dict], merge_cars]
    allowed: bool | None
    approved: bool | None


class CarExpertContext(TypedDict):
    user_id: int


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
    state: CarExpertState,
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
    state: CarExpertState,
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
):
    """Выбор машины для покупки"""

    car_to_book = interrupt({
        "question": "Укажи id машины для брони",
        "cars": state["cars"]
    })

    try:
        target_id = int(car_to_book)
    except (TypeError, ValueError):
        return {"status": "car_not_selected"}

    print("Выбрана машина с id:", target_id)

    for car in state["cars"]:
        if car["id"] == target_id:
            return {
                "selected_car": car,
                "status": "car_selected"
            }

    return {"status": "car_not_selected"}


allowed_user_id_to_book = [1,2,3]


def check_user_permission(
    state: CarExpertState,
    runtime: Runtime[CarExpertContext]
):
    """Запись права в state"""
    allowed = runtime.context["user_id"] in allowed_user_id_to_book
    if allowed:
        return {
            "allowed": allowed,
        }
    else:
        return {
            "allowed": allowed,
            "status": "forbidden"
        }


def route_after_permission(state: CarExpertState):
    """Проверка стейта что там написала проверка прав"""
    return "yes" if state["allowed"] else "no"


def confirm(
    state: CarExpertState,
):
    """Спрашивает про бронирование машины в базе"""

    ask_for_reserve = interrupt(
        {"question": f"Хотите забронировать автомобиль: {state['selected_car']['model']}? (yes/no)"}
    )

    print("Получен ответ:", ask_for_reserve)
    res = True if ask_for_reserve.lower() == "yes" else False

    if res:
        return {"approved": res}
    else:
        return {
            "approved": res,
            "status": "user_not_confirm"
        }


def route_after_confirm(state: CarExpertState):
    """Если юзер выбрал купить, то запускает процесс бронирования"""
    return "yes" if state["approved"] else "no"


reservations = dict()

def create_reservation(
    state: CarExpertState,
    config: RunnableConfig,
):
    """Добавляет id в reservations"""
    thread_id = config["configurable"]["thread_id"]
    id_car_to_book = state["selected_car"]["id"]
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


def check_selected_car(state: CarExpertState) -> bool:
    """Роутер: выбрана ли машина"""
    return state.get("selected_car") is not None


def clear_state(state: CarExpertState):
    """Чистит state перед новым запуском"""

    return {
        "cars": Overwrite([]),
        "status": None,
        "reservation_id": None,
        "selected_car": None,
        "allowed": None,
        "approved": None,
    }


# опишем граф
builder = StateGraph(
    CarExpertState,
    input_schema=CarExpertInput,
    output_schema=CarExpertOutput,
    context_schema=CarExpertContext,
)

builder.add_node("clear_state", clear_state)
builder.add_node("vector_search", vector_search)
builder.add_node("sql_search", sql_search)
builder.add_node("select_car", select_car)

builder.add_edge(START, "clear_state")
builder.add_edge("clear_state", "vector_search")
builder.add_edge("clear_state", "sql_search")

builder.add_edge(["vector_search", "sql_search"], "select_car")

builder.add_node("create_reservation", create_reservation)
builder.add_node("check_user_permission", check_user_permission)
builder.add_node("confirm", confirm)

builder.add_conditional_edges(
    "select_car",
    check_selected_car,
    path_map={
        True: "check_user_permission",
        False: END,
    },
)

builder.add_conditional_edges(
    "check_user_permission",
    route_after_permission,
    path_map={
        "yes": "confirm",
        "no": END,
    },
)

builder.add_conditional_edges(
    "confirm",
    route_after_confirm,
    path_map={
        "yes": "create_reservation",
        "no": END,
    },
)

builder.add_edge("create_reservation", END)

graph = builder.compile(checkpointer=InMemorySaver())

config = {
    "configurable": {
        "thread_id": "user-123"
    }
}
global_context = CarExpertContext(user_id=1)

# result = graph.invoke(
#     {"query": "Toyota Camry"},
#     config,
#     context=global_context
# )
#
# while result.get("__interrupt__"):
#     print("\n=== Встретили __interrupt__ ===")
#     payload = result["__interrupt__"][0].value
#     for car in payload.get("cars", []):
#         print(f'id={car["id"]}  {car["model"]}  {car["year"]}  {car["fuel"]}  ({car["source"]})')
#     answer = input(payload["question"] + "\n> ")
#     result = graph.invoke(Command(resume=answer), config, context=global_context)
#
# print("\nFINAL RESULT:")
# print(result)

def run(query: str) -> None:
    print(f"\n########## НОВЫЙ ПОИСК: {query} ##########")
    result = graph.invoke({"query": query}, config, context=global_context)

    while result.get("__interrupt__"):
        print("\n=== Встретили __interrupt__ ===")
        payload = result["__interrupt__"][0].value
        for car in payload.get("cars", []):
            print(f'id={car["id"]}  {car["model"]}  {car["year"]}  {car["fuel"]}  ({car["source"]})')
        answer = input(payload["question"] + "\n> ")
        result = graph.invoke(Command(resume=answer), config, context=global_context)

    print("\nFINAL RESULT:", result)
    print("FULL STATE:", graph.get_state(config).values)


run("BMW 320i")      # выбери 2, ответь yes
run("Toyota Camry")  # введи 999
run("Toyota Camry")  # выбери 4, ответь no

# poetry run python day6/1_state_context.py