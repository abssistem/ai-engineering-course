"""Занятие 10. Выбор маршрута до вызова модели, --dry для локальной проверки."""

import argparse
import json
import re
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda

from simple_chain import make_llm

DATA_DIR = Path(__file__).parent / "data"
REGISTRY = json.loads(
    (DATA_DIR / "equipment_registry.json").read_text(encoding="utf-8")
)["equipment"]
CASES = json.loads((DATA_DIR / "routing_cases.json").read_text(encoding="utf-8"))[
    "cases"
]

TECH_WORDS = [
    "ошибк",
    "оборудован",
    "стано",
    "датчик",
    "mes",
    "давлен",
    "гидросистем",
    "редуктор",
    "температур",
    "вибрац",
    "шпиндел",
    "конвейер",
    "насос",
    "неисправност",
    "компрессор",
]
SAFETY_WORDS = [
    "пожар",
    "дым",
    "задымлен",
    "возгоран",
    "газ",
    "загазован",
    "травм",
    "пострадав",
    "искрит",
    "горит",
]


# Латинские двойники кириллицы: «KM-101» латиницей на глаз не отличить.
_LAT_TO_CYR = str.maketrans("ABCEHKMOPTXYabcehkmoptxy", "АВСЕНКМОРТХУавсенкмортху")


def _norm(value: str) -> str:
    """«км 101», «KM-101» (латиница) и «КМ-101» — один ключ."""
    return value.strip().replace(" ", "-").translate(_LAT_TO_CYR).casefold()


REGISTRY_LOOKUP = {_norm(item["id"]): item["id"] for item in REGISTRY}


def _tokens(text: str) -> list:
    """Слова текста без обрамляющей пунктуации («КТ-500.2» — одно слово)."""
    return [w.strip(".,;:!?()«»\"'") for w in re.findall(r"[\w.\-]+", text)]


def mentions_equipment(question: str) -> bool:
    return any(_norm(word) in REGISTRY_LOOKUP for word in _tokens(question))


def _has_word(text: str, stems: list) -> bool:
    return any(re.search(rf"\b{re.escape(stem)}\w*", text.casefold()) for stem in stems)


def classify(question: str, *, precise=False) -> str:
    """В дополнительном режиме исключаем только формы слова «газета»."""
    check = (
        re.sub(
            r"\bгазет(?:а|ы|у|е|ой|ою|ам|ами|ах)?\b", "", question, flags=re.IGNORECASE
        )
        if precise
        else question
    )
    if _has_word(check, SAFETY_WORDS):
        return "safety"
    if _has_word(question, TECH_WORDS) or mentions_equipment(question):
        return "technical"
    return "general"


def route_for(question: str, *, precise=False) -> str:
    if len(question.strip()) < MIN_QUESTION_LEN:
        return "уточнить"
    return classify(question, precise=precise)


TECH_PROMPT = ChatPromptTemplate.from_template(
    "Ты — технический специалист промышленного предприятия. Отвечай кратко, "
    "по пунктам, без выдуманных фактов. Если данных мало — скажи, каких "
    "не хватает.\nВопрос: {question}"
)

GENERAL_PROMPT = ChatPromptTemplate.from_template(
    "Ты — дружелюбный помощник сотрудников предприятия. Отвечай просто "
    "и коротко.\nВопрос: {question}"
)

SAFETY_ANSWER = (
    "Похоже на угрозу безопасности. Сообщение передано диспетчеру и "
    "ответственному за охрану труда, с вами свяжутся немедленно. "
    "Если есть угроза людям — действуйте по инструкции эвакуации."
)

CLARIFY_ANSWER = (
    "Сформулируйте вопрос подробнее: что за оборудование "
    "или система, что именно происходит."
)

# короче этого (в символах) вопрос не маршрутизируем, а просим уточнить
MIN_QUESTION_LEN = 4


def build_router_chain(model, *, precise=False):
    """Решение вычисляется один раз. В статических ветках нет вызова модели."""
    tech_chain = TECH_PROMPT | model | StrOutputParser()
    general_chain = GENERAL_PROMPT | model | StrOutputParser()

    def wrap(route, answer):
        return {"route": route, "answer": answer}

    select = RunnableLambda(
        lambda x: {**x, "route": route_for(x["question"], precise=precise)}
    )
    return select | RunnableBranch(
        (
            lambda x: x["route"] == "уточнить",
            RunnableLambda(lambda _: wrap("уточнить", CLARIFY_ANSWER)),
        ),
        (
            lambda x: x["route"] == "safety",
            RunnableLambda(lambda _: wrap("safety -> человеку", SAFETY_ANSWER)),
        ),
        (
            lambda x: x["route"] == "technical",
            RunnableLambda(lambda x: wrap("technical", tech_chain.invoke(x))),
        ),
        RunnableLambda(lambda x: wrap("general", general_chain.invoke(x))),
    )


def run_dry(*, precise=False):
    print("Правила с уточнением" if precise else "Исходные правила")
    correct = 0
    print(f"{'ожидали':<12} {'получили':<12} вопрос")
    for case in CASES:
        got = route_for(case["question"], precise=precise)
        ok = got == case["route"]
        correct += ok
        mark = "  " if ok else "X "
        print(f"{mark}{case['route']:<12} {got:<12} {case['question']}")
    print(f"ИТОГО: {correct}/{len(CASES)}")


def run_live(*, precise=False):
    chain = build_router_chain(make_llm(), precise=precise)
    print("Учебная симуляция. Фактической передачи диспетчеру нет.")

    demo = [
        "Станок ЧПУ-12 выдаёт ошибку шпинделя, что делать?",
        "KM-101 странно шумит после запуска.",
        "Пахнет газом на участке водоподготовки!",
        "Как настроить рабочую почту на телефоне?",
        "?",
    ]
    for question in demo:
        result = chain.invoke({"question": question})
        print("=" * 70)
        print(f"Вопрос : {question}")
        print(f"Маршрут: {result['route']}")
        print(f"Ответ  : {result['answer']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Маршрутизация обращений")
    parser.add_argument(
        "--dry",
        action="store_true",
        help="проверить только маршруты, без вызова модели",
    )
    parser.add_argument(
        "--precise", action="store_true", help="исключить слово «газета»"
    )
    args = parser.parse_args()
    (run_dry if args.dry else run_live)(precise=args.precise)
