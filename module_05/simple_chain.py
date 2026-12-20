"""
Занятие 9. Классификация обращения и выбор ветки ответа через LCEL.
Основной запуск использует учебную базу. Опции --hr и --live-rag
включают дополнительные эксперименты независимо друг от друга.
"""

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_gigachat.chat_models import GigaChat

from rag_stub import answer as rag_answer

load_dotenv(Path(__file__).parent.parent / ".env")

CATEGORIES = ["регламент", "доступ", "инцидент", "документация"]
REQUESTS = json.loads(
    (Path(__file__).parent / "data" / "requests.json").read_text(encoding="utf-8")
)["requests"]


def make_llm(max_tokens: int = 300) -> GigaChat:
    """Общий клиент для цепочек модуля."""
    credentials = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
    if not credentials:
        raise ValueError("В локальном .env отсутствует GIGACHAT_CREDENTIALS")
    return GigaChat(
        credentials=credentials,
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        base_url="https://api.giga.chat/v1",
        ca_bundle_file=os.getenv("GIGACHAT_CA_BUNDLE_FILE") or None,
        verify_ssl_certs=True,
        model="GigaChat-2",
        temperature=0.0,
        max_tokens=max_tokens,
    )


CLASSIFY_PROMPT = """Определи тип обращения сотрудника по его основной цели.
Ответь ОДНИМ словом без пояснений. Категории: регламент, доступ, инцидент, документация.
Порядок действий и сроки относятся к регламенту, описание поломки к инциденту.
Паспорт и свойства оборудования относятся к документации.
«Как согласовать перенос смены?» -> регламент
«Откройте мне журнал учёта в системе» -> доступ
«При запуске пресса появилась сильная вибрация» -> инцидент
«Где найти паспорт электродвигателя?» -> документация
Обращение: "{question}" ->"""

HR_PROMPT = CLASSIFY_PROMPT.replace(
    "инцидент, документация.", "инцидент, документация, кадры."
).replace(
    "Обращение:",
    "Вопросы об отпуске относятся к кадрам.\n«Как перенести отпуск?» -> кадры\nОбращение:",
)


def pick_category(raw: str, *, hr=False) -> str:
    """Берём первое название после метки, пропуская явное отрицание."""
    text = raw.casefold().rsplit("категория", 1)[-1]
    names = [*CATEGORIES, "кадры"] if hr else CATEGORIES
    for match in re.finditer(r"\b(?:" + "|".join(names) + r")\b", text):
        if not re.search(r'\bне\s+[«"“]*$', text[:match.start()]):
            return match.group()
    return "не определено"


def build_classify_chain(model, *, hr=False):
    parse = (lambda raw: pick_category(raw, hr=True)) if hr else pick_category
    return (
        ChatPromptTemplate.from_template(HR_PROMPT if hr else CLASSIFY_PROMPT)
        | model
        | StrOutputParser()
        | RunnableLambda(parse)
    )


ANSWER_PROMPTS = {
    "инцидент": (
        "Ты дежурный диспетчер промышленного предприятия. Поступило сообщение "
        "об инциденте:\n\"{question}\"\n"
        "Дай 2-3 коротких первых шага (безопасность людей, остановка оборудования, "
        "кого известить). Не выдумывай технических деталей, которых нет в сообщении. "
        "В конце сообщи, что заявка передана дежурному инженеру."
    ),
    "доступ": (
        "Ты ассистент службы ИТ промышленного предприятия. Поступила заявка "
        "на доступ:\n\"{question}\"\n"
        "Вежливо и коротко ответь: заявка зарегистрирована, доступ выдаётся после "
        "согласования руководителем подразделения. Уточни, какие данные нужны "
        "(ФИО, подразделение, система), если их нет в заявке."
    ),
}

# какие категории закрывает база знаний, а какие — генерация по промпту
RAG_CATEGORIES = ("регламент", "документация")

def rag_node(payload: dict, *, search=None) -> dict:
    """Отвечаем только при наличии источников."""
    result = (search or rag_answer)(payload["question"])
    return {
        "category": payload["category"],
        "answer": result["answer"],
        "sources": result["sources"],
        "action": "ответ" if result["sources"] else "специалисту",
    }


def generate_node(payload: dict, model) -> dict:
    """Ветка генерации: ответ по промпту категории. Источников у неё нет."""
    prompt = ChatPromptTemplate.from_template(ANSWER_PROMPTS[payload["category"]])
    chain = prompt | model | StrOutputParser()
    return {
        "category": payload["category"],
        "answer": chain.invoke({"question": payload["question"]}),
        "sources": [],
        "action": "специалисту",   # инцидент и доступ всегда закрывает человек
    }

def route_answer(payload: dict, model, *, search=None, hr=False) -> dict:
    """Неизвестный тип и кадровый шаблон не требуют повторной генерации."""
    category = payload["category"]
    if category in RAG_CATEGORIES:
        return rag_node(payload, search=search)
    if category in ANSWER_PROMPTS:
        return generate_node(payload, model)
    if hr and category == "кадры":
        return {
            "category": category,
            "sources": [],
            "action": "ответ",
            "answer": "По вопросам оформления отпуска обратитесь в отдел кадров.",
        }
    return {
        "category": category,
        "sources": [],
        "action": "специалисту",
        "answer": "Не удалось определить тип обращения — передаю оператору.",
    }


def build_full_chain(model, *, search=None, hr=False):
    """Передаём исходный вопрос и результат классификации в одну ветку."""
    return {
        "category": build_classify_chain(model, hr=hr),
        "question": RunnableLambda(lambda x: x["question"]),
    } | RunnableLambda(lambda payload: route_answer(payload, model, search=search, hr=hr))


def live_search(question: str) -> dict:
    """У модуля 4 sources описывает выдачу даже при отказе после генерации."""
    from rag_adapter import answer, rag_assistant

    result = answer(question)
    if result["answer"].strip() == rag_assistant.REFUSAL_TEXT:
        return {"answer": result["answer"], "sources": []}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr", action="store_true", help="включить шаблон отдела кадров")
    parser.add_argument("--live-rag", action="store_true", help="искать в индексе модуля 4")
    args = parser.parse_args()
    search = live_search if args.live_rag else rag_answer
    chain = build_full_chain(make_llm(), search=search, hr=args.hr)
    for req in REQUESTS:
        result = chain.invoke({"question": req["text"]})
        print("=" * 70)
        print(f"Обращение : {req['text']}")
        print(f"Категория : {result['category']}")
        print(f"Действие  : {result['action']}")
        print(f"Ответ     : {result['answer']}")
        print(f"Источники : {', '.join(result['sources']) or '—'}")


if __name__ == "__main__":
    main()
