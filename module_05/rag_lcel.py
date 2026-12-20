"""Занятие 10. Диалог с окном истории и поиском по отдельному вопросу."""

import argparse

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from rag_stub import answer as rag_answer
from simple_chain import make_llm

WINDOW = 6

DIALOG = [
    "Что случилось с насосом НМ-205?",
    "А какая у него производительность?",
    "В какой срок должны устраняться критичные неисправности таких насосов?",
]


def trim_history(history: list, max_messages: int = WINDOW) -> list:
    """Возвращает копию окна без начальных ответов, потерявших свой вопрос."""
    if max_messages <= 0:
        return []
    recent = history[-max_messages:]
    start = 0
    while start < len(recent) and isinstance(recent[start], AIMessage):
        start += 1
    return recent[start:]


CONDENSE_SYSTEM = (
    "Перепиши последнее сообщение инженера как самостоятельный вопрос для поиска. "
    "Замени местоимения и отсылки конкретным названием оборудования и его кодом из истории. "
    "Сохрани исходные термины и смысл, не добавляй факты и не отвечай на вопрос. "
    "Если вопрос уже самодостаточен, оставь его без изменений. "
    "Верни ТОЛЬКО вопрос одной строкой без пояснений и кавычек."
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONDENSE_SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


def build_condense_chain(model):
    return CONDENSE_PROMPT | model | StrOutputParser()


def dialog_step(question: str, history: list, model) -> dict:
    """В базу передаётся только самостоятельный вопрос."""
    recent = trim_history(history)
    standalone = question
    if recent:
        standalone = build_condense_chain(model).invoke(
            {"history": recent, "question": question}
        ).strip()
    return {**rag_answer(standalone), "standalone": standalone}


def run_dialog():
    llm = make_llm(max_tokens=200)
    history = []

    for question in DIALOG:
        print("=" * 70)
        print(f"Инженер : {question}")
        step = dialog_step(question, history, llm)
        if step["standalone"] != question:
            print(f"          (переформулировано: «{step['standalone']}»)")
        print(f"Ассистент: {step['answer']}")
        print(f"Источники: {', '.join(step['sources']) or '— нет'}")

        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=step["answer"]))
        history = trim_history(history, max_messages=WINDOW)


# ====================================================================
#  ЗАМЕР: как растёт история без окна и с окном (локально, без модели)
# ====================================================================

def run_stats():
    """Считает объём истории в символах на длинном диалоге.

    Ответы берутся из rag_stub, модель не вызывается — замер можно
    запускать без ключей и сети. Токенов
    у GigaChat примерно вдвое-втрое меньше, чем символов русского
    текста, порядок роста тот же.
    """
    questions = [
        "Что случилось с насосом НМ-205?",
        "Какая производительность у насоса НМ-205?",
        "В какой срок устраняются критичные неисправности насосов?",
        "В каком журнале ведётся учёт текущего контроля насосов?",
        "Какая производительность у конвейера КМ-101?",
        "Какие типовые неисправности у пресса П-7?",
        "Как часто проводится проверка знаний у персонала?",
        "В какой срок нужно сообщить об инциденте?",
        "За какое время комиссия оценивает степень опасности инцидента?",
        "Что случилось с реле давления насоса НМ-205?",
    ]

    def size(messages: list) -> int:
        return sum(len(m.content) for m in messages)

    full, windowed = [], []
    print(f"{'шаг':>3} | {'история целиком':>16} | {'окно ' + str(WINDOW):>10}")
    print("-" * 40)
    for i, q in enumerate(questions, 1):
        result = rag_answer(q)
        for h in (full, windowed):
            h.append(HumanMessage(content=q))
            h.append(AIMessage(content=result["answer"]))
        windowed[:] = trim_history(windowed, max_messages=WINDOW)
        print(f"{i:>3} | {size(full):>13} с. | {size(windowed):>7} с.")

    print("-" * 40)
    print(f"История целиком копится бесконечно, окно {WINDOW} выходит на полку:")
    print("в каждый запрос уезжает не больше трёх последних пар реплик.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Диалог с памятью поверх RAG")
    parser.add_argument("--stats", action="store_true",
                        help="локальный замер роста истории (без ключей и сети)")
    args = parser.parse_args()
    run_stats() if args.stats else run_dialog()
