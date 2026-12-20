"""
Модуль 1 — параметры LLM-запроса, подсчёт токенов и резервный провайдер.

Что делает этот файл:
  call_gigachat(...)   спрашивает GigaChat  — основной провайдер
  call_huggingface(...) спрашивает HuggingFace — резервный провайдер
  ask_llm(...)         решает, кого спросить, и меряет время ответа

Занятие 2: меняешь только блок "НАСТРОЙКИ СТУДЕНТА" (TODO 1-4) и смотришь,
           как параметры влияют на ответ, на токены и на повторяемость.
Занятие 3: при ошибке GigaChat тот же вопрос передаётся HuggingFace.

Запуск:
    python llm_client.py
"""

import os
import time
from pathlib import Path

import token_tracker
from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.exceptions import ResponseError
from openai import OpenAI

# Ключи берутся из .env в корне проекта (создан в Занятии 1)
load_dotenv(Path(__file__).parent.parent / ".env")


# ====================================================================
#  НАСТРОЙКИ СТУДЕНТА — меняй только этот блок
# ====================================================================

# TODO 1: впиши свой вопрос на русском языке.
# Возьми рабочий вопрос, а не "привет". Например:
#   "Перечисли 3 причины остановки конвейера и что проверить в каждом случае."
MY_QUESTION = "Конвейер К-12 простаивал с 09:10 до 09:35. Причина пока неизвестна. Какие три факта внести в сменный журнал и почему? Приведи пример записи без домыслов."

# TODO 2: температура — насколько свободно отвечает модель.
#   0.0 = строго и предсказуемо (один и тот же ответ на один и тот же вопрос)
#   1.0 = разнообразно и "творчески" (ответы будут отличаться)
# В практике Занятия 2 ты запустишь файл дважды с 0.0 и дважды с 1.0 и сравнишь.
TEMPERATURE = 0.0

# TODO 3: max_tokens — потолок длины ответа.
#   Если ответ обрывается на полуслове, в выводе будет finish_reason = length.
#   Попробуй 50 (ответ обрежется) и 500 (ответ поместится целиком).
MAX_TOKENS = 500

# TODO 4: system prompt — "роль" модели. Задаёт тон и рамки ответа.
#   Попробуй минимум два варианта, например:
#     "Ты - строгий технический специалист, отвечаешь кратко и по делу."
#     "Ты - терпеливый наставник, объясняешь как новичку, с примерами."
SYSTEM_PROMPT = "Ты - строгий технический специалист, отвечаешь кратко и по делу."


# ====================================================================
#  КЛИЕНТЫ ПРОВАЙДЕРОВ И ПЕРЕКЛЮЧЕНИЕ ПРИ ОШИБКЕ
# ====================================================================

class MissingCredentialsError(ValueError):
    """В настройках нет ключа выбранного провайдера."""


def call_gigachat(question: str) -> dict:
    """Спрашивает GigaChat. Возвращает ответ, токены и причину остановки."""
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise MissingCredentialsError("GIGACHAT_CREDENTIALS не найден в .env")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    with GigaChat(
        credentials=credentials,
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        base_url="https://api.giga.chat/v1",
    ) as client:
        response = client.chat({
            "messages": messages,
            "model": "GigaChat-2",
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        })

    usage = response.usage
    token_tracker.record("GigaChat", usage.prompt_tokens, usage.completion_tokens)

    return {
        "answer": response.choices[0].message.content,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "finish_reason": response.choices[0].finish_reason,
    }


def call_huggingface(question: str) -> dict:
    """Спрашивает HuggingFace — резервный провайдер. Тот же формат ответа."""
    api_key = os.getenv("HF_API_KEY")
    if not api_key:
        raise MissingCredentialsError("HF_API_KEY не найден в .env")

    model = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

    with OpenAI(
        api_key=api_key,
        base_url="https://router.huggingface.co/v1",
        max_retries=0,
        timeout=30.0,
    ) as client:
        response = client.chat.completions.create(
            model=model,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        )

    usage = response.usage
    token_tracker.record("HuggingFace", usage.prompt_tokens, usage.completion_tokens)

    return {
        "answer": response.choices[0].message.content,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "finish_reason": response.choices[0].finish_reason,
    }


def describe_error(error: Exception) -> str:
    """Объясняет ошибку без вывода заголовков, ключей и тела запроса."""
    if isinstance(error, MissingCredentialsError):
        return str(error)
    if isinstance(error, UnicodeEncodeError):
        return "ошибка кодировки ключа, проверьте наличие символов вне ASCII"
    status = getattr(error, "status_code", None)
    if isinstance(error, ResponseError) and len(error.args) > 1:
        status = error.args[1]  # Формат ошибки gigachat 0.1.38.
    if isinstance(status, int):
        messages = {
            401: "проверьте ключ авторизации",
            402: "требуется оплата, повторных запросов не будет",
            429: "превышен лимит запросов",
            503: "сервис временно недоступен",
        }
        return f"HTTP {status} — {messages.get(status, 'ошибка провайдера')}"
    return type(error).__name__


def ask_llm(question: str) -> tuple:
    """Возвращает ответ, провайдера и полное время с учётом переключения."""
    start = time.time()

    try:
        result = call_gigachat(question)
        provider = "GigaChat"
    except Exception as error:  # noqa: BLE001 — по условию резерв нужен при любом сбое
        print(f"[!] GigaChat недоступен: {describe_error(error)}")
        print("    Переключаюсь на резервный провайдер HuggingFace...")
        result = call_huggingface(question)
        provider = "HuggingFace"

    latency = time.time() - start
    return result, provider, latency


def main() -> int:
    if not MY_QUESTION:
        print("Сначала впиши свой вопрос в MY_QUESTION (TODO 1) и сохрани файл.")
        return 1

    print("=" * 60)
    print("ВЫЗОВ LLM")
    print("=" * 60)
    print(f"Вопрос      : {MY_QUESTION}")
    print(f"temperature : {TEMPERATURE}")
    print(f"max_tokens  : {MAX_TOKENS}")
    print(f"роль        : {SYSTEM_PROMPT}")
    print()

    try:
        result, provider, latency = ask_llm(MY_QUESTION)
    except Exception as error:  # noqa: BLE001 — не раскрываем исключение SDK в терминале
        print(f"Оба провайдера недоступны. HuggingFace: {describe_error(error)}")
        return 1

    print(f"[{provider}] ответил за {latency:.2f} сек.")
    print()
    print(f"Ответ: {result['answer']}")
    print()
    print(f"Токены: {result['total_tokens']} "
          f"(вход: {result['prompt_tokens']}, выход: {result['completion_tokens']})")
    print(f"finish_reason: {result['finish_reason']}")

    if result["finish_reason"] == "length":
        print("  ^ ответ обрезан по лимиту max_tokens — увеличь MAX_TOKENS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
