"""
Модуль 0: Первый вызов LLM
============================
Задача: сравнить два провайдера — GigaChat и HuggingFace.

Ключи для обоих провайдеров загружаются из локального .env в корне проекта.
"""

import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.exceptions import ResponseError
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

QUESTION = "Что такое RAG в контексте языковых моделей? Ответь в 2-3 предложениях."
GIGA_MODEL = "GigaChat-2"
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct")


def call_gigachat(question: str) -> dict:
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise ValueError("GIGACHAT_CREDENTIALS не найден в .env")

    start = time.perf_counter()
    with GigaChat(
        credentials=credentials,
        base_url="https://api.giga.chat/v1",
        model=GIGA_MODEL,
    ) as client:
        response = client.chat(question)
    latency = time.perf_counter() - start

    return {
        "answer": response.choices[0].message.content,
        "tokens": response.usage.total_tokens,
        "latency": latency,
    }


def call_huggingface(question: str) -> dict:
    api_key = os.getenv("HF_API_KEY")
    if not api_key:
        raise ValueError("HF_API_KEY не найден в .env")

    start = time.perf_counter()
    with OpenAI(
        api_key=api_key,
        base_url="https://router.huggingface.co/v1",
        timeout=30.0,
        max_retries=0,
    ) as client:
        response = client.chat.completions.create(
            model=HF_MODEL,
            messages=[{"role": "user", "content": question}],
        )
    latency = time.perf_counter() - start

    return {
        "answer": response.choices[0].message.content,
        "tokens": response.usage.total_tokens,
        "latency": latency,
    }


def print_result(provider_name: str, result: dict):
    print(f"=== {provider_name} ===")
    print(f"Ответ: {result['answer']}")
    print(f"Токены: {result['tokens']}")
    print(f"Latency: {result['latency']:.2f} сек.")
    print()


def print_error(provider: str, key_name: str, error: Exception) -> None:
    # Текст исключения SDK может включать часть ключа или заголовок запроса.
    if not os.getenv(key_name):
        reason = f"{key_name} не найден в .env"
    else:
        reason = type(error).__name__
        status = getattr(error, "status_code", None)
        # gigachat 0.1.38 передаёт HTTP-статус вторым аргументом исключения.
        if isinstance(error, ResponseError) and len(error.args) > 1:
            status = error.args[1]
        if isinstance(status, int):
            reason += f" (HTTP {status})"
        if status == 402 and provider == "HuggingFace":
            reason = "HTTP 402 — требуется оплата. Повторного запроса не будет."
    print(f"{provider} ошибка: {reason}\n")


def main(*, gigachat_only: bool = False) -> int:
    print("=" * 60)
    print("ЗАПРОС К GIGACHAT" if gigachat_only else "СРАВНЕНИЕ ПРОВАЙДЕРОВ LLM")
    print("=" * 60)
    print()

    gigachat_result = None
    hf_result = None

    try:
        gigachat_result = call_gigachat(QUESTION)
        print_result(f"GigaChat ({GIGA_MODEL})", gigachat_result)
    except Exception as e:
        print_error("GigaChat", "GIGACHAT_CREDENTIALS", e)

    if gigachat_only:
        print("HuggingFace пропущен по параметру --gigachat-only.")
        return 0 if gigachat_result else 1

    try:
        hf_result = call_huggingface(QUESTION)
        print_result(f"HuggingFace ({HF_MODEL})", hf_result)
    except Exception as e:
        print_error("HuggingFace", "HF_API_KEY", e)

    if gigachat_result and hf_result:
        print("=" * 60)
        print(
            f"Итог: GigaChat ответил за {gigachat_result['latency']:.2f} сек., "
            f"HuggingFace за {hf_result['latency']:.2f} сек."
        )
        print("=" * 60)
        return 0
    print("Сравнение не завершено. Для него нужны ответы обоих провайдеров.")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить ответы GigaChat и Hugging Face на вопрос о RAG.")
    parser.add_argument(
        "--gigachat-only",
        action="store_true",
        help="Отправить запрос только в GigaChat.",
    )
    args = parser.parse_args()
    raise SystemExit(main(gigachat_only=args.gigachat_only))
