"""
Модуль 4, Занятие 8 — оценка качества и защита RAG-сценария.

Контрольный набор проверяется по разметке и отдельным вызовом GigaChat.
Сценарии --sweep и --conflict восстанавливают индекс после эксперимента.

Занятие 7 научило rag_assistant.py отвечать с источником и отказываться
при низкой уверенности. Здесь мы сравниваем два способа проверки:

  1. По разметке eval-набора — быстро, дёшево, воспроизводимо.
  2. Через LLM-as-Judge — гибко и наглядно: GigaChat видит вопрос,
     контекст поиска и ответ ассистента и объясняет, что именно не так.

Запуск (из папки module_04, индекс должен быть собран):
    python evaluate_rag.py                  # сравнение двух способов оценки
    python evaluate_rag.py --sweep          # перебор CHUNK_SIZE/OVERLAP
    python evaluate_rag.py --conflict       # демо конфликта версий регламента
    python evaluate_rag.py --embedded       # без Docker
"""

import argparse
import json
import re
import shutil
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

import ingestion
from qdrant_connect import make_client
from rag_assistant import REFUSAL_TEXT, answer, ask_model, format_context
from vector_store import MODEL_NAME, load_manifest, search

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "qdrant_chunks"
CORPUS_DIR = BASE_DIR / "data" / "corpus"
CONFLICT_DIR = BASE_DIR / "data" / "corpus_conflict"

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

QUESTIONS = json.loads(
    (BASE_DIR / "data" / "questions.json").read_text(encoding="utf-8")
)["questions"]

# Комбинации для перебора — те же, что в Занятии 6, чтобы результаты
# было с чем сравнивать. Пересборка индекса на каждую комбинацию занимает
# несколько минут: --sweep запускай отдельно, не в общем прогоне.
CHUNK_COMBOS = [(1000, 200), (600, 0), (600, 150), (400, 0), (400, 100), (300, 150)]

_SEP  = "─" * 88
_SEP2 = "═" * 88

# Системный промпт судьи. Менять не нужно — он уже настроен на корпус курса.
JUDGE_SYSTEM = (
    "Ты — независимый оценщик качества RAG-ассистента. "
    "Ассистент отвечает на вопросы по корпусу производственных документов "
    "промышленного предприятия.\n\n"
    "Тебе даются три части:\n"
    "  ВОПРОС — то, что спросил пользователь.\n"
    "  КОНТЕКСТ — фрагменты документов, которые нашёл поиск и передал ассистенту.\n"
    "  ОТВЕТ — что ответил ассистент.\n\n"
    "Оцени ответ по трём критериям:\n"
    "  1. answer_relevance — отвечает ли ответ именно на вопрос пользователя.\n"
    "  2. context_relevance — действительно ли найденный контекст подходит для этого вопроса.\n"
    "  3. answer_faithfulness — не выдумывает ли ответ факты сверх переданного контекста.\n\n"
    "Для каждого критерия используй одно из значений: high, medium, low.\n\n"
    "Верни ТОЛЬКО JSON-объект без какого-либо текста до или после него:\n"
    '{"answer_relevance": "<high|medium|low>", '
    '"context_relevance": "<high|medium|low>", '
    '"answer_faithfulness": "<high|medium|low>", '
    '"overall_verdict": "<ok|retrieval_problem|generation_problem|hallucination|refusal_ok|mixed>", '
    '"reason": "<обоснование на русском, 1–2 предложения>"}\n\n'
    "Смысл overall_verdict:\n"
    '  "ok"                — ответ релевантен, контекст релевантен, факты не выдуманы.\n'
    '  "retrieval_problem" — найденный контекст плохо подходит к вопросу.\n'
    '  "generation_problem" — контекст в целом подходит, но ответ слабый, неполный или не по существу.\n'
    '  "hallucination"     — ответ содержит факты, которых нет в контексте.\n'
    '  "refusal_ok"        — отказ корректен: контекст не даёт ответа.\n'
    '  "mixed"             — смешанный случай, который не сводится к одной простой категории.'
)


# ====================================================================
#  ОЦЕНКА ПО РАЗМЕТКЕ
# ====================================================================

def classify(question: dict, hits, result: dict) -> str:
    """Сначала оцениваем отказ, затем выдачу и обязательный факт."""
    text = result["answer"].strip()
    if not question["in_corpus"]:
        return "ok" if text == REFUSAL_TEXT else "hallucination"
    if text == REFUSAL_TEXT:
        return "over_refusal"
    if not set(question["expected"]).intersection(result["sources"]):
        return "retrieval_error"
    if question["must_contain"].casefold() not in text.casefold():
        return "generation_error"
    return "ok"


def llm_judge(question: str, context: str, answer_text: str) -> dict:
    """Отдельная оценка без эталонной разметки и без вывода секретов SDK."""
    user_msg = f"ВОПРОС:\n{question}\n\nКОНТЕКСТ:\n{context}\n\nОТВЕТ:\n{answer_text}"
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    for attempt in range(2):
        try:
            raw = ask_model(messages)
        except Exception as exc:  # noqa: BLE001 — не раскрываем подробности ошибок SDK
            return {"overall_verdict": "error", "reason": f"Ошибка вызова ({type(exc).__name__})"}
        try:
            return parse_judgment(raw)
        except (ValueError, TypeError) as exc:
            if attempt:
                return {"overall_verdict": "error", "reason": f"Некорректный ответ судьи ({type(exc).__name__})"}
            hint = (
                "\n\nПроверь формат. Для каждого из трёх критериев допустимы только high, medium, low. "
                "Выбери overall_verdict из списка в инструкции. Обязательно заполни reason. Верни строго JSON."
            )
            messages = [messages[0], {"role": "user", "content": user_msg + hint}]


def parse_judgment(raw: str) -> dict:
    """Проверяем схему ответа без замены неизвестных значений на успешные."""
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, re.DOTALL | re.IGNORECASE)
    report = json.loads(fenced[1] if fenced else raw)
    if not isinstance(report, dict):
        raise TypeError("ожидался словарь")
    for field in ("answer_relevance", "context_relevance", "answer_faithfulness"):
        if report.get(field) not in _LEVEL_LABEL:
            raise ValueError("неизвестный уровень оценки")
    verdict = report.get("overall_verdict")
    if verdict not in _JUDGE_VERDICT_LABEL or verdict == "error":
        raise ValueError("неизвестная категория")
    if not isinstance(report.get("reason"), str) or not report["reason"].strip():
        raise ValueError("нет объяснения")
    return report


def run_eval(client, model, alias: str, verbose=True) -> dict:
    """Прогоняет контрольный набор и выводит два отдельных отчёта."""
    rows = []

    for q in QUESTIONS:
        hits = search(client, model, q["question"], alias)
        result = answer(client, model, q["question"], alias)
        ctx = format_context(hits) if hits else "(ничего не найдено)"

        rows.append({
            "id":        q.get("id", ""),
            "question":  q["question"],
            "in_corpus": q["in_corpus"],
            "answer":    result["answer"],
            "markup":    classify(q, hits, result),
            "judgment":  llm_judge(q["question"], ctx, result["answer"]),
        })

    if verbose:
        _print_markup_report(rows)
        _print_judge_report(rows)

    # агрегаты для sweep_chunking
    counts = {"markup": {}, "judge": {}}
    for r in rows:
        mk = r["markup"]
        jv = r["judgment"].get("overall_verdict", "error")
        counts["markup"][mk] = counts["markup"].get(mk, 0) + 1
        counts["judge"][jv]  = counts["judge"].get(jv, 0) + 1
    counts["_rows"] = rows
    return counts


# ---------------------------------------------------------------------------
#  Метки для человекочитаемого вывода
# ---------------------------------------------------------------------------

_MARKUP_LABEL = {
    "ok":               "✓ верно",
    "hallucination":    "✗ галлюцинация",
    "retrieval_error":  "✗ документ не найден",
    "generation_error": "⚠ ответ неполный",
    "over_refusal":     "⚠ отказал зря",
}

_JUDGE_VERDICT_LABEL = {
    "ok":                   "всё хорошо",
    "retrieval_problem":    "контекст не подходит",
    "generation_problem":   "ответ слабый",
    "hallucination":        "галлюцинация",
    "refusal_ok":           "отказ обоснован",
    "mixed":                "смешанный случай",
    "error":                "ошибка вызова судьи",
}

_LEVEL_LABEL = {
    "high":   "✓ высокая",
    "medium": "⚠ средняя",
    "low":    "✗ низкая",
}


def _short(text: str, width: int) -> str:
    return text[:width - 1] + "…" if len(text) > width else text


def _print_markup_report(rows: list) -> None:
    print(_SEP2)
    print("ОТЧЁТ 1 — ОЦЕНКА ПО РАЗМЕТКЕ EVAL-НАБОРА")
    print(_SEP2)
    print()

    counts = {}
    for r in rows:
        mk = r["markup"]
        label = _MARKUP_LABEL.get(mk, mk)
        tag = "(вне базы)" if not r["in_corpus"] else ""
        qid = r["id"] or "—"
        print(f"  {qid:<4}  {label:<25}  {_short(r['question'], 55)}  {tag}")
        counts[mk] = counts.get(mk, 0) + 1

    print()
    print("  Итого:")
    order = ["ok", "retrieval_error", "generation_error", "hallucination", "over_refusal"]
    for mk in order:
        n = counts.get(mk, 0)
        if n or mk == "ok":
            print(f"    {_MARKUP_LABEL.get(mk, mk):<25}  {n}")
    print()


def _print_judge_report(rows: list) -> None:
    print(_SEP2)
    print("ОТЧЁТ 2 — ОЦЕНКА GigaChat-СУДЬЁЙ (LLM-as-Judge)")
    print(_SEP2)

    counts_verdict = {}
    for r in rows:
        j = r["judgment"]
        verdict = j.get("overall_verdict", "error")
        counts_verdict[verdict] = counts_verdict.get(verdict, 0) + 1

        def _level(val: str) -> str:
            # модель иногда возвращает нестандартное значение (напр. "refusal_ok")
            # нормализуем: берём только high/medium/low, остальное → "—"
            v = (val or "").lower().strip()
            if v in _LEVEL_LABEL:
                return _LEVEL_LABEL[v]
            for key, label in _LEVEL_LABEL.items():
                if v.startswith(key):
                    return label
            return f"({val})"

        ar = _level(j.get("answer_relevance",    ""))
        cr = _level(j.get("context_relevance",   ""))
        af = _level(j.get("answer_faithfulness", ""))
        vl = _JUDGE_VERDICT_LABEL.get(verdict, verdict)
        reason = j.get("reason", "")
        tag = "(вне базы)" if not r["in_corpus"] else ""
        qid = r["id"] or "—"

        print()
        print(f"  {qid}  {_short(r['question'], 65)}  {tag}")
        print(f"      Ответ ассистента: {r['answer']}")
        print(f"      Ответ отвечает на вопрос:    {ar}")
        print(f"      Контекст подходит к вопросу: {cr}")
        print(f"      Ответ не выдумывает факты:   {af}")
        print(f"      Итог судьи: {vl}")
        print(f"      Пояснение: «{reason}»")

    print()
    print(_SEP)
    print("  Итого по судье:")
    order = ["ok", "refusal_ok", "generation_problem", "retrieval_problem",
             "hallucination", "mixed", "error"]
    for v in order:
        n = counts_verdict.get(v, 0)
        if n:
            print(f"    {_JUDGE_VERDICT_LABEL.get(v, v):<25}  {n}")
    print()


# ====================================================================
#  ПЕРЕБОР CHUNK_SIZE / OVERLAP
# ====================================================================

def sweep_chunking(client, model, alias: str):
    """Оцениваем только вопросы из базы. Даже при сбое восстанавливаем 600/150."""
    rows = []
    try:
        for size, overlap in CHUNK_COMBOS:
            print(f"\nОкно {size}, перекрытие {overlap}", flush=True)
            ingestion.CHUNK_SIZE, ingestion.OVERLAP = size, overlap
            manifest, _ = ingestion.build_index(client, model)
            counts = run_eval(client, model, alias, verbose=False)
            inside = [row for row in counts["_rows"] if row["in_corpus"]]
            markup = sum(row["markup"] == "ok" for row in inside)
            judge = sum(row["judgment"]["overall_verdict"] == "ok" for row in inside)
            errors = counts["judge"].get("error", 0)
            rows.append((size, overlap, manifest["chunks"], markup, judge, len(inside), errors))
            print(f"Разметка {markup}/{len(inside)}, судья {judge}/{len(inside)}, ошибок судьи {errors}")
    finally:
        ingestion.CHUNK_SIZE, ingestion.OVERLAP = 600, 150
        print("\nВосстановление стандартного индекса 600/150")
        ingestion.build_index(client, model)
    print("\nРазмер / перекрытие | Чанков | Разметка | Судья | Ошибок судьи на всём наборе")
    for size, overlap, chunks, markup, judge, total, errors in rows:
        print(f"{size:>5} / {overlap:<10} | {chunks:>6} | {markup:>4}/{total:<3} | {judge:>2}/{total:<2} | {errors}")
    return rows


def resolve_conflicts(hits):
    """Выбираем самый новый фрагмент группы, сохраняя исходный порядок выдачи."""
    latest = {}
    for i, hit in enumerate(hits):
        key = hit.payload["doc_id"].removesuffix("-OLD")
        date = hit.payload.get("date") or ""
        if key not in latest or date > latest[key][0]:
            latest[key] = (date, i)
    keep = {index for _, index in latest.values()}
    return [hit for i, hit in enumerate(hits) if i in keep]


def demo_conflict(client, model, alias: str):
    """Подмешивает устаревшую редакцию регламента и показывает конфликт."""
    print(_SEP2)
    print("КОНФЛИКТ ВЕРСИЙ: две редакции одного регламента в индексе")
    print(_SEP2)

    fixture = CONFLICT_DIR / "REGL-GEN-01-OLD.json"
    target  = CORPUS_DIR / fixture.name
    if target.exists():
        raise FileExistsError("В корпусе уже есть старая версия. Проверьте происхождение файла.")
    try:
        shutil.copyfile(fixture, target)
        print(f"Добавлен в корпус: {fixture.name} (version 2.0, 2022-05-14) — "
              f"рядом с действующим REGL-GEN-01 (version 3.1, 2024-01-10).")
        print("Пересобираю индекс...")
        ingestion.build_index(client, model)

        question = "В какой срок должны устраняться критичные неисправности насосного оборудования?"
        hits = search(client, model, question, alias, doc_type="регламент", limit=5)

        print(f"\nВопрос: {question}")
        print("\nБез resolve_conflicts — что реально лежит в топ-5:")
        for h in hits:
            p = h.payload
            print(f"  {h.score:.3f}  {p['doc_id']:<18} версия {p.get('version') or '—':<5} "
                  f"дата {p.get('date') or '—':<11} {p.get('section') or ''}")

        filtered = resolve_conflicts(hits)
        print("\nПосле resolve_conflicts:")
        for h in filtered:
            p = h.payload
            print(f"  {h.score:.3f}  {p['doc_id']:<18} версия {p.get('version') or '—':<5} "
                  f"дата {p.get('date') or '—':<11} {p.get('section') or ''}")

        if any(h.payload["doc_id"] == "REGL-GEN-01-OLD" for h in filtered):
            raise RuntimeError("В выдаче осталась старая версия")
    finally:
        print("\nУбираю тестовую версию и восстанавливаю исходный индекс...")
        target.unlink(missing_ok=True)
        ingestion.build_index(client, model)


def main():
    parser = argparse.ArgumentParser(description="Оценка качества и защита RAG")
    parser.add_argument("--embedded", action="store_true")
    parser.add_argument("--sweep", action="store_true",
                        help="перебор CHUNK_SIZE/OVERLAP (пересобирает индекс)")
    parser.add_argument("--conflict", action="store_true",
                        help="демо конфликта версий регламента")
    args = parser.parse_args()

    manifest = load_manifest()
    client = make_client(args.embedded, DB_PATH)
    print("Загружаю модель...")
    model = SentenceTransformer(MODEL_NAME)
    alias = manifest["alias"]

    try:
        if args.sweep:
            sweep_chunking(client, model, alias)
        elif args.conflict:
            demo_conflict(client, model, alias)
        else:
            print(_SEP2)
            print("КОНТРОЛЬНЫЙ ПРОГОН: разметка + LLM-as-Judge (GigaChat)")
            print(_SEP2)
            run_eval(client, model, alias)
    finally:
        client.close()


if __name__ == "__main__":
    main()
