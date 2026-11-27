"""Correção das respostas: juiz LLM local + EM/F1 como métricas auxiliares."""
from __future__ import annotations

import asyncio
import csv
import json
import random
import re
import string
from collections import Counter
from pathlib import Path

from .clients import CallLog, OpenAIChat, ParseError, extract_json
from .config import Config, RunSpec
from .data import read_jsonl

JUDGE_PROMPT = """You are grading an answer to a question. Decide whether the predicted answer is correct.

Question: {question}

Reference answers (any one of them is acceptable):
{gold}

Predicted answer: {pred}

Rules:
- The prediction is correct if it conveys the same essential information as at least one reference answer.
- Paraphrases, extra correct detail, and different formatting of names, numbers or dates are acceptable.
- It is incorrect if it is wrong, contradicts the references, hedges between several options, or says it does not know.

Return only a JSON object: {{"correct": true or false, "reason": "<one sentence>"}}"""


# ---------------------------------------------------------------------------
# EM / F1 (normalização no estilo SQuAD)
# ---------------------------------------------------------------------------
def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _gold_list(gold) -> list[str]:
    if isinstance(gold, list):
        return [str(g) for g in gold] or [""]
    return [str(gold)]


def exact_match(pred: str, gold) -> int:
    p = _normalize(pred)
    return int(any(p == _normalize(g) for g in _gold_list(gold)))


def f1(pred: str, gold) -> float:
    pt = _normalize(pred).split()
    best = 0.0
    for g in _gold_list(gold):
        gt = _normalize(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


# ---------------------------------------------------------------------------
# Juiz
# ---------------------------------------------------------------------------
async def judge_one(chat: OpenAIChat, rec: dict, sem: asyncio.Semaphore) -> dict:
    pred = rec.get("model_final_response") or ""
    out = {"em": exact_match(pred, rec["groundtruth"]), "f1": round(f1(pred, rec["groundtruth"]), 4)}
    if rec.get("status") != "ok" or not pred.strip():
        out.update(correct=0, judge_reason=f"sem resposta ({rec.get('status')})")
        return out
    gold = "\n".join(f"- {g}" for g in _gold_list(rec["groundtruth"]))
    prompt = JUDGE_PROMPT.format(question=rec["question"], gold=gold, pred=pred)
    async with sem:
        for attempt in range(3):
            try:
                text = await chat(prompt, phase="judge", temperature=0.0, log=CallLog(), seed=attempt, json_mode=True)
                j = extract_json(text)
                out.update(correct=int(bool(j.get("correct"))), judge_reason=str(j.get("reason", ""))[:300])
                return out
            except (ParseError, Exception) as e:  # noqa: BLE001
                err = str(e)
    out.update(correct=0, judge_reason=f"juiz falhou: {err[:200]}", judge_failed=True)
    return out


async def judge_file(cfg: Config, raw_path: Path, judged_path: Path, chat: OpenAIChat) -> int:
    recs = read_jsonl(raw_path)
    done = {r["question_no"] for r in read_jsonl(judged_path)}
    todo = [r for r in recs if r["question_no"] not in done]
    if not todo:
        return 0
    judged_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(int(cfg.raw["judge"]["concurrency"]))
    results = await asyncio.gather(*(judge_one(chat, r, sem) for r in todo))
    with open(judged_path, "a", encoding="utf-8") as f:
        for r, j in zip(todo, results):
            slim = {k: v for k, v in r.items() if k not in ("calls", "trajectory", "memory_qa", "attempts")}
            f.write(json.dumps({**slim, **j}, ensure_ascii=False) + "\n")
    return len(todo)


async def judge_all(cfg: Config, base_url: str) -> None:
    j = cfg.raw["judge"]
    chat = OpenAIChat(base_url, "judge", max_model_len=int(j["max_model_len"]), max_new_tokens=256,
                      min_generation_tokens=64, top_p=1.0, tokenizer_path=str(cfg.local_model_path(j["model"])))
    raw_root = cfg.results_dir / "raw"
    for raw in sorted(raw_root.rglob("*.jsonl")):
        rel = raw.relative_to(raw_root)
        n = await judge_file(cfg, raw, cfg.results_dir / "judged" / rel, chat)
        if n:
            print(f"[juiz] {rel}: {n} respostas julgadas")


def judge_deepeval(cfg: Config, base_url: str) -> None:
    """Alternativa fiel ao artigo: usa o utilitário DeepEval oficial com o juiz local."""
    import os
    from openai import AsyncOpenAI
    from .official import deepeval_multi_answer

    run_eval = deepeval_multi_answer(cfg.memo_repo)
    client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get("JUDGE_API_KEY", "local"))
    raw_root = cfg.results_dir / "raw"
    for raw in sorted(raw_root.rglob("*.jsonl")):
        rel = raw.relative_to(raw_root)
        out = cfg.results_dir / "judged_deepeval" / rel
        if out.exists():
            continue
        recs = read_jsonl(raw)
        pairs = [{"question": r["question"], "ans1": r.get("model_final_response") or "No answer",
                  "ans2": r["groundtruth"]} for r in recs]
        res = run_eval(client=client, client_model_name="judge", data_pairs=pairs, run_id=str(rel))
        by_q = {}
        for _, results in res:
            for tr in results:
                by_q[tr.input] = tr.metrics_data[0].score
            break
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in recs:
                score = by_q.get(r["question"])
                ok = int(score == 1.0 and r.get("status") == "ok")
                f.write(json.dumps({"question_no": r["question_no"], "correct_deepeval": ok}) + "\n")
        print(f"[deepeval] {rel}")


# ---------------------------------------------------------------------------
# Validação manual do juiz (kappa de Cohen)
# ---------------------------------------------------------------------------
def export_manual_sample(cfg: Config, n: int, out_csv: Path) -> None:
    recs = []
    for p in (cfg.results_dir / "judged").rglob("*.jsonl"):
        recs.extend(r for r in read_jsonl(p) if r.get("status") == "ok")
    rng = random.Random(cfg.seed)
    sample = rng.sample(recs, min(n, len(recs)))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "groundtruth", "model_answer", "judge_correct", "human_correct (0/1)"])
        for i, r in enumerate(sample):
            w.writerow([f"{r['executive']}|{r['budget']}|{r['benchmark']}|{r['variant']}|{r['repeat']}|{r['question_no']}",
                        r["question"], " || ".join(_gold_list(r["groundtruth"])), r["model_final_response"],
                        r["correct"], ""])
    print(f"Amostra para anotação manual: {out_csv} ({len(sample)} linhas). Preencha a última coluna.")


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def kappa_from_csv(path: Path, col_a: str = "judge_correct", col_b: str = "human_correct (0/1)") -> dict:
    a, b = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get(col_b, "").strip() in ("0", "1") and row.get(col_a, "").strip() in ("0", "1"):
                a.append(int(row[col_a]))
                b.append(int(row[col_b]))
    return {"n": len(a), "kappa": round(cohen_kappa(a, b), 4),
            "agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 4) if a else None}
