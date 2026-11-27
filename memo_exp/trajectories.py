"""Análise de trajetórias: anotação por juiz LLM e amostra para anotação manual."""
from __future__ import annotations

import asyncio
import csv
import json
import random
from pathlib import Path

from .clients import CallLog, OpenAIChat, extract_json
from .config import Config
from .data import read_jsonl

PHASES = ["decomposition", "search", "verification", "synthesis"]
ERRORS = ["none", "wrong_entity", "premature_answer", "gave_up", "memory_wrong", "hallucination", "format", "other"]

ANNOTATE_PROMPT = """You analyse how an AI agent used a memory model to answer a question.

Question: {question}
Reference answers: {gold}
Agent's final answer: {final}  (graded {verdict})

Sub-questions the agent sent to the memory model, in order, with the memory's answers:
{steps}

Tasks:
1. Label each numbered sub-question with ONE phase: {phases}.
   decomposition = breaking the question into parts or surfacing clues; search = asking for a specific fact;
   verification = re-checking or confirming something already found; synthesis = combining found facts.
2. Give ONE main error type for the whole trajectory: {errors}.

Return only JSON: {{"phases": ["<phase for step 1>", "..."], "error_type": "<type>", "note": "<one sentence>"}}"""


def _load_raw(cfg: Config, root: str = "main") -> list[dict]:
    recs = []
    for p in (cfg.results_dir / "raw" / root).rglob("*.jsonl"):
        recs.extend(read_jsonl(p))
    return recs


def _correct_map(cfg: Config, root: str = "main") -> dict:
    m = {}
    for p in (cfg.results_dir / "judged" / root).rglob("*.jsonl"):
        for r in read_jsonl(p):
            m[(r["executive"], r["budget"], r["benchmark"], r["variant"], r["repeat"], str(r["question_no"]))] = r.get("correct")
    return m


def _key(r: dict):
    return (r["executive"], r["budget"], r["benchmark"], r["variant"], r["repeat"], str(r["question_no"]))


def sample_trajectories(cfg: Config, per_config: int, root: str = "main") -> list[dict]:
    rng = random.Random(cfg.seed)
    groups: dict[tuple, list[dict]] = {}
    for r in _load_raw(cfg, root):
        if r.get("status") == "ok" and r.get("memory_qa") and r["repeat"] == 0:
            groups.setdefault((r["executive"], r["budget"], r["benchmark"], r["variant"]), []).append(r)
    out = []
    for k in sorted(groups):
        g = groups[k]
        out.extend(rng.sample(g, min(per_config, len(g))))
    return out


async def annotate(cfg: Config, base_url: str, per_config: int, root: str = "main") -> Path:
    j = cfg.raw["judge"]
    chat = OpenAIChat(base_url, "judge", max_model_len=int(j["max_model_len"]), max_new_tokens=768,
                      min_generation_tokens=128, top_p=1.0, tokenizer_path=str(cfg.local_model_path(j["model"])))
    correct = _correct_map(cfg, root)
    recs = sample_trajectories(cfg, per_config, root)
    out = cfg.results_dir / "analysis" / root / "trajetorias_anotadas.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {tuple(x["key"]) for x in read_jsonl(out)}
    sem = asyncio.Semaphore(int(j["concurrency"]))

    async def one(r):
        steps = "\n".join(f"{i + 1}. [{a['phase']}] Q: {a['question']}\n   A: {str(a['answer'])[:400]}"
                          for i, a in enumerate(r["memory_qa"][:40]))
        verdict = {1: "correct", 0: "incorrect"}.get(correct.get(_key(r)), "unknown")
        prompt = ANNOTATE_PROMPT.format(question=r["question"], gold=r["groundtruth"], final=r["model_final_response"],
                                        verdict=verdict, steps=steps, phases=", ".join(PHASES), errors=", ".join(ERRORS))
        async with sem:
            try:
                res = extract_json(await chat(prompt, phase="annotate", temperature=0.0, log=CallLog(), json_mode=True))
            except Exception as e:  # noqa: BLE001
                res = {"error": str(e)[:200]}
        return {"key": list(_key(r)), "n_steps": len(r["memory_qa"]), "correct": correct.get(_key(r)), **res}

    todo = [r for r in recs if tuple(_key(r)) not in done]
    results = await asyncio.gather(*(one(r) for r in todo))
    with open(out, "a", encoding="utf-8") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"[trajetórias] {len(results)} anotadas em {out}")
    return out


def export_manual_trajectories(cfg: Config, n: int, out_csv: Path, root: str = "main") -> None:
    """Amostra estratificada por executivo × variante para dois anotadores humanos."""
    rng = random.Random(cfg.seed + 7)
    pool = sample_trajectories(cfg, 50, root)
    by = {}
    for r in pool:
        by.setdefault((r["executive"], r["variant"]), []).append(r)
    keys = sorted(by)
    chosen = []
    i = 0
    while len(chosen) < n and any(by.values()):
        k = keys[i % len(keys)]
        if by[k]:
            chosen.append(by[k].pop(rng.randrange(len(by[k]))))
        i += 1
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "question", "groundtruth", "final_answer", "steps",
                    "phases_annotator_1 (lista separada por ;)", "error_type_annotator_1",
                    "phases_annotator_2", "error_type_annotator_2"])
        for r in chosen:
            steps = " | ".join(f"{j + 1}. {a['question']} => {str(a['answer'])[:200]}" for j, a in enumerate(r["memory_qa"][:40]))
            w.writerow(["|".join(map(str, _key(r))), r["question"], r["groundtruth"], r["model_final_response"],
                        steps, "", "", "", ""])
    print(f"Amostra de {len(chosen)} trajetórias em {out_csv}. Categorias de fase: {PHASES}; erros: {ERRORS}")
