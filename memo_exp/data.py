"""Subamostras fixas de perguntas, salvas em data/subsets/<bench>.json."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .config import Config
from . import official

KEEP_FIELDS = ("question_no", "question", "groundtruth", "hop", "document_id")


def stratified_sample(rows: list[dict], n: int | None, key: str | None, seed: int) -> list[dict]:
    """Amostra estratificada proporcional, determinística pela semente."""
    if n is None or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    if not key:
        return sorted(rng.sample(rows, n), key=lambda r: str(r["question_no"]))
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key))].append(r)
    total = len(rows)
    # cotas proporcionais com o método do maior resto
    exact = {g: n * len(v) / total for g, v in groups.items()}
    quota = {g: int(x) for g, x in exact.items()}
    rest = n - sum(quota.values())
    for g in sorted(exact, key=lambda g: exact[g] - quota[g], reverse=True)[:rest]:
        quota[g] += 1
    out = []
    for g in sorted(groups):
        members = sorted(groups[g], key=lambda r: str(r["question_no"]))
        out.extend(rng.sample(members, quota[g]))
    return sorted(out, key=lambda r: str(r["question_no"]))


def prepare_subsets(cfg: Config) -> dict[str, int]:
    cfg.subsets_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for bench, b in cfg.benchmarks.items():
        rows = official.load_questions(cfg.memo_repo, b["loader"], cfg.benchmark_questions_file(bench), b.get("loader_arg"))
        sample = stratified_sample(rows, b.get("sample_size"), b.get("stratify_by"), cfg.seed)
        slim = [{k: r.get(k) for k in KEEP_FIELDS if k in r} for r in sample]
        out = cfg.subsets_dir / f"{bench}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"benchmark": bench, "seed": cfg.seed, "n": len(slim), "questions": slim}, f, ensure_ascii=False, indent=1)
        counts[bench] = len(slim)
    return counts


def load_subset(cfg: Config, bench: str, n_questions: int | None = None) -> list[dict]:
    path = cfg.subsets_dir / f"{bench}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode `python run.py prepare` primeiro.")
    with open(path, encoding="utf-8") as f:
        qs = json.load(f)["questions"]
    if n_questions is not None and n_questions < len(qs):
        # piloto: subamostra estável e diferente da ordem alfabética
        rng = random.Random(cfg.seed + 1)
        qs = sorted(rng.sample(qs, n_questions), key=lambda r: str(r["question_no"]))
    return qs


def question_uid(bench: str, question_no) -> str:
    return f"{bench}:{question_no}"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # linha truncada por interrupção; será refeita
    return out
