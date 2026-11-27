"""Execução das configurações: agrupa por executivo/orçamento/benchmark para trocar o mínimo de servidores."""
from __future__ import annotations

import asyncio
import json
import time
import traceback
from collections import defaultdict
from pathlib import Path

from .clients import CallLog, ContextOverflow, OpenAIChat
from .config import Config, RunSpec
from .data import load_subset, read_jsonl
from .official import load_prompts
from .protocols import Ctx, QuestionFailed, behaviour_metrics, run_variant, seed_for
from . import servers as srv

FINAL_STATUSES = {"ok", "context_overflow", "failed"}


def done_questions(path: Path) -> set:
    return {r["question_no"] for r in read_jsonl(path) if r.get("status") in FINAL_STATUSES}


def spec_complete(cfg: Config, spec: RunSpec) -> bool:
    expected = {q["question_no"] for q in load_subset(cfg, spec.benchmark, spec.n_questions)}
    return expected <= done_questions(spec.raw_path(cfg))


async def run_question(cfg: Config, spec: RunSpec, row: dict, lm, sm, prompts, sm_sem) -> dict:
    proto = cfg.protocol
    attempts = []
    total_log = CallLog()
    result: dict = {}
    status = "failed"
    t0 = time.perf_counter()
    for attempt in range(1, int(proto["max_retries"]) + 1):
        ctx = Ctx(lm=lm, sm=sm, prompts=prompts, proto=proto, log=CallLog(),
                  seed_base=seed_for(cfg.seed, row["question_no"], spec.variant, spec.repeat, attempt),
                  json_mode=bool(proto.get("json_mode", True)), sm_semaphore=sm_sem,
                  sm_max_new_tokens=int(proto["sm_max_new_tokens"]))
        try:
            result = await run_variant(spec.variant, ctx, row)
            status = "ok"
        except ContextOverflow as e:
            status, result = "context_overflow", {"error": str(e)[:500]}
        except QuestionFailed as e:
            status, result = "failed", {"error": str(e)[:500]}
        except Exception as e:  # noqa: BLE001
            status, result = "failed", {"error": f"{type(e).__name__}: {e}"[:500], "traceback": traceback.format_exc()[-1500:]}
        total_log.records.extend(ctx.log.records)
        attempts.append({"attempt": attempt, "status": status, "error": result.get("error"),
                         "lm_parse_failures": ctx.lm_parse_failures})
        if status in ("ok", "context_overflow"):
            break  # estouro de contexto não muda com nova tentativa
    final = result.get("model_final_response", "")
    behaviour = behaviour_metrics(ctx.asked, final, result.get("model_final_response_justification", ""))
    return {
        "question_no": row["question_no"],
        "question": row["question"],
        "groundtruth": row["groundtruth"],
        "benchmark": spec.benchmark,
        "executive": spec.executive,
        "budget": spec.budget,
        "variant": spec.variant,
        "repeat": spec.repeat,
        "status": status,
        "n_attempts": len(attempts),
        "attempts": attempts,
        "model_final_response": final,
        "model_final_response_justification": result.get("model_final_response_justification", ""),
        "used_memory": result.get("used_memory"),
        "entity_identified": result.get("entity_identified"),
        "error": result.get("error"),
        "cost": total_log.summary(),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "behaviour": behaviour,
        "memory_qa": ctx.asked,
        "trajectory": result.get("trajectory"),
        "calls": total_log.to_list(),
    }


async def run_spec(cfg: Config, spec: RunSpec, lm, sm, prompts) -> dict:
    out = spec.raw_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    questions = load_subset(cfg, spec.benchmark, spec.n_questions)
    done = done_questions(out)
    todo = [q for q in questions if q["question_no"] not in done]
    if not todo:
        return {"spec": spec.key, "skipped": True}
    print(f"[run] {spec.key}: {len(todo)} perguntas ({len(done)} já feitas)")
    lock = asyncio.Lock()
    q_sem = asyncio.Semaphore(int(cfg.raw["concurrency"]["questions"]))
    sm_sem = asyncio.Semaphore(int(cfg.raw["concurrency"]["sm_requests"]))
    counts: dict[str, int] = defaultdict(int)
    t0 = time.time()

    async def worker(row):
        async with q_sem:
            rec = await run_question(cfg, spec, row, lm, sm, prompts, sm_sem)
        async with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[rec["status"]] += 1
            n = sum(counts.values())
            if n % 25 == 0 or n == len(todo):
                print(f"   {spec.key}: {n}/{len(todo)} {dict(counts)} {time.time() - t0:.0f}s")

    await asyncio.gather(*(worker(r) for r in todo))
    meta = {"spec": spec.__dict__, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.time() - t0, 1), "counts": dict(counts),
            "executive_checkpoint": cfg.executive(spec.executive)["checkpoint"],
            "memory_model": cfg.benchmarks[spec.benchmark]["memory_model"]}
    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def make_clients(cfg: Config, executive: str, budget: int, lm_url: str, sm_url: str):
    ex = cfg.executive(executive)
    p = cfg.protocol
    lm = OpenAIChat(lm_url, "lm", max_model_len=budget, max_new_tokens=int(p["max_new_tokens"]),
                    min_generation_tokens=int(p["min_generation_tokens"]), top_p=float(p["top_p"]),
                    tokenizer_path=str(cfg.local_model_path(ex["checkpoint"])))
    sm = OpenAIChat(sm_url, "sm", max_model_len=int(cfg.raw["memory_server"]["max_model_len"]),
                    max_new_tokens=int(p["sm_max_new_tokens"]), min_generation_tokens=64, top_p=1.0)
    return lm, sm


async def _run_spec_fresh_clients(cfg: Config, spec: RunSpec, lm_url: str, sm_url: str, prompts) -> dict:
    # clientes criados dentro do laço de eventos de cada asyncio.run
    lm, sm = make_clients(cfg, spec.executive, spec.budget, lm_url, sm_url)
    return await run_spec(cfg, spec, lm, sm, prompts)


def run_plan(cfg: Config, specs: list[RunSpec], manage_servers: bool = True) -> None:
    prompts = load_prompts(cfg.memo_repo)
    pending = [s for s in specs if not spec_complete(cfg, s)]
    print(f"[plano] {len(specs)} configurações, {len(pending)} pendentes")
    by_lm: dict[tuple[str, int], list[RunSpec]] = defaultdict(list)
    for s in pending:
        by_lm[(s.executive, s.budget)].append(s)

    for (executive, budget), group in by_lm.items():
        ex = cfg.executive(executive)
        lm_server = srv.executive_server(cfg, executive, budget) if manage_servers else None
        by_bench: dict[str, list[RunSpec]] = defaultdict(list)
        for s in group:
            by_bench[s.benchmark].append(s)
        try:
            if lm_server:
                lm_server.start(int(cfg.servers["startup_timeout_s"]))
            lm_url = lm_server.base_url if lm_server else f"http://{cfg.servers['host']}:{cfg.servers['lm_port']}/v1"
            for bench, bench_specs in by_bench.items():
                needs_memory = any(s.variant != "P_null" for s in bench_specs)
                sm_server = srv.memory_server(cfg, bench, ex["memory_backend"]) if (manage_servers and needs_memory) else None
                try:
                    if sm_server:
                        sm_server.start(int(cfg.servers["startup_timeout_s"]))
                    sm_url = sm_server.base_url if sm_server else f"http://{cfg.servers['host']}:{cfg.servers['sm_port']}/v1"
                    for spec in sorted(bench_specs, key=lambda s: (s.variant, s.repeat)):
                        asyncio.run(_run_spec_fresh_clients(cfg, spec, lm_url, sm_url, prompts))
                finally:
                    if sm_server:
                        sm_server.stop()
        finally:
            if lm_server:
                lm_server.stop()
