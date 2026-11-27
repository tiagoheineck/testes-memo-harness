#!/usr/bin/env python3
"""Linha de comando do experimento.

Ordem típica:
  python run.py prepare                 # subamostras fixas de perguntas
  python run.py fitcheck                # o que cabe na RTX 3090
  python run.py plan --stage A          # mostra as configurações
  python run.py run --stage pilot       # piloto
  python run.py official-check --bench msq --n 50   # compara P4 com o script oficial
  python run.py run --stage A           # Fase A (retomável: pode interromper e rodar de novo)
  python run.py run --stage B
  python run.py run --stage extra32b
  python run.py run --stage repeats
  python run.py judge                   # julga todas as respostas
  python run.py analyze                 # tabelas, testes e figuras
  python run.py annotate --per-config 10
  python run.py export-manual           # amostras para validação humana
  python run.py kappa --file results/manual/juiz_200.csv
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from memo_exp.config import RunSpec, build_plan, load_config
from memo_exp import servers as srv


def cmd_prepare(cfg, args):
    from memo_exp.data import prepare_subsets
    print(json.dumps(prepare_subsets(cfg), indent=1))


def cmd_plan(cfg, args):
    from memo_exp.runner import spec_complete
    specs = build_plan(cfg, args.stage)
    n_q = 0
    from memo_exp.data import load_subset
    for s in specs:
        n_q += len(load_subset(cfg, s.benchmark, s.n_questions))
    done = sum(spec_complete(cfg, s) for s in specs)
    print(f"Etapa {args.stage}: {len(specs)} configurações ({done} completas), {n_q} execuções de pergunta")
    for k, v in Counter((s.executive, s.budget) for s in specs).items():
        print(f"  {k[0]:10s} ctx={k[1]:6d}: {v} configurações")
    if args.verbose:
        for s in specs:
            print("   ", s.key, "OK" if spec_complete(cfg, s) else "")


def _warn_busy_gpu():
    for g in srv.gpu_memory_report():
        if g["used_mib"] > 1024:
            print(f"ATENÇÃO: GPU {g['gpu']} já tem {g['used_mib']} MiB em uso por outro processo (veja `nvidia-smi`).")


def cmd_run(cfg, args):
    _warn_busy_gpu()
    from memo_exp.runner import run_plan
    specs = build_plan(cfg, args.stage)
    if args.executive:
        specs = [s for s in specs if s.executive in args.executive]
    if args.bench:
        specs = [s for s in specs if s.benchmark in args.bench]
    if args.variant:
        specs = [s for s in specs if s.variant in args.variant]
    run_plan(cfg, specs, manage_servers=not args.no_servers)


def cmd_fitcheck(cfg, args):
    """Sobe cada combinação executivo + MEMORY e confirma que inicia com o orçamento pedido."""
    combos = []
    stages = args.stage or ["A", "B", "extra32b"]
    for st in stages:
        for s in build_plan(cfg, st):
            combos.append((s.executive, s.budget, s.benchmark))
    for g in srv.gpu_memory_report():
        print(f"GPU {g['gpu']}: {g['used_mib']} de {g['total_mib']} MiB em uso antes de começar")
        if g["used_mib"] > 1024:
            print("  ATENÇÃO: há outro processo usando a GPU. Os testes abaixo vão falhar por falta de memória"
                  " até que ele seja encerrado (veja `nvidia-smi`).")
    seen, report = set(), []
    for ex_name, budget, bench in combos:
        if args.executive and ex_name not in args.executive:
            continue
        if (ex_name, budget) in seen:
            continue
        seen.add((ex_name, budget))
        ex = cfg.executive(ex_name)
        sm = srv.memory_server(cfg, bench, ex["memory_backend"])
        lm = srv.executive_server(cfg, ex_name, budget)
        row = {"executive": ex_name, "checkpoint": ex["checkpoint"], "budget": budget,
               "memory_backend": ex["memory_backend"], "ok": False}
        try:
            sm.start(int(cfg.servers["startup_timeout_s"]))
            lm.start(int(cfg.servers["startup_timeout_s"]))
            row["ok"] = True
            row["gpu_after_start"] = srv.gpu_memory_report()
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)[-1500:]
        finally:
            lm.stop()
            sm.stop()
        used = (row.get("gpu_after_start") or [{}])[0].get("used_mib")
        print(("  OK   " if row["ok"] else "  FALHA") + f" {ex_name} ctx={budget} ({ex['checkpoint']})"
              + (f"  [{used} MiB em uso com os dois servidores]" if used else ""))
        if not row["ok"]:
            print("        " + row.get("error", "").replace("\n", "\n        "))
        report.append(row)
    out = cfg.logs_dir / "fitcheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Relatório em {out}. Se o 14B falhar em int8, troque `precision: awq` no YAML e rode de novo.")


def cmd_judge(cfg, args):
    from memo_exp import judge
    server = None if args.no_servers else srv.judge_server(cfg)
    try:
        if server:
            server.start(int(cfg.servers["startup_timeout_s"]))
        url = server.base_url if server else f"http://{cfg.servers['host']}:{cfg.servers['judge_port']}/v1"
        if cfg.raw["judge"]["backend"] == "deepeval" or args.deepeval:
            judge.judge_deepeval(cfg, url)
        if cfg.raw["judge"]["backend"] == "simple":
            asyncio.run(judge.judge_all(cfg, url))
    finally:
        if server:
            server.stop()


def cmd_analyze(cfg, args):
    from memo_exp.analysis import run_analysis
    run_analysis(cfg, args.root)


def cmd_annotate(cfg, args):
    from memo_exp.trajectories import annotate
    server = None if args.no_servers else srv.judge_server(cfg)
    try:
        if server:
            server.start(int(cfg.servers["startup_timeout_s"]))
        url = server.base_url if server else f"http://{cfg.servers['host']}:{cfg.servers['judge_port']}/v1"
        asyncio.run(annotate(cfg, url, args.per_config, args.root))
    finally:
        if server:
            server.stop()


def cmd_export_manual(cfg, args):
    from memo_exp.judge import export_manual_sample
    from memo_exp.trajectories import export_manual_trajectories
    out = cfg.results_dir / "manual"
    out.mkdir(parents=True, exist_ok=True)
    export_manual_sample(cfg, args.n_judge, out / f"juiz_{args.n_judge}.csv")
    export_manual_trajectories(cfg, args.n_traj, out / f"trajetorias_{args.n_traj}.csv", args.root)


def cmd_kappa(cfg, args):
    from memo_exp.judge import kappa_from_csv
    print(json.dumps(kappa_from_csv(Path(args.file), args.col_a, args.col_b), indent=1))


def cmd_official_check(cfg, args):
    """Roda o script oficial do P4 nas perguntas do piloto e grava no formato deste projeto."""
    from memo_exp.data import load_subset, read_jsonl
    bench, ex_name, budget = args.bench, args.executive, args.budget
    b = cfg.benchmarks[bench]
    ids = {q["question_no"] for q in load_subset(cfg, bench, args.n)}
    work = cfg.results_dir / "official_check"
    work.mkdir(parents=True, exist_ok=True)
    qfile = work / f"{bench}_questions_{args.n}.jsonl"
    key = "query_id"
    with open(cfg.benchmark_questions_file(bench), encoding="utf-8") as fi, open(qfile, "w", encoding="utf-8") as fo:
        for line in fi:
            if json.loads(line).get(key) in ids:
                fo.write(line)
    script = {"msq": "eval_msq_trng_structured_multi_step.py", "nqa": "eval_nqa_trng_structured_multi_step.py",
              "bcp": "eval_bcp_trng_structured_multi_step.py"}[bench]
    qarg = {"msq": ["--msq_qns_path", str(qfile), "--max_num_questions", str(args.n)],
            "nqa": ["--nqa_qns_path", str(qfile), "--max_num_docs", str(b.get("loader_arg") or 10)],
            "bcp": ["--bcp_qns_path", str(qfile), "--max_num_questions", str(b.get("loader_arg") or 300)]}[bench]
    t = cfg.protocol["structured"]
    out_json = work / f"official_{ex_name}_ctx{budget}_{bench}.json"
    cmd = [sys.executable, script, "--lm_port", str(cfg.servers["lm_port"]), "--sm_port", str(cfg.servers["sm_port"]),
           *qarg, "--output_path", str(out_json), "--max_concurrent", str(cfg.raw["concurrency"]["questions"]),
           "--max_entity_turns", str(t["max_entity_turns"]), "--max_answer_turns", str(t["max_answer_turns"]),
           "--dead_end_threshold", str(t["dead_end_threshold"])]
    for k in ["lm_grounding_temperature", "sm_grounding_temperature", "lm_entity_temperature", "sm_entity_temperature",
              "lm_answer_temperature", "sm_answer_temperature", "lm_final_temperature"]:
        cmd += [f"--{k}", str(t[k])]
    ex = cfg.executive(ex_name)
    sm = srv.memory_server(cfg, bench, ex["memory_backend"])
    lm = srv.executive_server(cfg, ex_name, budget)
    try:
        sm.start(int(cfg.servers["startup_timeout_s"]))
        lm.start(int(cfg.servers["startup_timeout_s"]))
        # o script oficial tenta avaliar com DeepEval no final; a saída JSON já está gravada antes disso
        subprocess.run(cmd, cwd=cfg.memo_repo / "evaluation_pipeline" / "structured_multi_turn", check=False)
    finally:
        lm.stop()
        sm.stop()
    if not out_json.exists():
        raise SystemExit(f"O script oficial não gerou {out_json}")
    data = json.load(open(out_json, encoding="utf-8"))
    spec = RunSpec("official_check", ex_name, budget, bench, "P4_official", 0, args.n)
    raw = spec.raw_path(cfg)
    raw.parent.mkdir(parents=True, exist_ok=True)
    with open(raw, "w", encoding="utf-8") as f:
        for r in data:
            if not r:
                continue
            ok = bool(r.get("model_final_response")) and "error" not in r
            f.write(json.dumps({"question_no": r["question_no"], "question": r["question"], "groundtruth": r["groundtruth"],
                                "benchmark": bench, "executive": ex_name, "budget": budget, "variant": "P4_official",
                                "repeat": 0, "status": "ok" if ok else "failed",
                                "model_final_response": r.get("model_final_response", ""),
                                "model_final_response_justification": r.get("model_final_response_justification", ""),
                                "cost": {}, "behaviour": {}}, ensure_ascii=False) + "\n")
    print(f"Saída oficial convertida em {raw}. Rode `python run.py judge` e compare com pilot/{ex_name}/ctx{budget}/{bench}/P4_r0.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare")
    p = sub.add_parser("plan"); p.add_argument("--stage", required=True); p.add_argument("-v", "--verbose", action="store_true")
    p = sub.add_parser("run"); p.add_argument("--stage", required=True)
    p.add_argument("--executive", nargs="*"); p.add_argument("--bench", nargs="*"); p.add_argument("--variant", nargs="*")
    p.add_argument("--no-servers", action="store_true", help="usa servidores já iniciados manualmente")
    p = sub.add_parser("fitcheck"); p.add_argument("--stage", nargs="*"); p.add_argument("--executive", nargs="*")
    p = sub.add_parser("judge"); p.add_argument("--no-servers", action="store_true"); p.add_argument("--deepeval", action="store_true")
    p = sub.add_parser("analyze"); p.add_argument("--root", default="main")
    p = sub.add_parser("annotate"); p.add_argument("--per-config", type=int, default=10); p.add_argument("--root", default="main")
    p.add_argument("--no-servers", action="store_true")
    p = sub.add_parser("export-manual"); p.add_argument("--n-judge", type=int, default=200)
    p.add_argument("--n-traj", type=int, default=100); p.add_argument("--root", default="main")
    p = sub.add_parser("kappa"); p.add_argument("--file", required=True)
    p.add_argument("--col-a", default="judge_correct"); p.add_argument("--col-b", default="human_correct (0/1)")
    p = sub.add_parser("official-check"); p.add_argument("--bench", required=True)
    p.add_argument("--executive", default="q14b"); p.add_argument("--budget", type=int, default=32768)
    p.add_argument("--n", type=int, default=50)

    args = ap.parse_args()
    cfg = load_config(args.config)
    t0 = time.time()
    {"prepare": cmd_prepare, "plan": cmd_plan, "run": cmd_run, "fitcheck": cmd_fitcheck, "judge": cmd_judge,
     "analyze": cmd_analyze, "annotate": cmd_annotate, "export-manual": cmd_export_manual, "kappa": cmd_kappa,
     "official-check": cmd_official_check}[args.cmd](cfg, args)
    print(f"[fim] {args.cmd} em {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
