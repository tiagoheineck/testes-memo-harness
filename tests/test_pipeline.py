"""Teste de ponta a ponta sem GPU: runner com modelos falsos -> arquivo julgado sintético -> análise."""
import asyncio
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memo_exp.analysis import run_analysis  # noqa: E402
from memo_exp.config import Config, RunSpec, load_config  # noqa: E402
from memo_exp.data import read_jsonl  # noqa: E402
from memo_exp.runner import run_spec, spec_complete  # noqa: E402
from test_protocols import PROMPTS, FakeLM, FakeSM  # noqa: E402


def tmp_config(tmp_path: Path) -> Config:
    base = load_config()
    raw = copy.deepcopy(base.raw)
    raw["paths"].update(subsets_dir=str(tmp_path / "subsets"), results_dir=str(tmp_path / "results"),
                        logs_dir=str(tmp_path / "logs"))
    raw["protocol"]["structured"].update(max_entity_turns=3, max_answer_turns=3)
    raw["analysis"]["bootstrap_iterations"] = 200
    cfg = Config(raw=raw, path=base.path)
    cfg.subsets_dir.mkdir(parents=True)
    qs = [{"question_no": f"2hop__{i}", "question": f"q{i}?", "groundtruth": ["June 1982"], "hop": "2hop"} for i in range(6)]
    for b in ("msq", "nqa", "bcp"):
        (cfg.subsets_dir / f"{b}.json").write_text(json.dumps({"questions": qs}))
    return cfg


def test_runner_writes_resumable_records(tmp_path):
    cfg = tmp_config(tmp_path)
    for variant in ("P_null", "P0", "P1", "P2", "P3", "P4"):
        spec = RunSpec("main", "q7b", 32768, "msq", variant, 0)

        async def go():
            return await run_spec(cfg, spec, FakeLM(), FakeSM(), PROMPTS)

        asyncio.run(go())
        recs = read_jsonl(spec.raw_path(cfg))
        assert len(recs) == 6 and all(r["status"] == "ok" for r in recs), variant
        assert spec_complete(cfg, spec)
        assert recs[0]["cost"]["lm_calls"] >= 1
        # retomada: rodar de novo não duplica
        asyncio.run(go())
        assert len(read_jsonl(spec.raw_path(cfg))) == 6


def test_analysis_on_synthetic_judged_results(tmp_path):
    cfg = tmp_config(tmp_path)
    rng = random.Random(0)
    acc = {"P_null": 0.2, "P0": 0.35, "P1": 0.4, "P2": 0.45, "P3": 0.42, "P4": 0.5}
    for ex, size_bonus in [("q1_5b", -0.15), ("q3b", -0.08), ("q7b", 0.0), ("q14b", 0.05)]:
        for bud, variants in [(32768, list(acc)), (16384, ["P1", "P4"])]:
            for bench in ("msq", "nqa", "bcp"):
                for v in variants:
                    spec = RunSpec("main", ex, bud, bench, v, 0)
                    p = spec.judged_path(cfg)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with open(p, "w") as f:
                        for i in range(60):
                            # ganho do protocolo encolhe com o tamanho (H1)
                            prob = acc[v] + size_bonus + (0.1 if v == "P4" and size_bonus < 0 else 0)
                            f.write(json.dumps({
                                "executive": ex, "budget": bud, "benchmark": bench, "variant": v, "repeat": 0,
                                "question_no": f"q{i}", "correct": int(rng.random() < prob), "status": "ok",
                                "n_attempts": 1, "em": 0, "f1": 0.0, "wall_time_s": 1.0,
                                "cost": {"lm_calls": 3, "lm_prompt_tokens": 1000 * (1 + variants.index(v)),
                                         "lm_completion_tokens": 100, "sm_calls": 4},
                                "behaviour": {"n_subquestions": 4, "idk_rate": 0.25}}) + "\n")
    out = run_analysis(cfg, "main")
    for name in ["acuracia.csv", "mcnemar_P4_vs_outras.csv", "tost_equivalencia.csv", "efeito_orcamento_QP3.csv",
                 "custos_e_comportamento.csv", "interacao_QP1.txt"]:
        assert (out / name).exists(), name
    import pandas as pd
    t = pd.read_csv(out / "tost_equivalencia.csv")
    assert set(t.contrast) == {"P4 - P0", "P4 - P1"}
    assert (t.n_pairs == 180).all()
    q3 = pd.read_csv(out / "efeito_orcamento_QP3.csv")
    assert len(q3) == 4
