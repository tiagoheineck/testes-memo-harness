"""Análise estatística (seção "Análise estatística" da proposta)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .data import read_jsonl

VARIANT_ORDER = ["P_null", "P0", "P1", "P2", "P3", "P4"]


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def load_judged(cfg: Config, root: str = "main") -> pd.DataFrame:
    rows = []
    base = cfg.results_dir / "judged" / root
    for p in base.rglob("*.jsonl"):
        for r in read_jsonl(p):
            c = r.get("cost", {})
            b = r.get("behaviour", {})
            rows.append({
                "executive": r["executive"], "budget": int(r["budget"]), "benchmark": r["benchmark"],
                "variant": r["variant"], "repeat": int(r["repeat"]), "question_no": str(r["question_no"]),
                "uid": f"{r['benchmark']}:{r['question_no']}",
                "correct": int(r.get("correct", 0)), "em": r.get("em"), "f1": r.get("f1"),
                "status": r["status"], "n_attempts": r.get("n_attempts", 1),
                "lm_calls": c.get("lm_calls", 0), "sm_calls": c.get("sm_calls", 0),
                "lm_tokens": c.get("lm_prompt_tokens", 0) + c.get("lm_completion_tokens", 0),
                "lm_completion_tokens": c.get("lm_completion_tokens", 0),
                "sm_tokens": c.get("sm_prompt_tokens", 0) + c.get("sm_completion_tokens", 0),
                "wall_time_s": r.get("wall_time_s"),
                **{f"b_{k}": v for k, v in b.items()},
            })
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"Nenhum resultado julgado em {base}. Rode `python run.py judge` primeiro.")
    params = {name: cfg.raw["executives"][name]["params_b"] for name in cfg.raw["executives"]}
    df["params_b"] = df["executive"].map(params)
    df["log_params"] = np.log(df["params_b"])
    df["in_regression"] = df["executive"].map({n: cfg.raw["executives"][n].get("in_regression", True)
                                              for n in cfg.raw["executives"]})
    return df


# ---------------------------------------------------------------------------
# Ferramentas estatísticas
# ---------------------------------------------------------------------------
def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: vetores 0/1 pareados. Retorna discordâncias e p bicaudal exato."""
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n = n10 + n01
    p = 1.0 if n == 0 else float(stats.binomtest(n10, n, 0.5, alternative="two-sided").pvalue)
    return {"n10": n10, "n01": n01, "discordance": n / len(a) if len(a) else float("nan"), "p": p}


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out.tolist()


def paired_bootstrap_ci(d: np.ndarray, level: float, iters: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(d)
    if n == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(iters, n))
    means = d[idx].mean(axis=1)
    lo = (1 - level) / 2
    return float(np.quantile(means, lo)), float(np.quantile(means, 1 - lo))


def tost_paired(d: np.ndarray, margin: float) -> dict:
    """TOST para diferença pareada média (proporções em pontos percentuais)."""
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    if not se or math.isnan(se):
        return {"mean": mean, "se": se, "ci90_lo": mean, "ci90_hi": mean, "p_tost": float("nan"),
                "equivalent": abs(mean) < margin}
    z = stats.norm.ppf(0.95)
    p_lower = 1 - stats.norm.cdf((mean + margin) / se)   # H0: diff <= -margin
    p_upper = stats.norm.cdf((mean - margin) / se)       # H0: diff >= +margin
    lo, hi = mean - z * se, mean + z * se
    return {"mean": mean, "se": se, "ci90_lo": lo, "ci90_hi": hi, "p_tost": float(max(p_lower, p_upper)),
            "equivalent": bool(lo > -margin and hi < margin)}


def _paired(df: pd.DataFrame, va: str, vb: str, keys: list[str]) -> pd.DataFrame:
    a = df[df.variant == va].set_index(keys)["correct"]
    b = df[df.variant == vb].set_index(keys)["correct"]
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").reset_index()
    return j


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------
def accuracy_table(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    iters = int(cfg.analysis["bootstrap_iterations"])
    out = []
    for (ex, bud, bench, var, rep), g in df.groupby(["executive", "budget", "benchmark", "variant", "repeat"]):
        c = g["correct"].to_numpy()
        lo, hi = paired_bootstrap_ci(c.astype(float), 0.95, iters, cfg.seed)
        out.append({"executive": ex, "budget": bud, "benchmark": bench, "variant": var, "repeat": rep,
                    "n": len(c), "accuracy_pp": 100 * c.mean(), "ci95_lo_pp": 100 * lo, "ci95_hi_pp": 100 * hi,
                    "ok_rate": (g.status == "ok").mean(), "overflow_rate": (g.status == "context_overflow").mean(),
                    "failed_rate": (g.status == "failed").mean()})
    return pd.DataFrame(out)


def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby(["executive", "budget", "benchmark", "variant", "repeat"]).agg(
        n=("correct", "size"), lm_tokens_mean=("lm_tokens", "mean"), lm_calls_mean=("lm_calls", "mean"),
        sm_calls_mean=("sm_calls", "mean"), sm_tokens_mean=("sm_tokens", "mean"),
        wall_time_s_mean=("wall_time_s", "mean"), attempts_mean=("n_attempts", "mean"),
    ).reset_index()
    beh = [c for c in df.columns if c.startswith("b_")]
    if beh:
        b = df.groupby(["executive", "budget", "benchmark", "variant", "repeat"])[beh].mean().reset_index()
        agg = agg.merge(b, on=["executive", "budget", "benchmark", "variant", "repeat"])
    return agg


def mcnemar_table(df: pd.DataFrame, cfg: Config, reference: str = "P4") -> pd.DataFrame:
    iters = int(cfg.analysis["bootstrap_iterations"])
    rows = []
    d0 = df[df.repeat == 0]
    for (ex, bud, bench), g in d0.groupby(["executive", "budget", "benchmark"]):
        for v in VARIANT_ORDER:
            if v == reference or v not in set(g.variant):
                continue
            j = _paired(g, reference, v, ["uid"])
            if j.empty:
                continue
            a, b = j["a"].to_numpy(), j["b"].to_numpy()
            m = mcnemar_exact(a, b)
            d = (a - b).astype(float)
            lo, hi = paired_bootstrap_ci(d, 0.95, iters, cfg.seed)
            rows.append({"executive": ex, "budget": bud, "benchmark": bench, "contrast": f"{reference} - {v}",
                         "n": len(j), "diff_pp": 100 * d.mean(), "ci95_lo_pp": 100 * lo, "ci95_hi_pp": 100 * hi, **m})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_bh"] = benjamini_hochberg(t["p"].tolist())
    return t


def tost_table(df: pd.DataFrame, cfg: Config, reference: str = "P4", others=("P0", "P1")) -> pd.DataFrame:
    """Equivalência agregada nos três benchmarks, por executivo (QP4)."""
    margin = float(cfg.analysis["equivalence_margin_pp"])
    iters = int(cfg.analysis["bootstrap_iterations"])
    rows = []
    d0 = df[df.repeat == 0]
    for (ex, bud), g in d0.groupby(["executive", "budget"]):
        for v in others:
            j = _paired(g, reference, v, ["uid"])
            if j.empty:
                continue
            d = 100 * (j["a"] - j["b"]).to_numpy(dtype=float)
            t = tost_paired(d, margin)
            blo, bhi = paired_bootstrap_ci(d, 0.90, iters, cfg.seed)
            rows.append({"executive": ex, "budget": bud, "contrast": f"{reference} - {v}", "n_pairs": len(d),
                         "margin_pp": margin, "diff_pp": t["mean"], "ci90_lo_pp": t["ci90_lo"],
                         "ci90_hi_pp": t["ci90_hi"], "ci90_boot_lo_pp": blo, "ci90_boot_hi_pp": bhi,
                         "p_tost": t["p_tost"], "equivalent": t["equivalent"],
                         "discordance": float(np.mean(j["a"] != j["b"]))})
    return pd.DataFrame(rows)


def interaction_model(df: pd.DataFrame, cfg: Config) -> str:
    """QP1: logística acerto ~ variante × log(parâmetros) + benchmark, EP robusto por pergunta.

    Aproxima o modelo de efeitos mistos (1|pergunta) da proposta com erros-padrão agrupados
    por pergunta, que é robusto e não depende de convergência. O modelo bayesiano misto do
    statsmodels é ajustado em seguida como verificação de sensibilidade.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    main = int(cfg.analysis["main_budget"])
    d = df[(df.repeat == 0) & (df.budget == main) & (df.in_regression)].copy()
    d = d[d.variant != "P_null"]
    d["variant"] = pd.Categorical(d["variant"], categories=["P1", "P0", "P2", "P3", "P4"])
    out = []
    glm = smf.glm("correct ~ C(variant) * log_params + C(benchmark)", data=d,
                  family=sm.families.Binomial())
    res = glm.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["uid"])[0]})
    out.append("=== GLM logístico, EP agrupado por pergunta (referência: P1) ===")
    out.append(str(res.summary()))
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        mm = BinomialBayesMixedGLM.from_formula("correct ~ C(variant) * log_params + C(benchmark)",
                                                {"pergunta": "0 + C(uid)"}, d)
        out.append("\n=== Sensibilidade: GLM misto bayesiano (VB), intercepto aleatório por pergunta ===")
        out.append(str(mm.fit_vb().summary()))
    except Exception as e:  # noqa: BLE001
        out.append(f"\n(modelo misto não ajustado: {e})")
    return "\n".join(out)


def budget_effect_table(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """QP3: (P4 - P1) em 16k menos (P4 - P1) em 32k, por executivo, com bootstrap por pergunta."""
    iters = int(cfg.analysis["bootstrap_iterations"])
    main, short = int(cfg.analysis["main_budget"]), int(cfg.analysis["short_budget"])
    rows = []
    d0 = df[df.repeat == 0]
    for ex, g in d0.groupby("executive"):
        diffs = {}
        for bud in (main, short):
            j = _paired(g[g.budget == bud], "P4", "P1", ["uid"])
            if not j.empty:
                diffs[bud] = j.set_index("uid").eval("a - b")
        if len(diffs) < 2:
            continue
        both = pd.concat([diffs[short].rename("s"), diffs[main].rename("m")], axis=1, join="inner")
        dd = 100 * (both["s"] - both["m"]).to_numpy(dtype=float)
        lo, hi = paired_bootstrap_ci(dd, 0.95, iters, cfg.seed)
        rows.append({"executive": ex, "n": len(dd), "gain_P4_minus_P1_short_pp": 100 * both["s"].mean(),
                     "gain_P4_minus_P1_main_pp": 100 * both["m"].mean(), "diff_in_diff_pp": dd.mean(),
                     "ci95_lo_pp": lo, "ci95_hi_pp": hi})
    return pd.DataFrame(rows)


def repeat_variability(df: pd.DataFrame) -> pd.DataFrame:
    acc = df.groupby(["executive", "budget", "benchmark", "variant", "repeat"])["correct"].mean().reset_index()
    g = acc.groupby(["executive", "budget", "benchmark", "variant"])["correct"]
    t = g.agg(n_repeats="size", mean="mean", sd="std").reset_index()
    t = t[t.n_repeats > 1]
    t[["mean", "sd"]] *= 100
    return t.rename(columns={"mean": "accuracy_mean_pp", "sd": "accuracy_sd_pp"})


# ---------------------------------------------------------------------------
# Figuras (tema claro)
# ---------------------------------------------------------------------------
def plots(df: pd.DataFrame, acc: pd.DataFrame, costs: pd.DataFrame, cfg: Config, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("default")
    main = int(cfg.analysis["main_budget"])
    a = acc[(acc.repeat == 0) & (acc.budget == main)].copy()
    a["params_b"] = a["executive"].map({n: cfg.raw["executives"][n]["params_b"] for n in cfg.raw["executives"]})
    for bench, g in a.groupby("benchmark"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for v in VARIANT_ORDER:
            s = g[g.variant == v].sort_values("params_b")
            if not s.empty:
                ax.errorbar(s.params_b, s.accuracy_pp, yerr=[s.accuracy_pp - s.ci95_lo_pp, s.ci95_hi_pp - s.accuracy_pp],
                            marker="o", capsize=3, label=v)
        ax.set_xscale("log")
        ticks = sorted(g.params_b.unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}B" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Parâmetros do executivo (escala log)")
        ax.set_ylabel("Acurácia (%)")
        ax.set_title(f"{bench}: acurácia por variante e tamanho do executivo ({main // 1024}k)")
        ax.grid(alpha=0.3)
        ax.legend(ncol=3, fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"acuracia_vs_tamanho_{bench}.png", dpi=150)
        plt.close(fig)

    m = acc.merge(costs, on=["executive", "budget", "benchmark", "variant", "repeat"])
    m = m[(m.repeat == 0) & (m.budget == main)]
    pooled = m.groupby(["executive", "variant"]).apply(
        lambda g: pd.Series({"acc": np.average(g.accuracy_pp, weights=g.n_x),
                             "tokens": np.average(g.lm_tokens_mean, weights=g.n_x)}), include_groups=False).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ex, g in pooled.groupby("executive"):
        ax.scatter(g.tokens, g.acc, label=ex)
        for _, r in g.iterrows():
            ax.annotate(r.variant, (r.tokens, r.acc), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Tokens do executivo por pergunta (média, escala log)")
    ax.set_ylabel("Acurácia agregada (%)")
    ax.set_title("Fronteira acurácia–custo")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fronteira_acuracia_custo.png", dpi=150)
    plt.close(fig)


def run_analysis(cfg: Config, root: str = "main") -> Path:
    out = cfg.results_dir / "analysis" / root
    out.mkdir(parents=True, exist_ok=True)
    df = load_judged(cfg, root)
    df.to_csv(out / "dados_por_pergunta.csv", index=False)
    acc = accuracy_table(df, cfg)
    acc.to_csv(out / "acuracia.csv", index=False)
    costs = cost_table(df)
    costs.to_csv(out / "custos_e_comportamento.csv", index=False)
    mcnemar_table(df, cfg).to_csv(out / "mcnemar_P4_vs_outras.csv", index=False)
    tost_table(df, cfg).to_csv(out / "tost_equivalencia.csv", index=False)
    budget_effect_table(df, cfg).to_csv(out / "efeito_orcamento_QP3.csv", index=False)
    repeat_variability(df).to_csv(out / "variabilidade_repeticoes.csv", index=False)
    try:
        (out / "interacao_QP1.txt").write_text(interaction_model(df, cfg), encoding="utf-8")
    except ImportError:
        (out / "interacao_QP1.txt").write_text("statsmodels não instalado", encoding="utf-8")
    try:
        plots(df, acc, costs, cfg, out)
    except Exception as e:  # noqa: BLE001
        print(f"[aviso] figuras não geradas: {e}")
    summary = {"n_rows": len(df), "configs": int(df.groupby(["executive", "budget", "benchmark", "variant", "repeat"]).ngroups)}
    (out / "resumo.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[análise] resultados em {out}")
    return out
