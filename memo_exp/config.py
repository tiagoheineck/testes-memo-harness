"""Leitura da configuração e definição das execuções (RunSpec)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _expand(p: str | None) -> Path | None:
    if p is None:
        return None
    path = Path(os.path.expanduser(str(p)))
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class Config:
    raw: dict[str, Any]
    path: Path

    # ---- caminhos -------------------------------------------------------
    @property
    def memo_repo(self) -> Path:
        return _expand(os.environ.get("MEMO_REPO") or self.raw["paths"]["memo_repo"])

    @property
    def models_dir(self) -> Path:
        return _expand(os.environ.get("MODELS_DIR") or self.raw["paths"]["models_dir"])

    @property
    def gguf_dir(self) -> Path:
        return _expand(os.environ.get("GGUF_DIR") or self.raw["memory_server"]["gguf_dir"])

    @property
    def llamacpp_binary(self) -> Path:
        return _expand(os.environ.get("LLAMACPP_BINARY") or self.raw["memory_server"]["llamacpp_binary"])

    @property
    def subsets_dir(self) -> Path:
        return _expand(self.raw["paths"]["subsets_dir"])

    @property
    def results_dir(self) -> Path:
        return _expand(self.raw["paths"]["results_dir"])

    @property
    def logs_dir(self) -> Path:
        return _expand(self.raw["paths"]["logs_dir"])

    # ---- blocos ---------------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def benchmarks(self) -> dict[str, dict]:
        return self.raw["benchmarks"]

    @property
    def protocol(self) -> dict:
        return self.raw["protocol"]

    @property
    def servers(self) -> dict:
        return self.raw["servers"]

    @property
    def analysis(self) -> dict:
        return self.raw["analysis"]

    def executive(self, name: str) -> dict:
        ex = dict(self.raw["executives"][name])
        ex["name"] = name
        ex["checkpoint"] = ex.get("fixed_checkpoint") or ex[self.raw["precision"]]
        ex["precision"] = "fixed" if ex.get("fixed_checkpoint") else self.raw["precision"]
        ex.setdefault("memory_backend", self.raw["memory_server"]["backend"])
        return ex

    def local_model_path(self, hf_id: str) -> Path:
        """Caminho local onde download_assets.py salva um repositório do HF."""
        return self.models_dir / hf_id.replace("/", "__")

    def benchmark_questions_file(self, bench: str) -> Path:
        return _expand(self.benchmarks[bench]["questions_file"])


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "experiment.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, path=path)


@dataclass(frozen=True)
class RunSpec:
    """Uma configuração experimental: executivo × orçamento × benchmark × variante × repetição."""

    root: str          # "main" ou "pilot"
    executive: str
    budget: int
    benchmark: str
    variant: str
    repeat: int
    n_questions: int | None = None

    @property
    def key(self) -> str:
        return f"{self.root}/{self.executive}/ctx{self.budget}/{self.benchmark}/{self.variant}_r{self.repeat}"

    def raw_path(self, cfg: Config) -> Path:
        return cfg.results_dir / "raw" / f"{self.key}.jsonl"

    def judged_path(self, cfg: Config) -> Path:
        return cfg.results_dir / "judged" / f"{self.key}.jsonl"


def build_plan(cfg: Config, stage: str) -> list[RunSpec]:
    st = cfg.raw["stages"][stage]
    root = st.get("root", "main")
    variants = st.get("variants") or cfg.raw["variants"]
    specs = []
    for ex in st["executives"]:
        for budget in st["budgets"]:
            for bench in st["benchmarks"]:
                for variant in variants:
                    for rep in st.get("repeats", [0]):
                        specs.append(RunSpec(root, ex, int(budget), bench, variant, int(rep), st.get("n_questions")))
    return specs
