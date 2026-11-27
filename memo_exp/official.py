"""Ponte para o repositório oficial do MEMO.

Os prompts e os carregadores de perguntas vêm diretamente do código dos autores,
para que as variantes deste estudo difiram do artigo só no fluxo de controle.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable


@dataclass
class OfficialPrompts:
    lm_to_sm_v1: Callable[[str], str]              # consulta única (single-turn)
    naive_loop: Callable[[str, list], str]         # laço não estruturado
    grounding: Callable[[str], str]                # etapa 1
    entity_pinning: Callable[..., str]             # etapa 2
    answer_seeking: Callable[..., str]             # etapa 3
    final_answer: Callable[..., str]               # síntese final
    sm_prompt: Callable[[str], str]                # prompt enviado ao MEMORY


def _add_paths(repo: Path) -> None:
    for sub in ["data_synthesis_pipeline", "evaluation_pipeline"]:
        p = str(repo / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_prompts(repo: Path) -> OfficialPrompts:
    repo = Path(repo)
    if not (repo / "evaluation_pipeline").exists():
        raise FileNotFoundError(f"Repositório oficial do MEMO não encontrado em {repo}. Rode scripts/setup_wsl.sh.")
    _add_paths(repo)
    import general_eval_prompt_utils as gp  # type: ignore
    import model_utils as mu  # type: ignore

    naive = _load_module(
        repo / "evaluation_pipeline/unstructured_multi_turn_baseline/eval_msq_trng_naive_multi_step.py",
        "memo_official_naive_msq",
    )
    return OfficialPrompts(
        lm_to_sm_v1=gp.generate_prompt_from_LM_to_SM_general_v1,
        naive_loop=naive.generate_naive_loop_prompt,
        grounding=gp.generate_grounding_subquestions,
        entity_pinning=gp.generate_entity_pinning_prompt,
        answer_seeking=gp.generate_answer_seeking_prompt,
        final_answer=gp.format_LM_final_answer,
        sm_prompt=mu.prepare_prompt_for_checking_mem_knowledge,
    )


def load_questions(repo: Path, loader: str, path: Path, loader_arg=None) -> list[dict]:
    """Usa os carregadores oficiais; cada item tem question_no, question e groundtruth."""
    _add_paths(Path(repo))
    if loader == "msq":
        from musique_data_utils import load_questions_with_evidence_docs_musique  # type: ignore
        rows = load_questions_with_evidence_docs_musique(str(path), loader_arg)
        raw = {}
        with open(path, encoding="utf-8") as f:
            import json
            for line in f:
                d = json.loads(line)
                raw[d.get("query_id")] = d
        for r in rows:
            r["hop"] = raw.get(r["question_no"], {}).get("hop")
        return rows
    if loader == "nqa":
        from nqa_data_utils import load_questions_with_evidence_docs_nqa  # type: ignore
        rows = load_questions_with_evidence_docs_nqa(str(path), loader_arg)
        for r in rows:
            r["document_id"] = str(r["question_no"]).split("_q")[0].replace("narrativeqa_", "")
        return rows
    if loader == "bcp":
        from bcp_data_utils import load_questions_with_evidence_docs  # type: ignore
        return load_questions_with_evidence_docs(str(path), loader_arg)
    raise ValueError(f"Carregador desconhecido: {loader}")


def deepeval_multi_answer(repo: Path):
    _add_paths(Path(repo))
    from deepeval_utils import run_evaluation_multi_answer  # type: ignore
    return run_evaluation_multi_answer
