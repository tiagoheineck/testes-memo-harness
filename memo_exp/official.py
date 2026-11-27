"""Ponte para o repositório oficial do MEMO.

Os prompts e os carregadores de perguntas vêm diretamente do código dos autores,
para que as variantes deste estudo difiram do artigo só no fluxo de controle.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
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


def _load_function(path: Path, name: str) -> Callable:
    """Extrai uma única função de um script oficial sem executar o resto do arquivo
    (o script importa utilitários que leem arquivos de dados não publicados)."""
    import ast

    src = Path(path).read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns: dict = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
            return ns[name]
    raise AttributeError(f"{name} não encontrada em {path}")


def load_prompts(repo: Path) -> OfficialPrompts:
    repo = Path(repo)
    if not (repo / "evaluation_pipeline").exists():
        raise FileNotFoundError(f"Repositório oficial do MEMO não encontrado em {repo}. Rode scripts/setup_wsl.sh.")
    _add_paths(repo)
    import general_eval_prompt_utils as gp  # type: ignore
    import model_utils as mu  # type: ignore

    naive_loop = _load_function(
        repo / "evaluation_pipeline/unstructured_multi_turn_baseline/eval_msq_trng_naive_multi_step.py",
        "generate_naive_loop_prompt",
    )
    return OfficialPrompts(
        lm_to_sm_v1=gp.generate_prompt_from_LM_to_SM_general_v1,
        naive_loop=naive_loop,
        grounding=gp.generate_grounding_subquestions,
        entity_pinning=gp.generate_entity_pinning_prompt,
        answer_seeking=gp.generate_answer_seeking_prompt,
        final_answer=gp.format_LM_final_answer,
        sm_prompt=mu.prepare_prompt_for_checking_mem_knowledge,
    )


def load_questions(repo: Path, loader: str, path: Path, loader_arg=None) -> list[dict]:
    """Lê as perguntas com o mesmo mapeamento de campos dos carregadores oficiais
    (musique_data_utils, nqa_data_utils, bcp_data_utils).

    Os módulos oficiais não são importados aqui porque, ao serem importados, abrem arquivos
    de negativos em data_synthesis_pipeline/final_generated_data/ que não fazem parte do
    repositório publicado (um deles, musique_negative_2N, nem foi divulgado).
    """
    import json

    repo = Path(repo)
    with open(path, encoding="utf-8") as f:
        raw = [json.loads(line) for line in f if line.strip()]

    if loader == "msq":
        rows = [{"question_no": d.get("query_id"), "question": d.get("question"),
                 "groundtruth": d.get("answers", []), "hop": d.get("hop")} for d in raw]
        return rows[:loader_arg] if loader_arg else rows

    if loader == "nqa":
        _add_paths(repo)
        from nqa_subset_utils import SUBSET_10_DOC_IDS, SUBSET_5_1_DOC_IDS, SUBSET_5_2_DOC_IDS  # type: ignore
        subset = {10: SUBSET_10_DOC_IDS, 51: SUBSET_5_1_DOC_IDS, 52: SUBSET_5_2_DOC_IDS}.get(loader_arg)
        rows = []
        for d in raw:
            if subset is not None and d.get("document_id") not in subset:
                continue
            rows.append({"question_no": d.get("query_id"), "question": d.get("question"),
                         "groundtruth": d.get("answers", []), "document_id": d.get("document_id")})
        return rows

    if loader == "bcp":
        ids_file = repo / "data_synthesis_pipeline" / "data_subsets" / "bcp_300_queries_id.json"
        with open(ids_file, encoding="utf-8") as f:
            subset = {str(x) for x in json.load(f)}
        skip = set(_bcp_skip_ids(repo))
        return [{"question_no": d.get("query_id"), "question": d.get("query"), "groundtruth": d.get("answer")}
                for d in raw if str(d.get("query_id")) in subset and str(d.get("query_id")) not in skip]

    raise ValueError(f"Carregador desconhecido: {loader}")


def _bcp_skip_ids(repo: Path) -> list[str]:
    """Lê BROWSECOMP_QUERY_IDS_TO_SKIP do código oficial sem executar o módulo."""
    import ast

    src = (Path(repo) / "data_synthesis_pipeline" / "bcp_data_utils.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "BROWSECOMP_QUERY_IDS_TO_SKIP" for t in node.targets):
            return [str(x) for x in ast.literal_eval(node.value)]
    return []


def deepeval_multi_answer(repo: Path):
    _add_paths(Path(repo))
    from deepeval_utils import run_evaluation_multi_answer  # type: ignore
    return run_evaluation_multi_answer
