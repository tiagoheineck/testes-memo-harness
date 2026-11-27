#!/usr/bin/env python3
"""Baixa perguntas, modelos MEMORY, executivos e juiz para as pastas definidas no YAML.

Uso: python scripts/download_assets.py [--only data|memory|executives|judge|gguf] [--skip-32b]
Requer `huggingface-cli login` (o juiz Llama 3.1 é um repositório com licença a aceitar).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memo_exp.config import load_config  # noqa: E402

DATASET = "Glow-AI/MeMo"
DATA_FILES = {
    "musique_questions_chunks_1000.jsonl": "corpus_documents/musique/musique_questions_chunks_1000.jsonl",
    "narrativeqa_valid_questions_chunks.jsonl": "corpus_documents/narrativeqa/narrativeqa_valid_questions_chunks.jsonl",
}


def snapshot(cfg, repo_id: str) -> None:
    from huggingface_hub import snapshot_download
    dest = cfg.local_model_path(repo_id)
    if (dest / "config.json").exists():
        print(f"  já existe: {dest}")
        return
    print(f"  baixando {repo_id} -> {dest}")
    snapshot_download(repo_id, local_dir=dest, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", choices=["data", "memory", "executives", "judge", "gguf"])
    ap.add_argument("--skip-32b", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.only in (None, "data"):
        from huggingface_hub import hf_hub_download
        raw = cfg.benchmark_questions_file("msq").parent
        raw.mkdir(parents=True, exist_ok=True)
        for name, remote in DATA_FILES.items():
            if not (raw / name).exists():
                p = hf_hub_download(DATASET, remote, repo_type="dataset")
                (raw / name).write_bytes(Path(p).read_bytes())
                print(f"  dados: {name}")
        bcp = cfg.benchmark_questions_file("bcp")
        if not bcp.exists():
            # script oficial: baixa e decifra as perguntas do BrowseComp-Plus.
            # NÃO publique o arquivo decifrado (exigência do benchmark).
            script = cfg.memo_repo / "data_processing_utils" / "download_browsecomplus_questions.py"
            subprocess.run([sys.executable, str(script)], cwd=bcp.parent, check=True)
            print("  dados: browsecomp_plus_questions.jsonl (decifrado, mantenha local)")

    if args.only in (None, "memory"):
        for bench, b in cfg.benchmarks.items():
            snapshot(cfg, b["memory_model"])

    if args.only in (None, "executives"):
        for name in cfg.raw["executives"]:
            if args.skip_32b and name == "q32b":
                continue
            snapshot(cfg, cfg.executive(name)["checkpoint"])

    if args.only in (None, "judge"):
        snapshot(cfg, cfg.raw["judge"]["model"])

    if args.only in (None, "gguf"):
        # MEMORY em GGUF para o llama.cpp (usado só com o executivo de 32B)
        convert = Path(os.environ.get("LLAMACPP_DIR", "/opt/llama.cpp")) / "convert_hf_to_gguf.py"
        if not convert.exists():
            print(f"  llama.cpp não encontrado em {convert.parent}; conversão GGUF pulada")
            return
        cfg.gguf_dir.mkdir(parents=True, exist_ok=True)
        for b in cfg.benchmarks.values():
            hf_id = b["memory_model"]
            dst = cfg.gguf_dir / f"{hf_id.replace('/', '__')}.gguf"
            if not dst.exists():
                py = os.environ.get("LLAMACPP_PYTHON", sys.executable)
                subprocess.run([py, str(convert), str(cfg.local_model_path(hf_id)), "--outtype", "bf16",
                                "--outfile", str(dst)], check=True)
                print(f"  gguf: {dst.name}")


if __name__ == "__main__":
    main()
