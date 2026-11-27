#!/usr/bin/env bash
# Preparação do ambiente no WSL2 (Ubuntu 22.04+) com a RTX 3090.
# O vLLM não roda no Windows nativo; tudo aqui é executado dentro do WSL2.
# Uso: bash scripts/setup_wsl.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MEMO_REPO="${MEMO_REPO:-$HOME/MeMo}"
VENV="${VENV:-$HOME/venvs/memo-protocolo}"
MEMO_COMMIT="${MEMO_COMMIT:-}"   # opcional: fixe um commit para reprodutibilidade

echo "== 1. Verificando GPU"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

echo "== 2. Repositório oficial do MEMO em $MEMO_REPO"
if [ ! -d "$MEMO_REPO/.git" ]; then
  git clone https://github.com/arunv3rma/MeMo "$MEMO_REPO"
fi
if [ -n "$MEMO_COMMIT" ]; then git -C "$MEMO_REPO" checkout "$MEMO_COMMIT"; fi
git -C "$MEMO_REPO" rev-parse HEAD | tee "$PROJECT_DIR/logs_memo_commit.txt"

echo "== 3. Ambiente Python em $VENV"
python3.10 -m venv "$VENV" || python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install -r "$PROJECT_DIR/requirements.txt"

echo "== 4. Login no Hugging Face (necessário para o juiz Llama 3.1)"
huggingface-cli whoami || huggingface-cli login

echo "== 5. Download de dados e modelos"
cd "$PROJECT_DIR"
MEMO_REPO="$MEMO_REPO" python scripts/download_assets.py

echo "== 6. (Opcional) llama.cpp para rodar o MEMORY na CPU junto com o executivo de 32B"
if [ "${WITH_LLAMACPP:-1}" = "1" ]; then
  if [ ! -d "$HOME/llama.cpp" ]; then git clone https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"; fi
  cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" -DGGML_CUDA=OFF
  cmake --build "$HOME/llama.cpp/build" -j --target llama-server
  pip install -r "$HOME/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
  mkdir -p "$HOME/models/gguf"
  for m in $(python - <<'PY'
from memo_exp.config import load_config
c = load_config()
print(" ".join(b["memory_model"] for b in c.benchmarks.values()))
PY
); do
    src="$HOME/models/${m//\//__}"
    dst="$HOME/models/gguf/${m//\//__}.gguf"
    [ -f "$dst" ] || python "$HOME/llama.cpp/convert_hf_to_gguf.py" "$src" --outtype bf16 --outfile "$dst"
  done
fi

echo "== 7. Subamostras"
MEMO_REPO="$MEMO_REPO" python run.py prepare
echo "Pronto. Próximo passo: python run.py fitcheck"
