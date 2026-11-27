#!/usr/bin/env bash
# Roda etapas em sequência, com log, pensado para execução desacompanhada no servidor.
# Uso: bash scripts/run_all.sh [etapas...]     ex.: bash scripts/run_all.sh A B extra32b repeats
# Sem argumentos: piloto completo (run + official-check + judge + analyze).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG="logs/run_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "===== $(date '+%F %T') $*"; "$@" || echo "!!!!! falhou: $* (seguindo)"; }

if [ $# -eq 0 ]; then
  step python run.py run --stage pilot
  for b in msq nqa bcp; do step python run.py official-check --bench "$b" --n 50; done
  step python run.py judge
  step python run.py analyze --root pilot
  step python run.py analyze --root official_check
else
  for st in "$@"; do step python run.py run --stage "$st"; done
  step python run.py judge
  step python run.py analyze
fi
echo "===== $(date '+%F %T') fim. Log: $LOG"
