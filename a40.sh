#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
export HF_HOME="${HF_HOME:-/workspace/hf}"
mkdir -p results
python -m pip freeze > results/environment.txt
git rev-parse HEAD > results/commit.txt
python benchmark.py main.jsonl --full
for m in q3 mini q7 medium; do
    python -u run.py main.jsonl results/main "$m" --batch "${BATCH:-16}" "$@" 2>&1 | tee -a "results/$m.log"
    python analyze.py results/main
done
