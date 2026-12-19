#!/usr/bin/env bash
set -eo pipefail
app=$(cd "$(dirname "$0")" && pwd)
cd "$app/.."
export PYTHONPATH="$app:$PWD/investllm:$PWD/link/testdeps${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PW_OUTPUT_ROOT="${PW_OUTPUT_ROOT:-$PWD/link/investllm/studio}"
if [ "$#" -eq 0 ]; then
    set -- -m uvicorn demo.backend.main:app --host 127.0.0.1 --port 7860
fi
exec "${PW_PYTHON:-python3}" "$@"
