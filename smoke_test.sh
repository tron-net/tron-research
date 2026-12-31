#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pythonBin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then
    pythonBin=.venv/bin/python
fi
# Bound compiler workers on the 4-vCPU host; keep exec for checkpoint signals.
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
if [[ "${1:-}" == --v4 ]]; then
    shift
    exec timeout -k 50s 29m "$pythonBin" -u -m slate.screen "$@"
fi
exec "$pythonBin" -u -m slate.smoke "$@"
