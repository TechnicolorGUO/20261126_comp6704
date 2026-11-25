#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit job.sh to Slurm to run the GPU stages." >&2
    exit 2
fi
for stage in prepare reference smoke benchmark sweep train evaluate summarize; do
    echo "$(date -Is) $stage"
    python -m prefopt "$stage" "$@"
done
