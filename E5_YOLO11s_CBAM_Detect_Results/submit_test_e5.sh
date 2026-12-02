#!/bin/bash
#PBS -N E5_TEST_EVAL
#PBS -q gpu
#PBS -l select=1:ncpus=5:ngpus=1
#PBS -j oe
#PBS -V

set -euo pipefail

cd "$PBS_O_WORKDIR"

module load "${CUDA_MODULE:-cuda/12.8}"
if [[ -n "${RESEARCH_VENV:-}" ]]; then
    source "$RESEARCH_VENV/bin/activate"
fi

export PYTHONUNBUFFERED=1

echo "===== E5 TEST EVALUATION ====="
echo "Start time: $(date)"
echo "Host: $(hostname)"

python -u test_e5.py

echo "End time: $(date)"
