#!/bin/bash
#PBS -N E6_Test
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

echo "========== E6 TEST EVALUATION =========="
echo "Date: $(date)"
echo "Job ID: ${PBS_JOBID:-unknown}"
echo "Directory: $(pwd)"

nvidia-smi

python -u test_e6.py

echo "========== E6 TEST FINISHED =========="
echo "Date: $(date)"
