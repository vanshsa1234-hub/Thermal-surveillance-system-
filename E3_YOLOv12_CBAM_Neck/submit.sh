#!/bin/bash
#PBS -N E3_YOLOv12_CBAM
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
export RESUME="${RESUME:-0}"

echo "========== E3 YOLOv12 + CBAM =========="
echo "Date: $(date)"
echo "Job ID: ${PBS_JOBID:-unknown}"
echo "Python: $(which python)"
echo "Resume: $RESUME"

nvidia-smi

python -u train_e3.py

echo "========== E3 JOB FINISHED =========="
echo "Date: $(date)"
