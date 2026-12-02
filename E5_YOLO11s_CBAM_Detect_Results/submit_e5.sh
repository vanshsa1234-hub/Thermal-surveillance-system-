#!/bin/bash
#PBS -N E5_YOLO11s_CBAM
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

echo "========== E5 YOLO11s + CBAM =========="
echo "Date: $(date)"
echo "Job ID: ${PBS_JOBID:-unknown}"
echo "Directory: $(pwd)"
echo "Python: $(which python)"
echo "Resume: $RESUME"

nvidia-smi

python -u train_e5.py

echo "========== E5 JOB FINISHED =========="
echo "Date: $(date)"
