#!/bin/bash
#PBS -N E6_YOLO11s_CBAM_P2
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

echo "========== E6 YOLO11s + CBAM + P2 =========="
echo "Date: $(date)"
echo "Job ID: ${PBS_JOBID:-unknown}"
echo "Directory: $(pwd)"
echo "Python: $(which python)"
echo "Resume: $RESUME"

nvidia-smi

python -u train_e6.py

echo "========== E6 JOB FINISHED =========="
echo "Date: $(date)"
