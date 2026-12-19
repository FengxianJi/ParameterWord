#!/bin/bash
#SBATCH --job-name=investllm
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --output=studio-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
if [[ -d 03_demo_system ]]; then cd 03_demo_system; fi
exec bash studio.sh "$@"
