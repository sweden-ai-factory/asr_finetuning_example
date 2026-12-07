#!/bin/bash -l
#SBATCH -J whisper_fleurs_sv_arrhenius
#SBATCH -A naiss2026-3-657-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1                     # ONE task, accelerate starts one process per GPU itself
#SBATCH --gpus=4                 # an Arrhenius GPU node has 4 x GH200 (~96 GB GPU memory each)
#SBATCH --cpus-per-task=16       # per GPU: 1 training process + 3 DataLoader workers
#SBATCH --mem=48G                # measured peak 31-35 GB; roughly 15 GB + 1.5 GB per worker (x GPUs)
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out

# Submit from the repository folder: sbatch run_arrhenius.slurm
# Extra arguments are passed on to train.py, e.g.: sbatch run_arrhenius.slurm --epochs 10

# The model to fine-tune. whisper-small.en is English-only, so it has to learn Swedish.
# openai/whisper-small (multilingual) already knows Swedish and only improves (see README).
MODEL=openai/whisper-small.en

# The GPU nodes are ARM (aarch64) while the login node is x86_64: a venv made
# on the login node does NOT work here. Create it on a GPU node (see README).
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
source .venv-arrhenius/bin/activate

# Use your own HF_HOME if you set one (e.g. in ~/.bashrc), otherwise a cache in the repo folder.
# Clone the repo in your project storage so the cache ends up there.
export HF_HOME=${HF_HOME:-${SCRATCH:-$PWD}/.cache/huggingface}

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONUNBUFFERED=1        # print lines immediately, so `tail -f` on the log is live
export OMP_NUM_THREADS=1         # needed for forked DataLoader workers (see src/train.py)

python tools/check_env.py

# Arrhenius compute nodes have internet, so we can fetch model and data here.
# It is a no-op if everything is already there.
python tools/prefetch.py --model_name ${MODEL}

# 3 DataLoader workers per GPU decode the audio and compute the log-Mel features
# on the CPU; that keeps up with the GPUs here. More workers: raise --cpus-per-task
# and --mem with them (see README).
accelerate launch --multi_gpu --num_processes ${SLURM_GPUS} --num_machines 1 \
    src/train.py \
    --model_name ${MODEL} \
    --bf16 \
    --output_dir outputs/$(basename ${MODEL})_fleurs_sv_arrhenius \
    --per_device_batch_size 16 \
    --epochs 5 \
    --num_workers 3 \
    "$@"