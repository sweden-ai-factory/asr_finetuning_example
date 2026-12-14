#!/bin/bash -l
#SBATCH -J whisper_fleurs_sv_arrhenius
#SBATCH -A <insert_allocation>   # the GPU allocation, e.g. naissXXXX-X-XXX-gpu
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

# Two ways to get the packages (see README):
#   default:  the container image, nothing to install
#   your venv: VENV=.venv-arrhenius sbatch run_arrhenius.slurm
if [[ -n "${VENV}" ]]; then
    # The GPU nodes are ARM (aarch64) while the login node is x86_64: a venv made
    # on the login node does NOT work here. Create it on a GPU node (see README).
    module load GPU/Python/3.13.5-bare-gcc-2025b-eb
    source ${VENV}/bin/activate
    RUN=""
else
    # /nobackup (project storage) is not visible inside the container unless it is bound.
    IMG=${IMG:-$PWD/finetuning.sif}
    BINDS=/nobackup
    [[ -n "${SCRATCH}" ]] && BINDS="${BINDS},${SCRATCH}"
    RUN="apptainer exec --nv --bind ${BINDS} ${IMG}"
fi

# Use your own HF_HOME if you set one (e.g. in ~/.bashrc), otherwise a cache in the repo folder.
# Clone the repo in your project storage so the cache ends up there.
export HF_HOME=${HF_HOME:-${SCRATCH:-$PWD}/.cache/huggingface}

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONUNBUFFERED=1        # print lines immediately, so `tail -f` on the log is live
export OMP_NUM_THREADS=1         # needed for forked DataLoader workers (see src/train.py)

${RUN} python tools/check_env.py

# Arrhenius compute nodes have internet, so we can fetch model and data here.
# It is a no-op if everything is already there.
${RUN} python tools/prefetch.py --model_name ${MODEL}

# Optional: with --mlflow, also start the MLflow viewer on this node while the job runs,
# so you can follow the training live from your computer through an SSH tunnel.
# The viewer stops when the job ends; to compare runs later, see README.
if [[ " $* " == *" --mlflow "* ]]; then
    MLFLOW_PORT=$((5000 + SLURM_JOB_ID % 1000))
    ${RUN} mlflow ui --backend-store-uri ${MLFLOW_TRACKING_URI:-sqlite:///mlflow.db} \
        --host 0.0.0.0 --port ${MLFLOW_PORT} > logs/mlflow_ui_${SLURM_JOB_ID}.log 2>&1 &
    MLFLOW_PID=$!
    echo "MLflow viewer: on your computer run"
    echo "  ssh -N -L localhost:38888:$(hostname):${MLFLOW_PORT} ${USER}@login.hpc.arrhenius.naiss.se"
    echo "and open http://localhost:38888 in your browser (if 38888 is busy on your computer, use another number in both places)"
fi

# 3 DataLoader workers per GPU decode the audio and compute the log-Mel features
# on the CPU; that keeps up with the GPUs here. More workers: raise --cpus-per-task
# and --mem with them (see README).

${RUN} accelerate launch --multi_gpu --num_processes ${SLURM_GPUS} --num_machines 1 \
    src/train.py \
    --model_name ${MODEL} \
    --bf16 \
    --output_dir outputs/$(basename ${MODEL})_fleurs_sv_arrhenius \
    --per_device_batch_size 16 \
    --epochs 5 \
    --num_workers 3 \
    "$@"
STATUS=$?                                   # did training succeed
[[ -n "${MLFLOW_PID}" ]] && kill ${MLFLOW_PID}   # stop the viewer so the job ends
exit ${STATUS}
