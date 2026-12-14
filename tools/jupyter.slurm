#!/bin/bash -l
#SBATCH -J jupyter
#SBATCH -A <insert_allocation>   # the GPU allocation, e.g. naissXXXX-X-XXX-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 01:00:00              # the session ends at this limit; stop earlier with scancel
#SBATCH -o logs/%x_%j.out

# JupyterLab on a GPU node, with the same packages as the training job.
# Submit from the repository folder: sbatch tools/jupyter.slurm
# The log prints the ssh command and the address (with its login token) to open.

if [[ -n "${VENV}" ]]; then
    module load GPU/Python/3.13.5-bare-gcc-2025b-eb
    source ${VENV}/bin/activate
    RUN=""
else
    IMG=${IMG:-$PWD/finetuning.sif}
    BINDS=/nobackup
    [[ -n "${SCRATCH}" ]] && BINDS="${BINDS},${SCRATCH}"
    RUN="apptainer exec --nv --bind ${BINDS} ${IMG}"
fi

export HF_HOME=${HF_HOME:-${SCRATCH:-$PWD}/.cache/huggingface}

PORT=$((8000 + SLURM_JOB_ID % 1000))
TOKEN=$(${RUN} python -c "import secrets; print(secrets.token_hex(16))")

echo "JupyterLab: on your computer run"
echo "  ssh -N -L localhost:38890:$(hostname):${PORT} ${USER}@login.hpc.arrhenius.naiss.se"
echo "and open http://localhost:38890/lab?token=${TOKEN}"
echo "(if 38890 is busy on your computer, use another number)"

${RUN} jupyter lab --no-browser --ip=0.0.0.0 --port=${PORT} \
    --IdentityProvider.token=${TOKEN} --notebook-dir=$PWD
