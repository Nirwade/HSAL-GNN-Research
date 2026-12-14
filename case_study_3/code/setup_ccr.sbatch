#!/bin/bash
#SBATCH --cluster=faculty
#SBATCH --account=haimonti
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=prequel_setup
#SBATCH --output=logs/%x_%j.out

# One time: download the Ollama container to the work folder and download gemma2:9b. Needs no GPU.
set -euo pipefail
cd /projects/academic/haimonti/snirwade/hsal_prequel_100k
hostname; date
if [ ! -s ollama.sif ]; then   # same version as the earlier extraction runs; their copy on /vscratch no longer exists
    export APPTAINER_CACHEDIR=${SLURM_TMPDIR:-/tmp}/apptainer_$SLURM_JOB_ID APPTAINER_TMPDIR=${SLURM_TMPDIR:-/tmp}/apptainer_$SLURM_JOB_ID
    mkdir -p "$APPTAINER_CACHEDIR"
    apptainer pull ollama_new.sif docker://ollama/ollama:0.34.4 2>&1 | tail -3
    mv ollama_new.sif ollama.sif
    rm -rf "$APPTAINER_CACHEDIR"
fi
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
apptainer exec --env OLLAMA_HOST=$OLLAMA_HOST ollama.sif ollama serve > logs/ollama_setup_${SLURM_JOB_ID}.log 2>&1 &
trap "kill $! 2>/dev/null || true" EXIT
sleep 15
apptainer exec --env OLLAMA_HOST=$OLLAMA_HOST ollama.sif ollama --version
apptainer exec --env OLLAMA_HOST=$OLLAMA_HOST ollama.sif ollama pull gemma2:9b 2>&1 | tr '\r' '\n' | tail -3
apptainer exec --env OLLAMA_HOST=$OLLAMA_HOST ollama.sif ollama list
echo "setup finished $(date)"
