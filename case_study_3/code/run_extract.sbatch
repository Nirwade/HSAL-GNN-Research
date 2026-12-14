#!/bin/bash
#SBATCH --cluster=faculty
#SBATCH --account=haimonti
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=V100|A100|A40|H100|L40S
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=prequel100k
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=snirwade@buffalo.edu
#SBATCH --mail-type=END,FAIL

# Prequel answers from one model, one part of the books. The same script serves all three models:
#   for p in 0 1 2 3; do sbatch --export=ALL,MODEL=gemma2:9b,PARTS=4,PART=$p --job-name=prequel_gemma2_$p run_extract.sbatch; done
# Scavenger can stop the job: --requeue restarts it and extract_prequels.py skips the books already answered.
set -euo pipefail
: "${MODEL:?set MODEL}"; : "${PARTS:?set PARTS}"; : "${PART:?set PART}"

WORK=/projects/academic/haimonti/snirwade/hsal_prequel_100k
OLLAMA_SIF=$WORK/ollama.sif   # put there by setup_ccr.sbatch
PORT=$((20000 + SLURM_JOB_ID % 20000))   # own port, so jobs sharing a node do not collide
export APPTAINER_CACHEDIR=$WORK/.apptainer_cache
export APPTAINER_TMPDIR=$WORK/.apptainer_tmp
export OLLAMA_URL="http://127.0.0.1:${PORT}/api/chat"
cd "$WORK"; mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
SERVER_LOG=logs/ollama_${SLURM_JOB_ID}.log
echo "Job started on $(hostname) at $(date), port $PORT, restart ${SLURM_RESTART_COUNT:-0}, $MODEL part $PART of $PARTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# put the job back in the queue after a problem with this node, at most 10 times
again() { echo "$1"; tail -5 "$SERVER_LOG" || true; [ "${SLURM_RESTART_COUNT:-0}" -lt 10 ] && scontrol requeue "$SLURM_JOB_ID"; exit 1; }

# the model lives on network storage: many jobs loading it at once time out, so each job uses a copy on local disk
LOCAL_MODELS=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/ollama_${SLURM_JOB_ID}_XXXX")
SERVER_PID=
trap '[ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; rm -rf "$LOCAL_MODELS"' EXIT
mkdir -p "$LOCAL_MODELS/blobs"
python3 - "$MODEL" "$LOCAL_MODELS" <<'PY'
import json, os, shutil, sys
model, dest = sys.argv[1:]
name, tag = (model.split(':') + ['latest'])[:2]
src = os.path.expanduser('~/.ollama/models')
rel = f'manifests/registry.ollama.ai/library/{name}/{tag}'
os.makedirs(os.path.dirname(f'{dest}/{rel}'), exist_ok=True)
shutil.copy(f'{src}/{rel}', f'{dest}/{rel}')
m = json.load(open(f'{src}/{rel}'))
for layer in [m['config']] + m['layers']:
    blob = layer['digest'].replace(':', '-')
    shutil.copy(f'{src}/blobs/{blob}', f'{dest}/blobs/{blob}')
print('model copied to', dest)
PY
apptainer exec --nv --env OLLAMA_NUM_PARALLEL=8 --env OLLAMA_KEEP_ALIVE=-1 --env OLLAMA_CONTEXT_LENGTH=4096 --env OLLAMA_MODELS="$LOCAL_MODELS" --env OLLAMA_HOST=127.0.0.1:${PORT} "$OLLAMA_SIF" ollama serve > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
server_up() { python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:${PORT}/api/tags', timeout=3)" 2>/dev/null; }
for i in $(seq 1 60); do server_up && break; sleep 2; done
server_up || again "Ollama server did not start"

# load the model once and check that all of it is on the GPU, before any book is sent
python3 - "$MODEL" "$PORT" <<'PY' || again "model not loaded, or not fully on the GPU"
import json, sys, urllib.request
model, port = sys.argv[1:]
url = f'http://127.0.0.1:{port}/api/'
body = json.dumps({'model': model, 'prompt': 'ok', 'stream': False, 'keep_alive': -1, 'options': {'num_predict': 1}}).encode()
urllib.request.urlopen(urllib.request.Request(url + 'generate', data=body, headers={'Content-Type': 'application/json'}), timeout=1200).read()
print('ollama', json.load(urllib.request.urlopen(url + 'version', timeout=30))['version'])
m = json.load(urllib.request.urlopen(url + 'ps', timeout=30))['models'][0]
share = m['size_vram'] / m['size']
print(f"model loaded: {m['name']} {m['digest'][:12]}, {m['size'] / 1e9:.1f} GB, {share:.0%} on the GPU")
sys.exit(share < 0.999)
PY
grep -E "offloaded [0-9]+/[0-9]+ layers" "$SERVER_LOG" | tail -1 || true
python3 -u extract_prequels.py --model "$MODEL" --workers 8 --parts "$PARTS" --part "$PART" || again "extraction stopped early"
echo "Job finished at $(date)"
