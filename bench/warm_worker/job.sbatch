#!/usr/bin/env bash
#SBATCH --job-name=qcng-warm
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=gpu-a100,gpu-h100,gpu-l40s,gpu-h200
#SBATCH --exclude=atl1-1-01-002-2-0
#SBATCH --constraint="A100-40GB|A100-80GB|H100|H200|L40S"
#SBATCH --qos=embers
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:58:00
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.err
# MODE=pilot|blocks|state  MINUTES=driver budget. 58 min limit: embers never preempts in the first hour.
set -eo pipefail; umask 027
P=/storage/project/r-cs207-0/awallace43; RUN=$P/runs/qcng-warm-20261230; ENV=$P/miniconda/envs/p4cuest_sapt; SW=$P/software
SDK=$SW/cuest-0.3.0.1-conda-cuda13; PSI=$P/gits/psi4.cuest-composite-0c01ef8316; PIN=0c01ef8316973c857624a6e51068e99c216f20c2
QC=64982fd087b9b02a76507e2ad2cb75c6f4b4a7e9; SRC=$RUN/src/bench-${BENCH:?}
[[ $(git -C $PSI rev-parse HEAD) == $PIN && $(cat $RUN/src/qcengine/PINNED_COMMIT) == $QC ]]
(cd $SRC && sha256sum -c SHA256SUMS)
OUT=$RUN/results/$SLURM_JOB_ID; mkdir $OUT
env | grep -E "^SLURM_JOB_(QOS|PARTITION|NODELIST|ID)|^CUDA_VISIBLE" | tee $OUT/job.env
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,ecc.errors.uncorrected.volatile.total,compute_mode --format=csv | tee $OUT/gpu.csv
lscpu | grep -E "Model name|^CPU\(s\)" | tee $OUT/cpu.txt
export PATH="$ENV/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH="$SDK/lib:$ENV/lib"
export PYTHONPATH=$RUN/src/qcengine:$SW/pydeps/psi4-xptl-88ff13f309 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset GCC_ROOT
eval "$($PSI/build_comp/stage/bin/psi4 --psiapi)"
export TMPDIR=${TMPDIR:-/tmp}; export PSI_SCRATCH=$TMPDIR/qcng-warm-$SLURM_JOB_ID; mkdir -p $PSI_SCRATCH; df -PT $PSI_SCRATCH | tail -1
python - <<'PY' | tee $OUT/software.txt
import qcengine, qcelemental, psi4, sys
assert "/runs/qcng-warm-20261230/src/qcengine/" in qcengine.__file__ and "0c01ef8316/build_comp" in psi4.core.__file__
print(sys.version.split()[0], "qcengine", qcengine.__version__, qcengine.__file__, "qcel", qcelemental.__version__, "psi4", psi4.__version__, "cuest", psi4.addons("cuest"))
PY
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -lms 100 > $OUT/gpu.trace.csv &
W1=$!
( while :; do nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory --format=csv,noheader,nounits; sleep 1; done ) > $OUT/apps.trace.csv 2>/dev/null &
W2=$!
trap 'kill $W1 $W2 2>/dev/null || true; rm -rf "$PSI_SCRATCH"' EXIT
python $SRC/drive.py $OUT --seed ${SLURM_JOB_ID} --minutes ${MINUTES:?} --mode ${MODE:?}
touch $OUT/COMPLETED
