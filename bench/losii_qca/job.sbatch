#!/usr/bin/env bash
#SBATCH --job-name=losii-warm
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=gpu-a100
#SBATCH --constraint=A100-80GB
#SBATCH --qos=embers
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:33:00
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.err
# ARM=E needs PSI_DIR and PSI_PIN of the patched build.  ARM=A|B|C|D (D also needs RECYCLE_AFTER=records; ABC runs all three in turn, preflight only)  BENCH=<commit>  WINDOW=seconds  REP=label. Under one hour, so embers cannot preempt it.
set -eo pipefail; umask 027
P=/storage/project/r-cs207-0/awallace43; RUN=$P/runs/qcng-warm-20261230; ENV=$P/miniconda/envs/p4cuest_sapt; SW=$P/software
SDK=$SW/cuest-0.3.0.1-conda-cuda13; PSI=$P/gits/${PSI_DIR:-psi4.cuest-composite-0c01ef8316}; PIN=${PSI_PIN:-0c01ef8316973c857624a6e51068e99c216f20c2}; export PSI
QC=64982fd087b9b02a76507e2ad2cb75c6f4b4a7e9; SRC=$RUN/src/bench-${BENCH:?}; SNAP=$RUN/seed/snap.tar
[[ $(git -C $PSI rev-parse HEAD) == $PIN && $(cat $RUN/src/qcengine/PINNED_COMMIT) == $QC ]]
[[ $ARM != *E* || $(cat $PSI/build_comp/BUILD_OK) == $PIN ]]
[[ -e $RUN/ABORT-$BENCH ]] && { echo "ABORT marker present, not running"; exit 0; }
(cd $SRC && sha256sum --quiet -c SHA256SUMS); (cd $RUN/seed && sha256sum --quiet -c snap.sha256)
OUT=$RUN/results/$SLURM_JOB_ID; mkdir $OUT; echo "arm=${ARM:?} rep=${REP:?} bench=$BENCH window=${WINDOW:?} recycle_after=${RECYCLE_AFTER:-none} psi4=$PIN" | tee $OUT/run.env
env | grep -E "^SLURM_JOB_(QOS|PARTITION|NODELIST|ID)|^CUDA_VISIBLE" | tee -a $OUT/run.env
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,ecc.errors.uncorrected.volatile.total,compute_mode --format=csv | tee $OUT/gpu.csv
lscpu | grep -E "Model name|^CPU\(s\)" | tee $OUT/cpu.txt
unset GCC_ROOT; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH="$SDK/lib:$ENV/lib" PATH="$ENV/bin:/usr/bin:/bin"
export MANAGER_PATH="$PSI/build_comp/stage/bin:$PATH" MANAGER_PYTHONPATH=$PSI/build_comp/stage/lib:$RUN/src/qcengine:$SW/pydeps/psi4-xptl-88ff13f309
JOBTMP=${TMPDIR:-/tmp}/losii-$SLURM_JOB_ID; mkdir -p $JOBTMP; export NCORES=6; df -PT $JOBTMP | tail -1
PATH=$MANAGER_PATH PYTHONPATH=$MANAGER_PYTHONPATH python3 - <<'PY' | tee $OUT/software.txt
import qcengine, qcelemental, qcfractalcompute, psi4, sys, shutil, os
stage = os.environ["PSI"] + "/build_comp/stage/"
assert "/runs/qcng-warm-20261230/src/qcengine/" in qcengine.__file__ and psi4.core.__file__.startswith(stage) and shutil.which("psi4").startswith(stage)
print(sys.version.split()[0], "qcengine", qcengine.__version__, "qcel", qcelemental.__version__, "psi4", psi4.__version__, "qcfractalcompute", qcfractalcompute.__version__, "cuest", psi4.addons("cuest"))
PY
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -lms 100 > $OUT/gpu.trace.csv &
W1=$!
( while :; do echo "$(date +%s.%N),$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits | tr '\n' ';')"; sleep 2; done ) > $OUT/apps.trace.csv 2>/dev/null &
W2=$!
trap 'kill $W1 $W2 2>/dev/null || true; rm -rf "$JOBTMP"' EXIT
for a in $(grep -o . <<<"$ARM"); do
  O=$OUT; [[ ${#ARM} -gt 1 ]] && { O=$OUT/$a; mkdir $O; }
  mkdir -p $JOBTMP/$a/scr; export TMPDIR=$JOBTMP/$a PSI_SCRATCH=$JOBTMP/$a/scr
  python3 $SRC/arm.py $a $SNAP $O $WINDOW
done
kill $W1 $W2; gzip $OUT/gpu.trace.csv; touch $OUT/COMPLETED
