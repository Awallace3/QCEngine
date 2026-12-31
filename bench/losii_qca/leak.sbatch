#!/usr/bin/env bash
#SBATCH --job-name=losii-leak
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=gpu-a100
#SBATCH --qos=embers
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.err
# Diagnostic, not a throughput arm: does cleaning the options after the wavefunction is gone stop the GPU growth?  BENCH=<commit>
# "small" and "large" repeat one dimer, so growth per record gives the size dependence without a change of size inside a run.
set -eo pipefail; umask 027
P=/storage/project/r-cs207-0/awallace43; RUN=$P/runs/qcng-warm-20261230; ENV=$P/miniconda/envs/p4cuest_sapt; SW=$P/software
SDK=$SW/cuest-0.3.0.1-conda-cuda13; PSI=$P/gits/psi4.cuest-composite-0c01ef8316; PIN=0c01ef8316973c857624a6e51068e99c216f20c2; SRC=$RUN/src/bench-${BENCH:?}
[[ $(git -C $PSI rev-parse HEAD) == $PIN ]]; (cd $SRC && sha256sum --quiet -c SHA256SUMS)
OUT=$RUN/results/$SLURM_JOB_ID; mkdir $OUT; echo "bench=$BENCH" > $OUT/run.env; env | grep -E "^SLURM_JOB_(QOS|PARTITION|NODELIST|ID)" | tee -a $OUT/run.env
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv | tee $OUT/gpu.csv
unset GCC_ROOT; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH="$SDK/lib:$ENV/lib" PATH="$PSI/build_comp/stage/bin:$ENV/bin:/usr/bin:/bin"
export PYTHONPATH=$PSI/build_comp/stage/lib:$SW/pydeps/psi4-xptl-88ff13f309
JOBTMP=${TMPDIR:-/tmp}/leak-$SLURM_JOB_ID; trap 'rm -rf "$JOBTMP"' EXIT
go() { mkdir -p $JOBTMP/$1; PSI_SCRATCH=$JOBTMP/$1 TMPDIR=$JOBTMP/$1 python3 $SRC/mem_growth.py --out $OUT/$1.jsonl "${@:2}" > $OUT/$1.log 2>&1 || echo "$1 failed"; tail -1 $OUT/$1.jsonl; }
FIX="--late-clean --clean-files"; SMALL="SSI-019SER-023ARG-1-dimer"; LARGE="${LARGE:?}"
go stock_small -n 40 --repeat $SMALL; go fixed_small -n 40 --repeat $SMALL $FIX
go stock_large -n 15 --repeat "$LARGE"; go fixed_large -n 15 --repeat "$LARGE" $FIX
go stock_order -n 40; go fixed_order -n 40 $FIX
touch $OUT/COMPLETED
