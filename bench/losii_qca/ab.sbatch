#!/usr/bin/env bash
#SBATCH --job-name=losii-ab
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=gpu-h100
#SBATCH --constraint=H100
#SBATCH --qos=embers
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.err
# Does the PR #105 fix cost time?  Stock and patched Psi4 alternate on one GPU, S P P S S P P S, 25 dimers in order each.  BENCH=<commit>
# Each block is a new process, so both sides start equally cold; a short unrecorded block first fills the file cache for both.
set -eo pipefail; umask 027
P=/storage/project/r-cs207-0/awallace43; RUN=$P/runs/qcng-warm-20261230; ENV=$P/miniconda/envs/p4cuest_sapt; SW=$P/software
SDK=$SW/cuest-0.3.0.1-conda-cuda13; SRC=$RUN/src/bench-${BENCH:?}; (cd $SRC && sha256sum --quiet -c SHA256SUMS)
declare -A PSI=([stock]=$P/gits/psi4.cuest-composite-0c01ef8316 [patched]=$P/gits/psi4.cuest-composite-0c01ef8316-pr105)
declare -A PIN=([stock]=0c01ef8316973c857624a6e51068e99c216f20c2 [patched]=9c67802362a1d7cc4684c96b8e1f284add9015cf)
for v in stock patched; do [[ $(git -C ${PSI[$v]} rev-parse HEAD) == ${PIN[$v]} ]]; done
[[ $(cat ${PSI[patched]}/build_comp/BUILD_OK) == ${PIN[patched]} ]]
OUT=$RUN/results/$SLURM_JOB_ID; mkdir $OUT; echo "bench=$BENCH" > $OUT/run.env; env | grep -E "^SLURM_JOB_(QOS|PARTITION|NODELIST|ID)" | tee -a $OUT/run.env
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv | tee $OUT/gpu.csv
unset GCC_ROOT; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH="$SDK/lib:$ENV/lib"
JOBTMP=${TMPDIR:-/tmp}/ab-$SLURM_JOB_ID; trap 'rm -rf "$JOBTMP"' EXIT
go() {  # NAME VERSION COUNT
  local d=$JOBTMP/$1 p=${PSI[$2]}; mkdir -p $d
  PATH="$p/build_comp/stage/bin:$ENV/bin:/usr/bin:/bin" PYTHONPATH=$p/build_comp/stage/lib:$SW/pydeps/psi4-xptl-88ff13f309 PSI_SCRATCH=$d TMPDIR=$d \
    python3 $SRC/mem_growth.py --out $OUT/$1.jsonl -n $3 > $OUT/$1.log 2>&1
  tail -1 $OUT/$1.jsonl | cut -c1-200; }
go warm_stock stock 2; go warm_patched patched 2
i=0; for v in stock patched patched stock stock patched patched stock; do i=$((i+1)); go b${i}_$v $v 25; done
touch $OUT/COMPLETED
