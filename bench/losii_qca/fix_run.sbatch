#!/usr/bin/env bash
#SBATCH --job-name=losii-r1E
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=gpu-a100
#SBATCH --constraint=A100-80GB
#SBATCH --qos=embers
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:58:00
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.err
# Build the patched Psi4, then run arm E, in one allocation: the free CPU queue estimated a four-day wait for the build alone.
# The build comes first and ends before the measured window starts.  Needs PSI_DIR PSI_PIN BENCH ARM WINDOW REP.
set -eo pipefail; umask 027
HERE=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/src/bench-${BENCH:?}
B=/storage/project/r-cs207-0/awallace43/gits/${PSI_DIR:?}/build_comp
t=$SECONDS; timeout 24m bash $HERE/build_fix.sbatch || echo "build script rc=$?"
echo "build and scratch tests took $((SECONDS - t)) s"
[[ $(cat $B/BUILD_OK) == ${PSI_PIN:?} ]] || { tail -n 30 $B/build.log; exit 1; }
exec bash $HERE/job.sbatch
