#!/usr/bin/env bash
#SBATCH --job-name=losii-psi4fix
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=cpu-small
#SBATCH --qos=embers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=90G
#SBATCH --time=00:55:00
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/qcng-warm-20261230/logs/%x-%j.err
# Builds PSI_DIR at PSI_PIN with the options of the stock benchmark build (cuest-composite-20261225/build.sbatch, ARM=new).
set -euo pipefail; umask 027
P=/storage/project/r-cs207-0/awallace43; ENV=$P/miniconda/envs/p4cuest_sapt; SW=$P/software
SDK=$SW/cuest-0.3.0.1-conda-cuda13; CUDA13=$SW/toolchains/cuda13; OV=$SW/pydeps/psi4-xptl-88ff13f309
ROOT=$P/gits/${PSI_DIR:?}; BUILD=$ROOT/build_comp
env | grep -E '^SLURM_JOB_(QOS|PARTITION|ID)' || true
test "$(git -C $ROOT rev-parse HEAD)" = "${PSI_PIN:?}"; test -z "$(git -C $ROOT status --porcelain --untracked-files=no)"
mkdir -p $BUILD
export PATH="$ENV/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 PYTHONPATH="$OV"
unset GCC_ROOT CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH OBJC_INCLUDE_PATH LIBRARY_PATH
export CUDA_HOME=$CUDA13 CUDA_PATH=$CUDA13 LD_LIBRARY_PATH="$SDK/lib:$ENV/lib"
CC=$SW/toolchains/conda-gcc; CXX=$SW/toolchains/conda-g++; export CUDAHOSTCXX=$CXX
F="-I$CUDA13/targets/x86_64-linux/include"
cmake -S $ROOT -B $BUILD -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX \
  -DCUDAToolkit_ROOT=$CUDA13 -DCMAKE_CUDA_COMPILER=$CUDA13/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$CXX -DCMAKE_CUDA_ARCHITECTURES=80 \
  "-DCMAKE_CUDA_FLAGS=$F" "-DCMAKE_C_FLAGS=$F -march=x86-64-v3" "-DCMAKE_CXX_FLAGS=$F -march=x86-64-v3" -DENABLE_XHOST=OFF \
  -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--enable-new-dtags "-DCMAKE_PREFIX_PATH=$SDK;$ENV" -DPython_EXECUTABLE=$ENV/bin/python \
  -DLAPACK_LIBRARIES=$ENV/lib/libmkl_rt.so -DLAPACK_INCLUDE_DIRS=$ENV/include -DLibxc_DIR=$ENV/lib/cmake/Libxc -DLibint2_DIR=$ENV/lib/cmake/libint2 \
  -DENABLE_cuEST=ON -DcuEST_ROOT=$SDK -DcuEST_INCLUDE_DIR=$SDK/include -DcuEST_LIBRARY=$SDK/lib/libcuest.so -DCMAKE_INSIST_FIND_PACKAGE_cuEST=ON \
  -DMAX_AM_ERI=5 -Dpsi4_CMAKE_UNITY_BUILD=ON > $BUILD/configure.log 2>&1
cmake --build $BUILD -j $SLURM_CPUS_PER_TASK > $BUILD/build.log 2>&1
eval "$($BUILD/stage/bin/psi4 --psiapi)"
python -c "import psi4; assert psi4.core.__file__.startswith('$BUILD'), psi4.core.__file__; assert psi4.addons('cuest'); print('IMPORT_OK', psi4.__version__)"
echo $PSI_PIN > $BUILD/BUILD_OK; echo "BUILD_OK $PSI_PIN"
# The patch's own scratch tests need no GPU. A failure here is reported, not hidden, and does not undo the build.
export PSI_SCRATCH=${TMPDIR:-/tmp}; cd $PSI_SCRATCH; timeout 240 python -m pytest -q -p no:cacheprovider $ROOT/tests/pytests/test_qcschema_scratch.py || echo "SCRATCH_TESTS_FAILED rc=$?"
