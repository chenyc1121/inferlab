#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

# Auto-detect nvcc if not already in PATH
if ! command -v nvcc >/dev/null 2>&1; then
  if [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  fi
fi

# Disable ccache only if HOME cache directory is not writable (e.g., restricted environments)
if [ ! -w "${HOME}/.cache" ] 2>/dev/null; then
  export CCACHE_DISABLE=1
fi

# Prefer the infersys conda env Python when available, unless PYTHON_EXE is overridden
PYTHON_EXE="${PYTHON_EXE:-}"
if [ -z "${PYTHON_EXE}" ]; then
  if [ -x "/home/cyc/miniconda3/envs/infersys/bin/python" ]; then
    PYTHON_EXE="/home/cyc/miniconda3/envs/infersys/bin/python"
  else
    PYTHON_EXE="$(command -v python3)"
  fi
fi

# Pick a real Ninja binary (avoid PATH collisions) or fall back to Unix Makefiles
CMAKE_GEN_ARGS=()
if [ -x /usr/bin/ninja ] && /usr/bin/ninja --version >/dev/null 2>&1; then
  CMAKE_GEN_ARGS=(-G Ninja -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja)
elif [ -x /usr/bin/ninja-build ] && /usr/bin/ninja-build --version >/dev/null 2>&1; then
  CMAKE_GEN_ARGS=(-G Ninja -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja-build)
else
  CMAKE_GEN_ARGS=(-G "Unix Makefiles")
fi

# If CMakeCache recorded a different Python interpreter, clear stale cache variables
if [ -f "${BUILD_DIR}/CMakeCache.txt" ]; then
  if ! grep -q "Python_EXECUTABLE:FILEPATH=${PYTHON_EXE}" "${BUILD_DIR}/CMakeCache.txt"; then
    rm -f "${BUILD_DIR}/CMakeCache.txt"
  fi
fi

echo "[InferSys] Configuring build with:"
echo "  CUDA Compiler : $(command -v nvcc)"
echo "  Python        : ${PYTHON_EXE}"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" "${CMAKE_GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE:-RelWithDebInfo}" \
  -DPython_EXECUTABLE="${PYTHON_EXE}" \
  "$@"

cmake --build "${BUILD_DIR}" -j
echo "[InferSys] Build succeeded! Extension placed in python/infersys/"
