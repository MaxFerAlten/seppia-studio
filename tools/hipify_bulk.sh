#!/bin/sh
# Bulk CUDA->HIP conversion for the seppia kernel port (phase 2).
#
# Converts src/kernels/<X>/* into src/kernels/<X>_hip/ with hipify-perl:
#   .cu/.cpp -> .hip  (compiled sources; HIP targets must not contain .cpp —
#                      CMake passes --offload-arch to the CXX compiler too)
#   .cuh/.h  -> same name (headers; never globbed by seppia_library)
#
# Residual warnings (unknown CUDA identifiers) are captured per file under
# /tmp/seppia-hipify/hipify-logs/ for the fix-up audit. Remaining work after
# this pass (done by module owners, NOT here): include-path rewrites to
# kernels/<X>_hip/, 64-bit shuffle masks, LDS <= 64 KiB, manual cp.async,
# __stcg/bf16 intrinsics, TC/PDL/L2-hint gating.
#
# Usage: sh hipify_bulk.sh [repo_dir] [hipify_perl_path]
# Default repo_dir: /tmp/seppia-hipify/seppia (the build-server working copy).
set -u
REPO=${1:-/tmp/seppia-hipify/seppia}
HIPIFY=${2:-/opt/rocm-7.2.4/core-10.1/libexec/hipify/hipify-perl}
LOGS=/tmp/seppia-hipify/hipify-logs
cd "$REPO" || exit 1
rm -rf "$LOGS"
mkdir -p "$LOGS"
for X in common dense attn moe gdn head norm rope control; do
  if [ ! -d "src/kernels/$X" ]; then
    echo "SKIP $X (no source dir)"
    continue
  fi
  mkdir -p "src/kernels/${X}_hip"
  for f in "src/kernels/$X"/*; do
    base=$(basename "$f")
    case "$base" in
      *.cu)  out="src/kernels/${X}_hip/${base%.cu}.hip" ;;
      *.cpp) out="src/kernels/${X}_hip/${base%.cpp}.hip" ;;
      *.cuh) out="src/kernels/${X}_hip/$base" ;;
      *.h)   out="src/kernels/${X}_hip/$base" ;;
      *)     continue ;;
    esac
    if "$HIPIFY" -o "$out" "$f" >"$LOGS/${X}_${base}.out" 2>"$LOGS/${X}_${base}.log"; then
      echo "OK   $X/$base -> ${out##*/}"
    else
      echo "FAIL $X/$base"
    fi
  done
done
echo "---- top residual warnings (unmapped identifiers):"
cat "$LOGS"/*.log 2>/dev/null | sort | uniq -c | sort -rn | head -30