// P1.1 skeleton: minimal HIP backend target for the fork's AMD RDNA3/RDNA4 port.
// Replaced by real core/hip mirrors (heap/arena/stream/graph) in P1.4.
// Build: cmake -DSEPPIA_ENABLE_CUDA=OFF -DSEPPIA_ENABLE_HIP=ON
//        -DCMAKE_HIP_COMPILER=<rocm>/bin/amdclang++ -DCMAKE_HIP_ARCHITECTURES=gfx1100 ...
#include <hip/hip_runtime.h>

namespace seppia::hip {

__global__ void probe_kernel(int* out) { *out = 42; }

// Returns the number of HIP-capable devices (0 on failure).
int device_count() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess) {
    return 0;
  }
  return n;
}

}  // namespace seppia::hip