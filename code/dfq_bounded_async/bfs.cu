// Bounded-Async-DFQ (nvcc build).  Kernel: kernel.cuh, harness: ../common/bfs_host.h
//   nvcc -O3 -arch=sm_120 -std=c++17 bfs.cu -o bfs
//   ./bfs <graph.dat> -k 1,2,4,8,16 [-c ctas] [-q qcap] [-s src] [-r reps]
#include "kernel.cuh"
#include "../common/bfs_host.h"

static bool provider(int impl, int, DfqKernel* out, std::string* err)
{
    if (impl != IMPL_BOUNDED) { *err = "wrong impl"; return false; }
    out->fn = (const void*)dfq_bounded_async_kernel;
    return true;
}

int main(int argc, char** argv) { return bfs_main(argc, argv, IMPL_BOUNDED, provider); }
