// Fully-Async-DFQ (nvcc build).  Kernel: kernel.cuh, harness: ../common/bfs_host.h
//   nvcc -O3 -arch=sm_120 -std=c++17 bfs.cu -o bfs
//   ./bfs <graph.dat> [-c ctas] [-q qcap] [--steal n] [-s src] [-r reps]
#include "kernel.cuh"
#include "../common/bfs_host.h"

static bool provider(int impl, int, DfqKernel* out, std::string* err)
{
    if (impl != IMPL_FULL) { *err = "wrong impl"; return false; }
    out->fn = (const void*)dfq_fully_async_kernel;
    return true;
}

int main(int argc, char** argv) { return bfs_main(argc, argv, IMPL_FULL, provider); }
