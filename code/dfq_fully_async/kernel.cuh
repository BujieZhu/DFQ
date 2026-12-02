// Fully-Async-DFQ kernel.
//
// No grid.sync() at all.  Each CTA loops independently:
//   drain its sub-queue (warp per node, atomicMin relaxation, local push)
//   -> when empty, scan its status-array stripe for pending nodes (overflow-free enqueue)
//   -> when the stripe holds nothing and no new work was published, go idle and run
//      the decentralised termination check.
// Distances are never "final on first discovery": any later shorter path lowers
// the SA word with atomicMin, re-sets the pending bit and therefore re-schedules
// the node, so corrections propagate until the global fixed point.
//
// The kernel is still launched cooperatively, but only to guarantee that all
// CTAs are co-resident (the idle CTAs spin-wait); grid.sync() is never called.
#pragma once
#include "../common/dfq_async_common.cuh"

extern "C" __global__ void __launch_bounds__(1024, DFQ_MIN_BLOCKS)
dfq_fully_async_kernel(AsyncParams p)
{
    extern __shared__ int dfq_smem[];
    __shared__ DfqCta c;
    int *qA, *qB;
    dfq_cta_init(p, c, dfq_smem, qA, qB);

    int myDefer = 0;        // unused: the window is unbounded
    dfq_run_window(p, c, qA, qB, DFQ_DIST_INF, /*epoch=*/0u, /*useIdle=*/true, /*k1fast=*/false, myDefer);

    dfq_cta_flush_stats(p, c);
}
