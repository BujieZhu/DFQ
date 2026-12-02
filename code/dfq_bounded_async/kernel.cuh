// Bounded-Async-DFQ kernel.
//
// BFS levels are processed in windows [base, base+K).  Inside a window CTAs run
// fully asynchronously (cross-level label-correcting relaxation, local
// frontier propagation, spills through the status array).  A window ends only
// when the decentralised termination protocol proves that no in-window task is
// pending or in flight anywhere; then ONE grid.sync() advances the window.
//
//   * K = 1  : identical level-synchronous semantics to the original DFQ
//              (scan -> overflow-free enqueue -> drain -> grid.sync), but with
//              1 grid.sync per level instead of 2.
//   * K > 1  : about D/K grid.syncs for a BFS of depth D.
//   * adaptive (adaptT >= 0, K = Kmax): window width chosen per epoch from the
//              size F of the next frontier (out-of-window relaxations):
//                F >  adaptT -> width 1   (wide frontier: async would only add
//                                          redundant re-expansions)
//                F <= adaptT -> width min(2*width, Kmax)  (narrow frontier:
//                                          barrier/scan cost dominates)
//
// Invariant at the start of every window [base, windowEnd):
//   every node with true distance <= base has its exact distance in SA, and
//   the pending nodes with dist == base are exactly the true-distance-base nodes.
#pragma once
#include "../common/dfq_async_common.cuh"

extern "C" __global__ void __launch_bounds__(1024, DFQ_MIN_BLOCKS)
dfq_bounded_async_kernel(AsyncParams p)
{
    extern __shared__ int dfq_smem[];
    __shared__ DfqCta c;
    __shared__ int sDefer;
    int *qA, *qB;
    dfq_cta_init(p, c, dfq_smem, qA, qB);

    cg::grid_group grid = cg::this_grid();
    const bool     adaptive = p.adaptT >= 0;
    const unsigned Kmax     = (unsigned)p.K;
    unsigned       width    = adaptive ? 1u : Kmax;   // every CTA computes the same sequence
    unsigned       base     = 0;

    for (unsigned epoch = 0;; ++epoch) {
        const unsigned windowEnd = base + width;
        const bool     k1        = (width == 1u);

        // Rotating per-epoch slots (3): slot (epoch+1)%3 was last read before
        // the grid.sync that ended epoch-1, so resetting it now is race-free.
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            p.frontierCnt[(epoch + 1) % 3] = 0;
            p.idleCnt[(epoch + 1) % 3]     = 0;
            DFQ_COUNT(c, ST_EPOCH, 1);
            if (k1) DFQ_COUNT(c, ST_EPOCH_K1, 1);
        }
        if (threadIdx.x == 0) sDefer = 0;

        int myDefer = 0;
        dfq_run_window(p, c, qA, qB, windowEnd, epoch, /*useIdle=*/!k1, /*k1fast=*/k1, myDefer);

        if (myDefer) atomicAdd(&sDefer, myDefer);
        __syncthreads();
        if (threadIdx.x == 0 && sDefer) atomicAdd(&p.frontierCnt[epoch % 3], sDefer);

        grid.sync();                                         // the only global barrier
        const int F = ld_vol(&p.frontierCnt[epoch % 3]);     // uniform across the grid
        if (F == 0) break;                                   // nothing beyond this window: done
        base = windowEnd;
        if (adaptive) width = (F > p.adaptT) ? 1u : (2u * width < Kmax ? 2u * width : Kmax);
    }
    dfq_cta_flush_stats(p, c);
}
