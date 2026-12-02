// Device-side building blocks shared by Bounded-Async-DFQ and Fully-Async-DFQ.
//
// The structure deliberately mirrors the original DFQ kernel (dfq_g_2048):
//
//   original DFQ (per level)              async DFQ (this file)
//   ------------------------------------  ---------------------------------------------
//   scan SA stripe for cost == iter   ->  scan SA stripe for "pending && dist < windowEnd"
//   overflow-free enqueue (drain when ->  identical rule: drain before a chunk could overflow
//     size >= cap - blockDim)
//   asynchronous sub-queue drain      ->  same warp-per-frontier drain, plus newly
//     (warp per frontier, VISIT_tiled)      discovered in-window nodes are pushed into
//                                           the CTA's *next* sub-queue (frontier
//                                           propagation without a global barrier)
//   cost[nid] = cost[ftr]+1 if unseen ->  atomicMin on the encoded SA word (label
//                                           correcting: a later, shorter path wins)
//   grid.sync() per level             ->  Bounded: one grid.sync per K levels
//                                         Fully  : none (decentralised termination)
//
// Task conservation: every task is a pending bit in the SA.  The sub-queues are
// only caches of pending bits, so a full queue never loses a task – it is
// "spilled" (left pending) and re-found by the owner CTA's next stripe scan.
#pragma once
#include <cooperative_groups.h>
#include "dfq_params.h"

namespace cg = cooperative_groups;

#ifndef DFQ_STATS
#define DFQ_STATS 1
#endif
#ifndef DFQ_MIN_BLOCKS
#define DFQ_MIN_BLOCKS 1
#endif

#define DFQ_FULL_MASK 0xFFFFFFFFu

enum { CMD_CONTINUE = 0, CMD_DONE = 1, CMD_IDLE = 2, CMD_CHECK = 3, CMD_WAIT = 4 };

// Shared-memory control block of one CTA.
struct DfqCta {
    int      nCur;      // entries in the current sub-queue buffer
    int      nNext;     // entries pushed into the next buffer during this round
    int      scanPos;   // next chunk base of the stripe scan (>= N : no scan running)
    int      needScan;  // a (re)scan of the stripe is required
    int      overflow;  // a scan chunk did not fit (only if qcap < blockDim) -> rescan
    int      cmd;       // broadcast of thread 0's decision
    unsigned vS;        // work version observed at the start of the last scan pass
    unsigned v1;        // version observed by the termination check
#if DFQ_STATS
    unsigned stat[DFQ_NSTAT];
#endif
};

#if DFQ_STATS
#define DFQ_COUNT(c, slot, n) atomicAdd(&(c).stat[(slot)], (unsigned)(n))
#else
#define DFQ_COUNT(c, slot, n) ((void)0)
#endif

__device__ __forceinline__ unsigned sa_dist(unsigned w)      { return w >> 1; }
__device__ __forceinline__ bool     sa_pending(unsigned w)   { return (w & 1u) == 0u; }
__device__ __forceinline__ unsigned sa_pend_word(unsigned d) { return d << 1; }

__device__ __forceinline__ unsigned ld_vol(const unsigned* p) { return *(const volatile unsigned*)p; }
__device__ __forceinline__ int      ld_vol(const int* p)      { return *(const volatile int*)p; }
__device__ __forceinline__ unsigned long long ld_vol(const unsigned long long* p)
{
    return *(const volatile unsigned long long*)p;
}

__device__ __forceinline__ void dfq_backoff()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(256);
#else
    for (volatile int i = 0; i < 32; ++i) { }
#endif
}

// ---------------------------------------------------------------------------
__device__ __forceinline__ void dfq_cta_init(const AsyncParams& p, DfqCta& c, int* smem, int*& qA, int*& qB)
{
    if (p.gq) {
        qA = p.gq + (size_t)blockIdx.x * 2 * p.qcap;
        qB = qA + p.qcap;
    } else {
        qA = smem;
        qB = smem + p.qcap;
    }
#if DFQ_STATS
    for (int i = threadIdx.x; i < DFQ_NSTAT; i += blockDim.x) c.stat[i] = 0;
#endif
    __syncthreads();
}

__device__ __forceinline__ void dfq_cta_flush_stats(const AsyncParams& p, DfqCta& c)
{
#if DFQ_STATS
    __syncthreads();
    for (int i = threadIdx.x; i < DFQ_NSTAT; i += blockDim.x)
        if (c.stat[i]) atomicAdd(&p.stats[i], (unsigned long long)c.stat[i]);
#endif
}

// ---------------------------------------------------------------------------
// One drain round: every warp claims & expands entries of qCur (warp per node,
// like VISIT_tiled).  In-window nodes whose distance this thread lowered are
// pushed into qNext; if qNext is full they stay pending in the SA (spill).
//
//   k1fast (Bounded, window width 1): every relaxation produces exactly
//   windowEnd, all writers store the same value and nothing is pushed, so the
//   original DFQ's plain store is race-free and no atomic is needed.  Seeds were
//   already claimed (plain store) by the scan, and all have dist windowEnd-1.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dfq_process_round(const AsyncParams& p, DfqCta& c,
                                                  const int* qCur, int nCur, int* qNext,
                                                  unsigned windowEnd, bool k1fast,
                                                  bool& mySpill, int& myDefer)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nW   = blockDim.x >> 5;

    for (int j = warp; j < nCur; j += nW) {
        const int u = qCur[j];
        unsigned nd;
        if (k1fast) {
            nd = windowEnd;                              // claimed by the scan
        } else {
            unsigned old = 0;
            if (lane == 0) old = atomicOr(&p.sa[u], 1u); // claim: clear pending, get dist atomically
            old = __shfl_sync(DFQ_FULL_MASK, old, 0);
            if (!sa_pending(old)) {                      // stale / claimed by another CTA
                if (lane == 0) DFQ_COUNT(c, ST_CLAIM_FAIL, 1);
                continue;
            }
            nd = sa_dist(old) + 1u;
        }
        if (lane == 0) DFQ_COUNT(c, ST_EXPAND, 1);

        const unsigned ndw = sa_pend_word(nd);
        const int start = p.node[u].start;
        const int end   = start + p.node[u].length;

        for (int i = start + lane; i < end; i += 32) {
            const int      v = p.edge[i];
            const unsigned w = p.sa[v];                  // may be stale (only ever too large): filter only
            if (nd >= sa_dist(w)) continue;

            if (k1fast) {                                // K == 1: identical semantics to original DFQ
                p.sa[v] = ndw;
                ++myDefer;
                DFQ_COUNT(c, ST_DEFER, 1);
                continue;
            }

            const unsigned o = atomicMin(&p.sa[v], ndw); // lower dist + set pending in one atomic
            if (ndw >= o) continue;                      // somebody else was at least as good
            DFQ_COUNT(c, ST_RELAX, 1);
            if (sa_dist(o) != DFQ_DIST_INF) DFQ_COUNT(c, ST_CORRECT, 1);

            if (nd < windowEnd) {
                // Already owning an in-window task?  Then that task will read the new
                // (smaller) distance when it is claimed – no second task needed.
                const bool alreadyQueued = sa_pending(o) && sa_dist(o) < windowEnd;
                if (!alreadyQueued) {
                    const int slot = atomicAdd(&c.nNext, 1);
                    if (slot < p.shareCap) { qNext[slot] = v; DFQ_COUNT(c, ST_PUSH, 1); }
                    else                   { mySpill = true;  DFQ_COUNT(c, ST_SPILL, 1); }
                }
            } else {
                ++myDefer;                               // out of window: stays pending for later
                DFQ_COUNT(c, ST_DEFER, 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Status-array stripe scan with the original overflow-free enqueue rule.
// Stripe of CTA b: chunks [b*blockDim + j*blockDim*gridDim, +blockDim) – exactly
// the original DFQ's assignment.  Returns when the stripe is done or when the
// next chunk could overflow the sub-queue (caller drains first, then resumes).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dfq_scan_some(const AsyncParams& p, DfqCta& c, int* qCur, unsigned windowEnd,
                                              bool k1fast)
{
    const int lane   = threadIdx.x & 31;
    const int stride = blockDim.x * gridDim.x;
    __syncthreads();
    int base = c.scanPos;                                      // kept in registers: 1 barrier per chunk
    for (;;) {
        const int n = c.nCur;                                  // consistent: preceded by a barrier
        if (base >= p.N) break;
        if (n != 0 && n > p.qcap - (int)blockDim.x) break;    // overflow-free: drain first

        const int idx = base + threadIdx.x;
        bool want = false;
        unsigned w = 0;
        if (idx < p.N) {
            w = __ldcg(&p.sa[idx]);                            // L2: always sees published pending bits
            if (sa_pending(w) && sa_dist(w) < windowEnd) {
                if (p.node[idx].length > 0) want = true;
                else if (k1fast) p.sa[idx] = w | 1u;           // dangling node: claim, nothing to visit
                else atomicOr(&p.sa[idx], 1u);
            }
        }
        // warp-aggregated reservation (one shared atomic per warp)
        const unsigned m = __ballot_sync(DFQ_FULL_MASK, want);
        int pos0 = 0;
        if (lane == 0 && m) pos0 = atomicAdd(&c.nCur, __popc(m));
        pos0 = __shfl_sync(DFQ_FULL_MASK, pos0, 0);
        if (want) {
            const int pos = pos0 + __popc(m & ((1u << lane) - 1u));
            if (pos < p.qcap) {
                qCur[pos] = idx;
                if (k1fast) p.sa[idx] = w | 1u;                // K == 1: seeds are untouched by anyone else
                DFQ_COUNT(c, ST_SCAN_ENQ, 1);
            }
            else              { c.overflow = 1; }              // stays pending in SA -> rescan later
        }
        base += stride;
        __syncthreads();
    }
    // every thread left at the same `base`; nobody touches nCur/scanPos until the caller's barrier
    if (threadIdx.x == 0) {
        c.scanPos = base;
        if (c.nCur > p.qcap) { c.nCur = p.qcap; DFQ_COUNT(c, ST_OVERFLOW, 1); }
    }
}

// ---------------------------------------------------------------------------
// Decentralised termination detection (no centralized work counter).
//
// State: version  – bumped (one atomic per CTA *round*) whenever a CTA leaves
//                   pending bits in the SA that are not in its own sub-queue.
//        idleTag[b] – (epoch+1)<<32 | vS  written by CTA b when it is idle,
//                   where vS = version read BEFORE its last full, empty stripe scan.
//        idleCnt  – hint only (avoids reading all tags on every poll).
//
// Terminate iff  v1 = version;  all idleTag[b] == (epoch+1, v1);  version == v1.
// See DESIGN.md §4 for the proof that no pending task / in-flight CTA can exist then.
// Returns true when the window (or the whole BFS) is quiescent.
// ---------------------------------------------------------------------------
__device__ bool dfq_idle_wait(const AsyncParams& p, DfqCta& c, unsigned epoch)
{
    int* cnt = &p.idleCnt[epoch % 3];
    const unsigned long long tagHi = (unsigned long long)(epoch + 1u) << 32;
    __syncthreads();                                          // everyone has read c.cmd
    if (threadIdx.x == 0) {
        *(volatile unsigned long long*)&p.idleTag[blockIdx.x] = tagHi | c.vS;
        __threadfence();
        atomicAdd(cnt, 1);
        DFQ_COUNT(c, ST_IDLE, 1);
    }
    for (;;) {
        if (threadIdx.x == 0) {
            const unsigned v = ld_vol(p.version);
            if (v != c.vS) {                                  // new work was published: leave idle
                *(volatile unsigned long long*)&p.idleTag[blockIdx.x] = 0ull;
                __threadfence();
                atomicSub(cnt, 1);
                c.needScan = 1;
                c.cmd = CMD_CONTINUE;
            } else if (ld_vol(cnt) >= (int)gridDim.x) {
                c.v1 = v;
                __threadfence();
                c.cmd = CMD_CHECK;
            } else {
                c.cmd = CMD_WAIT;
            }
        }
        __syncthreads();
        const int cmd = c.cmd;
        if (cmd == CMD_CONTINUE) return false;
        if (cmd == CMD_CHECK) {
            const unsigned long long want = tagHi | c.v1;
            bool ok = true;
            for (int b = threadIdx.x; b < (int)gridDim.x; b += blockDim.x)
                ok = ok && (ld_vol(&p.idleTag[b]) == want);
            __threadfence();
            const int all = __syncthreads_and(ok);
            if (threadIdx.x == 0) {
                const unsigned v2 = ld_vol(p.version);
                c.cmd = (all && v2 == c.v1) ? CMD_DONE : CMD_WAIT;
                DFQ_COUNT(c, ST_TERM_CHECK, 1);
            }
            __syncthreads();
            if (c.cmd == CMD_DONE) return true;
        }
        if (threadIdx.x == 0) dfq_backoff();
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Run this CTA until the current window is quiescent.
//   useIdle = false : completion is purely local (K == 1 creates no in-window work)
//   useIdle = true  : decentralised termination detection
// ---------------------------------------------------------------------------
__device__ void dfq_run_window(const AsyncParams& p, DfqCta& c, int* qA, int* qB,
                               unsigned windowEnd, unsigned epoch, bool useIdle, bool k1fast,
                               int& myDefer)
{
    if (threadIdx.x == 0) {
        c.nCur = 0; c.nNext = 0; c.scanPos = p.N; c.needScan = 1; c.overflow = 0;
    }
    int* qCur  = qA;
    int* qNext = qB;
    for (;;) {
        __syncthreads();
        const int nCur = c.nCur;
        if (nCur > 0) {                                        // 1) drain local sub-queue
            bool mySpill = false;
            dfq_process_round(p, c, qCur, nCur, qNext, windowEnd, k1fast, mySpill, myDefer);
            if (mySpill) __threadfence();                      // publish pending bits before bump
            const int anySpill = __syncthreads_or(mySpill);
            if (threadIdx.x == 0) {
                int nn = c.nNext;
                if (nn > p.shareCap) nn = p.shareCap;
                bool bump = anySpill != 0;
                if (!bump && p.stealT > 0 && nn >= p.stealT && ld_vol(&p.idleCnt[epoch % 3]) > 0)
                    bump = true;                               // steal signal: idle CTAs rescan
                if (bump) { __threadfence(); atomicAdd(p.version, 1u); DFQ_COUNT(c, ST_BUMP, 1); }
                c.nCur = nn;
                c.nNext = 0;
                DFQ_COUNT(c, ST_ROUND, 1);
            }
            int* t = qCur; qCur = qNext; qNext = t;
            continue;
        }
        if (c.scanPos < p.N) {                                 // 2) continue stripe scan
            dfq_scan_some(p, c, qCur, windowEnd, k1fast);
            continue;
        }
        if (threadIdx.x == 0) {                                // 3) nothing local: decide
            if (c.needScan || c.overflow) {
                c.needScan = 0; c.overflow = 0;
                if (useIdle) {
                    __threadfence();
                    c.vS = ld_vol(p.version);                  // read version BEFORE scanning
                    __threadfence();
                }
                c.scanPos = blockIdx.x * blockDim.x;
                c.cmd = CMD_CONTINUE;
                DFQ_COUNT(c, ST_SCAN_PASS, 1);
            } else if (!useIdle) {
                c.cmd = CMD_DONE;
            } else if (ld_vol(p.version) != c.vS) {
                c.needScan = 1;                                // work published since scan start
                c.cmd = CMD_CONTINUE;
            } else {
                c.cmd = CMD_IDLE;
            }
        }
        __syncthreads();
        const int cmd = c.cmd;
        if (cmd == CMD_DONE) break;
        if (cmd == CMD_IDLE && dfq_idle_wait(p, c, epoch)) break;
    }
}
