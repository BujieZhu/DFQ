// Shared definitions for the asynchronous DFQ variants.
// Must compile under nvcc, NVRTC (no std headers) and g++ (host-only build).
#pragma once

// Same memory layout as `Node` in the original dfq_g_2048/bfs.cu.
struct DfqNode {
    int start;   // index of first adjacent node in edge[]
    int length;  // out-degree
};

// ---------------------------------------------------------------------------
// Status Array (SA) word encoding used by Bounded-/Fully-Async DFQ
//
//   word = (dist << 1) | notPending
//
//   * INF / unvisited      = 0xFFFFFFFF  (dist = 0x7FFFFFFF, not pending)
//   * "pending" (bit0 = 0) = the node owns an unprocessed expansion task
//
// Why this encoding: atomicMin(&sa[v], nd << 1) lowers the distance AND sets
// the pending bit in ONE native atomic (no CAS loop).  A claim is
// atomicOr(&sa[v], 1), which returns the distance atomically with the claim.
// The SA therefore doubles as an unbounded, overflow-free task store: a task
// that does not fit into any CTA's sub-queue is simply left pending in the SA
// and found again by the owner CTA's status-array scan (exactly like DFQ's
// level scan finds frontiers).
// ---------------------------------------------------------------------------
#define DFQ_SA_INF 0xFFFFFFFFu
#define DFQ_DIST_INF 0x7FFFFFFFu

// Statistics slots (accumulated per thread in registers, flushed at exit).
enum DfqStat {
    ST_EXPAND = 0,    // node expansions (claimed & neighbor list visited)
    ST_CLAIM_FAIL,    // dequeued entry already claimed by someone else / stale
    ST_RELAX,         // atomicMin that changed a word
    ST_CORRECT,       // ... that lowered an already-finite distance (late shorter path)
    ST_PUSH,          // tasks pushed into the CTA-local sub-queue
    ST_SPILL,         // tasks left pending in the SA because local queue was full
    ST_DEFER,         // relaxations that produced an out-of-window distance (bounded)
    ST_SCAN_PASS,     // full status-array stripe scans started (per CTA)
    ST_SCAN_ENQ,      // nodes enqueued by scans
    ST_ROUND,         // sub-queue drain rounds (per CTA)
    ST_BUMP,          // work-version bumps (spill / steal publications)
    ST_IDLE,          // idle registrations (termination protocol)
    ST_TERM_CHECK,    // rigorous termination checks executed
    ST_EPOCH,         // window epochs (== grid.sync count for bounded)
    ST_OVERFLOW,      // scan enqueue overflow events (queue capacity < chunk)
    ST_EPOCH_K1,      // epochs executed with window width 1 (adaptive mode)
    DFQ_NSTAT
};

struct AsyncParams {
    const DfqNode* node;
    const int*     edge;
    unsigned*      sa;          // encoded status array, N words
    int            N;

    int            K;           // window width (Bounded; max width if adaptT >= 0); ignored by Fully-Async
    int            adaptT;      // Bounded: <0 static K; >=0 adaptive K, threshold on next-frontier size
    int            qcap;        // capacity of each sub-queue buffer (entries)
    int            shareCap;    // max local pushes per round (<= qcap); rest spill to SA
    int            stealT;      // backlog that triggers a steal signal (0 = off)
    int*           gq;          // optional global-memory sub-queues (2*qcap per CTA), else shared

    // decentralised coordination (all O(#CTA) or O(1) words)
    unsigned*            version;  // work-publication counter
    unsigned long long*  idleTag;  // [gridDim.x] (epoch+1)<<32 | version-at-scan-start
    int*                 idleCnt;  // [3] idle-CTA hint counter per epoch (rotating)
    int*                 frontierCnt; // [3] out-of-window relaxations per epoch (rotating); 0 => BFS done
    unsigned long long*  stats;    // [DFQ_NSTAT]
};
