// Host-side harness shared by Original-DFQ / Bounded-Async-DFQ / Fully-Async-DFQ.
//
// Builds two ways:
//   * nvcc   : each version's bfs.cu includes this and passes a kernel pointer.
//   * NVRTC  : local_nvrtc/bfs_nvrtc.cpp (g++) compiles kernels at runtime
//              (used on machines without nvcc; DFQ_NVRTC defined).
//
// Verification (stricter than the original program, which only compared the
// nodes the CPU reached):
//   1. exact per-node comparison with a sequential CPU BFS, over ALL nodes
//   2. unreachable nodes must be INF (-1) on both sides
//   3. an oracle-free BFS certificate on the GPU result:
//        d[src] = 0, d[v] = 0 only for src,
//        every edge (u,v) with d[u] >= 0 has d[v] >= 0 and d[v] <= d[u]+1,
//        every v with d[v] > 0 has an in-neighbour u with d[u] = d[v]-1
//      (these three conditions characterise exact BFS distances)
//   4. async versions: no pending bit may remain in the status array
#pragma once

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif
#ifdef DFQ_NVRTC
#include <cuda.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "dfq_params.h"

enum DfqImpl { IMPL_ORIG = 0, IMPL_BOUNDED = 1, IMPL_FULL = 2 };
static const char* kImplName[] = {"orig", "bounded", "full"};

#define HCHECK(x)                                                                         \
    do {                                                                                  \
        cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                          \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_),        \
                    __FILE__, __LINE__, #x);                                              \
            exit(3);                                                                      \
        }                                                                                 \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel handle / launch abstraction
// ---------------------------------------------------------------------------
struct DfqKernel {
#ifdef DFQ_NVRTC
    CUfunction fn = nullptr;
#else
    const void* fn = nullptr;
#endif
};

static int dfq_occupancy(const DfqKernel& k, int block, size_t smem)
{
    int nb = 0;
#ifdef DFQ_NVRTC
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.fn, block, smem) != CUDA_SUCCESS) return 0;
#else
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.fn, block, smem) != cudaSuccess) return 0;
#endif
    return nb;
}

static bool dfq_launch_coop(const DfqKernel& k, int grid, int block, size_t smem, void** args, std::string* err)
{
#ifdef DFQ_NVRTC
    CUresult r = cuLaunchCooperativeKernel(k.fn, grid, 1, 1, block, 1, 1, (unsigned)smem, 0, args);
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        *err = s ? s : "launch failed";
        return false;
    }
#else
    cudaError_t r = cudaLaunchCooperativeKernel(k.fn, dim3(grid), dim3(block), args, smem, 0);
    if (r != cudaSuccess) { *err = cudaGetErrorString(r); return false; }
#endif
    return true;
}

// Supplies the kernel for (impl, qcap).  nvcc builds return a static pointer,
// the NVRTC build compiles on demand.  Original DFQ bakes qcap (FTR_SIZE_A) in.
typedef bool (*DfqKernelProvider)(int impl, int qcap, DfqKernel* out, std::string* err);

// ---------------------------------------------------------------------------
// Graph (same .dat format as the original program)
//   N E SOURCE \n  N x "start length" \n  E x "dst weight"
// ---------------------------------------------------------------------------
struct Graph {
    int N = 0;
    long long E = 0;
    int defaultSource = 0;
    std::vector<DfqNode> node;
    std::vector<int> edge;
};

struct FastReader {
    FILE* f;
    std::vector<char> buf;
    size_t pos = 0, len = 0;
    explicit FastReader(FILE* f_) : f(f_), buf(1 << 24) {}
    int getc_() {
        if (pos == len) { len = fread(buf.data(), 1, buf.size(), f); pos = 0; if (len == 0) return -1; }
        return buf[pos++];
    }
    bool readLL(long long& out) {
        int ch = getc_();
        while (ch != -1 && ch != '-' && (ch < '0' || ch > '9')) ch = getc_();
        if (ch == -1) return false;
        bool neg = false;
        if (ch == '-') { neg = true; ch = getc_(); }
        long long v = 0;
        while (ch >= '0' && ch <= '9') { v = v * 10 + (ch - '0'); ch = getc_(); }
        out = neg ? -v : v;
        return true;
    }
};

static bool load_graph(const char* path, Graph& g)
{
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    FastReader r(f);
    long long n, e, s, a, b;
    if (!r.readLL(n) || !r.readLL(e) || !r.readLL(s)) { fclose(f); return false; }
    if (n <= 0 || n > 0x7FFFFFFF || e < 0 || e > 0x7FFFFFFF) { fclose(f); fprintf(stderr, "bad header\n"); return false; }
    g.N = (int)n; g.E = e; g.defaultSource = (int)s;
    g.node.resize(n);
    g.edge.resize(e);
    for (long long i = 0; i < n; ++i) {
        if (!r.readLL(a) || !r.readLL(b)) { fclose(f); fprintf(stderr, "truncated node list\n"); return false; }
        if (a < 0 || b < 0 || a + b > e) { fclose(f); fprintf(stderr, "bad node %lld\n", i); return false; }
        g.node[i].start = (int)a; g.node[i].length = (int)b;
    }
    for (long long i = 0; i < e; ++i) {
        if (!r.readLL(a) || !r.readLL(b)) { fclose(f); fprintf(stderr, "truncated edge list\n"); return false; }
        if (a < 0 || a >= n) { fclose(f); fprintf(stderr, "bad edge %lld\n", i); return false; }
        g.edge[i] = (int)a;
    }
    fclose(f);
    return true;
}

// ---------------------------------------------------------------------------
// Reference + verification
// ---------------------------------------------------------------------------
static void cpu_bfs(const Graph& g, int src, std::vector<int>& d)
{
    d.assign(g.N, -1);
    std::vector<int> q;
    q.reserve(1024);
    d[src] = 0;
    q.push_back(src);
    for (size_t h = 0; h < q.size(); ++h) {
        const int u = q[h];
        const int s = g.node[u].start, e = s + g.node[u].length;
        for (int i = s; i < e; ++i) {
            const int v = g.edge[i];
            if (d[v] < 0) { d[v] = d[u] + 1; q.push_back(v); }
        }
    }
}

// Returns the number of violated certificate conditions (0 == exact BFS distances).
static long long bfs_certificate(const Graph& g, int src, const std::vector<int>& d)
{
    long long bad = 0;
    if (d[src] != 0) ++bad;
    std::vector<char> hasParent(g.N, 0);
    for (int u = 0; u < g.N; ++u) {
        if (d[u] < -1) { ++bad; continue; }
        if (d[u] == 0 && u != src) ++bad;
        if (d[u] < 0) continue;
        const int s = g.node[u].start, e = s + g.node[u].length;
        for (int i = s; i < e; ++i) {
            const int v = g.edge[i];
            if (d[v] < 0 || d[v] > d[u] + 1) ++bad;
            else if (d[v] == d[u] + 1) hasParent[v] = 1;
        }
    }
    for (int v = 0; v < g.N; ++v)
        if (d[v] > 0 && !hasParent[v]) ++bad;
    return bad;
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------
static std::vector<int> parse_list(const char* s)
{
    std::vector<int> v;
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == ',' || *p == 0) { if (!cur.empty()) v.push_back(atoi(cur.c_str())); cur.clear(); if (!*p) break; }
        else cur += *p;
    }
    return v;
}

struct Options {
    std::string graph;
    std::vector<int> sources;
    int randSources = 0;
    unsigned seed = 12345;
    std::vector<int> Ks{4};
    std::vector<int> ctas{0};
    std::vector<int> qcaps{2048};
    int block = 1024;
    int shareCap = -1;
    int stealT = -1;        // -1: auto = threads/32 (backlog > one round of warps)
    int adaptT = -2;        // Bounded: -2 static K; -1 adaptive with auto threshold; >=0 explicit
    bool gq = false;
    int reps = 1;
    int warmup = 0;
    bool verify = true;
    bool quiet = false;
    std::string dump;
};

static void usage(const char* prog)
{
    fprintf(stderr,
            "usage: %s <graph.dat> [options]\n"
            "  -s a,b,..   source nodes (default: source in file)\n"
            "  -R n        add n random source nodes (seed --seed)\n"
            "  -k a,b,..   window widths K (Bounded-Async only)        [4]\n"
            "  --adapt [T] Bounded: adaptive width, K = max width; T = frontier threshold\n"
            "              (default T = ctas*q/2: frontier no longer fits the sub-queues)\n"
            "  -c a,b,..   CTA counts, 0 = max co-resident            [0]\n"
            "  -q a,b,..   sub-queue capacities                       [2048]\n"
            "  -t n        threads per CTA                            [1024]\n"
            "  --share n   local pushes per round before spilling (async) [=q]\n"
            "  --steal n   steal-signal backlog threshold, 0 = off   [full: threads/32, bounded: 0]\n"
            "  --gq        put async sub-queues in global memory\n"
            "  -r n        repetitions per configuration              [1]\n"
            "  --warmup n  untimed launches before each configuration [0]\n"
            "  --no-verify skip CPU verification (benchmarking)\n"
            "  --dump f    write last distance array (int32) to f\n"
            "  --quiet     only RESULT lines\n",
            prog);
}

static bool parse_options(int argc, char** argv, Options& o)
{
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](void) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "-s") o.sources = parse_list(need());
        else if (a == "-R") o.randSources = atoi(need());
        else if (a == "--seed") o.seed = (unsigned)strtoul(need(), nullptr, 10);
        else if (a == "-k") o.Ks = parse_list(need());
        else if (a == "-c") o.ctas = parse_list(need());
        else if (a == "-q") o.qcaps = parse_list(need());
        else if (a == "-t") o.block = atoi(need());
        else if (a == "--share") o.shareCap = atoi(need());
        else if (a == "--steal") o.stealT = atoi(need());
        else if (a == "--adapt") {
            o.adaptT = -1;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') o.adaptT = atoi(argv[++i]);
        }
        else if (a == "--gq") o.gq = true;
        else if (a == "-r") o.reps = atoi(need());
        else if (a == "--warmup") o.warmup = atoi(need());
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--dump") o.dump = need();
        else if (a == "--quiet") o.quiet = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); exit(0); }
        else if (a[0] == '$') { /* original's interactive marker: ignored */ }
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); return false; }
        else if (o.graph.empty()) o.graph = a;
        else { fprintf(stderr, "unexpected argument %s\n", a.c_str()); return false; }
    }
    if (o.graph.empty()) { usage(argv[0]); return false; }
    if (o.block < 32 || o.block > 1024 || o.block % 32) { fprintf(stderr, "-t must be a multiple of 32 in [32,1024]\n"); return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Device state
// ---------------------------------------------------------------------------
struct DevState {
    DfqNode* node = nullptr;
    int* edge = nullptr;
    unsigned* sa = nullptr;       // async versions
    short* cost16 = nullptr;      // original version
    int* numNodes = nullptr;
    bool* done = nullptr;
    int* gqOrig = nullptr;        // original: ctas * qcap
    int* gqOrigSizes = nullptr;
    size_t gqOrigCap = 0;
    int* gqAsync = nullptr;       // async --gq: ctas * 2 * qcap
    size_t gqAsyncCap = 0;
    unsigned* version = nullptr;
    unsigned long long* idleTag = nullptr;
    int* idleCnt = nullptr;
    int* frontierCnt = nullptr;
    unsigned long long* stats = nullptr;
    int maxCtas = 0;
};

static void ensure_buffer(int** p, size_t* cap, size_t need)
{
    if (*cap >= need) return;
    if (*p) HCHECK(cudaFree(*p));
    HCHECK(cudaMalloc((void**)p, need * sizeof(int)));
    *cap = need;
}

struct RunOut {
    float ms = 0;
    std::vector<int> dist;
    long long pendingLeft = 0;
    unsigned long long stats[DFQ_NSTAT] = {0};
    bool ok = false;
    std::string err;
};

static RunOut run_gpu(int impl, const DfqKernel& k, const Graph& g, DevState& ds, int src,
                      int K, int ctas, int qcap, int block, int shareCap, int stealT, int adaptT, bool gq)
{
    RunOut out;
    void* args[8];
    size_t smem = 0;
    AsyncParams P;
    if (impl == IMPL_ORIG) {
        ensure_buffer(&ds.gqOrig, &ds.gqOrigCap, (size_t)ctas * qcap);
        HCHECK(cudaMemset(ds.cost16, 0xFF, sizeof(short) * g.N));
        short zero16 = 0;
        HCHECK(cudaMemcpy(ds.cost16 + src, &zero16, sizeof(short), cudaMemcpyHostToDevice));
        bool f = false;
        HCHECK(cudaMemcpy(ds.done, &f, sizeof(bool), cudaMemcpyHostToDevice));
        HCHECK(cudaMemset(ds.gqOrigSizes, 0, sizeof(int) * ds.maxCtas));
        args[0] = &ds.node; args[1] = &ds.edge; args[2] = &ds.cost16; args[3] = &ds.done;
        args[4] = &ds.numNodes; args[5] = &ds.gqOrig; args[6] = &ds.gqOrigSizes;
    } else {
        HCHECK(cudaMemset(ds.sa, 0xFF, sizeof(unsigned) * g.N));
        unsigned zero = 0;                                   // dist 0, pending
        HCHECK(cudaMemcpy(ds.sa + src, &zero, sizeof(unsigned), cudaMemcpyHostToDevice));
        HCHECK(cudaMemset(ds.version, 0, sizeof(unsigned)));
        HCHECK(cudaMemset(ds.idleTag, 0, sizeof(unsigned long long) * ds.maxCtas));
        HCHECK(cudaMemset(ds.idleCnt, 0, sizeof(int) * 3));
        HCHECK(cudaMemset(ds.frontierCnt, 0, sizeof(int) * 3));
        HCHECK(cudaMemset(ds.stats, 0, sizeof(unsigned long long) * DFQ_NSTAT));
        if (gq) ensure_buffer(&ds.gqAsync, &ds.gqAsyncCap, (size_t)ctas * 2 * qcap);
        P.node = ds.node; P.edge = ds.edge; P.sa = ds.sa; P.N = g.N;
        P.K = (impl == IMPL_BOUNDED) ? K : 0;
        P.adaptT = (impl == IMPL_BOUNDED && adaptT >= -1) ? (adaptT >= 0 ? adaptT : ctas * qcap / 2) : -1;
        P.qcap = qcap;
        P.shareCap = (shareCap > 0 && shareCap < qcap) ? shareCap : qcap;
        // default: steal signal only for Fully-Async (Bounded re-distributes work by
        // owner at every window's stripe scan; extra steal rescans measured slower)
        P.stealT = stealT >= 0 ? stealT : (impl == IMPL_FULL ? block / 32 : 0);
        P.gq = gq ? ds.gqAsync : nullptr;
        P.version = ds.version; P.idleTag = ds.idleTag; P.idleCnt = ds.idleCnt;
        P.frontierCnt = ds.frontierCnt; P.stats = ds.stats;
        args[0] = &P;
        smem = gq ? 0 : (size_t)2 * qcap * sizeof(int);
    }
    HCHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    HCHECK(cudaEventCreate(&e0));
    HCHECK(cudaEventCreate(&e1));
    HCHECK(cudaEventRecord(e0, 0));
    if (!dfq_launch_coop(k, ctas, block, smem, args, &out.err)) {
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return out;
    }
    HCHECK(cudaEventRecord(e1, 0));
    cudaError_t se = cudaEventSynchronize(e1);
    if (se != cudaSuccess) { out.err = cudaGetErrorString(se); return out; }
    HCHECK(cudaGetLastError());
    HCHECK(cudaEventElapsedTime(&out.ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    out.dist.resize(g.N);
    if (impl == IMPL_ORIG) {
        std::vector<short> c(g.N);
        HCHECK(cudaMemcpy(c.data(), ds.cost16, sizeof(short) * g.N, cudaMemcpyDeviceToHost));
        for (int i = 0; i < g.N; ++i) out.dist[i] = c[i] < 0 ? -1 : c[i];
    } else {
        std::vector<unsigned> w(g.N);
        HCHECK(cudaMemcpy(w.data(), ds.sa, sizeof(unsigned) * g.N, cudaMemcpyDeviceToHost));
        for (int i = 0; i < g.N; ++i) {
            if ((w[i] & 1u) == 0) ++out.pendingLeft;
            const unsigned d = w[i] >> 1;
            out.dist[i] = (d == DFQ_DIST_INF) ? -1 : (int)d;
        }
        HCHECK(cudaMemcpy(out.stats, ds.stats, sizeof(out.stats), cudaMemcpyDeviceToHost));
    }
    out.ok = true;
    return out;
}

// ---------------------------------------------------------------------------
// Main driver shared by all three versions
// ---------------------------------------------------------------------------
static int bfs_main(int argc, char** argv, int impl, DfqKernelProvider provider)
{
    Options o;
    if (!parse_options(argc, argv, o)) return 2;

    auto t0 = std::chrono::steady_clock::now();
    Graph g;
    if (!load_graph(o.graph.c_str(), g)) return 1;
    auto t1 = std::chrono::steady_clock::now();

    int dev = 0;
    HCHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    HCHECK(cudaGetDeviceProperties(&prop, dev));
    if (!o.quiet) {
        printf("%s\n", o.graph.c_str());
        printf("# Impl  : %s\n# GPU   : %s (%d SMs)\n", kImplName[impl], prop.name, prop.multiProcessorCount);
        printf("# Nodes : %d\n# Edges : %lld\n# Load  : %.2f s\n", g.N, g.E,
               std::chrono::duration<double>(t1 - t0).count());
    }

    // sources
    std::vector<int> sources = o.sources;
    if (sources.empty() && o.randSources == 0) sources.push_back(g.defaultSource);
    std::mt19937 rng(o.seed);
    for (int i = 0; i < o.randSources; ++i) sources.push_back((int)(rng() % (unsigned)g.N));
    for (int s : sources)
        if (s < 0 || s >= g.N) { fprintf(stderr, "source %d out of range\n", s); return 2; }

    // device graph
    DevState ds;
    HCHECK(cudaMalloc((void**)&ds.node, sizeof(DfqNode) * g.N));
    HCHECK(cudaMalloc((void**)&ds.edge, sizeof(int) * std::max<long long>(g.E, 1)));
    HCHECK(cudaMemcpy(ds.node, g.node.data(), sizeof(DfqNode) * g.N, cudaMemcpyHostToDevice));
    if (g.E) HCHECK(cudaMemcpy(ds.edge, g.edge.data(), sizeof(int) * g.E, cudaMemcpyHostToDevice));
    if (impl == IMPL_ORIG) {
        HCHECK(cudaMalloc((void**)&ds.cost16, sizeof(short) * g.N));
        HCHECK(cudaMalloc((void**)&ds.numNodes, sizeof(int)));
        HCHECK(cudaMemcpy(ds.numNodes, &g.N, sizeof(int), cudaMemcpyHostToDevice));
        HCHECK(cudaMalloc((void**)&ds.done, sizeof(bool)));
    } else {
        HCHECK(cudaMalloc((void**)&ds.sa, sizeof(unsigned) * g.N));
        HCHECK(cudaMalloc((void**)&ds.version, sizeof(unsigned)));
        HCHECK(cudaMalloc((void**)&ds.idleCnt, sizeof(int) * 3));
        HCHECK(cudaMalloc((void**)&ds.frontierCnt, sizeof(int) * 3));
        HCHECK(cudaMalloc((void**)&ds.stats, sizeof(unsigned long long) * DFQ_NSTAT));
    }
    ds.maxCtas = prop.multiProcessorCount * 32;
    if (impl == IMPL_ORIG) HCHECK(cudaMalloc((void**)&ds.gqOrigSizes, sizeof(int) * ds.maxCtas));
    else HCHECK(cudaMalloc((void**)&ds.idleTag, sizeof(unsigned long long) * ds.maxCtas));

    std::vector<int> Ks = (impl == IMPL_BOUNDED) ? o.Ks : std::vector<int>{0};
    long long totalFail = 0;
    std::vector<int> ref;
    int refSrc = -1;
    std::vector<int> lastDist;

    for (int src : sources) {
        if (o.verify) { cpu_bfs(g, src, ref); refSrc = src; }
        for (int qcap : o.qcaps) {
            if (qcap < 1) { fprintf(stderr, "bad queue capacity %d\n", qcap); return 2; }
            if (impl == IMPL_ORIG && qcap < o.block) {
                fprintf(stderr, "original DFQ requires q >= threads per CTA (got %d < %d)\n", qcap, o.block);
                return 2;
            }
            if (impl != IMPL_ORIG && !o.gq && (size_t)2 * qcap * sizeof(int) > 48 * 1024) {
                fprintf(stderr, "q=%d exceeds 48KB shared memory, use --gq\n", qcap);
                return 2;
            }
            DfqKernel kern;
            std::string kerr;
            if (!provider(impl, qcap, &kern, &kerr)) { fprintf(stderr, "kernel: %s\n", kerr.c_str()); return 2; }
            const size_t smem = (impl == IMPL_ORIG || o.gq) ? 0 : (size_t)2 * qcap * sizeof(int);
            const int occ = dfq_occupancy(kern, o.block, smem);
            const int maxCtas = occ * prop.multiProcessorCount;
            if (maxCtas <= 0) { fprintf(stderr, "kernel cannot be resident with block=%d smem=%zu\n", o.block, smem); return 2; }
            for (int ctaReq : o.ctas) {
                const int ctas = ctaReq <= 0 ? maxCtas : ctaReq;
                if (ctas > maxCtas || ctas > ds.maxCtas) {
                    fprintf(stderr, "ctas=%d exceeds co-resident limit %d\n", ctas, maxCtas);
                    return 2;
                }
                for (int K : Ks) {
                    if (impl == IMPL_BOUNDED && K < 1) { fprintf(stderr, "K must be >= 1\n"); return 2; }
                    for (int w = 0; w < o.warmup; ++w)
                        (void)run_gpu(impl, kern, g, ds, src, K, ctas, qcap, o.block, o.shareCap, o.stealT,
                                      o.adaptT, o.gq);
                    for (int rep = 0; rep < o.reps; ++rep) {
                        RunOut r = run_gpu(impl, kern, g, ds, src, K, ctas, qcap, o.block, o.shareCap, o.stealT,
                                           o.adaptT, o.gq);
                        if (!r.ok) {
                            printf("RESULT impl=%s src=%d K=%d ctas=%d q=%d rep=%d status=LAUNCH_FAIL msg=\"%s\"\n",
                                   kImplName[impl], src, K, ctas, qcap, rep, r.err.c_str());
                            ++totalFail;
                            continue;
                        }
                        long long err = -1, unreachErr = -1, cert = -1;
                        int maxDist = 0;
                        long long touched = 0;
                        for (int i = 0; i < g.N; ++i)
                            if (r.dist[i] >= 0) { ++touched; maxDist = std::max(maxDist, r.dist[i]); }
                        if (o.verify) {
                            err = 0; unreachErr = 0;
                            for (int i = 0; i < g.N; ++i) {
                                if (r.dist[i] != ref[i]) {
                                    ++err;
                                    if (ref[i] < 0 || r.dist[i] < 0) ++unreachErr;
                                }
                            }
                            cert = bfs_certificate(g, src, r.dist);
                        }
                        const bool pass = !o.verify || (err == 0 && cert == 0 && r.pendingLeft == 0);
                        if (!pass) ++totalFail;
                        if (!o.quiet) {
                            printf("- Dist  = %d\n", maxDist);
                            printf("- Touch = %g %% (%lld / %d)\n", 100.0 * touched / g.N, touched, g.N);
                            printf("- Error = %lld\n", err);
                            printf("- Time  = %gms\n", r.ms);
                        }
                        const unsigned long long* S = r.stats;
                        const std::string kTag = (impl == IMPL_BOUNDED && o.adaptT >= -1) ? "A" + std::to_string(K)
                                                                                         : std::to_string(K);
                        printf("RESULT impl=%s src=%d K=%s ctas=%d q=%d rep=%d status=%s time_ms=%.4f err=%lld "
                               "unreach_err=%lld cert=%lld pending=%lld depth=%d touched=%lld",
                               kImplName[impl], src, kTag.c_str(), ctas, qcap, rep, pass ? "PASS" : "FAIL", r.ms, err,
                               unreachErr, cert, r.pendingLeft, maxDist, touched);
                        if (impl != IMPL_ORIG)
                            printf(" expand=%llu claimfail=%llu relax=%llu correct=%llu push=%llu spill=%llu defer=%llu "
                                   "scans=%llu scanenq=%llu rounds=%llu bumps=%llu idle=%llu termchk=%llu epochs=%llu overflow=%llu "
                                   "epochs_k1=%llu",
                                   S[ST_EXPAND], S[ST_CLAIM_FAIL], S[ST_RELAX], S[ST_CORRECT], S[ST_PUSH], S[ST_SPILL],
                                   S[ST_DEFER], S[ST_SCAN_PASS], S[ST_SCAN_ENQ], S[ST_ROUND], S[ST_BUMP], S[ST_IDLE],
                                   S[ST_TERM_CHECK], S[ST_EPOCH], S[ST_OVERFLOW], S[ST_EPOCH_K1]);
                        printf("\n");
                        fflush(stdout);
                        lastDist.swap(r.dist);
                    }
                }
            }
        }
    }
    (void)refSrc;
    if (!o.dump.empty() && !lastDist.empty()) {
        FILE* f = fopen(o.dump.c_str(), "wb");
        if (f) { fwrite(lastDist.data(), sizeof(int), lastDist.size(), f); fclose(f); }
    }
    printf("SUMMARY impl=%s failures=%lld\n", kImplName[impl], totalFail);
    return totalFail ? 1 : 0;
}
