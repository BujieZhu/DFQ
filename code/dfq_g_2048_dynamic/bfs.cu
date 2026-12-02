#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <bits/stdc++.h>
#include <cooperative_groups.h>
using namespace std;
using namespace cooperative_groups;
namespace cg = cooperative_groups;

// shared-q/atomic-sa/non-sep/lower-bound/

#define TILE_LOG_A 5
#define TILE_SIZ_A 32
#define FTR_SIZE_A 2048

typedef struct
{
	int start;     // Index of first adjacent node in Ea	
	int length;    // Number of adjacent nodes 
} Node;

__device__ inline void VISIT_tiled(thread_group tile, Node *node, int *edge, short *cost, bool *done, int ftr)
{
    int start = node[ftr].start;
    int end = start + node[ftr].length;
    
    for(int i = start+tile.thread_rank(); i < end; i += tile.size()){
        int nid = edge[i];
        if(cost[nid] < 0){
            cost[nid] = cost[ftr] + 1;
            *done = false;
        }
    }
}

__device__ int NODE_i;
__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES, int *globalQueue, int *globalQueueSizes)
{
    __shared__ int node_i;

    // 每個 CTA 使用不同的 Global Queue
    int *ftr_AQ = globalQueue + (size_t)blockIdx.x * FTR_SIZE_A;

    // 每個 CTA 使用不同的 Global Counter
    int &ftr_size_AQ = globalQueueSizes[blockIdx.x];

    grid_group grid = this_grid();
    thread_group tile_S = tiled_partition(grid, TILE_SIZ_A);
    
    for(short iter = 0; !(*done) || !iter; iter++){
        if(threadIdx.x == 0){
            ftr_size_AQ = 0;
        }
        if(threadIdx.x + blockIdx.x * blockDim.x == 0){
            NODE_i = gridDim.x * blockDim.x;
        }
        if (threadIdx.x == 0)
            node_i = blockIdx.x * blockDim.x;
        if (blockIdx.x == 0 && threadIdx.x == 0)
            NODE_i = gridDim.x * blockDim.x;
        grid.sync();
        *done = true;
        while (node_i < *NUM_NODES) {
            int idx = node_i + threadIdx.x;


            
            if(idx < *NUM_NODES && cost[idx] == iter && node[idx].length){
                ftr_AQ[atomicAdd(&ftr_size_AQ, 1)] = idx;
            }
            __syncthreads();
            if(ftr_size_AQ >= FTR_SIZE_A - blockDim.x){
                for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
                    VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j]);
                }
                __syncthreads();
                if(threadIdx.x == 0){
                    ftr_size_AQ = 0;
                }
                __syncthreads();
            }
            __syncthreads(); // protect CTA-shared node_i
            if (threadIdx.x == 0)
                node_i = atomicAdd(&NODE_i, blockDim.x);
            __syncthreads(); // publish the next chunk
        }
        for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
            VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j]);
        }
        grid.sync();
    }
}

int main(int argc, char* argv[])
{
    printf("\033[0;1;33m"); cout << argv[1] + 15; printf("\033[0;1m\n");
	ifstream fin;
    int _, *NUM_NODES, NUM_EDGES, SOURCE;
    cudaMallocManaged(&NUM_NODES, sizeof(int));
    fin.open(argv[1]);
    fin >> *NUM_NODES >> NUM_EDGES >> SOURCE;

	Node* node;
	int* edge;
	short* cost;
	int* count;
    cudaMallocManaged(&node, sizeof(Node)*(*NUM_NODES));
    cudaMallocManaged(&edge, sizeof(int)*NUM_EDGES);
    cudaMallocManaged(&cost, sizeof(short)*(*NUM_NODES));
    cudaMallocManaged(&count, sizeof(int));
    for(int i=0;i<*NUM_NODES;i++) fin >> node[i].start >> node[i].length;
    for(int i=0;i<NUM_EDGES;i++) fin >> edge[i] >> _;
    fin.close();

    for(string is_exit = ""; is_exit != "y"; )
    {
        do{
            if(is_exit == ""){
                cout << "# Nodes : " << *NUM_NODES << endl;
                cout << "# Edges : " <<  NUM_EDGES << endl;
                cout << "Source  : " <<     SOURCE << endl;
            }
            else{
                cout << "Source  : ";
                cin >> SOURCE;
            }
        } while(SOURCE >= *NUM_NODES || SOURCE < 0);

        for(int i=0;i<*NUM_NODES;i++) cost[i] = (i == SOURCE) ? 0 : -1;

        vector<int> F;
        F.push_back(SOURCE);
        bool *X = (bool*)malloc(sizeof(bool)*(*NUM_NODES));
        for(int i=0;i<*NUM_NODES;i++) X[i] = (i == SOURCE);
        int *C = (int*)malloc(sizeof(int)*(*NUM_NODES));
        for(int i=0;i<*NUM_NODES;i++) C[i] = 0;
        // vector<vector<int>> frontier_every_round;
        // int maxi = 0;
        
        for(;!F.empty();)
        {
            vector<int> F_next;
            // maxi = F.size()>maxi?F.size():maxi;
            // vector<int> tmp;
            for(int i=F.size()-1;i>=0;i--)
            {
                int id = F[i];
                // tmp.push_back(id);
                int start = node[id].start;
                int end = start + node[id].length;
                for (int j = start; j < end; j++) 
                {
                    int nid = edge[j];
                    if (X[nid] == false)
                    {
                        X[nid] = true;
                        C[nid] = C[id] + 1;
                        F_next.push_back(nid);
                    }
                }
                F.pop_back();
            }
            F = F_next;
            // sort(tmp.begin(), tmp.end());
            // frontier_every_round.push_back(tmp);
        }

        int numBlocksPerSM = 1;
        int numThreads = 1024;
        bool* done;
        cudaMallocManaged(&done, sizeof(bool));
        (*done) = false;
        (*count) = 0;
        int device = -1;
        cudaGetDevice(&device);
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &numBlocksPerSM,
            CUDA_BFS_KERNEL_CG_NEW,
            numThreads,
            0
        );

        // 先固定 170 CTA，與目前 DFQ-S 測試一致
        dim3 num_blocks(170, 1, 1); // fixed cooperative grid size
        dim3 block_size(numThreads, 1, 1);

        // Global Memory 配置
        int *globalQueue = nullptr;
        int *globalQueueSizes = nullptr;

        // 每個 CTA 有 2048 個 int
        cudaError_t err1 = cudaMalloc(
            &globalQueue,
            (size_t)num_blocks.x * FTR_SIZE_A * sizeof(int)
        );

        // 每個 CTA 有一個 Counter
        cudaError_t err2 = cudaMalloc(
            &globalQueueSizes,
            (size_t)num_blocks.x * sizeof(int)
        );

        if (err1 != cudaSuccess || err2 != cudaSuccess) {
            cerr << "CUDA allocation failed" << endl;
            return 1;
        }

        // 傳入 Kernel 的參數
        void *kernelArgs[] = {
            &node,
            &edge,
            &cost,
            &done,
            &NUM_NODES,
            &globalQueue,
            &globalQueueSizes
        };

        cout << "num_blocks: " << num_blocks.x << endl;
        cout << "block_size: " << block_size.x << endl;

        cudaMemLocation location{};
        location.type = cudaMemLocationTypeDevice;
        location.id = device;
        cudaMemPrefetchAsync(node, sizeof(Node)*(*NUM_NODES), location, 0, NULL);
        cudaMemPrefetchAsync(edge, sizeof(int)*NUM_EDGES, location, 0, NULL);
        cudaMemPrefetchAsync(cost, sizeof(short)*(*NUM_NODES), location, 0, NULL);
        cudaMemPrefetchAsync(done, sizeof(bool), location, 0, NULL);
        cudaMemPrefetchAsync(NUM_NODES, sizeof(int), location, 0, NULL);    
    
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        auto a = cudaLaunchCooperativeKernel((void*)CUDA_BFS_KERNEL_CG_NEW, num_blocks, block_size, kernelArgs);
        cudaDeviceSynchronize();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float time;
        cudaEventElapsedTime(&time, start, stop);

        int near_nodes = 0, near_errors = 0, dist = 0;
        for (int i = 0; i<*NUM_NODES; i++)
            if(X[i]){
                near_nodes++;
                if(cost[i] != C[i]) near_errors++;
                else dist = max(dist, cost[i]);
            }
        cout << "- Dist  = " << dist << endl;
        cout << "- Touch = " << (double)near_nodes / (double)(*NUM_NODES) * 100 << " % (" << near_nodes << " / " << *NUM_NODES << ")" << endl;
        (near_errors) ? printf("- Error = \033[31m%d\033[0;1m\n", near_errors) : printf("- Error = 0\n");
        cout << "- Time  = " << time << "ms" << endl;

        cudaFree(globalQueue);
        cudaFree(globalQueueSizes);

        if(argv[argc - 1][0] == '$')
        {
            printf("\033[5mExit? [y/n]\033[0;1m ");
            cin >> is_exit;
            printf("\033[1A\033[K");
        }
        else is_exit = "y";
    }

    printf("\033[0m");
    cudaFree(NUM_NODES);
    cudaFree(node);
    cudaFree(edge);
    cudaFree(cost);
    cudaFree(count);
}