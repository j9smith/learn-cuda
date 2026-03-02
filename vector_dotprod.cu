#include "utils.h"
#include <iostream>
#include <vector>
#include <numeric>

const int N = 33 * 1024;
const int threadsPerBlock = 256;
const int numBlocks = 256;

__global__ void dot(float *a, float *b, float *c){
    // Define shared memory for all threads in block
    __shared__ float cache[threadsPerBlock];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cacheIdx = threadIdx.x;

    float temp{0};

    /* 
    Strided access across global vector like a moving window.
    Each thread will firstly operate on its first global threadidx tid (see
    above), then stride blockdim.x*gridDim.x. 
    */
    while(tid < N){
        temp += a[tid] * b[tid];
        tid += blockDim.x * gridDim.x;
    }

    // Stored sum of a[i]*b[i] for all values handled by this thread
    cache[cacheIdx] = temp;

    // Wait for all threads to reach this point
    __syncthreads();

    /*
    Say our cache is size 256 (256 threads in block).
    if(cacheIdx < i) -- If thread is in first half of cache
    Add value of idx to the corresponding location in 2nd half of cache
    e.g., idx 0 + idx 0+128; idx 128 + idx 128+128; etc.
    So we reduce the second half of the cache into the first half.
    Then repeat until i=1 (i.e., reduced into two values in cache)
    Which will sum together to yield one value, then int(1)/=2 = 0. 
    */
    int i = blockDim.x / 2;
    while(i != 0){
        if(cacheIdx < i){
            cache[cacheIdx] += cache[cacheIdx + i];
        }
        __syncthreads();
        i /= 2;
    }

    /* 
    Reduced value (i.e., the reduced sum across all threads in block)
    occupies cache[0]. We want to write this value to global memory
    (recall that c is stored in DRAM on device because of cudaMalloc).
    We only need one thread to perform this operation (0 is chosen
    arbitrarily).
    */
    if(threadIdx.x == 0){
        c[blockIdx.x] = cache[0];
    }
}

int main(){
    // Allocate memory on host (CPU) for three vectors of floats
    std::vector<float> a(N), b(N), c(numBlocks);

    // Allocate memory on host for three (uninitialised) float pointers
    float *da, *db, *dc;

    // Allocate memory on device (GPU) for the three vectors
    // Store the on-device address in da, db, dc
    CUDA_CHECK(cudaMalloc(&da, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dc, numBlocks * sizeof(float)));

    // Initialise the float vectors with arbitrarily chosen values
    for (int i=0; i < N; i++){
        a[i] = i;
        b[i] = i + 2;
    }

    // Populate memory at address da and db with vectors and b initialised
    // on host.
    CUDA_CHECK(cudaMemcpy(da, a.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    // Launch kernel with blocks, threadsPerBlock
    dot<<<numBlocks, threadsPerBlock>>>(da, db, dc);

    // Populate the c vector on-host with the data stored at dc on device
    CUDA_CHECK(cudaMemcpy(c.data(), dc, numBlocks * sizeof(float), cudaMemcpyDeviceToHost));

    // c is a vector of length blockDim.x (the number of blocks)
    // we want to sum across blocks to yield final value.
    float sum = std::accumulate(c.begin(), c.end(), 0.0f);

    std::cout << "Value: " << sum << "\n";

    // Free the data
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);

    return 0;
}