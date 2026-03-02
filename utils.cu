#include "utils.h"
#include <iostream>

void printDeviceInfo(int device){
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);

    std::cout << "Name: " << prop.name << "\n";
    std::cout << "Compute capability: "
              << prop.major << "." << prop.minor << "\n";
    std::cout << "Global memory (MB): "
              << prop.totalGlobalMem / (1024 * 1024) << "\n";
    std::cout << "Multiprocessors: "
              << prop.multiProcessorCount << "\n";
    std::cout << "Max threads per block: "
              << prop.maxThreadsPerBlock << "\n";
    std::cout << "Name: " << prop.name << "\n";
    std::cout << "SMs: " << prop.multiProcessorCount << "\n";
    std::cout << "Warp size: " << prop.warpSize << "\n";
    std::cout << "Shared mem/block: " << prop.sharedMemPerBlock << "\n";
}