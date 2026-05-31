#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void global_reduce_kernel(float *d_out, float *d_in) {
    // 本块在数组中的起始索引
    int base = blockIdx.x * blockDim.x;
//    int myId = threadIdx.x + blockDim.x * blockIdx.x;
    int tid = threadIdx.x;

    // do reduction in global mem
    // 在全局内存上对本块的数据段进行归约（原地修改）
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            d_in[base + tid] += d_in[base + tid + s];
        }
        __syncthreads();        // make sure all adds at one stage are done!
    }

    // only thread 0 writes result for this block back to global mem
    // 本块的第一个元素现在存放了块内部分和
    if (tid == 0) {
        d_out[blockIdx.x] = d_in[base];
    }
}

__global__ void shmem_reduce_kernel(float *d_out, const float *d_in) {
    // sdata is allocated in the kernel call: 3rd arg to <<<b, t, shmem>>>
    extern __shared__ float sdata[];

    int myId = threadIdx.x + blockDim.x * blockIdx.x;
    int tid = threadIdx.x;

    // load shared mem from global mem
    sdata[tid] = d_in[myId];
    __syncthreads();            // make sure entire block is loaded!

    // do reduction in shared mem
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();        // make sure all adds at one stage are done!
    }

    // only thread 0 writes result for this block back to global mem
    if (tid == 0) {
        d_out[blockIdx.x] = sdata[0];
    }
}

void reduce(float *d_out, float *d_intermediate, float *d_in,
            int size, bool usesSharedMemory) {
    // assumes that size is not greater than maxThreadsPerBlock^2
    // and that size is a multiple of maxThreadsPerBlock
    const int maxThreadsPerBlock = 1024;
    int threads = maxThreadsPerBlock;
    int blocks = size / maxThreadsPerBlock;
    if (usesSharedMemory) {
        shmem_reduce_kernel<<<blocks, threads, threads * sizeof(float)>>>
                (d_intermediate, d_in);
    } else {
        global_reduce_kernel<<<blocks, threads>>>
                (d_intermediate, d_in);
    }
    // now we're down to one block left, so reduce it
    threads = blocks; // launch one thread for each block in prev step
    blocks = 1;
    if (usesSharedMemory) {
        shmem_reduce_kernel<<<blocks, threads, threads * sizeof(float)>>>
                (d_out, d_intermediate);
    } else {
        global_reduce_kernel<<<blocks, threads>>>
                (d_out, d_intermediate);
    }
}

int main(int argc, char **argv) {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        fprintf(stderr, "error: no devices supporting CUDA.\n");
        exit(EXIT_FAILURE);
    }
    int dev = 0;
    cudaSetDevice(dev);

    cudaDeviceProp devProps;
    if (cudaGetDeviceProperties(&devProps, dev) == 0) {
        printf("Using device %d:\n", dev);
        printf("%s; global mem: %llu B; compute v%d.%d; clock: %d kHz\n",
               devProps.name,
               (unsigned long long) devProps.totalGlobalMem,
               devProps.major, devProps.minor, devProps.clockRate);
    }

    const int ARRAY_SIZE = 1 << 20;
    const int ARRAY_BYTES = ARRAY_SIZE * sizeof(float);

    // 生成随机数组并计算 CPU 总和
    float *h_in = (float *) malloc(ARRAY_BYTES);
    float cpu_sum = 0.0f;
    for (int i = 0; i < ARRAY_SIZE; i++) {
        h_in[i] = -1.0f + (float) random() / ((float) RAND_MAX / 2.0f);
        cpu_sum += h_in[i];
    }
    printf("CPU sum: %f\n", cpu_sum);

    // GPU 内存分配
    float *d_in, *d_intermediate, *d_out;
    cudaMalloc(&d_in, ARRAY_BYTES);
    cudaMalloc(&d_intermediate, ARRAY_BYTES);
    cudaMalloc(&d_out, sizeof(float));
    cudaMemcpy(d_in, h_in, ARRAY_BYTES, cudaMemcpyHostToDevice);

    int whichKernel = (argc == 2) ? atoi(argv[1]) : 0;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 计时并执行归约（重复 100 次）
    cudaEventRecord(start, 0);
    for (int i = 0; i < 100; i++) {
        reduce(d_out, d_intermediate, d_in, ARRAY_SIZE, whichKernel == 1);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float elapsedTime;
    cudaEventElapsedTime(&elapsedTime, start, stop);
    elapsedTime /= 100.0f;
    printf("Average time: %f ms\n", elapsedTime);  // 注意单位是毫秒

    // 获取 GPU 结果
    float gpu_sum;
    cudaMemcpy(&gpu_sum, d_out, sizeof(float), cudaMemcpyDeviceToHost);
    printf("GPU sum: %f\n", gpu_sum);
    printf("Difference: %e\n", fabs(cpu_sum - gpu_sum));

    // 清理内存
    free(h_in);
    cudaFree(d_in);
    cudaFree(d_intermediate);
    cudaFree(d_out);
    return 0;
}