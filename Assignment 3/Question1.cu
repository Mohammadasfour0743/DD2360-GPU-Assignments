#include <stdio.h>
#include <sys/time.h>
#include <random>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#define NUM_BINS 4096
#define SATURATION 127

__global__ void histogram_kernel(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins)
{
  __shared__ unsigned int s_bins[NUM_BINS];

  // zero the bins
  for (unsigned int i = threadIdx.x; i < num_bins; i += blockDim.x)
    s_bins[i] = 0;
  __syncthreads();

  // count
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int stride = blockDim.x * gridDim.x;
  for (unsigned int i = idx; i < num_elements; i += stride)
    atomicAdd(&s_bins[input[i]], 1);
  __syncthreads();

  // merge into global bin
  for (unsigned int i = threadIdx.x; i < num_bins; i += blockDim.x)
  {
    unsigned int c = s_bins[i];
    if (c > 0)
      atomicAdd(&bins[i], c); // skip empty bins: saves atomics
  }
}

__global__ void convert_kernel(unsigned int *bins, unsigned int num_bins)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_bins && bins[i] > SATURATION)
    bins[i] = SATURATION;
}

int main(int argc, char **argv)
{

  int inputLength;
  unsigned int *hostInput;
  unsigned int *hostBins;
  unsigned int *resultRef;
  unsigned int *deviceInput;
  unsigned int *deviceBins;

  // Read from input
  inputLength = atoi(argv[1]);
  printf("The input length is %d\n", inputLength);

  hostInput = (unsigned int *)malloc(inputLength * sizeof(unsigned int));
  hostBins = (unsigned int *)malloc(NUM_BINS * sizeof(unsigned int));
  resultRef = (unsigned int *)malloc(NUM_BINS * sizeof(unsigned int));

  //@@ Insert code below to initialize hostInput to random numbers whose values range from 0 to (NUM_BINS - 1)
  int distType = (argc > 2) ? atoi(argv[2]) : 0; // Second arg is which distribution

  std::mt19937 gen(42);
  std::uniform_int_distribution<unsigned int> uni(0, NUM_BINS - 1);
  std::normal_distribution<double> normal(NUM_BINS / 2.0, NUM_BINS / 32.0); // mean 2048, stddev 128
  for (int i = 0; i < inputLength; i++)
  {
    if (distType == 0)
      hostInput[i] = uni(gen);
    else
    { // normal stuff
      int v = (int)normal(gen);
      if (v < 0)
        v = 0;
      if (v > NUM_BINS - 1)
        v = NUM_BINS - 1;
      hostInput[i] = (unsigned int)v;
    }
  }

  //@@ Insert code below to create reference result in CPU
  auto cpuStart = std::chrono::high_resolution_clock::now();

  memset(resultRef, 0, NUM_BINS * sizeof(unsigned int));
  for (int i = 0; i < inputLength; i++)
    resultRef[hostInput[i]]++;
  for (int b = 0; b < NUM_BINS; b++)
    if (resultRef[b] > SATURATION)
      resultRef[b] = SATURATION;

  std::chrono::duration<double, std::milli> cpuDuration = std::chrono::high_resolution_clock::now() - cpuStart;

  //@@ Insert code below to allocate GPU memory here
  cudaMalloc(&deviceInput, inputLength * sizeof(unsigned int));
  cudaMalloc(&deviceBins, NUM_BINS * sizeof(unsigned int));

  //@@ Insert code to Copy memory to the GPU here
  cudaMemcpy(deviceInput, hostInput, inputLength * sizeof(unsigned int),
             cudaMemcpyHostToDevice);

  //@@ Insert code to initialize GPU results
  cudaMemset(deviceBins, 0, NUM_BINS * sizeof(unsigned int));

  //@@ Initialize the grid and block dimensions here
  //@@ Launch the GPU Kernel here

  // Start GPU timer
  cudaEvent_t gpuStart, gpuStop;
  cudaEventCreate(&gpuStart);
  cudaEventCreate(&gpuStop);
  cudaEventRecord(gpuStart);
  int TPB1 = 256;
  int BPG1 = (inputLength + TPB1 - 1) / TPB1;
  histogram_kernel<<<BPG1, TPB1>>>(deviceInput, deviceBins, inputLength, NUM_BINS);

  //@@ Initialize the second grid and block dimensions here
  //@@ Launch the second GPU Kernel here
  int TPB2 = 256;
  int BPG2 = (NUM_BINS + TPB2 - 1) / TPB2;
  convert_kernel<<<BPG2, TPB2>>>(deviceBins, NUM_BINS);

  // end GPU timer
  cudaEventRecord(gpuStop);
  cudaEventSynchronize(gpuStop);
  float gpuMilliseconds = 0;
  cudaEventElapsedTime(&gpuMilliseconds, gpuStart, gpuStop);

  //@@ Copy the GPU memory back to the CPU here
  cudaMemcpy(hostBins, deviceBins, NUM_BINS * sizeof(unsigned int),
             cudaMemcpyDeviceToHost);

  printf("CPU Time: %.4f ms\n", cpuDuration.count());
  printf("GPU Kernel Time: %.4f ms\n", gpuMilliseconds);

  //@@ Insert code below to compare the output with the reference
  int errors = 0;
  for (int b = 0; b < NUM_BINS; b++)
    if (hostBins[b] != resultRef[b])
      errors++;
  printf(errors ? "FAILED: %d bins differ\n" : "Result matches reference\n", errors);

  // output data to file For plotting
  char fname[64];
  snprintf(fname, sizeof(fname), "hist_%s_%d.csv", distType ? "normal" : "uniform", inputLength);
  FILE *f = fopen(fname, "w");
  for (int b = 0; b < NUM_BINS; b++)
    fprintf(f, "%d,%u\n", b, hostBins[b]);
  fclose(f);

  //@@ Free the GPU memory here
  //@@ Free the CPU memory here
  cudaFree(deviceInput);
  cudaFree(deviceBins);
  free(hostInput);
  free(hostBins);
  free(resultRef);

  return 0;
}
