# Assignment 3: Computation Patterns

This guide outlines the steps required to set up the environment, execute the CUDA programs, and reproduce the profiling and simulation outputs for **Problems 1–3** and the **Bonus** problem.

## Problem 1

- File: Question1.cu

- To compile: \
`nvcc Question1.cu -o Question1` 

- To run with 1024 input length and use a Uniform distribution:  \
	`./Question1 1024 0` 
- To run with Normal Distribution: \
	`./Question1 1024 1` 
	
- To run Nvidia Compute and get the report:  \
	`ncu --kernel-name histogram_kernel --launch-skip 0 --launch-count 1 --section Occupancy --section LaunchStats ./Question1 1024 0`  

## Problem 2
- Open `Q2.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the first two cells to write, compile, and run the CUDA code.
- If you want to test other matrix sizes, just change the `M`, `N`, and `K` values in the code and run those two cells again.
- Run the `ncu` cell to profile the kernels with NVIDIA Nsight Compute.
- Run the last cell to benchmark multiple matrix sizes and plot the runtime comparison chart.


## Problem 3

- Open `Question3.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the cells in order to write `graph.h` and `bfs.cu`, compile with `nvcc`, and run the `grid` and `rmat` benchmarks.
- Run the timing cell to collect 10-run CPU vs. GPU medians.
- Run the `ncu` cell to profile the kernels for both inputs.





## Bonus

- Open `Bonus.ipynb` in Google Colab and switch the runtime to an **NVIDIA T4 GPU**.
- Run the first cell to write `tiled_gemm.cu` containing `cpu_gemm()`, `gemm()`, `convertDoubleToHalf()`, `wmma_gemm()`, and the accuracy loss routine.
- Run the second cell to compile and execute the `1024x2048` by `2048x1024` test case and verify accuracy loss against the CPU reference.
- Run the third cell to profile `wmma_gemm` with NVIDIA Nsight Compute (`ncu`) across different block sizes.
- Run the last cell to benchmark matrix sizes from `512x512` up to `8192x8192` and generate the runtime comparison bar chart (`wmma_benchmark.png`).

