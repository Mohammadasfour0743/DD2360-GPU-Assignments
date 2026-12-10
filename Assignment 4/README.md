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
- Open `Question2.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the cells to write, compile, and run the CUDA code.
- If you want to test other array sizes or block sizes, just change the input parameter or the block size variable.
- Run the `ncu` cells to profile the kernels with NVIDIA Nsight Compute.




## Bonus

- File: bonus.ipynb

- Open `bonus.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the cells to write, compile, and run the CUDA code.
- Run the `ncu` and `nsys` cells to profile the kernels with NVIDIA Compute and Nsight.
	
