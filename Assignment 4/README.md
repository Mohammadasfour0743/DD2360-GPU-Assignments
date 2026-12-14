# Assignment 3: Computation Patterns

This guide outlines the steps required to set up the environment, execute the CUDA programs, and reproduce the profiling and simulation outputs for **Problems 1–3** and the **Bonus** problem.

## Problem 1

- File: `Question_1.ipynb`
 
- Open `Question_1.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the first cell (`%%writefile picture_kernel.cu`) to generate the CUDA source file.
- Run the second cell (`!nvcc -O2 picture_kernel.cu -o picture_kernel && ./picture_kernel`) to compile and execute the experiments for `(800, 600)`, `(600, 800)`, and `(600, 899)`.
- If you want to test different image dimensions or thread block sizes, modify the `runExperiment(X, Y)` calls in `main()` or `dim3 blockDim(64, 16)` in `runExperiment`.



## Problem 2

- File: Question_2.ipynb

- Open `Question_2.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the cells to write, compile, and run the CUDA code.
- If you want to test other array sizes or block sizes, just change the configuration lists inside the code snippets.
- Run the `nsys` cells and download the obtained file. Open it in Nsight systems to inspect execution timelines.


## Bonus

- File: bonus.ipynb

- Open `bonus.ipynb` in Google Colab and switch the runtime to a T4 GPU.
- Run the cells to write, compile, and run the CUDA code.
- Run the `ncu` and `nsys` cells to profile the kernels with NVIDIA Compute and Nsight.
	
