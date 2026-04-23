#!/bin/sh
/usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_100a -I/usr/local/cuda/include -I/home/${USER}/cutlass/include -lcuda -lcudart -o gemm -g -G --expt-relaxed-constexpr gemm.cu