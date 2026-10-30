# CUDA Paged Attention

**ECE 759: High Performance Computing — Fall 2026**

A lightweight CUDA-based paged KV-cache attention engine for studying GPU memory management and kernel performance under realistic LLM serving workloads.

## Overview

Large language models (LLMs) maintain a key-value (KV) cache during inference to avoid recomputing attention over previously processed tokens. As the number of concurrent requests grows, managing this cache efficiently becomes important for GPU performance and memory utilization.

In this project, we implement a simplified paged KV-cache engine using C++ and CUDA. We focus on optimizing attention computation, evaluating the overhead of paged memory access, and studying simple eviction policies under limited GPU memory.

## Project Goals

- Implement a paged KV-cache allocator with fixed-size, 16-token pages.
- Develop CPU, OpenMP, and CUDA attention implementations.
- Optimize paged attention using CUDA memory and parallel reduction techniques.
- Compare contiguous and paged KV-cache performance.
- Evaluate cache utilization and eviction policies using LMSYS-Chat-1M-derived workloads.

## Workloads

We use token-length traces extracted from LMSYS-Chat-1M to simulate realistic LLM requests. Synthetic FP16 key/value tensors are generated on the GPU to benchmark attention without requiring a complete pretrained LLM.

## Technologies

- C++ / CUDA
- OpenMP
- Python (NumPy, Pandas, Matplotlib)
- NVIDIA Nsight Systems / Compute
- CMake

## Evaluation

We evaluate attention latency, GPU memory bandwidth, CPU-to-GPU speedup, paging overhead, and KV-cache utilization across varying request sizes and batch sizes.

## Project Status

Under development.

## Team

ECE 759 Final Project — Fall 2026.
