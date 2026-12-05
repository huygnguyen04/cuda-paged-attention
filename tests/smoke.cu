// Minimal toolchain check: FP16 loads on the device, F16C and OpenMP on the host.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <omp.h>

#include <cstdio>
#include <vector>

__global__ void sum_half(const __half* x, int n, float* out) {
  float s = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    s += __half2float(x[i]);
  atomicAdd(out, s);
}

#define CHECK(call)                                                        \
  do {                                                                     \
    cudaError_t e = (call);                                                \
    if (e != cudaSuccess) {                                                \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
      return 1;                                                            \
    }                                                                      \
  } while (0)

int main() {
  const int n = 1 << 20;
  std::vector<unsigned short> h(n);
  for (int i = 0; i < n; ++i) 
    h[i] = (unsigned short)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(float(i % 8) / 8.0f), 0));
  const float want = float(n / 8) * (28.0f / 8.0f);

  __half* d = nullptr;
  float *out = nullptr, got = 0.0f;
  CHECK(cudaMalloc(&d, n * sizeof(__half)));
  CHECK(cudaMalloc(&out, sizeof(float)));
  CHECK(cudaMemset(out, 0, sizeof(float)));
  CHECK(cudaMemcpy(d, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
  sum_half<<<64, 256>>>(d, n, out);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(&got, out, sizeof(float), cudaMemcpyDeviceToHost));

  int threads = 0;
#pragma omp parallel
#pragma omp single
  threads = omp_get_num_threads();

  std::printf("smoke: want %.1f got %.1f, omp threads %d\n", want, got, threads);
  return got == want ? 0 : 1;
}
