// Controlled comparison driver: runs several FP16 GEMM implementations in one
// process, in alternating rounds, on the same data and the same GPU.
//
// Every implementation is linked under a different symbol (see the impl_*.cu
// wrappers), and the 128-point FP32 reference check below is copied verbatim
// from ../FP16_GEMM_TensorCore_test.cuh so that "PASS" means exactly the same
// thing as in the per-version benchmarks.
//
// usage: compare [M N K [warmup iters rounds [csv]]]
//        BENCH_EXTRA_SHAPE="20480 2048 8192" adds a second shape that is
//        benchmarked in the same process right after the first one.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t fp16_gemm_v8(const half*, const half*, half*, int, int,
                                    int, cudaStream_t);
extern "C" cudaError_t fp16_gemm_v6(const half*, const half*, half*, int, int,
                                    int, cudaStream_t);
extern "C" cudaError_t fp16_gemm_v9(const half*, const half*, half*, int, int,
                                    int, cudaStream_t);
extern "C" cudaError_t fp16_gemm_v9_wide(const half*, const half*, half*, int,
                                         int, int, cudaStream_t);
extern "C" cudaError_t fp16_gemm_cutlass_best(const half*, const half*, half*,
                                              int, int, int, cudaStream_t);
extern "C" cudaError_t fp16_gemm_cutlass_default(const half*, const half*,
                                                 half*, int, int, int,
                                                 cudaStream_t);
extern "C" cudaError_t fp16_gemm_cublas(const half*, const half*, half*, int,
                                        int, int, cudaStream_t);

namespace {

using GemmFn = cudaError_t (*)(const half*, const half*, half*, int, int, int,
                               cudaStream_t);

struct Implementation {
  std::string name;
  GemmFn function;
  bool supported = true;
  std::vector<double> times;
  std::vector<double> tflops;
  int validation_failures = 0;
  std::string validation_note = "PASS";
};

bool validate(const std::vector<half>& a, const std::vector<half>& b,
              const std::vector<half>& c, int m, int n, int k) {
  constexpr int kSamples = 128;
  std::mt19937 rng(20260726);
  std::uniform_int_distribution<int> rows(0, m - 1);
  std::uniform_int_distribution<int> columns(0, n - 1);
  float max_error = 0.0f;

  for (int sample = 0; sample < kSamples; ++sample) {
    const int row = sample < 4 ? ((sample == 1 || sample == 3) ? m - 1 : 0)
                               : rows(rng);
    const int column = sample < 4 ? ((sample == 1 || sample == 2) ? n - 1 : 0)
                                  : columns(rng);
    float reference = 0.0f;
    float product_sum = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
      const float product =
          __half2float(a[static_cast<size_t>(row) * k + inner]) *
          __half2float(b[static_cast<size_t>(inner) * n + column]);
      reference += product;
      product_sum += std::abs(product);
    }
    const float actual = __half2float(c[static_cast<size_t>(row) * n + column]);
    const float error = std::abs(actual - reference);
    max_error = std::max(max_error, error);
    if (!std::isfinite(actual) || error > 0.02f + 0.015f * product_sum) {
      std::cerr << "Mismatch at (" << row << ", " << column << ") GPU="
                << actual << " reference=" << reference << '\n';
      return false;
    }
  }
  std::cout << "    validation: PASS (" << kSamples << " samples, max abs "
            << "error " << max_error << ")\n";
  return true;
}

std::vector<int> parse_int_list(const char* text, const char* what) {
  std::istringstream stream(text);
  std::vector<int> values;
  int value = 0;
  while (stream >> value) values.push_back(value);
  if (values.size() != 3 || values[0] <= 0 || values[1] <= 0 || values[2] <= 0) {
    throw std::invalid_argument(std::string("bad ") + what + ": " + text);
  }
  return values;
}

void run_shape(int m, int n, int k, int warmup, int iterations, int rounds,
               FILE* csv, const char* csv_path) {
  const size_t a_count = static_cast<size_t>(m) * k;
  const size_t b_count = static_cast<size_t>(k) * n;
  const size_t c_count = static_cast<size_t>(m) * n;
  std::vector<half> host_a(a_count), host_b(b_count), host_c(c_count);
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> values(-0.25f, 0.25f);
  for (half& value : host_a) value = __float2half(values(rng));
  for (half& value : host_b) value = __float2half(values(rng));

  half *device_a = nullptr, *device_b = nullptr, *device_c = nullptr;
  if (cudaMalloc(&device_a, a_count * sizeof(half)) != cudaSuccess ||
      cudaMalloc(&device_b, b_count * sizeof(half)) != cudaSuccess ||
      cudaMalloc(&device_c, c_count * sizeof(half)) != cudaSuccess) {
    std::cerr << "allocation failed for " << m << "x" << n << "x" << k << '\n';
    return;
  }
  cudaMemcpy(device_a, host_a.data(), a_count * sizeof(half),
             cudaMemcpyHostToDevice);
  cudaMemcpy(device_b, host_b.data(), b_count * sizeof(half),
             cudaMemcpyHostToDevice);
  cudaMemset(device_c, 0, c_count * sizeof(half));

  std::vector<Implementation> implementations = {
      {"v8 192x192", fp16_gemm_v8},
      {"v9 192x192", fp16_gemm_v9},
      {"v9wide 128x256", fp16_gemm_v9_wide},
      {"v6 128x192", fp16_gemm_v6},
      {"cutlass_best 128x256", fp16_gemm_cutlass_best},
      {"cutlass_default 256x128", fp16_gemm_cutlass_default},
      {"cublas", fp16_gemm_cublas},
  };

  std::cout << "\n=== Shape " << m << " x " << n << " x " << k << " ===\n";

  for (int round = 1; round <= rounds; ++round) {
    std::cout << "Round " << round << "\n";
    // Reverse the execution order on even rounds so that no implementation is
    // systematically the first (coldest clock) or the last one.
    std::vector<int> order;
    for (size_t index = 0; index < implementations.size(); ++index) {
      order.push_back(static_cast<int>(index));
    }
    if (round % 2 == 0) std::reverse(order.begin(), order.end());

    for (size_t slot = 0; slot < order.size(); ++slot) {
      Implementation& impl = implementations[order[slot]];
      cudaGetLastError();
      const cudaError_t first =
          impl.function(device_a, device_b, device_c, m, n, k, nullptr);
      if (first == cudaErrorInvalidValue) {
        if (impl.supported) {
          std::cout << "  " << impl.name << ": UNSUPPORTED for this shape\n";
          if (csv != nullptr) {
            std::fprintf(csv, "%d,%d,%d,%d,%zu,%s,NA,NA,UNSUPPORTED\n", m, n, k,
                         round, slot, impl.name.c_str());
          }
        }
        impl.supported = false;
        continue;
      }
      if (first != cudaSuccess) {
        std::cout << "  " << impl.name << ": LAUNCH FAILED ("
                  << cudaGetErrorString(first) << ")\n";
        if (csv != nullptr) {
          std::fprintf(csv, "%d,%d,%d,%d,%zu,%s,NA,NA,LAUNCH_FAILED\n", m, n, k,
                       round, slot, impl.name.c_str());
        }
        impl.supported = false;
        continue;
      }

      for (int i = 1; i < warmup; ++i) {
        impl.function(device_a, device_b, device_c, m, n, k, nullptr);
      }
      const cudaError_t sync = cudaDeviceSynchronize();
      if (sync != cudaSuccess) {
        std::cout << "  " << impl.name << ": RUNTIME FAILED ("
                  << cudaGetErrorString(sync) << ")\n";
        if (csv != nullptr) {
          std::fprintf(csv, "%d,%d,%d,%d,%zu,%s,NA,NA,RUNTIME_FAILED\n", m, n,
                       k, round, slot, impl.name.c_str());
        }
        impl.supported = false;
        continue;
      }

      cudaMemcpy(host_c.data(), device_c, c_count * sizeof(half),
                 cudaMemcpyDeviceToHost);
      const bool correct = validate(host_a, host_b, host_c, m, n, k);
      if (!correct) ++impl.validation_failures;

      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      cudaEventRecord(start);
      for (int i = 0; i < iterations; ++i) {
        impl.function(device_a, device_b, device_c, m, n, k, nullptr);
      }
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);
      float total_ms = 0.0f;
      cudaEventElapsedTime(&total_ms, start, stop);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);

      const double milliseconds = total_ms / iterations;
      const double achieved = 2.0 * m * n * k / (milliseconds * 1.0e9);
      impl.times.push_back(milliseconds);
      impl.tflops.push_back(achieved);
      std::cout << "  " << impl.name << ": " << std::fixed
                << std::setprecision(3) << milliseconds << " ms, "
                << std::setprecision(2) << achieved << " TFLOPS"
                << (correct ? " [PASS]" : " [VALIDATION FAIL]") << "\n";
      if (csv != nullptr) {
        std::fprintf(csv, "%d,%d,%d,%d,%zu,%s,%.3f,%.3f,%s\n", m, n, k, round,
                     slot, impl.name.c_str(), milliseconds, achieved,
                     correct ? "PASS" : "FAIL");
      }
    }
  }

  std::cout << "\nSummary for " << m << "x" << n << "x" << k << " (" << rounds
            << " rounds, warmup " << warmup << ", iters " << iterations
            << ")\n"
            << std::left << std::setw(28) << "implementation" << std::right
            << std::setw(10) << "mean TF" << std::setw(10) << "max TF"
            << std::setw(10) << "min TF" << std::setw(12) << "mean ms"
            << std::setw(12) << "min ms" << '\n';
  for (const Implementation& impl : implementations) {
    if (impl.times.empty()) {
      std::cout << std::left << std::setw(28) << impl.name << std::right
                << "   unsupported\n";
      continue;
    }
    const double mean_tflops =
        std::accumulate(impl.tflops.begin(), impl.tflops.end(), 0.0) /
        impl.tflops.size();
    const double mean_ms =
        std::accumulate(impl.times.begin(), impl.times.end(), 0.0) /
        impl.times.size();
    std::cout << std::left << std::setw(28) << impl.name << std::right
              << std::fixed << std::setprecision(2) << std::setw(10)
              << mean_tflops << std::setw(10)
              << *std::max_element(impl.tflops.begin(), impl.tflops.end())
              << std::setw(10)
              << *std::min_element(impl.tflops.begin(), impl.tflops.end())
              << std::setw(12) << mean_ms << std::setw(12)
              << *std::min_element(impl.times.begin(), impl.times.end());
    if (impl.validation_failures > 0) {
      std::cout << "  validation failures: " << impl.validation_failures;
    }
    std::cout << '\n';
  }
  (void)csv_path;

  cudaFree(device_a);
  cudaFree(device_b);
  cudaFree(device_c);
}

}  // namespace

int main(int argc, char** argv) {
  int m = 8064, n = 10752, k = 8192;
  int warmup = 5, iterations = 20, rounds = 3;
  const char* csv_path = "comparison.csv";
  try {
    if (argc != 1 && argc != 4 && argc != 7 && argc != 8) {
      throw std::invalid_argument(
          "usage: program [M N K [warmup iters rounds [csv_path]]]");
    }
    if (argc >= 4) {
      m = std::stoi(argv[1]);
      n = std::stoi(argv[2]);
      k = std::stoi(argv[3]);
    }
    if (argc >= 7) {
      warmup = std::stoi(argv[4]);
      iterations = std::stoi(argv[5]);
      rounds = std::stoi(argv[6]);
    }
    if (argc == 8) csv_path = argv[7];
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }

  std::vector<std::vector<int>> shapes;
  shapes.push_back({m, n, k});
  if (const char* extra = getenv("BENCH_EXTRA_SHAPE")) {
    shapes.push_back(parse_int_list(extra, "BENCH_EXTRA_SHAPE"));
  }

  int device = 0;
  cudaDeviceProp properties{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
    std::cerr << "cannot query device\n";
    return EXIT_FAILURE;
  }

  std::cout << "GPU: " << properties.name << " (SM " << properties.major
            << '.' << properties.minor << ", " << properties.multiProcessorCount
            << " SMs)\n"
            << "Protocol: " << rounds
            << " alternating rounds per shape, warmup " << warmup << ", iters "
            << iterations << ", order reversed on even rounds\n";

  FILE* csv = std::fopen(csv_path, "w");
  if (csv != nullptr) {
    std::fprintf(csv,
                 "shape_m,shape_n,shape_k,round,order,impl,time_ms,tflops,"
                 "validation\n");
  }

  for (const std::vector<int>& shape : shapes) {
    run_shape(shape[0], shape[1], shape[2], warmup, iterations, rounds, csv,
              csv_path);
  }

  if (csv != nullptr) std::fclose(csv);
  std::cout << "\nCSV written to " << csv_path << '\n';
  return 0;
}
