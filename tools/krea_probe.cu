// Krea 2 stage-0 probe (docs/plans/2026-12-09-krea2-native.md): what a 16 GB card gives a Krea DiT.
//
// Measures, in one process: free VRAM after the CUDA context, pinned host-to-device bandwidth for one DiT
// block (the streaming unit), cuBLASLt INT8 GEMM time for one block's eight linears at each production token
// count (cold first call and warm), the same block with the next block's upload running beside it, and an FP8
// GEMM ceiling for the attention estimate. Prints one JSON object. tools/krea_budget.py turns it into the plan.
//
//   nvcc -O2 -std=c++20 -arch=sm_89 tools/krea_probe.cu -lcublasLt -o krea_probe && ./krea_probe --device 0

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr int k_dim = 6144, k_kv = 1536, k_ffn = 16384;
constexpr std::size_t k_workspace = 64 * k_mib;
constexpr int k_warm_runs = 5;

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cublas " + std::to_string(status));
}

struct Linear {
  int out, in;
};

// One Krea block: wq, wo and the output gate are 6144x6144, wk and wv 1536x6144, the SwiGLU gate and up
// 16384x6144, down 6144x16384 (rows x columns of the stored weight).
constexpr std::array<Linear, 8> k_block{{{k_dim, k_dim}, {k_kv, k_dim}, {k_kv, k_dim}, {k_dim, k_dim},
                                          {k_dim, k_dim}, {k_ffn, k_dim}, {k_ffn, k_dim}, {k_dim, k_ffn}}};

std::size_t block_weight_bytes() {
  std::size_t bytes = 0;
  for (const Linear& l : k_block) bytes += static_cast<std::size_t>(l.out) * l.in;
  return bytes;
}

class Gemm {
 public:
  Gemm(cublasLtHandle_t lt, cudaDataType_t ab, cudaDataType_t c, cublasComputeType_t compute, cudaDataType_t scale,
       int m, int n, int k)
      : lt_(lt) {
    check(cublasLtMatmulDescCreate(&desc_, compute, scale), "desc");
    const cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)), "transa");
    check(cublasLtMatmulDescSetAttribute(desc_, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)), "transb");
    check(cublasLtMatrixLayoutCreate(&a_, ab, k, m, k), "a");
    check(cublasLtMatrixLayoutCreate(&b_, ab, k, n, k), "b");
    check(cublasLtMatrixLayoutCreate(&c_, c, m, n, m), "c");
    cublasLtMatmulPreference_t pref = nullptr;
    check(cublasLtMatmulPreferenceCreate(&pref), "pref");
    check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &k_workspace,
                                               sizeof(k_workspace)),
          "pref workspace");
    int found = 0;
    check(cublasLtMatmulAlgoGetHeuristic(lt_, desc_, a_, b_, c_, c_, pref, 1, &heuristic_, &found), "heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (found == 0) throw std::runtime_error("no cuBLASLt algorithm for " + std::to_string(m) + "x" +
                                             std::to_string(n) + "x" + std::to_string(k));
  }
  ~Gemm() {
    cublasLtMatrixLayoutDestroy(c_);
    cublasLtMatrixLayoutDestroy(b_);
    cublasLtMatrixLayoutDestroy(a_);
    cublasLtMatmulDescDestroy(desc_);
  }
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;

  void run(const void* alpha, const void* beta, const void* a, const void* b, void* c, void* workspace,
           cudaStream_t stream) const {
    check(cublasLtMatmul(lt_, desc_, alpha, a, a_, b, b_, beta, c, c_, c, c_, &heuristic_.algo, workspace,
                         k_workspace, stream),
          "matmul");
  }

 private:
  cublasLtHandle_t lt_;
  cublasLtMatmulDesc_t desc_ = nullptr;
  cublasLtMatrixLayout_t a_ = nullptr, b_ = nullptr, c_ = nullptr;
  cublasLtMatmulHeuristicResult_t heuristic_{};
};

struct Timer {
  cudaEvent_t start{}, stop{};
  Timer() {
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
  }
  ~Timer() {
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
  }
  float ms() const {
    float value = 0;
    check(cudaEventSynchronize(stop), "sync");
    check(cudaEventElapsedTime(&value, start, stop), "elapsed");
    return value;
  }
};

struct Device {
  void* weights = nullptr;  // one block of int8 weights, the streaming unit
  void* stream_slot = nullptr;
  void* activations = nullptr;
  void* output = nullptr;
  void* workspace = nullptr;
};

// One block's eight INT8 linears planned for `tokens` rows.
class Block {
 public:
  Block(cublasLtHandle_t lt, int tokens) {
    for (const Linear& l : k_block)
      gemms_.push_back(std::make_unique<Gemm>(lt, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I, l.out,
                                              tokens, l.in));
  }
  void run(const Device& dev, cudaStream_t stream) const {
    const std::int32_t alpha = 1, beta = 0;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < k_block.size(); ++i) {
      gemms_[i]->run(&alpha, &beta, static_cast<char*>(dev.weights) + offset, dev.activations, dev.output,
                     dev.workspace, stream);
      offset += static_cast<std::size_t>(k_block[i].out) * k_block[i].in;
    }
  }

 private:
  std::vector<std::unique_ptr<Gemm>> gemms_;
};

struct BlockTimes {
  double cold_ms, warm_ms, overlapped_wall_ms;
};

// Cold: planning plus the first pass, host wall clock. Warm: mean of k_warm_runs passes. Overlapped: one pass
// with the next block's upload running on the copy stream, wall time until both finish.
BlockTimes time_block(cublasLtHandle_t lt, const Device& dev, const void* host, std::size_t block_bytes, int tokens,
                      cudaStream_t compute, cudaStream_t copy) {
  const auto begin = std::chrono::steady_clock::now();
  const Block block(lt, tokens);
  block.run(dev, compute);
  check(cudaStreamSynchronize(compute), "sync");
  const double cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();

  Timer warm;
  check(cudaEventRecord(warm.start, compute), "record");
  for (int r = 0; r < k_warm_runs; ++r) block.run(dev, compute);
  check(cudaEventRecord(warm.stop, compute), "record");
  const double warm_ms = warm.ms() / k_warm_runs;

  Timer wall;
  cudaEvent_t copied{};
  check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming), "event");
  check(cudaEventRecord(wall.start, compute), "record");
  check(cudaStreamWaitEvent(copy, wall.start), "wait");
  check(cudaMemcpyAsync(dev.stream_slot, host, block_bytes, cudaMemcpyHostToDevice, copy), "upload");
  check(cudaEventRecord(copied, copy), "record");
  block.run(dev, compute);
  check(cudaStreamWaitEvent(compute, copied), "wait");
  check(cudaEventRecord(wall.stop, compute), "record");
  const double wall_ms = wall.ms();
  cudaEventDestroy(copied);
  return {cold, warm_ms, wall_ms};
}

float upload_ms(void* dst, const void* src, std::size_t bytes, cudaStream_t stream) {
  Timer timer;
  check(cudaEventRecord(timer.start, stream), "record");
  check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), "upload");
  check(cudaEventRecord(timer.stop, stream), "record");
  return timer.ms();
}

double fp8_tops(cublasLtHandle_t lt, const Device& dev, cudaStream_t stream) {
  constexpr int n = 8192;
  const float alpha = 1, beta = 0;
  Gemm gemm(lt, CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, n, n, n);
  gemm.run(&alpha, &beta, dev.weights, dev.activations, dev.output, dev.workspace, stream);
  Timer timer;
  check(cudaEventRecord(timer.start, stream), "record");
  for (int r = 0; r < k_warm_runs; ++r)
    gemm.run(&alpha, &beta, dev.weights, dev.activations, dev.output, dev.workspace, stream);
  check(cudaEventRecord(timer.stop, stream), "record");
  const double seconds = timer.ms() / 1e3 / k_warm_runs;
  return 2.0 * n * n * static_cast<double>(n) / seconds / 1e12;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  std::vector<int> tokens{8156, 17522, 19509, 25104};
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "usage: %s [--device N]\n", argv[0]);
      return 2;
    }
  }
  try {
    check(cudaSetDevice(device), "set device");
    check(cudaFree(nullptr), "context");
    std::size_t free_after_context = 0, total = 0;
    check(cudaMemGetInfo(&free_after_context, &total), "mem info");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "properties");

    const std::size_t block = block_weight_bytes();
    const int max_tokens = 25104;
    Device dev;
    check(cudaMalloc(&dev.weights, block), "weights");
    check(cudaMalloc(&dev.stream_slot, block), "stream slot");
    check(cudaMalloc(&dev.activations, static_cast<std::size_t>(max_tokens) * k_ffn), "activations");
    check(cudaMalloc(&dev.output, static_cast<std::size_t>(max_tokens) * k_ffn * 4), "output");
    check(cudaMalloc(&dev.workspace, k_workspace), "workspace");
    check(cudaMemset(dev.weights, 1, block), "init");
    check(cudaMemset(dev.activations, 1, static_cast<std::size_t>(max_tokens) * k_ffn), "init");
    void* host = nullptr;
    check(cudaHostAlloc(&host, block, cudaHostAllocDefault), "pinned host");
    std::memset(host, 1, block);

    cudaStream_t compute{}, copy{};
    check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking), "stream");
    check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "stream");
    cublasLtHandle_t lt = nullptr;
    check(cublasLtCreate(&lt), "cublasLt");

    upload_ms(dev.stream_slot, host, block, copy);
    float upload = 0;
    for (int r = 0; r < k_warm_runs; ++r) upload += upload_ms(dev.stream_slot, host, block, copy);
    upload /= k_warm_runs;

    std::printf("{\n  \"device\": \"%s\", \"sm\": %d%d, \"total_mib\": %zu, \"free_after_context_mib\": %zu,\n",
                prop.name, prop.major, prop.minor, total / k_mib, free_after_context / k_mib);
    std::printf("  \"block_bytes\": %zu, \"block_upload_ms\": %.2f, \"upload_gb_s\": %.2f,\n", block, upload,
                static_cast<double>(block) / (upload / 1e3) / 1e9);
    std::printf("  \"fp8_dense_tops_8192\": %.1f,\n  \"blocks\": [\n", fp8_tops(lt, dev, compute));
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const int t = tokens[i];
      const BlockTimes times = time_block(lt, dev, host, block, t, compute, copy);
      const double ops = 2.0 * t * static_cast<double>(block);
      std::printf("    {\"tokens\": %d, \"linears_cold_ms\": %.2f, \"linears_warm_ms\": %.2f, \"int8_tops\": %.1f, "
                  "\"with_upload_wall_ms\": %.2f}%s\n",
                  t, times.cold_ms, times.warm_ms, ops / (times.warm_ms / 1e3) / 1e12, times.overlapped_wall_ms,
                  i + 1 < tokens.size() ? "," : "");
    }
    std::printf("  ]\n}\n");

    cublasLtDestroy(lt);
    cudaStreamDestroy(copy);
    cudaStreamDestroy(compute);
    cudaFreeHost(host);
    cudaFree(dev.workspace);
    cudaFree(dev.output);
    cudaFree(dev.activations);
    cudaFree(dev.stream_slot);
    cudaFree(dev.weights);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "krea_probe: %s\n", e.what());
    return 1;
  }
  return 0;
}
