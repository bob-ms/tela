#include "kernels/flash/flash.h"
#include "models/krea/config.h"
#include "test_gpu_utils.h"

#include <cmath>

using namespace h3;

namespace {

using Config = models::krea::Config;
using Bf16 = __nv_bfloat16;
constexpr int k_dim = Config::head_dim;

void test_prepare() {
  const std::vector<Bf16> input = [] {
    std::vector<Bf16> x(k_dim);
    for (int i = 0; i < k_dim; ++i) x[i] = Bf16(float(i % 13 - 6));
    return x;
  }();
  std::vector<float> qweights(k_dim), kweights(k_dim);
  for (int i = 0; i < k_dim; ++i) {
    qweights[i] = 1.f + float(Bf16(0.0011f * (i - 32)));
    kweights[i] = 1.f - float(Bf16(0.0013f * (i - 70)));
  }
  const std::vector<float2> table(k_dim / 2, {0.f, 1.f});
  test_gpu::DeviceBuf<Bf16> q(input), k(input), v(input);
  const test_gpu::DeviceBuf<float2> rope(table);
  const test_gpu::DeviceBuf<float> qw(qweights), kw(kweights);
  flash::Args args{.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = k_dim, .head_stride = k_dim,
                   .rows = 1, .q_heads = 1, .kv_heads = 1, .head_dim = k_dim};
  args.qk_norm(qw.ptr, kw.ptr, Config::norm_eps);
  args.rope = rope.ptr;
  args.rope_pairs = k_dim / 2;
  args.prepare_only = true;
  args.adjacent_rope = true;
  flash::attend(args, nullptr);

  double ss = 0.;
  for (const auto x : input) ss += float(x) * double(float(x));
  const double inv = 1. / std::sqrt(ss / k_dim + Config::norm_eps);
  const auto got_q = q.download(), got_k = k.download();
  for (int i = 0; i < k_dim; ++i) {
    const int partner = i ^ 1;
    const double x = (i % 2 == 0 ? -1. : 1.) * float(input[partner]);
    const auto want_q = Bf16(float(x * inv * qweights[partner]));
    const auto want_k = Bf16(float(x * inv * kweights[partner]));
    check::require(float(got_q[i]) == float(want_q) && float(got_k[i]) == float(want_k),
                   "Q/K use float RMS weights and rotate adjacent channels");
  }
}

void test_gate() {
  constexpr int rows = 3, q_heads = Config::q_heads, kv_heads = Config::kv_heads;
  constexpr int q_width = q_heads * k_dim, kv_width = kv_heads * k_dim;
  const std::vector<Bf16> zeros(rows * q_width, Bf16(0.f));
  std::vector<Bf16> vals(rows * kv_width), gates(rows * q_width);
  for (int i = 0; i < rows * kv_width; ++i) vals[i] = Bf16(0.25f * ((i % kv_width) / k_dim + 1));
  for (int i = 0; i < rows * q_width; ++i) gates[i] = Bf16(0.5f * (i % 13 - 6));
  test_gpu::DeviceBuf<Bf16> q(zeros), k(std::vector<Bf16>(rows * kv_width, Bf16(0.f)));
  test_gpu::DeviceBuf<Bf16> v(vals), gate(gates), out(rows * q_width);
  flash::Args args{.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = q_width, .head_stride = k_dim,
                   .rows = rows, .q_heads = q_heads, .kv_heads = kv_heads, .head_dim = k_dim,
                   .mask = flash::Mask::full, .out = out.ptr, .kv_row_stride = kv_width, .sigmoid_gate = gate.ptr};
  flash::attend(args, nullptr);
  const auto got = out.download();
  for (int i = 0; i < rows * q_width; ++i) {
    const int kv_head = (i % q_width) / k_dim / (q_heads / kv_heads);
    const auto sigmoid = Bf16(float(1. / (1. + std::exp(-double(float(gates[i]))))));
    const auto want = Bf16(float(vals[kv_head * k_dim]) * float(sigmoid));
    check::require(float(got[i]) == float(want), "the sigmoid gates each GQA output channel");
  }
}

}

int main() {
  const int prepare = test_gpu::run("flash adjacent RoPE and FP32 Q/K norms", test_prepare);
  const int gate = test_gpu::run("flash sigmoid epilogue with Krea GQA", test_gate);
  return prepare | gate;
}
