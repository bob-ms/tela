#include "kernels/flash/flash.h"
#include "models/common/graph.h"
#include "models/krea/config.h"
#include "test_gpu_utils.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>

using namespace tela;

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

using flash::TokenKind;
using flash::TokenRoute;

constexpr TokenRoute k_tokens[] = {
    {0, 0, TokenKind::text}, {3, 1, TokenKind::text}, {2, 2, TokenKind::text}, {0, 0, TokenKind::ref},
    {3, 1, TokenKind::target}, {2, 2, TokenKind::target}, {0, 0, TokenKind::target}, {3, 0, TokenKind::target},
};

std::vector<double> dense_routes(const std::vector<int>& types, const std::vector<Bf16>& k,
                                 const std::vector<Bf16>& v, const std::vector<float>& bias) {
  constexpr std::string_view visible[] = {
      "10010011", "11011011", "10110111", "11111111", "11011111", "10111111", "10011111", "10011111",
  };
  // Types 1 and 4 share both memberships but get one bias; type 5 is still blocked from 1.
  constexpr std::string_view attracted[] = {
      "00000000", "00001001", "00001101", "00000000", "01100000", "00100000", "00000000", "01100000",
  };
  const int rows = int(types.size());
  const double scale = 1. / std::sqrt(double(k_dim));
  const double alpha = float(Bf16(float(std::sqrt(2.5 / scale))));
  const double pair_bias = alpha * alpha * scale;
  std::vector<double> mask(std::size_t(rows) * rows);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < rows; ++j) {
      const bool allow = visible[types[i]][types[j]] == '1';
      const double attraction = attracted[types[i]][types[j]] == '1' ? pair_bias : 0.;
      mask[std::size_t(i) * rows + j] = allow ? attraction : -std::numeric_limits<double>::infinity();
    }
  }
  std::vector<double> out(types.size() * k_dim);
  for (int i = 0; i < rows; ++i) {
    double sum = 0.;
    for (int j = 0; j < rows; ++j) {
      const double logit = float(k[j * k_dim]) * scale + mask[std::size_t(i) * rows + j] + (i == 3 ? bias[j] : 0.);
      const double p = std::exp(logit);
      sum += p;
      out[i * k_dim + j] = p * float(v[j * k_dim + j]);
    }
    for (int c = 0; c < rows; ++c) out[i * k_dim + c] /= sum;
  }
  return out;
}

void check_routes(const std::vector<Bf16>& got, const std::vector<int>& types, const std::vector<Bf16>& k,
                  const std::vector<Bf16>& v, const std::vector<float>& bias) {
  auto want = dense_routes(types, k, v, bias);
  for (double& x : want) x *= 0.5;
  const auto err = test_gpu::compare_parity(got.data(), want.data(), want.size(), true);
  std::printf("routed dense oracle: rel_l2=%.6g max_abs=%.6g\n", err.rel_l2, err.max_abs);
  check::require(err.rel_l2 < 4e-3, "blocking, overlap attraction and ranged key bias before softmax");
}

void test_routing_graph() {
  constexpr int rows = 67;
  std::vector<int> types(rows);
  std::vector<TokenRoute> route(rows);
  std::vector<Bf16> q(rows * k_dim), k(rows * k_dim), v(rows * k_dim);
  std::vector<float> bias(rows);
  for (int r = 0; r < rows; ++r) {
    types[r] = r % std::size(k_tokens);
    route[r] = k_tokens[types[r]];
    q[r * k_dim] = Bf16(1.f);
    k[r * k_dim] = Bf16(route[r].owner == 0 ? 0.f : 32.f);
    v[r * k_dim + r] = Bf16(1.f);
    bias[r] = float(r % 5 - 2);
  }
  test_gpu::DeviceBuf<Bf16> dq(q), dk(k), dv(v), out(q.size()), gate(q.size());
  gate.zero();
  const test_gpu::DeviceBuf<float> db(bias);
  test_gpu::DeviceBuf<TokenRoute> tokens(route);
  auto stream = gpu::Stream::create();
  auto args = flash::Args{.q = dq.ptr, .k = dk.ptr, .v = dv.ptr, .row_stride = k_dim, .head_stride = k_dim,
                          .rows = rows, .q_heads = 1, .kv_heads = 1, .head_dim = k_dim, .mask = flash::Mask::full,
                          .out = out.ptr, .sigmoid_gate = gate.ptr, .routing = {tokens.ptr, tokens.ptr}};
  args.logit_bias(db.ptr, 3, 4);
  flash::attend(args, stream);
  const auto before = out.download(stream);
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  model::detail::CaptureGuard capture(stream);
  flash::attend(args, stream);
  model::detail::GraphHandle graph;
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph.graph));
  capture.disarm();
  model::detail::GraphExecHandle exec;
  CUDA_CHECK(cudaGraphInstantiate(&exec.exec, graph.graph, 0));
  std::swap(types[4], types[65]);
  std::swap(route[4], route[65]);
  tokens.upload(route, stream);
  CUDA_CHECK(cudaGraphLaunch(exec.exec, stream));
  const auto after = out.download(stream);
  check_routes(after, types, k, v, bias);
  std::swap(types[4], types[65]);
  check_routes(before, types, k, v, bias);
  check::require(test_gpu::count_diffs(before, after) > 0, "changed descriptors must affect the captured kernel");
}

void test_empty_routes() {
  constexpr int rows = 2, kv_rows = 65;
  test_gpu::DeviceBuf<Bf16> q(rows * k_dim), k(kv_rows * k_dim), v(kv_rows * k_dim), out(rows * k_dim);
  q.zero();
  k.zero();
  auto vals = std::vector<Bf16>(kv_rows * k_dim, Bf16(64.f));
  std::fill_n(vals.end() - k_dim, k_dim, Bf16(0.75f));
  v.upload(vals);
  const test_gpu::DeviceBuf<TokenRoute> queries(std::vector<TokenRoute>{k_tokens[1], k_tokens[2]});
  auto key_routes = std::vector<TokenRoute>(kv_rows, {0, 3, TokenKind::text});
  key_routes.back() = k_tokens[2];
  const test_gpu::DeviceBuf<TokenRoute> keys(key_routes);
  const flash::Args a{.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = k_dim, .head_stride = k_dim,
                      .rows = rows, .q_heads = 1, .kv_heads = 1, .head_dim = k_dim, .mask = flash::Mask::full,
                      .out = out.ptr, .kv_rows = kv_rows, .routing = {queries.ptr, keys.ptr}};
  flash::attend(a, 0);
  const auto got = out.download();
  for (int c = 0; c < k_dim; ++c) {
    check::require(float(got[c]) == 0.f, "fully masked row returns zero");
    check::require(float(got[k_dim + c]) == 0.75f, "empty first tile does not affect a later visible key");
  }
}

void test_bf16_bias() {
  const test_gpu::DeviceBuf<Bf16> q(std::vector<Bf16>(k_dim, Bf16(0.f)));
  const test_gpu::DeviceBuf<Bf16> k(std::vector<Bf16>(2 * k_dim, Bf16(0.f)));
  std::vector<Bf16> vals(2 * k_dim, Bf16(0.f));
  vals[0] = Bf16(1.f);
  vals[k_dim + 1] = Bf16(1.f);
  const test_gpu::DeviceBuf<Bf16> v(vals), out(k_dim);
  const test_gpu::DeviceBuf<TokenRoute> queries(std::vector<TokenRoute>{k_tokens[4]});
  const test_gpu::DeviceBuf<TokenRoute> keys(std::vector<TokenRoute>{k_tokens[3], k_tokens[1]});
  flash::attend({.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = k_dim, .head_stride = k_dim,
                 .rows = 1, .q_heads = 1, .kv_heads = 1, .head_dim = k_dim, .mask = flash::Mask::full,
                 .out = out.ptr, .kv_rows = 2, .routing = {queries.ptr, keys.ptr}}, 0);
  const auto got = out.download();
  const double scale = 1. / std::sqrt(double(k_dim));
  const double alpha = float(Bf16(float(std::sqrt(2.5 / scale))));
  const double p = std::exp(-alpha * alpha * scale);
  check::require(got[0] == Bf16(float(float(Bf16(float(p))) / (1. + p))) && got[1] == Bf16(float(1. / (1. + p))),
                 "the pair bias uses BF16-rounded appended channels, not 2.5");
}

void time_unmasked() {
  constexpr int rows = 19509, q_heads = Config::q_heads, kv_heads = Config::kv_heads;
  constexpr int q_width = q_heads * k_dim, kv_width = kv_heads * k_dim;
  test_gpu::DeviceBuf<Bf16> q(std::size_t(rows) * q_width), k(std::size_t(rows) * kv_width), v(k.count);
  test_gpu::DeviceBuf<Bf16> gate(q.count), out(q.count);
  q.zero();
  k.zero();
  v.zero();
  gate.zero();
  const flash::Args args{.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = q_width, .head_stride = k_dim,
                          .rows = rows, .q_heads = q_heads, .kv_heads = kv_heads, .head_dim = k_dim,
                          .mask = flash::Mask::full, .out = out.ptr, .kv_row_stride = kv_width, .sigmoid_gate = gate.ptr};
  std::printf("unmasked Krea Flash (%d rows, %d/%d heads): %.5f ms\n", rows, q_heads, kv_heads,
              test_gpu::bench_ms([&] { flash::attend(args, 0); }, 5, 30));
}

}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--bench") return test_gpu::run("unmasked Flash timing", time_unmasked);
  const int prepare = test_gpu::run("flash adjacent RoPE and FP32 Q/K norms", test_prepare);
  const int gate = test_gpu::run("flash sigmoid epilogue with Krea GQA", test_gate);
  const int routed = test_gpu::run("routed Flash dense oracle and graph replay", test_routing_graph);
  const int empty = test_gpu::run("fully masked Flash tiles and rows", test_empty_routes);
  const int rounded = test_gpu::run("BF16-rounded Flash pair bias", test_bf16_bias);
  return prepare | gate | routed | empty | rounded;
}
