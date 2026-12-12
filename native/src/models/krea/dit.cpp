#include "models/krea/dit.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/common/vram.h"
#include "models/krea/adapters.h"
#include "models/krea/config.h"
#include "models/krea/kernels/dit.h"
#include "models/krea/quantization.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace tela::models::krea {
namespace {

using Bf16 = __nv_bfloat16;
using Act = nn::Tensor<Bf16>;
using Input = nn::Tensor<const Bf16>;
using Rms = nn::RmsNorm<Bf16, float>;
using Format = linear::Format;
constexpr int k_block_mods = 6;
constexpr int k_chunk_rows = Config::forward_chunk_rows;
constexpr int k_ring_slots = 2;

struct Parameter {
  std::size_t offset = 0;
  template <class T>
  const T* get(const std::byte* base) const { return base ? reinterpret_cast<const T*>(base + offset) : nullptr; }
};

struct Bindings {
  const std::byte* base;
  adapters::View loras;
};

struct Matrix {
  Parameter codes, scale, bias;
  std::size_t slot;
  int rows, cols;
  Format format;
  bool has_bias;

  linear::Weight weight(const std::byte* base) const {
    return {.codes = const_cast<std::byte*>(codes.get<std::byte>(base)),
            .scale = format == Format::int8 ? const_cast<float*>(scale.get<float>(base)) : nullptr,
            .bias = has_bias ? bias.get<Bf16>(base) : nullptr, .rows = rows, .cols = cols};
  }

  nn::Linear bind(Bindings bindings, int row_begin = 0) const {
    auto w = weight(bindings.base);
    w.codes = const_cast<void*>(bindings.loras.codes(slot, w.codes));
    return {.w = w, .format = format,
            .branch = format == Format::int8 ? bindings.loras.branch(slot, row_begin) : std::span<const lora::Factors>{}};
  }
};

struct Source {
  Parameter dst;
  ByteSource file;
  std::vector<float> normalized;

  ByteSource bytes() const {
    if (normalized.empty()) return file;
    return {reinterpret_cast<const std::byte*>(normalized.data()), normalized.size() * sizeof(float), nullptr, 0};
  }
};

struct Pack {
  const Safetensors* file;
  std::string prefix;
  std::vector<lora::Linear>& linears;
  Bump layout = Bump::measure();
  std::vector<Source> sources{};
  std::vector<Matrix> shadow_targets{};

  Parameter tensor(std::string_view suffix, Dtype dtype, std::initializer_list<std::int64_t> shape) {
    if (!file) return {};
    const auto& view = expect_tensor(*file, prefix + std::string(suffix), dtype, shape);
    layout.alloc<std::byte>(view.bytes);
    const Parameter dst{layout.offset - view.bytes};
    sources.push_back({dst, file->slice(view), {}});
    return dst;
  }

  Parameter norm(std::string_view suffix, int cols) {
    if (!file) return {};
    const auto name = prefix + std::string(suffix);
    expect_tensor(*file, name, Dtype::bf16, {cols});
    auto values = read_as<float>(*file, name);
    for (auto& v : values) v += 1.f;
    const auto bytes = values.size() * sizeof(float);
    layout.alloc<std::byte>(bytes);
    const Parameter dst{layout.offset - bytes};
    sources.push_back({dst, {}, std::move(values)});
    return dst;
  }

  Matrix linear(const std::string& name, int rows, int cols, Format format, bool bias = false) {
    const bool int8 = format == Format::int8;
    const auto slot = linears.size();
    linears.push_back({name, rows, cols, 0, int8 ? lora::BranchKind::kernel : lora::BranchKind::shadow_fold, bias});
    Matrix matrix{tensor(name + ".weight", int8 ? Dtype::i8 : Dtype::bf16, {rows, cols}),
                  int8 ? tensor(name + ".weight_scale", Dtype::f32, {rows, 1}) : Parameter{},
                  bias ? tensor(name + ".bias", Dtype::bf16, {rows}) : Parameter{}, slot, rows, cols, format, bias};
    if (!int8) shadow_targets.push_back(matrix);
    return matrix;
  }

  void read(std::byte* base, PinnedUploader& uploader) const {
    std::vector<HostCopy> copies;
    copies.reserve(sources.size());
    for (const auto& source : sources) copies.push_back({base + source.dst.offset, source.bytes()});
    uploader.read_host_batch(copies);
  }

  void upload(std::byte* base, cudaStream_t stream, PinnedUploader& uploader) const {
    std::vector<DevCopy> copies;
    copies.reserve(sources.size());
    for (const auto& source : sources) copies.push_back({base + source.dst.offset, source.bytes()});
    uploader.upload_batch(copies, stream);
  }
};

void fold(std::span<const Matrix> matrices, const std::byte* base, const adapters::Weights& weights,
          nn::Workspace scratch, cudaStream_t stream) {
  for (const auto& matrix : matrices)
    adapters::fold(weights, matrix.slot, matrix.weight(base), static_cast<std::byte*>(scratch.data), scratch.bytes, stream);
}

struct Block {
  Matrix wq, wk, wv, wo, gate, up, swiglu_gate, down;
  Parameter q_norm, k_norm, pre_norm, post_norm, mod;

  static Block layout(Pack& p, const std::string& name, int width, int kv_width, int hidden, bool modulated) {
    const auto attn = name + ".attn.", mlp = name + ".mlp.";
    return {p.linear(attn + "wq", width, width, Format::int8), p.linear(attn + "wk", kv_width, width, Format::int8),
            p.linear(attn + "wv", kv_width, width, Format::int8), p.linear(attn + "wo", width, width, Format::int8),
            p.linear(attn + "gate", width, width, Format::int8), p.linear(mlp + "up", hidden, width, Format::int8),
            p.linear(mlp + "gate", hidden, width, Format::int8), p.linear(mlp + "down", width, hidden, Format::int8),
            p.norm(attn + "qknorm.qnorm.scale", Config::head_dim), p.norm(attn + "qknorm.knorm.scale", Config::head_dim),
            p.norm(name + ".prenorm.scale", width), p.norm(name + ".postnorm.scale", width),
            modulated ? p.tensor(name + ".mod.lin", Dtype::bf16, {k_block_mods * width}) : Parameter{}};
  }

  static Block main(Pack& p, int i) {
    return layout(p, std::format("blocks.{}", i), Config::width, Config::kv_heads * Config::head_dim,
                  Config::swiglu_width, true);
  }
};

struct ImageWeights {
  Matrix first, last;
  Parameter norm, mod;

  static ImageWeights layout(Pack& p) {
    return {p.linear("first", Config::width, Config::patch_dim, Format::bf16, true),
            p.linear("last.linear", Config::patch_dim, Config::width, Format::bf16, true),
            p.norm("last.norm.scale", Config::width), p.tensor("last.modulation.lin", Dtype::bf16, {2, Config::width})};
  }
};

struct ConditioningWeights {
  std::array<Block, Config::text_blocks> layerwise, refiner;
  Matrix t_in, t_out, t_proj, text_in, text_out;
  Parameter text_norm;
  Matrix projector;

  static std::array<Block, Config::text_blocks> blocks(Pack& p, std::string_view kind) {
    auto block = [&](int i) {
      return Block::layout(p, std::format("txtfusion.{}_blocks.{}", kind, i), Config::text_width,
                           Config::text_width, Config::text_swiglu_width, false);
    };
    return {block(0), block(1)};
  }

  static ConditioningWeights layout(Pack& p) {
    return {blocks(p, "layerwise"), blocks(p, "refiner"),
            p.linear("tmlp.0", Config::width, Config::timestep_dim, Format::bf16, true),
            p.linear("tmlp.2", Config::width, Config::width, Format::bf16, true),
            p.linear("tproj.1", k_block_mods * Config::width, Config::width, Format::bf16, true),
            p.linear("txtmlp.1", Config::width, Config::text_width, Format::bf16, true),
            p.linear("txtmlp.3", Config::width, Config::width, Format::bf16, true),
            p.norm("txtmlp.0.scale", Config::text_width),
            p.linear("txtfusion.projector", 1, Config::text_layers, Format::bf16)};
  }
};

struct Patches {
  int height, width;
  int patch_height() const { return (height - 1) / Config::patch + 1; }
  int patch_width() const { return (width - 1) / Config::patch + 1; }
  int rows() const { return patch_height() * patch_width(); }
};

struct Grid {
  Patches target;
  int text_rows, ref_rows, last_ref_begin;
  int target_begin() const { return text_rows + ref_rows; }
  int rows() const { return target_begin() + target.rows(); }
};

Grid grid(ForwardShape shape, const Conditioning& cond) {
  constexpr int k_rows_max = std::numeric_limits<int>::max() / Config::width;
  TELA_CHECK(shape.text_rows > 0 && shape.text_rows <= k_rows_max / Config::text_layers,
           "Krea DiT: invalid text shape");
  const auto rows = [](Patches p) {
    TELA_CHECK(p.height > 0 && p.width > 0 && std::int64_t(p.patch_height()) * p.patch_width() <= k_rows_max,
             "Krea DiT: invalid patch grid");
    return p.rows();
  };
  const bool positioned = !cond.positions.empty();
  TELA_CHECK(positioned ? !cond.references.empty() && cond.references.size() <= 2 : cond.references.size() <= 1,
           "Krea DiT: invalid reference count");
  Grid result{{shape.height, shape.width}, shape.text_rows, 0, shape.text_rows};
  const int target_rows = rows(result.target);
  for (const auto& ref : cond.references) {
    const int ref_rows = rows({ref.height, ref.width});
    TELA_CHECK(ref.latent.size() == std::size_t(ref.height) * ref.width * Config::latent_channels &&
                 (positioned ? ref.height % Config::patch == 0 && ref.width % Config::patch == 0 :
                  ref.height == shape.height && ref.width == shape.width),
             "Krea DiT: invalid reference latent shape");
    result.last_ref_begin = result.target_begin();
    result.ref_rows += ref_rows;
  }
  TELA_CHECK(result.target_begin() + target_rows <= k_rows_max, "Krea DiT: too many tokens");
  TELA_CHECK(!positioned || (cond.positions.size() == std::size_t(result.rows()) * 3 &&
                          std::ranges::all_of(cond.positions, [](float pos) { return std::isfinite(pos); })),
           "Krea DiT: invalid rotary positions");
  TELA_CHECK(cond.routing.empty() || (!positioned && result.ref_rows && cond.routing.size() == std::size_t(result.rows())),
           "Krea DiT: invalid routing shape");
  TELA_CHECK(cond.last_ref_weight == 1.f ||
               (result.ref_rows && std::isfinite(cond.last_ref_weight) && cond.last_ref_weight > 0.f),
           "Krea DiT: invalid reference weight");
  return result;
}

struct AttentionLayout {
  const float2* rope = nullptr;
  const std::int32_t* segments = nullptr;
  int segment_count = 1;
  flash::Routing routing{};
  const float* key_bias = nullptr;
  int bias_row0 = 0, bias_row1 = 0;
};

Act normalized(nn::Ctx& c, Input x, const float* weight, const Bf16* mod) {
  auto out = Rms{weight, Config::norm_eps}(c, x);
  if (mod && !c.is_measuring()) kernels::affine(out.data, mod, mod + x.cols, x.rows, x.cols, c.stream);
  return out;
}

void residual(nn::Ctx& c, Act h, Act y, const Bf16* mod) {
  if (c.is_measuring()) return;
  if (mod) kernels::gated_residual(h.data, y.data, mod + 2 * h.cols, h.rows, h.cols, c.stream);
  else nn::add_inplace(c, h, y);
}

nn::CodedTensor quantize(nn::Ctx& c, Input x) {
  const auto ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, x.rows, x.cols));
  if (!c.is_measuring()) linear::int8::quantize_bf16(x.data, x.rows, x.cols, ws.data, c.stream);
  auto coded = nn::CodedTensor::at(Format::int8, linear::Path::base, ws.data, x.rows, x.cols);
  coded.plain = x;
  return coded;
}

void attend(nn::Ctx& c, Act h, const Block& b, Bindings bindings, AttentionLayout layout, const Bf16* mod) {
  auto scope = c.scope();
  auto attended = c.alloc<Bf16>(h.rows, h.cols);
  {
    auto scratch = c.scope();
    auto q = c.alloc<Bf16>(h.rows, b.wq.rows), k = c.alloc<Bf16>(h.rows, b.wk.rows);
    auto v = c.alloc<Bf16>(h.rows, b.wv.rows), gate = c.alloc<Bf16>(h.rows, b.gate.rows);
    {
      auto inputs = c.scope();
      const auto x = normalized(c, h, b.pre_norm.get<float>(bindings.base), mod);
      const auto coded = quantize(c, x);
      b.wq.bind(bindings).forward_coded(c, coded, q);
      b.wk.bind(bindings).forward_coded(c, coded, k);
      b.wv.bind(bindings).forward_coded(c, coded, v);
      b.gate.bind(bindings).forward_coded(c, coded, gate);
    }
    flash::Args args{.q = q.data, .k = k.data, .v = v.data, .row_stride = q.cols, .head_stride = Config::head_dim,
                     .rows = h.rows, .q_heads = q.cols / Config::head_dim, .kv_heads = k.cols / Config::head_dim,
                     .head_dim = Config::head_dim, .rope = layout.rope, .rope_pairs = layout.rope ? Config::head_dim / 2 : 0,
                     .mask = flash::Mask::full, .segments = layout.segments, .segment_count = layout.segment_count,
                     .out = attended.data, .kv_row_stride = k.cols, .adjacent_rope = true, .sigmoid_gate = gate.data,
                     .routing = layout.routing};
    args.qk_norm(b.q_norm.get<float>(bindings.base), b.k_norm.get<float>(bindings.base), Config::norm_eps)
        .logit_bias(layout.key_bias, layout.bias_row0, layout.bias_row1);
    nn::attend(c, args);
  }
  for (int r = 0; r < h.rows; r += k_chunk_rows) {
    const int n = std::min(k_chunk_rows, h.rows - r);
    auto scratch = c.scope();
    auto update = c.alloc<Bf16>(n, h.cols);
    b.wo.bind(bindings, r).forward_coded(c, quantize(c, attended.slice(r, n)), update);
    residual(c, h.slice(r, n), update, mod);
  }
}

void feed_forward(nn::Ctx& c, Act h, const Block& b, Bindings bindings, const Bf16* mod) {
  for (int r = 0; r < h.rows; r += k_chunk_rows) {
    auto scratch = c.scope();
    const int n = std::min(k_chunk_rows, h.rows - r);
    const auto gate = b.swiglu_gate.bind(bindings, r), up = b.up.bind(bindings, r), down = b.down.bind(bindings, r);
    const auto dst = h.slice(r, n);
    auto activated = c.alloc<Bf16>(n, gate.out_features());
    {
      auto expand = c.scope();
      const auto x = normalized(c, dst, b.post_norm.get<float>(bindings.base), mod);
      const auto coded = quantize(c, x);
      auto u = c.alloc<Bf16>(n, up.out_features());
      gate.forward_coded(c, coded, activated);
      up.forward_coded(c, coded, u);
      if (!c.is_measuring()) kernels::swiglu(activated.data, u.data, n, u.cols, c.stream);
    }
    auto update = c.alloc<Bf16>(n, h.cols);
    down.forward_coded(c, quantize(c, activated), update);
    residual(c, dst, update, mod);
  }
}

void copy(nn::Ctx& c, Act to, Input from) {
  TELA_CHECK(to.bytes() == from.bytes(), "Krea DiT: activation copy size mismatch");
  if (!c.is_measuring()) CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, from.bytes(), cudaMemcpyDeviceToDevice, c.stream));
}

struct Prepared {
  Act text, time, projected_time, reference;

  static Prepared allocate(nn::Ctx& c, const Grid& g, int steps) {
    return {c.alloc<Bf16>(g.text_rows, Config::width), c.alloc<Bf16>(steps, Config::width),
            c.alloc<Bf16>(steps, k_block_mods * Config::width),
            g.ref_rows ? c.alloc<Bf16>(g.ref_rows, Config::width) : Act{}};
  }
};

void prepare_rope(nn::Ctx& c, float2* table, const Grid& g, std::span<const float2> data, bool positioned) {
  auto scope = c.scope();
  if (positioned) {
    if (!c.is_measuring()) CUDA_CHECK(cudaMemcpyAsync(table, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, c.stream));
    return;
  }
  const auto buffer = c.alloc_ws(data.size_bytes());
  if (c.is_measuring()) return;
  CUDA_CHECK(cudaMemcpyAsync(buffer.data, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, c.stream));
  kernels::rope(table, static_cast<const float2*>(buffer.data), g.text_rows, g.target.patch_height(),
                g.target.patch_width(), c.stream, g.ref_rows != 0);
}

void gelu(nn::Ctx& c, Act x) {
  if (!c.is_measuring()) norm::gelu_tanh(x.data, x.numel(), c.stream);
}

void prepare_time(nn::Ctx& c, const Prepared& prepared, const ConditioningWeights& w, Bindings bindings,
                  std::span<const float> times) {
  auto scope = c.scope();
  const int steps = static_cast<int>(times.size());
  const auto input = c.alloc<Bf16>(steps, Config::timestep_dim);
  const auto device_times = c.alloc<float>(1, steps);
  if (!c.is_measuring()) {
    CUDA_CHECK(cudaMemcpyAsync(device_times.data, times.data(), times.size_bytes(), cudaMemcpyHostToDevice, c.stream));
    kernels::timestep(device_times.data, input.data, steps, c.stream);
  }
  const auto h = w.t_in.bind(bindings)(c, input);
  gelu(c, h);
  w.t_out.bind(bindings).forward(c, h, prepared.time);
  copy(c, h, prepared.time);
  gelu(c, h);
  w.t_proj.bind(bindings).forward(c, h, prepared.projected_time);
}

void prepare_text(nn::Ctx& c, const Prepared& prepared, const ConditioningWeights& w, Bindings bindings,
                  const Bf16* context, std::span<const std::int32_t> segments) {
  auto scope = c.scope();
  const int rows = prepared.text.rows;
  auto text = c.alloc<Bf16>(rows, Config::text_width);
  {
    auto taps_scope = c.scope();
    auto taps = c.alloc<Bf16>(rows * Config::text_layers, Config::text_width);
    copy(c, taps, {context, taps.rows, taps.cols});
    auto segs = c.alloc<std::int32_t>(1, static_cast<int>(segments.size()));
    if (!c.is_measuring()) CUDA_CHECK(cudaMemcpyAsync(segs.data, segments.data(), segments.size_bytes(),
                                                      cudaMemcpyHostToDevice, c.stream));
    for (const auto& b : w.layerwise) {
      attend(c, taps, b, bindings, {.segments = segs.data, .segment_count = rows}, nullptr);
      feed_forward(c, taps, b, bindings, nullptr);
    }
    if (!c.is_measuring()) {
      const auto* projector = static_cast<const Bf16*>(w.projector.bind(bindings).w.codes);
      kernels::project_text(taps.data, projector, text.data, rows, c.stream);
    }
  }
  for (const auto& b : w.refiner) {
    attend(c, text, b, bindings, {}, nullptr);
    feed_forward(c, text, b, bindings, nullptr);
  }
  text = Rms{w.text_norm.get<float>(bindings.base), Config::norm_eps}(c, text);
  const auto h = w.text_in.bind(bindings)(c, text);
  gelu(c, h);
  w.text_out.bind(bindings).forward(c, h, prepared.text);
}

void project_patches(nn::Ctx& c, Patches grid, const Matrix& first, Bindings bindings, const Bf16* latent, Act out) {
  auto scratch = c.scope();
  auto patches = c.alloc<Bf16>(grid.rows(), Config::patch_dim);
  if (!c.is_measuring()) kernels::patchify(latent, patches.data, grid.height, grid.width, c.stream);
  first.bind(bindings).forward(c, patches, out);
}

void prepare_references(nn::Ctx& c, const Prepared& prepared, const Matrix& first, Bindings bindings,
                        std::span<const Reference> references) {
  int begin = 0;
  for (const auto& ref : references) {
    auto scope = c.scope();
    const Patches grid{ref.height, ref.width};
    const auto latent = c.alloc<Bf16>(1, int(ref.latent.size()));
    if (!c.is_measuring())
      CUDA_CHECK(cudaMemcpyAsync(latent.data, ref.latent.data(), ref.latent.size_bytes(), cudaMemcpyHostToDevice, c.stream));
    project_patches(c, grid, first, bindings, latent.data, prepared.reference.slice(begin, grid.rows()));
    begin += grid.rows();
  }
}

Act project_input(nn::Ctx& c, const Grid& g, const Prepared& prepared, const ImageWeights& w, Bindings bindings,
                  const Bf16* latent) {
  auto h = c.alloc<Bf16>(g.rows(), Config::width);
  copy(c, h.slice(0, g.text_rows), prepared.text);
  if (g.ref_rows) copy(c, h.slice(g.text_rows, g.ref_rows), prepared.reference);
  project_patches(c, g.target, w.first, bindings, latent, h.slice(g.target_begin(), g.target.rows()));
  return h;
}

void transform(nn::Ctx& c, Act h, const Block& b, Bindings bindings, AttentionLayout layout, Input tvec) {
  auto scratch = c.scope();
  const auto mod = c.alloc<Bf16>(1, k_block_mods * Config::width);
  copy(c, mod, tvec);
  nn::add_inplace(c, mod, {b.mod.get<Bf16>(bindings.base), 1, mod.cols});
  attend(c, h, b, bindings, layout, mod.data);
  feed_forward(c, h, b, bindings, mod.data ? mod.data + 3 * Config::width : nullptr);
}

void project_output(nn::Ctx& c, Act h, const Grid& g, const ImageWeights& w, Bindings bindings, Input time,
                    Bf16* velocity) {
  auto scope = c.scope();
  const auto mod = c.alloc<Bf16>(2, Config::width);
  const auto weights = w.mod.get<Bf16>(bindings.base);
  for (int i = 0; i < 2; ++i) {
    copy(c, mod.slice(i, 1), time);
    nn::add_inplace(c, mod.slice(i, 1), {weights ? weights + i * Config::width : nullptr, 1, Config::width});
  }
  const auto x = normalized(c, h.slice(g.target_begin(), g.target.rows()), w.norm.get<float>(bindings.base), mod.data);
  const auto out = w.last.bind(bindings)(c, x);
  if (!c.is_measuring()) kernels::unpatchify(out.data, velocity, g.target.height, g.target.width, c.stream);
}

Safetensors open_checkpoint(const std::filesystem::path& path) {
  Safetensors checkpoint(path);
  quantization::validate(checkpoint);
  return checkpoint;
}

struct ConditioningSource {
  Safetensors checkpoint;
  Pack pack;

  ConditioningSource(const std::filesystem::path& path, std::vector<lora::Linear>& linears)
      : checkpoint(open_checkpoint(path)),
        pack{&checkpoint, checkpoint.has("txtfusion.projector.weight") ? "" : "model.diffusion_model.", linears} {}
};

struct AdapterKey {
  struct Region {
    Lora file;
    std::vector<float> joint, layerwise, refiner;
    bool operator==(const Region&) const = default;
  };
  std::vector<Lora> shared, first;
  std::vector<Region> regions;
  bool operator==(const AdapterKey&) const = default;

  explicit AdapterKey(const LoraSets& sets)
      : shared(sets.shared.begin(), sets.shared.end()), first(sets.first_only.begin(), sets.first_only.end()) {
    for (const auto& r : sets.regions)
      regions.push_back({r.file, {r.joint.begin(), r.joint.end()}, {r.layerwise.begin(), r.layerwise.end()},
                        {r.refiner.begin(), r.refiner.end()}});
  }
};

struct LoadedAdapters {
  AdapterKey key;
  adapters::Weights weights;
};

struct Request {
  Grid grid;
  cudaStream_t stream;
  Arena inputs, scratch, ring_buffer;
  Pieces streamed;
  LoadedAdapters loras;
  Prepared rest{};
  std::optional<Prepared> first;
  float2* rope = nullptr;
  const flash::TokenRoute* routes = nullptr;
  const float* key_bias = nullptr;
  int resident = 0;

  const Prepared& conditioning(LoraPass pass) const { return pass == LoraPass::first && first ? *first : rest; }
  std::size_t bytes() const { return inputs.capacity() + scratch.capacity() + ring_buffer.capacity() + loras.weights.heap.mapped(); }
};

struct Workspaces {
  std::size_t persistent, conditioning, forward;
  bool split_conditioning;
};

Workspaces measure(const Grid& g, const Conditioning& cond, const ConditioningWeights& conditioning,
                   const ImageWeights& image, std::span<const Block> blocks, const adapters::Weights& loras,
                   std::span<const std::int32_t> segments, std::span<const float2> rope) {
  bool split = false;
  if (!loras.layers.empty()) {
    const auto begin = conditioning.layerwise.front().wq.slot, last = conditioning.projector.slot;
    split = std::ranges::any_of(std::span(loras.layers).subspan(begin, last - begin + 1),
                               [](const adapters::Layer& layer) { return layer.shared < layer.factors.size(); });
  }
  auto persistent = nn::Ctx::measure(), prepare = nn::Ctx::measure(), evaluate = nn::Ctx::measure();
  const auto steps = static_cast<int>(cond.timesteps.size());
  const auto p = Prepared::allocate(persistent, g, steps);
  if (split) Prepared::allocate(persistent, g, steps);
  persistent.alloc<float2>(g.rows(), Config::head_dim / 2);
  if (!cond.routing.empty()) persistent.alloc<flash::TokenRoute>(1, g.rows());
  if (cond.last_ref_weight != 1.f) persistent.alloc<float>(1, g.rows());
  prepare_rope(prepare, nullptr, g, rope, !cond.positions.empty());
  for (const auto pass : {LoraPass::rest, LoraPass::first}) {
    const Bindings bindings{nullptr, {loras, pass}};
    if (pass == LoraPass::rest || split) {
      prepare_time(prepare, p, conditioning, bindings, cond.timesteps);
      prepare_text(prepare, p, conditioning, bindings, nullptr, segments);
      prepare_references(prepare, p, image.first, bindings, cond.references);
    }
    auto scope = evaluate.scope();
    auto h = project_input(evaluate, g, p, image, bindings, nullptr);
    for (const auto& block : blocks)
      transform(evaluate, h, block, bindings, {}, p.projected_time.slice(0, 1));
    project_output(evaluate, h, g, image, bindings, p.time.slice(0, 1), nullptr);
  }
  return {persistent.total_bytes(), prepare.total_bytes(), evaluate.total_bytes(), split};
}

}

std::vector<lora::Linear> adapters::linears() {
  std::vector<lora::Linear> linears;
  Pack schema{nullptr, {}, linears};
  ImageWeights::layout(schema);
  ConditioningWeights::layout(schema);
  for (int i = 0; i < Config::blocks; ++i) Block::main(schema, i);
  return linears;
}

struct Dit::State {
  int device;
  Heap heap, image_heap;
  PinnedUploader uploader{"krea_weights"};
  std::vector<lora::Linear> linears;
  ImageWeights image{};
  ConditioningWeights conditioning{};
  std::vector<Matrix> image_shadows, conditioning_shadows;
  std::unique_ptr<ConditioningSource> source;
  std::unique_ptr<Pinned> conditioning_host;
  std::size_t block_bytes = 0, conditioning_bytes = 0;
  std::array<Block, Config::blocks> blocks{};
  std::unique_ptr<Request> request;
  std::optional<LoadedAdapters> parked_adapters;

  State(const std::filesystem::path& path, int device_id)
      : device(device_id), source(std::make_unique<ConditioningSource>(path, linears)) {
    const auto& checkpoint = source->checkpoint;
    auto& staging = source->pack;
    Pack io{&checkpoint, staging.prefix, linears};
    image = ImageWeights::layout(io);
    conditioning = ConditioningWeights::layout(staging);
    image_heap.reserve_host(io.layout.bytes());
    image_heap.alloc_unmapped(io.layout.bytes());
    io.read(image_heap.host_mut_at(0), uploader);
    image_shadows = std::move(io.shadow_targets);
    conditioning_shadows = std::move(staging.shadow_targets);
    conditioning_bytes = staging.layout.bytes();
    read_blocks(checkpoint, staging.prefix);
    uploader.release_staging();
  }

  void read_blocks(const Safetensors& checkpoint, const std::string& prefix) {
    for (int i = 0; i < Config::blocks; ++i) {
      Pack pack{&checkpoint, prefix, linears};
      blocks[i] = Block::main(pack, i);
      const auto bytes = round_up(pack.layout.bytes(), heap.ensure_granularity());
      if (i == 0) {
        block_bytes = bytes;
        heap.reserve(bytes * Config::blocks);
        heap.reserve_host(bytes * Config::blocks);
      }
      TELA_CHECK(bytes == block_bytes, "Krea DiT: inconsistent block layout");
      heap.alloc_unmapped(bytes);
      pack.read(heap.host_mut_at(std::size_t(i) * block_bytes), uploader);
    }
  }
};

Dit::Dit(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}

Dit::~Dit() {
  gpu::NothrowDeviceGuard device(state_->device);
  if (state_->request) gpu::drain_stream(state_->request->stream);
  state_.reset();
}

std::unique_ptr<Dit> Dit::load(const std::filesystem::path& path, int device) {
  gpu::DeviceGuard guard(device);
  auto state = std::make_unique<State>(path, device);
  return std::unique_ptr<Dit>(new Dit(std::move(state)));
}

Residency Dit::prepare(ForwardShape shape, const Conditioning& cond, std::size_t cap, cudaStream_t stream,
                       const LoraSets& sets) {
  TELA_CHECK(cond.context && !cond.timesteps.empty() && cond.timesteps.size() <= std::numeric_limits<int>::max() &&
               std::ranges::all_of(cond.timesteps, [](float t) { return std::isfinite(t); }),
           "Krea DiT: missing context or invalid timesteps");
  auto& state = *state_;
  gpu::DeviceGuard guard(state.device);
  perf::Range range("krea_prepare");
  const auto g = grid(shape, cond);
  const bool positioned = !cond.positions.empty();
  const auto rope = positioned ? kernels::positioned_rope(cond.positions) :
      kernels::rope_axes(g.target.patch_height(), g.target.patch_width(), g.ref_rows != 0);
  std::vector<float> bias;
  if (cond.last_ref_weight != 1.f) {
    bias.resize(g.rows());
    const float log_weight = __bfloat162float(__float2bfloat16_rn(std::log(cond.last_ref_weight)));
    std::fill(bias.begin() + g.last_ref_begin, bias.begin() + g.target_begin(), log_weight);
  }
  for (const auto& region : sets.regions)
    TELA_CHECK(region.joint.size() == std::size_t(g.rows()) && region.refiner.size() == std::size_t(shape.text_rows) &&
                 region.layerwise.size() == region.refiner.size() * Config::text_layers,
             "Krea DiT: invalid regional LoRA mask shape");
  AdapterKey key(sets);
  if (state.parked_adapters && state.parked_adapters->key != key) state.parked_adapters.reset();
  const bool reuse = state.parked_adapters.has_value();
  auto loras = reuse ? adapters::Plan{} : adapters::plan(state.linears, sets, state.uploader);
  const auto& weights = reuse ? state.parked_adapters->weights : loras.weights;
  std::vector<std::int32_t> segments(shape.text_rows + 1);
  for (int i = 0; i <= shape.text_rows; ++i) segments[i] = i * Config::text_layers;
  const int steps = static_cast<int>(cond.timesteps.size());
  const auto work = measure(g, cond, state.conditioning, state.image, state.blocks, weights, segments, rope);
  const auto stage_bytes = state.conditioning_bytes;
  const auto prep_bytes = stage_bytes + std::max(work.conditioning, weights.fold_bytes);
  const auto ring_bytes = k_ring_slots * state.block_bytes;
  const auto fixed = work.persistent + state.image_heap.used() + (reuse ? weights.bytes() : loras.bytes());
  std::array<std::size_t, Config::blocks> layers;
  layers.fill(state.block_bytes);
  const auto owned = state.heap.mapped() + state.image_heap.mapped() + (state.request ? state.request->bytes() : 0);
  const auto resident_budget = vram::usable_bytes(state.device, owned, cap);
  const auto all_resident_bytes = state.heap.used() + fixed + std::max(prep_bytes, work.forward);
  const auto streamed_base = fixed + std::max(prep_bytes, work.forward + ring_bytes);
  TELA_CHECK(all_resident_bytes <= resident_budget || streamed_base <= resident_budget,
           "Krea DiT: VRAM budget cannot hold the requested scratch and weight ring");
  const int resident = all_resident_bytes <= resident_budget ? Config::blocks :
                       vram::fit_resident(resident_budget - streamed_base, layers);
  const auto keep = std::size_t(resident) * state.block_bytes;
  if (state.request) gpu::sync_setup(state.request->stream);
  state.request.reset();
  state.heap.set_resident(keep, stream);
  auto next = std::make_unique<Request>(Request{.grid = g, .stream = stream, .loras = {std::move(key), {}},
                                                .resident = resident});
  next->inputs.resize(work.persistent);
  auto inputs = nn::Ctx::over(next->inputs.at(0), next->inputs.capacity(), stream);
  next->rest = Prepared::allocate(inputs, g, steps);
  if (work.split_conditioning) next->first = Prepared::allocate(inputs, g, steps);
  next->rope = inputs.alloc<float2>(g.rows(), Config::head_dim / 2).data;
  state.image_heap.restore(stream);
  const auto* image = static_cast<const std::byte*>(state.image_heap.base());
  {
    Arena temporary;
    temporary.resize(prep_bytes);
    gpu::StreamSyncGuard drain(stream);
    if (reuse) {
      state.parked_adapters->weights.heap.restore(stream);
      next->loras.weights = std::move(state.parked_adapters->weights);
      state.parked_adapters.reset();
    } else {
      loras.upload(state.uploader, stream);
      next->loras.weights = std::move(loras.weights);
    }
    if (!cond.routing.empty()) {
      auto* routes = inputs.alloc<flash::TokenRoute>(1, g.rows()).data;
      CUDA_CHECK(cudaMemcpyAsync(routes, cond.routing.data(), cond.routing.size_bytes(), cudaMemcpyHostToDevice, stream));
      next->routes = routes;
    }
    if (!bias.empty()) {
      const auto keys = inputs.alloc<float>(1, g.rows());
      CUDA_CHECK(cudaMemcpyAsync(keys.data, bias.data(), keys.bytes(), cudaMemcpyHostToDevice, stream));
      next->key_bias = keys.data;
    }
    if (state.source) state.source->pack.upload(temporary.at(0), stream, state.uploader);
    else state.uploader.upload(temporary.at(0), state.conditioning_host->data(), stage_bytes, stream);
    state.uploader.drain();
    auto c = nn::Ctx::over(temporary.at(stage_bytes), prep_bytes - stage_bytes, stream);
    if (!reuse && next->loras.weights.fold_bytes > 0) {
      auto scope = c.scope();
      const auto scratch = c.alloc_ws(next->loras.weights.fold_bytes);
      fold(state.image_shadows, image, next->loras.weights, scratch, stream);
      fold(state.conditioning_shadows, temporary.at(0), next->loras.weights, scratch, stream);
    }
    const auto prepare = [&](LoraPass pass) {
      const Bindings bindings{temporary.at(0), {next->loras.weights, pass}};
      const auto& prepared = next->conditioning(pass);
      prepare_time(c, prepared, state.conditioning, bindings, cond.timesteps);
      prepare_text(c, prepared, state.conditioning, bindings, cond.context, segments);
      prepare_references(c, prepared, state.image.first, {image, bindings.loras}, cond.references);
    };
    prepare(LoraPass::rest);
    if (next->first) prepare(LoraPass::first);
    prepare_rope(c, next->rope, g, rope, positioned);
    gpu::sync_setup(stream);
    drain.dismiss();
  }
  state.uploader.release_staging();
  next->scratch.resize(work.forward);
  if (next->resident < Config::blocks) {
    next->ring_buffer.resize(ring_bytes);
    next->streamed.slot_bytes = state.block_bytes;
    for (int i = next->resident; i < Config::blocks; ++i)
      next->streamed.copies.push_back(state.heap.host_copies(std::size_t(i) * state.block_bytes, state.block_bytes));
  }
  state.request = std::move(next);
  return {resident, resident == Config::blocks ? all_resident_bytes : keep + streamed_base};
}

void Dit::release_request() {
  auto& state = *state_;
  gpu::DeviceGuard guard(state.device);
  if (!state.request) return;
  gpu::sync_setup(state.request->stream);
  state.request.reset();
}

std::optional<std::size_t> Dit::parking_bytes() const noexcept {
  const auto& state = *state_;
  if (state.heap.borrowed_bytes() != 0) return std::nullopt;
  return state.heap.mapped() + state.image_heap.mapped() + (state.source ? state.conditioning_bytes : 0) +
      (state.request ? state.request->loras.weights.heap.mapped() : 0);
}

void Dit::park(cudaStream_t stream) {
  auto& state = *state_;
  gpu::DeviceGuard guard(state.device);
  if (state.request) {
    gpu::sync_setup(state.request->stream);
    state.request->loras.weights.heap.park(stream, HostPin::unpinned, HostBacking::ram);
    state.parked_adapters.emplace(std::move(state.request->loras));
    state.request.reset();
  }
  state.heap.park(stream, HostPin::unpinned, HostBacking::ram);
  state.image_heap.park(stream, HostPin::unpinned, HostBacking::ram);
  if (state.source) {
    auto host = Pinned::unpinned(state.conditioning_bytes);
    state.source->pack.read(host->data(), state.uploader);
    state.conditioning_host = std::move(host);
    state.source.reset();
  }
  state.uploader.release_staging();
}

void Dit::evaluate(const Bf16* latent, Bf16* velocity, int timestep_index, LoraPass pass) {
  const auto& state = *state_;
  TELA_CHECK(state.request && latent && velocity && timestep_index >= 0 && timestep_index < state.request->rest.time.rows,
           "Krea DiT: evaluate requires prepared inputs and a valid step");
  gpu::DeviceGuard guard(state.device);
  const auto& run = *state.request;
  perf::Range range("dit_step");
  auto c = nn::Ctx::over(run.scratch.at(0), run.scratch.capacity(), run.stream);
  const auto& prepared = run.conditioning(pass);
  const adapters::View loras{run.loras.weights, pass};
  const Bindings image{static_cast<const std::byte*>(state.image_heap.base()), loras};
  auto h = project_input(c, run.grid, prepared, state.image, image, latent);
  const auto tvec = prepared.projected_time.slice(timestep_index, 1);
  const AttentionLayout layout{.rope = run.rope, .routing = {run.routes, run.routes}, .key_bias = run.key_bias,
                               .bias_row0 = run.grid.target_begin(), .bias_row1 = run.grid.rows()};
  const auto* base = static_cast<const std::byte*>(state.heap.base());
  std::optional<Ring> ring;
  if (!run.streamed.copies.empty()) {
    ring.emplace(run.streamed, k_ring_slots, run.ring_buffer.at(0), run.stream, &state_->uploader);
    ring->prefetch();
  }
  for (int i = 0; i < run.resident; ++i)
    transform(c, h, state.blocks[i], {base + std::size_t(i) * state.block_bytes, loras}, layout, tvec);
  for (int i = run.resident; i < Config::blocks; ++i) {
    auto lease = ring->lease(i - run.resident);
    transform(c, h, state.blocks[i], {lease.ptr, loras}, layout, tvec);
    lease.release();
  }
  project_output(c, h, run.grid, state.image, image, prepared.time.slice(timestep_index, 1), velocity);
}

}
