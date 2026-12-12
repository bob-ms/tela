#include "models/common/fit.h"

#include "models/common/image_resize.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>

namespace tela::vae {
namespace {

constexpr int k_pillow_bits = 22;

template <class F>
void parallel_for(int n, F&& body) {
  const int threads = std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
  if (threads == 1) {
    for (int i = 0; i < n; ++i) body(i);
    return;
  }
  std::vector<std::jthread> pool;
  pool.reserve(std::size_t(threads));
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (int i = t; i < n; i += threads) body(i);
    });
}

template <class F>
void run_rows(int n, bool parallel, F&& body) {
  if (parallel) parallel_for(n, std::forward<F>(body));
  else for (int i = 0; i < n; ++i) body(i);
}

double sinc(double x) { return x == 0.0 ? 1.0 : std::sin(x * std::numbers::pi) / (x * std::numbers::pi); }
double lanczos(double x) { return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0; }
double triangle(double x) { return std::max(0., 1. - std::abs(x)); }

enum class Coefficients { pillow, torch };
struct Filter { double support; double (*sample)(double); Coefficients coefficients; };
constexpr Filter k_lanczos{3., lanczos, Coefficients::pillow};
constexpr Filter k_bilinear{1., triangle, Coefficients::torch};

struct Taps {
  int size = 0, precision = k_pillow_bits;
  std::vector<int> first, count, weight;
};

Taps make_taps(int in, int out, Filter filter) {
  const double scale = static_cast<double>(in) / out, filterscale = std::max(scale, 1.0);
  const double support = filter.support * filterscale;
  Taps t;
  const double taps = std::ceil(support) * 2 + 1;
  if (taps * out * sizeof(double) > std::numeric_limits<int>::max())
    throw std::runtime_error("Lanczos coefficient table too large");
  t.size = int(taps);
  t.first.resize(out), t.count.resize(out), t.weight.assign(std::size_t(out) * t.size, 0);
  std::vector<double> k(t.size);
  auto normalize = [&](int i) {
    const double center = (i + 0.5) * scale, ss = 1.0 / filterscale;
    const int lo = int(std::max(center - support + 0.5, 0.0));
    const int n = int(std::min(center + support + 0.5, double(in))) - lo;
    double total = 0.0;
    for (int x = 0; x < n; ++x) total += k[x] = filter.sample((x + lo - center + 0.5) * ss);
    if (total != 0.0) for (int x = 0; x < n; ++x) k[x] /= total;
    t.first[i] = lo, t.count[i] = n;
    return std::span(k).first(n);
  };
  if (filter.coefficients == Coefficients::torch) {
    double peak = 0.;
    for (int i = 0; i < out; ++i) peak = std::max(peak, std::ranges::max(normalize(i)));
    int bits = 0;
    while (bits < k_pillow_bits && int(.5 + peak * (1 << (bits + 1))) < (1 << 15)) ++bits;
    t.precision = bits;
  }
  for (int i = 0; i < out; ++i) {
    const auto weights = normalize(i);
    for (int x = 0; x < t.count[i]; ++x) {
      const double v = weights[x] * (1 << t.precision);
      t.weight[std::size_t(i) * t.size + x] = static_cast<int>(v < 0 ? v - 0.5 : v + 0.5);
    }
  }
  return t;
}

std::uint8_t clip8(int v, int precision) { return static_cast<std::uint8_t>(std::clamp(v >> precision, 0, 255)); }

void resample_rows(const std::uint8_t* in, int in_w, int rows, const Taps& t, int out_w, std::uint8_t* out, bool parallel) {
  run_rows(rows, parallel, [&](int y) {
    const std::uint8_t* src = in + std::size_t(y) * in_w * k_rgb_channels;
    std::uint8_t* dst = out + std::size_t(y) * out_w * k_rgb_channels;
    for (int x = 0; x < out_w; ++x) {
      const int* k = &t.weight[std::size_t(x) * t.size];
      for (int c = 0; c < k_rgb_channels; ++c) {
        int sum = 1 << (t.precision - 1);
        for (int i = 0; i < t.count[x]; ++i) sum += src[(t.first[x] + i) * k_rgb_channels + c] * k[i];
        dst[x * k_rgb_channels + c] = clip8(sum, t.precision);
      }
    }
  });
}

void resample_columns(const std::uint8_t* in, int w, const Taps& t, int out_h, std::uint8_t* out, bool parallel) {
  run_rows(out_h, parallel, [&](int y) {
    const int* k = &t.weight[std::size_t(y) * t.size];
    std::uint8_t* dst = out + std::size_t(y) * w * k_rgb_channels;
    for (int x = 0; x < w * k_rgb_channels; ++x) {
      int sum = 1 << (t.precision - 1);
      for (int i = 0; i < t.count[y]; ++i) sum += in[std::size_t(t.first[y] + i) * w * k_rgb_channels + x] * k[i];
      dst[x] = clip8(sum, t.precision);
    }
  });
}

struct LanczosPlan {
  int width = 0, height = 0, w = 0, h = 0;
  bool rows_first = true;
  Taps tx, ty;
};

LanczosPlan make_lanczos_plan(int width, int height, int w, int h, Filter filter = k_lanczos) {
  LanczosPlan p;
  p.width = width, p.height = height, p.w = w, p.h = h;
  p.rows_first = filter.coefficients == Coefficients::torch ||
                 !(height - h > 0 && height - h > std::int64_t(width - w) * 2);
  if (w != width) p.tx = make_taps(width, w, filter);
  if (h != height) p.ty = make_taps(height, h, filter);
  return p;
}

void lanczos_into(const std::uint8_t* rgb, const LanczosPlan& p, std::uint8_t* out, std::vector<std::uint8_t>& mid, bool parallel) {
  const bool do_x = p.w != p.width, do_y = p.h != p.height;
  if (!do_x && !do_y) { std::copy(rgb, rgb + std::size_t(p.h) * p.w * k_rgb_channels, out); return; }
  if (!do_y) { resample_rows(rgb, p.width, p.height, p.tx, p.w, out, parallel); return; }
  if (!do_x) { resample_columns(rgb, p.width, p.ty, p.h, out, parallel); return; }
  if (p.rows_first) {
    mid.resize(std::size_t(p.height) * p.w * k_rgb_channels);
    resample_rows(rgb, p.width, p.height, p.tx, p.w, mid.data(), parallel);
    resample_columns(mid.data(), p.w, p.ty, p.h, out, parallel);
  } else {
    mid.resize(std::size_t(p.h) * p.width * k_rgb_channels);
    resample_columns(rgb, p.width, p.ty, p.h, mid.data(), parallel);
    resample_rows(mid.data(), p.width, p.h, p.tx, p.w, out, parallel);
  }
}

void area_into(const std::uint8_t* rgb, int width, int height, int w, int h, std::uint8_t* out, bool parallel) {
  run_rows(h, parallel, [&](int oy) {
    const int y0 = oy * height / h, y1 = ((oy + 1) * height + h - 1) / h;
    for (int ox = 0; ox < w; ++ox) {
      const int x0 = ox * width / w, x1 = ((ox + 1) * width + w - 1) / w;
      for (int c = 0; c < k_rgb_channels; ++c) {
        float sum = 0.f;
        for (int y = y0; y < y1; ++y)
          for (int x = x0; x < x1; ++x)
            sum += static_cast<float>(rgb[(std::size_t(y) * width + x) * k_rgb_channels + c]) / 255.f;
        const float mean = sum / static_cast<float>(y1 - y0) / static_cast<float>(x1 - x0);
        out[(std::size_t(oy) * w + ox) * k_rgb_channels + c] = static_cast<std::uint8_t>(std::clamp(255.f * mean, 0.f, 255.f));
      }
    }
  });
}

void check_dims(int width, int height, int w, int h, const char* what) {
  if (width <= 0 || height <= 0 || w <= 0 || h <= 0)
    throw std::runtime_error(std::string("vae fit: ") + what + " " + std::to_string(width) + "x" +
                             std::to_string(height) + " -> " + std::to_string(w) + "x" + std::to_string(h));
}

std::pair<int, int> cover_margins(int width, int height, int w, int h) {
  const double old_aspect = double(width) / double(height), new_aspect = double(w) / double(h);
  int x = 0, y = 0;
  if (old_aspect > new_aspect)
    x = int(std::nearbyint((double(width) - double(width) * (new_aspect / old_aspect)) / 2.0));
  else if (old_aspect < new_aspect)
    y = int(std::nearbyint((double(height) - double(height) * (old_aspect / new_aspect)) / 2.0));
  return {std::clamp(x, 0, (width - 1) / 2), std::clamp(y, 0, (height - 1) / 2)};
}

void crop_into(const std::uint8_t* src, int width, int x, int y, int cw, int ch, std::uint8_t* dst) {
  const std::size_t src_stride = std::size_t(width) * k_rgb_channels, dst_stride = std::size_t(cw) * k_rgb_channels;
  for (int row = 0; row < ch; ++row)
    std::copy_n(src + std::size_t(y + row) * src_stride + std::size_t(x) * k_rgb_channels, dst_stride,
                dst + std::size_t(row) * dst_stride);
}

}

std::vector<std::uint8_t> fit_guide(const std::uint8_t* frames, int count, int width, int height, int feed_w, int feed_h,
                                    int w, int h) {
  if (count <= 0) throw std::invalid_argument("vae fit: frame count must be positive");
  check_dims(width, height, feed_w, feed_h, "guide feed");
  check_dims(feed_w, feed_h, w, h, "guide canvas");

  const LanczosPlan plan = make_lanczos_plan(feed_w, feed_h, w, h);
  const std::size_t in_stride = std::size_t(height) * width * k_rgb_channels;
  const std::size_t feed_bytes = std::size_t(feed_h) * feed_w * k_rgb_channels;
  const std::size_t out_stride = std::size_t(h) * w * k_rgb_channels;
  std::vector<std::uint8_t> out(std::size_t(count) * out_stride);

  const bool parallel_rows = (count == 1);
  parallel_for(count, [&](int f) {
    std::vector<std::uint8_t> fed(feed_bytes), mid;
    area_into(frames + std::size_t(f) * in_stride, width, height, feed_w, feed_h, fed.data(), parallel_rows);
    lanczos_into(fed.data(), plan, out.data() + std::size_t(f) * out_stride, mid, parallel_rows);
  });
  return out;
}

std::vector<std::uint8_t> fit_sheet(const std::uint8_t* rgb, int width, int height, int w, int h) {
  check_dims(width, height, w, h, "sheet");
  const LanczosPlan plan = make_lanczos_plan(width, height, w, h);
  std::vector<std::uint8_t> out(std::size_t(h) * w * k_rgb_channels), mid;
  lanczos_into(rgb, plan, out.data(), mid, true);
  return out;
}

std::vector<std::uint8_t> fit_frames(const std::uint8_t* frames, int count, int width, int height, int w, int h) {
  if (count <= 0) throw std::invalid_argument("vae fit: frame count must be positive");
  check_dims(width, height, w, h, "frames");
  const std::size_t in_stride = std::size_t(height) * width * k_rgb_channels;
  const std::size_t out_stride = std::size_t(h) * w * k_rgb_channels;
  if (width == w && height == h) return std::vector<std::uint8_t>(frames, frames + std::size_t(count) * out_stride);
  const LanczosPlan plan = make_lanczos_plan(width, height, w, h);
  std::vector<std::uint8_t> out(std::size_t(count) * out_stride);
  const bool parallel_rows = (count == 1);
  parallel_for(count, [&](int f) {
    std::vector<std::uint8_t> mid;
    lanczos_into(frames + std::size_t(f) * in_stride, plan, out.data() + std::size_t(f) * out_stride, mid,
                 parallel_rows);
  });
  return out;
}

std::vector<std::uint8_t> fit_cover(const std::uint8_t* frames, int count, int width, int height, int w, int h) {
  if (count <= 0) throw std::invalid_argument("vae fit: frame count must be positive");
  check_dims(width, height, w, h, "cover");
  const std::size_t out_stride = std::size_t(h) * w * k_rgb_channels;
  if (width == w && height == h) return std::vector<std::uint8_t>(frames, frames + std::size_t(count) * out_stride);

  const auto [x, y] = cover_margins(width, height, w, h);
  const int cw = width - 2 * x, ch = height - 2 * y;
  const LanczosPlan plan = make_lanczos_plan(cw, ch, w, h);
  const std::size_t in_stride = std::size_t(height) * width * k_rgb_channels;
  const std::size_t crop_bytes = (x == 0 && y == 0) ? 0 : std::size_t(ch) * cw * k_rgb_channels;
  std::vector<std::uint8_t> out(std::size_t(count) * out_stride);
  const bool parallel_rows = (count == 1);
  parallel_for(count, [&](int f) {
    std::vector<std::uint8_t> cropped(crop_bytes), mid;
    const std::uint8_t* src = frames + std::size_t(f) * in_stride;
    if (crop_bytes > 0) {
      crop_into(src, width, x, y, cw, ch, cropped.data());
      src = cropped.data();
    }
    lanczos_into(src, plan, out.data() + std::size_t(f) * out_stride, mid, parallel_rows);
  });
  return out;
}

std::vector<std::uint8_t> fit_cover(const std::uint8_t* rgb, int width, int height, int w, int h) {
  return fit_cover(rgb, 1, width, height, w, h);
}

}

namespace tela::media {

namespace {
std::vector<std::uint8_t> resize_rgb8(Rgb8View input, ImageSize size, vae::Filter filter) {
  if (input.pixels.size() != rgb_elements(input.size)) throw std::runtime_error("Resize expects packed RGB pixels");
  std::vector<std::uint8_t> out(rgb_elements(size)), scratch;
  const auto plan = vae::make_lanczos_plan(input.size.w, input.size.h, size.w, size.h, filter);
  vae::lanczos_into(input.pixels.data(), plan, out.data(), scratch, false);
  return out;
}
}

std::vector<std::uint8_t> resize_lanczos(Rgb8View input, ImageSize size) {
  return resize_rgb8(input, size, vae::k_lanczos);
}

std::vector<std::uint8_t> resize_bilinear_aa(Rgb8View input, ImageSize size) {
  return resize_rgb8(input, size, vae::k_bilinear);
}

}
