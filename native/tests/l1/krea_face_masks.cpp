#include "check.h"
#include "core/sha256.h"
#include "engine/media.h"
#include "models/facemask/mask.h"
#include "models/krea/face.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <fstream>
#include <numeric>

namespace {

namespace fs = std::filesystem;
namespace face = h3::models::krea::face;
namespace fm = h3::models::facemask;
using h3::engine::PixelBox;
using h3::media::ImageSize;
using nlohmann::json;

json read_json(const fs::path& path) {
  std::ifstream file(path);
  check::require(file.good(), "Cannot read " + path.string());
  return json::parse(file);
}

template <class T>
std::vector<T> read_array(const fs::path& path, std::string_view dtype, std::size_t max_count) {
  std::ifstream file(path, std::ios::binary);
  std::array<unsigned char, 10> preamble{};
  file.read(reinterpret_cast<char*>(preamble.data()), preamble.size());
  check::require(file.good() && preamble[0] == 0x93 &&
                 std::string_view(reinterpret_cast<const char*>(preamble.data() + 1), 5) == "NUMPY" &&
                 preamble[6] == 1 && preamble[7] == 0, "Invalid NPY preamble in " + path.string());
  const int header_bytes = preamble[8] + 256 * preamble[9];
  std::string header(header_bytes, '\0');
  file.read(header.data(), header_bytes);
  const auto data_bytes = fs::file_size(path) - preamble.size() - header_bytes;
  check::require(file.good() && header.find("'fortran_order': False") != std::string::npos &&
                 header.find("'descr': '" + std::string(dtype) + "'") != std::string::npos &&
                 data_bytes % sizeof(T) == 0 && data_bytes / sizeof(T) <= max_count,
                 "Unexpected NPY dtype or size in " + path.string());
  std::vector<T> data(data_bytes / sizeof(T));
  file.read(reinterpret_cast<char*>(data.data()), data_bytes);
  check::require(file.good(), "Short read in " + path.string());
  return data;
}

std::vector<fm::Plane> persons(const fs::path& path, ImageSize size) {
  const auto area = std::size_t(size.h) * size.w;
  const auto pixels = read_array<std::uint8_t>(path, "|b1", area * 300);
  check::require(pixels.size() % area == 0, "Person masks must be frame-sized");
  std::vector<fm::Plane> result;
  for (std::size_t start = 0; start < pixels.size(); start += area)
    result.emplace_back(pixels.begin() + start, pixels.begin() + start + area);
  return result;
}

fm::Box read_box(const json& row) { return {row.at(0), row.at(1), row.at(2), row.at(3)}; }

std::vector<fm::Box> boxes(const json& mode) {
  std::vector<fm::Box> result;
  for (const auto& row : mode.at("face_nms_original_xyxy_conf_class")) result.push_back(read_box(row));
  std::ranges::stable_sort(result, {}, [](fm::Box b) { return b.x0 + b.x1; });
  return result;
}

struct Limits { double box_iou, mask_iou, soft_l1; };

Limits limits(const fs::path& root) {
  constexpr std::string_view sha = "fa36545af43595e19e31647231780cc08e150213b183b3a364f4a2a8f0f803b7";
  std::ifstream file(root / "bars/face-masks.json", std::ios::binary);
  check::require(file.good(), "Cannot open frozen Stage 4 mask bars");
  const std::string bytes{std::istreambuf_iterator<char>(file), {}};
  check::require(h3::Sha256::hex_of(bytes.data(), bytes.size()) == sha, "Stage 4 mask bars SHA-256 mismatch");
  const auto bars = json::parse(bytes).at("limits");
  return {bars.at("box_iou"), bars.at("mask_iou"), bars.at("soft_mask_l1")};
}

struct MaskScores { double iou, l1; };

MaskScores score(std::span<const float> actual, std::span<const float> expected) {
  check::require(actual.size() == expected.size() && !actual.empty(), "Mask sizes differ");
  int intersection = 0, total = 0;
  double error = 0.;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const bool have = actual[i] >= .5f, want = expected[i] >= .5f;
    intersection += have && want;
    total += have || want;
    error += std::abs(double(actual[i]) - expected[i]);
  }
  return {total ? double(intersection) / total : 1., error / double(actual.size())};
}

face::Geometry expected_geometry(const json& outputs, std::size_t slot) {
  const auto s = std::to_string(slot);
  return {{outputs.at("x_" + s), outputs.at("y_" + s), outputs.at("w_" + s), outputs.at("h_" + s)},
          {outputs.at("up_h_" + s), outputs.at("up_w_" + s)}};
}

bool exact(face::Geometry got, face::Geometry want) {
  const auto [x, y, w, h] = got.crop;
  const auto [qx, qy, qw, qh] = want.crop;
  return x == qx && y == qy && w == qw && h == qh && got.upscale == want.upscale;
}

bool check_mask(const fs::path& root, const json& mode, std::size_t slot, const std::vector<float>& actual,
                face::Geometry geometry, Limits bar) {
  const auto& outputs = mode.at("outputs");
  const auto want = expected_geometry(outputs, slot);
  if (!exact(geometry, want)) {
    const auto [x, y, w, h] = geometry.crop;
    const auto [qx, qy, qw, qh] = want.crop;
    std::printf("slot %zu geometry [%d,%d,%d,%d]/%dx%d != [%d,%d,%d,%d]/%dx%d\n", slot,
                x, y, w, h, geometry.upscale.w, geometry.upscale.h, qx, qy, qw, qh, want.upscale.w, want.upscale.h);
    return false;
  }
  const auto expected = read_array<float>(root / outputs.at("mask_" + std::to_string(slot)).get<std::string>(),
                                          "<f4", std::size_t(want.crop.w) * want.crop.h);
  const auto s = score(actual, expected);
  const bool pass = s.iou >= bar.mask_iou && s.l1 <= bar.soft_l1;
  std::printf("slot %zu mask_iou=%.9f soft_l1=%.9g %s\n", slot, s.iou, s.l1, pass ? "PASS" : "FAIL");
  return pass;
}

bool replay(const fs::path& root, const json& entry, const std::string& kind, Limits bar) {
  const auto& hw = entry.at("image_hw");
  const ImageSize frame{hw.at(0), hw.at(1)};
  const auto& mode = entry.at("modes").at(kind);
  const auto selected = fm::select(boxes(mode), entry.at("count"));
  check::require(selected.size() == mode.at("selected_xyxy").size(), "Face count differs from CPU reference");
  const auto people = kind == "parse" ? persons(root / mode.at("person_retina_masks").get<std::string>(), frame)
                                      : std::vector<fm::Plane>{};
  bool pass = true;
  for (std::size_t i = 0; i < selected.size(); ++i) {
    const auto box = selected[i];
    check::require(box == read_box(mode.at("selected_xyxy").at(i)), "Selected face box differs from CPU reference");
    const auto geometry = face::geometry({box.x0, box.y0, box.x1, box.y1}, frame);
    std::vector<float> actual;
    if (kind == "parse") {
      const auto path = root / mode.at("parse_labels").at(i).get<std::string>();
      const auto labels = read_array<std::int64_t>(path, "<i8", std::size_t(frame.w) * frame.h);
      actual = fm::parse(selected, i, frame, geometry.crop, fm::Plane(labels.begin(), labels.end()), people);
    } else {
      actual = fm::ellipse(selected, i, frame, geometry.crop);
    }
    pass = check_mask(root, mode, i, actual, geometry, bar) && pass;
  }
  return pass;
}

void check_replay(const fs::path& root, const std::string& requested) {
  const auto bar = limits(root);
  const auto reference = read_json(root / "cpu/run.json");
  bool pass = true;
  int evaluated = 0;
  for (const auto& [id, entry] : reference.at("cases").items()) {
    if (!requested.empty() && requested != id) continue;
    for (const std::string kind : {"ellipse", "parse"}) {
      std::printf("%s %s\n", id.c_str(), kind.c_str());
      pass = replay(root / "cpu", entry, kind, bar) && pass;
      ++evaluated;
    }
  }
  check::require(evaluated > 0, "No Stage 4 CPU replay cases selected");
  for (const auto& [id, mismatch] : reference.at("count_mismatches").items()) {
    const auto& mode = reference.at("cases").at(id).at("modes").at(mismatch.at("mode").get<std::string>());
    check::require(check::error_of([&] { fm::select(boxes(mode), mismatch.at("count")); }) == mismatch.at("message").get<std::string>(),
                   "Count mismatch text differs for " + id);
  }
  check::require(pass, "Stage 4 postprocessing exceeded the frozen bars");
}

double box_iou(fm::Box a, fm::Box b) {
  const double intersection = std::max(0., std::min(a.x1, b.x1) - std::max(a.x0, b.x0)) *
                              std::max(0., std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
  return intersection / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - intersection);
}

fm::Assets model_assets() {
  return {check::model(fs::path("facemask") / fm::k_face_file), check::model(fs::path("facemask") / fm::k_person_file),
          check::model(fs::path("facemask") / fm::k_parser_file)};
}

h3::engine::Picture read_frame(const fs::path& root, const std::string& id) {
  const auto cases = read_json(root / "manifest.json").at("cases");
  const auto entry = std::ranges::find_if(cases, [&](const auto& c) { return c.at("id") == id; });
  check::require(entry != cases.end(), "Unknown Stage 4 case: " + id);
  auto path = root / entry->at("input").get<std::string>();
  if (id == "two-faces") path.replace_filename("image.rgb8.png");
  const auto frame = h3::engine::read_picture(path);
  const auto want = entry->at("rgb8_sha256").get<std::string>();
  check::require(h3::Sha256::hex_of(frame.rgb.data(), frame.rgb.size()) == want, "Decoded RGB8 differs from Stage 4 oracle");
  return frame;
}

void check_native(const fs::path& root, const std::string& id, std::string_view mode_name) {
  const auto reference = read_json(root / "cpu/run.json");
  const auto frame = read_frame(root, id);
  const auto input = h3::media::Rgb8View{frame.rgb, {frame.height, frame.width}};
  const auto assets = model_assets();
  if (mode_name == "mismatch") {
    const auto mismatch = reference.at("count_mismatches").at(id);
    const auto error = check::error_of([&] { face::masks(input, mismatch.at("count"), fm::Mode::parse, assets, {0, 0, nullptr}); });
    check::require(error == mismatch.at("message").get<std::string>(), "Count mismatch text differs: " + error);
    return;
  }
  check::require(mode_name == "ellipse" || mode_name == "parse", "Expected parse, ellipse or mismatch");
  const auto mode = mode_name == "parse" ? fm::Mode::parse : fm::Mode::ellipse;
  const auto bar = limits(root);
  const auto entry = reference.at("cases").at(id);
  const auto expected = entry.at("modes").at(mode_name);
  const auto start = std::chrono::steady_clock::now();
  const auto actual = face::masks(input, entry.at("count"), mode, assets, {0, 0, nullptr});
  const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("%s %.*s mask_ms=%.3f\n", id.c_str(), int(mode_name.size()), mode_name.data(), ms);
  check::require(actual.size() == expected.at("selected_xyxy").size(), "Native face mask count differs from oracle");
  bool pass = true;
  for (std::size_t slot = 0; slot < actual.size(); ++slot) {
    const auto& mask = actual[slot];
    const auto got = mask.detection, want = read_box(expected.at("selected_xyxy").at(slot));
    const auto iou = box_iou(got, want);
    std::printf("slot %zu box_iou=%.10f xyxy=[%.6f,%.6f,%.6f,%.6f] expected=[%.6f,%.6f,%.6f,%.6f]\n", slot, iou,
                got.x0, got.y0, got.x1, got.y1, want.x0, want.y0, want.x1, want.y1);
    pass = check_mask(root / "cpu", expected, slot, mask.alpha, mask.geometry, bar) && iou >= bar.box_iou && pass;
  }
  check::require(pass, "Stage 4 native masks exceeded the frozen bars");
}

}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 4 && std::string_view(argv[1]) == "--native")
    return check::run("Krea Stage 4 native", [&] { check_native(check::data("goldens/krea/stage4"), argv[2], argv[3]); });
  return check::run("Krea Stage 4 CPU intermediates", [&] {
    check_replay(check::data("goldens/krea/stage4"), argc > 1 ? argv[1] : "");
  });
}
