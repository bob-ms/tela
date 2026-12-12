#include "check.h"
#include "core/sha256.h"
#include "engine/image_edit_parse.h"
#include "engine/media.h"
#include "models/facemask/mask.h"
#include "models/krea/face.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>

namespace {

namespace fs = std::filesystem;
namespace face = tela::models::krea::face;
namespace fm = tela::models::facemask;
namespace engine = tela::engine;
using engine::PixelBox;
using tela::media::ImageSize;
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
  for (const auto& row : mode.at("detected_xyxy")) result.push_back(read_box(row));
  return result;
}

struct Limits { double box_iou, mask_iou, soft_l1; };

Limits limits(const fs::path& root) {
  constexpr std::string_view sha = "2b70603ae8bcd1e64916db6d6a1d15bd428895abb3c701b08168dafe5bb706a6";
  std::ifstream file(root / "bars/face-masks.json", std::ios::binary);
  check::require(file.good(), "Cannot open frozen Stage 4b mask bars");
  const std::string bytes{std::istreambuf_iterator<char>(file), {}};
  check::require(tela::Sha256::hex_of(bytes.data(), bytes.size()) == sha, "Stage 4b mask bars SHA-256 mismatch");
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

face::Geometry expected_geometry(const json& face) {
  return {{face.at("x"), face.at("y"), face.at("w"), face.at("h")}, {face.at("up_h"), face.at("up_w")}};
}

bool exact(face::Geometry got, face::Geometry want) {
  const auto [x, y, w, h] = got.crop;
  const auto [qx, qy, qw, qh] = want.crop;
  return x == qx && y == qy && w == qw && h == qh && got.upscale == want.upscale;
}

bool check_mask(const fs::path& root, const json& expected, std::size_t slot, const face::Mask& actual, Limits bar) {
  const auto want = expected_geometry(expected);
  const auto geometry = actual.geometry;
  if (!exact(geometry, want)) {
    const auto [x, y, w, h] = geometry.crop;
    const auto [qx, qy, qw, qh] = want.crop;
    std::printf("slot %zu geometry [%d,%d,%d,%d]/%dx%d != [%d,%d,%d,%d]/%dx%d\n", slot,
                x, y, w, h, geometry.upscale.w, geometry.upscale.h, qx, qy, qw, qh, want.upscale.w, want.upscale.h);
    return false;
  }
  const auto expected_alpha = read_array<float>(root / expected.at("mask").get<std::string>(),
                                               "<f4", std::size_t(want.crop.w) * want.crop.h);
  const auto s = score(actual.alpha, expected_alpha);
  const bool pass = s.iou >= bar.mask_iou && s.l1 <= bar.soft_l1;
  std::printf("slot %zu mask_iou=%.9f soft_l1=%.9g %s\n", slot, s.iou, s.l1, pass ? "PASS" : "FAIL");
  return pass;
}

engine::FaceMaskOptions options_of(const json& call, std::string_view mode) {
  engine::FaceMaskOptions options{.mode = mode == "parse" ? engine::FaceMaskMode::parse : engine::FaceMaskMode::ellipse,
                                  .allow_fewer = call.at("allow_fewer")};
  for (const auto& r : call.at("regions")) options.regions.push_back({r.at(0), r.at(1), r.at(2), r.at(3)});
  return options;
}

bool counted_error(std::string_view got, const json& mode) {
  const auto& want = mode.at("error").at("message").get_ref<const std::string&>();
  std::printf("count error %s: %.*s\n", got == want ? "PASS" : "FAIL", int(got.size()), got.data());
  return got == want;
}

void check_slots(const json& mode, const engine::FaceMaskReport& report) {
  const auto& extra = mode.at("extra_faces");
  check::require(report.extra_faces == (extra.is_null() ? 0 : extra.get<int>()), "Extra face count differs from oracle");
  const auto& expected = mode.at("selected_xyxy");
  std::vector<std::size_t> found;
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (!expected[i].is_null()) found.push_back(i);
  check::require(report.face_slots == found, "Found and missing slots differ from oracle");
  std::printf("slots=%zu missing=%zu extraFaces=%d PASS\n", found.size(), expected.size() - found.size(), report.extra_faces);
}

void check_exclusive(const face::Mask& first, const face::Mask& second) {
  const auto a = first.geometry.crop, b = second.geometry.crop;
  for (int y = std::max(a.y, b.y); y < std::min(a.y + a.h, b.y + b.h); ++y)
    for (int x = std::max(a.x, b.x); x < std::min(a.x + a.w, b.x + b.w); ++x) {
      const auto i = std::size_t(y - a.y) * a.w + x - a.x;
      const auto j = std::size_t(y - b.y) * b.w + x - b.x;
      if (first.alpha[i] > 0.f && second.alpha[j] > 0.f) throw std::runtime_error("Native alpha overlap in frame coordinates");
    }
}

bool score_replay(const fs::path& root, const json& mode, ImageSize frame, const engine::FaceMaskOptions& options,
                  const fm::Selection& selected, Limits bar) {
  const auto& expected = mode.at("selected_xyxy");
  check::require(selected.slots.size() == expected.size(), "Face slot count differs from CPU reference");
  engine::FaceMaskReport report{{}, selected.extra_faces};
  std::vector<fm::Box> kept;
  std::vector<face::Mask> fitted;
  std::vector<PixelBox> crops;
  for (std::size_t i = 0; i < selected.slots.size(); ++i) {
    if (!selected.slots[i]) continue;
    const auto box = *selected.slots[i];
    check::require(!expected[i].is_null() && box == read_box(expected[i]), "Selected face box differs from CPU reference");
    const auto g = face::geometry({box.x0, box.y0, box.x1, box.y1}, frame, options.target, options.max_mp);
    fitted.push_back({box, g, {}});
    kept.push_back(box);
    crops.push_back(g.crop);
    report.face_slots.push_back(i);
  }
  check_slots(mode, report);
  std::vector<fm::Plane> people, labels;
  if (options.mode == engine::FaceMaskMode::parse && !kept.empty()) {
    people = persons(root / mode.at("person_retina_masks").get<std::string>(), frame);
    for (const auto& path : mode.at("parse_labels")) {
      const auto tap = read_array<std::int64_t>(root / path.get<std::string>(), "<i8", std::size_t(frame.w) * frame.h);
      labels.emplace_back(tap.begin(), tap.end());
    }
  }
  auto alpha = fm::rasterize(kept, frame, crops, options.mode, labels, people);
  bool pass = true;
  for (std::size_t i = 0; i < fitted.size(); ++i) {
    fitted[i].alpha = std::move(alpha[i]);
    const auto slot = report.face_slots[i];
    pass = check_mask(root, mode.at("faces").at(slot), slot, fitted[i], bar) && pass;
  }
  if (fitted.size() == 2) check_exclusive(fitted[0], fitted[1]);
  return pass;
}

bool replay(const fs::path& root, ImageSize frame, const json& call, std::string_view kind, Limits bar) {
  const auto& mode = call.at("modes").at(kind);
  const int count = call.at("count");
  if (mode.at("status") == "error" && mode.at("detected_xyxy").is_null()) {
    const json character{{"lora", "None"}, {"prompt", "p"}, {"strength", 0}, {"denoise", 0}, {"face_reference", false}};
    const json request{{"characters", std::vector<json>(count, character)}, {"face_masks", {{"regions", call.at("regions")}}}};
    const auto error = check::error_of([&] { engine::parse_edits(request, frame.w, 1); });
    check::require(error.starts_with("face_masks.regions"), "Invalid region request must be rejected before detection");
    return true;
  }
  const auto options = options_of(call, kind);
  const auto detected = boxes(mode);
  const auto selection = [&] { return fm::select(detected, count, frame, options); };
  if (mode.at("status") == "error") return counted_error(check::error_of(selection), mode);
  return score_replay(root, mode, frame, options, selection(), bar);
}

void check_replay(const fs::path& root, std::string_view requested) {
  const auto bar = limits(root);
  const auto reference = read_json(root / "cpu/run.json");
  bool pass = true;
  int evaluated = 0;
  for (const auto& [id, entry] : reference.at("cases").items()) {
    if (!requested.empty() && requested != id) continue;
    const auto& hw = entry.at("image_hw");
    const ImageSize frame{hw.at(0), hw.at(1)};
    for (const auto& [name, call] : entry.at("calls").items()) {
      for (const std::string_view kind : {"ellipse", "parse"}) {
        std::printf("%s %s %.*s\n", id.c_str(), name.c_str(), int(kind.size()), kind.data());
        pass = replay(root / "cpu", frame, call, kind, bar) && pass;
        ++evaluated;
      }
    }
  }
  check::require(evaluated > 0, "No Stage 4b CPU replay cases selected");
  check::require(pass, "Stage 4b CPU replay differed from the oracle");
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

tela::engine::Picture read_frame(const fs::path& root, const std::string& id) {
  const auto cases = read_json(root / "manifest.json").at("cases");
  const auto entry = std::ranges::find_if(cases, [&](const auto& c) { return c.at("id") == id; });
  check::require(entry != cases.end(), "Unknown Stage 4b case: " + id);
  auto path = root / entry->at("input").get<std::string>();
  if (id == "two-faces") path.replace_filename("image.rgb8.png");
  const auto frame = tela::engine::read_picture(path);
  const auto want = entry->at("rgb8_sha256").get<std::string>();
  check::require(tela::Sha256::hex_of(frame.rgb.data(), frame.rgb.size()) == want, "Decoded RGB8 differs from Stage 4b oracle");
  return frame;
}

void check_native(const fs::path& root, const std::string& id, std::string_view kind, std::string_view name) {
  check::require(kind == "ellipse" || kind == "parse", "Expected parse or ellipse");
  const auto reference = read_json(root / "cpu/run.json");
  const auto& call = reference.at("cases").at(id).at("calls").at(name);
  const auto& expected = call.at("modes").at(kind);
  const auto frame = read_frame(root, id);
  const auto input = tela::media::Rgb8View{frame.rgb, {frame.height, frame.width}};
  const auto assets = model_assets();
  const auto options = options_of(call, kind);
  const auto render = [&] { return face::masks(input, call.at("count"), options, assets, {0, 0, nullptr}); };
  if (expected.at("status") == "error") {
    check::require(counted_error(check::error_of(render), expected), "Native count error differs from oracle");
    return;
  }
  const auto bar = limits(root);
  const auto start = std::chrono::steady_clock::now();
  const auto actual = render();
  const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("%s %.*s %.*s mask_ms=%.3f\n", id.c_str(), int(name.size()), name.data(), int(kind.size()), kind.data(), ms);
  check::require(actual.slots.size() == expected.at("selected_xyxy").size(), "Native face slot count differs from oracle");
  check_slots(expected, actual.report);
  bool pass = true;
  for (const auto slot : actual.report.face_slots) {
    const auto& mask = actual.slots.at(slot).value();
    const auto want = read_box(expected.at("selected_xyxy").at(slot));
    const auto iou = box_iou(mask.detection, want);
    std::printf("slot %zu box_iou=%.12f\n", slot, iou);
    pass = check_mask(root / "cpu", expected.at("faces").at(slot), slot, mask, bar) && iou >= bar.box_iou && pass;
  }
  if (actual.report.face_slots.size() == 2) check_exclusive(*actual.slots[0], *actual.slots[1]);
  check::require(pass, "Stage 4b native masks exceeded the frozen bars");
}

}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if ((argc == 4 || argc == 5) && std::string_view(argv[1]) == "--native")
    return check::run("Krea Stage 4b native", [&] {
      check_native(check::data("goldens/krea/stage4b"), argv[2], argv[3], argc == 5 ? argv[4] : "legacy");
    });
  return check::run("Krea Stage 4b CPU intermediates", [&] {
    check_replay(check::data("goldens/krea/stage4b"), argc > 1 ? argv[1] : "");
  });
}
