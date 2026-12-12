#include "serve/internal.h"

#include "core/log.h"
#include "core/os.h"
#include "engine/options.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::serve_detail::refmods {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr std::size_t k_max_id_chars = 64;
constexpr std::size_t k_max_sources = 256;
constexpr std::uint64_t k_bake_free_mb = 16384;
constexpr double k_max_megapixels = 16.0;
constexpr std::string_view k_extension = ".safetensors";
constexpr std::string_view k_id_pattern = "^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$";

struct Bake {
  std::string id;
  bool overwrite = false;
  engine::RefModBuild build;
};

bool is_ascii_alnum(char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

std::string slug(std::string_view id) {
  const bool ok = !id.empty() && id.size() <= k_max_id_chars && is_ascii_alnum(id.front()) &&
                  std::ranges::all_of(id, [](char c) { return is_ascii_alnum(c) || c == '.' || c == '_' || c == '-'; });
  if (!ok) throw BadRequest("'id' must match " + std::string(k_id_pattern), "id", 400, "invalid_value");
  return std::string(id);
}

fs::path directory(const ServerCore& s) {
  if (s.backend.models_dir.empty()) throw std::runtime_error("refmods: the server has no models directory");
  return s.backend.models_dir / "refmods";
}

fs::path file_of(const ServerCore& s, const std::string& id) {
  return directory(s) / (id + std::string(k_extension));
}

std::string_view kind_label(engine::RefModKind kind) noexcept {
  if (kind == engine::RefModKind::audio) return "audio";
  return kind == engine::RefModKind::video ? "video" : "image";
}

std::int64_t mtime_unix(const fs::path& path) {
  const auto sys = std::chrono::file_clock::to_sys(fs::last_write_time(path));
  return std::chrono::duration_cast<std::chrono::seconds>(sys.time_since_epoch()).count();
}

Json summarize(const std::string& id, const fs::path& path) {
  const engine::RefModInfo info = engine::describe_refmod(path);
  Json members = Json::array();
  for (const engine::RefModMember& m : info.members)
    members.push_back({{"kind", std::string(kind_label(m.kind))}, {"name", m.name}, {"t", m.t}, {"h", m.h}, {"w", m.w},
                       {"tokens", m.tokens}});
  return {{"id", id}, {"name", info.name}, {"concept_type", info.concept_type}, {"description", info.description},
          {"format", "v" + std::to_string(info.format_version)}, {"bytes", fs::file_size(path)},
          {"tokens", info.tokens}, {"created_at", mtime_unix(path)}, {"members", std::move(members)}};
}

std::optional<std::string> listed_id(const fs::directory_entry& entry) {
  std::error_code ec;
  if (!entry.is_regular_file(ec)) return std::nullopt;
  const std::string name = entry.path().filename().string();
  if (name.starts_with('.') || !name.ends_with(k_extension) || name.size() == k_extension.size()) return std::nullopt;
  return name.substr(0, name.size() - k_extension.size());
}

std::string take_string(const Json& j, const char* key, std::string fallback) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) return fallback;
  if (!it->is_string()) throw BadRequest("'" + std::string(key) + "' must be a string", key);
  return it->get<std::string>();
}

double take_number(const Json& j, const char* key, double fallback, double lo, double hi, const std::string& param) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) return fallback;
  const double v = it->is_number() ? it->get<double>() : std::nan("");
  if (!std::isfinite(v) || v < lo || v > hi)
    throw BadRequest(std::format("'{}' must be a number in [{}, {}]", param, lo, hi), param);
  return v;
}

engine::RefModKind infer_kind(const fs::path& path) {
  const std::string ext = ascii_lower(path.extension().string());
  for (std::string_view v : {".mp4", ".mov", ".mkv", ".webm"})
    if (ext == v) return engine::RefModKind::video;
  for (std::string_view a : {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"})
    if (ext == a) return engine::RefModKind::audio;
  return engine::RefModKind::image;
}

engine::RefModKind parse_kind(const Json& src, const fs::path& path, const std::string& param) {
  const std::string kind = ascii_lower(take_string(src, "kind", ""));
  if (kind.empty()) return infer_kind(path);
  if (kind == "image") return engine::RefModKind::image;
  if (kind == "video") return engine::RefModKind::video;
  if (kind == "audio") return engine::RefModKind::audio;
  throw BadRequest("'" + param + ".kind' must be image, video or audio", param + ".kind");
}

engine::RefModSource parse_source(const ServerCore& s, const Json& src, std::size_t index) {
  const std::string param = "sources[" + std::to_string(index) + "]";
  if (!src.is_object()) throw BadRequest("'" + param + "' must be an object", param);
  const fs::path path = take_string(src, "path", "");
  if (path.empty() || !path.is_absolute())
    throw BadRequest("'" + param + ".path' must be an absolute server path", param + ".path");
  if (!s.backend.allow_local_paths)
    throw BadRequest("source paths need the server's --allow-local-paths", param + ".path", 403, "local_paths_disabled");
  std::error_code ec;
  if (!fs::is_regular_file(path, ec))
    throw BadRequest("source not found: " + path.string(), param + ".path", 400, "source_not_found");
  const engine::RefModKind kind = parse_kind(src, path, param);
  const double mp_default = kind == engine::RefModKind::video ? 0.28 : 1.0;
  const double mp = take_number(src, "megapixels", mp_default, 1e-3, k_max_megapixels, param + ".megapixels");
  return {kind, path, mp};
}

Dtype parse_dtype(const Json& j) {
  const std::string v = ascii_lower(take_string(j, "dtype", "f16"));
  if (v == "f16" || v == "fp16") return Dtype::f16;
  if (v == "f32" || v == "fp32") return Dtype::f32;
  if (v == "bf16") return Dtype::bf16;
  throw BadRequest("'dtype' must be f16, f32 or bf16", "dtype");
}

float parse_retention(const Json& j) {
  const auto it = j.find("retention");
  if (it != j.end() && it->is_string()) {
    if (const auto preset = engine::parse_refmod_retention(it->get<std::string>())) return *preset;
    throw BadRequest("'retention' preset is unknown", "retention");
  }
  return float(take_number(j, "retention", 1.0, 0.0, 1.0, "retention"));
}

Bake parse_bake(const ServerCore& s, const Json& j) {
  Bake bake;
  if (!j.contains("id") || !j["id"].is_string()) throw BadRequest("missing required string field 'id'", "id");
  bake.id = slug(j["id"].get<std::string>());
  if (const auto it = j.find("overwrite"); it != j.end() && !it->is_null()) {
    if (!it->is_boolean()) throw BadRequest("'overwrite' must be a boolean", "overwrite");
    bake.overwrite = it->get<bool>();
  }
  const auto sources = j.find("sources");
  if (sources == j.end() || !sources->is_array() || sources->empty() || sources->size() > k_max_sources)
    throw BadRequest("'sources' must be an array of 1.." + std::to_string(k_max_sources) + " objects", "sources");
  engine::RefModBuild& b = bake.build;
  for (std::size_t i = 0; i < sources->size(); ++i) b.sources.push_back(parse_source(s, (*sources)[i], i));
  b.name = take_string(j, "name", bake.id);
  if (b.name.empty()) b.name = bake.id;
  b.concept_type = take_string(j, "concept_type", "generic");
  if (b.concept_type.empty()) b.concept_type = "generic";
  b.description = take_string(j, "description", "");
  b.dtype = parse_dtype(j);
  b.retention = parse_retention(j);
  b.max_frames = int(take_number(j, "max_frames", 121, 0, 100000, "max_frames"));
  b.max_seconds = take_number(j, "max_seconds", 15.0, 0.1, 3600.0, "max_seconds");
  b.options = s.backend.refmod_options;
  return bake;
}

void require_absent(const fs::path& path, const std::string& id) {
  std::error_code ec;
  if (fs::exists(path, ec))
    throw BadRequest("refmod already exists: " + id + " (pass \"overwrite\": true to replace it)", "id", 409, "conflict");
}

void clear_vram(ServerCore& s) {
  if (!s.backend.vram_mb || !s.backend.free_vram) return;
  const auto [free_mb, total_mb] = s.backend.vram_mb();
  if (total_mb == 0 || free_mb >= k_bake_free_mb) return;
  const FreedVram after = s.backend.free_vram(false);
  log("serve", std::format("refmod bake parked weights vram_free_mb={}->{}", free_mb, after.free_mb));
}

engine::RefModSummary build(const ServerCore& s, const engine::RefModBuild& b) {
  return s.backend.build_refmod ? s.backend.build_refmod(b) : engine::build_refmod(b);
}

}

void list(ServerCore& s, httplib::Response& res) {
  std::vector<std::pair<std::string, fs::path>> found;
  const fs::path dir = directory(s);
  std::error_code ec;
  if (fs::is_directory(dir, ec)) {
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec))
      if (auto id = listed_id(entry)) found.emplace_back(std::move(*id), entry.path());
    if (ec) throw std::runtime_error("refmods: cannot list " + dir.string() + ": " + ec.message());
  }
  std::ranges::sort(found);
  Json data = Json::array();
  for (const auto& [id, path] : found) {
    try { data.push_back(summarize(id, path)); }
    catch (const std::exception& e) { log("serve", std::format("refmod skipped id={} error={}", id, e.what())); }
  }
  send_json(res, 200, {{"object", "list"}, {"data", std::move(data)}});
}

void show(ServerCore& s, httplib::Response& res, std::string_view id_in) {
  const std::string id = slug(id_in);
  const fs::path path = file_of(s, id);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) { send_json(res, 404, openai_error(404, "refmod not found: " + id, "id")); return; }
  send_json(res, 200, summarize(id, path));
}

void create(ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  check_serving_ready(s);
  Bake bake = parse_bake(s, parse_json_object(req.body));
  const fs::path dir = directory(s);
  const fs::path final_path = file_of(s, bake.id);
  if (!bake.overwrite) require_absent(final_path, bake.id);
  fs::create_directories(dir);

  std::lock_guard lane(s.render_lane);
  if (!bake.overwrite) require_absent(final_path, bake.id);
  clear_vram(s);
  ArtifactFile partial(dir / ("." + bake.id + "." + std::to_string(random_seed()) + ".partial" + std::string(k_extension)));
  bake.build.output = partial.path.string();
  const engine::RefModSummary summary = build(s, bake.build);
  os::atomic_replace(partial.path, final_path);
  partial.path.clear();
  Json body = summarize(bake.id, final_path);
  body["elapsed_ms"] = summary.elapsed_ms;
  send_json(res, 201, body);
}

void remove(ServerCore& s, httplib::Response& res, std::string_view id_in) {
  const std::string id = slug(id_in);
  const fs::path path = file_of(s, id);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) { send_json(res, 404, openai_error(404, "refmod not found: " + id, "id")); return; }
  if (!fs::remove(path, ec) || ec)
    throw std::runtime_error("refmods: cannot delete " + path.string() + (ec ? ": " + ec.message() : std::string{}));
  send_json(res, 200, {{"id", id}, {"object", "refmod.deleted"}, {"deleted", true}});
}

}
