#include "check.h"
#include "engine/options.h"
#include "models/h3/config.h"
#include "models/h3/refmod.h"
#include "serve.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace refmod = tela::refmod;
namespace engine = tela::engine;
namespace cli = tela::cli;
using check::require;
using Json = nlohmann::json;

refmod::Item make_item(refmod::Kind kind, int t, int h, int w, std::string name) {
  refmod::Item item;
  item.kind = kind, item.t = t, item.h = h, item.w = w, item.name = std::move(name);
  const std::size_t floats = kind == refmod::Kind::audio
                                 ? std::size_t(tela::model::audio_in) * tela::model::audio_streams * t
                                 : std::size_t(tela::model::latent_channels) * t * h * w;
  item.latent.assign(floats, 0.25f);
  return item;
}

refmod::Item item_for(const engine::RefModSource& src) {
  if (src.kind == engine::RefModKind::audio) return make_item(refmod::Kind::audio, 5, 0, 0, src.path.stem().string());
  if (src.kind == engine::RefModKind::video) return make_item(refmod::Kind::video, 3, 4, 6, src.path.stem().string());
  return make_item(refmod::Kind::image, 1, 4, 4, src.path.stem().string());
}

int sum_tokens(const std::vector<refmod::Item>& items) {
  int total = 0;
  for (const refmod::Item& i : items) total += i.token_count();
  return total;
}

struct FakeBaker {
  std::mutex mu;
  std::vector<engine::RefModBuild> seen;
  std::atomic<bool> fail{false};

  engine::RefModSummary operator()(const engine::RefModBuild& req) {
    {
      std::lock_guard lk(mu);
      seen.push_back(req);
    }
    if (fail.load()) throw std::runtime_error("vae exploded");
    std::vector<refmod::Item> items;
    for (const engine::RefModSource& src : req.sources) {
      refmod::Item item = item_for(src);
      item.description = req.description, item.concept_type = req.concept_type, item.retention = req.retention;
      items.push_back(std::move(item));
    }
    if (items.size() == 1) items[0].name = req.name;
    refmod::save(req.output, items, req.name, req.dtype);
    return {req.output, items.size() == 1 ? 4 : 5, int(items.size()), sum_tokens(items), req.dtype, 12.5};
  }
};

struct Vram {
  std::atomic<std::uint64_t> free_mb{30000};
  std::atomic<int> parks{0};
};

void write_fixtures(const fs::path& dir) {
  std::vector<refmod::Item> alpha = {make_item(refmod::Kind::image, 1, 8, 8, "Alpha")};
  alpha[0].description = "single view", alpha[0].concept_type = "character";
  refmod::save(dir / "alpha.safetensors", alpha, {}, tela::Dtype::f16);

  std::vector<refmod::Item> beta = {make_item(refmod::Kind::image, 1, 4, 4, "face"),
                                    make_item(refmod::Kind::video, 3, 4, 6, "turn"),
                                    make_item(refmod::Kind::audio, 5, 0, 0, "voice")};
  beta[0].description = "first member", beta[0].concept_type = "style";
  refmod::save(dir / "beta.safetensors", beta, "Beta Bundle", tela::Dtype::f32);

  check::write_text(dir / "corrupt.safetensors", "not a safetensors file");
  check::write_text(dir / ".gamma.123.partial.safetensors", "partial");
  check::write_text(dir / "notes.txt", "ignored");
}

Json body_of(const httplib::Result& r, int status, const std::string& label) {
  require(r != nullptr, label + ": no response");
  require(r->status == status, label + ": expected " + std::to_string(status) + ", got " + std::to_string(r->status) +
                                   " " + r->body);
  return Json::parse(r->body);
}

void require_error(const httplib::Result& r, int status, const std::string& param, const std::string& label) {
  const Json j = body_of(r, status, label);
  require(j["error"]["param"] == param, label + ": expected param " + param + ", got " + j["error"]["param"].dump());
}

httplib::Result post(httplib::Client& c, const Json& body) { return c.Post("/v1/refmods", body.dump(), "application/json"); }

void test_list_and_show(httplib::Client& c, const fs::path& dir) {
  require(body_of(c.Get("/v1/refmods"), 200, "empty list")["data"].empty(), "missing refmods dir lists nothing");
  fs::create_directories(dir);
  write_fixtures(dir);

  const Json list = body_of(c.Get("/v1/refmods"), 200, "list");
  require(list["object"] == "list", "list object");
  const Json& data = list["data"];
  require(data.size() == 2 && data[0]["id"] == "alpha" && data[1]["id"] == "beta",
          "list holds the readable refmods sorted by id: " + data.dump());

  const Json& a = data[0];
  require(a["name"] == "Alpha" && a["format"] == "v4" && a["concept_type"] == "character" &&
              a["description"] == "single view",
          "v4 metadata: " + a.dump());
  require(a["bytes"] == fs::file_size(dir / "alpha.safetensors") && a["created_at"].get<std::int64_t>() > 0, "v4 file facts");
  require(a["tokens"] == 16 && a["members"].size() == 1 && a["members"][0]["kind"] == "image" &&
              a["members"][0]["h"] == 8 && a["members"][0]["w"] == 8 && a["members"][0]["t"] == 1,
          "v4 member shape: " + a.dump());

  const Json& b = data[1];
  const int beta_tokens = refmod::token_count(refmod::Kind::image, 1, 4, 4) +
                          refmod::token_count(refmod::Kind::video, 3, 4, 6) +
                          refmod::token_count(refmod::Kind::audio, 5, 0, 0);
  require(b["format"] == "v5" && b["name"] == "Beta Bundle" && b["tokens"] == beta_tokens, "v5 bundle: " + b.dump());
  require(b["description"] == "first member" && b["concept_type"] == "style", "bundle falls back to its first member");
  require(b["members"].size() == 3 && b["members"][1]["kind"] == "video" && b["members"][1]["t"] == 3 &&
              b["members"][1]["w"] == 6 && b["members"][2]["kind"] == "audio" &&
              b["members"][2]["tokens"] == refmod::token_count(refmod::Kind::audio, 5, 0, 0),
          "v5 members: " + b["members"].dump());

  require(body_of(c.Get("/v1/refmods/beta"), 200, "show")["id"] == "beta", "show one refmod");
  require_error(c.Get("/v1/refmods/missing"), 404, "id", "show missing");
  require(body_of(c.Get("/v1/refmods/..%2Falpha"), 404, "show traversal")["error"]["code"] == "not_found",
          "an id that decodes to more than one path segment matches no route");
}

Json source(const fs::path& p) { return {{"path", p.string()}}; }

void test_create_validation(httplib::Client& c, const fs::path& src) {
  const Json ok_sources = Json::array({source(src / "0.png")});
  for (const char* bad : {"", "../x", "a/b", "-x", ".hidden", "a b", "x\\y"})
    require_error(post(c, {{"id", bad}, {"sources", ok_sources}}), 400, "id", std::string("bad id '") + bad + "'");
  require_error(post(c, {{"id", std::string(65, 'a')}, {"sources", ok_sources}}), 400, "id", "65-char id");
  require_error(post(c, {{"sources", ok_sources}}), 400, "id", "missing id");
  require_error(post(c, {{"id", "x"}}), 400, "sources", "missing sources");
  require_error(post(c, {{"id", "x"}, {"sources", Json::array()}}), 400, "sources", "empty sources");
  require_error(post(c, {{"id", "x"}, {"sources", Json::array({{{"path", "rel.png"}}})}}), 400, "sources[0].path",
                "relative path");
  require_error(post(c, {{"id", "x"}, {"sources", Json::array({source(src / "nope.png")})}}), 400, "sources[0].path",
                "missing source");
  require_error(post(c, {{"id", "x"}, {"sources", Json::array({{{"path", (src / "0.png").string()}, {"kind", "midi"}}})}}),
                400, "sources[0].kind", "bad kind");
  require_error(
      post(c, {{"id", "x"}, {"sources", Json::array({{{"path", (src / "0.png").string()}, {"megapixels", -1}}})}}), 400,
      "sources[0].megapixels", "negative megapixels");
  require_error(post(c, {{"id", "x"}, {"dtype", "int8"}, {"sources", ok_sources}}), 400, "dtype", "bad dtype");
  require_error(post(c, {{"id", "x"}, {"overwrite", "yes"}, {"sources", ok_sources}}), 400, "overwrite", "bad overwrite");
  require_error(post(c, {{"id", "alpha"}, {"sources", ok_sources}}), 409, "id", "existing id without overwrite");
  (void)body_of(c.Post("/v1/refmods", "[1]", "application/json"), 400, "non-object body");
}

void test_create(httplib::Client& c, const fs::path& dir, const fs::path& src, FakeBaker& baker, Vram& vram) {
  vram.free_mb = 2000;
  const Json req = {{"id", "mercy"},
                    {"name", "Mercy"},
                    {"concept_type", "character"},
                    {"description", "Blonde woman with high ponytail"},
                    {"sources", Json::array({source(src / "0.png"), source(src / "1.MP4")})}};
  const Json made = body_of(post(c, req), 201, "create bundle");
  require(made["id"] == "mercy" && made["format"] == "v5" && made["name"] == "Mercy" &&
              made["concept_type"] == "character" && made["description"] == "Blonde woman with high ponytail" &&
              made["members"].size() == 2 && made["elapsed_ms"] == 12.5,
          "create reply: " + made.dump());
  require(vram.parks == 1, "low free VRAM parks the resident weights before baking");

  const engine::RefModBuild& b = baker.seen.back();
  require(b.dtype == tela::Dtype::f16 && b.max_frames == 121 && b.max_seconds == 15.0 && b.retention == 1.0f,
          "create defaults");
  require(b.options == std::vector<std::string>{"models=/m", "video-vae=/m/vae/enc.safetensors"}, "server bake options");
  require(b.sources.size() == 2 && b.sources[0].kind == engine::RefModKind::image && b.sources[0].megapixels == 1.0 &&
              b.sources[1].kind == engine::RefModKind::video && b.sources[1].megapixels == 0.28,
          "sources infer kind and megapixels");
  const fs::path out(b.output);
  require(out.parent_path() == dir && out.filename().string().starts_with(".mercy."), "bakes to a hidden partial file");
  require(!fs::exists(out) && fs::exists(dir / "mercy.safetensors"), "the partial is renamed into place");

  const Json reread = body_of(c.Get("/v1/refmods/mercy"), 200, "show created");
  require(reread["concept_type"] == "character" && reread["description"] == made["description"],
          "bundle-level metadata reads back");

  require_error(post(c, req), 409, "id", "create twice");
  vram.free_mb = 30000;
  const Json single = {{"id", "mercy"},
                       {"overwrite", true},
                       {"dtype", "bf16"},
                       {"retention", "attribute_transfer"},
                       {"sources", Json::array({{{"path", (src / "2.wav").string()}}})}};
  const Json over = body_of(post(c, single), 201, "overwrite");
  require(over["format"] == "v4" && over["name"] == "mercy" && over["members"][0]["kind"] == "audio" &&
              over["concept_type"] == "generic",
          "overwrite replaces with a v4 refmod: " + over.dump());
  require(vram.parks == 1, "enough free VRAM bakes without parking");
  require(baker.seen.back().dtype == tela::Dtype::bf16 && baker.seen.back().retention < 0.5f, "dtype and retention preset");

  baker.fail = true;
  require(body_of(post(c, {{"id", "broken"}, {"sources", Json::array({source(src / "0.png")})}}), 500, "bake failure")
              ["error"]["message"].get<std::string>().find("vae exploded") != std::string::npos,
          "a failed bake reports its error");
  baker.fail = false;
  require(!fs::exists(dir / "broken.safetensors"), "a failed bake leaves no refmod");
  for (const fs::directory_entry& e : fs::directory_iterator(dir))
    require(!e.path().filename().string().ends_with(".partial.safetensors") ||
                e.path().filename() == ".gamma.123.partial.safetensors",
            "a failed bake leaves no partial file: " + e.path().string());
}

void test_delete(httplib::Client& c, const fs::path& dir) {
  const Json gone = body_of(c.Delete("/v1/refmods/mercy"), 200, "delete");
  require(gone["id"] == "mercy" && gone["deleted"] == true && !fs::exists(dir / "mercy.safetensors"), "delete removes it");
  require_error(c.Delete("/v1/refmods/mercy"), 404, "id", "delete twice");
  require_error(c.Delete("/v1/refmods/-bad"), 400, "id", "delete bad id");
  const auto r = c.Post("/v1/refmods/alpha", "{}", "application/json");
  require(r && r->status == 405 && r->get_header_value("Allow") == "GET, DELETE", "POST on one refmod is 405");
}

void test_local_paths_disabled(const fs::path& root, const fs::path& src) {
  cli::RenderBackend backend;
  backend.models_dir = root / "models-locked";
  backend.work_dir = root / "work-locked";
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  require_error(post(c, {{"id", "x"}, {"sources", Json::array({source(src / "0.png")})}}), 403, "sources[0].path",
                "local paths disabled");
  server.stop();
}

void run() {
  check::ScratchDir root("serve_refmods");
  const fs::path dir = root.dir / "models" / "refmods";
  const fs::path src = root.dir / "src";
  for (const char* f : {"0.png", "1.MP4", "2.wav"}) check::write_text(src / f, "media");

  FakeBaker baker;
  Vram vram;
  cli::RenderBackend backend;
  backend.models_dir = root.dir / "models";
  backend.work_dir = root.dir / "work";
  backend.allow_local_paths = true;
  backend.refmod_options = {"models=/m", "video-vae=/m/vae/enc.safetensors"};
  backend.build_refmod = [&](const engine::RefModBuild& req) { return baker(req); };
  backend.vram_mb = [&] { return std::pair<std::uint64_t, std::uint64_t>{vram.free_mb.load(), 32000}; };
  backend.free_vram = [&](bool drop) {
    require(!drop, "bake parks rather than drops");
    ++vram.parks;
    vram.free_mb = 30000;
    return cli::FreedVram{30000, 32000, engine::HostWeights::parked};
  };
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  c.set_read_timeout(30, 0);

  test_list_and_show(c, dir);
  test_create_validation(c, src);
  test_create(c, dir, src, baker, vram);
  test_delete(c, dir);
  server.stop();
  test_local_paths_disabled(root.dir, src);
}

}

int main() { return check::run("serve_refmods", run); }
