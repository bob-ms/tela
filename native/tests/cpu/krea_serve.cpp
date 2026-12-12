#include "check.h"
#include "core/safetensors.h"
#include "models/krea/options.h"
#include "models/krea/pipeline.h"
#include "serve.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;
using Json = nlohmann::json;
using namespace std::chrono_literals;

namespace {

constexpr const char* k_edits = "/v1/images/edits";
constexpr const char* k_generate = "/v1/images/generations";
constexpr const char* k_lora = "Krea 2/character/x.safetensors";
constexpr const char* k_model = "Krea 2/realistic/x.safetensors";

std::string bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct RequestFixture {
  check::ScratchDir tmp{"krea_serve"};
  std::string failures;
  std::function<void(const cli::RenderSpec&)> inspect;

  cli::RenderBackend backend(bool allow_local_paths = false) {
    const auto ckpt = tmp.dir / "diffusion_models" / k_model;
    const auto lora = tmp.dir / "loras" / k_lora;
    fs::create_directories(ckpt.parent_path());
    fs::create_directories(lora.parent_path());
    const std::byte value{0};
    const std::pair<std::string, TensorView> tensors[] = {{"blocks.0.attn.qkv_proj.weight", {Dtype::i8, {1}, &value, 1}}};
    write_safetensors(ckpt, tensors);
    const std::vector<std::pair<std::string, TensorView>> adapter = {
        {"blocks.0.attn.qkv_proj.lora_A.weight", {Dtype::i8, {1, 1}, &value, 1}},
        {"blocks.0.attn.qkv_proj.lora_B.weight", {Dtype::i8, {1, 1}, &value, 1}},
    };
    write_safetensors(lora, adapter);
    cli::RenderBackend b;
    b.models_dir = tmp.dir;
    b.work_dir = tmp.dir / "work";
    b.allow_local_paths = allow_local_paths;
    b.render = [&](const cli::RenderSpec& s, const cli::ProgressFn&) {
      if (inspect) inspect(s);
      std::ofstream out(s.out, std::ios::binary);
      out << s.model << '\n' << cli::find_option_value(s.options, "checkpoint") << '\n'
          << cli::find_option_value(s.options, "lora") << '\n';
      for (const auto& ref : s.refs) out << bytes(ref);
      return cli::RenderResult{.out = s.out, .frames = 1, .width = 64, .height = 64};
    };
    return b;
  }

  cli::RenderBackend krea_backend() {
    auto b = backend();
    b.resolve_family = [](std::string_view) { return &models::krea::family(); };
    return b;
  }

  void reject(httplib::Client& http, const Json& body, std::string_view field, int status = 400,
              const char* endpoint = k_edits) {
    const auto r = http.Post(endpoint, body.dump(), "application/json");
    if (!r || r->status != status || Json::parse(r->body)["error"]["param"] != field)
      failures += std::string(field) + ": " + (r ? std::to_string(r->status) + " " + r->body : "no response") + '\n';
  }

  void accept(httplib::Client& http, const Json& body, std::string_view expected, const char* endpoint = k_edits) {
    accept(http.Post(endpoint, body.dump(), "application/json"), expected);
  }

  void accept(const httplib::Result& r, std::string_view expected) {
    if (!r || r->status != 200 || cli::base64::decode(Json::parse(r->body)["data"][0]["b64_json"].get<std::string>()) != expected)
      failures += "expected render " + std::string(expected) + ": " + (r ? r->body : "no response") + '\n';
  }
};

Json image_request() {
  return {{"prompt", "p"}, {"size", "64x64"}, {"image[0]", "data:image/png;base64,QQ=="},
          {"image[1]", "data:image/png;base64,Qg=="}, {"image[2]", "data:image/png;base64,Qw=="}};
}

Json region_request() {
  Json j = image_request();
  j["description"] = "scene";
  j["regions"] = Json::array({{{"lora", k_lora}, {"strength", 2}, {"prompt", "p"},
                                {"box", {{"x", 0.5000000005}, {"y", 0}, {"w", 0.5}, {"h", 1}, {"desc", "left"}}}}});
  return j;
}

Json face_request() {
  Json j = image_request();
  j["characters"] = Json::array({{{"lora", k_lora}, {"strength", 0}, {"prompt", "first"}, {"denoise", 0}, {"ref", 2}},
                                    {{"lora", k_lora}, {"strength", 2}, {"prompt", "second"}, {"denoise", 1}, {"ref", 1}}});
  return j;
}

void test_asset_ids_and_indexed_images() {
  RequestFixture f;
  cli::HttpServer server(f.backend());
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  const std::string ckpt = (f.tmp.dir / "diffusion_models" / k_model).string();
  const std::string lora = (f.tmp.dir / "loras" / k_lora).string();
  f.accept(http, {{"prompt", "p"}, {"model", k_model}}, std::string(k_model) + "\n\n\n", k_generate);
  f.accept(http, {{"PROMPT", "p"}, {"model", k_model}}, std::string(k_model) + "\n\n\n", k_generate);
  f.reject(http, {{"PROMPT", nullptr}, {"model", k_model}}, "prompt", 400, k_generate);
  f.accept(http, {{"prompt", "p"}, {"checkpoint", k_model}, {"lora", std::string(k_lora) + ":0.6:branch"}},
           "\n" + ckpt + "\n" + lora + ":0.6:branch\n", k_generate);
  f.reject(http, {{"prompt", "p"}, {"model", "Krea 2/../x.safetensors"}}, "model", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"model", ckpt}}, "model", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"model", "Krea 2/missing.safetensors"}}, "model", 404, k_generate);
  f.reject(http, {{"prompt", "p"}, {"checkpoint", "Krea 2/../x.safetensors"}}, "checkpoint", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"checkpoint", ckpt}}, "checkpoint", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"checkpoint", "Krea 2/missing.safetensors"}}, "checkpoint", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"lora", "Krea 2/../x.safetensors"}}, "lora", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"lora", "C:\\outside\\x.safetensors"}}, "lora", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"lora", "Krea 2/missing.safetensors"}}, "lora", 400, k_generate);

  f.reject(http, region_request(), "regions");
  f.reject(http, face_request(), "characters");
  f.accept(http, image_request(), "\n\n\nABC");
  f.accept(http.Post(k_edits, httplib::UploadFormDataItems{{"image[1]", "B", "ref.png", "image/png"},
                                                        {"image[0]", "A", "key.png", "image/png"},
                                                        {"prompt", "p", "", ""}}), "\n\n\nAB");
  Json j = image_request(); j.erase("image[1]");
  f.reject(http, j, "image[1]");
  j = image_request(); j["image[03]"] = j["image[0]"];
  f.reject(http, j, "image[03]");
  j = image_request(); j["image[-1]"] = j["image[0]"];
  f.reject(http, j, "image[-1]");
  j = image_request(); j["image[1]"] = 1;
  f.reject(http, j, "image[1]");
  j = image_request(); j["image[1]"] = ckpt;
  f.reject(http, j, "image[1]");
  j = image_request(); j["image"] = j["image[0]"];
  f.reject(http, j, "image");
  const auto dup = http.Post(k_edits, httplib::UploadFormDataItems{{"image[0]", "A", "key.png", "image/png"},
                                                                  {"image[0]", "B", "ref.png", "image/png"},
                                                                  {"prompt", "p", "", ""}});
  if (!dup || dup->status != 400 || Json::parse(dup->body)["error"]["param"] != "image[0]")
    f.failures += "duplicate multipart image[0] not rejected at image[0]\n";

  cli::HttpServer trusted(f.backend(true));
  trusted.start();
  httplib::Client local("127.0.0.1", trusted.port());
  const auto path = f.tmp.dir / "source.png";
  std::ofstream(path) << 'A';
  f.accept(local, {{"prompt", "p"}, {"image[0]", path.string()}}, "\n\n\nA");
  require(f.failures.empty(), f.failures);
}

void test_regions() {
  RequestFixture f;
  f.inspect = [&](const cli::RenderSpec& s) {
    require(s.edits.regions.size() == 1 && s.edits.description == "scene" && (s.edits.crop == 0 || s.edits.crop == 31),
            "regional fields are bound to the render");
    const auto& region = s.edits.regions[0];
    require(region.look.lora == (f.tmp.dir / "loras" / k_lora).string() && region.look.strength == 2 &&
                region.look.prompt == "p" && region.box.desc == "left" && region.box.w == 0.5,
            "regional LoRA is resolved, with its prompt and box");
  };
  cli::HttpServer server(f.krea_backend());
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  f.reject(http, region_request(), "regions", 400, k_generate);
  f.accept(http, region_request(), "\n\n\nABC");
  const auto reject = [&](std::string_view pointer, const Json& value, std::string_view field) {
    auto j = region_request(); j[Json::json_pointer(std::string(pointer))] = value;
    f.reject(http, j, field);
  };
  reject("/regions", nullptr, "regions");
  reject("/regions", Json::array(), "regions");
  reject("/regions", Json::array({1, 2, 3}), "regions");
  reject("/regions/0", 1, "regions[0]");
  reject("/regions/0/unknown", true, "regions[0].unknown");
  reject("/regions/0/lora", "", "regions[0].lora");
  reject("/regions/0/lora", "../x.safetensors", "regions[0].lora");
  reject("/regions/0/lora", "/x.safetensors", "regions[0].lora");
  reject("/regions/0/lora", "missing.safetensors", "regions[0].lora");
  reject("/regions/0/strength", -0.01, "regions[0].strength");
  reject("/regions/0/strength", 2.01, "regions[0].strength");
  reject("/regions/0/strength", "1", "regions[0].strength");
  reject("/regions/0/prompt", "", "regions[0].prompt");
  reject("/regions/0/box", 1, "regions[0].box");
  reject("/regions/0/box/extra", 1, "regions[0].box.extra");
  reject("/regions/0/box/x", -0.1, "regions[0].box.x");
  reject("/regions/0/box/x", 1.1, "regions[0].box.x");
  reject("/regions/0/box/y", -0.1, "regions[0].box.y");
  reject("/regions/0/box/y", 1.1, "regions[0].box.y");
  reject("/regions/0/box/w", 0, "regions[0].box.w");
  reject("/regions/0/box/w", 1.1, "regions[0].box.w");
  reject("/regions/0/box/h", 0, "regions[0].box.h");
  reject("/regions/0/box/h", 1.1, "regions[0].box.h");
  reject("/regions/0/box/x", 0.6, "regions[0].box.w");
  reject("/regions/0/box/y", 0.1, "regions[0].box.h");
  reject("/regions/0/box/desc", "", "regions[0].box.desc");
  reject("/description", "", "description");
  reject("/crop", -1, "crop");
  reject("/crop", 0.5, "crop");
  reject("/crop", 32, "crop");
  reject("/crop", 18446744073709551615ull, "crop");
  auto j = region_request(); j.erase("description");
  f.reject(http, j, "description");
  j = region_request(); j.erase("size"); j["crop"] = 1;
  f.reject(http, j, "crop");
  j = region_request(); j["mask"] = j["image[0]"];
  f.reject(http, j, "mask");
  j = region_request(); j["regions"][0].erase("prompt");
  f.reject(http, j, "regions[0].prompt");
  j = region_request(); j["crop"] = 31;
  f.accept(http, j, "\n\n\nABC");
  f.accept(http.Post(k_edits, httplib::UploadFormDataItems{{"image[0]", "A", "scene.png", "image/png"},
                                                        {"description", "scene", "", ""},
                                                        {"size", "64x64", "", ""},
                                                        {"regions", j["regions"].dump(), "", ""},
                                                        {"crop", "31", "", ""}, {"prompt", "p", "", ""}}), "\n\n\nA");
  require(f.failures.empty(), f.failures);
}

void test_regional_routing() {
  RequestFixture f;
  f.inspect = [](const cli::RenderSpec& spec) {
    require(spec.edits.routing == spec.prompt.empty(), "routing is true only on the explicitly routed request");
  };
  cli::HttpServer server(f.krea_backend());
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  auto j = region_request();
  j.erase("prompt");
  j["routing"] = true;
  f.accept(http, j, "\n\n\nABC");
  j["prompt"] = "p";
  j["routing"] = false;
  f.accept(http, j, "\n\n\nABC");
  j.erase("routing");
  f.accept(http, j, "\n\n\nABC");
  j["routing"] = "true";
  f.reject(http, j, "routing");
  f.reject(http, {{"prompt", "p"}, {"routing", true}}, "routing", 400, k_generate);
  require(f.failures.empty(), f.failures);
}

void test_characters() {
  RequestFixture f;
  f.inspect = [](const cli::RenderSpec& s) {
    require(s.edits.characters.size() == 2, "both character slots are bound");
    const auto& first = s.edits.characters[0];
    const auto& second = s.edits.characters[1];
    require(first.look.prompt == "first" && first.ref == 2 && first.denoise == 0 &&
                second.look.prompt == "second" && second.ref == 1 && second.denoise == 1,
            "slot order is independent of the order of reference inputs");
    if (s.refs.size() == 3) require(!first.mask, "mask and box may be omitted");
    else require(first.mask && first.mask->image == 3 && first.mask->box.w == 2, "mask and box are bound together");
    require(!first.steps && !first.identity_strength && !first.ref_boost && first.color_match, "face tuning defaults to native settings");
    if (s.prompt == "steps") require(second.steps == 8, "per-character steps are bound");
    if (s.prompt == "identity") require(second.identity_strength == 0.25f, "identity strength is not character LoRA strength");
    if (s.prompt == "boost") require(second.ref_boost == 1.5f, "subject reference weight is bound");
    require(second.color_match == (s.prompt != "unmatched"), "colour match is on unless explicitly disabled");
  };
  cli::HttpServer server(f.krea_backend());
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  f.accept(http, face_request(), "\n\n\nABC");
  auto masked = face_request();
  masked["image[3]"] = "data:image/png;base64,RA==";
  masked["characters"][0]["mask"] = 3;
  masked["characters"][0]["box"] = {{"x", 0}, {"y", 1}, {"w", 2}, {"h", 3}};
  f.accept(http, masked, "\n\n\nABCD");
  const auto reject = [&](std::string_view pointer, const Json& value, std::string_view field) {
    auto j = masked; j[Json::json_pointer(std::string(pointer))] = value;
    f.reject(http, j, field);
  };
  reject("/characters", Json::object(), "characters");
  reject("/characters", Json::array(), "characters");
  reject("/characters", Json::array({1, 2, 3}), "characters");
  reject("/characters/0", nullptr, "characters[0]");
  reject("/characters/1/mystery", true, "characters[1].mystery");
  reject("/characters/1/lora", "missing.safetensors", "characters[1].lora");
  reject("/characters/1/strength", 2.01, "characters[1].strength");
  reject("/characters/1/prompt", "", "characters[1].prompt");
  reject("/characters/1/denoise", -0.01, "characters[1].denoise");
  reject("/characters/1/denoise", 1.01, "characters[1].denoise");
  reject("/characters/1/ref", 0, "characters[1].ref");
  reject("/characters/1/ref", -1, "characters[1].ref");
  reject("/characters/1/ref", 1.5, "characters[1].ref");
  reject("/characters/1/ref", 4, "characters[1].ref");
  reject("/characters/1/ref", 2, "characters[1].ref");
  reject("/characters/1/ref", 3, "characters[1].ref");
  reject("/characters/0/mask", 0, "characters[0].mask");
  reject("/characters/0/mask", 2, "characters[0].mask");
  reject("/characters/0/mask", 4, "characters[0].mask");
  reject("/characters/0/box/x", -1, "characters[0].box.x");
  reject("/characters/0/box/y", 1.5, "characters[0].box.y");
  reject("/characters/0/box/w", 0, "characters[0].box.w");
  reject("/characters/0/box/h", 0, "characters[0].box.h");
  reject("/characters/0/box/extra", 1, "characters[0].box.extra");
  auto j = masked; j["characters"][0].erase("box");
  f.reject(http, j, "characters[0].box");
  j = masked; j["characters"][0].erase("mask");
  f.reject(http, j, "characters[0].mask");
  j = face_request(); j.erase("image[0]");
  f.reject(http, j, "image[0]");
  auto tuned = masked;
  tuned["prompt"] = "steps";
  tuned["characters"][1]["steps"] = 8;
  f.accept(http, tuned, "\n\n\nABCD");
  tuned = masked;
  tuned["prompt"] = "identity";
  tuned["characters"][1]["identity_strength"] = 0.25;
  f.accept(http, tuned, "\n\n\nABCD");
  tuned = masked;
  tuned["prompt"] = "boost";
  tuned["characters"][1]["ref_boost"] = 1.5;
  f.accept(http, tuned, "\n\n\nABCD");
  tuned = masked;
  tuned["prompt"] = "unmatched";
  tuned["characters"][1]["color_match"] = false;
  f.accept(http, tuned, "\n\n\nABCD");
  reject("/characters/1/steps", 0, "characters[1].steps");
  reject("/characters/1/steps", 8.5, "characters[1].steps");
  reject("/characters/1/steps", 101, "characters[1].steps");
  reject("/characters/1/denoise", 1.e-20, "characters[1].denoise");
  reject("/characters/1/identity_strength", -0.01, "characters[1].identity_strength");
  reject("/characters/1/identity_strength", 2.01, "characters[1].identity_strength");
  reject("/characters/1/ref_boost", -0.01, "characters[1].ref_boost");
  reject("/characters/1/ref_boost", 1000.01, "characters[1].ref_boost");
  reject("/characters/1/refpack", true, "characters[1].refpack");
  reject("/characters/1/color_match", 1, "characters[1].color_match");
  require(f.failures.empty(), f.failures);
}

void test_face_reference() {
  RequestFixture f;
  f.inspect = [](const cli::RenderSpec& spec) {
    require(spec.edits.characters.at(0).ref.has_value() == (spec.refs.size() == 3),
            "only an enabled face reference binds a subject image");
  };
  cli::HttpServer server(f.krea_backend());
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  auto j = image_request();
  j["characters"] = Json::array({{{"lora", k_lora}, {"strength", 1}, {"prompt", "face"}, {"denoise", 0.75},
                                    {"mask", 1}, {"box", {{"x", 0}, {"y", 0}, {"w", 16}, {"h", 16}}}}});
  f.reject(http, j, "characters[0].ref");
  auto& ch = j["characters"][0];
  ch["ref"] = 2;
  ch["face_reference"] = true;
  f.accept(http, j, "\n\n\nABC");
  ch["face_reference"] = false;
  f.reject(http, j, "characters[0].ref");
  ch.erase("ref");
  j.erase("image[2]");
  f.accept(http, j, "\n\n\nAB");
  ch["ref_boost"] = 2;
  f.reject(http, j, "characters[0].ref_boost");
  ch.erase("ref_boost");
  ch["face_reference"] = "false";
  f.reject(http, j, "characters[0].face_reference");
  require(f.failures.empty(), f.failures);
}

Json poll(httplib::Client& http, const std::string& path, std::string_view state) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  do {
    const auto r = http.Get(path);
    require(r && r->status == 200, "poll job " + path);
    auto j = Json::parse(r->body);
    if (j["status"] == state) return j;
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline);
  throw std::runtime_error("job did not reach " + std::string(state));
}

void test_native_face_mask_options() {
  RequestFixture f;
  f.inspect = [](const cli::RenderSpec& s) {
    require(s.edits.face_masks.has_value(), "pass native mask options to rendering");
    const auto& mask = *s.edits.face_masks;
    require(mask.allow_fewer && mask.mode == engine::FaceMaskMode::ellipse && mask.target == 512 && mask.max_mp == 1.5 &&
                mask.regions == std::vector<engine::FaceRegion>{{.5, 0, 1, 1}, {0, 0, .5, 1}} &&
                mask.forced == std::vector<std::optional<engine::FaceRegion>>{std::nullopt, engine::FaceRegion{.125, .25, .375, .75}},
            "native mask options preserve character order, forced boxes and sidecar settings");
  };
  cli::HttpServer server(f.krea_backend());
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  auto j = face_request();
  const auto options = Json{{"mask", "ellipse"}, {"allowFewer", true}, {"target", 512}, {"maxMp", 1.5},
                            {"regions", {{.5, 0, 1, 1}, {0, 0, .5, 1}}},
                            {"forced", {nullptr, {.125, .25, .375, .75}}}};
  j["face_masks"] = options;
  f.accept(http, j, "\n\n\nABC");
  const auto reject = [&](std::string_view key, const Json& value) {
    auto invalid = j;
    invalid["face_masks"][key] = value;
    f.reject(http, invalid, "face_masks." + std::string(key));
  };
  reject("allowFewer", "true");
  reject("target", 513);
  reject("maxMp", 0);
  reject("mask", "none");
  reject("regions", {{0, 0, 1, 1}});
  reject("forced", {nullptr});
  reject("extraFaces", 1);
  auto invalid = j;
  invalid["face_masks"]["regions"][0] = {1, 0, .5, 1};
  f.reject(http, invalid, "face_masks.regions[0]");
  invalid = j;
  invalid["face_masks"]["forced"][0] = {.1, .1, .1, .5};
  f.reject(http, invalid, "face_masks.forced[0]");
  invalid["face_masks"]["forced"][0] = {.1, .1, .5};
  f.reject(http, invalid, "face_masks.forced[0]");
  invalid = j;
  invalid["face_masks"].erase("regions");
  f.reject(http, invalid, "face_masks.forced");
  invalid = j;
  invalid["image[3]"] = "data:image/png;base64,RA==";
  invalid["characters"][1]["mask"] = 3;
  invalid["characters"][1]["box"] = {{"x", 0}, {"y", 1}, {"w", 2}, {"h", 3}};
  f.reject(http, invalid, "face_masks");
  auto regional = region_request();
  regional["face_masks"] = options;
  f.reject(http, regional, "face_masks");
  f.reject(http, {{"prompt", "p"}, {"face_masks", options}}, "face_masks", 400, k_generate);
  require(f.failures.empty(), f.failures);
}

void test_native_face_mask_report() {
  RequestFixture f;
  auto backend = f.krea_backend();
  const auto render = backend.render;
  backend.render = [render](const cli::RenderSpec& spec, const cli::ProgressFn& progress) {
    auto result = render(spec, progress);
    result.face_masks = engine::FaceMaskReport{{1}, 2};
    return result;
  };
  cli::HttpServer server(std::move(backend));
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  auto j = face_request();
  const auto check_report = [](const Json& reply) {
    require(reply["faceCount"] == 1 && reply["faceSlots"] == Json::array({1}) && reply["extraFaces"] == 2,
            "completed response reports found slot 1 and two extra faces: " + reply.dump());
  };
  const auto sync = http.Post(k_edits, j.dump(), "application/json");
  require(sync && sync->status == 200, "sync native face edit succeeds");
  check_report(Json::parse(sync->body));
  j["async"] = true;
  const auto async = http.Post(k_edits, j.dump(), "application/json");
  require(async && async->status == 202, "async native face edit queues");
  const auto queued = Json::parse(async->body);
  require(!queued.contains("faceSlots"), "do not report face slots before this job completes");
  check_report(poll(http, "/v1/images/" + queued["id"].get<std::string>(), "completed"));
}

void test_scene_options() {
  RequestFixture f;
  cli::RenderSpec local;
  const auto* family = &models::krea::family();
  cli::apply_spec_field(local, "noise", "captured.safetensors", cli::SpecPolicy::local_fs, family);
  cli::preflight_validate_options(local.options, family);
  require(cli::find_option_value(local.options, "noise") == "captured.safetensors", "CLI keeps saved noise path");
  cli::apply_spec_field(local, "seed", "0", cli::SpecPolicy::local_fs, family);
  require(local.has_seed && local.seed == 0 && !cli::RenderSpec{}.has_seed, "CLI seed zero differs from absent seed");

  auto backend = f.krea_backend();
  f.inspect = [&](const cli::RenderSpec& spec) {
    if (spec.prompt == "zero") require(spec.has_seed && spec.seed == 0, "HTTP keeps explicit seed zero");
    if (spec.prompt == "absent") {
      require(!spec.has_seed && spec.options.empty(), "omitting levers keeps native defaults and leaves seed unset");
    }
    const std::vector<std::string_view> options(spec.options.begin(), spec.options.end());
    const auto parsed = engine::parse(options);
    const auto scene = models::krea::parse_scene(parsed);
    if (spec.prompt == "steps") require(parsed.steps == 8, "scene steps are bound");
    if (spec.prompt == "scheduler") require(scene.scheduler == models::krea::sampler::Scheduler::simple, "simple scheduler is bound");
    if (spec.prompt == "single") require(parsed.steps == 1 && scene.rediverse == false, "single step without ReDiverse");
    if (spec.prompt == "stock") require(scene.encoder == models::krea::SceneEncoder::stock, "stock text encoder is bound");
  };
  cli::HttpServer server(std::move(backend));
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  f.accept(http, {{"prompt", "zero"}, {"seed", 0}}, "\n\n\n", k_generate);
  f.accept(http, {{"prompt", "absent"}}, "\n\n\n", k_generate);
  f.reject(http, {{"prompt", "p"}, {"noise", "captured.safetensors"}}, "noise", 400, k_generate);
  f.accept(http, {{"prompt", "steps"}, {"steps", 8}}, "\n\n\n", k_generate);
  f.accept(http, {{"prompt", "scheduler"}, {"scheduler", "simple"}}, "\n\n\n", k_generate);
  f.accept(http, {{"prompt", "single"}, {"steps", 1}, {"rediverse", false}}, "\n\n\n", k_generate);
  f.accept(http, {{"prompt", "stock"}, {"scene_text_encoder", "qwen3vl_4b"}}, "\n\n\n", k_generate);
  f.reject(http, {{"prompt", "p"}, {"steps", 1}}, "steps", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"steps", -1}}, "steps", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"steps", 101}}, "steps", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"steps", "8"}}, "steps", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"quality", "high"}}, "quality", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"frames", 2}}, "frames", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"seconds", 1}}, "seconds", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"size", "2mp"}}, "megapixels", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"cfg", 2}}, "cfg", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"prompt_neg", "negative"}}, "prompt_neg", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"scheduler", "karras"}}, "scheduler", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"rediverse", nullptr}}, "rediverse", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"scene_text_encoder", "/model.safetensors"}}, "scene-text-encoder", 400, k_generate);
  f.reject(http, {{"prompt", "p"}, {"unknown", nullptr}}, "unknown", 400, k_generate);
  auto face = face_request();
  face["rediverse"] = false;
  f.reject(http, face, "rediverse");
  face.erase("rediverse");
  face["scheduler"] = "simple";
  f.reject(http, face, "scheduler");
  face.erase("scheduler");
  face["scene_text_encoder"] = "qwen3vl_4b";
  f.reject(http, face, "scene-text-encoder");
  face.erase("scene_text_encoder");
  face["steps"] = 13;
  f.reject(http, face, "steps");
  require(f.failures.empty(), f.failures);
}

void test_image_cancellation_and_failure() {
  check::ScratchDir tmp("image_jobs");
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<int> parks{0};
  bool interrupted = false, released = false;
  cli::RenderBackend backend;
  backend.work_dir = tmp.dir;
  backend.free_vram = [&](bool drop) {
    if (!drop) ++parks;
    return cli::FreedVram{256, 256, engine::HostWeights::parked};
  };
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    std::ofstream(spec.out) << "partial";
    if (spec.prompt == "fail") throw std::runtime_error("krea rendering is not implemented yet");
    std::unique_lock lk(mu);
    cv.wait_for(lk, 5s, [&] { return released; });
    throw std::runtime_error("cancelled");
  };
  backend.cancel = [&] {
    std::lock_guard lk(mu);
    interrupted = true;
    cv.notify_all();
  };
  cli::HttpServer server(std::move(backend));
  server.start();
  httplib::Client http("127.0.0.1", server.port());
  auto post = [&](const char* endpoint, const Json& j) {
    const auto r = http.Post(endpoint, j.dump(), "application/json");
    require(r && r->status == 202, "async job queued");
    return Json::parse(r->body)["id"].get<std::string>();
  };
  const std::string path = "/v1/images/" + post(k_generate, {{"prompt", "block"}, {"async", true}});
  (void)poll(http, path, "in_progress");
  const std::string queued = "/v1/images/" + post(k_generate, {{"prompt", "queued"}, {"async", true}});
  const auto counts = http.Get("/health");
  require(counts && Json::parse(counts->body)["jobs_queued"] == 1 && Json::parse(counts->body)["jobs_in_progress"] == 1,
          "lease drain counts queued and running image jobs");
  const auto queued_delete = http.Delete(queued);
  require(queued_delete && queued_delete->status == 200, "queued image job deletes");
  const auto queued_missing = http.Get(queued);
  require(queued_missing && queued_missing->status == 404, "deleted queued image job disappears");
  const auto cancelled = http.Delete(path);
  require(cancelled && cancelled->status == 200, "running image job cancels");
  const auto still_active = http.Get("/health");
  bool did_interrupt = false;
  {
    std::lock_guard lk(mu);
    did_interrupt = interrupted;
    released = true;
  }
  cv.notify_all();
  require(did_interrupt, "running cancellation is relayed to backend");
  require(still_active && Json::parse(still_active->body)["jobs_in_progress"] == 1,
          "lease drain still counts a deleted render until the backend exits");

  const std::string failed = "/v1/images/" + post(k_edits, {{"prompt", "fail"}, {"async", true},
                                                          {"image", "data:image/png;base64,QQ=="}});
  const auto j = poll(http, failed, "failed");
  require(j["error"]["message"] == "krea rendering is not implemented yet", "async edit failure preserves backend error");
  const auto content = http.Get(failed + "/content");
  require(content && content->status == 409, "failed image job has no content");
  const auto metrics = http.Get("/health");
  require(metrics && Json::parse(metrics->body)["jobs_in_progress"] == 0, "failed image no longer counts for lease drain");
  require(fs::is_empty(tmp.dir), "failed and cancelled image jobs leave no files");
  require(parks.load() == 1, "running image cancellation parks VRAM before the next job starts");
}

void write_relayvsr(const fs::path& path, std::int64_t factor) {
  constexpr std::int64_t dim = 128, text = 64, lq = 32;
  const std::int64_t unshuffle = 4 * factor;
  const std::vector<std::pair<std::string, std::vector<std::int64_t>>> shapes = {
      {"lq_proj_in.conv1.weight", {lq, 3 * unshuffle * unshuffle, 1, 1}}, {"lq_proj_in.conv2.weight", {dim, lq, 3, 3}},
      {"lq_proj_in.linear.weight", {dim, dim}},          {"positive_conditioning", {8, text}},
      {"patch_embedding.weight", {dim, 48, 1, 2, 2}},     {"text_embedding.0.weight", {dim, text}},
      {"time_embedding.0.weight", {dim, text}},          {"head.head.weight", {4 * 48, dim}},
      {"blocks.0.self_attn.q.weight", {dim, dim}},       {"blocks.0.ffn.0.weight", {dim, dim}},
  };
  const auto bf16_bytes = [](const std::vector<std::int64_t>& shape) {
    return std::size_t(std::accumulate(shape.begin(), shape.end(), std::int64_t{2}, std::multiplies<>()));
  };
  std::size_t largest = 0;
  for (const auto& [name, shape] : shapes) largest = std::max(largest, bf16_bytes(shape));
  const std::vector<std::byte> zeros(largest);
  std::vector<std::pair<std::string, TensorView>> tensors;
  for (const auto& [name, shape] : shapes) tensors.push_back({name, {Dtype::bf16, shape, zeros.data(), bf16_bytes(shape)}});
  write_safetensors(path, tensors);
}

void test_standalone_upscaler() {
  RequestFixture f;
  auto backend = f.krea_backend();
  backend.allow_local_paths = true;
  write_relayvsr(f.tmp.dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors", 2);
  write_relayvsr(f.tmp.dir / "diffusion_models" / "relayvsr_x4_int8_convrot.safetensors", 8);
  const auto image = f.tmp.dir / "still.png";
  const auto video = f.tmp.dir / "clip.mp4";
  std::ofstream(image) << 'I';
  std::ofstream(video) << 'V';
  std::vector<cli::RenderSpec> seen;
  std::mutex seen_mu;
  f.inspect = [&](const cli::RenderSpec& s) { std::lock_guard lk(seen_mu); seen.push_back(s); };
  cli::HttpServer server(std::move(backend));
  server.start();
  httplib::Client http("127.0.0.1", server.port());

  const auto queue = [&](const char* endpoint, const Json& body) {
    const auto r = http.Post(endpoint, body.dump(), "application/json");
    require(r && r->status == 202, std::string(endpoint) + " queues a standalone upscale: " + (r ? r->body : ""));
    return Json::parse(r->body)["id"].get<std::string>();
  };
  const auto img = queue(k_generate, {{"async", true}, {"refs", Json::array({image.string()})},
                                      {"options", Json::array({"upscaler=relayvsr:x2"})}});
  (void)poll(http, "/v1/images/" + img, "completed");
  const auto vid = queue("/v1/videos", {{"input_reference", video.string()}, {"upscaler", "relayvsr"}});
  (void)poll(http, "/v1/videos/" + vid, "completed");
  {
    std::lock_guard lk(seen_mu);
    require(seen.size() == 2, "both standalone upscales render");
    for (const auto& s : seen) {
      require(s.model.empty() && s.prompt.empty() && s.refs.size() == 1, "standalone upscale keeps no model or prompt");
      require(cli::find_option_value(s.options, "upscaler").starts_with("relayvsr"), "upscaler option reaches render");
    }
    require(seen[0].refs[0] == image.string() && seen[0].frames == 1, "async image upscales the local still");
    require(seen[1].refs[0] == video.string(), "video upscales the local clip");
  }

  f.reject(http, {{"async", true}, {"refs", Json::array({image.string()})}}, "prompt", 400, k_generate);
  f.reject(http, {{"async", true}, {"refs", Json::array({image.string()})}, {"upscaler", "relayvsr-x4"}}, "upscaler",
           400, k_generate);
  f.reject(http, {{"model", "relayvsr_x2_lightx2v_int8_convrot"}, {"refs", Json::array({image.string()})}}, "model",
           400, k_generate);
  require(f.failures.empty(), f.failures);
}

}

int main() {
  const int assets = check::run("krea_serve assets and images", test_asset_ids_and_indexed_images);
  const int regions = check::run("krea_serve regions", test_regions);
  const int routing = check::run("krea_serve routing", test_regional_routing);
  const int characters = check::run("krea_serve characters", test_characters);
  const int jobs = check::run("krea_serve jobs", test_image_cancellation_and_failure);
  const int scene = check::run("krea_serve scene options", test_scene_options);
  const int reference = check::run("krea_serve face reference", test_face_reference);
  const int mask_options = check::run("krea_serve native face mask options", test_native_face_mask_options);
  const int mask_report = check::run("krea_serve native face mask report", test_native_face_mask_report);
  const int upscaler = check::run("krea_serve standalone upscaler", test_standalone_upscaler);
  return assets || regions || routing || characters || jobs || scene || reference || mask_options || mask_report || upscaler;
}
