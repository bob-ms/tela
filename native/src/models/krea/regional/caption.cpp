#include "models/krea/regional.h"

#include "models/common/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <regex>
#include <stdexcept>

namespace tela::models::krea::regional {
namespace {

using Json = nlohmann::ordered_json;
constexpr std::string_view k_background = "background is from reference photo 1";
constexpr std::string_view k_whitespace = " \t\r\n\v\f\x1c\x1d\x1e\x1f";
constexpr int k_bbox_scale = 1000;

std::string trim(std::string_view text) {
  const auto first = text.find_first_not_of(k_whitespace);
  return first == text.npos ? std::string{} : std::string(text.substr(first, text.find_last_not_of(k_whitespace) - first + 1));
}

std::string_view without_periods(std::string_view text) {
  return text.substr(0, text.find_last_not_of('.') + 1);
}

std::array<int, 4> builder_box(const engine::RegionBox& box) {
  const auto coord = [](double u) { return int(std::nearbyint(std::clamp(u, 0.0, 1.0) * k_bbox_scale)); };
  return {coord(box.y), coord(box.x), coord(box.y + box.h), coord(box.x + box.w)};
}

engine::RegionBox decode_box(const engine::RegionBox& box, const std::array<int, 4>& coords) {
  const auto [y0, x0, y1, x1] = coords;
  const double x = double(x0) / k_bbox_scale, y = double(y0) / k_bbox_scale;
  return {x, y, std::max(1.e-4, double(x1) / k_bbox_scale - x),
                std::max(1.e-4, double(y1) / k_bbox_scale - y), box.desc};
}

std::string_view horizontal(double x) {
  if (x < .20) return "far-left side";
  if (x < .40) return "left side";
  if (x < .60) return "center";
  if (x < .80) return "right side";
  return "far-right side";
}

std::string_view vertical(double y) {
  if (y < .25) return "top";
  if (y < .45) return "upper portion";
  if (y < .65) return "middle";
  if (y < .82) return "lower portion";
  return "bottom";
}

std::string_view framing(double height) {
  if (height >= .70) return "a large prominent near-frame-height foreground subject";
  if (height >= .45) return "a prominent medium-to-large subject";
  if (height >= .25) return "a medium-distance subject standing several steps from the camera, full body visible";
  return "a small distant background figure far from the camera, whole body occupying only a small part of the frame";
}

std::string_view camera(const std::string& description, double tallest) {
  if (tallest >= .70) {
    static const std::regex selfie(R"(\bselfie\b)", std::regex::icase);
    return std::regex_search(description, selfie) ? "Wide-angle selfie camera perspective with natural lens geometry"
                                                 : "Wide-angle photograph with natural perspective";
  }
  if (tallest >= .45) return "Medium shot photographed from a normal standing distance; every person's full body fits inside their assigned image area";
  return "Wide shot photographed from across the room; the people are far from the camera and each whole body stays inside its small assigned image area";
}

std::string interaction(const std::string& description, double tallest) {
  static const std::regex count(R"(\b(?:exactly|just|only)\s+(?:the\s+)?(one|two|three|\d+)\b)", std::regex::icase);
  std::string text = trim(std::regex_replace(description, count, "$1"));
  if (tallest < .70) {
    static const std::regex taking(R"(\btak\w*\s+(?:a\s+)?selfies?\b)", std::regex::icase);
    static const std::regex selfie(R"(\bselfies?\b)", std::regex::icase);
    static const std::regex closeup(R"(\bclose[- ]?ups?\b)", std::regex::icase);
    text = std::regex_replace(text, taking, "posing for a photo");
    text = std::regex_replace(text, selfie, "photo");
    text = std::regex_replace(text, closeup, "photo");
  }
  return text;
}

std::string subject(const engine::Region& region, std::size_t slot) {
  auto text = trim(region.look.prompt);
  if (text.empty()) text = trim(region.box.desc);
  if (text.empty()) text = "person " + std::to_string(slot + 1);
  static const std::regex article(R"(^(?:a|an|one)\s+(man|woman|person)\b)", std::regex::icase);
  return std::regex_replace(text, article, "one single $1 only");
}

int prefix_tokens(const text_encoder::Tokenizer& tokenizer, std::string_view text) {
  const auto ids = tokenizer.encode(text);
  const auto end = std::ranges::find(ids, tokenizer.special_id("<|im_end|>"));
  const auto count = end - ids.begin();
  if (count > std::numeric_limits<int>::max()) throw std::runtime_error("Krea regional: caption is too long");
  return int(count);
}

void write_global(std::string& text, const std::string& high, double tallest) {
  if (!high.empty()) {
    text.append(camera(high, tallest)).append(". ");
    const auto description = interaction(high, tallest);
    if (!description.empty()) text.append(without_periods(description)).append(". ");
  }
  text.append("Scene background: ").append(k_background).append(".");
}

void write_clause(std::string& text, const engine::RegionBox& box, const std::string& label, bool couch) {
  text.append("In the ").append(vertical(box.y + .5 * box.h)).append(" ")
      .append(horizontal(box.x + .5 * box.w)).append(", render ").append(without_periods(label));
  if (couch) text.append(" seated naturally on the couch");
  text.append(" as ").append(framing(box.h)).append(". Exactly one visible subject "
      "must fill most of its assigned image area with minimal empty margin and remain completely inside that area.");
}

}

Caption compile(const text_encoder::Tokenizer& tokenizer, const engine::Edits& edits) {
  if (edits.regions.empty() || edits.regions.size() > 2) throw std::runtime_error("Krea regional: expected one or two slots");
  Caption out;
  Json builder;
  const auto high = trim(edits.description);
  if (!high.empty()) builder["high_level_description"] = edits.description;
  auto elements = Json::array();
  std::array<engine::RegionBox, 2> boxes;
  double tallest = 0.0;
  for (std::size_t slot = 0; slot < edits.regions.size(); ++slot) {
    const engine::Region& region = edits.regions[slot];
    const auto coords = builder_box(region.box);
    elements.push_back({{"type", "obj"}, {"bbox", coords}, {"desc", region.box.desc}});
    if (region.look.strength == 0.0 || region.look.lora.empty() || region.look.lora == "None") continue;
    boxes[slot] = decode_box(region.box, coords);
    tallest = std::max(tallest, boxes[slot].h);
    out.clauses.push_back({slot, {}});
  }
  if (out.clauses.empty()) throw std::runtime_error("Krea regional: no active LoRA regions");
  builder["compositional_deconstruction"] = {{"background", k_background}, {"elements", std::move(elements)}};
  out.builder = builder.dump();
  write_global(out.text, high, tallest);
  static const std::regex couch(R"(\bsitting\s+(?:together\s+)?on\s+the\s+couch\b)", std::regex::icase);
  const bool shared_action = std::regex_search(high, couch);
  for (Clause& clause : out.clauses) {
    out.text.push_back('\n');
    clause.tokens.begin = prefix_tokens(tokenizer, out.text);
    write_clause(out.text, boxes[clause.slot], subject(edits.regions[clause.slot], clause.slot), shared_action);
    clause.tokens.end = prefix_tokens(tokenizer, out.text);
    if (clause.tokens.end <= clause.tokens.begin) throw std::runtime_error("Krea regional: empty token span");
  }
  if (out.clauses.size() > 1) out.text.append("\nMaintain exactly one distinct subject per assigned image area. Do not duplicate any subject.");
  return out;
}

}
