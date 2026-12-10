#pragma once

#include "models/facemask/image.h"

#include <cuda_runtime_api.h>

#include <filesystem>

namespace h3::models::facemask {

inline constexpr std::string_view k_face_file = "face.safetensors";
inline constexpr std::string_view k_person_file = "person.safetensors";
inline constexpr std::string_view k_parser_file = "parser.safetensors";

enum class Mode { parse, ellipse };

struct Execution {
  int device;
  std::size_t cap_bytes;
  cudaStream_t stream;
};

struct Assets {
  std::filesystem::path face, person, parser;
  bool operator==(const Assets&) const = default;
};

std::vector<Box> detect(media::Rgb8View image, const std::filesystem::path& path, Execution execution);
std::vector<Plane> segment(media::Rgb8View image, const std::filesystem::path& path, Execution execution);
std::vector<Plane> labels(media::Rgb8View image, std::span<const engine::PixelBox> crops,
                          const std::filesystem::path& path, Execution execution);

}
