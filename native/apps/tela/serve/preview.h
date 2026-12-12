#pragma once

#include "tela/engine.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tela::cli::serve_detail {

struct JobPreview {
  int step, total;
  std::string jpeg;
};

class PreviewEncoder {
 public:
  std::shared_ptr<const JobPreview> encode(const tela_progress_event& ev);

 private:
  std::vector<float> frame_;
  std::vector<std::uint8_t> rgb_;
};

}
