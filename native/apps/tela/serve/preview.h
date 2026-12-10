#pragma once

#include "h3/engine.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace h3::cli::serve_detail {

struct JobPreview {
  int step, total;
  std::string jpeg;
};

class PreviewEncoder {
 public:
  std::shared_ptr<const JobPreview> encode(const h3_progress_event& ev);

 private:
  std::vector<float> frame_;
  std::vector<std::uint8_t> rgb_;
};

}
