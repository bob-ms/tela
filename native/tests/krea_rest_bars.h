#pragma once

#include "check.h"
#include "models/krea/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>

namespace krea_rest_bars {

struct Bar {
  double relative_l2 = 0.;
  double cosine = 1.;

  bool contains(double l2, double similarity) const { return l2 <= relative_l2 && similarity >= cosine; }
};

inline Bar for_case(const nlohmann::json& report, const std::string& name) {
  constexpr int steps = tela::models::krea::Config::scene_steps - 1;
  check::require(report.at("complete").get<bool>(), "incomplete rest-forward spread");
  Bar bar;
  for (const char* perturbation : {"P1", "P5"}) {
    const auto& rows = report.at("metrics").at(perturbation).at(name);
    check::require(rows.is_array() && rows.size() == steps, "wrong step count in rest-forward spread");
    for (int i = 0; i < steps; ++i) {
      const auto& row = rows.at(i);
      check::require(row.at("step").get<int>() == i + 1, "wrong step order in rest-forward spread");
      const auto l2 = row.at("relative_l2").get<double>();
      const auto cosine = row.at("cosine").get<double>();
      check::require(l2 >= 0. && l2 < 1. && cosine > 0. && cosine <= 1., "invalid rest-forward spread");
      bar.relative_l2 = std::max(bar.relative_l2, l2);
      bar.cosine = std::min(bar.cosine, cosine);
    }
  }
  return bar;
}

}
