#pragma once

#include <span>
#include <vector>

namespace tela::model::schedule {

std::vector<float> flux(double mu);
std::vector<float> simple(std::span<const float> table, int steps, int first_step = 0);
std::vector<float> beta(std::span<const float> table, int steps);

}
