#include "check.h"
#include "krea_k1.h"
#include "models/common/tokenizer.h"
#include "models/krea/text.h"

#include <algorithm>

int main() {
  return check::run("krea_text", [] {
    const tela::text_encoder::Tokenizer tokenizer(check::repo("native/assets/qwen2-tokenizer"));
    const auto input = tela::models::krea::tokenize(tokenizer, krea_k1::prompt);
    check::require(std::ranges::equal(input.ids, krea_k1::ids), "K1 token IDs differ from ComfyUI");
    check::require(input.conditioning_begin == krea_k1::conditioning_begin, "K1 prefix length differs from ComfyUI");
  });
}
