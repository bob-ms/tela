#pragma once

#include <cstdint>
#include <string_view>

namespace krea_k1 {

inline constexpr std::string_view prompt =
    "Candid photograph of the wooden terrace of an alpine mountain hut in late afternoon sun: a weathered wooden "
    "table in the foreground, a young blonde woman in a red fleece and a man in an olive shirt sitting side by side "
    "at it, the hut's dark timber wall and small-paned windows on the right, a covered porch roof above, and past "
    "the wooden railing on the left a green mountain valley with snow-capped peaks under a clear blue sky";

inline constexpr std::int32_t ids[] = {
    151644, 8948, 198, 74785, 279, 2168, 553, 44193, 279, 1894, 11, 6083, 11, 1379, 11, 10434,
    11, 12194, 11, 1467, 11, 27979, 11871, 315, 279, 6171, 323, 4004, 25, 151645, 198, 151644, 872, 198,
    34, 4551, 10300, 315, 279, 22360, 51478, 315, 458, 452, 38038, 16301, 75879, 304, 3309, 13354, 7015,
    25, 264, 9104, 291, 22360, 1965, 304, 279, 39305, 11, 264, 3908, 26026, 5220, 304, 264, 2518, 91990,
    323, 264, 883, 304, 458, 32113, 15478, 11699, 3108, 553, 3108, 518, 432, 11, 279, 75879, 594, 6319,
    44788, 7002, 323, 2613, 12, 848, 291, 11030, 389, 279, 1290, 11, 264, 9761, 44647, 15134, 3403, 11,
    323, 3267, 279, 22360, 91830, 389, 279, 2115, 264, 6176, 16301, 33581, 448, 11794, 1786, 5677, 38935,
    1212, 264, 2797, 6303, 12884, 151645, 198, 151644, 77091, 198};
inline constexpr int conditioning_begin = 34;

}
