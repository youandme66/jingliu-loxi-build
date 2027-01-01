#include "stream-state.h"
#include <array>
#include <cassert>
#include <numeric>
int main() {
    std::array<int, JlStreamState::poolSize> pool;
    std::iota(pool.begin(), pool.end(), 0);
    std::mt19937 rng(43);
    JlStreamState live;
    int frames = 0, prev = -1;
    for (int i = 0; i < 100000; ++i) {
        assert(live.stage == std::min(i, 5));
        assert(live.frames() == (i ? 4 : 5));
        assert(live.offset() + live.frames() <= 9);
        assert(live.noise >= 0 && live.noise < live.poolSize);
        assert((pool[live.noise] == 0) == (i == 0));
        assert(pool[live.noise] != prev);
        prev = pool[live.noise];
        frames += live.frames();
        if(i==30 || i==31 || i==62) assert(frames==5+4*i);
        live.advance(pool, rng);
    }
    assert(frames == 400001);
}
