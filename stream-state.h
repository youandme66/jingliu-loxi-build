#pragma once
#include <algorithm>
#include <random>

// DiT reaches its sliding-window RoPE position after chunk 5. The first noise
// block is double-sized and must never be reused by steady-state chunks.
struct JlStreamState {
    static constexpr int poolSize = 31;
    int stage = 0;
    int noise = 0;
    int frames() const { return stage ? 4 : 5; }
    int offset() const { return stage ? 5 : 0; }
    template<class Pool, class Engine>
    void advance(Pool& pool, Engine& rng) {
        if (stage < 5) ++stage;
        if (++noise == poolSize) {
            const auto last = pool[poolSize - 1];
            std::shuffle(pool.begin() + 1, pool.begin() + poolSize, rng);
            if (pool[1] == last) std::swap(pool[1], pool[2]);
            noise = 1;
        }
    }
};
