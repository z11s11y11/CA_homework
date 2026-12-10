#pragma once
// Deterministic input generator shared by the GPU variants and the CPU
// reference, so both see bit-identical data without any input files.
#include <cstdint>
#include <cstddef>

inline uint64_t splitmix64(uint64_t &x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform in [-1, 1), exactly representable in float.
inline float rng_next(uint64_t &s) {
    return (float)((double)(splitmix64(s) >> 40) / 8388608.0 - 1.0);
}

inline void fill_random(float *p, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) p[i] = rng_next(s);
}

inline void fill_random(double *p, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) p[i] = (double)rng_next(s);
}
