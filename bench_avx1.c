#define _POSIX_C_SOURCE 200809L
#include "core_layout.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

int main(void) {
    _Alignas(32) int16_t cur[STATE_DIM];
    _Alignas(32) int16_t out_scalar[STATE_DIM];
    _Alignas(32) int16_t out_avx1[STATE_DIM];

    /* 1. Teste exaustivo de equivalencia (incluindo extremos -32767, -1, 0, 1, 32767) */
    uint32_t rng = 0xDEADBEEFU;
    for (uint32_t trial = 0; trial < 1000U; ++trial) {
        for (uint32_t i = 0; i < STATE_DIM; ++i) {
            uint32_t r = xorshift32(&rng);
            if (trial == 0U && i < 8U) {
                static const int16_t edges[8] = { -32767, -32766, -8, -1, 0, 1, 8, 32767 };
                cur[i] = edges[i];
            } else {
                cur[i] = (int16_t)((int32_t)(r % 65535U) - 32767);
            }
        }
        EventMsg ev = {
            (uint64_t)trial,
            (uint16_t)(xorshift32(&rng) & 0xFFFFU),
            0U,
            xorshift32(&rng)
        };
        step_working_scalar(cur, out_scalar, ev);
        step_working(cur, out_avx1, ev);
        if (memcmp(out_scalar, out_avx1, sizeof(out_scalar)) != 0) {
            for (uint32_t i = 0; i < STATE_DIM; ++i) {
                if (out_scalar[i] != out_avx1[i]) {
                    fprintf(stderr, "DIVERGENCIA trial=%u i=%u cur=%d neigh=%d scalar=%d avx1=%d\n",
                            trial, i, cur[i], cur[(i + 1U) & (STATE_DIM - 1U)],
                            out_scalar[i], out_avx1[i]);
                    return 1;
                }
            }
        }
    }
    printf("Equivalencia escalar vs AVX1: 1.000 ensaios (4.096.000 celulas) = 0 divergencias!\n");

    /* 2. Benchmark: 100.000 ticks de 4.096 celulas */
    const uint32_t ITERS = 100000U;
    EventMsg bench_ev = { 42ULL, EV_GENERIC, 0U, 777U };

    memcpy(out_scalar, cur, sizeof(cur));
    double t0 = now_sec();
    for (uint32_t it = 0; it < ITERS; ++it) {
        step_working_scalar(out_scalar, cur, bench_ev);
        step_working_scalar(cur, out_scalar, bench_ev);
    }
    double dt_scalar = now_sec() - t0;

    memcpy(out_avx1, cur, sizeof(cur));
    double t1 = now_sec();
    for (uint32_t it = 0; it < ITERS; ++it) {
        step_working(out_avx1, cur, bench_ev);
        step_working(cur, out_avx1, bench_ev);
    }
    double dt_avx1 = now_sec() - t1;

    double total_ticks = (double)ITERS * 2.0;
    double us_scalar = (dt_scalar * 1e6) / total_ticks;
    double us_avx1   = (dt_avx1   * 1e6) / total_ticks;
    double speedup   = dt_scalar / dt_avx1;

    printf("Benchmark (%u ticks x %u celulas):\n", ITERS * 2U, STATE_DIM);
    printf("  Escalar : %.4f s (%.3f us/tick)\n", dt_scalar, us_scalar);
    printf("  AVX1    : %.4f s (%.3f us/tick)\n", dt_avx1,   us_avx1);
    printf("  Speedup : %.2fx\n", speedup);
    printf("  Check   : out_scalar[0]=%d out_avx1[0]=%d\n", out_scalar[0], out_avx1[0]);
    return 0;
}
