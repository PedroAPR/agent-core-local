#include "spectral_proj.h"
#include <string.h>
#if defined(__AVX__) && defined(__SSE4_1__)
#include <immintrin.h>
#endif

void bilinear_curv_1d(const int16_t *in, int32_t *out, size_t n) {
    if (in == NULL || out == NULL || n == 0U) return;
    for (size_t i = 0U; i < n; ++i) {
        size_t prev_idx = (i == 0U) ? (n - 1U) : (i - 1U);
        size_t next_idx = (i + 1U == n) ? 0U : (i + 1U);
        int32_t prev = (int32_t)in[prev_idx];
        int32_t curr = (int32_t)in[i];
        int32_t next = (int32_t)in[next_idx];
        out[i] = curr * (prev - 2 * curr + next);
    }
}

int64_t mod_weight_i64(uint8_t seed_byte, uint32_t class_idx) {
    uint64_t base = (uint64_t)seed_byte;
    uint64_t acc  = 1ULL;
    uint32_t exp  = 11U + class_idx;
    for (uint32_t k = 0U; k < exp; ++k) {
        acc *= base; /* wraparound modulo 2^64 bem definido em C11 para uint64_t */
    }
    int64_t signed_w;
    memcpy(&signed_w, &acc, sizeof(signed_w));
    return signed_w;
}

uint32_t predict_modular_seed_bias(const int32_t *features, size_t n_feat,
                                   const uint8_t *seed, const int8_t *bias,
                                   uint32_t n_classes) {
    if (features == NULL || seed == NULL || n_feat == 0U || n_classes == 0U) {
        return 0U;
    }
    uint32_t best_cls   = 0U;
    int64_t  best_score = INT64_MIN;

    for (uint32_t c = 0U; c < n_classes; ++c) {
        int64_t score = (bias != NULL) ? ((int64_t)bias[c] * MODULAR_BIAS_SCALE) : 0LL;
        for (size_t k = 0U; k < n_feat; ++k) {
            /* Usa os 24 bits mais significativos do peso modular para evitar overflow */
            int64_t w = mod_weight_i64(seed[k], c) >> 40;
            score += (int64_t)features[k] * w;
        }
        if (score > best_score) {
            best_score = score;
            best_cls   = c;
        }
    }
    return best_cls;
}

uint32_t predict_modular_seed(const int32_t *features, size_t n_feat,
                              const uint8_t *seed, uint32_t n_classes) {
    return predict_modular_seed_bias(features, n_feat, seed, NULL, n_classes);
}

int32_t leaky_relu_s3_scalar(int32_t x) {
    /* Shift aritmetico equivalente a Int.fdiv x 8 no Lean 4 (sem UB em INT32_MIN) */
    if (x >= 0) return x;
    if (x == INT32_MIN) return -268435456;
    return -((-x + 7) / 8);
}

void leaky_relu_s3_vec(const int32_t *in, int32_t *out, size_t n) {
    if (in == NULL || out == NULL || n == 0U) return;
    size_t i = 0U;
#if defined(__AVX__) && defined(__SSE4_1__)
    /* Identidade branchless provada em MiniJax.leakyReluS3_eq_max_shift:
     *   leaky_relu_s3(x) == max(x, x >> 3)  (2 instrucoes AVX1: vpsrad + vpmaxsd) */
    for (; i + 4U <= n; i += 4U) {
        __m128i v = _mm_loadu_si128((const __m128i *)(in + i));
        __m128i s = _mm_srai_epi32(v, 3);
        __m128i r = _mm_max_epi32(v, s);
        _mm_storeu_si128((__m128i *)(out + i), r);
    }
#endif
    for (; i < n; ++i) {
        out[i] = leaky_relu_s3_scalar(in[i]);
    }
}

void clifford_interact_f32(const float *h, const float *ctx,
                           size_t D, size_t shift,
                           float *out_dot, float *out_wedge) {
    if (!h || !ctx || !out_dot || !out_wedge || D == 0U) return;
    size_t s = shift % D;
    size_t split = D - s;
    size_t i = 0U;

#ifdef __AVX__
    const __m256 v_alpha = _mm256_set1_ps(0.125f);
    for (; i + 8U <= split; i += 8U) {
        __m256 vh  = _mm256_loadu_ps(h + i);
        __m256 vc  = _mm256_loadu_ps(ctx + i);
        __m256 vhs = _mm256_loadu_ps(h + i + s);
        __m256 vcs = _mm256_loadu_ps(ctx + i + s);

        __m256 hc  = _mm256_mul_ps(vh, vcs);
        __m256 ch  = _mm256_mul_ps(vc, vhs);
        __m256 w   = _mm256_sub_ps(hc, ch);
        __m256 d   = _mm256_max_ps(hc, _mm256_mul_ps(hc, v_alpha));

        _mm256_storeu_ps(out_dot + i, d);
        _mm256_storeu_ps(out_wedge + i, w);
    }
#endif
    for (; i < split; ++i) {
        float hc = h[i] * ctx[i + s];
        float ch = ctx[i] * h[i + s];
        float ds = hc * 0.125f;
        out_dot[i]   = (hc > ds) ? hc : ds;
        out_wedge[i] = hc - ch;
    }
    for (; i < D; ++i) {
        size_t j = i + s - D;
        float hc = h[i] * ctx[j];
        float ch = ctx[i] * h[j];
        float ds = hc * 0.125f;
        out_dot[i]   = (hc > ds) ? hc : ds;
        out_wedge[i] = hc - ch;
    }
}
