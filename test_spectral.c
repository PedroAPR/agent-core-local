#include "spectral_proj.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    /* 1. Sinal constante -> curvatura bilinear identicamente zero (teorema Lean 4) */
    const int16_t constant_sig[8] = { 42, 42, 42, 42, 42, 42, 42, 42 };
    int32_t out_const[8];
    bilinear_curv_1d(constant_sig, out_const, 8U);
    for (size_t i = 0U; i < 8U; ++i) {
        assert(out_const[i] == 0);
    }

    /* 2. Sinal nao-constante: verifica valores exatos */
    const int16_t wave[8] = { 0, 10, 20, 10, 0, -10, -20, -10 };
    int32_t out_wave[8];
    bilinear_curv_1d(wave, out_wave, 8U);
    /* i=2: curr=20, prev=10, next=10 -> 20*(10 - 40 + 10) = -400 */
    assert(out_wave[2] == -400);
    /* i=6: curr=-20, prev=-10, next=-10 -> -20*(-10 + 40 - 10) = -400 */
    assert(out_wave[6] == -400);

    /* 3. Pesos modulares uint64_t (espelho de MiniJax.modWeight64) */
    const uint8_t sample_bytes[4] = { 37U, 65U, 97U, 123U };
    for (size_t i = 0U; i < 4U; ++i) {
        int64_t w0 = mod_weight_i64(sample_bytes[i], 0U);
        int64_t w1 = mod_weight_i64(sample_bytes[i], 1U);
        printf("modWeight64(%u, 0)=%" PRId64 " | modWeight64(%u, 1)=%" PRId64 "\n",
               sample_bytes[i], w0, sample_bytes[i], w1);
    }

    /* 4. Classificador modular deterministico sem matriz de pesos na RAM (com e sem bias) */
    const uint8_t seed[8] = { 37U, 65U, 97U, 123U, 41U, 73U, 89U, 101U };
    const int8_t  bias[4] = { -120, -120, -120, 127 };
    uint32_t cls = predict_modular_seed(out_wave, 8U, seed, 4U);
    assert(cls < 4U);
    uint32_t cls_b = predict_modular_seed_bias(out_wave, 8U, seed, bias, 4U);
    assert(cls_b < 4U);
    printf("predict_modular_seed -> classe=%u | com bias -> classe=%u (0 bytes de matriz na RAM)\n",
           cls, cls_b);

    /* 5. Ativacao leaky_relu_s3 (AVX1 branchless 2 ops vs escalar, incluindo extremos) */
    const int32_t l_in[11] = { INT32_MIN, -1000, -17, -9, -8, -1, 0, 1, 7, 8, 1000 };
    int32_t l_out[11];
    leaky_relu_s3_vec(l_in, l_out, 11U);
    for (size_t i = 0U; i < 11U; ++i) {
        int32_t ref = leaky_relu_s3_scalar(l_in[i]);
        assert(l_out[i] == ref);
    }
    assert(l_out[0] == -268435456 && l_out[3] == -2 && l_out[4] == -1 && l_out[5] == -1);
    assert(l_out[6] == 0 && l_out[7] == 1 && l_out[10] == 1000);
    printf("leaky_relu_s3 (AVX1 vpsrad+vpmaxsd): [-1000,-9,-8,-1,0,8] -> [%d,%d,%d,%d,%d,%d]\n",
           l_out[1], l_out[3], l_out[4], l_out[5], l_out[6], l_out[9]);

    printf("TODOS OS TESTES ESPECTRAIS/MODULARES PASSARAM!\n");
    return 0;
}
