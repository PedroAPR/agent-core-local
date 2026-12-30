#ifndef SPECTRAL_PROJ_H
#define SPECTRAL_PROJ_H

#include <stddef.h>
#include <stdint.h>

/*
 * Nao-linearidade bilinear local 1D:
 *   out[i] = in[i] * (in[i-1] - 2*in[i] + in[i+1])  (com borda circular)
 * Sem exp, tanh ou branches — espelho exato de MiniJax.bilinearCurv1D.
 */
void bilinear_curv_1d(const int16_t *in, int32_t *out, size_t n);

/*
 * Projecao deterministica de pesos por wraparound em uint64_t (estilo 154 bytes):
 *   W(c, d) = (uint64_t)c^(11 + d) mod 2^64 interpretado como int64_t.
 * Espelho bit a bit de MiniJax.modWeight64.
 */
int64_t mod_weight_i64(uint8_t seed_byte, uint32_t class_idx);

/*
 * Classificador linear sem matriz de pesos na RAM: gera pesos on-the-fly
 * a partir de uma semente compacta `seed[n_feat]` (ex: 32 bytes) e retorna
 * a classe com maior score (0 .. n_classes-1).
 */
uint32_t predict_modular_seed(const int32_t *features, size_t n_feat,
                              const uint8_t *seed, uint32_t n_classes);

#endif /* SPECTRAL_PROJ_H */
