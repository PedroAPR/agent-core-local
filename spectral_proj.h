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

#define MODULAR_BIAS_SCALE 1000000LL

/*
 * Classificador linear sem matriz de pesos na RAM: gera pesos on-the-fly
 * a partir de uma semente compacta `seed[n_feat]` (ex: 64 ou 128 bytes) e retorna
 * a classe com maior score (0 .. n_classes-1).
 */
uint32_t predict_modular_seed(const int32_t *features, size_t n_feat,
                              const uint8_t *seed, uint32_t n_classes);

/*
 * Variante com bias compacto de 1 byte por classe (`bias[n_classes]` em int8_t):
 *   score[c] = (int64_t)bias[c] * MODULAR_BIAS_SCALE + sum_k(features[k] * (W(seed[k], c) >> 40))
 * Total para 128 features + 10 classes = 138 bytes (zero matriz na RAM).
 */
uint32_t predict_modular_seed_bias(const int32_t *features, size_t n_feat,
                                   const uint8_t *seed, const int8_t *bias,
                                   uint32_t n_classes);

/*
 * Ativacao Leaky ReLU hardcoded (alpha = 1/8 via shift aritmetico >> 3):
 *   f(x) = max(x, x >> 3) — identidade provada em MiniJax.leakyReluS3_eq_max_shift.
 * Versao vetorizada usa apenas 2 instrucoes AVX1 (vpsrad + vpmaxsd), zero branches.
 */
int32_t leaky_relu_s3_scalar(int32_t x);
void    leaky_relu_s3_vec(const int32_t *in, int32_t *out, size_t n);

/*
 * Produto Geometrico de Clifford Deslocado (CliffordNet, arXiv:2601.06793v2)
 * fundido em registradores AVX1 (zero copia/torch.roll, zero malloc):
 *   out_dot[c]   = leaky_relu_s3(h[c] * ctx[(c + shift) % D])
 *   out_wedge[c] = h[c] * ctx[(c + shift) % D] - ctx[c] * h[(c + shift) % D]
 * Espelho exato das provas em MiniJax.cliffordWedge / MiniJax.cliffordInner.
 */
void clifford_interact_f32(const float *h, const float *ctx,
                           size_t D, size_t shift,
                           float *out_dot, float *out_wedge);

#endif /* SPECTRAL_PROJ_H */
