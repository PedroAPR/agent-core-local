#ifndef DELTAPC_ENGINE_H
#define DELTAPC_ENGINE_H

#include <stdint.h>
#include <stddef.h>

/*
 * Motor DeltaPC / TanPC nativo em C11 AVX1 (arXiv:2612.49276 — Forasassi, Qi, Salvatori 2026)
 * - Zero malloc no hot loop (buffers estaticos alinhados a 32 bytes)
 * - Fix 1: Precisoes equilibradas via power iteration local (sigma_L = 1)
 * - Fix 2: Heavy-ball momentum na banda espectral conhecida [lam_min, lam_max]
 * - Fix 3/4: Deslocamento v_l = dx_l / sigma_l separado (TanPC e DeltaPC online)
 * - Secao 5: Parada local por vertice (early-exit) + Quantizacao simetrica 3-bit [-3..+3]
 */

#define DPC_MAX_LAYERS 6U
#define DPC_MAX_DIM    64U
#define DPC_MAX_BATCH  32U

typedef enum {
    DPC_MODE_TANPC   = 0, /* Jacobiano no estado livre x* (Fix 3) */
    DPC_MODE_DELTAPC = 1  /* Jacobiano no estado vivo x* + sigma*v (Fix 4 online) */
} DeltaPcMode;

typedef struct {
    uint32_t num_layers;
    uint32_t dims[DPC_MAX_LAYERS + 1U]; /* dims[0]=in .. dims[L]=out */

    /* Pesos mestre fp32 e copia quantizada (3-bit simetrico ou fp32) */
    _Alignas(32) float W[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM];
    _Alignas(32) float W_eff[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM];
    _Alignas(32) float gW[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM];

    /* Escalas equilibradas sigma[0..L] (sigma[L] = 1.0) */
    float sigma[DPC_MAX_LAYERS + 1U];

    /* Buffers estaticos de relaxamento (zero malloc) */
    _Alignas(32) float x_free[DPC_MAX_LAYERS + 1U][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float z_free[DPC_MAX_LAYERS][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float dact[DPC_MAX_LAYERS][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float v[DPC_MAX_LAYERS + 1U][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float v_prev[DPC_MAX_LAYERS + 1U][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float v_next[DPC_MAX_LAYERS + 1U][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float e_tilde[DPC_MAX_LAYERS + 1U][DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float dC_dxL[DPC_MAX_BATCH * DPC_MAX_DIM];
} DeltaPcNet;

typedef struct {
    float    loss;
    uint32_t active_updates;
    uint32_t max_updates;
    float    early_exit_pct;
} DeltaPcStepStats;

/* Quantizacao simetrica 3-bit exata: clamp para [-3, +3] (espelho de DeltaPc.lean) */
int32_t deltapc_quant3_clamp(int32_t q);

/* Inicializa rede com sementes deterministicas (sem malloc) */
int deltapc_init(DeltaPcNet *net, uint32_t num_layers, const uint32_t *dims, uint32_t seed);

/* Aplica quantizacao 3-bit simetrica em W -> W_eff (se q3 != 0) ou copia fp32 */
void deltapc_prepare_weights(DeltaPcNet *net, int use_3bit);

/* Forward pass livre (preenche x_free, z_free e retorna perda MSE/CE) */
float deltapc_forward(DeltaPcNet *net, const float *X, const float *Y_onehot, uint32_t batch);

/* Fix 1: Estima ganhos locais via power iteration e equilibra sigma[0..L] (sigma[L]=1) */
void deltapc_equilibrate_scales(DeltaPcNet *net, uint32_t batch);

/* Backpropagation exato de referencia (para auditar cosseno em testes) */
float deltapc_backprop_grads(DeltaPcNet *net, const float *X, const float *Y_onehot,
                             uint32_t batch, float out_gW[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM]);

/* Relaxamento TanPC / DeltaPC com Heavy-Ball Momentum + Parada Local + Update de pesos */
DeltaPcStepStats deltapc_train_step(DeltaPcNet *net, const float *X, const float *Y_onehot,
                                    uint32_t batch, DeltaPcMode mode, uint32_t relax_steps,
                                    float beta, float local_tol, float lr, int use_3bit);

#endif /* DELTAPC_ENGINE_H */
