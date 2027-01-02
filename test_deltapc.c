#include "deltapc_engine.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float cosine_all(const DeltaPcNet *net,
                        float g1[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM],
                        float g2[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM]) {
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (uint32_t l = 0U; l < net->num_layers; l++) {
        uint32_t sz = net->dims[l] * net->dims[l + 1U];
        for (uint32_t i = 0U; i < sz; i++) {
            double a = (double)g1[l][i];
            double b = (double)g2[l][i];
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
        }
    }
    return (float)(dot / (sqrt(n1) * sqrt(n2) + 1e-12));
}

int main(void) {
    /* 1) Invariante de quantizacao 3-bit [-3..+3] */
    assert(deltapc_quant3_clamp(-99) == -3);
    assert(deltapc_quant3_clamp(0) == 0);
    assert(deltapc_quant3_clamp(42) == 3);

    /* 2) Rede L=6 camadas (32->32->32->32->32->32->8) */
    const uint32_t dims[7] = { 32U, 32U, 32U, 32U, 32U, 32U, 8U };
    const uint32_t B = 16U;

    DeltaPcNet *net = (DeltaPcNet *)calloc(1U, sizeof(DeltaPcNet));
    assert(net != NULL);
    assert(deltapc_init(net, 6U, dims, 2027U) == 0);

    float X[16U * 32U];
    float Y[16U * 8U];
    for (uint32_t b = 0U; b < B; b++) {
        uint32_t cls = b % 8U;
        for (uint32_t j = 0U; j < 32U; j++) {
            float angle = 0.35f * (float)(cls + 1U) * (float)(j + 1U);
            X[b * 32U + j] = sinf(angle) + 0.15f * cosf((float)(b + j));
        }
        for (uint32_t c = 0U; c < 8U; c++) {
            Y[b * 8U + c] = (c == cls) ? 1.0f : 0.0f;
        }
    }

    /* 3) Paridade de gradiente: TanPC e DeltaPC vs Backprop exato */
    static float g_bp[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM];
    deltapc_prepare_weights(net, 0);
    float loss0 = deltapc_backprop_grads(net, X, Y, B, g_bp);

    DeltaPcStepStats st_tan = deltapc_train_step(net, X, Y, B, DPC_MODE_TANPC, 45U, 1e-2f, 0.0f, 0.0f, 0);
    float cos_tan = cosine_all(net, net->gW, g_bp);

    DeltaPcStepStats st_dpc = deltapc_train_step(net, X, Y, B, DPC_MODE_DELTAPC, 45U, 1e-2f, 0.02f, 0.0f, 0);
    float cos_dpc = cosine_all(net, net->gW, g_bp);

    printf("[test_deltapc] sizeof(DeltaPcNet)=%zu B | loss0=%.4f\n", sizeof(DeltaPcNet), loss0);
    printf("[test_deltapc] TanPC  cos_BP=%.4f | early_exit=%.1f%%\n", cos_tan, st_tan.early_exit_pct);
    printf("[test_deltapc] DeltaPC cos_BP=%.4f | early_exit=%.1f%%\n", cos_dpc, st_dpc.early_exit_pct);
    assert(cos_tan > 0.99f);
    assert(cos_dpc > 0.98f);
    assert(st_dpc.active_updates <= st_dpc.max_updates);

    /* 4) Treino online 3-bit QAT sem backprop (30 passos) */
    float first_loss = 0.0f, last_loss = 0.0f;
    float sum_ee = 0.0f;
    for (uint32_t ep = 0U; ep < 30U; ep++) {
        DeltaPcStepStats st = deltapc_train_step(net, X, Y, B, DPC_MODE_DELTAPC, 45U, 1e-2f, 0.02f, 0.35f, 1);
        if (ep == 0U) first_loss = st.loss;
        last_loss = st.loss;
        sum_ee += st.early_exit_pct;
    }
    printf("[test_deltapc] DeltaPC 3-bit QAT (30 steps): loss %.4f -> %.4f | avg_early_exit=%.1f%%\n",
           first_loss, last_loss, sum_ee / 30.0f);
    assert(last_loss < first_loss * 0.55f);

    free(net);
    printf("DELTAPC C11 AVX1 TEST OK!\n");
    return 0;
}
