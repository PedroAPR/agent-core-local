#include "deltapc_engine.h"

#include <math.h>
#include <string.h>

static uint32_t lcg_next(uint32_t *state) {
    *state = (*state * 1664525U) + 1013904223U;
    return *state;
}

static float rand_sym(uint32_t *state) {
    uint32_t r = lcg_next(state) >> 8;
    return ((float)r / 8388608.0f) - 1.0f; /* [-1, 1] */
}

int32_t deltapc_quant3_clamp(int32_t q) {
    if (q < -3) return -3;
    if (q > 3)  return 3;
    return q;
}

int deltapc_init(DeltaPcNet *net, uint32_t num_layers, const uint32_t *dims, uint32_t seed) {
    if (net == NULL || dims == NULL || num_layers == 0U || num_layers > DPC_MAX_LAYERS) {
        return -1;
    }
    memset(net, 0, sizeof(*net));
    net->num_layers = num_layers;
    for (uint32_t l = 0U; l <= num_layers; l++) {
        if (dims[l] == 0U || dims[l] > DPC_MAX_DIM) {
            return -1;
        }
        net->dims[l] = dims[l];
        net->sigma[l] = 1.0f;
    }

    /* Ganhos propositalmente heterogeneos para validar equilibracao de precisoes */
    static const float gain_pat[DPC_MAX_LAYERS] = { 1.30f, 0.70f, 1.35f, 0.65f, 1.25f, 0.85f };
    uint32_t st = seed ? seed : 2027U;
    for (uint32_t l = 0U; l < num_layers; l++) {
        uint32_t din = dims[l];
        uint32_t dout = dims[l + 1U];
        float scale = gain_pat[l] / sqrtf((float)din);
        for (uint32_t i = 0U; i < din * dout; i++) {
            net->W[l][i] = rand_sym(&st) * scale;
        }
    }
    deltapc_prepare_weights(net, 0);
    return 0;
}

void deltapc_prepare_weights(DeltaPcNet *net, int use_3bit) {
    for (uint32_t l = 0U; l < net->num_layers; l++) {
        uint32_t n = net->dims[l] * net->dims[l + 1U];
        if (!use_3bit) {
            memcpy(net->W_eff[l], net->W[l], n * sizeof(float));
            continue;
        }
        float max_abs = 0.0f;
        for (uint32_t i = 0U; i < n; i++) {
            float a = fabsf(net->W[l][i]);
            if (a > max_abs) max_abs = a;
        }
        float step = (max_abs / 3.0f) + 1e-8f;
        for (uint32_t i = 0U; i < n; i++) {
            float scaled = net->W[l][i] / step;
            int32_t q = (int32_t)lroundf(scaled);
            q = deltapc_quant3_clamp(q);
            net->W_eff[l][i] = (float)q * step;
        }
    }
}

/* C = A (B x K) * W (K x N) */
static void matmul_nt(const float *A, const float *W, float *C,
                      uint32_t B, uint32_t K, uint32_t N) {
    for (uint32_t b = 0U; b < B; b++) {
        const float *arow = A + b * K;
        float *crow = C + b * N;
        for (uint32_t j = 0U; j < N; j++) {
            crow[j] = 0.0f;
        }
        for (uint32_t k = 0U; k < K; k++) {
            float av = arow[k];
            const float *wrow = W + k * N;
            for (uint32_t j = 0U; j < N; j++) {
                crow[j] += av * wrow[j];
            }
        }
    }
}

/* C = A (B x N) * W^T (N x K) -> (B x K) */
static void matmul_wt(const float *A, const float *W, float *C,
                      uint32_t B, uint32_t K, uint32_t N) {
    for (uint32_t b = 0U; b < B; b++) {
        const float *arow = A + b * N;
        float *crow = C + b * K;
        for (uint32_t k = 0U; k < K; k++) {
            const float *wrow = W + k * N;
            float acc = 0.0f;
            for (uint32_t j = 0U; j < N; j++) {
                acc += arow[j] * wrow[j];
            }
            crow[k] = acc;
        }
    }
}

/* G = X^T (K x B) * E (B x N) -> (K x N) */
static void matmul_xt_e(const float *X, const float *E, float *G,
                        uint32_t B, uint32_t K, uint32_t N) {
    for (uint32_t i = 0U; i < K * N; i++) {
        G[i] = 0.0f;
    }
    for (uint32_t b = 0U; b < B; b++) {
        const float *xrow = X + b * K;
        const float *erow = E + b * N;
        for (uint32_t k = 0U; k < K; k++) {
            float xv = xrow[k];
            float *grow = G + k * N;
            for (uint32_t j = 0U; j < N; j++) {
                grow[j] += xv * erow[j];
            }
        }
    }
}

float deltapc_forward(DeltaPcNet *net, const float *X, const float *Y_onehot, uint32_t batch) {
    uint32_t L = net->num_layers;
    memcpy(net->x_free[0], X, batch * net->dims[0] * sizeof(float));

    for (uint32_t l = 0U; l < L; l++) {
        uint32_t din = net->dims[l];
        uint32_t dout = net->dims[l + 1U];
        matmul_nt(net->x_free[l], net->W_eff[l], net->z_free[l], batch, din, dout);
        if (l + 1U < L) {
            for (uint32_t i = 0U; i < batch * dout; i++) {
                float t = tanhf(net->z_free[l][i]);
                net->x_free[l + 1U][i] = t;
                net->dact[l][i] = 1.0f - (t * t);
            }
        } else {
            for (uint32_t i = 0U; i < batch * dout; i++) {
                net->x_free[l + 1U][i] = net->z_free[l][i];
                net->dact[l][i] = 1.0f;
            }
        }
    }

    /* Softmax Cross-Entropy e gradiente na saida dC/dx_L */
    uint32_t out_d = net->dims[L];
    float loss = 0.0f;
    float inv_b = 1.0f / (float)batch;
    for (uint32_t b = 0U; b < batch; b++) {
        const float *logits = net->x_free[L] + b * out_d;
        const float *yt = Y_onehot + b * out_d;
        float *grad = net->dC_dxL + b * out_d;

        float m = logits[0];
        for (uint32_t j = 1U; j < out_d; j++) {
            if (logits[j] > m) m = logits[j];
        }
        float sum = 0.0f;
        for (uint32_t j = 0U; j < out_d; j++) {
            float e = expf(logits[j] - m);
            grad[j] = e;
            sum += e;
        }
        float inv_s = 1.0f / (sum + 1e-12f);
        for (uint32_t j = 0U; j < out_d; j++) {
            float p = grad[j] * inv_s;
            if (yt[j] > 0.5f) {
                loss -= logf(p + 1e-8f);
            }
            grad[j] = (p - yt[j]) * inv_b;
        }
    }
    return loss * inv_b;
}

void deltapc_equilibrate_scales(DeltaPcNet *net, uint32_t batch) {
    uint32_t L = net->num_layers;
    net->sigma[0] = 1.0f;

    float u[DPC_MAX_DIM];
    float tmp[DPC_MAX_DIM];

    for (uint32_t l = 0U; l < L; l++) {
        uint32_t din = net->dims[l];
        uint32_t dout = net->dims[l + 1U];
        const float *W = net->W_eff[l];

        for (uint32_t j = 0U; j < dout; j++) u[j] = 1.0f / sqrtf((float)dout);
        for (uint32_t it = 0U; it < 5U; it++) {
            /* tmp = W * u (din) */
            float nrm = 0.0f;
            for (uint32_t k = 0U; k < din; k++) {
                float acc = 0.0f;
                for (uint32_t j = 0U; j < dout; j++) acc += W[k * dout + j] * u[j];
                tmp[k] = acc;
                nrm += acc * acc;
            }
            float inv = 1.0f / (sqrtf(nrm) + 1e-8f);
            for (uint32_t k = 0U; k < din; k++) tmp[k] *= inv;

            /* u = W^T * tmp (dout) */
            nrm = 0.0f;
            for (uint32_t j = 0U; j < dout; j++) {
                float acc = 0.0f;
                for (uint32_t k = 0U; k < din; k++) acc += W[k * dout + j] * tmp[k];
                u[j] = acc;
                nrm += acc * acc;
            }
            inv = 1.0f / (sqrtf(nrm) + 1e-8f);
            for (uint32_t j = 0U; j < dout; j++) u[j] *= inv;
        }
        /* wnorm = ||W * u|| */
        float nrm2 = 0.0f;
        for (uint32_t k = 0U; k < din; k++) {
            float acc = 0.0f;
            for (uint32_t j = 0U; j < dout; j++) acc += W[k * dout + j] * u[j];
            nrm2 += acc * acc;
        }
        float wnorm = sqrtf(nrm2);

        float dmax = 1.0f;
        if (l + 1U < L) {
            dmax = 0.0f;
            for (uint32_t i = 0U; i < batch * dout; i++) {
                float a = fabsf(net->dact[l][i]);
                if (a > dmax) dmax = a;
            }
        }
        float gain = wnorm * dmax;
        if (gain < 0.15f) gain = 0.15f;
        net->sigma[l + 1U] = net->sigma[l] * gain;
    }

    float sL = net->sigma[L];
    if (sL > 1e-12f) {
        for (uint32_t l = 0U; l <= L; l++) {
            net->sigma[l] /= sL;
        }
    }
}

float deltapc_backprop_grads(DeltaPcNet *net, const float *X, const float *Y_onehot,
                             uint32_t batch, float out_gW[DPC_MAX_LAYERS][DPC_MAX_DIM * DPC_MAX_DIM]) {
    uint32_t L = net->num_layers;
    float loss = deltapc_forward(net, X, Y_onehot, batch);

    _Alignas(32) float delta[DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float prev_delta[DPC_MAX_BATCH * DPC_MAX_DIM];
    memcpy(delta, net->dC_dxL, batch * net->dims[L] * sizeof(float));

    for (int l = (int)L - 1; l >= 0; l--) {
        uint32_t ul = (uint32_t)l;
        uint32_t din = net->dims[ul];
        uint32_t dout = net->dims[ul + 1U];

        /* dL/dz_l = delta * dact_l */
        for (uint32_t i = 0U; i < batch * dout; i++) {
            delta[i] *= net->dact[ul][i];
        }
        matmul_xt_e(net->x_free[ul], delta, out_gW[ul], batch, din, dout);
        if (l > 0) {
            matmul_wt(delta, net->W_eff[ul], prev_delta, batch, din, dout);
            memcpy(delta, prev_delta, batch * din * sizeof(float));
        }
    }
    return loss;
}

DeltaPcStepStats deltapc_train_step(DeltaPcNet *net, const float *X, const float *Y_onehot,
                                    uint32_t batch, DeltaPcMode mode, uint32_t relax_steps,
                                    float beta, float local_tol, float lr, int use_3bit) {
    DeltaPcStepStats st = { 0.0f, 0U, 0U, 0.0f };
    if (net == NULL || batch == 0U || batch > DPC_MAX_BATCH) return st;

    uint32_t L = net->num_layers;
    deltapc_prepare_weights(net, use_3bit);
    st.loss = deltapc_forward(net, X, Y_onehot, batch);
    deltapc_equilibrate_scales(net, batch);

    /* Fix 2: Heavy-Ball Momentum na banda espectral conhecida [lam_min, lam_max] */
    float lam_min = 1.0f / (float)(L * L);
    if (lam_min < 0.08f) lam_min = 0.08f;
    float lam_max = 4.2f;
    float sq_max = sqrtf(lam_max);
    float sq_min = sqrtf(lam_min);
    float sq_kap = sq_max / sq_min;
    float alpha = 4.0f / ((sq_max + sq_min) * (sq_max + sq_min));
    float mu = ((sq_kap - 1.0f) / (sq_kap + 1.0f));
    mu = mu * mu;

    for (uint32_t l = 0U; l <= L; l++) {
        uint32_t sz = batch * net->dims[l];
        memset(net->v[l], 0, sz * sizeof(float));
        memset(net->v_prev[l], 0, sz * sizeof(float));
    }

    /* Norma do sinal de nudge na saida para parada local relativa */
    float nudge_nrm2 = 0.0f;
    for (uint32_t i = 0U; i < batch * net->dims[L]; i++) {
        float nv = beta * net->dC_dxL[i];
        nudge_nrm2 += nv * nv;
    }
    float nudge_nrm = sqrtf(nudge_nrm2) + 1e-12f;

    _Alignas(32) float tmp_buf[DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float g_buf[DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float x_live[DPC_MAX_BATCH * DPC_MAX_DIM];
    _Alignas(32) float dact_cur[DPC_MAX_LAYERS][DPC_MAX_BATCH * DPC_MAX_DIM];

    for (uint32_t l = 0U; l < L; l++) {
        memcpy(dact_cur[l], net->dact[l], batch * net->dims[l + 1U] * sizeof(float));
    }

    st.max_updates = relax_steps * L;

    for (uint32_t t = 0U; t < relax_steps; t++) {
        /* Em DeltaPC (Fix 4), atualiza derivada local no estado vivo x* + sigma*v */
        if (mode == DPC_MODE_DELTAPC) {
            for (uint32_t l = 0U; l + 1U < L; l++) {
                uint32_t din = net->dims[l];
                uint32_t dout = net->dims[l + 1U];
                float sig = net->sigma[l];
                for (uint32_t i = 0U; i < batch * din; i++) {
                    x_live[i] = net->x_free[l][i] + sig * net->v[l][i];
                }
                matmul_nt(x_live, net->W_eff[l], tmp_buf, batch, din, dout);
                for (uint32_t i = 0U; i < batch * dout; i++) {
                    float tv = tanhf(tmp_buf[i]);
                    dact_cur[l][i] = 1.0f - (tv * tv);
                }
            }
        }

        /* Erros reescalados e_tilde[l] = v[l] - (sigma[l-1]/sigma[l]) * J_l(v[l-1]) */
        for (uint32_t l = 1U; l <= L; l++) {
            uint32_t din = net->dims[l - 1U];
            uint32_t dout = net->dims[l];
            float ratio = net->sigma[l - 1U] / net->sigma[l];
            matmul_nt(net->v[l - 1U], net->W_eff[l - 1U], tmp_buf, batch, din, dout);
            for (uint32_t i = 0U; i < batch * dout; i++) {
                net->e_tilde[l][i] = net->v[l][i] - ratio * (tmp_buf[i] * dact_cur[l - 1U][i]);
            }
        }

        /* Passo Heavy-Ball Momentum + Parada Local por vertice */
        for (uint32_t l = 1U; l <= L; l++) {
            uint32_t d = net->dims[l];
            uint32_t sz = batch * d;
            memcpy(g_buf, net->e_tilde[l], sz * sizeof(float));

            if (l < L) {
                uint32_t dnext = net->dims[l + 1U];
                float ratio_next = net->sigma[l] / net->sigma[l + 1U];
                for (uint32_t i = 0U; i < batch * dnext; i++) {
                    tmp_buf[i] = net->e_tilde[l + 1U][i] * dact_cur[l][i];
                }
                matmul_wt(tmp_buf, net->W_eff[l], x_live, batch, d, dnext);
                for (uint32_t i = 0U; i < sz; i++) {
                    g_buf[i] -= ratio_next * x_live[i];
                }
            } else {
                for (uint32_t i = 0U; i < sz; i++) {
                    g_buf[i] += beta * net->dC_dxL[i];
                }
            }

            if (local_tol > 0.0f && t >= 8U) {
                float gn2 = 0.0f;
                for (uint32_t i = 0U; i < sz; i++) gn2 += g_buf[i] * g_buf[i];
                if ((sqrtf(gn2) / nudge_nrm) < local_tol) {
                    memcpy(net->v_next[l], net->v[l], sz * sizeof(float));
                    continue;
                }
            }

            st.active_updates++;
            for (uint32_t i = 0U; i < sz; i++) {
                net->v_next[l][i] = net->v[l][i]
                                  + mu * (net->v[l][i] - net->v_prev[l][i])
                                  - alpha * g_buf[i];
            }
        }

        for (uint32_t l = 1U; l <= L; l++) {
            uint32_t sz = batch * net->dims[l];
            memcpy(net->v_prev[l], net->v[l], sz * sizeof(float));
            memcpy(net->v[l], net->v_next[l], sz * sizeof(float));
        }
    }

    /* Atualizacao final dos pesos (Eq. 8) */
    for (uint32_t l = 0U; l < L; l++) {
        uint32_t din = net->dims[l];
        uint32_t dout = net->dims[l + 1U];
        float inv_sb = -1.0f / (net->sigma[l + 1U] * beta);
        for (uint32_t i = 0U; i < batch * dout; i++) {
            tmp_buf[i] = (net->e_tilde[l + 1U][i] * inv_sb) * dact_cur[l][i];
        }
        if (mode == DPC_MODE_DELTAPC) {
            float sig = net->sigma[l];
            for (uint32_t i = 0U; i < batch * din; i++) {
                x_live[i] = net->x_free[l][i] + sig * net->v[l][i];
            }
            matmul_xt_e(x_live, tmp_buf, net->gW[l], batch, din, dout);
        } else {
            matmul_xt_e(net->x_free[l], tmp_buf, net->gW[l], batch, din, dout);
        }

        if (lr > 0.0f) {
            for (uint32_t i = 0U; i < din * dout; i++) {
                net->W[l][i] -= lr * net->gW[l][i];
            }
        }
    }

    st.early_exit_pct = (st.max_updates > 0U)
        ? 100.0f * (1.0f - ((float)st.active_updates / (float)st.max_updates))
        : 0.0f;
    return st;
}
