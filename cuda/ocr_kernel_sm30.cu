/*
 * ocr_kernel_sm30.cu — Motor Nativo OCR-MD Híbrido 36,66 KB v3 em CUDA C para GTX 760 (Kepler sm_30)
 *
 * Bloco A (Estágios 2 + 3 100% na GPU, 0 intrínsecos sm_35+):
 *   1. __constant__ OcrModel c_model (37.680 B) + __constant__ int8_t c_bigram[74*74] (5.476 B)
 *      -> Total Constant Memory = 43.156 B (42,14 KB <= 64 KB da GTX 760 Kepler sm_30!).
 *   2. __shared__ ping-pong para Mini-Diffusion (9 KB/bloco -> 5 blocos/SM na sm_30).
 *   3. Adaptive Test-Time Compute (--adaptive):
 *      - Passada 1 (15p x 1x): early-exit nos glifos confiantes (margin >= 2.2).
 *      - Passada 2 (45p x 9x TTA shift+escala): estresse computacional focado nos glifos incertos!
 *   4. Decodificação Viterbi em CUDA C (k_viterbi_lines_sm30):
 *      - 1 bloco CUDA = 1 linha de texto; DP sobre os Top-4 logits + c_bigram em constant memory.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "ocr_engine.h"
}

#define BIGRAM_DIM 74U  /* 0..72 = BASE_CHARS, 73 = BOS / SPACE */
#define BOS_ID     73U

OCR_STATIC_ASSERT(sizeof(OcrModel) + BIGRAM_DIM * BIGRAM_DIM <= 65536U,
                  "OcrModel + c_bigram devem caber nos 64 KB de __constant__ do sm_30");

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA erro em %s:%d -> %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

__constant__ OcrModel c_model;
__constant__ int8_t   c_bigram[BIGRAM_DIM * BIGRAM_DIM];

__device__ __forceinline__ float d_leaky_relu_s3(float x) {
    return fmaxf(x, 0.125f * x);
}

__device__ void d_conv3x3_same_i8(
    const float *in, int H, int W, int cin,
    const int8_t *w_i8, float sw,
    const int8_t *b_i8, float sb,
    int cout, float *out, int apply_act)
{
    int npix = H * W;
    for (int pix = threadIdx.x; pix < npix; pix += blockDim.x) {
        int y = pix / W;
        int x = pix - y * W;
        float *out_px = out + pix * cout;
        for (int oc = 0; oc < cout; ++oc) {
            float acc = (float)b_i8[oc] * sb;
            for (int ky = -1; ky <= 1; ++ky) {
                int iy = y + ky;
                if (iy < 0 || iy >= H) continue;
                for (int kx = -1; kx <= 1; ++kx) {
                    int ix = x + kx;
                    if (ix < 0 || ix >= W) continue;
                    const float *in_px = in + (iy * W + ix) * cin;
                    const int8_t *wk = w_i8 + (((ky + 1) * 3 + (kx + 1)) * cin * cout);
                    for (int ic = 0; ic < cin; ++ic) {
                        acc += (in_px[ic] * sw) * (float)wk[ic * cout + oc];
                    }
                }
            }
            out_px[oc] = apply_act ? d_leaky_relu_s3(acc) : acc;
        }
    }
    __syncthreads();
}

__device__ void d_dwconv3x3_same_i8(
    const float *in, int H, int W, int C,
    const int8_t *w_i8, float sw,
    const int8_t *b_i8, float sb,
    float *out, int apply_act)
{
    int total = H * W * C;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int c   = idx % C;
        int pix = idx / C;
        int y   = pix / W;
        int x   = pix - y * W;
        float acc = (float)b_i8[c] * sb;
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = y + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = -1; kx <= 1; ++kx) {
                int ix = x + kx;
                if (ix < 0 || ix >= W) continue;
                int kidx = ((ky + 1) * 3 + (kx + 1)) * C + c;
                acc += (in[(iy * W + ix) * C + c] * sw) * (float)w_i8[kidx];
            }
        }
        out[idx] = apply_act ? d_leaky_relu_s3(acc) : acc;
    }
    __syncthreads();
}

__device__ void d_maxpool2x2(const float *in, int H, int W, int C, float *out) {
    int oh = H / 2, ow = W / 2;
    int total = oh * ow * C;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int c   = idx % C;
        int pix = idx / C;
        int oy  = pix / ow;
        int ox  = pix - oy * ow;
        float v0 = in[((2 * oy)     * W + (2 * ox))     * C + c];
        float v1 = in[((2 * oy)     * W + (2 * ox + 1)) * C + c];
        float v2 = in[((2 * oy + 1) * W + (2 * ox))     * C + c];
        float v3 = in[((2 * oy + 1) * W + (2 * ox + 1)) * C + c];
        out[idx] = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    }
    __syncthreads();
}

__device__ void d_clifford_block(
    const OcrCliffordBlock *blk,
    const float *sc,
    float *h,
    float *h_ln,
    float *z_det,
    float *dw_tmp,
    float *z_ctx)
{
    const int H = 6, W = 6, D = 32;
    const int npix = H * W;

    for (int pix = threadIdx.x; pix < npix; pix += blockDim.x) {
        const float *x = h + pix * D;
        float *y = h_ln + pix * D;
        float mu = 0.0f;
        for (int c = 0; c < D; ++c) mu += x[c];
        mu *= (1.0f / 32.0f);
        float var = 0.0f;
        for (int c = 0; c < D; ++c) { float d = x[c] - mu; var += d * d; }
        float inv_sd = 1.0f / sqrtf(var * (1.0f / 32.0f) + 1e-5f);
        for (int c = 0; c < D; ++c) y[c] = (x[c] - mu) * inv_sd;
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < npix * D; idx += blockDim.x) {
        int oc  = idx % D;
        int pix = idx / D;
        const float *x = h_ln + pix * D;
        float acc = (float)blk->b_det[oc] * sc[1];
        for (int ic = 0; ic < D; ++ic) {
            acc += (x[ic] * sc[0]) * (float)blk->w_det[ic * D + oc];
        }
        z_det[idx] = acc;
    }
    __syncthreads();

    d_dwconv3x3_same_i8(h_ln,   H, W, D, blk->dw1, sc[2], blk->db1, sc[3], dw_tmp, 1);
    d_dwconv3x3_same_i8(dw_tmp, H, W, D, blk->dw2, sc[4], blk->db2, sc[5], z_ctx,  0);

    for (int pix = threadIdx.x; pix < npix; pix += blockDim.x) {
        const float *zd = z_det + pix * D;
        const float *zc = z_ctx + pix * D;
        float feat[192];
        const int shifts[3] = {1, 2, 4};
        for (int s = 0; s < 3; ++s) {
            int sh = shifts[s];
            for (int c = 0; c < D; ++c) {
                int cs = (c + sh) & 31;
                float a = zd[c],  b = zc[c];
                float as = zd[cs], bs = zc[cs];
                float dot   = a * bs + as * b;
                float wedge = a * bs - as * b;
                feat[s * 64 + c]      = d_leaky_relu_s3(dot);
                feat[s * 64 + 32 + c] = wedge;
            }
        }
        float g_proj[32];
        for (int oc = 0; oc < D; ++oc) {
            float acc = (float)blk->b_proj[oc] * sc[7];
            for (int ic = 0; ic < 192; ++ic) {
                acc += (feat[ic] * sc[6]) * (float)blk->w_proj[ic * D + oc];
            }
            g_proj[oc] = acc;
        }
        const float *xl = h_ln + pix * D;
        float *hout = h + pix * D;
        for (int oc = 0; oc < D; ++oc) {
            float acc = (float)blk->b_gate[oc] * sc[9];
            for (int ic = 0; ic < D; ++ic) {
                acc += (xl[ic]     * sc[8]) * (float)blk->w_gate[ic * D + oc];
                acc += (g_proj[ic] * sc[8]) * (float)blk->w_gate[(D + ic) * D + oc];
            }
            float alpha = 1.0f / (1.0f + expf(-acc));
            float h_mix = d_leaky_relu_s3(xl[oc]) + alpha * g_proj[oc];
            float gamma = (float)blk->gamma[oc] * sc[10];
            hout[oc] += gamma * h_mix;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 2) k_ocr_hybrid_batch_sm30(
    const float  * __restrict__ batch_raw,
    OcrWorkspace * __restrict__ workspaces,
    uint8_t      * __restrict__ out_base,
    uint8_t      * __restrict__ out_diac,
    float        * __restrict__ out_logits_b,
    float        * __restrict__ out_logits_d,
    uint32_t                    n_steps)
{
    int gid = blockIdx.x;
    const float *u0_raw = batch_raw + (size_t)gid * (24U * 24U);
    OcrWorkspace *ws = &workspaces[gid];

    __shared__ float s_u0[24 * 24];
    __shared__ float s_u[24 * 24];
    __shared__ float s_inp[24 * 24 * 2];

    for (int i = threadIdx.x; i < 24 * 24; i += blockDim.x) {
        float v = u0_raw[i];
        s_u0[i] = v;
        s_u[i]  = v;
    }
    __syncthreads();

    for (uint32_t st = 0; st < n_steps; ++st) {
        for (int i = threadIdx.x; i < 24 * 24; i += blockDim.x) {
            s_inp[2 * i]     = s_u[i];
            s_inp[2 * i + 1] = s_u0[i];
        }
        __syncthreads();
        d_conv3x3_same_i8(s_inp,      24, 24, 2,  c_model.den_w1, c_model.scales[0], c_model.den_b1, c_model.scales[1], 16, ws->den_h1,    1);
        d_conv3x3_same_i8(ws->den_h1, 24, 24, 16, c_model.den_w2, c_model.scales[2], c_model.den_b2, c_model.scales[3], 16, ws->den_h2,    1);
        d_conv3x3_same_i8(ws->den_h2, 24, 24, 16, c_model.den_w3, c_model.scales[4], c_model.den_b3, c_model.scales[5], 1,  ws->den_delta, 0);
        for (int i = threadIdx.x; i < 24 * 24; i += blockDim.x) {
            float u = s_u[i] + 0.18f * ws->den_delta[i];
            s_u[i] = fminf(fmaxf(u, 0.0f), 1.0f);
        }
        __syncthreads();
    }

    d_conv3x3_same_i8(s_u,         24, 24, 1,  c_model.stem_w1, c_model.scales[6], c_model.stem_b1, c_model.scales[7], 16, ws->stem_c1, 1);
    d_maxpool2x2(ws->stem_c1, 24, 24, 16, ws->stem_p1);
    d_conv3x3_same_i8(ws->stem_p1, 12, 12, 16, c_model.stem_w2, c_model.scales[8], c_model.stem_b2, c_model.scales[9], 32, ws->stem_c2, 1);
    d_maxpool2x2(ws->stem_c2, 12, 12, 32, ws->h_cur);

    d_clifford_block(&c_model.blk1, &c_model.scales[10], ws->h_cur, ws->h_ln, ws->z_det, ws->dw_tmp, ws->z_ctx);
    d_clifford_block(&c_model.blk2, &c_model.scales[21], ws->h_cur, ws->h_ln, ws->z_det, ws->dw_tmp, ws->z_ctx);

    if (threadIdx.x == 0) {
        const int D = 32;
        int regs[4][4] = { {0,3,0,3}, {0,3,3,6}, {3,6,0,3}, {3,6,3,6} };
        for (int q = 0; q < 4; ++q) {
            for (int c = 0; c < D; ++c) {
                float s = 0.0f;
                for (int y = regs[q][0]; y < regs[q][1]; ++y)
                    for (int x = regs[q][2]; x < regs[q][3]; ++x)
                        s += ws->h_cur[(y * 6 + x) * D + c];
                ws->feat_b[q * D + c] = s * (1.0f / 9.0f);
            }
        }
        int dregs[3][4] = { {0,2,0,6}, {4,6,0,6}, {0,6,0,6} };
        float dinv[3]   = { 1.0f / 12.0f, 1.0f / 12.0f, 1.0f / 36.0f };
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < D; ++c) {
                float s = 0.0f;
                for (int y = dregs[r][0]; y < dregs[r][1]; ++y)
                    for (int x = dregs[r][2]; x < dregs[r][3]; ++x)
                        s += ws->h_cur[(y * 6 + x) * D + c];
                ws->feat_d[r * D + c] = s * dinv[r];
            }
        }

        uint8_t best_b = 0; float max_b = -1e30f;
        float *lb_out = out_logits_b ? (out_logits_b + (size_t)gid * OCR_N_BASE) : NULL;
        for (uint32_t j = 0; j < OCR_N_BASE; ++j) {
            float acc = (float)c_model.head_bb[j] * c_model.scales[33];
            for (uint32_t i = 0; i < 128U; ++i)
                acc += (ws->feat_b[i] * c_model.scales[32]) * (float)c_model.head_wb[i * OCR_N_BASE + j];
            if (lb_out) lb_out[j] = acc;
            if (acc > max_b) { max_b = acc; best_b = (uint8_t)j; }
        }

        uint8_t best_d = 0; float max_d = -1e30f;
        float *ld_out = out_logits_d ? (out_logits_d + (size_t)gid * OCR_N_DIAC) : NULL;
        for (uint32_t j = 0; j < OCR_N_DIAC; ++j) {
            float acc = (float)c_model.head_bd[j] * c_model.scales[35];
            for (uint32_t i = 0; i < 96U; ++i)
                acc += (ws->feat_d[i] * c_model.scales[34]) * (float)c_model.head_wd[i * OCR_N_DIAC + j];
            if (ld_out) ld_out[j] = acc;
            if (acc > max_d) { max_d = acc; best_d = (uint8_t)j; }
        }
        out_base[gid] = best_b;
        out_diac[gid] = best_d;
    }
}

/*
 * Estágio 3 na GPU — Kernel Viterbi Top-4 em paralelo por segmento/palavra!
 * Cada thread (1 thread = 1 palavra contígua de até 64 caracteres) resolve a DP exata
 * usando os Top-4 logits da GPU + tabela c_bigram[74*74] em __constant__ memory.
 */
#define VIT_BEAM 6U
__global__ void k_viterbi_words_sm30(
    const uint32_t * __restrict__ word_starts, /* [N_words] */
    const uint32_t * __restrict__ word_lens,   /* [N_words] */
    uint32_t                      n_words,
    const uint8_t  * __restrict__ topk_id,     /* [N_glyphs * VIT_BEAM] */
    const float    * __restrict__ topk_val,    /* [N_glyphs * VIT_BEAM] */
    uint8_t        * __restrict__ out_base,    /* [N_glyphs] */
    float                         lambda_bi)
{
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= n_words) return;

    uint32_t start = word_starts[wid];
    uint32_t len   = word_lens[wid];
    if (len == 0) return;
    if (len > 64U) len = 64U;

    float dp_prev[VIT_BEAM], dp_cur[VIT_BEAM];
    uint8_t backptr[64][VIT_BEAM];

    for (uint32_t k = 0; k < VIT_BEAM; ++k) {
        uint8_t cid = topk_id[start * VIT_BEAM + k];
        float bi = (float)c_bigram[BOS_ID * BIGRAM_DIM + cid] * (1.0f / 16.0f);
        dp_prev[k] = topk_val[start * VIT_BEAM + k] + lambda_bi * bi;
        backptr[0][k] = 0;
    }

    for (uint32_t t = 1; t < len; ++t) {
        uint32_t g = start + t;
        for (uint32_t k = 0; k < VIT_BEAM; ++k) {
            uint8_t cid = topk_id[g * VIT_BEAM + k];
            float emit  = topk_val[g * VIT_BEAM + k];
            float best_s = -1e30f;
            uint8_t best_p = 0;
            for (uint32_t p = 0; p < VIT_BEAM; ++p) {
                uint8_t pid = topk_id[(g - 1U) * VIT_BEAM + p];
                float trans = (float)c_bigram[(uint32_t)pid * BIGRAM_DIM + cid] * (1.0f / 16.0f);
                float sc = dp_prev[p] + emit + lambda_bi * trans;
                if (sc > best_s) { best_s = sc; best_p = (uint8_t)p; }
            }
            dp_cur[k] = best_s;
            backptr[t][k] = best_p;
        }
        for (uint32_t k = 0; k < VIT_BEAM; ++k) dp_prev[k] = dp_cur[k];
    }

    uint32_t best_k = 0;
    float best_end = dp_prev[0];
    for (uint32_t k = 1; k < VIT_BEAM; ++k) {
        if (dp_prev[k] > best_end) { best_end = dp_prev[k]; best_k = k; }
    }
    uint32_t cur_k = best_k;
    for (int t = (int)len - 1; t >= 0; --t) {
        uint32_t g = start + (uint32_t)t;
        out_base[g] = topk_id[g * VIT_BEAM + cur_k];
        cur_k = (uint32_t)backptr[t][cur_k];
    }
}

/* Inicializa tabela de bigramas EN + PT-BR (74x74 int8 em Q4, 5.476 B -> __constant__) */
static int char_to_base_id(char c) {
    static const char *ALPHA = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,;:!?-%()/";
    const char *p = strchr(ALPHA, c);
    return p ? (int)(p - ALPHA) : -1;
}

static void init_bigram_table(int8_t tbl[BIGRAM_DIM * BIGRAM_DIM]) {
    memset(tbl, 0, BIGRAM_DIM * BIGRAM_DIM);

    /* Regras estruturais fortes (matam confusões 0<->o, I<->l, t)<->o dentro de palavras) */
    for (int a = 0; a < (int)OCR_N_BASE; ++a) {
        int a_dig = (a >= 0  && a <= 9);
        int a_low = (a >= 10 && a <= 35);
        int a_upp = (a >= 36 && a <= 61);
        int a_pun = (a >= 62);
        for (int b = 0; b < (int)OCR_N_BASE; ++b) {
            int b_dig = (b >= 0  && b <= 9);
            int b_low = (b >= 10 && b <= 35);
            int b_upp = (b >= 36 && b <= 61);
            int b_pun = (b >= 62);
            int score = 0;
            if (a_low && b_low) score = +16;      /* minúscula -> minúscula: natural */
            else if (a_upp && b_low) score = +12; /* Início capitalizado: natural */
            else if (a_dig && b_dig) score = +14; /* número -> número: natural */
            else if (a_low && b_dig) score = -58; /* minúscula -> dígito (m0del): penalidade severa */
            else if (a_dig && b_low) score = -44; /* dígito -> minúscula (0f): penalidade severa */
            else if (a_low && b_upp) score = -54; /* minúscula -> MAIÚSCULA (IearnIng, gIobaI): penalidade severa */
            else if (a_upp && b_upp) score = -10;
            else if (a_low && b_pun) score = -28; /* pontuação no meio de palavra (t) -> o) */
            else if (a_pun && b_low) score = -36;
            tbl[a * BIGRAM_DIM + b] = (int8_t)score;
        }
    }
    /* Início de palavra (BOS): letras e dígitos permitidos; fecha-parêntese/pontuação penalizados */
    for (int b = 0; b < (int)OCR_N_BASE; ++b) {
        int b_low = (b >= 10 && b <= 35);
        int b_upp = (b >= 36 && b <= 61);
        int b_dig = (b >= 0  && b <= 9);
        tbl[BOS_ID * BIGRAM_DIM + b] = (b_low || b_upp) ? +8 : (b_dig ? +4 : -18);
    }

    /* Bônus para bigramas de altíssima frequência em EN + PT-BR + vocabulário científico */
    static const char *TOP_BI[] = {
        "th","he","in","er","an","re","on","at","en","nd","ti","es","or","te","of","ed",
        "is","it","al","ar","st","to","nt","ng","se","ha","as","ou","io","le","ve","co",
        "me","de","hi","ri","ro","ic","ne","ea","ra","ce","li","ch","ll","be","ma","si",
        "om","ur","ca","el","ta","la","ns","di","fo","ho","pe","ec","pr","no","ct","us",
        "ac","ot","il","tr","ly","nc","et","ut","ss","so","rs","un","lo","wa","ge","ie",
        "wh","ee","wi","em","ad","ol","rt","po","we","na","ul","ni","ts","mo","ow","pa",
        "im","mi","ai","sh","ir","su","id","os","iv","ia","am","fi","ci","vi","pl","ig",
        "tu","ev","ld","ry","mp","fe","bl","ab","gh","ty","op","wo","sa","ay","ex","ke",
        "fr","oo","av","ag","if","ap","gr","qu","ue","ao","da","do","nh","lh","rr",NULL
    };
    for (int i = 0; TOP_BI[i]; ++i) {
        int a = char_to_base_id(TOP_BI[i][0]);
        int b = char_to_base_id(TOP_BI[i][1]);
        if (a >= 0 && b >= 0) {
            int v = (int)tbl[a * BIGRAM_DIM + b] + 22;
            if (v > 64) v = 64;
            tbl[a * BIGRAM_DIM + b] = (int8_t)v;
        }
    }
}

/* Transformação afim leve (shift + escala bilinear) em glifo 24x24 com borda zero */
static void transform_glyph_24(const float *src, float *dst, float dx, float dy, float scale) {
    float inv_s = 1.0f / scale;
    for (int y = 0; y < 24; ++y) {
        float sy = ((float)y - 11.5f) * inv_s + 11.5f - dy;
        int y0 = (int)floorf(sy);
        float fy = sy - (float)y0;
        for (int x = 0; x < 24; ++x) {
            float sx = ((float)x - 11.5f) * inv_s + 11.5f - dx;
            int x0 = (int)floorf(sx);
            float fx = sx - (float)x0;
            float v = 0.0f;
            if (y0 >= 0 && y0 < 24) {
                if (x0 >= 0 && x0 < 24)     v += (1.0f - fy) * (1.0f - fx) * src[y0 * 24 + x0];
                if (x0 + 1 >= 0 && x0 + 1 < 24) v += (1.0f - fy) * fx * src[y0 * 24 + (x0 + 1)];
            }
            if (y0 + 1 >= 0 && y0 + 1 < 24) {
                if (x0 >= 0 && x0 < 24)     v += fy * (1.0f - fx) * src[(y0 + 1) * 24 + x0];
                if (x0 + 1 >= 0 && x0 + 1 < 24) v += fy * fx * src[(y0 + 1) * 24 + (x0 + 1)];
            }
            dst[y * 24 + x] = v;
        }
    }
}

static int run_batch_raw_mode(const char *in_path, const char *out_path, int tta_n,
                              int adaptive_mode, const char *spaces_path,
                              const char *top6_path) {
    if (tta_n != 1 && tta_n != 5 && tta_n != 9) tta_n = 5;
    FILE *fi = fopen(in_path, "rb");
    if (!fi) { fprintf(stderr, "Erro ao abrir %s\n", in_path); return 4; }
    fseek(fi, 0, SEEK_END);
    long fsz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    size_t glyph_bytes = 24U * 24U * sizeof(float);
    if (fsz <= 0 || ((size_t)fsz % glyph_bytes) != 0) {
        fprintf(stderr, "Arquivo %s invalido (%ld B)\n", in_path, fsz);
        fclose(fi); return 5;
    }
    size_t n_total = (size_t)fsz / glyph_bytes;
    float *h_all = (float *)malloc((size_t)fsz);
    if (!h_all || fread(h_all, 1, (size_t)fsz, fi) != (size_t)fsz) {
        free(h_all); fclose(fi); return 6;
    }
    fclose(fi);

    /* Máscara opcional de início de palavra (1 = espaço/nova linha antes do glifo i) */
    uint8_t *h_spaces = (uint8_t *)calloc(n_total, 1);
    if (spaces_path && spaces_path[0]) {
        FILE *fs = fopen(spaces_path, "rb");
        if (fs) {
            size_t nr = fread(h_spaces, 1, n_total, fs);
            (void)nr;
            fclose(fs);
        }
    } else {
        h_spaces[0] = 1;
    }

    /* 9 transformações ricas (5 shifts + 2 escalas + 2 diagonais) */
    static const float tta_cfg[9][3] = {
        { 0.0f,  0.0f, 1.00f},
        {-1.0f,  0.0f, 1.00f},
        { 1.0f,  0.0f, 1.00f},
        { 0.0f, -1.0f, 1.00f},
        { 0.0f,  1.0f, 1.00f},
        { 0.0f,  0.0f, 0.92f},
        { 0.0f,  0.0f, 1.08f},
        {-1.0f, -1.0f, 1.00f},
        { 1.0f,  1.0f, 1.00f},
    };

    const size_t CHUNK_MAX = 512U;
    float *d_batch = NULL, *d_lb = NULL, *d_ld = NULL;
    OcrWorkspace *d_ws = NULL;
    uint8_t *d_base = NULL, *d_diac = NULL;
    CUDA_CHECK(cudaMalloc(&d_batch, CHUNK_MAX * 576U * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws,    CHUNK_MAX * sizeof(OcrWorkspace)));
    CUDA_CHECK(cudaMalloc(&d_base,  CHUNK_MAX));
    CUDA_CHECK(cudaMalloc(&d_diac,  CHUNK_MAX));
    CUDA_CHECK(cudaMalloc(&d_lb,    CHUNK_MAX * OCR_N_BASE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ld,    CHUNK_MAX * OCR_N_DIAC * sizeof(float)));

    float *h_chunk  = (float *)malloc(CHUNK_MAX * 576U * sizeof(float));
    float *h_lb     = (float *)malloc(CHUNK_MAX * OCR_N_BASE * sizeof(float));
    float *h_ld     = (float *)malloc(CHUNK_MAX * OCR_N_DIAC * sizeof(float));
    float *all_lb   = (float *)calloc(n_total * OCR_N_BASE, sizeof(float));
    float *all_ld   = (float *)calloc(n_total * OCR_N_DIAC, sizeof(float));
    uint8_t *h_out  = (uint8_t *)malloc(n_total * 2U);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    size_t n_early = 0, n_stressed = 0, n_viterbi_changed = 0;

    if (!adaptive_mode) {
        /* Modo padrão (TTA fixo, 15p) */
        for (size_t off = 0; off < n_total; off += CHUNK_MAX) {
            size_t cur = (n_total - off < CHUNK_MAX) ? (n_total - off) : CHUNK_MAX;
            for (int t = 0; t < tta_n; ++t) {
                if (t == 0) {
                    memcpy(h_chunk, h_all + off * 576U, cur * 576U * sizeof(float));
                } else {
                    for (size_t g = 0; g < cur; ++g)
                        transform_glyph_24(h_all + (off + g) * 576U, h_chunk + g * 576U,
                                           tta_cfg[t][0], tta_cfg[t][1], tta_cfg[t][2]);
                }
                CUDA_CHECK(cudaMemcpy(d_batch, h_chunk, cur * 576U * sizeof(float), cudaMemcpyHostToDevice));
                k_ocr_hybrid_batch_sm30<<<(unsigned int)cur, 256>>>(
                    d_batch, d_ws, d_base, d_diac, d_lb, d_ld, OCR_DIFF_STEPS
                );
                CUDA_CHECK(cudaMemcpy(h_lb, d_lb, cur * OCR_N_BASE * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ld, d_ld, cur * OCR_N_DIAC * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t g = 0; g < cur; ++g) {
                    for (uint32_t j = 0; j < OCR_N_BASE; ++j)
                        all_lb[(off + g) * OCR_N_BASE + j] += h_lb[g * OCR_N_BASE + j] / (float)tta_n;
                    for (uint32_t j = 0; j < OCR_N_DIAC; ++j)
                        all_ld[(off + g) * OCR_N_DIAC + j] += h_ld[g * OCR_N_DIAC + j] / (float)tta_n;
                }
            }
        }
    } else {
        /* BLOCO A — Passada 1 rápida (15p x 1x) + Early-Exit por margem + Passada 2 (45p x 9x TTA) nos incertos! */
        for (size_t off = 0; off < n_total; off += CHUNK_MAX) {
            size_t cur = (n_total - off < CHUNK_MAX) ? (n_total - off) : CHUNK_MAX;
            CUDA_CHECK(cudaMemcpy(d_batch, h_all + off * 576U, cur * 576U * sizeof(float), cudaMemcpyHostToDevice));
            k_ocr_hybrid_batch_sm30<<<(unsigned int)cur, 256>>>(
                d_batch, d_ws, d_base, d_diac, d_lb, d_ld, OCR_DIFF_STEPS
            );
            CUDA_CHECK(cudaMemcpy(all_lb + off * OCR_N_BASE, d_lb, cur * OCR_N_BASE * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(all_ld + off * OCR_N_DIAC, d_ld, cur * OCR_N_DIAC * sizeof(float), cudaMemcpyDeviceToHost));
        }

        /* Seleciona glifos incertos (margin = top1 - top2 < 2.2) */
        size_t *uncertain = (size_t *)malloc(n_total * sizeof(size_t));
        for (size_t g = 0; g < n_total; ++g) {
            float m1 = -1e30f, m2 = -1e30f;
            const float *lb = all_lb + g * OCR_N_BASE;
            for (uint32_t j = 0; j < OCR_N_BASE; ++j) {
                if (lb[j] > m1) { m2 = m1; m1 = lb[j]; }
                else if (lb[j] > m2) { m2 = lb[j]; }
            }
            if ((m1 - m2) < 2.2f) {
                uncertain[n_stressed++] = g;
            } else {
                n_early++;
            }
        }

        /* Passada 2: 45 passos de Mini-Diffusion x 9x TTA (shift + escala) nos glifos incertos! */
        const int STRESS_TTA = 9;
        const uint32_t STRESS_STEPS = 45U;
        for (size_t uoff = 0; uoff < n_stressed; uoff += CHUNK_MAX) {
            size_t cur = (n_stressed - uoff < CHUNK_MAX) ? (n_stressed - uoff) : CHUNK_MAX;
            for (size_t i = 0; i < cur; ++i) {
                size_t g = uncertain[uoff + i];
                for (uint32_t j = 0; j < OCR_N_BASE; ++j) all_lb[g * OCR_N_BASE + j] *= 0.25f;
                for (uint32_t j = 0; j < OCR_N_DIAC; ++j) all_ld[g * OCR_N_DIAC + j] *= 0.25f;
            }
            for (int t = 0; t < STRESS_TTA; ++t) {
                for (size_t i = 0; i < cur; ++i) {
                    size_t g = uncertain[uoff + i];
                    transform_glyph_24(h_all + g * 576U, h_chunk + i * 576U,
                                       tta_cfg[t][0], tta_cfg[t][1], tta_cfg[t][2]);
                }
                CUDA_CHECK(cudaMemcpy(d_batch, h_chunk, cur * 576U * sizeof(float), cudaMemcpyHostToDevice));
                k_ocr_hybrid_batch_sm30<<<(unsigned int)cur, 256>>>(
                    d_batch, d_ws, d_base, d_diac, d_lb, d_ld, STRESS_STEPS
                );
                CUDA_CHECK(cudaMemcpy(h_lb, d_lb, cur * OCR_N_BASE * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ld, d_ld, cur * OCR_N_DIAC * sizeof(float), cudaMemcpyDeviceToHost));
                float w = 0.75f / (float)STRESS_TTA;
                for (size_t i = 0; i < cur; ++i) {
                    size_t g = uncertain[uoff + i];
                    for (uint32_t j = 0; j < OCR_N_BASE; ++j)
                        all_lb[g * OCR_N_BASE + j] += w * h_lb[i * OCR_N_BASE + j];
                    for (uint32_t j = 0; j < OCR_N_DIAC; ++j)
                        all_ld[g * OCR_N_DIAC + j] += w * h_ld[i * OCR_N_DIAC + j];
                }
            }
        }
        free(uncertain);
    }

    /* Extrai Top-6 candidatos base + argmax diacrítico */
    uint8_t *h_top4_id  = (uint8_t *)malloc(n_total * VIT_BEAM);
    float   *h_top4_val = (float *)malloc(n_total * VIT_BEAM * sizeof(float));
    uint8_t *h_raw_b    = (uint8_t *)malloc(n_total);

    for (size_t g = 0; g < n_total; ++g) {
        const float *lb = all_lb + g * OCR_N_BASE;
        uint8_t tids[VIT_BEAM]  = {0, 0, 0, 0, 0, 0};
        float   tvals[VIT_BEAM] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        for (uint32_t j = 0; j < OCR_N_BASE; ++j) {
            float v = lb[j];
            for (int k = 0; k < (int)VIT_BEAM; ++k) {
                if (v > tvals[k]) {
                    for (int m = (int)VIT_BEAM - 1; m > k; --m) { tvals[m] = tvals[m - 1]; tids[m] = tids[m - 1]; }
                    tvals[k] = v; tids[k] = (uint8_t)j;
                    break;
                }
            }
        }
        for (uint32_t k = 0; k < VIT_BEAM; ++k) {
            h_top4_id[g * VIT_BEAM + k]  = tids[k];
            h_top4_val[g * VIT_BEAM + k] = tvals[k];
        }
        h_raw_b[g] = tids[0];

        uint8_t bd = 0; float md = -1e30f;
        const float *ld = all_ld + g * OCR_N_DIAC;
        for (uint32_t j = 0; j < OCR_N_DIAC; ++j) {
            if (ld[j] > md) { md = ld[j]; bd = (uint8_t)j; }
        }
        h_out[g * 2U]     = tids[0];
        h_out[g * 2U + 1] = bd;
    }

    /* Estágio 3 na GPU: Viterbi Top-4 por palavra usando c_bigram em __constant__ */
    if (adaptive_mode && n_total > 0) {
        uint32_t *w_starts = (uint32_t *)malloc(n_total * sizeof(uint32_t));
        uint32_t *w_lens   = (uint32_t *)malloc(n_total * sizeof(uint32_t));
        uint32_t n_words = 0;
        size_t i = 0;
        while (i < n_total) {
            size_t j = i + 1;
            while (j < n_total && !h_spaces[j] && (j - i) < 64U) j++;
            w_starts[n_words] = (uint32_t)i;
            w_lens[n_words]   = (uint32_t)(j - i);
            n_words++;
            i = j;
        }

        uint32_t *d_ws_arr = NULL, *d_wl_arr = NULL;
        uint8_t  *d_t4id = NULL, *d_vit_out = NULL;
        float    *d_t4val = NULL;
        CUDA_CHECK(cudaMalloc(&d_ws_arr,  n_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_wl_arr,  n_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_t4id,    n_total * VIT_BEAM));
        CUDA_CHECK(cudaMalloc(&d_t4val,   n_total * VIT_BEAM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vit_out, n_total));

        CUDA_CHECK(cudaMemcpy(d_ws_arr, w_starts,   n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wl_arr, w_lens,     n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t4id,   h_top4_id,  n_total * VIT_BEAM, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t4val,  h_top4_val, n_total * VIT_BEAM * sizeof(float), cudaMemcpyHostToDevice));

        uint32_t threads = 128U;
        uint32_t blocks  = (n_words + threads - 1U) / threads;
        k_viterbi_words_sm30<<<blocks, threads>>>(d_ws_arr, d_wl_arr, n_words, d_t4id, d_t4val, d_vit_out, 1.05f);
        CUDA_CHECK(cudaDeviceSynchronize());

        uint8_t *h_vit = (uint8_t *)malloc(n_total);
        CUDA_CHECK(cudaMemcpy(h_vit, d_vit_out, n_total, cudaMemcpyDeviceToHost));
        for (size_t g = 0; g < n_total; ++g) {
            if (h_vit[g] != h_raw_b[g]) n_viterbi_changed++;
            h_out[g * 2U] = h_vit[g];
        }
        free(h_vit); free(w_starts); free(w_lens);
        cudaFree(d_ws_arr); cudaFree(d_wl_arr); cudaFree(d_t4id); cudaFree(d_t4val); cudaFree(d_vit_out);
    }

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    FILE *fo = fopen(out_path, "wb");
    if (!fo || fwrite(h_out, 1, n_total * 2U, fo) != n_total * 2U) {
        if (fo) fclose(fo);
        return 7;
    }
    fclose(fo);

    if (top6_path && top6_path[0]) {
        typedef struct {
            uint8_t ids[6];
            uint8_t pad[2];
            float   vals[6];
        } DumpGlyphTop6;
        FILE *ft = fopen(top6_path, "wb");
        if (!ft) return 8;
        for (size_t g = 0; g < n_total; ++g) {
            DumpGlyphTop6 rec;
            rec.pad[0] = 0; rec.pad[1] = 0;
            for (uint32_t k = 0; k < 6U; ++k) {
                rec.ids[k]  = h_top4_id[g * VIT_BEAM + k];
                rec.vals[k] = h_top4_val[g * VIT_BEAM + k];
            }
            if (fwrite(&rec, sizeof(rec), 1, ft) != 1) { fclose(ft); return 8; }
        }
        fclose(ft);
    }

    if (adaptive_mode) {
        printf("ADAPTIVE_CUDA_OK: %zu glifos | early_exit=%zu (%.1f%%) | stress_45p_9x=%zu (%.1f%%) | viterbi_fix=%zu | %.2f ms (%.0f glifos/s)\n",
               n_total, n_early, 100.0 * (double)n_early / (double)n_total,
               n_stressed, 100.0 * (double)n_stressed / (double)n_total,
               n_viterbi_changed, ms, (float)n_total / (ms * 1e-3f));
    } else {
        printf("BATCH_RAW_CUDA_OK: %zu glifos (TTA=%dx, %zu inferencias) em %.2f ms (%.3f ms/glifo | %.0f glifos/s)\n",
               n_total, tta_n, n_total * (size_t)tta_n, ms, ms / (float)n_total, (float)n_total / (ms * 1e-3f));
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_batch); cudaFree(d_ws); cudaFree(d_base); cudaFree(d_diac); cudaFree(d_lb); cudaFree(d_ld);
    free(h_all); free(h_spaces); free(h_chunk); free(h_lb); free(h_ld);
    free(all_lb); free(all_ld); free(h_top4_id); free(h_top4_val); free(h_raw_b); free(h_out);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Uso:\n");
        printf("  Benchmark + Paridade: %s <ocr_md_36kb_v3_int8.ocrm> [batch_size=256]\n", argv[0]);
        printf("  Lote PDF (Fixo):      %s <ocrm> --batch-raw <in.f32> <out.bin> [tta=1|5|9]\n", argv[0]);
        printf("  Lote PDF (Bloco A):   %s <ocrm> --batch-raw <in.f32> <out.bin> --adaptive [spaces.u8] [--dump-top6 <top6.bin>]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU detectada: %s (sm_%d%d, %d SMs, %.0f MB VRAM, Constant=%zu KB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0),
           prop.totalConstMem / 1024U);

    static OcrModel h_model;
    static OcrWorkspace h_ws;
    static int8_t h_bigram[BIGRAM_DIM * BIGRAM_DIM];
    int rc = ocr_model_load_file(model_path, &h_model);
    if (rc != 0) {
        fprintf(stderr, "Erro ao carregar %s (rc=%d)\n", model_path, rc);
        return 2;
    }
    init_bigram_table(h_bigram);
    printf("OCRM v3 + Bigram carregados: %zu B + %u B = %zu B <= 64 KB __constant__ | CRC32 OK!\n",
           sizeof(OcrModel), BIGRAM_DIM * BIGRAM_DIM, sizeof(OcrModel) + BIGRAM_DIM * BIGRAM_DIM);

    CUDA_CHECK(cudaMemcpyToSymbol(c_model,  &h_model, sizeof(OcrModel)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_bigram, h_bigram, sizeof(h_bigram)));
    CUDA_CHECK(cudaFuncSetCacheConfig(k_ocr_hybrid_batch_sm30, cudaFuncCachePreferShared));

    if (argc >= 5 && strcmp(argv[2], "--batch-raw") == 0) {
        const char *top6_path = NULL;
        for (int a = 5; a < argc - 1; ++a) {
            if (strcmp(argv[a], "--dump-top6") == 0) {
                top6_path = argv[a + 1];
            }
        }
        if (argc >= 6 && strcmp(argv[5], "--adaptive") == 0) {
            const char *sp = (argc >= 7 && strcmp(argv[6], "--dump-top6") != 0) ? argv[6] : NULL;
            return run_batch_raw_mode(argv[3], argv[4], 9, 1, sp, top6_path);
        }
        int tta_n = (argc >= 6 && strcmp(argv[5], "--dump-top6") != 0) ? atoi(argv[5]) : 5;
        return run_batch_raw_mode(argv[3], argv[4], tta_n, 0, NULL, top6_path);
    }

    int batch_n = (argc >= 3) ? atoi(argv[2]) : 256;
    if (batch_n < 1) batch_n = 1;
    if (batch_n > 2048) batch_n = 2048;

    size_t batch_floats = (size_t)batch_n * 24U * 24U;
    float *h_batch = (float *)calloc(batch_floats, sizeof(float));
    for (int g = 0; g < batch_n; ++g) {
        float *im = h_batch + (size_t)g * 576U;
        /* Glifo 'H' nitido (evita empate de 1e-6 entre l/I/1 na barra vertical) */
        for (int y = 4; y < 20; ++y) {
            im[y * 24 + 6] = 1.0f; im[y * 24 + 7] = 1.0f;
            im[y * 24 + 16] = 1.0f; im[y * 24 + 17] = 1.0f;
        }
        for (int x = 6; x <= 17; ++x) {
            im[11 * 24 + x] = 1.0f; im[12 * 24 + x] = 1.0f;
        }
    }

    OcrPrediction ref_cpu;
    ocr_infer_glyph(&h_model, &h_ws, h_batch, OCR_DIFF_STEPS, &ref_cpu);

    float *d_batch = NULL;
    OcrWorkspace *d_ws = NULL;
    uint8_t *d_base = NULL, *d_diac = NULL;
    CUDA_CHECK(cudaMalloc(&d_batch, batch_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws,    (size_t)batch_n * sizeof(OcrWorkspace)));
    CUDA_CHECK(cudaMalloc(&d_base,  (size_t)batch_n));
    CUDA_CHECK(cudaMalloc(&d_diac,  (size_t)batch_n));
    CUDA_CHECK(cudaMemcpy(d_batch, h_batch, batch_floats * sizeof(float), cudaMemcpyHostToDevice));

    k_ocr_hybrid_batch_sm30<<<batch_n, 256>>>(d_batch, d_ws, d_base, d_diac, NULL, NULL, OCR_DIFF_STEPS);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    k_ocr_hybrid_batch_sm30<<<batch_n, 256>>>(d_batch, d_ws, d_base, d_diac, NULL, NULL, OCR_DIFF_STEPS);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    uint8_t *h_base = (uint8_t *)malloc((size_t)batch_n);
    uint8_t *h_diac = (uint8_t *)malloc((size_t)batch_n);
    CUDA_CHECK(cudaMemcpy(h_base, d_base, (size_t)batch_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_diac, d_diac, (size_t)batch_n, cudaMemcpyDeviceToHost));

    char gpu_utf8[8];
    ocr_decode_ptbr(h_base[0], h_diac[0], gpu_utf8);
    int match = (h_base[0] == ref_cpu.base_id && h_diac[0] == ref_cpu.diac_id);

    printf("PARIDADE CPU AVX1 vs GPU (Bloco A): CPU='%s' (%u,%u) | GPU='%s' (%u,%u) -> %s\n",
           ref_cpu.utf8, ref_cpu.base_id, ref_cpu.diac_id,
           gpu_utf8, h_base[0], h_diac[0], match ? "IDENTICO!" : "DIFERENTE");
    printf("BENCHMARK CUDA v3: %d glifos (15p + Clifford-OCR) em %.2f ms (%.3f ms/glifo | %.0f glifos/s)\n",
           batch_n, ms, ms / (float)batch_n, (float)batch_n / (ms * 1e-3f));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_batch); cudaFree(d_ws); cudaFree(d_base); cudaFree(d_diac);
    free(h_batch); free(h_base); free(h_diac);
    return match ? 0 : 3;
}
