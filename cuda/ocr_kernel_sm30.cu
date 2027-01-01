/*
 * ocr_kernel_sm30.cu — Motor Nativo OCR-MD Híbrido 36,66 KB em CUDA C para GTX 760 (Kepler sm_30)
 *
 * Alvo: NVIDIA GeForce GTX 760 (GK104, sm_30, 6 SMs, 1.152 cores, 48 KB Shared/SM, 64 KB Constant, 2 GB VRAM)
 * Toolkit: CUDA 10.2 (Windows MSVC x64) ou CUDA 12+ (Colab T4/L4) — ZERO cuDNN, ZERO PyTorch, ZERO intrínsecos sm_35+.
 *
 * Otimizações Kepler sm_30 (v2):
 *   1. __constant__ OcrModel c_model (~37,7 KB <= 64 KB): broadcast em 1 ciclo para todos os threads do warp!
 *   2. __shared__ ping-pong para Mini-Diffusion 15p (s_u0[576] + s_u[576] + s_inp[1152] = 9 KB/bloco):
 *      zero leituras repetidas de u0/u_cur na VRAM durante as 15 passadas, mantendo alta ocupação (5 blocos/SM no sm_30).
 *   3. Chunking automático (CHUNK_MAX = 512 -> ~86 MB VRAM) para caber folgado nos 2 GB da GTX 760 no Windows.
 *   4. Modo produção: --batch-raw <in_crops.f32> <out_u8.bin> [tta=1|5|9] com saída de logits e média TTA na GPU.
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

OCR_STATIC_ASSERT(sizeof(OcrModel) <= 65536U, "OcrModel deve caber nos 64 KB de __constant__ do sm_30");

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA erro em %s:%d -> %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

/* Pesos 36,66 KB (37.536 B int8 + 144 B scales) inteiros na Constant Memory de 64 KB da GTX 760! */
__constant__ OcrModel c_model;

__device__ __forceinline__ float d_leaky_relu_s3(float x) {
    return fmaxf(x, 0.125f * x);
}

/* Convolução 3x3 SAME em layout NHWC (1 thread por pixel de saída y*W+x) */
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

/* Depthwise 3x3 SAME (W_dw shape [3, 3, 1, C]) */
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

/* Bloco CliffordNet-Micro No-FFN em 6x6x32 (Inner + Wedge fundidos em registradores!) */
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
        float inv_sd = rsqrtf(var * (1.0f / 32.0f) + 1e-5f);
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

/*
 * Kernel Batch E2E v2 (sm_30 Kepler-optimized):
 *   - 1 bloco CUDA (256 threads) = 1 glifo 24x24
 *   - Pesos em __constant__ c_model (36,66 KB <= 64 KB)
 *   - Ping-pong do Mini-Diffusion 15p em __shared__ (9 KB/bloco)
 *   - Escreve argmax (out_base, out_diac) e opcionalmente logits completos para TTA na GPU
 */
__global__ void k_ocr_hybrid_batch_sm30(
    const float  * __restrict__ batch_raw,    /* [N_glyphs, 24*24] */
    OcrWorkspace * __restrict__ workspaces,   /* [N_glyphs] */
    uint8_t      * __restrict__ out_base,     /* [N_glyphs] */
    uint8_t      * __restrict__ out_diac,     /* [N_glyphs] */
    float        * __restrict__ out_logits_b, /* opcional [N_glyphs, OCR_N_BASE] ou NULL */
    float        * __restrict__ out_logits_d, /* opcional [N_glyphs, OCR_N_DIAC] ou NULL */
    uint32_t                    n_steps)
{
    int gid = blockIdx.x;
    const float *u0_raw = batch_raw + (size_t)gid * (24U * 24U);
    OcrWorkspace *ws = &workspaces[gid];

    /* 9 KB Shared Memory por bloco: elimina leituras repetidas de u0/u/inp na VRAM nas 15 passadas */
    __shared__ float s_u0[24 * 24];
    __shared__ float s_u[24 * 24];
    __shared__ float s_inp[24 * 24 * 2];

    for (int i = threadIdx.x; i < 24 * 24; i += blockDim.x) {
        float v = u0_raw[i];
        s_u0[i] = v;
        s_u[i]  = v;
    }
    __syncthreads();

    /* 1. Mini-Diffusion (15 passadas) */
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

    /* 2. Stem 24x24x1 -> 12x12x16 -> 6x6x32 (lê direto de s_u em shared memory!) */
    d_conv3x3_same_i8(s_u,         24, 24, 1,  c_model.stem_w1, c_model.scales[6], c_model.stem_b1, c_model.scales[7], 16, ws->stem_c1, 1);
    d_maxpool2x2(ws->stem_c1, 24, 24, 16, ws->stem_p1);
    d_conv3x3_same_i8(ws->stem_p1, 12, 12, 16, c_model.stem_w2, c_model.scales[8], c_model.stem_b2, c_model.scales[9], 32, ws->stem_c2, 1);
    d_maxpool2x2(ws->stem_c2, 12, 12, 32, ws->h_cur);

    /* 3. 2 Blocos CliffordNet-Micro No-FFN */
    d_clifford_block(&c_model.blk1, &c_model.scales[10], ws->h_cur, ws->h_ln, ws->z_det, ws->dw_tmp, ws->z_ctx);
    d_clifford_block(&c_model.blk2, &c_model.scales[21], ws->h_cur, ws->h_ln, ws->z_det, ws->dw_tmp, ws->z_ctx);

    /* 4. Pooling espacial + Cabeças Lineares (thread 0) */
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

/* Gera deslocamento (dx, dy) em glifo 24x24 (borda zero) para TTA 5x / 9x */
static void shift_glyph_24(const float *src, float *dst, int dx, int dy) {
    memset(dst, 0, 24U * 24U * sizeof(float));
    for (int y = 0; y < 24; ++y) {
        int sy = y - dy;
        if (sy < 0 || sy >= 24) continue;
        for (int x = 0; x < 24; ++x) {
            int sx = x - dx;
            if (sx < 0 || sx >= 24) continue;
            dst[y * 24 + x] = src[sy * 24 + sx];
        }
    }
}

/* Modo --batch-raw: lê N glifos float32 (N*576) de in_path, executa na GPU com chunking + TTA e grava N*2 uint8 */
static int run_batch_raw_mode(const char *in_path, const char *out_path, int tta_n) {
    if (tta_n != 1 && tta_n != 5 && tta_n != 9) tta_n = 1;
    FILE *fi = fopen(in_path, "rb");
    if (!fi) { fprintf(stderr, "Erro ao abrir %s\n", in_path); return 4; }
    fseek(fi, 0, SEEK_END);
    long fsz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    size_t glyph_bytes = 24U * 24U * sizeof(float);
    if (fsz <= 0 || ((size_t)fsz % glyph_bytes) != 0) {
        fprintf(stderr, "Arquivo %s invalido (%ld B, esperado multiplo de %zu B)\n", in_path, fsz, glyph_bytes);
        fclose(fi);
        return 5;
    }
    size_t n_total = (size_t)fsz / glyph_bytes;
    float *h_all = (float *)malloc((size_t)fsz);
    if (!h_all || fread(h_all, 1, (size_t)fsz, fi) != (size_t)fsz) {
        fprintf(stderr, "Erro lendo %s\n", in_path);
        free(h_all); fclose(fi); return 6;
    }
    fclose(fi);

    static const int shifts_9[9][2] = {
        {0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1},
        {-1, -1}, {-1, 1}, {1, -1}, {1, 1}
    };

    /* Chunk seguro para 2 GB VRAM da GTX 760: max 512 glifos por launch (~86 MB VRAM) */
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
    float *acc_lb   = (float *)malloc(CHUNK_MAX * OCR_N_BASE * sizeof(float));
    float *acc_ld   = (float *)malloc(CHUNK_MAX * OCR_N_DIAC * sizeof(float));
    uint8_t *h_out  = (uint8_t *)malloc(n_total * 2U);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    for (size_t off = 0; off < n_total; off += CHUNK_MAX) {
        size_t cur = (n_total - off < CHUNK_MAX) ? (n_total - off) : CHUNK_MAX;
        memset(acc_lb, 0, cur * OCR_N_BASE * sizeof(float));
        memset(acc_ld, 0, cur * OCR_N_DIAC * sizeof(float));

        for (int t = 0; t < tta_n; ++t) {
            int dx = shifts_9[t][0], dy = shifts_9[t][1];
            if (dx == 0 && dy == 0) {
                memcpy(h_chunk, h_all + off * 576U, cur * 576U * sizeof(float));
            } else {
                for (size_t g = 0; g < cur; ++g) {
                    shift_glyph_24(h_all + (off + g) * 576U, h_chunk + g * 576U, dx, dy);
                }
            }
            CUDA_CHECK(cudaMemcpy(d_batch, h_chunk, cur * 576U * sizeof(float), cudaMemcpyHostToDevice));
            k_ocr_hybrid_batch_sm30<<<(unsigned int)cur, 256>>>(
                d_batch, d_ws, d_base, d_diac, d_lb, d_ld, OCR_DIFF_STEPS
            );
            CUDA_CHECK(cudaMemcpy(h_lb, d_lb, cur * OCR_N_BASE * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ld, d_ld, cur * OCR_N_DIAC * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < cur * OCR_N_BASE; ++i) acc_lb[i] += h_lb[i];
            for (size_t i = 0; i < cur * OCR_N_DIAC; ++i) acc_ld[i] += h_ld[i];
        }

        for (size_t g = 0; g < cur; ++g) {
            uint8_t bb = 0; float mb = -1e30f;
            for (uint32_t j = 0; j < OCR_N_BASE; ++j) {
                float v = acc_lb[g * OCR_N_BASE + j];
                if (v > mb) { mb = v; bb = (uint8_t)j; }
            }
            uint8_t bd = 0; float md = -1e30f;
            for (uint32_t j = 0; j < OCR_N_DIAC; ++j) {
                float v = acc_ld[g * OCR_N_DIAC + j];
                if (v > md) { md = v; bd = (uint8_t)j; }
            }
            h_out[(off + g) * 2U]     = bb;
            h_out[(off + g) * 2U + 1] = bd;
        }
    }

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    FILE *fo = fopen(out_path, "wb");
    if (!fo || fwrite(h_out, 1, n_total * 2U, fo) != n_total * 2U) {
        fprintf(stderr, "Erro gravando %s\n", out_path);
        if (fo) fclose(fo);
        return 7;
    }
    fclose(fo);

    printf("BATCH_RAW_CUDA_OK: %zu glifos (TTA=%dx, %zu inferencias) em %.2f ms (%.3f ms/glifo | %.0f glifos/s)\n",
           n_total, tta_n, n_total * (size_t)tta_n, ms, ms / (float)n_total, (float)n_total / (ms * 1e-3f));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_batch); cudaFree(d_ws); cudaFree(d_base); cudaFree(d_diac); cudaFree(d_lb); cudaFree(d_ld);
    free(h_all); free(h_chunk); free(h_lb); free(h_ld); free(acc_lb); free(acc_ld); free(h_out);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Uso:\n");
        printf("  Benchmark + Paridade: %s <ocr_md_36kb_v3_int8.ocrm> [batch_size=256]\n", argv[0]);
        printf("  Lote PDF Real:        %s <ocr_md_36kb_v3_int8.ocrm> --batch-raw <in.f32> <out.bin> [tta=1|5|9]\n", argv[0]);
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
    int rc = ocr_model_load_file(model_path, &h_model);
    if (rc != 0) {
        fprintf(stderr, "Erro ao carregar %s (rc=%d)\n", model_path, rc);
        return 2;
    }
    printf("OCRM v3 carregado: %u B pesos (36,66 KB) | sizeof(OcrModel)=%zu B <= 64 KB __constant__ | CRC32 OK!\n",
           OCR_TOTAL_WEIGHT_BYTES, sizeof(OcrModel));

    /* Copia pesos inteiros para __constant__ memory da GPU */
    CUDA_CHECK(cudaMemcpyToSymbol(c_model, &h_model, sizeof(OcrModel)));

    /* Modo produção: lote binário vindo de PDF real */
    if (argc >= 5 && strcmp(argv[2], "--batch-raw") == 0) {
        int tta_n = (argc >= 6) ? atoi(argv[5]) : 5;
        return run_batch_raw_mode(argv[3], argv[4], tta_n);
    }

    int batch_n = (argc >= 3) ? atoi(argv[2]) : 256;
    if (batch_n < 1) batch_n = 1;
    if (batch_n > 2048) batch_n = 2048;

    size_t batch_floats = (size_t)batch_n * 24U * 24U;
    float *h_batch = (float *)calloc(batch_floats, sizeof(float));
    for (int g = 0; g < batch_n; ++g) {
        float *im = h_batch + (size_t)g * 576U;
        for (int y = 4; y < 20; ++y) {
            im[y * 24 + 11] = 1.0f;
            im[y * 24 + 12] = 1.0f;
        }
    }

    /* Referência CPU (ocr_engine.c AVX1) no glifo 0 */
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

    /* Warmup + Benchmark */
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

    printf("PARIDADE CPU AVX1 vs GPU (__constant__ + __shared__): CPU='%s' (%u,%u) | GPU='%s' (%u,%u) -> %s\n",
           ref_cpu.utf8, ref_cpu.base_id, ref_cpu.diac_id,
           gpu_utf8, h_base[0], h_diac[0], match ? "IDENTICO!" : "DIFERENTE");
    printf("BENCHMARK CUDA v2: %d glifos (15p + Clifford-OCR) em %.2f ms (%.3f ms/glifo | %.0f glifos/s)\n",
           batch_n, ms, ms / (float)batch_n, (float)batch_n / (ms * 1e-3f));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_batch); cudaFree(d_ws); cudaFree(d_base); cudaFree(d_diac);
    free(h_batch); free(h_base); free(h_diac);
    return match ? 0 : 3;
}
