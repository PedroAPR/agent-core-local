#include "ocr_engine.h"
#include "spectral_proj.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef __AVX__
#include <immintrin.h>
#endif

static const char BASE_CHARS[OCR_N_BASE + 1U] =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,;:!?-%()/";

uint32_t ocr_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1U));
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

static size_t ocr_payload_size(void) {
    return sizeof(float) * OCR_N_TENSORS + OCR_TOTAL_WEIGHT_BYTES;
}

_Static_assert(offsetof(OcrModel, head_bd) + OCR_HEAD_BD_N ==
               sizeof(float) * OCR_N_TENSORS + OCR_TOTAL_WEIGHT_BYTES,
               "OcrModel nao pode ter padding interno entre tensores");

int ocr_model_save_file(const char *path, const OcrModel *m) {
    if (!path || !m) return -1;

    const size_t psz = ocr_payload_size();
    OcrModelHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = OCR_MAGIC_0;
    hdr.magic[1] = OCR_MAGIC_1;
    hdr.magic[2] = OCR_MAGIC_2;
    hdr.magic[3] = OCR_MAGIC_3;
    hdr.version  = OCR_MODEL_VERSION;
    hdr.img_sz   = OCR_IMG_SZ;
    hdr.diff_steps = OCR_DIFF_STEPS;
    hdr.n_base   = OCR_N_BASE;
    hdr.n_diac   = OCR_N_DIAC;
    hdr.payload_bytes = (uint32_t)psz;
    hdr.crc32 = ocr_crc32((const uint8_t *)m, psz);

    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;

    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        fwrite(m, 1, psz, fp) != psz) {
        fclose(fp);
        return -3;
    }
    fclose(fp);
    return 0;
}

int ocr_model_load_file(const char *path, OcrModel *m) {
    if (!path || !m) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;

    const size_t psz = ocr_payload_size();
    OcrModelHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return -3;
    }
    if (hdr.magic[0] != OCR_MAGIC_0 || hdr.magic[1] != OCR_MAGIC_1 ||
        hdr.magic[2] != OCR_MAGIC_2 || hdr.magic[3] != OCR_MAGIC_3 ||
        hdr.version != OCR_MODEL_VERSION ||
        hdr.img_sz != OCR_IMG_SZ ||
        hdr.n_base != OCR_N_BASE ||
        hdr.n_diac != OCR_N_DIAC ||
        hdr.payload_bytes != (uint32_t)psz) {
        fclose(fp);
        return -4;
    }
    memset(m, 0, sizeof(OcrModel));
    if (fread(m, 1, psz, fp) != psz) {
        fclose(fp);
        return -5;
    }
    fclose(fp);

    uint32_t calc = ocr_crc32((const uint8_t *)m, psz);
    if (calc != hdr.crc32) return -6;
    return 0;
}

/* Ativação hardcoded leaky_relu_s3 (alpha = 1/8 = 0.125f) em AVX1 */
void ocr_leaky_relu_s3_f32(float *buf, size_t n) {
    size_t i = 0;
#ifdef __AVX__
    const __m256 v_alpha = _mm256_set1_ps(0.125f);
    for (; i + 8U <= n; i += 8U) {
        __m256 x = _mm256_loadu_ps(buf + i);
        __m256 s = _mm256_mul_ps(x, v_alpha);
        __m256 y = _mm256_max_ps(x, s);
        _mm256_storeu_ps(buf + i, y);
    }
#endif
    for (; i < n; ++i) {
        float x = buf[i];
        float s = x * 0.125f;
        buf[i] = (x > s) ? x : s;
    }
}

static void conv2d_3x3_same_i8(
    const float *in, int H, int W, int cin,
    const int8_t *w_i8, float sw,
    const int8_t *b_i8, float sb,
    int cout, float *out)
{
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float *out_px = out + ((size_t)(y * W + x) * (size_t)cout);
            for (int oc = 0; oc < cout; ++oc) out_px[oc] = (float)b_i8[oc] * sb;
            for (int ky = -1; ky <= 1; ++ky) {
                int iy = y + ky;
                if (iy < 0 || iy >= H) continue;
                for (int kx = -1; kx <= 1; ++kx) {
                    int ix = x + kx;
                    if (ix < 0 || ix >= W) continue;
                    const float *in_px = in + ((size_t)(iy * W + ix) * (size_t)cin);
                    const int8_t *w_k = w_i8 + ((size_t)(((ky + 1) * 3 + (kx + 1)) * cin * cout));
                    for (int ic = 0; ic < cin; ++ic) {
                        float v = in_px[ic] * sw;
                        const int8_t *w_row = w_k + ((size_t)ic * (size_t)cout);
                        for (int oc = 0; oc < cout; ++oc) {
                            out_px[oc] += v * (float)w_row[oc];
                        }
                    }
                }
            }
        }
    }
}

/* Depthwise 3x3 SAME em layout NHWC (W_dw shape [3, 3, 1, C]) */
static void dwconv3x3_same_i8(
    const float *in, int H, int W, int C,
    const int8_t *w_i8, float sw,
    const int8_t *b_i8, float sb,
    float *out)
{
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float *out_px = out + ((size_t)(y * W + x) * (size_t)C);
            for (int c = 0; c < C; ++c) out_px[c] = (float)b_i8[c] * sb;
            for (int ky = -1; ky <= 1; ++ky) {
                int iy = y + ky;
                if (iy < 0 || iy >= H) continue;
                for (int kx = -1; kx <= 1; ++kx) {
                    int ix = x + kx;
                    if (ix < 0 || ix >= W) continue;
                    const float *in_px = in + ((size_t)(iy * W + ix) * (size_t)C);
                    const int8_t *w_k = w_i8 + ((size_t)(((ky + 1) * 3 + (kx + 1)) * C));
                    for (int c = 0; c < C; ++c) {
                        out_px[c] += (in_px[c] * sw) * (float)w_k[c];
                    }
                }
            }
        }
    }
}

static void maxpool2x2_nhwc(const float *in, int H, int W, int C, float *out) {
    int oh = H / 2, ow = W / 2;
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            const float *p00 = in + ((size_t)((2 * y) * W + (2 * x)) * (size_t)C);
            const float *p01 = in + ((size_t)((2 * y) * W + (2 * x + 1)) * (size_t)C);
            const float *p10 = in + ((size_t)((2 * y + 1) * W + (2 * x)) * (size_t)C);
            const float *p11 = in + ((size_t)((2 * y + 1) * W + (2 * x + 1)) * (size_t)C);
            float *dst = out + ((size_t)(y * ow + x) * (size_t)C);
            for (int c = 0; c < C; ++c) {
                float m0 = (p00[c] > p01[c]) ? p00[c] : p01[c];
                float m1 = (p10[c] > p11[c]) ? p10[c] : p11[c];
                dst[c] = (m0 > m1) ? m0 : m1;
            }
        }
    }
}

static void linear_vec_i8(const float *x, size_t din,
                          const int8_t *w, float sw,
                          const int8_t *b, float sb,
                          size_t dout, float *y)
{
    for (size_t j = 0; j < dout; ++j) y[j] = (float)b[j] * sb;
    for (size_t i = 0; i < din; ++i) {
        float v = x[i] * sw;
        const int8_t *row = w + i * dout;
        for (size_t j = 0; j < dout; ++j) y[j] += v * (float)row[j];
    }
}

/* Bloco CliffordNet-Micro (D=32, shifts={1,2,4}, Gated Geometric Residual, zero FFN)
 * Usa clifford_interact_f32 (AVX1 fundido em registradores, 0 cópias!) */
static void clifford_block_run(const OcrCliffordBlock *blk, const float *sc,
                               OcrWorkspace *ws, float *x_io)
{
    const size_t N = 36U; /* 6x6 */
    const size_t D = OCR_CLF_D;
    static const size_t SHIFTS[3] = { 1U, 2U, 4U };

    /* 1. LayerNorm por pixel (32 canais) */
    for (size_t p = 0; p < N; ++p) {
        const float *xp = x_io + p * D;
        float *lnp = ws->h_ln + p * D;
        float mu = 0.0f;
        for (size_t c = 0; c < D; ++c) mu += xp[c];
        mu /= (float)D;
        float var = 0.0f;
        for (size_t c = 0; c < D; ++c) { float d = xp[c] - mu; var += d * d; }
        float inv_sd = 1.0f / sqrtf(var / (float)D + 1e-5f);
        for (size_t c = 0; c < D; ++c) lnp[c] = (xp[c] - mu) * inv_sd;
    }

    /* 2. Dual-Stream: z_det = Linear(h_ln); z_ctx = DWConv3x3(leaky(DWConv3x3(h_ln))) - z_det */
    for (size_t p = 0; p < N; ++p) {
        linear_vec_i8(ws->h_ln + p * D, D, blk->w_det, sc[0], blk->b_det, sc[1], D, ws->z_det + p * D);
    }
    dwconv3x3_same_i8(ws->h_ln, 6, 6, (int)D, blk->dw1, sc[2], blk->db1, sc[3], ws->dw_tmp);
    ocr_leaky_relu_s3_f32(ws->dw_tmp, N * D);
    dwconv3x3_same_i8(ws->dw_tmp, 6, 6, (int)D, blk->dw2, sc[4], blk->db2, sc[5], ws->z_ctx);
    for (size_t i = 0; i < N * D; ++i) ws->z_ctx[i] -= ws->z_det[i];

    /* 3. Sparse Rolling Interaction (AVX1 fundido) + Projeção + GGR por pixel */
    for (size_t p = 0; p < N; ++p) {
        const float *hd = ws->z_det + p * D;
        const float *hc = ws->z_ctx + p * D;
        const float *lnp = ws->h_ln + p * D;
        float g_raw[192];
        for (size_t s = 0; s < 3U; ++s) {
            clifford_interact_f32(hd, hc, D, SHIFTS[s],
                                  g_raw + (2U * s) * D,
                                  g_raw + (2U * s + 1U) * D);
        }
        float g_feat[32];
        linear_vec_i8(g_raw, 192U, blk->w_proj, sc[6], blk->b_proj, sc[7], D, g_feat);

        float cat64[64];
        memcpy(cat64, lnp, D * sizeof(float));
        memcpy(cat64 + D, g_feat, D * sizeof(float));
        float gate_pre[32];
        linear_vec_i8(cat64, 64U, blk->w_gate, sc[8], blk->b_gate, sc[9], D, gate_pre);

        float *xp = x_io + p * D;
        for (size_t c = 0; c < D; ++c) {
            float alpha = 1.0f / (1.0f + expf(-gate_pre[c]));
            float lnx = lnp[c];
            float lns = lnx * 0.125f;
            float act_ln = (lnx > lns) ? lnx : lns;
            float gam = (float)blk->gamma[c] * sc[10];
            xp[c] += gam * (act_ln + alpha * g_feat[c]);
        }
    }
}

void ocr_mini_diffusion_run(const OcrModel *m, OcrWorkspace *ws,
                            const float *u0_raw, uint32_t n_steps,
                            float *out_clean)
{
    const size_t npix = 24U * 24U;
    memcpy(ws->den_u, u0_raw, npix * sizeof(float));

    for (uint32_t step = 0; step < n_steps; ++step) {
        for (size_t i = 0; i < npix; ++i) {
            ws->den_inp[2U * i]      = ws->den_u[i];
            ws->den_inp[2U * i + 1U] = u0_raw[i];
        }
        conv2d_3x3_same_i8(ws->den_inp, 24, 24, 2,
                           m->den_w1, m->scales[0], m->den_b1, m->scales[1],
                           16, ws->den_h1);
        ocr_leaky_relu_s3_f32(ws->den_h1, 24U * 24U * 16U);

        conv2d_3x3_same_i8(ws->den_h1, 24, 24, 16,
                           m->den_w2, m->scales[2], m->den_b2, m->scales[3],
                           16, ws->den_h2);
        ocr_leaky_relu_s3_f32(ws->den_h2, 24U * 24U * 16U);

        conv2d_3x3_same_i8(ws->den_h2, 24, 24, 16,
                           m->den_w3, m->scales[4], m->den_b3, m->scales[5],
                           1, ws->den_delta);

        for (size_t i = 0; i < npix; ++i) {
            float u_next = ws->den_u[i] + 0.18f * ws->den_delta[i];
            if (u_next < 0.0f) u_next = 0.0f;
            if (u_next > 1.0f) u_next = 1.0f;
            ws->den_u[i] = u_next;
        }
    }
    memcpy(out_clean, ws->den_u, npix * sizeof(float));
}

static uint8_t argmax_softmax(const float *logits, size_t n, float *out_conf) {
    uint8_t best = 0;
    float max_v = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > max_v) { max_v = logits[i]; best = (uint8_t)i; }
    }
    float sum_e = 0.0f;
    for (size_t i = 0; i < n; ++i) sum_e += expf(logits[i] - max_v);
    if (out_conf) *out_conf = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    return best;
}

static void avg_region(const float *h, int y0, int y1, int x0, int x1, float *dst) {
    const int D = (int)OCR_CLF_D;
    float inv = 1.0f / (float)((y1 - y0) * (x1 - x0));
    for (int c = 0; c < D; ++c) dst[c] = 0.0f;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const float *p = h + ((size_t)(y * 6 + x) * (size_t)D);
            for (int c = 0; c < D; ++c) dst[c] += p[c];
        }
    }
    for (int c = 0; c < D; ++c) dst[c] *= inv;
}

void ocr_hybrid_predict(const OcrModel *m, OcrWorkspace *ws,
                        const float *img_clean, OcrPrediction *pred)
{
    /* Stem 24x24x1 -> 12x12x16 -> 6x6x32 */
    conv2d_3x3_same_i8(img_clean, 24, 24, 1,
                       m->stem_w1, m->scales[6], m->stem_b1, m->scales[7],
                       16, ws->stem_c1);
    ocr_leaky_relu_s3_f32(ws->stem_c1, 24U * 24U * 16U);
    maxpool2x2_nhwc(ws->stem_c1, 24, 24, 16, ws->stem_p1);

    conv2d_3x3_same_i8(ws->stem_p1, 12, 12, 16,
                       m->stem_w2, m->scales[8], m->stem_b2, m->scales[9],
                       32, ws->stem_c2);
    ocr_leaky_relu_s3_f32(ws->stem_c2, 12U * 12U * 32U);
    maxpool2x2_nhwc(ws->stem_c2, 12, 12, 32, ws->h_cur);

    /* 2 Blocos CliffordNet-Micro No-FFN (scales[10..20] e scales[21..31]) */
    clifford_block_run(&m->blk1, &m->scales[10], ws, ws->h_cur);
    clifford_block_run(&m->blk2, &m->scales[21], ws, ws->h_cur);

    /* Cabeça Base: 4 quadrantes 3x3 -> 128 dims -> 73 bases (scales[32..33]) */
    avg_region(ws->h_cur, 0, 3, 0, 3, ws->feat_b + 0);
    avg_region(ws->h_cur, 0, 3, 3, 6, ws->feat_b + 32);
    avg_region(ws->h_cur, 3, 6, 0, 3, ws->feat_b + 64);
    avg_region(ws->h_cur, 3, 6, 3, 6, ws->feat_b + 96);
    linear_vec_i8(ws->feat_b, 128U, m->head_wb, m->scales[32], m->head_bb, m->scales[33],
                  OCR_N_BASE, ws->logits_b);

    /* Cabeça Diacríticos: top 2x6 + bot 2x6 + global -> 96 dims -> 6 diacríticos (scales[34..35]) */
    avg_region(ws->h_cur, 0, 2, 0, 6, ws->feat_d + 0);
    avg_region(ws->h_cur, 4, 6, 0, 6, ws->feat_d + 32);
    avg_region(ws->h_cur, 0, 6, 0, 6, ws->feat_d + 64);
    linear_vec_i8(ws->feat_d, 96U, m->head_wd, m->scales[34], m->head_bd, m->scales[35],
                  OCR_N_DIAC, ws->logits_d);

    pred->base_id = argmax_softmax(ws->logits_b, OCR_N_BASE, &pred->conf_base);
    pred->diac_id = argmax_softmax(ws->logits_d, OCR_N_DIAC, &pred->conf_diac);
    ocr_decode_ptbr(pred->base_id, pred->diac_id, pred->utf8);
}

void ocr_infer_glyph(const OcrModel *m, OcrWorkspace *ws,
                     const float *u0_raw, uint32_t n_steps,
                     OcrPrediction *pred)
{
    float clean[24 * 24];
    ocr_mini_diffusion_run(m, ws, u0_raw, n_steps, clean);
    ocr_hybrid_predict(m, ws, clean, pred);
}

void ocr_decode_ptbr(uint8_t base_id, uint8_t diac_id, char out_utf8[8]) {
    memset(out_utf8, 0, 8);
    if (base_id >= OCR_N_BASE) { out_utf8[0] = '?'; return; }
    char b = BASE_CHARS[base_id];
    const char *mapped = NULL;
    if (diac_id == 1U) {
        switch (b) {
            case 'a': mapped = "\xC3\xA1"; break; case 'e': mapped = "\xC3\xA9"; break;
            case 'i': mapped = "\xC3\xAD"; break; case 'o': mapped = "\xC3\xB3"; break;
            case 'u': mapped = "\xC3\xBA"; break; case 'A': mapped = "\xC3\x81"; break;
            case 'E': mapped = "\xC3\x89"; break; case 'I': mapped = "\xC3\x8D"; break;
            case 'O': mapped = "\xC3\x93"; break; case 'U': mapped = "\xC3\x9A"; break;
            default: break;
        }
    } else if (diac_id == 2U) {
        if (b == 'a') mapped = "\xC3\xA0"; else if (b == 'A') mapped = "\xC3\x80";
    } else if (diac_id == 3U) {
        switch (b) {
            case 'a': mapped = "\xC3\xA2"; break; case 'e': mapped = "\xC3\xAA"; break;
            case 'o': mapped = "\xC3\xB4"; break; case 'A': mapped = "\xC3\x82"; break;
            case 'E': mapped = "\xC3\x8A"; break; case 'O': mapped = "\xC3\x94"; break;
            default: break;
        }
    } else if (diac_id == 4U) {
        switch (b) {
            case 'a': mapped = "\xC3\xA3"; break; case 'o': mapped = "\xC3\xB5"; break;
            case 'A': mapped = "\xC3\x83"; break; case 'O': mapped = "\xC3\x95"; break;
            default: break;
        }
    } else if (diac_id == 5U) {
        if (b == 'c') mapped = "\xC3\xA7"; else if (b == 'C') mapped = "\xC3\x87";
    }
    if (mapped) strcpy(out_utf8, mapped);
    else { out_utf8[0] = b; out_utf8[1] = '\0'; }
}
