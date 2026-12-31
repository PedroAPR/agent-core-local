#include "ocr_engine.h"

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

_Static_assert(offsetof(OcrModel, cnn_bd) + OCR_CNN_BD_N ==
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
    if (calc != hdr.crc32) {
        return -6;
    }
    return 0;
}

/* Ativação hardcoded leaky_relu_s3 (alpha = 1/8 = 0.125f):
 * max(x, 0.125f * x) — exatamente 2 operações vetoriais AVX1 (vmulps + vmaxps). */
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

/* Convolução 3x3 SAME em layout NHWC com pesos int8 quantizados por tensor:
 * W tem shape [3, 3, cin, cout] e b tem shape [cout]. */
static void conv2d_3x3_same_i8(
    const float *in, int H, int W, int cin,
    const int8_t *w_i8, float sw,
    const int8_t *b_i8, float sb,
    int cout, float *out)
{
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float *out_px = out + ((size_t)(y * W + x) * (size_t)cout);
            for (int oc = 0; oc < cout; ++oc) {
                out_px[oc] = (float)b_i8[oc] * sb;
            }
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

static void maxpool2x2_nhwc(const float *in, int H, int W, int C, float *out) {
    int oh = H / 2;
    int ow = W / 2;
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
        if (logits[i] > max_v) {
            max_v = logits[i];
            best = (uint8_t)i;
        }
    }
    float sum_e = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum_e += expf(logits[i] - max_v);
    }
    if (out_conf) {
        *out_conf = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    }
    return best;
}

void ocr_mini_cnn_predict(const OcrModel *m, OcrWorkspace *ws,
                          const float *img_clean, OcrPrediction *pred)
{
    /* Conv1 24x24x1 -> 24x24x16 -> leaky_relu_s3 -> Pool -> 12x12x16 */
    conv2d_3x3_same_i8(img_clean, 24, 24, 1,
                       m->cnn_w1, m->scales[6], m->cnn_b1, m->scales[7],
                       16, ws->cnn_c1);
    ocr_leaky_relu_s3_f32(ws->cnn_c1, 24U * 24U * 16U);
    maxpool2x2_nhwc(ws->cnn_c1, 24, 24, 16, ws->cnn_p1);

    /* Conv2 12x12x16 -> 12x12x32 -> leaky_relu_s3 -> Pool -> 6x6x32 */
    conv2d_3x3_same_i8(ws->cnn_p1, 12, 12, 16,
                       m->cnn_w2, m->scales[8], m->cnn_b2, m->scales[9],
                       32, ws->cnn_c2);
    ocr_leaky_relu_s3_f32(ws->cnn_c2, 12U * 12U * 32U);
    maxpool2x2_nhwc(ws->cnn_c2, 12, 12, 32, ws->cnn_p2);

    /* Conv3 6x6x32 -> 6x6x24 -> leaky_relu_s3 */
    conv2d_3x3_same_i8(ws->cnn_p2, 6, 6, 32,
                       m->cnn_w3, m->scales[10], m->cnn_b3, m->scales[11],
                       24, ws->cnn_h3);
    ocr_leaky_relu_s3_f32(ws->cnn_h3, 6U * 6U * 24U);

    /* Cabeça 1 (Base): feat_b = cnn_h3[864] @ Wb[864, 70] + bb[70] */
    for (uint32_t j = 0; j < OCR_N_BASE; ++j) {
        ws->logits_b[j] = (float)m->cnn_bb[j] * m->scales[13];
    }
    for (size_t i = 0; i < 864U; ++i) {
        float fi = ws->cnn_h3[i] * m->scales[12];
        const int8_t *w_row = m->cnn_wb + i * OCR_N_BASE;
        for (uint32_t j = 0; j < OCR_N_BASE; ++j) {
            ws->logits_b[j] += fi * (float)w_row[j];
        }
    }

    /* Cabeça 2 (Diacrítico): top_2x6 (288) + bot_2x6 (288) + glob_avg (24) = 600 */
    memcpy(ws->feat_d, ws->cnn_h3, 288U * sizeof(float));
    memcpy(ws->feat_d + 288U, ws->cnn_h3 + (4U * 6U * 24U), 288U * sizeof(float));
    for (uint32_t c = 0; c < 24U; ++c) {
        float acc = 0.0f;
        for (uint32_t p = 0; p < 36U; ++p) {
            acc += ws->cnn_h3[p * 24U + c];
        }
        ws->feat_d[576U + c] = acc / 36.0f;
    }

    for (uint32_t j = 0; j < OCR_N_DIAC; ++j) {
        ws->logits_d[j] = (float)m->cnn_bd[j] * m->scales[15];
    }
    for (size_t i = 0; i < 600U; ++i) {
        float fi = ws->feat_d[i] * m->scales[14];
        const int8_t *w_row = m->cnn_wd + i * OCR_N_DIAC;
        for (uint32_t j = 0; j < OCR_N_DIAC; ++j) {
            ws->logits_d[j] += fi * (float)w_row[j];
        }
    }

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
    ocr_mini_cnn_predict(m, ws, clean, pred);
}

void ocr_decode_ptbr(uint8_t base_id, uint8_t diac_id, char out_utf8[8]) {
    memset(out_utf8, 0, 8);
    if (base_id >= OCR_N_BASE) {
        out_utf8[0] = '?';
        return;
    }
    char b = BASE_CHARS[base_id];
    const char *mapped = NULL;
    if (diac_id == 1U) { /* agudo */
        switch (b) {
            case 'a': mapped = "\xC3\xA1"; break; /* á */
            case 'e': mapped = "\xC3\xA9"; break; /* é */
            case 'i': mapped = "\xC3\xAD"; break; /* í */
            case 'o': mapped = "\xC3\xB3"; break; /* ó */
            case 'u': mapped = "\xC3\xBA"; break; /* ú */
            case 'A': mapped = "\xC3\x81"; break; /* Á */
            case 'E': mapped = "\xC3\x89"; break; /* É */
            case 'I': mapped = "\xC3\x8D"; break; /* Í */
            case 'O': mapped = "\xC3\x93"; break; /* Ó */
            case 'U': mapped = "\xC3\x9A"; break; /* Ú */
            default: break;
        }
    } else if (diac_id == 2U) { /* crase */
        if (b == 'a') mapped = "\xC3\xA0";      /* à */
        else if (b == 'A') mapped = "\xC3\x80"; /* À */
    } else if (diac_id == 3U) { /* circunflexo */
        switch (b) {
            case 'a': mapped = "\xC3\xA2"; break; /* â */
            case 'e': mapped = "\xC3\xAA"; break; /* ê */
            case 'o': mapped = "\xC3\xB4"; break; /* ô */
            case 'A': mapped = "\xC3\x82"; break; /* Â */
            case 'E': mapped = "\xC3\x8A"; break; /* Ê */
            case 'O': mapped = "\xC3\x94"; break; /* Ô */
            default: break;
        }
    } else if (diac_id == 4U) { /* til */
        switch (b) {
            case 'a': mapped = "\xC3\xA3"; break; /* ã */
            case 'o': mapped = "\xC3\xB5"; break; /* õ */
            case 'A': mapped = "\xC3\x83"; break; /* Ã */
            case 'O': mapped = "\xC3\x95"; break; /* Õ */
            default: break;
        }
    } else if (diac_id == 5U) { /* cedilha */
        if (b == 'c') mapped = "\xC3\xA7";      /* ç */
        else if (b == 'C') mapped = "\xC3\x87"; /* Ç */
    }

    if (mapped) {
        strcpy(out_utf8, mapped);
    } else {
        out_utf8[0] = b;
        out_utf8[1] = '\0';
    }
}
