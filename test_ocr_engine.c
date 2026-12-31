#define _POSIX_C_SOURCE 200809L

#include "ocr_engine.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void fill_deterministic_model(OcrModel *m) {
    memset(m, 0, sizeof(*m));
    for (uint32_t i = 0; i < OCR_N_TENSORS; ++i) {
        m->scales[i] = 0.004f;
    }
    uint8_t *w = (uint8_t *)m->den_w1;
    uint32_t x = 0x12345678U;
    for (size_t i = 0; i < OCR_TOTAL_WEIGHT_BYTES; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w[i] = (uint8_t)((int8_t)((int)(x % 25U) - 12));
    }
}

int main(void) {
    /* 1. Teste de leaky_relu_s3 (alpha = 1/8 = 0.125f) */
    float act[11] = { -8.0f, -4.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 4.0f, -16.0f, 2.0f, -0.25f };
    float exp_act[11] = { -1.0f, -0.5f, -0.125f, -0.0625f, 0.0f, 0.5f, 1.0f, 4.0f, -2.0f, 2.0f, -0.03125f };
    ocr_leaky_relu_s3_f32(act, 11);
    for (int i = 0; i < 11; ++i) {
        assert(fabsf(act[i] - exp_act[i]) < 1e-6f);
    }

    /* 2. Teste do decodificador UTF-8 PT-BR */
    char utf8[8];
    ocr_decode_ptbr(10, 4, utf8); assert(strcmp(utf8, "\xC3\xA3") == 0); /* a + til = ã */
    ocr_decode_ptbr(12, 5, utf8); assert(strcmp(utf8, "\xC3\xA7") == 0); /* c + cedilha = ç */
    ocr_decode_ptbr(14, 1, utf8); assert(strcmp(utf8, "\xC3\xA9") == 0); /* e + agudo = é */
    ocr_decode_ptbr(24, 1, utf8); assert(strcmp(utf8, "\xC3\xB3") == 0); /* o + agudo = ó */
    ocr_decode_ptbr(0,  0, utf8); assert(strcmp(utf8, "0") == 0);
    ocr_decode_ptbr(70, 0, utf8); assert(strcmp(utf8, "(") == 0);
    ocr_decode_ptbr(71, 0, utf8); assert(strcmp(utf8, ")") == 0);
    ocr_decode_ptbr(72, 0, utf8); assert(strcmp(utf8, "/") == 0);

    /* 3. Teste de persistência OCRM + detecção de corrupção CRC32 */
    static OcrModel m1, m2;
    static OcrWorkspace ws;
    fill_deterministic_model(&m1);

    const char *tmp_path = "/tmp/test_ocr_76kb.ocrm";
    assert(ocr_model_save_file(tmp_path, &m1) == 0);
    assert(ocr_model_load_file(tmp_path, &m2) == 0);
    assert(memcmp(&m1, &m2, sizeof(OcrModel)) == 0);

    /* Corrompe 1 byte no arquivo e confirma rejeição pelo CRC32 */
    FILE *fp = fopen(tmp_path, "r+b");
    assert(fp != NULL);
    fseek(fp, 128, SEEK_SET);
    int b = fgetc(fp);
    fseek(fp, 128, SEEK_SET);
    fputc(b ^ 0x01, fp);
    fclose(fp);
    assert(ocr_model_load_file(tmp_path, &m2) == -6);
    remove(tmp_path);

    /* 4. Teste de inferência E2E (15 passadas Mini-Diffusion + Mini-CNN 6x6) + determinismo */
    float glyph[24 * 24];
    for (int i = 0; i < 24 * 24; ++i) {
        glyph[i] = (float)((i * 37) % 100) / 100.0f;
    }

    OcrPrediction p1, p2;
    ocr_infer_glyph(&m1, &ws, glyph, OCR_DIFF_STEPS, &p1);
    ocr_infer_glyph(&m1, &ws, glyph, OCR_DIFF_STEPS, &p2);
    assert(p1.base_id == p2.base_id);
    assert(p1.diac_id == p2.diac_id);
    assert(strcmp(p1.utf8, p2.utf8) == 0);
    assert(p1.conf_base > 0.0f && p1.conf_base <= 1.0f);
    assert(p1.conf_diac > 0.0f && p1.conf_diac <= 1.0f);

    /* 5. Benchmark de latência CPU (20 glifos com 15 passadas completas) */
    const int N_RUNS = 20;
    double t0 = now_ms();
    for (int r = 0; r < N_RUNS; ++r) {
        ocr_infer_glyph(&m1, &ws, glyph, OCR_DIFF_STEPS, &p1);
    }
    double ms_per_glyph = (now_ms() - t0) / (double)N_RUNS;

    printf("OK test_ocr_engine: pesos=%u B (%.2f KB) | workspace=%zu B (%.1f KB) | "
           "15p+CNN=%.2f ms/glifo | pred='%s' (base=%u, diac=%u)\n",
           OCR_TOTAL_WEIGHT_BYTES, (double)OCR_TOTAL_WEIGHT_BYTES / 1024.0,
           sizeof(OcrWorkspace), (double)sizeof(OcrWorkspace) / 1024.0,
           ms_per_glyph, p1.utf8, p1.base_id, p1.diac_id);
    return 0;
}
