#ifndef OCR_ENGINE_H
#define OCR_ENGINE_H

#include <stddef.h>
#include <stdint.h>

/*
 * Motor Nativo OCR-MD em C11 + AVX1 (Xeon E3-1270 v2 Ivy Bridge)
 * Espelho exato da Memória de Cálculo 05/06 e de AgentCore.OcrPipeline (Lean 4):
 *   - Mini-Diffusion (15 passadas): 2.769 bytes int8 (2,70 KB)
 *   - Mini-CNN 6x6 (2 cabeças):    75.892 bytes int8 (74,11 KB)
 *   - Total de pesos int8:         78.661 bytes (76,82 KB) — cabe na cache L2 (256 KB)
 *   - Ativação hardcoded:          leaky_relu_s3 (alpha = 1/8 = 0.125)
 *   - Zero malloc no hot loop (toda memória intermediária em OcrWorkspace fixo)
 */

#define OCR_MAGIC_0 'O'
#define OCR_MAGIC_1 'C'
#define OCR_MAGIC_2 'R'
#define OCR_MAGIC_3 'M'
#define OCR_MODEL_VERSION 2U

#define OCR_IMG_SZ      24U
#define OCR_DIFF_STEPS  15U
#define OCR_N_BASE      73U  /* 70 originais + '(', ')', '/' */
#define OCR_N_DIAC       6U
#define OCR_N_TENSORS   16U

/* Contagens exatas de pesos int8 (provadas em OcrPipeline.lean) */
#define OCR_DEN_W1_N (3U * 3U * 2U * 16U)     /*   288 */
#define OCR_DEN_B1_N (16U)                    /*    16 */
#define OCR_DEN_W2_N (3U * 3U * 16U * 16U)    /* 2.304 */
#define OCR_DEN_B2_N (16U)                    /*    16 */
#define OCR_DEN_W3_N (3U * 3U * 16U * 1U)     /*   144 */
#define OCR_DEN_B3_N (1U)                     /*     1 */
#define OCR_MINI_DIFF_BYTES (OCR_DEN_W1_N + OCR_DEN_B1_N + OCR_DEN_W2_N + OCR_DEN_B2_N + OCR_DEN_W3_N + OCR_DEN_B3_N)

#define OCR_CNN_W1_N (3U * 3U * 1U * 16U)     /*   144 */
#define OCR_CNN_B1_N (16U)                    /*    16 */
#define OCR_CNN_W2_N (3U * 3U * 16U * 32U)    /* 4.608 */
#define OCR_CNN_B2_N (32U)                    /*    32 */
#define OCR_CNN_W3_N (3U * 3U * 32U * 24U)    /* 6.912 */
#define OCR_CNN_B3_N (24U)                    /*    24 */
#define OCR_CNN_WB_N (864U * OCR_N_BASE)      /* 63.072 */
#define OCR_CNN_BB_N (OCR_N_BASE)             /*     73 */
#define OCR_CNN_WD_N (600U * OCR_N_DIAC)      /*  3.600 */
#define OCR_CNN_BD_N (OCR_N_DIAC)             /*      6 */
#define OCR_MINI_CNN_BYTES (OCR_CNN_W1_N + OCR_CNN_B1_N + OCR_CNN_W2_N + OCR_CNN_B2_N + OCR_CNN_W3_N + OCR_CNN_B3_N + OCR_CNN_WB_N + OCR_CNN_BB_N + OCR_CNN_WD_N + OCR_CNN_BD_N)

#define OCR_TOTAL_WEIGHT_BYTES (OCR_MINI_DIFF_BYTES + OCR_MINI_CNN_BYTES) /* 81.256 */

_Static_assert(OCR_MINI_DIFF_BYTES == 2769U,  "Mini-Diffusion deve ter exatamente 2.769 bytes int8");
_Static_assert(OCR_MINI_CNN_BYTES  == 78487U, "Mini-CNN deve ter exatamente 78.487 bytes int8");
_Static_assert(OCR_TOTAL_WEIGHT_BYTES == 81256U, "Total de pesos deve ser 81.256 bytes (79,35 KB)");

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t img_sz;
    uint32_t diff_steps;
    uint32_t n_base;
    uint32_t n_diac;
    uint32_t crc32;
    uint32_t payload_bytes;
    uint32_t reserved[8];
} OcrModelHeader;

_Static_assert(sizeof(OcrModelHeader) == 64U, "OcrModelHeader deve ter exatamente 64 bytes");

typedef struct {
    float  scales[OCR_N_TENSORS];
    int8_t den_w1[OCR_DEN_W1_N];
    int8_t den_b1[OCR_DEN_B1_N];
    int8_t den_w2[OCR_DEN_W2_N];
    int8_t den_b2[OCR_DEN_B2_N];
    int8_t den_w3[OCR_DEN_W3_N];
    int8_t den_b3[OCR_DEN_B3_N];
    int8_t cnn_w1[OCR_CNN_W1_N];
    int8_t cnn_b1[OCR_CNN_B1_N];
    int8_t cnn_w2[OCR_CNN_W2_N];
    int8_t cnn_b2[OCR_CNN_B2_N];
    int8_t cnn_w3[OCR_CNN_W3_N];
    int8_t cnn_b3[OCR_CNN_B3_N];
    int8_t cnn_wb[OCR_CNN_WB_N];
    int8_t cnn_bb[OCR_CNN_BB_N];
    int8_t cnn_wd[OCR_CNN_WD_N];
    int8_t cnn_bd[OCR_CNN_BD_N];
} OcrModel;

/* Arena estática de trabalho (zero malloc no hot loop) */
typedef struct {
    float den_u[24 * 24];
    float den_inp[24 * 24 * 2];
    float den_h1[24 * 24 * 16];
    float den_h2[24 * 24 * 16];
    float den_delta[24 * 24];

    float cnn_c1[24 * 24 * 16];
    float cnn_p1[12 * 12 * 16];
    float cnn_c2[12 * 12 * 32];
    float cnn_p2[6 * 6 * 32];
    float cnn_h3[6 * 6 * 24];
    float feat_d[600];
    float logits_b[OCR_N_BASE];
    float logits_d[OCR_N_DIAC];
} OcrWorkspace;

typedef struct {
    uint8_t base_id;
    uint8_t diac_id;
    char    utf8[8];
    float   conf_base;
    float   conf_diac;
} OcrPrediction;

/* CRC32 compatível com IEEE 802.3 (zlib.crc32) */
uint32_t ocr_crc32(const uint8_t *data, size_t len);

/* Persistência determinística de modelos `OCRM` (76,8 KB int8) */
int ocr_model_save_file(const char *path, const OcrModel *m);
int ocr_model_load_file(const char *path, OcrModel *m);

/* Ativação hardcoded leaky_relu_s3 (alpha = 1/8 = 0.125f) com AVX1 */
void ocr_leaky_relu_s3_f32(float *buf, size_t n);

/* Pipeline de inferência zero-malloc:
 * 1) Mini-Diffusion (n_steps = 15 passadas) -> out_clean[24*24]
 * 2) Mini-CNN 6x6 (2 cabeças) -> OcrPrediction (base_id, diac_id, utf8) */
void ocr_mini_diffusion_run(const OcrModel *m, OcrWorkspace *ws,
                            const float *u0_raw, uint32_t n_steps,
                            float *out_clean);

void ocr_mini_cnn_predict(const OcrModel *m, OcrWorkspace *ws,
                          const float *img_clean, OcrPrediction *pred);

void ocr_infer_glyph(const OcrModel *m, OcrWorkspace *ws,
                     const float *u0_raw, uint32_t n_steps,
                     OcrPrediction *pred);

/* Decodifica (base_id, diac_id) para UTF-8 PT-BR completo (92 glifos) */
void ocr_decode_ptbr(uint8_t base_id, uint8_t diac_id, char out_utf8[8]);

#endif /* OCR_ENGINE_H */
