#ifndef OCR_ENGINE_H
#define OCR_ENGINE_H

#include <stddef.h>
#include <stdint.h>

/*
 * Motor Nativo OCR-MD Híbrido v3 em C11 + AVX1 (Xeon E3-1270 v2 Ivy Bridge)
 * Espelho exato da MC 08 v2 / MC 06 v4 e de AgentCore.OcrPipeline (Lean 4):
 *   - Mini-Diffusion (15 passadas):      2.769 bytes int8 (2,70 KB)
 *   - Clifford-OCR No-FFN (D=32, 2 blk): 34.767 bytes int8 (33,95 KB)
 *   - Total de pesos int8 (36 tensores): 37.536 bytes (36,66 KB) — cabe na L2 (256 KB)
 *   - Ativação hardcoded:                leaky_relu_s3 (alpha = 1/8 = 0.125)
 *   - Interação de Clifford:             clifford_interact_f32 (AVX1 fundido em registradores)
 *   - Zero malloc no hot loop (OcrWorkspace estático fixo)
 */

#define OCR_MAGIC_0 'O'
#define OCR_MAGIC_1 'C'
#define OCR_MAGIC_2 'R'
#define OCR_MAGIC_3 'M'
#define OCR_MODEL_VERSION 3U

#define OCR_IMG_SZ      24U
#define OCR_DIFF_STEPS  15U
#define OCR_N_BASE      73U  /* 70 originais + '(', ')', '/' */
#define OCR_N_DIAC       6U
#define OCR_N_TENSORS   36U
#define OCR_CLF_D       32U

/* Contagens exatas de pesos int8 (provadas em OcrPipeline.lean) */
#define OCR_DEN_W1_N (3U * 3U * 2U * 16U)     /*   288 */
#define OCR_DEN_B1_N (16U)                    /*    16 */
#define OCR_DEN_W2_N (3U * 3U * 16U * 16U)    /* 2.304 */
#define OCR_DEN_B2_N (16U)                    /*    16 */
#define OCR_DEN_W3_N (3U * 3U * 16U * 1U)     /*   144 */
#define OCR_DEN_B3_N (1U)                     /*     1 */
#define OCR_MINI_DIFF_BYTES (OCR_DEN_W1_N + OCR_DEN_B1_N + OCR_DEN_W2_N + OCR_DEN_B2_N + OCR_DEN_W3_N + OCR_DEN_B3_N)

#define OCR_STEM_W1_N (3U * 3U * 1U * 16U)    /*   144 */
#define OCR_STEM_B1_N (16U)                   /*    16 */
#define OCR_STEM_W2_N (3U * 3U * 16U * 32U)   /* 4.608 */
#define OCR_STEM_B2_N (32U)                   /*    32 */

#define OCR_BLK_WDET_N  (32U * 32U)           /* 1.024 */
#define OCR_BLK_BDET_N  (32U)                 /*    32 */
#define OCR_BLK_DW_N    (3U * 3U * 32U)       /*   288 */
#define OCR_BLK_DB_N    (32U)                 /*    32 */
#define OCR_BLK_WPROJ_N (192U * 32U)          /* 6.144 */
#define OCR_BLK_BPROJ_N (32U)                 /*    32 */
#define OCR_BLK_WGATE_N (64U * 32U)           /* 2.048 */
#define OCR_BLK_BGATE_N (32U)                 /*    32 */
#define OCR_BLK_GAMMA_N (32U)                 /*    32 */
#define OCR_CLIFFORD_BLK_BYTES (OCR_BLK_WDET_N + OCR_BLK_BDET_N + 2U * (OCR_BLK_DW_N + OCR_BLK_DB_N) + \
                                OCR_BLK_WPROJ_N + OCR_BLK_BPROJ_N + OCR_BLK_WGATE_N + OCR_BLK_BGATE_N + OCR_BLK_GAMMA_N)

#define OCR_HEAD_WB_N (128U * OCR_N_BASE)     /* 9.344 */
#define OCR_HEAD_BB_N (OCR_N_BASE)            /*    73 */
#define OCR_HEAD_WD_N (96U * OCR_N_DIAC)      /*   576 */
#define OCR_HEAD_BD_N (OCR_N_DIAC)            /*     6 */

#define OCR_CLIFFORD_OCR_BYTES (OCR_STEM_W1_N + OCR_STEM_B1_N + OCR_STEM_W2_N + OCR_STEM_B2_N + \
                                2U * OCR_CLIFFORD_BLK_BYTES + \
                                OCR_HEAD_WB_N + OCR_HEAD_BB_N + OCR_HEAD_WD_N + OCR_HEAD_BD_N)

#define OCR_TOTAL_WEIGHT_BYTES (OCR_MINI_DIFF_BYTES + OCR_CLIFFORD_OCR_BYTES) /* 37.536 */

#ifdef __cplusplus
#define OCR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define OCR_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

OCR_STATIC_ASSERT(OCR_MINI_DIFF_BYTES    == 2769U,  "Mini-Diffusion deve ter exatamente 2.769 bytes int8");
OCR_STATIC_ASSERT(OCR_CLIFFORD_BLK_BYTES == 9984U,  "Bloco CliffordNet deve ter exatamente 9.984 bytes int8");
OCR_STATIC_ASSERT(OCR_CLIFFORD_OCR_BYTES == 34767U, "Clifford-OCR deve ter exatamente 34.767 bytes int8");
OCR_STATIC_ASSERT(OCR_TOTAL_WEIGHT_BYTES == 37536U, "Total de pesos deve ser 37.536 bytes (36,66 KB)");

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

OCR_STATIC_ASSERT(sizeof(OcrModelHeader) == 64U, "OcrModelHeader deve ter exatamente 64 bytes");

typedef struct {
    int8_t w_det[OCR_BLK_WDET_N];
    int8_t b_det[OCR_BLK_BDET_N];
    int8_t dw1[OCR_BLK_DW_N];
    int8_t db1[OCR_BLK_DB_N];
    int8_t dw2[OCR_BLK_DW_N];
    int8_t db2[OCR_BLK_DB_N];
    int8_t w_proj[OCR_BLK_WPROJ_N];
    int8_t b_proj[OCR_BLK_BPROJ_N];
    int8_t w_gate[OCR_BLK_WGATE_N];
    int8_t b_gate[OCR_BLK_BGATE_N];
    int8_t gamma[OCR_BLK_GAMMA_N];
} OcrCliffordBlock;

OCR_STATIC_ASSERT(sizeof(OcrCliffordBlock) == OCR_CLIFFORD_BLK_BYTES, "OcrCliffordBlock sem padding");

typedef struct {
    float            scales[OCR_N_TENSORS];
    int8_t           den_w1[OCR_DEN_W1_N];
    int8_t           den_b1[OCR_DEN_B1_N];
    int8_t           den_w2[OCR_DEN_W2_N];
    int8_t           den_b2[OCR_DEN_B2_N];
    int8_t           den_w3[OCR_DEN_W3_N];
    int8_t           den_b3[OCR_DEN_B3_N];
    int8_t           stem_w1[OCR_STEM_W1_N];
    int8_t           stem_b1[OCR_STEM_B1_N];
    int8_t           stem_w2[OCR_STEM_W2_N];
    int8_t           stem_b2[OCR_STEM_B2_N];
    OcrCliffordBlock blk1;
    OcrCliffordBlock blk2;
    int8_t           head_wb[OCR_HEAD_WB_N];
    int8_t           head_bb[OCR_HEAD_BB_N];
    int8_t           head_wd[OCR_HEAD_WD_N];
    int8_t           head_bd[OCR_HEAD_BD_N];
} OcrModel;

/* Arena estática de trabalho (zero malloc no hot loop) */
typedef struct {
    float den_u[24 * 24];
    float den_inp[24 * 24 * 2];
    float den_h1[24 * 24 * 16];
    float den_h2[24 * 24 * 16];
    float den_delta[24 * 24];

    float stem_c1[24 * 24 * 16];
    float stem_p1[12 * 12 * 16];
    float stem_c2[12 * 12 * 32];
    float h_cur[6 * 6 * 32];
    float h_ln[6 * 6 * 32];
    float z_det[6 * 6 * 32];
    float dw_tmp[6 * 6 * 32];
    float z_ctx[6 * 6 * 32];

    float feat_b[128];
    float feat_d[96];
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

uint32_t ocr_crc32(const uint8_t *data, size_t len);
int      ocr_model_save_file(const char *path, const OcrModel *m);
int      ocr_model_load_file(const char *path, OcrModel *m);
void     ocr_leaky_relu_s3_f32(float *buf, size_t n);

void ocr_mini_diffusion_run(const OcrModel *m, OcrWorkspace *ws,
                            const float *u0_raw, uint32_t n_steps,
                            float *out_clean);

void ocr_hybrid_predict(const OcrModel *m, OcrWorkspace *ws,
                        const float *img_clean, OcrPrediction *pred);

void ocr_infer_glyph(const OcrModel *m, OcrWorkspace *ws,
                     const float *u0_raw, uint32_t n_steps,
                     OcrPrediction *pred);

void ocr_decode_ptbr(uint8_t base_id, uint8_t diac_id, char out_utf8[8]);

#endif /* OCR_ENGINE_H */
