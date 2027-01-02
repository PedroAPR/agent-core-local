#include "mini_etr.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t etr_fnv1a(const char *s, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0U; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619U;
    }
    return h;
}

static uint32_t etr_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0U; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1U));
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void mini_etr_init(MiniEtrState *st) {
    if (st == NULL) return;
    memset(st, 0, sizeof(*st));
    st->header.magic   = ETR_MAGIC;
    st->header.version = ETR_VERSION;
}

/*
 * Embedder deterministico em tempo estritamente linear O(N):
 * Percorre a string JSON uma unica vez extraindo pares chave:valor.
 * - Chaves viram direcoes pseudo-ortogonais via FNV-1a em R^32.
 * - Valores numericos sao codificados em escala continua (tanh + features de Fourier)
 *   para preservar continuidade Lipschitz (ex: win=31 perto de win=33, longe de win=11).
 * - Valores categoricos/strings sao codificados por hash do par (chave=valor).
 */
uint32_t mini_etr_embed_json(const char *cfg_json, float out_emb[ETR_DIM]) {
    for (uint32_t d = 0U; d < ETR_DIM; d++) {
        out_emb[d] = 0.0f;
    }
    if (cfg_json == NULL) return 0U;

    size_t n = strlen(cfg_json);
    size_t i = 0U;
    uint32_t steps = 0U;

    while (i < n) {
        /* Avanca ate inicio de uma chave alfanumerica */
        while (i < n && !isalnum((unsigned char)cfg_json[i]) && cfg_json[i] != '_') {
            i++;
            steps++;
        }
        if (i >= n) break;

        size_t k_start = i;
        while (i < n && (isalnum((unsigned char)cfg_json[i]) || cfg_json[i] == '_')) {
            i++;
            steps++;
        }
        size_t k_len = i - k_start;

        /* Avanca ate ':' ou '=' */
        while (i < n && cfg_json[i] != ':' && cfg_json[i] != '=' && cfg_json[i] != ',') {
            i++;
            steps++;
        }
        if (i >= n || cfg_json[i] == ',') {
            if (i < n) { i++; steps++; }
            continue;
        }
        i++; steps++; /* pula ':' ou '=' */

        /* Pula espacos e aspas */
        while (i < n && (isspace((unsigned char)cfg_json[i]) || cfg_json[i] == '"')) {
            i++;
            steps++;
        }
        if (i >= n) break;

        size_t v_start = i;
        while (i < n && cfg_json[i] != ',' && cfg_json[i] != '}' &&
               cfg_json[i] != '"' && !isspace((unsigned char)cfg_json[i])) {
            i++;
            steps++;
        }
        size_t v_len = i - v_start;
        if (k_len == 0U || v_len == 0U) continue;

        uint32_t kh = etr_fnv1a(cfg_json + k_start, k_len);

        /* Tenta interpretar o valor como numero float */
        char vbuf[48];
        size_t cp = (v_len < sizeof(vbuf) - 1U) ? v_len : (sizeof(vbuf) - 1U);
        memcpy(vbuf, cfg_json + v_start, cp);
        vbuf[cp] = '\0';

        char *endp = NULL;
        float num = strtof(vbuf, &endp);
        int is_num = (endp != vbuf && *endp == '\0' && isfinite(num));

        if (is_num) {
            /* Codificacao continua multi-escala (Fourier em log1p + fase linear, sem saturar!) */
            float sgn = (num < 0.0f) ? -1.0f : 1.0f;
            float lv  = log1pf(fabsf(num)) * sgn;
            float f0  = cosf(lv * 1.2f);
            float f1  = sinf(lv * 1.2f);
            float f2  = cosf(lv * 2.8f);
            float f3  = sinf(lv * 2.8f);
            float f4  = cosf(num * 0.06f);
            float f5  = sinf(num * 0.06f);

            uint32_t b0 = kh % ETR_DIM;
            uint32_t b1 = (kh * 2654435761U) % ETR_DIM;
            uint32_t b2 = (kh ^ 0x9E3779B9U) % ETR_DIM;
            uint32_t b3 = ((kh >> 5) ^ 0x85EBCA6BU) % ETR_DIM;
            uint32_t b4 = ((kh >> 11) ^ 0xC2B2AE35U) % ETR_DIM;
            uint32_t b5 = ((kh >> 17) ^ 0x27D4EB2FU) % ETR_DIM;

            out_emb[b0] += f0;
            out_emb[b1] += f1;
            out_emb[b2] += f2;
            out_emb[b3] += f3;
            out_emb[b4] += f4;
            out_emb[b5] += f5;
        } else {
            uint32_t vh = etr_fnv1a(vbuf, cp);
            uint32_t h  = kh ^ (vh * 16777619U);
            uint32_t b0 = h % ETR_DIM;
            uint32_t b1 = (h >> 8) % ETR_DIM;
            out_emb[b0] += ((h & 1U) ? 1.0f : -1.0f);
            out_emb[b1] += ((h & 2U) ? 0.7f : -0.7f);
        }
    }

    /* Normalizacao L2 -> esfera unitaria S^{31} */
    float nrm2 = 0.0f;
    for (uint32_t d = 0U; d < ETR_DIM; d++) {
        nrm2 += out_emb[d] * out_emb[d];
    }
    if (nrm2 > 1e-12f) {
        float inv = 1.0f / sqrtf(nrm2);
        for (uint32_t d = 0U; d < ETR_DIM; d++) {
            out_emb[d] *= inv;
        }
    }
    return steps;
}

int mini_etr_add_trial(MiniEtrState *st, const char *cfg_json, float score) {
    if (st == NULL || cfg_json == NULL || !isfinite(score)) return -1;

    uint32_t slot = st->header.total_seen % ETR_MAX_TRIALS;
    EtrTrial *tr = &st->trials[slot];
    (void)mini_etr_embed_json(cfg_json, tr->emb);
    tr->score = score;
    tr->id    = st->header.total_seen;
    snprintf(tr->cfg, sizeof(tr->cfg), "%.191s", cfg_json);

    st->header.total_seen++;
    if (st->header.trial_count < ETR_MAX_TRIALS) {
        st->header.trial_count++;
    }
    return 0;
}

EtrPred mini_etr_predict(const MiniEtrState *st, const char *cfg_json,
                         float temperature, float beta, float prior_std) {
    EtrPred out = { 0.0f, 0.0f, 0.0f, 0.0f, -1.0f };
    if (beta < 0.0f) beta = 0.0f;
    if (prior_std < 0.0f) prior_std = 0.0f;
    if (temperature < 1e-3f) temperature = 0.25f;

    if (st == NULL || cfg_json == NULL || st->header.trial_count == 0U) {
        out.variance = prior_std * prior_std;
        out.std_dev  = prior_std;
        out.ucb      = beta * prior_std;
        return out;
    }

    float q_emb[ETR_DIM];
    (void)mini_etr_embed_json(cfg_json, q_emb);

    uint32_t T = st->header.trial_count;
    float weights[ETR_MAX_TRIALS];

    float max_sim = -1.0f;
    float max_logit = -1e30f;
    for (uint32_t i = 0U; i < T; i++) {
        float dot = 0.0f;
        for (uint32_t d = 0U; d < ETR_DIM; d++) {
            dot += q_emb[d] * st->trials[i].emb[d];
        }
        if (dot > 1.0f) dot = 1.0f;
        if (dot < -1.0f) dot = -1.0f;
        if (dot > max_sim) max_sim = dot;

        /* Kernel RBF na esfera unitaria: exp(-(1 - cos) / tau) */
        float logit = -(1.0f - dot) / temperature;
        weights[i] = logit;
        if (logit > max_logit) max_logit = logit;
    }

    float sum_w = 0.0f;
    for (uint32_t i = 0U; i < T; i++) {
        float w = expf(weights[i] - max_logit);
        weights[i] = w;
        sum_w += w;
    }

    float inv_sw = 1.0f / (sum_w + 1e-12f);
    float mu = 0.0f;
    for (uint32_t i = 0U; i < T; i++) {
        weights[i] *= inv_sw;
        mu += weights[i] * st->trials[i].score;
    }

    /* Variancia aleatorica (dispersao dos vizinhos) + epistemica (distancia ao ponto mais proximo) */
    float var_aleat = 0.0f;
    for (uint32_t i = 0U; i < T; i++) {
        float diff = st->trials[i].score - mu;
        var_aleat += weights[i] * (diff * diff);
    }
    float dist_min = 1.0f - max_sim;
    if (dist_min < 0.0f) dist_min = 0.0f;
    float var_epist = (prior_std * prior_std) * dist_min;
    float total_var = var_aleat + var_epist;
    if (total_var < 0.0f) total_var = 0.0f;

    float sd = sqrtf(total_var);
    out.mean     = mu;
    out.variance = total_var;
    out.std_dev  = sd;
    out.ucb      = mu + beta * sd;
    out.max_sim  = max_sim;
    return out;
}

uint32_t mini_etr_suggest(const MiniEtrState *st, const char *const *cands, uint32_t n_cands,
                          float temperature, float beta, float prior_std, EtrPred *best_pred_out) {
    if (cands == NULL || n_cands == 0U) return 0U;

    uint32_t best_idx = 0U;
    EtrPred best_p = mini_etr_predict(st, cands[0], temperature, beta, prior_std);

    for (uint32_t i = 1U; i < n_cands; i++) {
        EtrPred p = mini_etr_predict(st, cands[i], temperature, beta, prior_std);
        if (p.ucb > best_p.ucb) {
            best_p = p;
            best_idx = i;
        }
    }
    if (best_pred_out != NULL) {
        *best_pred_out = best_p;
    }
    return best_idx;
}

int mini_etr_save(const MiniEtrState *st, const char *path) {
    if (st == NULL || path == NULL) return -1;
    MiniEtrState copy = *st;
    copy.header.magic    = ETR_MAGIC;
    copy.header.version  = ETR_VERSION;
    copy.header.checksum = 0U;
    copy.header.checksum = etr_crc32((const uint8_t *)&copy, sizeof(copy));

    FILE *f = fopen(path, "wb");
    if (!f) return -2;
    size_t nw = fwrite(&copy, 1U, sizeof(copy), f);
    fclose(f);
    return (nw == sizeof(copy)) ? 0 : -3;
}

int mini_etr_load(MiniEtrState *st, const char *path) {
    if (st == NULL || path == NULL) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -2;
    MiniEtrState tmp;
    size_t nr = fread(&tmp, 1U, sizeof(tmp), f);
    fclose(f);
    if (nr != sizeof(tmp)) return -3;
    if (tmp.header.magic != ETR_MAGIC || tmp.header.version != ETR_VERSION) return -4;
    if (tmp.header.trial_count > ETR_MAX_TRIALS) return -5;

    uint32_t saved_crc = tmp.header.checksum;
    tmp.header.checksum = 0U;
    uint32_t calc_crc = etr_crc32((const uint8_t *)&tmp, sizeof(tmp));
    if (calc_crc != saved_crc) return -6;

    tmp.header.checksum = saved_crc;
    *st = tmp;
    return 0;
}
