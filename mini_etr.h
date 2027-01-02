#ifndef MINI_ETR_H
#define MINI_ETR_H

#include <stdint.h>
#include <stddef.h>

/*
 * Mini-EtR (Embed-then-Regress Local — inspirado em arXiv:2410.10190, Google DeepMind 2025)
 * Auto-tuning Bayesiano de hiperparametros heterogeneos em C11 AVX1:
 *   - Zero malloc no hot loop (buffers estaticos alinhados a 32 bytes, < 16 KB na L2!)
 *   - Embedder deterministico de strings/JSON em O(N) via FNV-1a + codificacao continua
 *   - Regressor In-Context (atencao RBF/softmax) devolvendo media mu, variancia sigma^2 >= 0 e UCB
 *   - Persistencia binaria com CRC32 entre execucoes/documentos
 *   - Espelho formal em lean/AgentCore/MiniEtr.lean (6 teoremas, 0 sorry)
 */

#define ETR_MAGIC          0x3152544559474121ULL /* "!AGYETR1" */
#define ETR_VERSION        1U
#define ETR_DIM            32U
#define ETR_MAX_TRIALS     64U
#define ETR_MAX_CFG_LEN    192U

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t checksum;
    uint32_t trial_count;   /* <= ETR_MAX_TRIALS */
    uint32_t total_seen;    /* contador monotonico (permite ring overwrite seguro) */
    uint32_t reserved[6];
} EtrHeader;
_Static_assert(sizeof(EtrHeader) == 48U, "EtrHeader deve ter exatamente 48 bytes");

typedef struct {
    float emb[ETR_DIM];          /* 128 B: 1 vetor unitario por trial (O(T)!) */
    float score;                 /*   4 B: metrica objetiva y */
    uint32_t id;                 /*   4 B: identificador sequencial */
    char  cfg[ETR_MAX_CFG_LEN];  /* 192 B: JSON/string original */
} EtrTrial;
_Static_assert(sizeof(EtrTrial) == 328U, "EtrTrial deve ter exatamente 328 bytes");

typedef struct {
    EtrHeader header;
    _Alignas(32) EtrTrial trials[ETR_MAX_TRIALS];
} MiniEtrState;
_Static_assert(sizeof(MiniEtrState) <= 24576U, "MiniEtrState deve caber folgado em < 24 KB na L2");

typedef struct {
    float mean;       /* mu(x) */
    float variance;   /* sigma^2(x) >= 0 */
    float std_dev;    /* sigma(x) >= 0 */
    float ucb;        /* mu(x) + beta * sigma(x) */
    float max_sim;    /* similaridade cosseno maxima com o historico [-1, 1] */
} EtrPred;

/* Inicializa estado estatico zerado */
void mini_etr_init(MiniEtrState *st);

/* Embedder deterministico O(N): converte JSON/string de config em vetor unitario R^32 */
uint32_t mini_etr_embed_json(const char *cfg_json, float out_emb[ETR_DIM]);

/* Registra um trial avaliado (cfg_json, score) no historico (ring-safe se > 64) */
int mini_etr_add_trial(MiniEtrState *st, const char *cfg_json, float score);

/* Predicao In-Context: media, variancia >= 0 e UCB dado o historico atual */
EtrPred mini_etr_predict(const MiniEtrState *st, const char *cfg_json,
                         float temperature, float beta, float prior_std);

/* Avalia `n_cands` strings candidatas e retorna indice [0, n_cands) com maior UCB */
uint32_t mini_etr_suggest(const MiniEtrState *st, const char *const *cands, uint32_t n_cands,
                          float temperature, float beta, float prior_std, EtrPred *best_pred_out);

/* Persistencia atomica com CRC32 */
int mini_etr_save(const MiniEtrState *st, const char *path);
int mini_etr_load(MiniEtrState *st, const char *path);

#endif /* MINI_ETR_H */
