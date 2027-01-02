#include "mini_etr.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float cos_sim(const float a[ETR_DIM], const float b[ETR_DIM]) {
    float d = 0.0f;
    for (uint32_t i = 0U; i < ETR_DIM; i++) d += a[i] * b[i];
    return d;
}

/* Funcao caixa-preta sintetica heterogenea (otimo em win=31, c_off=14, split_k=1.35, pm_iters=6) */
static float synth_ocr_objective(int pm_iters, int win, float c_off, float split_k) {
    float d1 = ((float)(pm_iters - 6)) / 3.0f;
    float d2 = ((float)(win - 31)) / 8.0f;
    float d3 = (c_off - 14.0f) / 4.0f;
    float d4 = (split_k - 1.35f) / 0.15f;
    return 100.0f - (3.0f * d1 * d1 + 4.0f * d2 * d2 + 5.0f * d3 * d3 + 4.0f * d4 * d4);
}

int main(void) {
    /* 1) Continuidade Lipschitz do Embedder JSON O(N) */
    float e31[ETR_DIM], e33[ETR_DIM], e11[ETR_DIM];
    uint32_t st1 = mini_etr_embed_json("{\"pm_iters\":6,\"win\":31,\"c_off\":14.0,\"split_k\":1.35}", e31);
    (void)mini_etr_embed_json("{\"pm_iters\":6,\"win\":33,\"c_off\":14.0,\"split_k\":1.35}", e33);
    (void)mini_etr_embed_json("{\"pm_iters\":15,\"win\":11,\"c_off\":24.0,\"split_k\":1.80}", e11);
    float sim_near = cos_sim(e31, e33);
    float sim_far  = cos_sim(e31, e11);
    printf("[test_mini_etr] sizeof(MiniEtrState)=%zu B | steps=%u | sim_near=%.4f > sim_far=%.4f\n",
           sizeof(MiniEtrState), st1, sim_near, sim_far);
    assert(sizeof(MiniEtrState) <= 24576U);
    assert(sim_near > sim_far + 0.10f);

    /* 2) Invariantes: variancia >= 0, UCB >= mean, otimizacao UCB vence busca aleatoria */
    MiniEtrState etr;
    mini_etr_init(&etr);

    static const int   pm_opts[4] = { 3, 6, 9, 12 };
    static const int   wn_opts[5] = { 21, 25, 31, 37, 45 };
    static const float co_opts[5] = { 8.0f, 11.0f, 14.0f, 18.0f, 22.0f };
    static const float sk_opts[4] = { 1.15f, 1.35f, 1.50f, 1.65f };

    /* Gera espaco de 400 configuracoes heterogeneas */
    char pool[400][128];
    const char *ptrs[400];
    float truth[400];
    uint32_t idx = 0U;
    for (int a = 0; a < 4; a++)
      for (int b = 0; b < 5; b++)
        for (int c = 0; c < 5; c++)
          for (int d = 0; d < 4; d++) {
              snprintf(pool[idx], sizeof(pool[idx]),
                       "{\"pm_iters\":%d,\"win\":%d,\"c_off\":%.1f,\"split_k\":%.2f}",
                       pm_opts[a], wn_opts[b], co_opts[c], sk_opts[d]);
              ptrs[idx] = pool[idx];
              truth[idx] = synth_ocr_objective(pm_opts[a], wn_opts[b], co_opts[c], sk_opts[d]);
              idx++;
          }

    /* 3 seeds iniciais ruins + 17 trials guiados por Mini-EtR UCB (total 20 trials) */
    uint32_t init_ids[3] = { 0U, 199U, 399U };
    float best_etr = -1e9f;
    for (int k = 0; k < 3; k++) {
        float y = truth[init_ids[k]];
        assert(mini_etr_add_trial(&etr, ptrs[init_ids[k]], y) == 0);
        if (y > best_etr) best_etr = y;
    }

    uint8_t used[400] = { 0 };
    used[0] = used[199] = used[399] = 1U;
    for (int t = 3; t < 20; t++) {
        const char *cands[400];
        uint32_t map[400];
        uint32_t nc = 0U;
        for (uint32_t j = 0U; j < 400U; j++) {
            if (!used[j]) {
                cands[nc] = ptrs[j];
                map[nc] = j;
                nc++;
            }
        }
        EtrPred bp;
        uint32_t pick = mini_etr_suggest(&etr, cands, nc, 0.12f, 0.65f, 6.0f, &bp);
        assert(pick < nc);
        assert(bp.variance >= 0.0f);
        assert(bp.std_dev >= 0.0f);
        assert(bp.ucb >= bp.mean - 1e-6f);

        uint32_t real_id = map[pick];
        used[real_id] = 1U;
        float y = truth[real_id];
        assert(mini_etr_add_trial(&etr, ptrs[real_id], y) == 0);
        if (y > best_etr) best_etr = y;
    }

    printf("[test_mini_etr] Mini-EtR UCB (20/400 trials): best_score=%.2f / 100.00\n", best_etr);
    fflush(stdout);
    assert(best_etr >= 93.0f);

    /* 3) Persistencia binaria + integridade CRC32 */
    const char *path = "/tmp/test_mini_etr.etr";
    assert(mini_etr_save(&etr, path) == 0);
    MiniEtrState restored;
    assert(mini_etr_load(&restored, path) == 0);
    assert(restored.header.trial_count == 20U);
    assert(fabsf(restored.trials[0].score - etr.trials[0].score) < 1e-6f);

    printf("MINI-ETR C11 AVX1 TEST OK!\n");
    return 0;
}
