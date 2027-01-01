/*
 * minikg_gpu_sm30.cu — Bloco B (Estágios 4 + 5 na GPU Kepler sm_30)
 *
 * Difusão Espectral / PageRank Multi-Passada (30 iterações) + Poda & Reforço MoKGR
 * diretamente sobre o binário MiniKg (180.288 B = 176,06 KB) do agent_tg_cli.
 *
 * Garantias:
 *   - 100% compatível com Kepler sm_30 (GTX 760, CUDA 10.2) e Turing sm_75 (Colab T4)
 *   - ZERO intrínsecos sm_35+ (usa apenas float atomicAdd nativo desde sm_20)
 *   - Paridade binária exata com mini_kg.c (carrega e grava .kg com CRC32 válido)
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
#define _Static_assert static_assert
#define _Alignas(x) alignas(x)
#endif
extern "C" {
#include "mini_kg.h"
}
#ifdef __cplusplus
#undef _Static_assert
#undef _Alignas
#endif

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA erro em %s:%d -> %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

/* 1. Calcula grau ponderado de saída por nó */
__global__ void k_minikg_outdeg_sm30(
    const KgEdge * __restrict__ edges,
    uint32_t                    n_edges,
    float        * __restrict__ out_deg)
{
    uint32_t eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= n_edges) return;
    int16_t w = edges[eid].weight_q8;
    if (w <= 0) return;
    uint32_t src = edges[eid].src;
    if (src < KG_MAX_NODES) {
        atomicAdd(&out_deg[src], (float)w * (1.0f / 256.0f));
    }
}

/* 2. Inicializa pr_next com termo de teleporte (1 - d) / N */
__global__ void k_minikg_pr_init_sm30(
    float   * __restrict__ pr_next,
    uint32_t               n_nodes,
    float                  base_val)
{
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n_nodes) pr_next[u] = base_val;
}

/* 3. Uma iteração de Difusão Espectral / PageRank ponderado nas arestas */
__global__ void k_minikg_pagerank_step_sm30(
    const KgEdge * __restrict__ edges,
    uint32_t                    n_edges,
    const float  * __restrict__ pr_cur,
    const float  * __restrict__ out_deg,
    float        * __restrict__ pr_next,
    float                       damping)
{
    uint32_t eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= n_edges) return;
    int16_t wq = edges[eid].weight_q8;
    if (wq <= 0) return;
    uint32_t src = edges[eid].src;
    uint32_t dst = edges[eid].dst;
    if (src >= KG_MAX_NODES || dst >= KG_MAX_NODES) return;
    float deg = out_deg[src];
    if (deg > 1e-6f) {
        float w = (float)wq * (1.0f / 256.0f);
        float flow = damping * pr_cur[src] * (w / deg);
        atomicAdd(&pr_next[dst], flow);
    }
}

/* 4. Reforço de pontes multi-hop + poda de arestas coocorrentes ruidosas */
__global__ void k_minikg_refine_edges_sm30(
    KgEdge      * __restrict__ edges,
    uint32_t                   n_edges,
    const float * __restrict__ pr_norm,   /* [n_nodes], normalizado em [0, 1] */
    int16_t                    prune_thr_q8,
    uint32_t    * __restrict__ d_boosted,
    uint32_t    * __restrict__ d_pruned)
{
    uint32_t eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= n_edges) return;
    int16_t old_w = edges[eid].weight_q8;
    if (old_w <= 0) return;

    uint32_t src = edges[eid].src;
    uint32_t dst = edges[eid].dst;
    float bridge = sqrtf(fmaxf(pr_norm[src], 0.0f) * fmaxf(pr_norm[dst], 0.0f));
    float boost_q8 = 512.0f * bridge;
    float new_wf = 0.70f * (float)old_w + 0.30f * boost_q8;
    int32_t new_wi = (int32_t)(new_wf + 0.5f);
    if (new_wi > 4096) new_wi = 4096;

    /* Poda arestas de coocorrência fracas/ruidosas; preserva arestas estruturais MENTIONS */
    if (edges[eid].rel_id == KG_REL_COOCCURS && new_wi < (int32_t)prune_thr_q8) {
        edges[eid].weight_q8 = 0;
        atomicAdd(d_pruned, 1U);
    } else {
        if (new_wi > (int32_t)old_w) atomicAdd(d_boosted, 1U);
        edges[eid].weight_q8 = (int16_t)(new_wi > 1 ? new_wi : 1);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Uso: %s <caminho.kg> [iters=30] [prune_thr_q8=140] [out.kg]\n", argv[0]);
        return 1;
    }
    const char *in_path  = argv[1];
    int n_iters          = (argc >= 3) ? atoi(argv[2]) : 30;
    int prune_thr        = (argc >= 4) ? atoi(argv[3]) : 140;
    const char *out_path = (argc >= 5) ? argv[4] : in_path;
    if (n_iters < 1) n_iters = 1;
    if (n_iters > 200) n_iters = 200;

    MiniKg *kg = mini_kg_alloc();
    if (!kg || mini_kg_load(kg, in_path) != 0) {
        fprintf(stderr, "Erro ao carregar Mini-KG de %s\n", in_path);
        mini_kg_free(kg);
        return 2;
    }
    uint32_t n_nodes = kg->header.node_count;
    uint32_t n_edges = kg->header.edge_count;
    printf("Mini-KG carregado: %u nos, %u arestas (sizeof=%zu B = 176,06 KB) | CRC32 OK!\n",
           n_nodes, n_edges, sizeof(MiniKg));
    if (n_nodes == 0 || n_edges == 0) {
        printf("Grafo vazio; nada a refinar.\n");
        mini_kg_free(kg);
        return 0;
    }

    KgEdge *d_edges = NULL;
    float  *d_outdeg = NULL, *d_pr0 = NULL, *d_pr1 = NULL;
    uint32_t *d_boosted = NULL, *d_pruned = NULL;
    CUDA_CHECK(cudaMalloc(&d_edges,   n_edges * sizeof(KgEdge)));
    CUDA_CHECK(cudaMalloc(&d_outdeg,  KG_MAX_NODES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pr0,     KG_MAX_NODES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pr1,     KG_MAX_NODES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_boosted, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_pruned,  sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_edges, kg->edges, n_edges * sizeof(KgEdge), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_outdeg,  0, KG_MAX_NODES * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_boosted, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_pruned,  0, sizeof(uint32_t)));

    float *h_pr = (float *)malloc(KG_MAX_NODES * sizeof(float));
    float init_val = 1.0f / (float)n_nodes;
    for (uint32_t u = 0; u < KG_MAX_NODES; ++u) h_pr[u] = (u < n_nodes) ? init_val : 0.0f;
    CUDA_CHECK(cudaMemcpy(d_pr0, h_pr, KG_MAX_NODES * sizeof(float), cudaMemcpyHostToDevice));

    uint32_t blk_e = (n_edges + 127U) / 128U;
    uint32_t blk_n = (n_nodes + 127U) / 128U;
    const float DAMPING = 0.85f;
    const float TELEPORT = (1.0f - DAMPING) / (float)n_nodes;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    k_minikg_outdeg_sm30<<<blk_e, 128>>>(d_edges, n_edges, d_outdeg);
    float *cur = d_pr0, *nxt = d_pr1;
    for (int it = 0; it < n_iters; ++it) {
        k_minikg_pr_init_sm30<<<blk_n, 128>>>(nxt, n_nodes, TELEPORT);
        k_minikg_pagerank_step_sm30<<<blk_e, 128>>>(d_edges, n_edges, cur, d_outdeg, nxt, DAMPING);
        float *tmp = cur; cur = nxt; nxt = tmp;
    }

    /* Normaliza PageRank em [0, 1] e aplica reforço/poda MoKGR nas arestas */
    CUDA_CHECK(cudaMemcpy(h_pr, cur, n_nodes * sizeof(float), cudaMemcpyDeviceToHost));
    float max_pr = 1e-9f;
    for (uint32_t u = 0; u < n_nodes; ++u) if (h_pr[u] > max_pr) max_pr = h_pr[u];
    float *h_pr_norm = (float *)malloc(KG_MAX_NODES * sizeof(float));
    for (uint32_t u = 0; u < KG_MAX_NODES; ++u) h_pr_norm[u] = (u < n_nodes) ? (h_pr[u] / max_pr) : 0.0f;
    CUDA_CHECK(cudaMemcpy(nxt, h_pr_norm, KG_MAX_NODES * sizeof(float), cudaMemcpyHostToDevice));

    /* Se prune_thr <= 0, calcula limiar adaptativo (media - 0.15*std das arestas COOCCURS) */
    if (prune_thr <= 0) {
        double sum_w = 0.0; uint32_t cnt_c = 0;
        for (uint32_t e = 0; e < n_edges; ++e) {
            if (kg->edges[e].rel_id == KG_REL_COOCCURS && kg->edges[e].weight_q8 > 0) {
                float br = sqrtf(fmaxf(h_pr_norm[kg->edges[e].src], 0.0f) * fmaxf(h_pr_norm[kg->edges[e].dst], 0.0f));
                sum_w += 0.70 * (double)kg->edges[e].weight_q8 + 0.30 * (512.0 * (double)br);
                cnt_c++;
            }
        }
        prune_thr = (cnt_c > 0) ? (int)(0.92 * (sum_w / (double)cnt_c)) : 140;
    }

    k_minikg_refine_edges_sm30<<<blk_e, 128>>>(d_edges, n_edges, nxt, (int16_t)prune_thr, d_boosted, d_pruned);

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    uint32_t h_boosted = 0, h_pruned = 0;
    CUDA_CHECK(cudaMemcpy(kg->edges,  d_edges,   n_edges * sizeof(KgEdge), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_boosted, d_boosted, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_pruned,  d_pruned,  sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (mini_kg_save(kg, out_path) != 0) {
        fprintf(stderr, "Erro ao salvar Mini-KG refinado em %s\n", out_path);
        return 3;
    }

    printf("MINIKG_GPU_OK: %d iteracoes PageRank + poda MoKGR em %.3f ms | arestas_reforcadas=%u | arestas_podadas=%u\n",
           n_iters, ms, h_boosted, h_pruned);

    /* Exibe Top-10 nós centrais descobertos pela difusão espectral na GPU */
    printf("Top-10 hubs espectrais (PageRank GPU):\n");
    uint8_t used[KG_MAX_NODES];
    memset(used, 0, sizeof(used));
    int top_k = (n_nodes < 10U) ? (int)n_nodes : 10;
    for (int r = 0; r < top_k; ++r) {
        uint32_t best = 0; float bv = -1.0f;
        for (uint32_t u = 0; u < n_nodes; ++u) {
            if (!used[u] && h_pr[u] > bv) { bv = h_pr[u]; best = u; }
        }
        used[best] = 1;
        printf("  #%2d %-26s (kind=%u, deg=%u, PR=%.4f)\n",
               r + 1, kg->nodes[best].label, kg->nodes[best].kind, kg->nodes[best].degree, bv);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_edges); cudaFree(d_outdeg); cudaFree(d_pr0); cudaFree(d_pr1);
    cudaFree(d_boosted); cudaFree(d_pruned);
    free(h_pr); free(h_pr_norm);
    mini_kg_free(kg);
    return 0;
}
