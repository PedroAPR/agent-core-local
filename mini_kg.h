#ifndef MINI_KG_H
#define MINI_KG_H

#include "core_layout.h"
#include "local_index.h"
#include <stddef.h>
#include <stdint.h>

/*
 * Mini-KG (inspirado em MoKGR — EMNLP 2025):
 *   - Capacidade fixa (1.024 nos + 8.192 arestas = 180.288 B = 176,06 KB < 256 KB L2)
 *   - Zero malloc no hot loop (fronteira fixa na stack <= 24 nos)
 *   - Poda adaptativa Top-K_l = {16, 24, 16, 8} via 3 especialistas (Score, Attention, Semantic)
 *   - Parada antecipada deterministica (gate_binary = 0) provada em AgentCore.MiniKg
 */

#define KG_MAGIC            0x3130474B544E4741ULL /* "AGNTKG01" */
#define KG_VERSION          1U
#define KG_MAX_NODES        1024U
#define KG_MAX_EDGES        8192U
#define KG_MAX_HOPS         4U
#define KG_MAX_FRONTIER     24U
#define KG_LABEL_MAX        28U
#define KG_MARGIN_STOP_Q8   120
#define KG_COLD_TAG_MASK    0x80000000U

typedef enum {
    KG_NODE_DOC     = 1,
    KG_NODE_ENTITY  = 2,
    KG_NODE_CONCEPT = 3
} KgNodeKind;

typedef enum {
    KG_REL_MENTIONS = 1,
    KG_REL_COOCCURS = 2,
    KG_REL_CITES    = 3
} KgRelKind;

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t checksum;
    uint32_t node_count;
    uint32_t edge_count;
    uint32_t reserved[10];
} KgHeader;
_Static_assert(sizeof(KgHeader) == 64U, "KgHeader deve ter exatamente 64 bytes");

typedef struct {
    uint32_t node_id;      /* 1-based */
    uint32_t hash;         /* FNV-1a 32-bit */
    uint32_t doc_id;       /* 1-based no LocalIndex ou 0 */
    uint32_t first_edge;   /* indice em edges[] ou UINT32_MAX */
    uint16_t degree;
    uint8_t  kind;
    uint8_t  reserved;
    char     label[KG_LABEL_MAX];
} KgNode;
_Static_assert(sizeof(KgNode) == 48U, "KgNode deve ter exatamente 48 bytes");

typedef struct {
    uint32_t src;          /* 0-based em nodes[] */
    uint32_t dst;          /* 0-based em nodes[] */
    uint16_t rel_id;
    int16_t  weight_q8;    /* peso Q8 (256 = 1.0) */
    uint32_t next_edge;    /* proxima aresta saindo de src ou UINT32_MAX */
} KgEdge;
_Static_assert(sizeof(KgEdge) == 16U, "KgEdge deve ter exatamente 16 bytes");

typedef struct {
    KgHeader header;
    KgNode   nodes[KG_MAX_NODES];
    KgEdge   edges[KG_MAX_EDGES];
} MiniKg;
_Static_assert(sizeof(MiniKg) == 180288U, "MiniKg deve ter exatamente 180.288 bytes (espelho de MiniKg.lean)");

typedef struct {
    uint32_t hops_used;
    uint32_t early_stopped;
    uint32_t top_count;
    uint32_t top_nodes[3];
    int32_t  top_scores[3];
} KgReasonResult;

MiniKg  *mini_kg_alloc(void);
void     mini_kg_free(MiniKg *kg);
void     mini_kg_init(MiniKg *kg);

uint32_t mini_kg_add_node(MiniKg *kg, const char *label, uint8_t kind, uint32_t doc_id);
int      mini_kg_add_edge(MiniKg *kg, uint32_t src_idx, uint32_t dst_idx,
                          uint16_t rel_id, int16_t weight_q8);

/* Extrai no de documento + entidades salientes do LocalIndex e consolida na ColdZone */
int      mini_kg_ingest_from_index(MiniKg *kg, const LocalIndex *idx,
                                   AgentArena *arena, uint32_t doc_id);

/* Raciocinio multi-hop estilo MoKGR (poda Top-K_l + 3 especialistas + parada antecipada) */
int      mini_kg_reason(const MiniKg *kg, const char *query,
                        KgReasonResult *res, char *out_buf, size_t out_cap);

/* Caminho minimo exato via Dijkstra (zero malloc, custo = 65536/weight_q8 + 1 > 0) */
int      mini_kg_shortest_path(const MiniKg *kg, const char *src_q, const char *dst_q,
                               char *out_buf, size_t out_cap);

int      mini_kg_save(MiniKg *kg, const char *path);
int      mini_kg_load(MiniKg *kg, const char *path);

#endif /* MINI_KG_H */
