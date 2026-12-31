#define _POSIX_C_SOURCE 200809L
#include "mini_kg.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void write_tmp(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    fputs(text, fp);
    fclose(fp);
}

int main(void) {
    AgentArena *arena = agent_arena_alloc();
    LocalIndex *idx   = local_index_alloc();
    MiniKg     *kg    = mini_kg_alloc();
    assert(arena && idx && kg);

    agent_init(arena);
    local_index_init(idx);
    mini_kg_init(kg);

    /* 1. Cria 3 documentos com entidades-ponte (multi-hop entre artigos) */
    const char *p1 = "/tmp/kg_clifford.md";
    const char *p2 = "/tmp/kg_lejepa.md";
    const char *p3 = "/tmp/kg_mokgr.md";
    write_tmp(p1, "CliffordNet produto geometrico bivetor avx1 isotropico noffn");
    write_tmp(p2, "LeJEPA sigreg gaussiana isotropico epps pulley embeddings");
    write_tmp(p3, "MoKGR grafo poda especialistas early stopping embeddings");

    int dedup = 0;
    uint32_t d1 = local_index_ingest_file(idx, p1, &dedup); assert(d1 == 1U && dedup == 0);
    uint32_t d2 = local_index_ingest_file(idx, p2, &dedup); assert(d2 == 2U && dedup == 0);
    uint32_t d3 = local_index_ingest_file(idx, p3, &dedup); assert(d3 == 3U && dedup == 0);

    assert(mini_kg_ingest_from_index(kg, idx, arena, d1) > 0);
    assert(mini_kg_ingest_from_index(kg, idx, arena, d2) > 0);
    assert(mini_kg_ingest_from_index(kg, idx, arena, d3) > 0);

    /* Confirma consolidacao na ColdZone com mascara KG_COLD_TAG_MASK */
    assert(arena->header.cold_used == 3U);
    assert((arena->cold.entries[0].tag & KG_COLD_TAG_MASK) == KG_COLD_TAG_MASK);

    /* 2. Raciocinio multi-hop estilo MoKGR:
     *    "cliffordnet" (em d1) -> "isotropico" -> d2 (LeJEPA) -> "embeddings" -> d3 (MoKGR)! */
    KgReasonResult res;
    char summary[256];
    int hits = mini_kg_reason(kg, "cliffordnet bivetor", &res, summary, sizeof(summary));
    assert(hits >= 2);
    assert(res.hops_used >= 1U && res.hops_used <= KG_MAX_HOPS);
    assert(res.early_stopped == 1U);
    assert(strstr(summary, "kg_clifford.md") != NULL);
    assert(strstr(summary, "kg_lejepa.md") != NULL);
    printf("[Mini-KG multi-hop] %s\n", summary);

    /* 3. Persistencia atomica .kg + deteccao de corrupcao CRC32 */
    const char *kg_path = "/tmp/test_mini.kg";
    assert(mini_kg_save(kg, kg_path) == 0);
    MiniKg *kg2 = mini_kg_alloc();
    assert(kg2 != NULL);
    assert(mini_kg_load(kg2, kg_path) == 0);
    assert(kg2->header.node_count == kg->header.node_count);
    assert(kg2->header.edge_count == kg->header.edge_count);

    /* Corrompe 1 byte no .kg e confirma rejeicao CRC32 */
    FILE *fp = fopen(kg_path, "r+b");
    assert(fp != NULL);
    fseek(fp, 128, SEEK_SET);
    int ch = fgetc(fp);
    fseek(fp, 128, SEEK_SET);
    fputc(ch ^ 0x01, fp);
    fclose(fp);
    assert(mini_kg_load(kg2, kg_path) == -5);

    remove(p1); remove(p2); remove(p3); remove(kg_path);
    mini_kg_free(kg2);
    mini_kg_free(kg);
    local_index_free(idx);
    agent_arena_free(arena);

    printf("OK test_mini_kg: sizeof(MiniKg)=%zu B (%.2f KB < 256 KB L2) | "
           "MoKGR Top-K + early-stop + ColdZone + CRC32 validados!\n",
           sizeof(MiniKg), (double)sizeof(MiniKg) / 1024.0);
    return 0;
}
