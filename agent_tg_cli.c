#define _POSIX_C_SOURCE 200809L
#include "local_index.h"
#include "mini_kg.h"
#include "telegram_adapter.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

int main(int argc, char **argv) {
    const char *snap_path = (argc >= 2) ? argv[1] : "agent_state.snap";
    char idx_path[512];
    char kg_path[512];
    snprintf(idx_path, sizeof(idx_path), "%s.idx", snap_path);
    snprintf(kg_path,  sizeof(kg_path),  "%s.kg",  snap_path);

    AgentArena *arena = agent_arena_alloc();
    LocalIndex *index = local_index_alloc();
    MiniKg     *kg    = mini_kg_alloc();
    if (arena == NULL || index == NULL || kg == NULL) {
        fprintf(stderr, "erro: falha ao alocar AgentArena, LocalIndex ou MiniKg\n");
        agent_arena_free(arena);
        local_index_free(index);
        mini_kg_free(kg);
        return 1;
    }

    if (checkpoint_load(arena, snap_path) != 0) {
        agent_init(arena);
        fprintf(stderr, "[agent_tg_cli] nova arena inicializada (%s)\n", snap_path);
    } else {
        fprintf(stderr, "[agent_tg_cli] snapshot restaurado: tick=%llu cold_used=%llu\n",
                (unsigned long long)arena->header.tick,
                (unsigned long long)arena->header.cold_used);
    }

    if (local_index_load(index, idx_path) != 0) {
        local_index_init(index);
    } else {
        fprintf(stderr, "[agent_tg_cli] indice BM25 restaurado: docs=%u termos=%u\n",
                index->doc_count, index->term_count);
    }

    if (mini_kg_load(kg, kg_path) != 0) {
        mini_kg_init(kg);
    } else {
        fprintf(stderr, "[agent_tg_cli] Mini-KG restaurado: nos=%u arestas=%u\n",
                kg->header.node_count, kg->header.edge_count);
    }

    _Alignas(32) int16_t scratch[STATE_DIM];
    char line[512];
    char reply[512];
    char arg_buf[PAYLOAD_MAX_DATA + 1U];
    char summary[PAYLOAD_MAX_DATA + 1U];

    while (fgets(line, sizeof(line), stdin) != NULL) {
        if (strncmp(line, "/path ", 6U) == 0) {
            char src_q[64], dst_q[64];
            if (sscanf(line + 6, "%63s %63s", src_q, dst_q) == 2) {
                (void)mini_kg_shortest_path(kg, src_q, dst_q, reply, sizeof(reply));
                printf("%s\n", reply);
            } else {
                printf("Uso: /path <origem> <destino>\n");
            }
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "/ask ", 5U) == 0) {
            char qbuf[256], doc1[64], doc2[64], bridge[256];
            snprintf(qbuf, sizeof(qbuf), "%.255s", line + 5);
            size_t ql = strlen(qbuf);
            while (ql > 0U && (qbuf[ql - 1U] == '\n' || qbuf[ql - 1U] == '\r')) qbuf[--ql] = '\0';
            doc1[0] = '\0'; doc2[0] = '\0';
            int ok = local_index_ask_grounded(index, qbuf, reply, sizeof(reply),
                                              doc1, sizeof(doc1), doc2, sizeof(doc2));
            printf("%s\n", reply);
            if (ok > 0 && doc1[0] != '\0' && doc2[0] != '\0' && kg->header.node_count > 0U) {
                if (mini_kg_shortest_path(kg, doc1, doc2, bridge, sizeof(bridge)) >= 0) {
                    printf("  Ponte Mini-KG: %s\n", bridge);
                }
            }
            fflush(stdout);
            continue;
        }
        uint64_t ts = now_epoch_ms();
        EventMsg ev;
        if (tg_parse_command(arena, ts, line, &ev) != 0) {
            printf("Comando desconhecido. Use: /status | /ingest <arquivo> | /search <consulta> | /path <A> <B> | /ask <pergunta>\n");
            fflush(stdout);
            continue;
        }

        /* Salto 1: Orquestrador recebe evento do Telegram */
        ActionMsg act = step_agent(arena, scratch, ev);
        int index_dirty = 0;

        /* Despacho SOA de 1 salto para servicos locais (Ingest / Search + Mini-KG) */
        if (act.kind == ACT_INGEST_ENQUEUE && act.target_svc == SVC_INGEST) {
            const PayloadSlot *slot = payload_get(&arena->hot, act.payload_ref);
            uint32_t doc_id = 0U;
            int dedup = 0;
            if (slot != NULL && slot->len > 0U && slot->len <= PAYLOAD_MAX_DATA) {
                memcpy(arg_buf, slot->data, slot->len);
                arg_buf[slot->len] = '\0';
                doc_id = local_index_ingest_file(index, arg_buf, &dedup);
                if (doc_id > 0U && !dedup) {
                    (void)mini_kg_ingest_from_index(kg, index, NULL, doc_id);
                    index_dirty = 1;
                }
            }
            EventMsg done_ev = { ts, EV_INGEST_DONE, (uint16_t)(dedup ? 1U : 0U), doc_id };
            act = step_agent(arena, scratch, done_ev);
        } else if (act.kind == ACT_SEARCH_ENQUEUE && act.target_svc == SVC_SEARCH) {
            const PayloadSlot *slot = payload_get(&arena->hot, act.payload_ref);
            summary[0] = '\0';
            if (slot != NULL && slot->len > 0U && slot->len <= PAYLOAD_MAX_DATA) {
                memcpy(arg_buf, slot->data, slot->len);
                arg_buf[slot->len] = '\0';
                int hits = local_index_search_bm25(index, arg_buf, summary, sizeof(summary));
                if (hits == 0 && kg->header.node_count > 0U) {
                    (void)mini_kg_reason(kg, arg_buf, NULL, summary, sizeof(summary));
                }
            } else {
                snprintf(summary, sizeof(summary), "Consulta vazia.");
            }
            uint32_t res_ref = payload_put(&arena->hot, summary, (uint16_t)strlen(summary));
            EventMsg done_ev = { ts, EV_SEARCH_DONE, 0U, res_ref };
            act = step_agent(arena, scratch, done_ev);
        }

        if (checkpoint_save(arena, snap_path) != 0) {
            fprintf(stderr, "[agent_tg_cli] aviso: falha ao salvar snapshot em %s\n", snap_path);
        }
        if (index_dirty) {
            if (local_index_save(index, idx_path) != 0) {
                fprintf(stderr, "[agent_tg_cli] aviso: falha ao salvar indice em %s\n", idx_path);
            }
            if (mini_kg_save(kg, kg_path) != 0) {
                fprintf(stderr, "[agent_tg_cli] aviso: falha ao salvar Mini-KG em %s\n", kg_path);
            }
        }

        if (tg_format_action(arena, act, reply, sizeof(reply)) < 0) {
            printf("Erro ao formatar resposta do nucleo.\n");
        } else {
            printf("%s\n", reply);
        }
        fflush(stdout);
    }

    agent_arena_free(arena);
    local_index_free(index);
    mini_kg_free(kg);
    return 0;
}
