#include "core_layout.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *action_name(uint16_t kind) {
    switch ((ActionKind)kind) {
        case ACT_NOOP:           return "ACT_NOOP";
        case ACT_TG_REPLY:       return "ACT_TG_REPLY";
        case ACT_INGEST_ENQUEUE: return "ACT_INGEST_ENQUEUE";
        case ACT_SEARCH_ENQUEUE: return "ACT_SEARCH_ENQUEUE";
        case ACT_CONSOLIDATE:    return "ACT_CONSOLIDATE";
        case ACT_ALERT:          return "ACT_ALERT";
        default:                 return "UNKNOWN";
    }
}

static const char *svc_name(uint16_t svc) {
    switch ((ServiceId)svc) {
        case SVC_ORCHESTRATOR: return "ORCHESTRATOR";
        case SVC_TELEGRAM:     return "TELEGRAM";
        case SVC_INGEST:       return "INGEST";
        case SVC_SEARCH:       return "SEARCH";
        default:               return "UNKNOWN";
    }
}

static void print_step(uint64_t tick, EventMsg ev, ActionMsg act) {
    printf("tick=%llu ev=0x%04X ref=%u -> %s (target=%s, ref=%u, aux=%u, res=%u)\n",
           (unsigned long long)tick, ev.kind, ev.payload_ref,
           action_name(act.kind), svc_name(act.target_svc),
           act.payload_ref, act.aux, act.reserved);
}

int main(void) {
    const char *snap_path = "/tmp/agent_passo1.snap";
    AgentArena *arena = (AgentArena *)calloc(1, sizeof(AgentArena));
    int16_t scratch[STATE_DIM];
    assert(arena != NULL);

    agent_init(arena);
    printf("Arena inicializada: HotZone=%zu B, ColdZone=%zu B, Total=%zu B\n",
           sizeof(HotZone), sizeof(ColdZone), sizeof(AgentArena));

    /* 1. EV_TG_CMD_STATUS */
    EventMsg ev1 = { 1000ULL, EV_TG_CMD_STATUS, 0U, PAYLOAD_REF_NONE };
    ActionMsg a1 = step_agent(arena, scratch, ev1);
    print_step(arena->header.tick, ev1, a1);
    assert(a1.kind == ACT_TG_REPLY && a1.target_svc == SVC_TELEGRAM && a1.payload_ref == 0U);
    assert(a1.reserved == 1U && a1.aux == 0U);

    /* 2. EV_TG_CMD_INGEST com payload valido */
    const char *doc_path = "/Hub_IA/00_Caixa_de_Entrada/artigo.pdf";
    uint32_t ref_ingest = payload_put(&arena->hot, doc_path, (uint16_t)strlen(doc_path));
    assert(ref_ingest == 1U);
    EventMsg ev2 = { 1001ULL, EV_TG_CMD_INGEST, 0U, ref_ingest };
    ActionMsg a2 = step_agent(arena, scratch, ev2);
    print_step(arena->header.tick, ev2, a2);
    assert(a2.kind == ACT_INGEST_ENQUEUE && a2.target_svc == SVC_INGEST && a2.payload_ref == ref_ingest);

    /* 3. EV_INGEST_DONE sucesso (doc_id = 42) -> consolida na ColdZone */
    EventMsg ev3 = { 1002ULL, EV_INGEST_DONE, 0U, 42U };
    ActionMsg a3 = step_agent(arena, scratch, ev3);
    print_step(arena->header.tick, ev3, a3);
    assert(a3.kind == ACT_CONSOLIDATE && a3.target_svc == SVC_ORCHESTRATOR && a3.payload_ref == 42U);
    assert(arena->header.cold_used == 1ULL);
    assert(arena->cold.entries[0].weight == 42);

    /* 4. EV_INGEST_DONE erro (doc_id = 0) -> ACT_ALERT */
    EventMsg ev4 = { 1003ULL, EV_INGEST_DONE, 0U, 0U };
    ActionMsg a4 = step_agent(arena, scratch, ev4);
    print_step(arena->header.tick, ev4, a4);
    assert(a4.kind == ACT_ALERT && a4.target_svc == SVC_TELEGRAM);
    assert(arena->header.cold_used == 1ULL);

    /* 5. EV_TG_CMD_SEARCH + EV_SEARCH_DONE */
    const char *query = "roofline GTX 760";
    uint32_t ref_q = payload_put(&arena->hot, query, (uint16_t)strlen(query));
    assert(ref_q == 2U);
    EventMsg ev5 = { 1004ULL, EV_TG_CMD_SEARCH, 0U, ref_q };
    ActionMsg a5 = step_agent(arena, scratch, ev5);
    print_step(arena->header.tick, ev5, a5);
    assert(a5.kind == ACT_SEARCH_ENQUEUE && a5.target_svc == SVC_SEARCH && a5.payload_ref == ref_q);

    const char *summary = "12 FLOPs/byte na GK104";
    uint32_t ref_s = payload_put(&arena->hot, summary, (uint16_t)strlen(summary));
    EventMsg ev6 = { 1005ULL, EV_SEARCH_DONE, 0U, ref_s };
    ActionMsg a6 = step_agent(arena, scratch, ev6);
    print_step(arena->header.tick, ev6, a6);
    assert(a6.kind == ACT_TG_REPLY && a6.target_svc == SVC_TELEGRAM && a6.payload_ref == ref_s);

    /* 6. EV_INGEST_FILE_FOUND com payload invalido -> ACT_ALERT */
    EventMsg ev7 = { 1006ULL, EV_INGEST_FILE_FOUND, 0U, 999U };
    ActionMsg a7 = step_agent(arena, scratch, ev7);
    print_step(arena->header.tick, ev7, a7);
    assert(a7.kind == ACT_ALERT && a7.target_svc == SVC_TELEGRAM);

    /* 7. Save e Restore atomico com verificacao de payload_pool preservado */
    assert(checkpoint_save(arena, snap_path) == 0);
    uint32_t saved_crc = arena->header.checksum;
    printf("Snapshot salvo em %s (tick=%llu, cold_used=%llu, crc=0x%08X)\n",
           snap_path,
           (unsigned long long)arena->header.tick,
           (unsigned long long)arena->header.cold_used,
           saved_crc);

    AgentArena *restored = (AgentArena *)calloc(1, sizeof(AgentArena));
    assert(restored != NULL);
    assert(checkpoint_load(restored, snap_path) == 0);
    assert(restored->header.tick == 7ULL);
    assert(restored->header.cold_used == 1ULL);
    const PayloadSlot *s1 = payload_get(&restored->hot, ref_ingest);
    const PayloadSlot *s3 = payload_get(&restored->hot, ref_s);
    assert(s1 != NULL && s1->len == strlen(doc_path) && memcmp(s1->data, doc_path, s1->len) == 0);
    assert(s3 != NULL && s3->len == strlen(summary) && memcmp(s3->data, summary, s3->len) == 0);
    printf("Restore validado: payload_pool e ColdZone identicos apos reload.\n");

    /* 8. Teste de corrupcao (1 byte invertido no payload/hot) */
    FILE *fp = fopen(snap_path, "r+b");
    assert(fp != NULL);
    assert(fseek(fp, 200L, SEEK_SET) == 0);
    int c = fgetc(fp);
    assert(c != EOF);
    assert(fseek(fp, 200L, SEEK_SET) == 0);
    assert(fputc(c ^ 0xFF, fp) != EOF);
    fclose(fp);

    assert(checkpoint_load(restored, snap_path) == -1);
    printf("Corrupcao detectada e rejeitada com seguranca pelo CRC32.\n");

    free(arena);
    free(restored);
    printf("TODOS OS TESTES DO PASSO 1 PASSARAM!\n");
    return 0;
}
