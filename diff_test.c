#include "core_layout.h"
#include <stdio.h>
#include <stdlib.h>

static uint32_t hash_working_state(const int16_t *ws) {
    uint32_t h = 2166136261U; /* FNV-1a 32-bit */
    for (uint32_t i = 0; i < STATE_DIM; ++i) {
        uint16_t u = (uint16_t)ws[i];
        h ^= (uint32_t)(u & 0xFFU);
        h *= 16777619U;
        h ^= (uint32_t)((u >> 8) & 0xFFU);
        h *= 16777619U;
    }
    return h;
}

static uint32_t compute_energy(const int16_t *ws) {
    uint32_t sum = 0U;
    for (uint32_t i = 0; i < STATE_DIM; ++i) {
        int32_t v = (int32_t)ws[i];
        sum += (uint32_t)(v < 0 ? -v : v);
    }
    return sum;
}

int main(void) {
    AgentArena *arena = agent_arena_alloc();
    _Alignas(32) int16_t scratch[STATE_DIM];
    if (arena == NULL) return 1;

    agent_init(arena);

    const EventMsg events[] = {
        { 1000ULL, EV_TG_CMD_STATUS,     0U,   0U },
        { 1001ULL, EV_TG_CMD_INGEST,     0U,   1U },
        { 1002ULL, EV_INGEST_DONE,       0U,  42U },
        { 1003ULL, EV_INGEST_DONE,       0U,   0U },
        { 1004ULL, EV_TG_CMD_SEARCH,     0U,   2U },
        { 1005ULL, EV_SEARCH_DONE,       0U,   3U },
        { 1006ULL, EV_INGEST_FILE_FOUND, 0U, 999U },
        { 1007ULL, EV_GENERIC,           0U, 500U },
        { 1008ULL, EV_GENERIC,           0U, 900U },
        { 1009ULL, EV_GENERIC,           0U, 1023U },
        { 1010ULL, EV_GENERIC,           0U, 1023U },
        { 1011ULL, EV_GENERIC,           0U, 1023U },
        { 1012ULL, EV_GENERIC,           0U, 1023U },
        { 1013ULL, EV_GENERIC,           0U, 1023U },
        { 1014ULL, EV_GENERIC,           0U, 1023U },
        { 1015ULL, EV_TG_CMD_STATUS,     0U,   0U }
    };

    const size_t n = sizeof(events) / sizeof(events[0]);
    for (size_t i = 0; i < n; ++i) {
        ActionMsg act = step_agent(arena, scratch, events[i]);
        uint32_t energy = compute_energy(arena->hot.working_state);
        uint32_t ws_hash = hash_working_state(arena->hot.working_state);
        printf("tick=%llu act=%u svc=%u ref=%u aux=%u res=%u cold=%llu head=%u cnt=%u energy=%u hash=%08x\n",
               (unsigned long long)arena->header.tick,
               (unsigned)act.kind,
               (unsigned)act.target_svc,
               (unsigned)act.payload_ref,
               (unsigned)act.aux,
               (unsigned)act.reserved,
               (unsigned long long)arena->header.cold_used,
               (unsigned)arena->hot.ring_head,
               (unsigned)arena->hot.ring_count,
               (unsigned)energy,
               (unsigned)ws_hash);
    }

    agent_arena_free(arena);
    return 0;
}
