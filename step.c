#include "core_layout.h"
#include <string.h>

static inline int32_t clamp16(int32_t x) {
    if (x >  32767) return  32767;
    if (x < -32767) return -32767;
    return x;
}

static inline int32_t event_stimulus(EventMsg ev, uint32_t i) {
    int32_t mag = (int32_t)(ev.payload_ref & 1023U);
    return ((((uint32_t)ev.kind + i) & 1U) == 0U) ? mag : -mag;
}

static uint32_t state_energy(const int16_t *ws) {
    uint32_t sum = 0U;
    for (uint32_t i = 0; i < STATE_DIM; ++i) {
        int32_t v = (int32_t)ws[i];
        sum += (uint32_t)(v < 0 ? -v : v);
    }
    return sum;
}

static int cold_append(AgentArena *arena, uint64_t tick, uint32_t tag, int32_t weight) {
    if (arena->header.cold_used >= COLD_ENTRY_CAP) {
        return 0;
    }
    uint64_t idx = arena->header.cold_used;
    arena->cold.entries[idx].tick   = tick;
    arena->cold.entries[idx].tag    = tag;
    arena->cold.entries[idx].weight = weight;
    arena->header.cold_used = idx + 1ULL;
    return 1;
}

static int payload_ref_valid(uint32_t payload_ref) {
    return (payload_ref >= 1U && payload_ref <= PAYLOAD_SLOTS);
}

void agent_init(AgentArena *arena) {
    memset(arena, 0, sizeof(*arena));
    arena->header.magic          = AGENT_MAGIC;
    arena->header.schema_version = AGENT_SCHEMA_VERSION;
    arena->header.hot_offset     = (uint64_t)offsetof(AgentArena, hot);
    arena->header.hot_size       = (uint64_t)sizeof(HotZone);
    arena->header.cold_offset    = (uint64_t)offsetof(AgentArena, cold);
}

uint32_t payload_put(HotZone *hot, const void *data, uint16_t len) {
    if (hot == NULL || (data == NULL && len > 0U) || len > PAYLOAD_MAX_DATA) {
        return PAYLOAD_REF_NONE;
    }
    uint32_t slot = hot->payload_head & (PAYLOAD_SLOTS - 1U);
    PayloadSlot *dst = &hot->payload_pool[slot];
    memset(dst, 0, sizeof(*dst));
    dst->len = len;
    if (len > 0U) {
        memcpy(dst->data, data, len);
    }
    hot->payload_head = (slot + 1U) & (PAYLOAD_SLOTS - 1U);
    return slot + 1U; /* 1-based: 0 reservado para PAYLOAD_REF_NONE */
}

const PayloadSlot *payload_get(const HotZone *hot, uint32_t payload_ref) {
    if (hot == NULL || !payload_ref_valid(payload_ref)) {
        return NULL;
    }
    return &hot->payload_pool[payload_ref - 1U];
}

void step_working(const int16_t *cur, int16_t *next, EventMsg ev) {
    for (uint32_t i = 0; i < STATE_DIM; ++i) {
        uint32_t j = (i + 1U) & (STATE_DIM - 1U);
        int32_t self    = (int32_t)cur[i];
        int32_t neigh   = (int32_t)cur[j];
        int32_t stim    = event_stimulus(ev, i);
        int32_t decayed = (self * 7) / 8;
        int32_t gated   = (self * neigh) / 32768;
        next[i] = (int16_t)clamp16(decayed + gated + stim);
    }
}

ActionMsg route_event(AgentArena *arena, EventMsg ev, uint64_t next_tick) {
    ActionMsg act = { ACT_NOOP, SVC_ORCHESTRATOR, PAYLOAD_REF_NONE, 0U, 0U };

    switch ((EventKind)ev.kind) {
        case EV_TG_CMD_STATUS:
            act.kind        = ACT_TG_REPLY;
            act.target_svc  = SVC_TELEGRAM;
            act.payload_ref = PAYLOAD_REF_NONE;
            act.aux         = (uint32_t)arena->header.cold_used;
            act.reserved    = (uint32_t)next_tick;
            break;

        case EV_TG_CMD_INGEST:
        case EV_INGEST_FILE_FOUND:
            if (payload_ref_valid(ev.payload_ref)) {
                act.kind        = ACT_INGEST_ENQUEUE;
                act.target_svc  = SVC_INGEST;
                act.payload_ref = ev.payload_ref;
            } else {
                act.kind        = ACT_ALERT;
                act.target_svc  = SVC_TELEGRAM;
                act.payload_ref = PAYLOAD_REF_NONE;
                act.aux         = (uint32_t)ev.kind;
            }
            break;

        case EV_TG_CMD_SEARCH:
            if (payload_ref_valid(ev.payload_ref)) {
                act.kind        = ACT_SEARCH_ENQUEUE;
                act.target_svc  = SVC_SEARCH;
                act.payload_ref = ev.payload_ref;
            } else {
                act.kind        = ACT_ALERT;
                act.target_svc  = SVC_TELEGRAM;
                act.payload_ref = PAYLOAD_REF_NONE;
                act.aux         = (uint32_t)ev.kind;
            }
            break;

        case EV_INGEST_DONE:
            if (ev.payload_ref != PAYLOAD_REF_NONE &&
                cold_append(arena, next_tick, (uint32_t)ev.kind, (int32_t)ev.payload_ref)) {
                act.kind        = ACT_CONSOLIDATE;
                act.target_svc  = SVC_ORCHESTRATOR;
                act.payload_ref = ev.payload_ref; /* doc_id */
                act.aux         = (uint32_t)arena->header.cold_used;
            } else {
                act.kind        = ACT_ALERT;
                act.target_svc  = SVC_TELEGRAM;
                act.payload_ref = ev.payload_ref;
                act.aux         = (uint32_t)ev.kind;
            }
            break;

        case EV_SEARCH_DONE:
            act.kind        = ACT_TG_REPLY;
            act.target_svc  = SVC_TELEGRAM;
            act.payload_ref = ev.payload_ref;
            break;

        case EV_GENERIC:
        default:
            break;
    }

    return act;
}

ActionMsg step_agent(AgentArena *arena, int16_t *scratch_ws, EventMsg ev) {
    uint64_t new_tick = arena->header.tick + 1ULL;

    step_working(arena->hot.working_state, scratch_ws, ev);
    memcpy(arena->hot.working_state, scratch_ws, sizeof(arena->hot.working_state));

    uint32_t head = arena->hot.ring_head;
    arena->hot.events[head] = ev;
    arena->hot.ring_head = (head + 1U) & (EVENT_RING_CAP - 1U);
    if (arena->hot.ring_count < EVENT_RING_CAP) {
        arena->hot.ring_count++;
    }

    ActionMsg act = route_event(arena, ev, new_tick);

    if (act.kind == ACT_NOOP) {
        uint32_t energy = state_energy(arena->hot.working_state);
        act.aux = energy;
        if (energy >= ALERT_THRESH) {
            act.kind       = ACT_ALERT;
            act.target_svc = SVC_TELEGRAM;
        } else if (energy >= CONSOLIDATE_THRESH) {
            if (cold_append(arena, new_tick, (uint32_t)ev.kind, (int32_t)energy)) {
                act.kind       = ACT_CONSOLIDATE;
                act.target_svc = SVC_ORCHESTRATOR;
            } else {
                act.kind       = ACT_ALERT;
                act.target_svc = SVC_TELEGRAM;
            }
        }
    }

    arena->header.tick = new_tick;
    return act;
}
