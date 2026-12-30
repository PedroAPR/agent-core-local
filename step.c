#include "core_layout.h"
#include <stdlib.h>
#include <string.h>
#if defined(__AVX__) && defined(__SSE4_1__)
#include <immintrin.h>
#endif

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

AgentArena *agent_arena_alloc(void) {
    AgentArena *arena = (AgentArena *)aligned_alloc(64U, sizeof(AgentArena));
    if (arena != NULL) {
        memset(arena, 0, sizeof(AgentArena));
    }
    return arena;
}

void agent_arena_free(AgentArena *arena) {
    free(arena);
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

void step_working_scalar(const int16_t *cur, int16_t *next, EventMsg ev) {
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

#if defined(__AVX__) && defined(__SSE4_1__)
/*
 * Divisao truncada para zero por 2^k em int32 (exata vs C11 '/' e Lean Int.tdiv):
 *   sign = x >> 31;  bias = sign & ((1 << k) - 1);  res = (x + bias) >> k
 */
static inline __m128i step_lane4_avx1(__m128i v_self, __m128i v_neigh,
                                      __m128i v_stim, __m128i v_seven,
                                      __m128i v_bias7, __m128i v_bias32k,
                                      __m128i v_pos_max, __m128i v_neg_max) {
    __m128i prod7   = _mm_mullo_epi32(v_self, v_seven);
    __m128i sign7   = _mm_srai_epi32(prod7, 31);
    __m128i decayed = _mm_srai_epi32(_mm_add_epi32(prod7, _mm_and_si128(sign7, v_bias7)), 3);

    __m128i prodn   = _mm_mullo_epi32(v_self, v_neigh);
    __m128i signn   = _mm_srai_epi32(prodn, 31);
    __m128i gated   = _mm_srai_epi32(_mm_add_epi32(prodn, _mm_and_si128(signn, v_bias32k)), 15);

    __m128i sum     = _mm_add_epi32(_mm_add_epi32(decayed, gated), v_stim);
    return _mm_min_epi32(_mm_max_epi32(sum, v_neg_max), v_pos_max);
}

void step_working(const int16_t *cur, int16_t *next, EventMsg ev) {
    const int32_t mag = (int32_t)(ev.payload_ref & 1023U);
    const int32_t s0  = (((uint32_t)ev.kind & 1U) == 0U) ? mag : -mag;
    const int32_t s1  = -s0;

    const __m128i v_stim    = _mm_setr_epi32(s0, s1, s0, s1);
    const __m128i v_seven   = _mm_set1_epi32(7);
    const __m128i v_bias7   = _mm_set1_epi32(7);
    const __m128i v_bias32k = _mm_set1_epi32(32767);
    const __m128i v_pos_max = _mm_set1_epi32(32767);
    const __m128i v_neg_max = _mm_set1_epi32(-32767);

    /* Processa 8 celulas int16 por iteracao (VEX-encoded SSE4.1, zero AVX2/FMA) */
    for (uint32_t i = 0; i < STATE_DIM - 8U; i += 8U) {
        __m128i s8 = _mm_loadu_si128((const __m128i *)(cur + i));
        __m128i n8 = _mm_loadu_si128((const __m128i *)(cur + i + 1U));

        __m128i s_lo = _mm_cvtepi16_epi32(s8);
        __m128i n_lo = _mm_cvtepi16_epi32(n8);
        __m128i r_lo = step_lane4_avx1(s_lo, n_lo, v_stim, v_seven,
                                       v_bias7, v_bias32k, v_pos_max, v_neg_max);

        __m128i s_hi = _mm_cvtepi16_epi32(_mm_srli_si128(s8, 8));
        __m128i n_hi = _mm_cvtepi16_epi32(_mm_srli_si128(n8, 8));
        __m128i r_hi = step_lane4_avx1(s_hi, n_hi, v_stim, v_seven,
                                       v_bias7, v_bias32k, v_pos_max, v_neg_max);

        __m128i packed = _mm_packs_epi32(r_lo, r_hi);
        _mm_storeu_si128((__m128i *)(next + i), packed);
    }

    /* Ultimas 8 celulas com wraparound cur[STATE_DIM - 1] -> cur[0] */
    for (uint32_t i = STATE_DIM - 8U; i < STATE_DIM; ++i) {
        uint32_t j = (i + 1U) & (STATE_DIM - 1U);
        int32_t self    = (int32_t)cur[i];
        int32_t neigh   = (int32_t)cur[j];
        int32_t stim    = event_stimulus(ev, i);
        int32_t decayed = (self * 7) / 8;
        int32_t gated   = (self * neigh) / 32768;
        next[i] = (int16_t)clamp16(decayed + gated + stim);
    }
}
#else
void step_working(const int16_t *cur, int16_t *next, EventMsg ev) {
    step_working_scalar(cur, next, ev);
}
#endif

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
