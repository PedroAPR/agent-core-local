#ifndef CORE_LAYOUT_H
#define CORE_LAYOUT_H

#include "contracts.h"
#include <stddef.h>
#include <stdint.h>

#define AGENT_MAGIC          0x31303030544E4741ULL /* "AGNT0001" */
#define AGENT_SCHEMA_VERSION 2U                    /* v2: EventMsg + payload_pool na HotZone */
#define EVENT_RING_CAP       1024U
#define STATE_DIM            4096U
#define COLD_ENTRY_CAP       65536U

#define CONSOLIDATE_THRESH   (4096U * 4000U)
#define ALERT_THRESH         (4096U * 20000U)

typedef struct {
    uint64_t magic;
    uint32_t schema_version;
    uint32_t flags;
    uint64_t tick;
    uint64_t hot_offset;
    uint64_t hot_size;
    uint64_t cold_offset;
    uint64_t cold_used;
    uint32_t checksum;
    uint32_t reserved;
} SnapshotHeader;
_Static_assert(sizeof(SnapshotHeader) == 64, "SnapshotHeader deve ter 64 bytes");

typedef struct {
    uint32_t ring_head;
    uint32_t ring_count;
    uint32_t payload_head;
    uint32_t reserved;
    EventMsg events[EVENT_RING_CAP];
    _Alignas(32) int16_t     working_state[STATE_DIM];
    _Alignas(32) PayloadSlot payload_pool[PAYLOAD_SLOTS];
} HotZone;

typedef struct {
    uint64_t tick;
    uint32_t tag;
    int32_t  weight;
} ColdEntry;
_Static_assert(sizeof(ColdEntry) == 16, "ColdEntry deve ter 16 bytes");

typedef struct {
    ColdEntry entries[COLD_ENTRY_CAP];
} ColdZone;

typedef struct {
    SnapshotHeader header;
    _Alignas(64) HotZone  hot;
    _Alignas(64) ColdZone cold;
} AgentArena;
_Static_assert(sizeof(AgentArena) % 64 == 0, "AgentArena deve ter tamanho multiplo de 64 bytes");

AgentArena        *agent_arena_alloc(void);
void               agent_arena_free(AgentArena *arena);
void               agent_init(AgentArena *arena);
uint32_t           payload_put(HotZone *hot, const void *data, uint16_t len);
const PayloadSlot *payload_get(const HotZone *hot, uint32_t payload_ref);
void               step_working_scalar(const int16_t *cur, int16_t *next, EventMsg ev);
void               step_working(const int16_t *cur, int16_t *next, EventMsg ev);
ActionMsg          route_event(AgentArena *arena, EventMsg ev, uint64_t next_tick);
ActionMsg          step_agent(AgentArena *arena, int16_t *scratch_ws, EventMsg ev);

uint32_t crc32_update(uint32_t crc, const void *data, size_t len);
int      checkpoint_save(AgentArena *arena, const char *path);
int      checkpoint_load(AgentArena *arena, const char *path);

#endif /* CORE_LAYOUT_H */
