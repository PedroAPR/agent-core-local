#ifndef CONTRACTS_H
#define CONTRACTS_H

#include <stdint.h>

#define PAYLOAD_SLOTS    64U
#define PAYLOAD_MAX_LEN  256U
#define PAYLOAD_MAX_DATA (PAYLOAD_MAX_LEN - 2U)
#define PAYLOAD_REF_NONE 0U

typedef enum {
    SVC_ORCHESTRATOR = 0,
    SVC_TELEGRAM     = 1,
    SVC_INGEST       = 2,
    SVC_SEARCH       = 3
} ServiceId;

typedef enum {
    EV_GENERIC           = 0x0000,
    EV_TG_CMD_STATUS     = 0x0101,
    EV_TG_CMD_INGEST     = 0x0102,
    EV_TG_CMD_SEARCH     = 0x0103,
    EV_INGEST_FILE_FOUND = 0x0201,
    EV_INGEST_DONE       = 0x0202,
    EV_SEARCH_DONE       = 0x0301
} EventKind;

typedef enum {
    ACT_NOOP           = 0,
    ACT_TG_REPLY       = 1,
    ACT_INGEST_ENQUEUE = 2,
    ACT_SEARCH_ENQUEUE = 3,
    ACT_CONSOLIDATE    = 4,
    ACT_ALERT          = 5
} ActionKind;

typedef struct {
    uint64_t timestamp;
    uint16_t kind;
    uint16_t flags;
    uint32_t payload_ref;
} EventMsg;
_Static_assert(sizeof(EventMsg) == 16, "EventMsg deve ter 16 bytes");

typedef struct {
    uint16_t kind;
    uint16_t target_svc;
    uint32_t payload_ref;
    uint32_t aux;
    uint32_t reserved;
} ActionMsg;
_Static_assert(sizeof(ActionMsg) == 16, "ActionMsg deve ter 16 bytes");

typedef struct {
    uint16_t len;
    uint8_t  data[PAYLOAD_MAX_DATA];
} PayloadSlot;
_Static_assert(sizeof(PayloadSlot) == 256, "PayloadSlot deve ter 256 bytes");

#endif /* CONTRACTS_H */
