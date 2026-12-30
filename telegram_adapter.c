#include "telegram_adapter.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

static const char *skip_ws(const char *s) {
    while (*s != '\0' && isspace((unsigned char)*s)) {
        ++s;
    }
    return s;
}

static size_t trimmed_len(const char *s) {
    size_t len = strlen(s);
    while (len > 0U && isspace((unsigned char)s[len - 1U])) {
        --len;
    }
    return len;
}

/*
 * Compara o prefixo do comando aceitando opcionalmente "@BotName" logo apos
 * (formato padrao de grupos no Telegram, ex: "/status@MeuBot").
 */
static int match_cmd(const char *s, const char *cmd, const char **rest_out) {
    size_t clen = strlen(cmd);
    if (strncmp(s, cmd, clen) != 0) {
        return 0;
    }
    const char *p = s + clen;
    if (*p == '@') {
        while (*p != '\0' && !isspace((unsigned char)*p)) {
            ++p;
        }
    }
    if (*p != '\0' && !isspace((unsigned char)*p)) {
        return 0;
    }
    if (rest_out != NULL) {
        *rest_out = skip_ws(p);
    }
    return 1;
}

int tg_parse_command(AgentArena *arena, uint64_t timestamp,
                     const char *text, EventMsg *out_ev) {
    if (arena == NULL || text == NULL || out_ev == NULL) {
        return -1;
    }

    const char *p = skip_ws(text);
    if (*p == '\0') {
        return -1;
    }

    const char *arg = NULL;
    memset(out_ev, 0, sizeof(*out_ev));
    out_ev->timestamp = timestamp;

    if (match_cmd(p, "/status", &arg)) {
        out_ev->kind        = EV_TG_CMD_STATUS;
        out_ev->payload_ref = PAYLOAD_REF_NONE;
        return 0;
    }

    if (match_cmd(p, "/ingest", &arg)) {
        out_ev->kind = EV_TG_CMD_INGEST;
        size_t alen = trimmed_len(arg);
        if (alen > 0U && alen <= PAYLOAD_MAX_DATA) {
            out_ev->payload_ref = payload_put(&arena->hot, arg, (uint16_t)alen);
        } else {
            out_ev->payload_ref = PAYLOAD_REF_NONE;
        }
        return 0;
    }

    if (match_cmd(p, "/search", &arg)) {
        out_ev->kind = EV_TG_CMD_SEARCH;
        size_t alen = trimmed_len(arg);
        if (alen > 0U && alen <= PAYLOAD_MAX_DATA) {
            out_ev->payload_ref = payload_put(&arena->hot, arg, (uint16_t)alen);
        } else {
            out_ev->payload_ref = PAYLOAD_REF_NONE;
        }
        return 0;
    }

    return -1;
}

int tg_format_action(const AgentArena *arena, ActionMsg act,
                     char *buf, size_t buf_cap) {
    if (arena == NULL || buf == NULL || buf_cap == 0U) {
        return -1;
    }

    const PayloadSlot *slot = payload_get(&arena->hot, act.payload_ref);
    int n = 0;

    switch ((ActionKind)act.kind) {
        case ACT_TG_REPLY:
            if (act.payload_ref == PAYLOAD_REF_NONE) {
                n = snprintf(buf, buf_cap,
                             "Status: tick=%u | cold_used=%u/%u | ring=%u/%u",
                             act.reserved,
                             act.aux,
                             COLD_ENTRY_CAP,
                             arena->hot.ring_count,
                             EVENT_RING_CAP);
            } else if (slot != NULL) {
                n = snprintf(buf, buf_cap, "Resposta [slot %u]: %.*s",
                             act.payload_ref, (int)slot->len, (const char *)slot->data);
            } else {
                n = snprintf(buf, buf_cap, "Resposta [ref %u]", act.payload_ref);
            }
            break;

        case ACT_INGEST_ENQUEUE:
            if (slot != NULL) {
                n = snprintf(buf, buf_cap, "Ingest enfileirado [slot %u]: %.*s",
                             act.payload_ref, (int)slot->len, (const char *)slot->data);
            } else {
                n = snprintf(buf, buf_cap, "Ingest enfileirado [ref %u]", act.payload_ref);
            }
            break;

        case ACT_SEARCH_ENQUEUE:
            if (slot != NULL) {
                n = snprintf(buf, buf_cap, "Busca enfileirada [slot %u]: %.*s",
                             act.payload_ref, (int)slot->len, (const char *)slot->data);
            } else {
                n = snprintf(buf, buf_cap, "Busca enfileirada [ref %u]", act.payload_ref);
            }
            break;

        case ACT_CONSOLIDATE:
            n = snprintf(buf, buf_cap, "Consolidado na ColdZone (ref=%u, total=%u)",
                         act.payload_ref, act.aux);
            break;

        case ACT_ALERT:
            n = snprintf(buf, buf_cap,
                         "Alerta do nucleo (ev/aux=0x%X, ref=%u): argumento invalido ou limite atingido.",
                         act.aux, act.payload_ref);
            break;

        case ACT_NOOP:
        default:
            n = snprintf(buf, buf_cap, "OK (noop, tick=%llu)",
                         (unsigned long long)arena->header.tick);
            break;
    }

    if (n < 0) return -1;
    return ((size_t)n >= buf_cap) ? (int)(buf_cap - 1U) : n;
}
