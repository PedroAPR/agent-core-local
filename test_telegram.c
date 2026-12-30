#include "telegram_adapter.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    AgentArena *arena = agent_arena_alloc();
    _Alignas(32) int16_t scratch[STATE_DIM];
    assert(arena != NULL);
    agent_init(arena);

    EventMsg ev;
    ActionMsg act;
    char reply[512];

    /* 1. /status (com @BotName e espacos extras) */
    assert(tg_parse_command(arena, 2000ULL, "  /status@HubIABot  \n", &ev) == 0);
    assert(ev.kind == EV_TG_CMD_STATUS && ev.payload_ref == PAYLOAD_REF_NONE);
    act = step_agent(arena, scratch, ev);
    assert(act.kind == ACT_TG_REPLY && act.target_svc == SVC_TELEGRAM);
    assert(tg_format_action(arena, act, reply, sizeof(reply)) > 0);
    printf("[1] %s\n", reply);
    assert(strstr(reply, "tick=1") != NULL);

    /* 2. /ingest valido */
    assert(tg_parse_command(arena, 2001ULL, "/ingest /Hub_IA/00_Caixa_de_Entrada/paper.pdf\n", &ev) == 0);
    assert(ev.kind == EV_TG_CMD_INGEST && ev.payload_ref == 1U);
    act = step_agent(arena, scratch, ev);
    assert(act.kind == ACT_INGEST_ENQUEUE && act.target_svc == SVC_INGEST);
    assert(tg_format_action(arena, act, reply, sizeof(reply)) > 0);
    printf("[2] %s\n", reply);
    assert(strstr(reply, "paper.pdf") != NULL);

    /* 3. /ingest sem argumento -> nucleo emite ACT_ALERT (provado no Lean 4) */
    assert(tg_parse_command(arena, 2002ULL, "/ingest   \n", &ev) == 0);
    assert(ev.kind == EV_TG_CMD_INGEST && ev.payload_ref == PAYLOAD_REF_NONE);
    act = step_agent(arena, scratch, ev);
    assert(act.kind == ACT_ALERT && act.target_svc == SVC_TELEGRAM);
    assert(tg_format_action(arena, act, reply, sizeof(reply)) > 0);
    printf("[3] %s\n", reply);
    assert(strstr(reply, "Alerta") != NULL);

    /* 4. /search valido */
    assert(tg_parse_command(arena, 2003ULL, "/search roofline GTX 760", &ev) == 0);
    assert(ev.kind == EV_TG_CMD_SEARCH && ev.payload_ref == 2U);
    act = step_agent(arena, scratch, ev);
    assert(act.kind == ACT_SEARCH_ENQUEUE && act.target_svc == SVC_SEARCH);
    assert(tg_format_action(arena, act, reply, sizeof(reply)) > 0);
    printf("[4] %s\n", reply);
    assert(strstr(reply, "roofline GTX 760") != NULL);

    /* 5. Payload maior que PAYLOAD_MAX_DATA (254 B) -> rejeitado sem overflow -> ACT_ALERT */
    char huge[320];
    memset(huge, 'A', sizeof(huge) - 1U);
    memcpy(huge, "/search ", 8U);
    huge[sizeof(huge) - 1U] = '\0';
    assert(tg_parse_command(arena, 2004ULL, huge, &ev) == 0);
    assert(ev.kind == EV_TG_CMD_SEARCH && ev.payload_ref == PAYLOAD_REF_NONE);
    act = step_agent(arena, scratch, ev);
    assert(act.kind == ACT_ALERT && act.target_svc == SVC_TELEGRAM);
    printf("[5] Oversized payload rejeitado com seguranca -> ACT_ALERT\n");

    /* 6. Comando desconhecido -> retorna -1 sem tocar no nucleo */
    assert(tg_parse_command(arena, 2005ULL, "/desconhecido foo", &ev) == -1);
    assert(tg_parse_command(arena, 2006ULL, "   \n", &ev) == -1);
    assert(arena->header.tick == 5ULL);
    printf("[6] Comandos desconhecidos/vazios ignorados (tick preservado=%llu)\n",
           (unsigned long long)arena->header.tick);

    agent_arena_free(arena);
    printf("TODOS OS TESTES DO ADAPTADOR TELEGRAM PASSARAM!\n");
    return 0;
}
