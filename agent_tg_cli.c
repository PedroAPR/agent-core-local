#define _POSIX_C_SOURCE 200809L
#include "telegram_adapter.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

int main(int argc, char **argv) {
    const char *snap_path = (argc >= 2) ? argv[1] : "agent_state.snap";

    AgentArena *arena = agent_arena_alloc();
    if (arena == NULL) {
        fprintf(stderr, "erro: falha ao alocar AgentArena alinhada\n");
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

    _Alignas(32) int16_t scratch[STATE_DIM];
    char line[512];
    char reply[512];

    while (fgets(line, sizeof(line), stdin) != NULL) {
        EventMsg ev;
        if (tg_parse_command(arena, now_epoch_ms(), line, &ev) != 0) {
            printf("Comando desconhecido. Use: /status | /ingest <caminho_ou_url> | /search <consulta>\n");
            fflush(stdout);
            continue;
        }

        ActionMsg act = step_agent(arena, scratch, ev);
        if (checkpoint_save(arena, snap_path) != 0) {
            fprintf(stderr, "[agent_tg_cli] aviso: falha ao salvar snapshot em %s\n", snap_path);
        }

        if (tg_format_action(arena, act, reply, sizeof(reply)) < 0) {
            printf("Erro ao formatar resposta do nucleo.\n");
        } else {
            printf("%s\n", reply);
        }
        fflush(stdout);
    }

    agent_arena_free(arena);
    return 0;
}
