#define _POSIX_C_SOURCE 200809L
#include "local_index.h"
#include "core_layout.h"
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static int has_supported_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (dot == NULL) return 0;
    return strcmp(dot, ".txt") == 0 ||
           strcmp(dot, ".md") == 0 ||
           strcmp(dot, ".c") == 0 ||
           strcmp(dot, ".h") == 0 ||
           strcmp(dot, ".lean") == 0;
}

/*
 * Watchdog silencioso:
 *   - Verifica CRC32 e invariantes do snapshot (AgentArena) e do indice BM25.
 *   - Verifica teto de capacidade (>90% ColdZone ou LocalIndex).
 *   - Nao imprime nada quando tudo esta saudavel (a menos que verbose=1).
 *   - Em caso de falha/alerta, imprime diagnostico em stderr e retorna != 0.
 */
static int run_watchdog(const char *snap_path, const char *idx_path, int verbose) {
    AgentArena *arena = agent_arena_alloc();
    LocalIndex *index = local_index_alloc();
    if (arena == NULL || index == NULL) {
        fprintf(stderr, "[watchdog] ERRO: falha de alocacao.\n");
        agent_arena_free(arena);
        local_index_free(index);
        return 2;
    }

    int rc = 0;
    if (checkpoint_load(arena, snap_path) != 0) {
        fprintf(stderr, "[watchdog] ALERTA: snapshot ausente ou CRC32 invalido em %s\n", snap_path);
        rc = 1;
    } else if (arena->header.cold_used >= (COLD_ENTRY_CAP * 9ULL) / 10ULL) {
        fprintf(stderr, "[watchdog] ALERTA: ColdZone acima de 90%% (%llu/%u)\n",
                (unsigned long long)arena->header.cold_used, COLD_ENTRY_CAP);
        rc = 1;
    }

    if (local_index_load(index, idx_path) != 0) {
        fprintf(stderr, "[watchdog] ALERTA: indice BM25 ausente ou CRC32 invalido em %s\n", idx_path);
        rc = 1;
    } else if (index->doc_count >= (INDEX_MAX_DOCS * 9U) / 10U) {
        fprintf(stderr, "[watchdog] ALERTA: LocalIndex acima de 90%% (%u/%u docs)\n",
                index->doc_count, INDEX_MAX_DOCS);
        rc = 1;
    }

    if (rc == 0 && verbose) {
        printf("[watchdog] OK: tick=%llu cold=%llu/%u docs=%u/%u termos=%u crc=0x%08X\n",
               (unsigned long long)arena->header.tick,
               (unsigned long long)arena->header.cold_used,
               COLD_ENTRY_CAP,
               index->doc_count,
               INDEX_MAX_DOCS,
               index->term_count,
               arena->header.checksum);
    }

    agent_arena_free(arena);
    local_index_free(index);
    return rc;
}

/*
 * Varredura da pasta inbox:
 *   Para cada arquivo suportado encontrado, emite EV_INGEST_FILE_FOUND ao nucleo,
 *   recebe ACT_INGEST_ENQUEUE, executa local_index_ingest_file (dedup FNV-1a)
 *   e conclui com EV_INGEST_DONE -> ACT_CONSOLIDATE apenas para arquivos novos.
 */
static int scan_inbox_once(const char *inbox_dir, const char *snap_path,
                           const char *idx_path, int verbose) {
    DIR *dp = opendir(inbox_dir);
    if (dp == NULL) {
        fprintf(stderr, "[watcher] erro: nao foi possivel abrir diretorio %s\n", inbox_dir);
        return -1;
    }

    AgentArena *arena = agent_arena_alloc();
    LocalIndex *index = local_index_alloc();
    if (arena == NULL || index == NULL) {
        closedir(dp);
        agent_arena_free(arena);
        local_index_free(index);
        return -1;
    }

    if (checkpoint_load(arena, snap_path) != 0) {
        agent_init(arena);
    }
    if (local_index_load(index, idx_path) != 0) {
        local_index_init(index);
    }

    _Alignas(32) int16_t scratch[STATE_DIM];
    int ingested_new = 0;
    int skipped_dup  = 0;
    int dirty        = 0;

    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        if (!has_supported_ext(ent->d_name)) continue;

        char full_path[PAYLOAD_MAX_DATA + 1U];
        int n = snprintf(full_path, sizeof(full_path), "%s/%s", inbox_dir, ent->d_name);
        if (n <= 0 || (size_t)n > PAYLOAD_MAX_DATA) continue;

        struct stat st;
        if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            continue;
        }

        /* Verifica rapidamente via dedup se o conteudo ja foi ingerido */
        int dedup = 0;
        uint32_t doc_id = local_index_ingest_file(index, full_path, &dedup);
        if (doc_id == 0U) {
            continue;
        }
        if (dedup) {
            skipped_dup++;
            continue;
        }

        /* Arquivo novo: passa pelo contrato SOA oficial (EV_INGEST_FILE_FOUND -> EV_INGEST_DONE) */
        uint64_t ts = now_epoch_ms();
        uint32_t ref = payload_put(&arena->hot, full_path, (uint16_t)n);
        EventMsg ev_found = { ts, EV_INGEST_FILE_FOUND, 0U, ref };
        ActionMsg a1 = step_agent(arena, scratch, ev_found);

        if (a1.kind == ACT_INGEST_ENQUEUE && a1.target_svc == SVC_INGEST) {
            EventMsg ev_done = { ts, EV_INGEST_DONE, 0U, doc_id };
            ActionMsg a2 = step_agent(arena, scratch, ev_done);
            if (verbose) {
                printf("[watcher] ingerido #%u: %s (act=%u, tick=%llu, cold=%llu)\n",
                       doc_id, ent->d_name, a2.kind,
                       (unsigned long long)arena->header.tick,
                       (unsigned long long)arena->header.cold_used);
            }
            ingested_new++;
            dirty = 1;
        }
    }
    closedir(dp);

    /* Garante persistencia inicial mesmo se a pasta estava vazia na 1a execucao */
    if (dirty || access(snap_path, F_OK) != 0 || access(idx_path, F_OK) != 0) {
        if (checkpoint_save(arena, snap_path) != 0) {
            fprintf(stderr, "[watcher] ERRO ao salvar snapshot em %s\n", snap_path);
        }
        if (local_index_save(index, idx_path) != 0) {
            fprintf(stderr, "[watcher] ERRO ao salvar indice em %s\n", idx_path);
        }
    }

    if (verbose) {
        printf("[watcher] varredura concluida: novos=%d duplicados=%d total_docs=%u\n",
               ingested_new, skipped_dup, index->doc_count);
    }

    agent_arena_free(arena);
    local_index_free(index);
    return ingested_new;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Uso:\n"
            "  %s --once <inbox_dir> <snap_path> [--verbose]\n"
            "  %s --daemon <inbox_dir> <snap_path> <interval_sec> [--verbose]\n"
            "  %s --watchdog <snap_path> [--verbose]\n",
            prog, prog, prog);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }

    int verbose = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verbose") == 0) verbose = 1;
    }

    if (strcmp(argv[1], "--watchdog") == 0 && argc >= 3) {
        const char *snap_path = argv[2];
        char idx_path[512];
        snprintf(idx_path, sizeof(idx_path), "%s.idx", snap_path);
        return run_watchdog(snap_path, idx_path, verbose);
    }

    if (strcmp(argv[1], "--once") == 0 && argc >= 4) {
        const char *inbox_dir = argv[2];
        const char *snap_path = argv[3];
        char idx_path[512];
        snprintf(idx_path, sizeof(idx_path), "%s.idx", snap_path);
        if (scan_inbox_once(inbox_dir, snap_path, idx_path, verbose) < 0) {
            return 1;
        }
        return run_watchdog(snap_path, idx_path, verbose);
    }

    if (strcmp(argv[1], "--daemon") == 0 && argc >= 5) {
        const char *inbox_dir = argv[2];
        const char *snap_path = argv[3];
        int interval = atoi(argv[4]);
        if (interval < 1) interval = 5;
        char idx_path[512];
        snprintf(idx_path, sizeof(idx_path), "%s.idx", snap_path);
        for (;;) {
            (void)scan_inbox_once(inbox_dir, snap_path, idx_path, verbose);
            (void)run_watchdog(snap_path, idx_path, verbose);
            sleep((unsigned int)interval);
        }
    }

    usage(argv[0]);
    return 1;
}
