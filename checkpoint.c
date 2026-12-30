#define _POSIX_C_SOURCE 200809L
#include "core_layout.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

uint32_t crc32_update(uint32_t crc, const void *data, size_t len) {
    const uint8_t *bytes = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)bytes[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1U);
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

static uint32_t compute_arena_crc(const AgentArena *arena) {
    SnapshotHeader hdr = arena->header;
    hdr.checksum = 0U;
    uint32_t crc = 0U;
    crc = crc32_update(crc, &hdr, sizeof(hdr));
    crc = crc32_update(crc, &arena->hot, sizeof(HotZone));
    if (hdr.cold_used > 0ULL && hdr.cold_used <= COLD_ENTRY_CAP) {
        crc = crc32_update(crc, arena->cold.entries,
                           (size_t)hdr.cold_used * sizeof(ColdEntry));
    }
    return crc;
}

static int fsync_parent_dir(const char *path) {
    const char *slash = strrchr(path, '/');
    char dirbuf[512];
    if (slash == NULL) {
        dirbuf[0] = '.';
        dirbuf[1] = '\0';
    } else if (slash == path) {
        dirbuf[0] = '/';
        dirbuf[1] = '\0';
    } else {
        size_t len = (size_t)(slash - path);
        if (len >= sizeof(dirbuf)) return -1;
        memcpy(dirbuf, path, len);
        dirbuf[len] = '\0';
    }
    int dfd = open(dirbuf, O_RDONLY);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    close(dfd);
    return rc;
}

int checkpoint_save(AgentArena *arena, const char *path) {
    if (arena == NULL || path == NULL) return -1;
    char tmp_path[512];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) return -1;

    arena->header.magic          = AGENT_MAGIC;
    arena->header.schema_version = AGENT_SCHEMA_VERSION;
    arena->header.hot_offset     = (uint64_t)offsetof(AgentArena, hot);
    arena->header.hot_size       = (uint64_t)sizeof(HotZone);
    arena->header.cold_offset    = (uint64_t)offsetof(AgentArena, cold);
    arena->header.checksum       = compute_arena_crc(arena);

    FILE *fp = fopen(tmp_path, "wb");
    if (fp == NULL) return -1;

    int ok = 1;
    size_t cold_count = (size_t)arena->header.cold_used;
    if (cold_count > COLD_ENTRY_CAP) ok = 0;
    if (ok && fwrite(&arena->header, sizeof(SnapshotHeader), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&arena->hot, sizeof(HotZone), 1, fp) != 1) ok = 0;
    if (ok && cold_count > 0 &&
        fwrite(arena->cold.entries, sizeof(ColdEntry), cold_count, fp) != cold_count) ok = 0;
    if (ok && fflush(fp) != 0) ok = 0;
    if (ok && fsync(fileno(fp)) != 0) ok = 0;
    if (fclose(fp) != 0) ok = 0;

    if (!ok) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    (void)fsync_parent_dir(path);
    return 0;
}

int checkpoint_load(AgentArena *arena, const char *path) {
    if (arena == NULL || path == NULL) return -1;
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) return -1;

    SnapshotHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        fclose(fp);
        return -1;
    }
    if (hdr.magic != AGENT_MAGIC ||
        hdr.schema_version != AGENT_SCHEMA_VERSION ||
        hdr.hot_offset != (uint64_t)offsetof(AgentArena, hot) ||
        hdr.hot_size != (uint64_t)sizeof(HotZone) ||
        hdr.cold_offset != (uint64_t)offsetof(AgentArena, cold) ||
        hdr.cold_used > (uint64_t)COLD_ENTRY_CAP) {
        fclose(fp);
        return -1;
    }

    AgentArena *tmp = agent_arena_alloc();
    if (tmp == NULL) {
        fclose(fp);
        return -1;
    }
    tmp->header = hdr;
    size_t cold_count = (size_t)hdr.cold_used;
    int ok = 1;
    if (fread(&tmp->hot, sizeof(HotZone), 1, fp) != 1) ok = 0;
    if (ok && cold_count > 0 &&
        fread(tmp->cold.entries, sizeof(ColdEntry), cold_count, fp) != cold_count) ok = 0;
    fclose(fp);
    if (!ok) {
        agent_arena_free(tmp);
        return -1;
    }

    uint32_t expected_crc = compute_arena_crc(tmp);
    if (tmp->hot.ring_head >= EVENT_RING_CAP ||
        tmp->hot.ring_count > EVENT_RING_CAP ||
        tmp->hot.payload_head >= PAYLOAD_SLOTS ||
        hdr.checksum != expected_crc) {
        agent_arena_free(tmp);
        return -1;
    }

    memcpy(arena, tmp, sizeof(AgentArena));
    agent_arena_free(tmp);
    return 0;
}
