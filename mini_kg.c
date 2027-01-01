#define _POSIX_C_SOURCE 200809L
#include "mini_kg.h"

#include <ctype.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const uint32_t KG_TOP_K_SCHEDULE[KG_MAX_HOPS] = { 16U, 24U, 16U, 8U };

static uint32_t kg_fnv1a(const char *s) {
    uint32_t h = 2166136261U;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint32_t)(*p);
        h *= 16777619U;
    }
    return h;
}

static void kg_normalize(const char *src, char *dst, size_t cap) {
    size_t n = 0U;
    for (const unsigned char *p = (const unsigned char *)src; *p && n + 1U < cap; ++p) {
        unsigned char c = *p;
        if (isalnum(c) || c == '_' || c == '-' || c == '.') {
            dst[n++] = (char)tolower(c);
        }
    }
    dst[n] = '\0';
}

MiniKg *mini_kg_alloc(void) {
    MiniKg *kg = (MiniKg *)calloc(1U, sizeof(MiniKg));
    if (kg) mini_kg_init(kg);
    return kg;
}

void mini_kg_free(MiniKg *kg) {
    free(kg);
}

void mini_kg_init(MiniKg *kg) {
    if (!kg) return;
    memset(kg, 0, sizeof(*kg));
    kg->header.magic   = KG_MAGIC;
    kg->header.version = KG_VERSION;
}

static uint32_t kg_find_node(const MiniKg *kg, const char *norm_label, uint8_t kind) {
    uint32_t h = kg_fnv1a(norm_label);
    for (uint32_t i = 0U; i < kg->header.node_count; ++i) {
        if (kg->nodes[i].hash == h && kg->nodes[i].kind == kind &&
            strcmp(kg->nodes[i].label, norm_label) == 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

uint32_t mini_kg_add_node(MiniKg *kg, const char *label, uint8_t kind, uint32_t doc_id) {
    if (!kg || !label || !label[0]) return UINT32_MAX;
    char norm[KG_LABEL_MAX];
    kg_normalize(label, norm, sizeof(norm));
    if (!norm[0]) return UINT32_MAX;

    uint32_t existing = kg_find_node(kg, norm, kind);
    if (existing != UINT32_MAX) {
        if (doc_id != 0U && kg->nodes[existing].doc_id == 0U) {
            kg->nodes[existing].doc_id = doc_id;
        }
        return existing;
    }
    if (kg->header.node_count >= KG_MAX_NODES) return UINT32_MAX;

    uint32_t idx = kg->header.node_count++;
    KgNode *n = &kg->nodes[idx];
    memset(n, 0, sizeof(*n));
    n->node_id    = idx + 1U;
    n->hash       = kg_fnv1a(norm);
    n->doc_id     = doc_id;
    n->first_edge = UINT32_MAX;
    n->kind       = kind;
    memcpy(n->label, norm, sizeof(n->label));
    return idx;
}

int mini_kg_add_edge(MiniKg *kg, uint32_t src_idx, uint32_t dst_idx,
                     uint16_t rel_id, int16_t weight_q8) {
    if (!kg || src_idx >= kg->header.node_count || dst_idx >= kg->header.node_count) {
        return -1;
    }
    if (src_idx == dst_idx) return 0;

    /* Evita duplicar aresta (src, dst, rel_id); apenas reforca peso */
    for (uint32_t e = kg->nodes[src_idx].first_edge; e != UINT32_MAX; e = kg->edges[e].next_edge) {
        if (kg->edges[e].dst == dst_idx && kg->edges[e].rel_id == rel_id) {
            int32_t w = (int32_t)kg->edges[e].weight_q8 + (int32_t)weight_q8 / 2;
            if (w > 1024) w = 1024;
            kg->edges[e].weight_q8 = (int16_t)w;
            return 0;
        }
    }
    if (kg->header.edge_count >= KG_MAX_EDGES) return -2;

    uint32_t ei = kg->header.edge_count++;
    KgEdge *ed = &kg->edges[ei];
    ed->src       = src_idx;
    ed->dst       = dst_idx;
    ed->rel_id    = rel_id;
    ed->weight_q8 = weight_q8;
    ed->next_edge = kg->nodes[src_idx].first_edge;
    kg->nodes[src_idx].first_edge = ei;
    if (kg->nodes[src_idx].degree < UINT16_MAX) {
        kg->nodes[src_idx].degree++;
    }
    return 0;
}

static const char *kg_basename(const char *path) {
    const char *s = strrchr(path, '/');
    return s ? (s + 1) : path;
}

static int kg_is_stopword(const char *w) {
    static const char *const STOPWORDS[] = {
        /* EN stopwords (>= 4 chars) */
        "that","this","with","from","have","been","were","will","would","could","should",
        "their","there","these","those","them","they","than","then","into","over","under",
        "also","only","such","more","most","some","many","much","very","well","even","just",
        "both","each","other","another","about","after","before","between","through","during",
        "where","when","while","which","what","whose","whom","does","done","being","using",
        "used","uses","make","made","like","same","well","here","your","ours","into","onto",
        "upon","within","without","across","along","toward","towards","however","therefore",
        "thus","hence","still","since","because","although","though","rather","either","neither",
        "first","second","third","last","next","part","case","work","works","show","shows",
        /* PT-BR stopwords (>= 4 chars) */
        "para","como","mais","menos","pelo","pela","pelos","pelas","esta","este","esto",
        "esse","essa","isso","aqui","onde","quando","como","porque","pois","tambem","muito",
        "muita","todos","todas","tudo","cada","outro","outra","entre","sobre","apos","antes",
        "ainda","agora","entao","assim","pode","podem","foram","sendo","tendo","fazer","feito",
        "pagina","paginas","estado","total","dados","texto","arquivo","saida","teste",
        /* Metadados do proprio Markdown OCR-MD */
        "auditado","parcial","com_texto","sem_ocr","recuperado","conversao","figuras",
        "audit_match","ocr_only","hibrido","native","cuda","bloco",
        NULL
    };
    for (size_t i = 0U; STOPWORDS[i] != NULL; ++i) {
        if (strcmp(w, STOPWORDS[i]) == 0) return 1;
    }
    return 0;
}

int mini_kg_ingest_from_index(MiniKg *kg, const LocalIndex *idx,
                              AgentArena *arena, uint32_t doc_id) {
    if (!kg || !idx || doc_id == 0U || doc_id > idx->doc_count) return -1;
    uint32_t doc_idx = doc_id - 1U;
    const IndexDoc *doc = &idx->docs[doc_idx];

    uint32_t doc_node = mini_kg_add_node(kg, kg_basename(doc->path), KG_NODE_DOC, doc_id);
    if (doc_node == UINT32_MAX) return -2;

    /* Seleciona ate 16 termos tecnicos mais salientes (sem stopwords EN/PT-BR) */
    uint32_t ent_nodes[16];
    uint32_t ent_tf[16];
    uint32_t ent_n = 0U;

    for (uint32_t t = 0U; t < idx->term_count; ++t) {
        const IndexTerm *tm = &idx->terms[t];
        if (strlen(tm->term) < 4U) continue;
        if (kg_is_stopword(tm->term)) continue;
        for (uint32_t p = tm->first_post; p != UINT32_MAX; p = idx->postings[p].next_post) {
            if (idx->postings[p].doc_idx != doc_idx) continue;
            uint32_t tf = idx->postings[p].tf;
            uint32_t pos = ent_n;
            if (ent_n < 16U) {
                ent_n++;
            } else if (tf <= ent_tf[15]) {
                break;
            } else {
                pos = 15U;
            }
            while (pos > 0U && tf > ent_tf[pos - 1U]) {
                ent_nodes[pos] = ent_nodes[pos - 1U];
                ent_tf[pos]    = ent_tf[pos - 1U];
                pos--;
            }
            ent_nodes[pos] = t;
            ent_tf[pos]    = tf;
            break;
        }
    }

    uint32_t added[16];
    uint32_t added_n = 0U;
    for (uint32_t i = 0U; i < ent_n; ++i) {
        const char *term = idx->terms[ent_nodes[i]].term;
        uint32_t en = mini_kg_add_node(kg, term, KG_NODE_ENTITY, 0U);
        if (en == UINT32_MAX) continue;
        int16_t w = (int16_t)(160 + (int)(ent_tf[i] > 4U ? 4U : ent_tf[i]) * 24);
        (void)mini_kg_add_edge(kg, doc_node, en, KG_REL_MENTIONS, w);
        (void)mini_kg_add_edge(kg, en, doc_node, KG_REL_MENTIONS, w);
        added[added_n++] = en;
    }

    /* Arestas de co-ocorrencia entre entidades do mesmo documento */
    for (uint32_t i = 0U; i < added_n; ++i) {
        for (uint32_t j = i + 1U; j < added_n; ++j) {
            (void)mini_kg_add_edge(kg, added[i], added[j], KG_REL_COOCCURS, 128);
            (void)mini_kg_add_edge(kg, added[j], added[i], KG_REL_COOCCURS, 128);
        }
    }

    /* Consolida referencia do no de grafo na ColdZone (Schema v2 preservado) */
    if (arena && arena->header.cold_used < COLD_ENTRY_CAP) {
        ColdEntry *ce = &arena->cold.entries[arena->header.cold_used++];
        ce->tick   = arena->header.tick;
        ce->tag    = KG_COLD_TAG_MASK | kg->nodes[doc_node].node_id;
        ce->weight = (int32_t)added_n;
    }
    return (int)added_n;
}

typedef struct {
    uint32_t node_idx;
    int32_t  score;
} KgCand;

static void insert_top_k(KgCand *arr, uint32_t *count, uint32_t cap,
                         uint32_t node_idx, int32_t score) {
    for (uint32_t i = 0U; i < *count; ++i) {
        if (arr[i].node_idx == node_idx) {
            if (score > arr[i].score) arr[i].score = score;
            while (i > 0U && arr[i].score > arr[i - 1U].score) {
                KgCand tmp = arr[i]; arr[i] = arr[i - 1U]; arr[i - 1U] = tmp;
                i--;
            }
            return;
        }
    }
    uint32_t pos = *count;
    if (*count < cap) {
        (*count)++;
    } else if (score <= arr[cap - 1U].score) {
        return;
    } else {
        pos = cap - 1U;
    }
    arr[pos].node_idx = node_idx;
    arr[pos].score    = score;
    while (pos > 0U && arr[pos].score > arr[pos - 1U].score) {
        KgCand tmp = arr[pos]; arr[pos] = arr[pos - 1U]; arr[pos - 1U] = tmp;
        pos--;
    }
}

int mini_kg_reason(const MiniKg *kg, const char *query,
                   KgReasonResult *res, char *out_buf, size_t out_cap) {
    if (!kg || !query || kg->header.node_count == 0U) {
        if (out_buf && out_cap > 0U) snprintf(out_buf, out_cap, "Mini-KG vazio.");
        return 0;
    }

    /* Tokeniza consulta (ate 8 termos na stack, zero malloc) */
    char q_terms[8][KG_LABEL_MAX];
    uint32_t q_hashes[8];
    uint32_t q_n = 0U;
    const char *p = query;
    while (*p && q_n < 8U) {
        while (*p && !isalnum((unsigned char)*p) && *p != '_' && *p != '-' && *p != '.') p++;
        if (!*p) break;
        size_t len = 0U;
        while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '-' || *p == '.') &&
               len + 1U < KG_LABEL_MAX) {
            q_terms[q_n][len++] = (char)tolower((unsigned char)*p++);
        }
        q_terms[q_n][len] = '\0';
        if (len >= 2U) {
            q_hashes[q_n] = kg_fnv1a(q_terms[q_n]);
            q_n++;
        }
    }
    if (q_n == 0U) {
        if (out_buf && out_cap > 0U) snprintf(out_buf, out_cap, "Consulta vazia.");
        return 0;
    }

    /* Hop 0: nos-semente com casamento lexical/semantico */
    KgCand frontier[KG_MAX_FRONTIER];
    uint32_t f_count = 0U;
    int32_t total_score[KG_MAX_NODES];
    memset(total_score, 0, sizeof(total_score));

    for (uint32_t i = 0U; i < kg->header.node_count; ++i) {
        int32_t sem = 0;
        for (uint32_t q = 0U; q < q_n; ++q) {
            if (kg->nodes[i].hash == q_hashes[q]) {
                sem += 256;
            } else if (strstr(kg->nodes[i].label, q_terms[q]) != NULL) {
                sem += 140;
            }
        }
        if (sem > 0) {
            total_score[i] = sem;
            insert_top_k(frontier, &f_count, KG_TOP_K_SCHEDULE[0], i, sem);
        }
    }

    if (f_count == 0U) {
        if (res) memset(res, 0, sizeof(*res));
        if (out_buf && out_cap > 0U) snprintf(out_buf, out_cap, "Sem caminhos no Mini-KG.");
        return 0;
    }

    /* Loop multi-hop estilo MoKGR (max 4 hops, poda Top-K_l, early stopping g_b(l)) */
    static const int32_t LENGTH_WEIGHT_Q8[KG_MAX_HOPS] = { 256, 200, 140, 96 };
    uint32_t prev_top3[3] = { UINT32_MAX, UINT32_MAX, UINT32_MAX };
    uint32_t hops_used = 0U;
    uint32_t early_stopped = 0U;

    for (uint32_t hop = 0U; hop < KG_MAX_HOPS; ++hop) {
        uint32_t top_k = KG_TOP_K_SCHEDULE[hop];
        KgCand next_f[KG_MAX_FRONTIER];
        uint32_t next_n = 0U;

        for (uint32_t fi = 0U; fi < f_count; ++fi) {
            uint32_t u = frontier[fi].node_idx;
            int32_t u_score = frontier[fi].score;
            for (uint32_t e = kg->nodes[u].first_edge; e != UINT32_MAX; e = kg->edges[e].next_edge) {
                uint32_t v = kg->edges[e].dst;
                /* 3 Especialistas de Poda (MoKGR Sec. 3.3):
                 * 1) Scoring Expert: propagacao ponderada pela profundidade
                 * 2) Attention Expert: forca da aresta / grau
                 * 3) Semantic Expert: afinidade com os termos da consulta */
                int32_t phi_sco = (u_score * (int32_t)kg->edges[e].weight_q8) >> 9;
                int32_t phi_att = (int32_t)kg->edges[e].weight_q8 / (int32_t)(1U + kg->nodes[v].degree / 4U);
                int32_t phi_sem = 0;
                for (uint32_t q = 0U; q < q_n; ++q) {
                    if (kg->nodes[v].hash == q_hashes[q] || strstr(kg->nodes[v].label, q_terms[q]) != NULL) {
                        phi_sem += 96;
                    }
                }
                int32_t comb = ((phi_sco + phi_att + phi_sem) * LENGTH_WEIGHT_Q8[hop]) >> 8;
                if (comb > 0) {
                    total_score[v] += comb;
                    insert_top_k(next_f, &next_n, top_k, v, total_score[v]);
                }
            }
        }

        hops_used = hop + 1U;
        if (next_n == 0U) {
            early_stopped = 1U;
            break;
        }
        memcpy(frontier, next_f, next_n * sizeof(KgCand));
        f_count = next_n;

        /* Gate binario deterministico g_b(l) (espelho de MiniKg.gateBinary):
         * verifica convergencia do Top-3 de documentos ou margem >= KG_MARGIN_STOP_Q8 */
        KgCand top_docs[3];
        uint32_t td_n = 0U;
        for (uint32_t i = 0U; i < kg->header.node_count; ++i) {
            if (kg->nodes[i].kind == KG_NODE_DOC && total_score[i] > 0) {
                insert_top_k(top_docs, &td_n, 3U, i, total_score[i]);
            }
        }
        int converged = (td_n > 0U);
        for (uint32_t k = 0U; k < 3U; ++k) {
            uint32_t cur_id = (k < td_n) ? top_docs[k].node_idx : UINT32_MAX;
            if (cur_id != prev_top3[k]) converged = 0;
            prev_top3[k] = cur_id;
        }
        int32_t margin = (td_n >= 2U) ? (top_docs[0].score - top_docs[1].score) :
                         (td_n == 1U ? top_docs[0].score : 0);
        if (converged || (hop >= 1U && margin >= KG_MARGIN_STOP_Q8)) {
            early_stopped = 1U;
            break;
        }
    }

    /* Ranking final dos Top-3 nos (priorizando documentos, ou entidades se nao houver docs) */
    KgCand best[3];
    uint32_t best_n = 0U;
    for (uint32_t i = 0U; i < kg->header.node_count; ++i) {
        if (kg->nodes[i].kind == KG_NODE_DOC && total_score[i] > 0) {
            insert_top_k(best, &best_n, 3U, i, total_score[i]);
        }
    }
    if (best_n == 0U) {
        for (uint32_t i = 0U; i < kg->header.node_count; ++i) {
            if (total_score[i] > 0) insert_top_k(best, &best_n, 3U, i, total_score[i]);
        }
    }

    if (res) {
        memset(res, 0, sizeof(*res));
        res->hops_used     = hops_used;
        res->early_stopped = early_stopped;
        res->top_count     = best_n;
        for (uint32_t k = 0U; k < best_n; ++k) {
            res->top_nodes[k]  = best[k].node_idx;
            res->top_scores[k] = best[k].score;
        }
    }

    if (out_buf && out_cap > 0U) {
        int off = snprintf(out_buf, out_cap, "KG(%u hop%s%s):",
                           hops_used, hops_used == 1U ? "" : "s",
                           early_stopped ? ",stop" : "");
        for (uint32_t k = 0U; k < best_n && off > 0 && (size_t)off < out_cap; ++k) {
            off += snprintf(out_buf + off, out_cap - (size_t)off, " %s(%d)",
                            kg->nodes[best[k].node_idx].label, best[k].score);
        }
    }
    return (int)best_n;
}

static uint32_t kg_compute_crc(const MiniKg *kg) {
    KgHeader hdr = kg->header;
    hdr.checksum = 0U;
    uint32_t crc = crc32_update(0U, &hdr, sizeof(hdr));
    crc = crc32_update(crc, kg->nodes, sizeof(kg->nodes));
    crc = crc32_update(crc, kg->edges, sizeof(kg->edges));
    return crc;
}

int mini_kg_save(MiniKg *kg, const char *path) {
    if (!kg || !path) return -1;
    char tmp_path[520];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);

    kg->header.checksum = kg_compute_crc(kg);
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -2;

    const uint8_t *buf = (const uint8_t *)kg;
    size_t rem = sizeof(MiniKg);
    while (rem > 0U) {
        ssize_t w = write(fd, buf, rem);
        if (w <= 0) { close(fd); unlink(tmp_path); return -3; }
        buf += w;
        rem -= (size_t)w;
    }
    if (fsync(fd) != 0) { close(fd); unlink(tmp_path); return -4; }
    close(fd);
    if (rename(tmp_path, path) != 0) { unlink(tmp_path); return -5; }
    return 0;
}

int mini_kg_load(MiniKg *kg, const char *path) {
    if (!kg || !path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;

    uint8_t *buf = (uint8_t *)kg;
    size_t rem = sizeof(MiniKg);
    while (rem > 0U) {
        ssize_t r = read(fd, buf, rem);
        if (r <= 0) { close(fd); return -3; }
        buf += r;
        rem -= (size_t)r;
    }
    close(fd);

    if (kg->header.magic != KG_MAGIC || kg->header.version != KG_VERSION ||
        kg->header.node_count > KG_MAX_NODES || kg->header.edge_count > KG_MAX_EDGES) {
        return -4;
    }
    if (kg_compute_crc(kg) != kg->header.checksum) return -5;
    return 0;
}

static void kg_lower_copy(const char *src, char *dst, size_t cap) {
    size_t i = 0U;
    while (src[i] != '\0' && i + 1U < cap) {
        dst[i] = (char)tolower((unsigned char)src[i]);
        i++;
    }
    dst[i] = '\0';
}

static uint32_t kg_find_node_ci(const MiniKg *kg, const char *query) {
    char ql[64], nl[KG_LABEL_MAX];
    kg_lower_copy(query, ql, sizeof(ql));
    if (ql[0] == '\0') return UINT32_MAX;

    uint32_t sub_match = UINT32_MAX;
    for (uint32_t u = 0U; u < kg->header.node_count; ++u) {
        kg_lower_copy(kg->nodes[u].label, nl, sizeof(nl));
        if (strcmp(nl, ql) == 0) return u;
        if (sub_match == UINT32_MAX && strstr(nl, ql) != NULL) {
            sub_match = u;
        }
    }
    return sub_match;
}

static uint32_t kg_dijkstra_edge_cost(int16_t weight_q8, uint16_t dst_degree, uint8_t dst_kind) {
    if (weight_q8 <= 0) return 0U;
    uint32_t base = (65536U / (uint32_t)weight_q8) + 1U;
    /* Penalidade IDF em entidades hub ultra-genericas (ex: 'pronunciamento' deg=287) */
    uint32_t idf_mult = (dst_kind == KG_NODE_ENTITY) ? (1U + ((uint32_t)dst_degree / 16U)) : 1U;
    return base * idf_mult;
}

int mini_kg_shortest_path(const MiniKg *kg, const char *src_q, const char *dst_q,
                          char *out_buf, size_t out_cap) {
    if (!kg || !src_q || !dst_q || !out_buf || out_cap == 0U) return -1;
    uint32_t n = kg->header.node_count;
    if (n == 0U || n > KG_MAX_NODES) {
        snprintf(out_buf, out_cap, "Mini-KG vazio.");
        return -2;
    }

    uint32_t s = kg_find_node_ci(kg, src_q);
    uint32_t t = kg_find_node_ci(kg, dst_q);
    if (s == UINT32_MAX || t == UINT32_MAX) {
        snprintf(out_buf, out_cap, "No nao encontrado no Mini-KG (%s / %s).",
                 (s == UINT32_MAX) ? src_q : "OK", (t == UINT32_MAX) ? dst_q : "OK");
        return -3;
    }
    if (s == t) {
        snprintf(out_buf, out_cap, "Dijkstra [0 saltos, custo=0]: %s", kg->nodes[s].label);
        return 0;
    }

    /* Zero malloc: 9.216 B fixos na stack (provado em AgentCore.MiniKg) */
    uint32_t dist[KG_MAX_NODES];
    uint32_t prev[KG_MAX_NODES];
    uint8_t  vis[KG_MAX_NODES];
    for (uint32_t i = 0U; i < n; ++i) {
        dist[i] = UINT32_MAX;
        prev[i] = UINT32_MAX;
        vis[i]  = 0U;
    }
    dist[s] = 0U;

    for (uint32_t iter = 0U; iter < n; ++iter) {
        uint32_t u = UINT32_MAX;
        uint32_t best_d = UINT32_MAX;
        for (uint32_t i = 0U; i < n; ++i) {
            if (!vis[i] && dist[i] < best_d) {
                best_d = dist[i];
                u = i;
            }
        }
        if (u == UINT32_MAX || u == t) break;
        vis[u] = 1U;

        for (uint32_t e = kg->nodes[u].first_edge;
             e != UINT32_MAX && e < kg->header.edge_count;
             e = kg->edges[e].next_edge) {
            uint32_t v = kg->edges[e].dst;
            if (v >= n || vis[v]) continue;
            uint32_t c = kg_dijkstra_edge_cost(kg->edges[e].weight_q8,
                                               kg->nodes[v].degree, kg->nodes[v].kind);
            if (c == 0U) continue; /* ignora arestas podadas (weight_q8 <= 0) */
            uint32_t nd = dist[u] + c;
            if (nd < dist[v]) {
                dist[v] = nd;
                prev[v] = u;
            }
        }
    }

    if (dist[t] == UINT32_MAX) {
        snprintf(out_buf, out_cap, "Sem caminho no Mini-KG entre '%s' e '%s'.",
                 kg->nodes[s].label, kg->nodes[t].label);
        return -4;
    }

    uint32_t path[KG_MAX_NODES];
    uint32_t plen = 0U;
    for (uint32_t cur = t; cur != UINT32_MAX && plen < KG_MAX_NODES; cur = prev[cur]) {
        path[plen++] = cur;
        if (cur == s) break;
    }

    size_t pos = 0U;
    int w = snprintf(out_buf, out_cap, "Dijkstra [%u saltos, custo=%u]: ",
                     (plen > 0U ? plen - 1U : 0U), dist[t]);
    if (w > 0) pos = ((size_t)w < out_cap) ? (size_t)w : (out_cap - 1U);
    for (uint32_t k = plen; k > 0U; --k) {
        uint32_t u = path[k - 1U];
        w = snprintf(out_buf + pos, out_cap - pos, "%s%s",
                     kg->nodes[u].label, (k > 1U) ? " -> " : "");
        if (w <= 0) break;
        pos += ((size_t)w < (out_cap - pos)) ? (size_t)w : (out_cap - pos - 1U);
    }
    return (int)(plen > 0U ? plen - 1U : 0U);
}
