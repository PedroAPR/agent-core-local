#define _POSIX_C_SOURCE 200809L
#include "local_index.h"
#include "core_layout.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define POSTING_END UINT32_MAX

static uint32_t fnv1a_32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619U;
    }
    return h;
}

static const char *basename_ptr(const char *path) {
    const char *slash = strrchr(path, '/');
    return (slash != NULL && slash[1] != '\0') ? (slash + 1) : path;
}

LocalIndex *local_index_alloc(void) {
    LocalIndex *idx = (LocalIndex *)calloc(1, sizeof(LocalIndex));
    if (idx != NULL) {
        local_index_init(idx);
    }
    return idx;
}

void local_index_free(LocalIndex *idx) {
    free(idx);
}

void local_index_init(LocalIndex *idx) {
    if (idx == NULL) return;
    memset(idx, 0, sizeof(*idx));
    idx->magic   = INDEX_MAGIC;
    idx->version = INDEX_VERSION;
}

static int find_or_add_term(LocalIndex *idx, const char *tok, size_t tlen) {
    uint32_t h = fnv1a_32(tok, tlen);
    for (uint32_t i = 0; i < idx->term_count; ++i) {
        if (idx->terms[i].term_hash == h &&
            strncmp(idx->terms[i].term, tok, INDEX_TERM_MAX) == 0) {
            return (int)i;
        }
    }
    if (idx->term_count >= INDEX_MAX_TERMS) {
        return -1;
    }
    uint32_t tid = idx->term_count++;
    IndexTerm *t = &idx->terms[tid];
    memset(t, 0, sizeof(*t));
    t->term_hash  = h;
    t->df         = 0U;
    t->first_post = POSTING_END;
    t->post_count = 0U;
    size_t cpy = (tlen < INDEX_TERM_MAX - 1U) ? tlen : (INDEX_TERM_MAX - 1U);
    memcpy(t->term, tok, cpy);
    t->term[cpy] = '\0';
    return (int)tid;
}

static int find_term(const LocalIndex *idx, const char *tok, size_t tlen) {
    uint32_t h = fnv1a_32(tok, tlen);
    for (uint32_t i = 0; i < idx->term_count; ++i) {
        if (idx->terms[i].term_hash == h &&
            strncmp(idx->terms[i].term, tok, INDEX_TERM_MAX) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void record_term_occurrence(LocalIndex *idx, uint32_t doc_idx,
                                   const char *tok, size_t tlen) {
    int tid = find_or_add_term(idx, tok, tlen);
    if (tid < 0) return;

    IndexTerm *t = &idx->terms[tid];
    /* Verifica se o documento ja esta no topo da lista de postings deste termo */
    if (t->first_post != POSTING_END && idx->postings[t->first_post].doc_idx == doc_idx) {
        idx->postings[t->first_post].tf++;
        return;
    }

    if (idx->posting_count >= INDEX_MAX_POSTINGS) {
        return;
    }

    uint32_t pid = idx->posting_count++;
    idx->postings[pid].doc_idx   = doc_idx;
    idx->postings[pid].tf        = 1U;
    idx->postings[pid].next_post = t->first_post;
    t->first_post = pid;
    t->post_count++;
    t->df++;
}

static char fold_utf8_ptbr(unsigned char b1, unsigned char b2) {
    if (b1 != 0xC3U) return '\0';
    switch (b2) {
        case 0x80U: case 0x81U: case 0x82U: case 0x83U: case 0x84U: case 0x85U:
        case 0xA0U: case 0xA1U: case 0xA2U: case 0xA3U: case 0xA4U: case 0xA5U:
            return 'a';
        case 0x87U: case 0xA7U:
            return 'c';
        case 0x88U: case 0x89U: case 0x8AU: case 0x8BU:
        case 0xA8U: case 0xA9U: case 0xAAU: case 0xABU:
            return 'e';
        case 0x8CU: case 0x8DU: case 0x8EU: case 0x8FU:
        case 0xACU: case 0xADU: case 0xAEU: case 0xAFU:
            return 'i';
        case 0x91U: case 0xB1U:
            return 'n';
        case 0x92U: case 0x93U: case 0x94U: case 0x95U: case 0x96U:
        case 0xB2U: case 0xB3U: case 0xB4U: case 0xB5U: case 0xB6U:
            return 'o';
        case 0x99U: case 0x9AU: case 0x9BU: case 0x9CU:
        case 0xB9U: case 0xBAU: case 0xBBU: case 0xBCU:
            return 'u';
        default:
            return '\0';
    }
}

static size_t next_norm_char(const uint8_t *buf, size_t len, size_t *pos, char *out_ch) {
    if (*pos >= len) return 0U;
    unsigned char c = buf[*pos];
    if (isalnum(c) || c == '_') {
        *out_ch = (char)tolower(c);
        (*pos)++;
        return 1U;
    }
    if (c == 0xC3U && (*pos + 1U) < len) {
        char f = fold_utf8_ptbr(c, buf[*pos + 1U]);
        if (f != '\0') {
            *out_ch = f;
            *pos += 2U;
            return 1U;
        }
    }
    return 0U;
}

uint32_t local_index_ingest_file(LocalIndex *idx, const char *path, int *out_dedup) {
    if (out_dedup != NULL) *out_dedup = 0;
    if (idx == NULL || path == NULL || path[0] == '\0') return 0U;

    FILE *fp = fopen(path, "rb");
    if (fp == NULL) return 0U;

    static uint8_t buf[INDEX_MAX_FILE_READ + 1U];
    size_t nread = fread(buf, 1U, INDEX_MAX_FILE_READ, fp);
    fclose(fp);
    if (nread == 0U) return 0U;
    buf[nread] = '\0';

    uint32_t content_hash = fnv1a_32(buf, nread);

    /* Deduplicacao por hash de conteudo */
    for (uint32_t i = 0; i < idx->doc_count; ++i) {
        if (idx->docs[i].content_hash == content_hash) {
            if (out_dedup != NULL) *out_dedup = 1;
            return idx->docs[i].doc_id;
        }
    }

    if (idx->doc_count >= INDEX_MAX_DOCS) {
        return 0U;
    }

    uint32_t doc_idx = idx->doc_count++;
    IndexDoc *doc = &idx->docs[doc_idx];
    memset(doc, 0, sizeof(*doc));
    doc->doc_id       = doc_idx + 1U;
    doc->content_hash = content_hash;
    doc->token_count  = 0U;
    snprintf(doc->path, sizeof(doc->path), "%s", path);

    /* Tokenizacao ASCII + folding UTF-8 PT-BR em minusculas (zero malloc) */
    char tok[INDEX_TERM_MAX];
    size_t i = 0U;
    while (i < nread) {
        char ch = '\0';
        size_t tlen = 0U;
        while (i < nread && next_norm_char(buf, nread, &i, &ch)) {
            if (tlen < INDEX_TERM_MAX - 1U) {
                tok[tlen++] = ch;
            }
        }
        if (tlen >= 2U) {
            tok[tlen] = '\0';
            doc->token_count++;
            record_term_occurrence(idx, doc_idx, tok, tlen);
        } else if (tlen == 0U && i < nread) {
            ++i;
        }
    }

    idx->total_tokens += (uint64_t)doc->token_count;
    return doc->doc_id;
}

int local_index_search_bm25(const LocalIndex *idx, const char *query,
                            char *out_buf, size_t out_cap) {
    if (idx == NULL || query == NULL || out_buf == NULL || out_cap == 0U) {
        return 0;
    }
    if (idx->doc_count == 0U) {
        snprintf(out_buf, out_cap, "Indice vazio (0 docs). Use /ingest <arquivo>.");
        return 0;
    }

    double scores[INDEX_MAX_DOCS];
    memset(scores, 0, sizeof(scores));

    const double N = (double)idx->doc_count;
    const double avgdl = (idx->total_tokens > 0ULL)
                             ? ((double)idx->total_tokens / N)
                             : 1.0;
    const double k1 = 1.5;
    const double b  = 0.75;

    char tok[INDEX_TERM_MAX];
    const uint8_t *qbuf = (const uint8_t *)query;
    size_t qlen = strlen(query);
    size_t i = 0U;
    while (i < qlen) {
        char ch = '\0';
        size_t tlen = 0U;
        while (i < qlen && next_norm_char(qbuf, qlen, &i, &ch)) {
            if (tlen < INDEX_TERM_MAX - 1U) {
                tok[tlen++] = ch;
            }
        }
        if (tlen == 0U && i < qlen) {
            ++i;
            continue;
        }
        if (tlen < 2U) continue;
        tok[tlen] = '\0';

        int tid = find_term(idx, tok, tlen);
        if (tid < 0) continue;

        const IndexTerm *t = &idx->terms[tid];
        double df  = (double)t->df;
        double idf = log(((N - df + 0.5) / (df + 0.5)) + 1.0);

        uint32_t pid = t->first_post;
        while (pid != POSTING_END && pid < idx->posting_count) {
            const IndexPosting *p = &idx->postings[pid];
            if (p->doc_idx < idx->doc_count) {
                double tf = (double)p->tf;
                double dl = (double)idx->docs[p->doc_idx].token_count;
                double denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
                if (denom > 0.0) {
                    scores[p->doc_idx] += idf * ((tf * (k1 + 1.0)) / denom);
                }
            }
            pid = p->next_post;
        }
    }

    /* Seleciona top-3 documentos com score > 0 */
    int top_idx[3] = { -1, -1, -1 };
    double top_sc[3] = { 0.0, 0.0, 0.0 };
    int hits = 0;

    for (uint32_t d = 0; d < idx->doc_count; ++d) {
        double s = scores[d];
        if (s <= 0.0) continue;
        hits++;
        for (int k = 0; k < 3; ++k) {
            if (s > top_sc[k]) {
                for (int m = 2; m > k; --m) {
                    top_sc[m]  = top_sc[m - 1];
                    top_idx[m] = top_idx[m - 1];
                }
                top_sc[k]  = s;
                top_idx[k] = (int)d;
                break;
            }
        }
    }

    if (hits == 0) {
        snprintf(out_buf, out_cap, "Sem resultados para '%s' (%u docs).",
                 query, idx->doc_count);
        return 0;
    }

    size_t pos = 0U;
    int w = snprintf(out_buf, out_cap, "%d hit(s):", hits);
    if (w > 0) pos = ((size_t)w < out_cap) ? (size_t)w : (out_cap - 1U);

    for (int k = 0; k < 3 && top_idx[k] >= 0; ++k) {
        const IndexDoc *doc = &idx->docs[top_idx[k]];
        int n = snprintf(out_buf + pos, out_cap - pos, " #%u %s(%.2f)",
                         doc->doc_id, basename_ptr(doc->path), top_sc[k]);
        if (n <= 0) break;
        if (pos + (size_t)n >= out_cap) {
            pos = out_cap - 1U;
            break;
        }
        pos += (size_t)n;
    }

    return hits;
}

static int score_line_evidence(const char *line, const char q_toks[][INDEX_TERM_MAX], int n_q) {
    char tok[INDEX_TERM_MAX];
    const uint8_t *buf = (const uint8_t *)line;
    size_t len = strlen(line);
    size_t i = 0U;
    int score = 0;
    while (i < len) {
        char ch = '\0';
        size_t tlen = 0U;
        while (i < len && next_norm_char(buf, len, &i, &ch)) {
            if (tlen < INDEX_TERM_MAX - 1U) tok[tlen++] = ch;
        }
        if (tlen == 0U && i < len) { ++i; continue; }
        if (tlen < 3U) continue;
        tok[tlen] = '\0';
        for (int q = 0; q < n_q; ++q) {
            if (strcmp(tok, q_toks[q]) == 0) { score += 3; break; }
        }
    }
    return score;
}

int local_index_ask_grounded(const LocalIndex *idx, const char *query,
                             char *out_buf, size_t out_cap,
                             char *top1_doc, size_t top1_cap,
                             char *top2_doc, size_t top2_cap) {
    if (!idx || !query || !out_buf || out_cap == 0U) return 0;
    if (idx->doc_count == 0U) {
        snprintf(out_buf, out_cap, "Sem evidencia (indice vazio, zero alucinacao).");
        return 0;
    }

    double scores[INDEX_MAX_DOCS];
    memset(scores, 0, sizeof(scores));
    const double N = (double)idx->doc_count;
    const double avgdl = (idx->total_tokens > 0ULL) ? ((double)idx->total_tokens / N) : 1.0;

    char q_toks[16][INDEX_TERM_MAX];
    int n_q = 0;
    const uint8_t *qbuf = (const uint8_t *)query;
    size_t qlen = strlen(query), qi = 0U;
    while (qi < qlen) {
        char ch = '\0';
        size_t tlen = 0U;
        char tok[INDEX_TERM_MAX];
        while (qi < qlen && next_norm_char(qbuf, qlen, &qi, &ch)) {
            if (tlen < INDEX_TERM_MAX - 1U) tok[tlen++] = ch;
        }
        if (tlen == 0U && qi < qlen) { ++qi; continue; }
        if (tlen < 2U) continue;
        tok[tlen] = '\0';
        if (n_q < 16 && tlen >= 3U) {
            snprintf(q_toks[n_q], INDEX_TERM_MAX, "%s", tok);
            n_q++;
        }
        int tid = find_term(idx, tok, tlen);
        if (tid < 0) continue;
        const IndexTerm *t = &idx->terms[tid];
        double df = (double)t->df;
        double idf = log(((N - df + 0.5) / (df + 0.5)) + 1.0);
        for (uint32_t pid = t->first_post; pid != POSTING_END && pid < idx->posting_count; pid = idx->postings[pid].next_post) {
            const IndexPosting *p = &idx->postings[pid];
            if (p->doc_idx < idx->doc_count) {
                double tf = (double)p->tf;
                double dl = (double)idx->docs[p->doc_idx].token_count;
                double denom = tf + 1.5 * (0.25 + 0.75 * (dl / avgdl));
                if (denom > 0.0) scores[p->doc_idx] += idf * ((tf * 2.5) / denom);
            }
        }
    }

    int top1 = -1, top2 = -1;
    double s1 = 0.0, s2 = 0.0;
    for (uint32_t d = 0; d < idx->doc_count; ++d) {
        if (scores[d] > s1) { s2 = s1; top2 = top1; s1 = scores[d]; top1 = (int)d; }
        else if (scores[d] > s2) { s2 = scores[d]; top2 = (int)d; }
    }
    if (top1 < 0) {
        snprintf(out_buf, out_cap, "Sem evidencia encontrada para '%s' (zero alucinacao).", query);
        return 0;
    }

    const IndexDoc *d1 = &idx->docs[top1];
    const char *name1 = basename_ptr(d1->path);
    if (top1_doc && top1_cap > 0U) snprintf(top1_doc, top1_cap, "%s", name1);
    if (top2 >= 0 && top2_doc && top2_cap > 0U) snprintf(top2_doc, top2_cap, "%s", basename_ptr(idx->docs[top2].path));

    /* Extrai a melhor linha de evidencia diretamente do arquivo citado (zero malloc) */
    char best_line[220];
    best_line[0] = '\0';
    int best_ln_no = 0, best_sc = -1;
    FILE *fp = fopen(d1->path, "r");
    if (fp != NULL) {
        char lbuf[512];
        int ln_no = 0;
        while (fgets(lbuf, sizeof(lbuf), fp) != NULL) {
            ln_no++;
            size_t ll = strlen(lbuf);
            while (ll > 0U && (lbuf[ll - 1U] == '\n' || lbuf[ll - 1U] == '\r')) lbuf[--ll] = '\0';
            if (ll < 16U || lbuf[0] == '#' || (lbuf[0] == '!' && lbuf[1] == '[')) continue;
            int sc = score_line_evidence(lbuf, q_toks, n_q);
            if (sc > best_sc) {
                best_sc = sc;
                best_ln_no = ln_no;
                snprintf(best_line, sizeof(best_line), "%.210s", lbuf);
            }
        }
        fclose(fp);
    }

    if (best_line[0] != '\0') {
        snprintf(out_buf, out_cap, "ASK [%s:%d | BM25=%.2f]: \"%s\"",
                 name1, best_ln_no, s1, best_line);
    } else {
        snprintf(out_buf, out_cap, "ASK [%s | BM25=%.2f]: documento citado (arquivo local indisponivel neste host).",
                 name1, s1);
    }
    return 1;
}

static uint32_t compute_index_crc(const LocalIndex *idx) {
    /* CRC sobre cabecalho (com checksum=0) + apenas entradas ativas */
    uint32_t crc = 0U;
    uint64_t magic = idx->magic;
    uint32_t meta[5] = {
        idx->version, 0U, idx->doc_count, idx->term_count, idx->posting_count
    };
    uint64_t tot = idx->total_tokens;
    crc = crc32_update(crc, &magic, sizeof(magic));
    crc = crc32_update(crc, meta, sizeof(meta));
    crc = crc32_update(crc, &tot, sizeof(tot));
    if (idx->doc_count > 0U && idx->doc_count <= INDEX_MAX_DOCS) {
        crc = crc32_update(crc, idx->docs, (size_t)idx->doc_count * sizeof(IndexDoc));
    }
    if (idx->term_count > 0U && idx->term_count <= INDEX_MAX_TERMS) {
        crc = crc32_update(crc, idx->terms, (size_t)idx->term_count * sizeof(IndexTerm));
    }
    if (idx->posting_count > 0U && idx->posting_count <= INDEX_MAX_POSTINGS) {
        crc = crc32_update(crc, idx->postings, (size_t)idx->posting_count * sizeof(IndexPosting));
    }
    return crc;
}

int local_index_save(LocalIndex *idx, const char *path) {
    if (idx == NULL || path == NULL) return -1;
    char tmp_path[512];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) return -1;

    idx->magic    = INDEX_MAGIC;
    idx->version  = INDEX_VERSION;
    idx->checksum = compute_index_crc(idx);

    FILE *fp = fopen(tmp_path, "wb");
    if (fp == NULL) return -1;

    int ok = 1;
    if (fwrite(&idx->magic, sizeof(idx->magic), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&idx->version, sizeof(idx->version), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&idx->checksum, sizeof(idx->checksum), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&idx->doc_count, sizeof(idx->doc_count), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&idx->term_count, sizeof(idx->term_count), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&idx->posting_count, sizeof(idx->posting_count), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&idx->total_tokens, sizeof(idx->total_tokens), 1, fp) != 1) ok = 0;

    if (ok && idx->doc_count > 0U &&
        fwrite(idx->docs, sizeof(IndexDoc), idx->doc_count, fp) != idx->doc_count) ok = 0;
    if (ok && idx->term_count > 0U &&
        fwrite(idx->terms, sizeof(IndexTerm), idx->term_count, fp) != idx->term_count) ok = 0;
    if (ok && idx->posting_count > 0U &&
        fwrite(idx->postings, sizeof(IndexPosting), idx->posting_count, fp) != idx->posting_count) ok = 0;

    if (ok && fflush(fp) != 0) ok = 0;
    if (ok && fsync(fileno(fp)) != 0) ok = 0;
    if (fclose(fp) != 0) ok = 0;

    if (!ok || rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

int local_index_load(LocalIndex *idx, const char *path) {
    if (idx == NULL || path == NULL) return -1;
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) return -1;

    LocalIndex *tmp = local_index_alloc();
    if (tmp == NULL) {
        fclose(fp);
        return -1;
    }

    int ok = 1;
    if (fread(&tmp->magic, sizeof(tmp->magic), 1, fp) != 1) ok = 0;
    if (ok && fread(&tmp->version, sizeof(tmp->version), 1, fp) != 1) ok = 0;
    if (ok && fread(&tmp->checksum, sizeof(tmp->checksum), 1, fp) != 1) ok = 0;
    if (ok && fread(&tmp->doc_count, sizeof(tmp->doc_count), 1, fp) != 1) ok = 0;
    if (ok && fread(&tmp->term_count, sizeof(tmp->term_count), 1, fp) != 1) ok = 0;
    if (ok && fread(&tmp->posting_count, sizeof(tmp->posting_count), 1, fp) != 1) ok = 0;
    if (ok && fread(&tmp->total_tokens, sizeof(tmp->total_tokens), 1, fp) != 1) ok = 0;

    if (ok && (tmp->magic != INDEX_MAGIC ||
               tmp->version != INDEX_VERSION ||
               tmp->doc_count > INDEX_MAX_DOCS ||
               tmp->term_count > INDEX_MAX_TERMS ||
               tmp->posting_count > INDEX_MAX_POSTINGS)) {
        ok = 0;
    }

    if (ok && tmp->doc_count > 0U &&
        fread(tmp->docs, sizeof(IndexDoc), tmp->doc_count, fp) != tmp->doc_count) ok = 0;
    if (ok && tmp->term_count > 0U &&
        fread(tmp->terms, sizeof(IndexTerm), tmp->term_count, fp) != tmp->term_count) ok = 0;
    if (ok && tmp->posting_count > 0U &&
        fread(tmp->postings, sizeof(IndexPosting), tmp->posting_count, fp) != tmp->posting_count) ok = 0;
    fclose(fp);

    if (!ok || compute_index_crc(tmp) != tmp->checksum) {
        local_index_free(tmp);
        return -1;
    }

    memcpy(idx, tmp, sizeof(LocalIndex));
    local_index_free(tmp);
    return 0;
}
