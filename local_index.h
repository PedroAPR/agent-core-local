#ifndef LOCAL_INDEX_H
#define LOCAL_INDEX_H

#include <stddef.h>
#include <stdint.h>

#define INDEX_MAGIC         0x31584449544E4741ULL /* "AGNTIDX1" */
#define INDEX_VERSION       1U
#define INDEX_MAX_DOCS      256U
#define INDEX_MAX_TERMS     4096U
#define INDEX_MAX_POSTINGS  16384U
#define INDEX_PATH_MAX      192U
#define INDEX_TERM_MAX      32U
#define INDEX_MAX_FILE_READ 65536U

typedef struct {
    uint32_t doc_id;       /* 1-based */
    uint32_t content_hash; /* FNV-1a 32-bit para deduplicacao */
    uint32_t token_count;  /* comprimento do documento em tokens */
    uint32_t reserved;
    char     path[INDEX_PATH_MAX];
} IndexDoc;

typedef struct {
    uint32_t term_hash; /* FNV-1a 32-bit do token normalizado */
    uint32_t df;        /* document frequency */
    uint32_t first_post;
    uint32_t post_count;
    char     term[INDEX_TERM_MAX];
} IndexTerm;

typedef struct {
    uint32_t doc_idx;   /* 0-based em docs[] */
    uint32_t tf;        /* term frequency no documento */
    uint32_t next_post; /* indice da proxima posting deste termo ou UINT32_MAX */
} IndexPosting;

typedef struct {
    uint64_t     magic;
    uint32_t     version;
    uint32_t     checksum;
    uint32_t     doc_count;
    uint32_t     term_count;
    uint32_t     posting_count;
    uint64_t     total_tokens;
    IndexDoc     docs[INDEX_MAX_DOCS];
    IndexTerm    terms[INDEX_MAX_TERMS];
    IndexPosting postings[INDEX_MAX_POSTINGS];
} LocalIndex;

LocalIndex *local_index_alloc(void);
void        local_index_free(LocalIndex *idx);
void        local_index_init(LocalIndex *idx);

/*
 * Ingere um arquivo local de texto/markdown (ate INDEX_MAX_FILE_READ bytes),
 * deduplicando por hash FNV-1a do conteudo.
 * Retorna doc_id (1-based) em sucesso, ou 0 em erro (arquivo inexistente/vazio/cheio).
 * Se out_dedup != NULL, define 1 quando o conteudo ja estava indexado.
 */
uint32_t local_index_ingest_file(LocalIndex *idx, const char *path, int *out_dedup);

/*
 * Executa busca BM25 (k1=1.5, b=0.75) e escreve resumo compacto (top-3) em out_buf.
 * Retorna numero de resultados encontrados (>= 0).
 */
int local_index_search_bm25(const LocalIndex *idx, const char *query,
                            char *out_buf, size_t out_cap);

/*
 * /ask Grounded (zero alucinacao): seleciona o melhor documento via BM25, extrai a linha
 * de maior evidencia com citacao obrigatoria [arquivo:linha] e retorna os nomes dos top-2 docs.
 */
int local_index_ask_grounded(const LocalIndex *idx, const char *query,
                             char *out_buf, size_t out_cap,
                             char *top1_doc, size_t top1_cap,
                             char *top2_doc, size_t top2_cap);

int local_index_save(LocalIndex *idx, const char *path);
int local_index_load(LocalIndex *idx, const char *path);

#endif /* LOCAL_INDEX_H */
