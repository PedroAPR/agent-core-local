#include "local_index.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void write_file(const char *path, const char *content) {
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    assert(fwrite(content, 1U, strlen(content), fp) == strlen(content));
    fclose(fp);
}

int main(void) {
    const char *f1 = "/tmp/doc_gpu.txt";
    const char *f2 = "/tmp/doc_lean.txt";
    const char *f3 = "/tmp/doc_gpu_dup.txt";
    const char *idx_path = "/tmp/test_local.idx";

    write_file(f1, "GTX 760 Kepler GK104 sm_30 roofline 12 FLOPs por byte VRAM 2GB");
    write_file(f2, "Lean 4 provas formais clamp16 Int.tdiv verificacao diferencial C11");
    write_file(f3, "GTX 760 Kepler GK104 sm_30 roofline 12 FLOPs por byte VRAM 2GB");

    LocalIndex *idx = local_index_alloc();
    assert(idx != NULL);

    int dedup = 0;
    uint32_t id1 = local_index_ingest_file(idx, f1, &dedup);
    assert(id1 == 1U && dedup == 0);

    uint32_t id2 = local_index_ingest_file(idx, f2, &dedup);
    assert(id2 == 2U && dedup == 0);

    /* Deduplicacao por hash FNV-1a */
    uint32_t id3 = local_index_ingest_file(idx, f3, &dedup);
    assert(id3 == 1U && dedup == 1 && idx->doc_count == 2U);

    /* Arquivo inexistente -> retorna 0 */
    assert(local_index_ingest_file(idx, "/tmp/nao_existe_12345.txt", &dedup) == 0U);

    /* Busca BM25 */
    char out[254];
    int h1 = local_index_search_bm25(idx, "roofline GTX 760", out, sizeof(out));
    printf("[BM25 #1] %s\n", out);
    assert(h1 == 1 && strstr(out, "doc_gpu.txt") != NULL);

    int h2 = local_index_search_bm25(idx, "Lean provas formais", out, sizeof(out));
    printf("[BM25 #2] %s\n", out);
    assert(h2 == 1 && strstr(out, "doc_lean.txt") != NULL);

    int h3 = local_index_search_bm25(idx, "termo_inexistente_xyz", out, sizeof(out));
    printf("[BM25 #3] %s\n", out);
    assert(h3 == 0);

    /* Persistencia atomica + reload + rejeicao de corrupcao */
    assert(local_index_save(idx, idx_path) == 0);
    LocalIndex *loaded = local_index_alloc();
    assert(loaded != NULL);
    assert(local_index_load(loaded, idx_path) == 0);
    assert(loaded->doc_count == 2U && loaded->term_count == idx->term_count);

    int h4 = local_index_search_bm25(loaded, "Kepler sm_30", out, sizeof(out));
    printf("[BM25 reload] %s\n", out);
    assert(h4 == 1 && strstr(out, "doc_gpu.txt") != NULL);

    /* Corrupcao de 1 byte -> rejeitado por CRC32 */
    FILE *fp = fopen(idx_path, "r+b");
    assert(fp != NULL);
    assert(fseek(fp, 40L, SEEK_SET) == 0);
    int c = fgetc(fp);
    assert(c != EOF);
    assert(fseek(fp, 40L, SEEK_SET) == 0);
    assert(fputc(c ^ 0xFF, fp) != EOF);
    fclose(fp);
    assert(local_index_load(loaded, idx_path) == -1);
    printf("[BM25 CRC32] Corrupcao rejeitada com seguranca.\n");

    local_index_free(idx);
    local_index_free(loaded);
    printf("TODOS OS TESTES DO INDICE BM25 PASSARAM!\n");
    return 0;
}
