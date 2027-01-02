#ifndef PTBR_LEXICON_H
#define PTBR_LEXICON_H

#include <stdint.h>
#include <stddef.h>

/*
 * Corretor Lexico Visual PT-BR (OCR-Aware Lexicon) em C11 AVX1
 * - Zero malloc no hot loop (dicionario compacto <= 196 KB, cabe na L2 do Xeon!)
 * - Distancia de edicao ponderada por confusao visual de scan fisico em ponto fixo Q8 (256 = 1.0)
 * - Guarda anti-alucinacao (provada em lean/AgentCore/PtbrLexicon.lean):
 *     * Nunca altera digitos/valores, siglas MAIUSCULAS, identificadores camelCase ou len < 3
 *     * Nunca substitui em caso de empate sem margem clara sobre o 2o candidato
 */

#define LEX_MAX_WORDS   8192U
#define LEX_WORD_MAX      24U   /* 23 chars + '\0' -> 8192 * 24 = 196.608 B < 256 KB L2 */
#define LEX_Q8_ONE       256U
#define LEX_MIN_MARGIN    56U   /* margem minima Q8 (~0.22) sobre o 2o candidato */

typedef struct {
    uint32_t word_count;
    uint16_t len_offset[LEX_WORD_MAX + 2U]; /* indice por comprimento (apos build_index) */
    char     words[LEX_MAX_WORDS][LEX_WORD_MAX];
    uint8_t  lens[LEX_MAX_WORDS];
    uint8_t  indexed;
} PtbrLexicon;

typedef struct {
    uint32_t total_words;
    uint32_t in_dict_exact;
    uint32_t protected_kept;
    uint32_t corrected;
    uint32_t unchanged_ambig;
} LexLineStats;

/* Inicializa dicionario com nucleo PT-BR + contabil + engenharia de software embutido */
void ptbr_lex_init_builtin(PtbrLexicon *lex);

/* Adiciona uma palavra (ja normalizada ou UTF-8 PT-BR) ao dicionario */
int ptbr_lex_add_word(PtbrLexicon *lex, const char *word);

/* Carrega palavras adicionais (1 por linha) de arquivo texto e ordena indice por comprimento */
int ptbr_lex_load_file(PtbrLexicon *lex, const char *path);

/* Constroi indice por comprimento para busca ultra-rapida */
void ptbr_lex_build_index(PtbrLexicon *lex);

/* Guarda anti-alucinacao: retorna 1 se token for protegido (numero, sigla, camelCase, <3 chars) */
int ptbr_lex_is_protected(const char *tok, size_t len);

/* Custo de substituicao visual simetrico em Q8 (espelho de PtbrLexicon.lean) */
uint32_t ptbr_lex_visual_sub_cost_q8(char a, char b);

/* Distancia de edicao ponderada visual em Q8 entre duas palavras ASCII dobradas */
uint32_t ptbr_lex_visual_dist_q8(const char *a, size_t la, const char *b, size_t lb);

#define LEX_TOP_K            6U
#define LEX_TOP6_MIN_MARGIN 48U   /* margem minima Q8 sobre o 2o candidato guiado por Top-6 */

/* 32 bytes exatos por glifo (alinhado em 4 bytes, espelho de cuda/ocr_kernel_sm30.cu) */
typedef struct {
    uint8_t ids[LEX_TOP_K];       /* indices em OCR BASE_CHARS (0..72) */
    uint8_t pad[2];               /* padding explicito -> sizeof == 32 */
    float   vals[LEX_TOP_K];      /* logits brutos agregados pela GPU (Bloco A) */
} LexGlyphTop6;

/* Corrige uma palavra (retorna 1 se corrigiu, 0 se manteve original) */
int ptbr_lex_correct_word(const PtbrLexicon *lex, const char *in_word,
                          char *out_word, size_t out_cap);

/* Corrige uma palavra usando os logits Top-6 reais da GPU (Lexicon-Guided Beam Scorer).
 * Pontua candidatos do dicionario por -sum log P_GPU(w_t | patch_t) com guarda de evidencia
 * e fallback automatico para ptbr_lex_correct_word quando houver diferenca de comprimento. */
int ptbr_lex_correct_word_top6(const PtbrLexicon *lex, const char *in_word,
                               const LexGlyphTop6 *glyphs, size_t n_glyphs,
                               char *out_word, size_t out_cap);

/* Corrige uma linha inteira preservando pontuacao, numeros, siglas e camelCase */
void ptbr_lex_correct_line(const PtbrLexicon *lex, const char *in_line,
                           char *out_line, size_t out_cap, LexLineStats *stats);

#endif /* PTBR_LEXICON_H */
