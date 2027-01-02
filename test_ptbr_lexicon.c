#include "ptbr_lexicon.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    PtbrLexicon *lex = (PtbrLexicon *)calloc(1U, sizeof(PtbrLexicon));
    assert(lex != NULL);
    ptbr_lex_init_builtin(lex);

    printf("[test_ptbr_lexicon] sizeof(PtbrLexicon)=%zu B (<= 256 KB L2) | words=%u\n",
           sizeof(PtbrLexicon), lex->word_count);
    assert(sizeof(PtbrLexicon) < 262144U);

    /* 1) Simetria da tabela de custo visual */
    assert(ptbr_lex_visual_sub_cost_q8('c', 'e') == ptbr_lex_visual_sub_cost_q8('e', 'c'));
    assert(ptbr_lex_visual_sub_cost_q8('u', 'v') == 96U);
    assert(ptbr_lex_visual_sub_cost_q8('a', 'a') == 0U);

    /* 2) Guardas anti-alucinacao: numeros, siglas, camelCase preservados 100% */
    char out[64];
    assert(ptbr_lex_correct_word(lex, "CPC46", out, sizeof(out)) == 0 && strcmp(out, "CPC46") == 0);
    assert(ptbr_lex_correct_word(lex, "IFRS", out, sizeof(out)) == 0 && strcmp(out, "IFRS") == 0);
    assert(ptbr_lex_correct_word(lex, "getActiveAccount", out, sizeof(out)) == 0 && strcmp(out, "getActiveAccount") == 0);
    assert(ptbr_lex_correct_word(lex, "CustomerObject", out, sizeof(out)) == 0 && strcmp(out, "CustomerObject") == 0);

    /* 3) Correcoes reais da Pagina 30 de Codigo Limpo (MC 17) */
    assert(ptbr_lex_correct_word(lex, "palauras", out, sizeof(out)) == 1 && strcmp(out, "palavras") == 0);
    assert(ptbr_lex_correct_word(lex, "deeide",   out, sizeof(out)) == 1 && strcmp(out, "decide") == 0);
    assert(ptbr_lex_correct_word(lex, "muilo",    out, sizeof(out)) == 1 && strcmp(out, "muito") == 0);
    assert(ptbr_lex_correct_word(lex, "eomo",     out, sizeof(out)) == 1 && strcmp(out, "como") == 0);
    assert(ptbr_lex_correct_word(lex, "Fiea",     out, sizeof(out)) == 1 && strcmp(out, "Fica") == 0);

    /* 4) Teste de linha inteira preservando camelCase e sigla */
    const char *sample = "Fiea muilo mais facil ler eomo palauras deeide CustomerObject IFRS 2027.";
    char line_out[256];
    LexLineStats st = { 0, 0, 0, 0, 0 };
    ptbr_lex_correct_line(lex, sample, line_out, sizeof(line_out), &st);
    printf("[test_ptbr_lexicon] IN : %s\n", sample);
    printf("[test_ptbr_lexicon] OUT: %s\n", line_out);
    printf("[test_ptbr_lexicon] stats: total=%u exact=%u protected=%u corrected=%u ambig=%u\n",
           st.total_words, st.in_dict_exact, st.protected_kept, st.corrected, st.unchanged_ambig);
    assert(strstr(line_out, "Fica muito mais facil ler como palavras decide CustomerObject IFRS 2027.") != NULL);

    /* 5) Teste Lexicon-Guided Top-6 GPU Scoring (resolve palavra com 2+ erros onde Top-1 falharia) */
    assert(sizeof(LexGlyphTop6) == 32U);
    /* Simula "pqlqurqs" onde os caracteres corretos ('p','a','l','a','v','r','a','s') estao no Top-2/Top-3 da GPU! */
    const char *noisy = "pqlqurqs";
    const char *truth = "palavras";
    LexGlyphTop6 g[8];
    memset(g, 0, sizeof(g));
    for (size_t i = 0; i < 8; i++) {
        /* BASE_CHARS: 'a' = 10 .. 'z' = 35 */
        uint8_t n_id = (uint8_t)(10 + (noisy[i] - 'a'));
        uint8_t t_id = (uint8_t)(10 + (truth[i] - 'a'));
        g[i].ids[0] = n_id; g[i].vals[0] = 3.2f;
        g[i].ids[1] = t_id; g[i].vals[1] = 3.0f; /* quase empatado no Top-2 da GPU */
        g[i].ids[2] = 14U;  g[i].vals[2] = 0.2f;
        g[i].ids[3] = 18U;  g[i].vals[3] = -0.5f;
        g[i].ids[4] = 24U;  g[i].vals[4] = -1.0f;
        g[i].ids[5] = 29U;  g[i].vals[5] = -1.5f;
    }
    /* Sem Top-6 (3 substituicoes + 1 visual), Top-1 manteria inalterado; com Top-6 resolve "palavras"! */
    assert(ptbr_lex_correct_word(lex, noisy, out, sizeof(out)) == 0);
    assert(ptbr_lex_correct_word_top6(lex, noisy, g, 8U, out, sizeof(out)) == 1 && strcmp(out, "palavras") == 0);
    printf("[test_ptbr_lexicon] Top-6 GPU resgatou '%s' -> '%s' (onde Top-1 falharia!)\n", noisy, out);

    free(lex);
    printf("PTBR LEXICON C11 AVX1 TEST OK!\n");
    return 0;
}
