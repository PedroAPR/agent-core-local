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

    free(lex);
    printf("PTBR LEXICON C11 AVX1 TEST OK!\n");
    return 0;
}
