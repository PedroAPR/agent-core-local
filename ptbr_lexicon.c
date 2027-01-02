#include "ptbr_lexicon.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Dobra caracteres UTF-8 PT-BR comuns (0xC3 xx) para ASCII minusculo em tempo linear O(N) */
static size_t fold_ptbr_lower(const char *src, size_t len, char *dst, size_t cap) {
    size_t j = 0U;
    size_t i = 0U;
    while (i < len && j + 1U < cap) {
        uint8_t c = (uint8_t)src[i];
        if (c == 0xC3U && i + 1U < len) {
            uint8_t c2 = (uint8_t)src[i + 1U];
            char mapped = '?';
            if ((c2 >= 0x80U && c2 <= 0x85U) || (c2 >= 0xA0U && c2 <= 0xA5U)) mapped = 'a';
            else if ((c2 >= 0x88U && c2 <= 0x8BU) || (c2 >= 0xA8U && c2 <= 0xABU)) mapped = 'e';
            else if ((c2 >= 0x8CU && c2 <= 0x8FU) || (c2 >= 0xACU && c2 <= 0xAFU)) mapped = 'i';
            else if ((c2 >= 0x92U && c2 <= 0x96U) || (c2 >= 0xB2U && c2 <= 0xB6U)) mapped = 'o';
            else if ((c2 >= 0x99U && c2 <= 0x9CU) || (c2 >= 0xB9U && c2 <= 0xBCU)) mapped = 'u';
            else if (c2 == 0x87U || c2 == 0xA7U) mapped = 'c';
            if (mapped != '?') {
                dst[j++] = mapped;
            }
            i += 2U;
        } else {
            if (c < 128U) {
                dst[j++] = (char)tolower((unsigned char)c);
            }
            i++;
        }
    }
    dst[j] = '\0';
    return j;
}

/* Tabela simetrica de confusoes visuais tipicas de livro fisico escaneado (Q8: 256 = 1.0) */
static int is_visual_pair(char x, char y) {
    if (x > y) { char t = x; x = y; y = t; }
    if (x == 'c' && y == 'e') return 1;
    if (x == 'c' && y == 'o') return 1;
    if (x == 'u' && y == 'v') return 1;
    if (x == 'l' && y == 't') return 1;
    if (x == 'i' && y == 'l') return 1;
    if (x == 'i' && y == 'j') return 1;
    if (x == 'a' && y == 'g') return 1;
    if (x == 'a' && y == 'o') return 1;
    if (x == 'a' && y == 'e') return 1;
    if (x == 'n' && y == 'u') return 1;
    if (x == 'm' && y == 'n') return 1;
    if (x == 'f' && y == 't') return 1;
    if (x == 'd' && y == 'o') return 1;
    if (x == 'g' && y == 'q') return 1;
    if (x == 'g' && y == 's') return 1;
    if (x == 'r' && y == 't') return 1;
    if (x == 'h' && y == 'n') return 1;
    if (x == 'b' && y == 'h') return 1;
    if (x == 'p' && y == 'q') return 1;
    if (x == 's' && y == 'z') return 1;
    return 0;
}

uint32_t ptbr_lex_visual_sub_cost_q8(char a, char b) {
    if (a == b) return 0U;
    if (is_visual_pair(a, b)) return 96U; /* 0.375 em Q8 */
    return 256U;                          /* 1.000 em Q8 */
}

uint32_t ptbr_lex_visual_dist_q8(const char *a, size_t la, const char *b, size_t lb) {
    if (la >= LEX_WORD_MAX) la = LEX_WORD_MAX - 1U;
    if (lb >= LEX_WORD_MAX) lb = LEX_WORD_MAX - 1U;

    uint32_t prev[LEX_WORD_MAX];
    uint32_t cur[LEX_WORD_MAX];

    const uint32_t INS_DEL = 224U; /* 0.875 em Q8 */
    for (size_t j = 0U; j <= lb; j++) {
        prev[j] = (uint32_t)j * INS_DEL;
    }

    for (size_t i = 1U; i <= la; i++) {
        cur[0] = (uint32_t)i * INS_DEL;
        for (size_t j = 1U; j <= lb; j++) {
            uint32_t cost_sub = prev[j - 1U] + ptbr_lex_visual_sub_cost_q8(a[i - 1U], b[j - 1U]);
            uint32_t cost_del = prev[j] + INS_DEL;
            uint32_t cost_ins = cur[j - 1U] + INS_DEL;
            uint32_t best = cost_sub;
            if (cost_del < best) best = cost_del;
            if (cost_ins < best) best = cost_ins;
            cur[j] = best;
        }
        memcpy(prev, cur, (lb + 1U) * sizeof(uint32_t));
    }
    return prev[lb];
}

int ptbr_lex_is_protected(const char *tok, size_t len) {
    if (tok == NULL || len < 3U || len >= LEX_WORD_MAX) return 1;

    int has_digit = 0;
    int all_upper = 1;
    int has_inner_upper = 0;
    int has_alpha = 0;

    for (size_t i = 0U; i < len; i++) {
        unsigned char c = (unsigned char)tok[i];
        if (c >= '0' && c <= '9') {
            has_digit = 1;
        } else if (c >= 'A' && c <= 'Z') {
            has_alpha = 1;
            if (i > 0U) has_inner_upper = 1;
        } else if (c >= 'a' && c <= 'z') {
            has_alpha = 1;
            all_upper = 0;
        } else if (c == '_' || c == '/' || c == '-') {
            return 1; /* identificadores tecnicos ou hifenizados */
        }
    }

    if (!has_alpha || has_digit) return 1;
    if (all_upper) return 1;                          /* siglas: CPC, IFRS, IASB, DRE */
    if (has_inner_upper && !all_upper) return 1;      /* camelCase: getActiveAccount, CustomerObject */
    return 0;
}

int ptbr_lex_add_word(PtbrLexicon *lex, const char *word) {
    if (lex == NULL || word == NULL) return -1;
    if (lex->word_count >= LEX_MAX_WORDS) return -2;

    char folded[LEX_WORD_MAX];
    size_t fl = fold_ptbr_lower(word, strlen(word), folded, sizeof(folded));
    if (fl < 3U || fl >= LEX_WORD_MAX) return 0;

    for (size_t i = 0U; i < fl; i++) {
        if (folded[i] < 'a' || folded[i] > 'z') return 0;
    }

    /* Deduplicacao simples */
    for (uint32_t i = 0U; i < lex->word_count; i++) {
        if (lex->lens[i] == (uint8_t)fl && strcmp(lex->words[i], folded) == 0) {
            return 0;
        }
    }

    uint32_t idx = lex->word_count++;
    memcpy(lex->words[idx], folded, fl + 1U);
    lex->lens[idx] = (uint8_t)fl;
    lex->indexed = 0U;
    return 1;
}

void ptbr_lex_build_index(PtbrLexicon *lex) {
    if (lex == NULL) return;
    /* Counting-sort por comprimento (O(N), zero malloc) */
    uint16_t counts[LEX_WORD_MAX + 2U];
    memset(counts, 0, sizeof(counts));
    for (uint32_t i = 0U; i < lex->word_count; i++) {
        uint8_t l = lex->lens[i];
        if (l < LEX_WORD_MAX) counts[l + 1U]++;
    }
    for (uint32_t l = 1U; l <= LEX_WORD_MAX; l++) {
        counts[l] = (uint16_t)(counts[l] + counts[l - 1U]);
    }
    memcpy(lex->len_offset, counts, sizeof(lex->len_offset));

    /* Ordenacao in-place leve por comprimento (bucket swaps) */
    uint16_t write_pos[LEX_WORD_MAX + 2U];
    memcpy(write_pos, counts, sizeof(write_pos));
    for (uint32_t l = 0U; l < LEX_WORD_MAX; l++) {
        uint32_t end = counts[l + 1U];
        while (write_pos[l] < end) {
            uint32_t cur_i = write_pos[l];
            uint8_t cur_l = lex->lens[cur_i];
            if (cur_l == (uint8_t)l) {
                write_pos[l]++;
            } else {
                uint32_t dst_i = write_pos[cur_l]++;
                char tmp_w[LEX_WORD_MAX];
                memcpy(tmp_w, lex->words[dst_i], LEX_WORD_MAX);
                memcpy(lex->words[dst_i], lex->words[cur_i], LEX_WORD_MAX);
                memcpy(lex->words[cur_i], tmp_w, LEX_WORD_MAX);
                uint8_t tmp_l = lex->lens[dst_i];
                lex->lens[dst_i] = lex->lens[cur_i];
                lex->lens[cur_i] = tmp_l;
            }
        }
    }
    lex->indexed = 1U;
}

void ptbr_lex_init_builtin(PtbrLexicon *lex) {
    if (lex == NULL) return;
    memset(lex, 0, sizeof(*lex));

    /* Nucleo PT-BR + contabil (CPCs) + engenharia de software (Codigo Limpo) */
    static const char *const BUILTIN_WORDS[] = {
        /* PT-BR frequente */
        "que", "nao", "com", "uma", "para", "por", "mais", "como", "mas", "foi",
        "ser", "tem", "seu", "sua", "seu", "isso", "este", "esta", "esse", "essa",
        "pelo", "pela", "nos", "das", "dos", "sao", "pode", "deve", "devem", "quando",
        "muito", "muita", "muitos", "muitas", "tambem", "entre", "sobre", "sem", "ate",
        "mesmo", "mesma", "outro", "outra", "outros", "outras", "cada", "qual", "quais",
        "onde", "quem", "tudo", "todos", "todas", "apenas", "assim", "entao", "ainda",
        "agora", "sempre", "nunca", "antes", "depois", "porque", "pois", "caso", "parte",
        "forma", "modo", "tempo", "tipo", "vez", "melhor", "maior", "menor", "primeiro",
        "primeira", "segundo", "segunda", "novo", "nova", "novos", "novas", "bom", "boa",
        "bem", "mal", "grande", "pequeno", "pequena", "simples", "claro", "clara", "limpo",
        "limpa", "facil", "dificil", "fica", "ficar", "fazer", "feito", "feita", "usar",
        "usado", "usada", "ter", "esta", "estar", "dizer", "diz", "ver", "ler", "dar",
        "saber", "querer", "poder", "dever", "haver", "existe", "existem", "surge",
        "decide", "decidir", "chamar", "chamada", "chamado", "conter", "contem", "possuir",
        "possui", "encontra", "encontrar", "imaginar", "imagine", "voce", "eles", "elas",
        "nosso", "nossa", "dele", "dela", "deste", "desta", "neste", "nesta", "nesse",
        "nessa", "aquele", "aquela", "algum", "alguma", "alguns", "algumas", "nenhum",
        "nenhuma", "qualquer", "exemplo", "exemplos", "problema", "problemas", "solucao",
        "diferenca", "diferencas", "distincao", "significativo", "significativa",
        "significativos", "significativas", "comum", "comuns", "redundante", "redundantes",
        "redundancia", "palavra", "palavras", "nome", "nomes", "numero", "numeros",
        "texto", "linha", "linhas", "pagina", "paginas", "capitulo", "livro",
        /* Engenharia de software / Codigo Limpo */
        "codigo", "funcao", "funcoes", "metodo", "metodos", "classe", "classes",
        "objeto", "objetos", "variavel", "variaveis", "parametro", "parametros",
        "tabela", "tabelas", "campo", "campos", "banco", "dados", "sistema", "sistemas",
        "programa", "software", "modulo", "modulos", "arquivo", "arquivos", "lista",
        "listas", "vetor", "matriz", "grafo", "teste", "testes", "unitario", "unitarios",
        "cliente", "clientes", "conta", "contas", "pagamento", "pagamentos", "historico",
        "origem", "destino", "fonte", "erro", "erros", "falha", "falhas", "regra", "regras",
        "informacao", "informacoes", "incorreta", "incorretas", "correta", "corretas",
        "violando", "violar", "proteger", "desenvolvedor", "desenvolvedores", "aplicacao",
        /* Contabilidade / CPCs */
        "ativo", "ativos", "passivo", "passivos", "receita", "receitas", "despesa",
        "despesas", "custo", "custos", "valor", "valores", "justo", "justa", "mensuracao",
        "imobilizado", "intangivel", "depreciacao", "amortizacao", "contrato", "contratos",
        "entidade", "entidades", "contabil", "contabeis", "contabilidade", "demonstracao",
        "demonstracoes", "resultado", "resultados", "balanco", "patrimonial", "patrimonio",
        "liquido", "financeiro", "financeiros", "instrumento", "instrumentos", "credito",
        "debito", "venda", "vendas", "compra", "compras", "estoque", "estoques",
        "provisao", "provisoes", "divulgacao", "norma", "normas", "pronunciamento",
        "pronunciamentos", "tecnico", "tecnicos", "revisao", "objetivo", "controle",
        "conjunto", "grupo", "transacao", "transacoes", "recuperavel", "reducao",
        NULL
    };

    for (size_t i = 0U; BUILTIN_WORDS[i] != NULL; i++) {
        (void)ptbr_lex_add_word(lex, BUILTIN_WORDS[i]);
    }
    ptbr_lex_build_index(lex);
}

int ptbr_lex_load_file(PtbrLexicon *lex, const char *path) {
    if (lex == NULL || path == NULL) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -2;

    char line[128];
    int added = 0;
    while (fgets(line, sizeof(line), f) != NULL && lex->word_count < LEX_MAX_WORDS) {
        size_t l = strlen(line);
        while (l > 0U && (line[l - 1U] == '\n' || line[l - 1U] == '\r' || line[l - 1U] == ' ')) {
            line[--l] = '\0';
        }
        if (l >= 3U) {
            int rc = ptbr_lex_add_word(lex, line);
            if (rc > 0) added++;
        }
    }
    fclose(f);
    ptbr_lex_build_index(lex);
    return added;
}

int ptbr_lex_correct_word(const PtbrLexicon *lex, const char *in_word,
                          char *out_word, size_t out_cap) {
    if (lex == NULL || in_word == NULL || out_word == NULL || out_cap == 0U) return 0;

    size_t in_len = strlen(in_word);
    if (in_len + 1U > out_cap) {
        memcpy(out_word, in_word, out_cap - 1U);
        out_word[out_cap - 1U] = '\0';
        return 0;
    }

    if (ptbr_lex_is_protected(in_word, in_len)) {
        memcpy(out_word, in_word, in_len + 1U);
        return 0;
    }

    char folded[LEX_WORD_MAX];
    size_t fl = fold_ptbr_lower(in_word, in_len, folded, sizeof(folded));
    if (fl < 3U) {
        memcpy(out_word, in_word, in_len + 1U);
        return 0;
    }

    /* Teto maximo de distancia visual: <= 256 (1.0) para curtas, <= 320 (1.25) para >= 6 chars */
    uint32_t max_dist = (fl >= 6U) ? 320U : 256U;
    size_t l_min = (fl > 1U) ? (fl - 1U) : 3U;
    size_t l_max = (fl + 1U < LEX_WORD_MAX) ? (fl + 1U) : (LEX_WORD_MAX - 1U);
    if (l_min < 3U) l_min = 3U;

    uint32_t start_i = lex->indexed ? (uint32_t)lex->len_offset[l_min] : 0U;
    uint32_t end_i   = lex->indexed ? (uint32_t)lex->len_offset[l_max + 1U] : lex->word_count;

    uint32_t best_d = 0xFFFFFFFFU;
    uint32_t second_d = 0xFFFFFFFFU;
    uint32_t best_idx = 0U;

    for (uint32_t i = start_i; i < end_i; i++) {
        size_t cl = (size_t)lex->lens[i];
        if (cl < l_min || cl > l_max) continue;

        /* Fast-path: match exato */
        if (cl == fl && strcmp(folded, lex->words[i]) == 0) {
            memcpy(out_word, in_word, in_len + 1U);
            return 0;
        }

        uint32_t d = ptbr_lex_visual_dist_q8(folded, fl, lex->words[i], cl);
        if (d < best_d) {
            second_d = best_d;
            best_d = d;
            best_idx = i;
        } else if (d < second_d) {
            second_d = d;
        }
    }

    /* Guarda anti-alucinacao: exige distancia <= max_dist E margem clara sobre o 2o candidato */
    if (best_d > max_dist || (second_d < 0xFFFFFFFFU && (second_d - best_d) < LEX_MIN_MARGIN)) {
        memcpy(out_word, in_word, in_len + 1U);
        return 0;
    }

    const char *rep = lex->words[best_idx];
    size_t rl = (size_t)lex->lens[best_idx];
    if (rl + 1U > out_cap) {
        memcpy(out_word, in_word, in_len + 1U);
        return 0;
    }
    memcpy(out_word, rep, rl + 1U);
    /* Preserva capitalizacao da inicial (ex: Fiea -> Fica) */
    if ((unsigned char)in_word[0] >= 'A' && (unsigned char)in_word[0] <= 'Z') {
        out_word[0] = (char)toupper((unsigned char)out_word[0]);
    }
    return 1;
}

/* Mapeamento BASE_CHARS identico a ocr_engine.h (73 simbolos) -> char ASCII minusculo */
static char ocr_base_id_to_lower(uint8_t id) {
    static const char BASE_CHARS[74] =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,;:!?-%()/";
    if (id >= 73U) return '?';
    unsigned char c = (unsigned char)BASE_CHARS[id];
    if (c >= 'A' && c <= 'Z') return (char)(c - 'A' + 'a');
    return (char)c;
}

int ptbr_lex_correct_word_top6(const PtbrLexicon *lex, const char *in_word,
                               const LexGlyphTop6 *glyphs, size_t n_glyphs,
                               char *out_word, size_t out_cap) {
    if (lex == NULL || in_word == NULL || out_word == NULL || out_cap == 0U) return 0;

    size_t in_len = strlen(in_word);
    if (in_len + 1U > out_cap) {
        memcpy(out_word, in_word, out_cap - 1U);
        out_word[out_cap - 1U] = '\0';
        return 0;
    }

    if (ptbr_lex_is_protected(in_word, in_len)) {
        memcpy(out_word, in_word, in_len + 1U);
        return 0;
    }

    char folded[LEX_WORD_MAX];
    size_t fl = fold_ptbr_lower(in_word, in_len, folded, sizeof(folded));
    if (fl < 3U) {
        memcpy(out_word, in_word, in_len + 1U);
        return 0;
    }

    /* Fast-path: se ja esta exato no dicionario, preserva */
    if (lex->indexed) {
        for (uint32_t i = lex->len_offset[fl]; i < lex->len_offset[fl + 1U]; i++) {
            if (strcmp(folded, lex->words[i]) == 0) {
                memcpy(out_word, in_word, in_len + 1U);
                return 0;
            }
        }
    }

    /* Se nao ha Top-6 alinhado ao comprimento da palavra, usa fallback visual Q8 */
    if (glyphs == NULL || n_glyphs != fl || n_glyphs >= LEX_WORD_MAX) {
        return ptbr_lex_correct_word(lex, in_word, out_word, out_cap);
    }

    /* Pre-calcula log-probabilidades Top-6 em Q8 na pilha (zero malloc) */
    char     top_ch[LEX_WORD_MAX][LEX_TOP_K];
    uint32_t top_cost[LEX_WORD_MAX][LEX_TOP_K];
    for (size_t t = 0U; t < n_glyphs; t++) {
        float max_v = glyphs[t].vals[0];
        for (uint32_t k = 1U; k < LEX_TOP_K; k++) {
            if (glyphs[t].vals[k] > max_v) max_v = glyphs[t].vals[k];
        }
        float sum_e = 0.0f;
        float exps[LEX_TOP_K];
        for (uint32_t k = 0U; k < LEX_TOP_K; k++) {
            float d = glyphs[t].vals[k] - max_v;
            if (d < -20.0f) d = -20.0f;
            exps[k] = expf(d);
            sum_e += exps[k];
        }
        float log_z = logf(sum_e > 1e-12f ? sum_e : 1e-12f);
        for (uint32_t k = 0U; k < LEX_TOP_K; k++) {
            top_ch[t][k] = ocr_base_id_to_lower(glyphs[t].ids[k]);
            float d = glyphs[t].vals[k] - max_v;
            if (d < -20.0f) d = -20.0f;
            float nll = -(d - log_z); /* >= 0 */
            float scaled = nll * 128.0f;
            if (scaled < 0.0f) scaled = 0.0f;
            if (scaled > 1024.0f) scaled = 1024.0f;
            top_cost[t][k] = (uint32_t)(scaled + 0.5f);
        }
    }

    /* Exige evidencia fisica da GPU em pelo menos ceil(70%) das letras (e >= n_glyphs - 1 para curtas) */
    size_t min_support = (n_glyphs <= 4U) ? (n_glyphs - 1U) : ((n_glyphs * 7U + 9U) / 10U);
    uint32_t max_total_cost = (uint32_t)n_glyphs * 260U;

    uint32_t start_i = lex->indexed ? (uint32_t)lex->len_offset[n_glyphs] : 0U;
    uint32_t end_i   = lex->indexed ? (uint32_t)lex->len_offset[n_glyphs + 1U] : lex->word_count;

    uint32_t best_c = 0xFFFFFFFFU;
    uint32_t second_c = 0xFFFFFFFFU;
    uint32_t best_idx = 0U;

    for (uint32_t i = start_i; i < end_i; i++) {
        if ((size_t)lex->lens[i] != n_glyphs) continue;
        const char *cand = lex->words[i];
        uint32_t total_c = 0U;
        size_t supported = 0U;

        for (size_t t = 0U; t < n_glyphs; t++) {
            char target = cand[t];
            uint32_t best_pos_c = 0xFFFFFFFFU;
            for (uint32_t k = 0U; k < LEX_TOP_K; k++) {
                if (top_ch[t][k] == target) {
                    if (top_cost[t][k] < best_pos_c) best_pos_c = top_cost[t][k];
                }
            }
            if (best_pos_c < 0xFFFFFFFFU) {
                supported++;
                total_c += best_pos_c;
            } else {
                total_c += 420U + ptbr_lex_visual_sub_cost_q8(folded[t], target);
            }
            if (total_c > max_total_cost) break;
        }

        if (supported < min_support || total_c > max_total_cost) continue;

        if (total_c < best_c) {
            second_c = best_c;
            best_c = total_c;
            best_idx = i;
        } else if (total_c < second_c) {
            second_c = total_c;
        }
    }

    if (best_c <= max_total_cost &&
        (second_c == 0xFFFFFFFFU || (second_c - best_c) >= LEX_TOP6_MIN_MARGIN)) {
        const char *rep = lex->words[best_idx];
        size_t rl = (size_t)lex->lens[best_idx];
        if (rl + 1U <= out_cap) {
            memcpy(out_word, rep, rl + 1U);
            if ((unsigned char)in_word[0] >= 'A' && (unsigned char)in_word[0] <= 'Z') {
                out_word[0] = (char)toupper((unsigned char)out_word[0]);
            }
            return 1;
        }
    }

    /* Fallback conservador para distancia visual Q8 (ex: 1 insercao/delecao) */
    return ptbr_lex_correct_word(lex, in_word, out_word, out_cap);
}

void ptbr_lex_correct_line(const PtbrLexicon *lex, const char *in_line,
                           char *out_line, size_t out_cap, LexLineStats *stats) {
    if (lex == NULL || in_line == NULL || out_line == NULL || out_cap == 0U) return;

    size_t i = 0U, o = 0U;
    size_t n = strlen(in_line);

    while (i < n && o + 1U < out_cap) {
        unsigned char c = (unsigned char)in_line[i];
        int is_tok_char = (isalnum(c) || c == '_' || c >= 0x80U);
        if (!is_tok_char) {
            out_line[o++] = in_line[i++];
            continue;
        }

        size_t s = i;
        while (i < n) {
            unsigned char cc = (unsigned char)in_line[i];
            if (isalnum(cc) || cc == '_' || cc >= 0x80U) i++;
            else break;
        }
        size_t tlen = i - s;
        char tok[64], corr[64];
        size_t cp = (tlen < sizeof(tok) - 1U) ? tlen : (sizeof(tok) - 1U);
        memcpy(tok, in_line + s, cp);
        tok[cp] = '\0';

        if (stats) stats->total_words++;
        if (ptbr_lex_is_protected(tok, cp)) {
            if (stats) stats->protected_kept++;
            size_t rem = out_cap - 1U - o;
            size_t wr = (cp < rem) ? cp : rem;
            memcpy(out_line + o, tok, wr);
            o += wr;
        } else {
            int chg = ptbr_lex_correct_word(lex, tok, corr, sizeof(corr));
            if (stats) {
                if (chg) stats->corrected++;
                else {
                    /* Verifica se estava exato no dicionario ou ambiguo */
                    char fl[LEX_WORD_MAX];
                    size_t fll = fold_ptbr_lower(tok, cp, fl, sizeof(fl));
                    int exact = 0;
                    if (fll >= 3U && fll < LEX_WORD_MAX && lex->indexed) {
                        for (uint32_t k = lex->len_offset[fll]; k < lex->len_offset[fll + 1U]; k++) {
                            if (strcmp(fl, lex->words[k]) == 0) { exact = 1; break; }
                        }
                    }
                    if (exact) stats->in_dict_exact++;
                    else stats->unchanged_ambig++;
                }
            }
            size_t cl = strlen(corr);
            size_t rem = out_cap - 1U - o;
            size_t wr = (cl < rem) ? cl : rem;
            memcpy(out_line + o, corr, wr);
            o += wr;
        }
    }
    out_line[o] = '\0';
}
