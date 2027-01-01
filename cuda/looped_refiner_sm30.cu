/*
 * looped_refiner_sm30.cu — Looped Mini-Refiner (LREF v1, 11,85 KB..17,61 KB int8) em CUDA C para GTX 760 (sm_30)
 *
 * Arquitetura Looped Transformer em GPU (zero PyTorch, zero cuDNN, zero intrínsecos sm_35+):
 *   - Suporta dinamicamente D=32 (12 KB) e D=40 (18 KB) lidos do header LREF v1 (64 B + CRC32).
 *   - 100% dos pesos int8 + 14 scales em __constant__ (<= 24 KB <= 64 KB da GTX 760).
 *   - 1 bloco CUDA (96 threads = 1 thread/caractere) = 1 linha de texto inteira rodando K loops
 *     direto em __shared__ (30 KB <= 48 KB da GTX 760) — ZERO alocação de workspace na VRAM!
 *
 * Uso:
 *   looped_gtx760 <modelo.lref> <in.md> <out.md> [n_loops=8]
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LREF_MAX_V     75U
#define LREF_MAX_D     40U
#define LREF_SEQ_LEN   96U
#define LREF_N_TENSORS 14U
#define LREF_MAX_BYTES 24576U  /* 24 KB <= 64 KB __constant__ da GTX 760 */

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA erro em %s:%d -> %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t V;
    uint32_t D;
    uint32_t n_heads;
    uint32_t n_loops;
    uint32_t crc32;
    uint32_t payload_bytes;
    uint32_t reserved[8];
} LrefHeader;

static_assert(sizeof(LrefHeader) == 64U, "LrefHeader deve ter exatamente 64 bytes");

typedef struct {
    uint32_t V, D, n_heads, head_dim;
    float    scales[LREF_N_TENSORS];
    uint32_t off[LREF_N_TENSORS];
    int8_t   data[LREF_MAX_BYTES];
} LrefConst;

static_assert(sizeof(LrefConst) <= 32768U, "LrefConst deve caber com folga nos 64 KB de __constant__");

__constant__ LrefConst c_lref;

static uint32_t ieee_crc32(const uint8_t *buf, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1U) ? ((crc >> 1) ^ 0xEDB88320U) : (crc >> 1);
        }
    }
    return ~crc;
}

__device__ __forceinline__ float d_leaky_relu_s3(float x) {
    return fmaxf(x, 0.125f * x);
}

/* Kernel Looped Transformer: 1 bloco (96 threads) = 1 linha de até 96 caracteres, K loops em __shared__ */
__global__ void k_looped_refiner_sm30(
    const uint8_t * __restrict__ in_ids,   /* [N_lines, 96] */
    const uint8_t * __restrict__ line_len, /* [N_lines] */
    uint8_t       * __restrict__ out_ids,  /* [N_lines, 96] */
    uint32_t                     n_loops)
{
    uint32_t lid = blockIdx.x;
    uint32_t t   = threadIdx.x; /* 0..95 */
    uint32_t L   = (uint32_t)line_len[lid];
    uint32_t D   = c_lref.D;
    uint32_t V   = c_lref.V;
    uint32_t NH  = c_lref.n_heads;
    uint32_t HD  = c_lref.head_dim;

    /* 30 KB Shared Memory (<= 48 KB da GTX 760 Kepler sm_30) */
    __shared__ float s_h[LREF_SEQ_LEN * LREF_MAX_D];
    __shared__ float s_x[LREF_SEQ_LEN * LREF_MAX_D];

    const int8_t *E_in  = c_lref.data + c_lref.off[0];
    const int8_t *b_out = c_lref.data + c_lref.off[1];
    const int8_t *W_qkv = c_lref.data + c_lref.off[2];
    const int8_t *b_qkv = c_lref.data + c_lref.off[3];
    const int8_t *W_o   = c_lref.data + c_lref.off[4];
    const int8_t *b_o   = c_lref.data + c_lref.off[5];
    const int8_t *W_dw  = c_lref.data + c_lref.off[6];
    const int8_t *b_dw  = c_lref.data + c_lref.off[7];
    const int8_t *W_ff1 = c_lref.data + c_lref.off[8];
    const int8_t *b_ff1 = c_lref.data + c_lref.off[9];
    const int8_t *W_ff2 = c_lref.data + c_lref.off[10];
    const int8_t *b_ff2 = c_lref.data + c_lref.off[11];
    const int8_t *W_inj = c_lref.data + c_lref.off[12];
    const int8_t *gamma = c_lref.data + c_lref.off[13];

    uint8_t my_id = (t < L) ? in_ids[lid * LREF_SEQ_LEN + t] : 0U;
    if (my_id >= V) my_id = 1U;

    /* Embedding inicial + positional encoding senoidal (0 bytes extras!) */
    float h0_loc[LREF_MAX_D];
    for (uint32_t c = 0; c < D; ++c) {
        float e = (float)E_in[(uint32_t)my_id * D + c] * c_lref.scales[0];
        uint32_t pair = c >> 1;
        float div = expf((float)(2U * pair) * (-logf(1000.0f) / (float)D));
        float ang = (float)t * div;
        float pe  = ((c & 1U) == 0U) ? sinf(ang) : cosf(ang);
        float v0  = e + 0.15f * pe;
        h0_loc[c] = v0;
        s_h[t * D + c] = v0;
    }
    __syncthreads();

    /* K passadas reutilizando exatamente o MESMO bloco em __constant__ */
    for (uint32_t loop = 0; loop < n_loops; ++loop) {
        /* 1) Input Injection: x = rms_norm(h + h0 @ W_inj) */
        float tmp[LREF_MAX_D];
        float ss = 0.0f;
        for (uint32_t oc = 0; oc < D; ++oc) {
            float inj = 0.0f;
            for (uint32_t ic = 0; ic < D; ++ic) {
                inj += (h0_loc[ic] * c_lref.scales[12]) * (float)W_inj[ic * D + oc];
            }
            float val = s_h[t * D + oc] + inj;
            tmp[oc] = val;
            ss += val * val;
        }
        float inv_rms = 1.0f / sqrtf(ss / (float)D + 1e-5f);
        for (uint32_t c = 0; c < D; ++c) {
            s_x[t * D + c] = tmp[c] * inv_rms;
        }
        __syncthreads();

        /* 2) Morfologia Local: Depthwise Conv1D k=5 SAME + residual */
        float x_loc[LREF_MAX_D];
        for (uint32_t c = 0; c < D; ++c) {
            float acc = (float)b_dw[c] * c_lref.scales[7];
            for (int k = -2; k <= 2; ++k) {
                int pos = (int)t + k;
                if (pos >= 0 && pos < (int)LREF_SEQ_LEN) {
                    acc += (s_x[pos * D + c] * c_lref.scales[6]) * (float)W_dw[(k + 2) * D + c];
                }
            }
            x_loc[c] = s_x[t * D + c] + 0.5f * d_leaky_relu_s3(acc);
        }
        __syncthreads();

        /* 3) Multi-Head Self-Attention bidirecional sobre a linha (reutiliza s_x para K e depois V) */
        float q_loc[LREF_MAX_D];
        float v_loc[LREF_MAX_D];
        for (uint32_t c = 0; c < D; ++c) {
            float aq = (float)b_qkv[c] * c_lref.scales[3];
            float ak = (float)b_qkv[D + c] * c_lref.scales[3];
            float av = (float)b_qkv[2U * D + c] * c_lref.scales[3];
            for (uint32_t ic = 0; ic < D; ++ic) {
                float xi = x_loc[ic] * c_lref.scales[2];
                aq += xi * (float)W_qkv[ic * (3U * D) + c];
                ak += xi * (float)W_qkv[ic * (3U * D) + D + c];
                av += xi * (float)W_qkv[ic * (3U * D) + 2U * D + c];
            }
            q_loc[c] = aq;
            s_x[t * D + c] = ak; /* publica K em shared memory */
            v_loc[c] = av;
        }
        __syncthreads();

        /* Calcula pesos de atenção por cabeça */
        float att_w[2][LREF_SEQ_LEN];
        float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
        for (uint32_t hd = 0; hd < NH; ++hd) {
            float mx = -1e30f;
            for (uint32_t j = 0; j < L; ++j) {
                float dot = 0.0f;
                for (uint32_t c = 0; c < HD; ++c) {
                    dot += q_loc[hd * HD + c] * s_x[j * D + hd * HD + c];
                }
                dot *= inv_sqrt_hd;
                att_w[hd][j] = dot;
                if (dot > mx) mx = dot;
            }
            float sum_e = 0.0f;
            for (uint32_t j = 0; j < L; ++j) {
                float e = expf(att_w[hd][j] - mx);
                att_w[hd][j] = e;
                sum_e += e;
            }
            float inv_s = (sum_e > 1e-12f) ? (1.0f / sum_e) : 0.0f;
            for (uint32_t j = 0; j < L; ++j) att_w[hd][j] *= inv_s;
        }
        __syncthreads();

        /* Publica V em s_x e acumula contexto */
        for (uint32_t c = 0; c < D; ++c) s_x[t * D + c] = v_loc[c];
        __syncthreads();

        float ctx[LREF_MAX_D];
        for (uint32_t hd = 0; hd < NH; ++hd) {
            for (uint32_t c = 0; c < HD; ++c) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < L; ++j) {
                    acc += att_w[hd][j] * s_x[j * D + hd * HD + c];
                }
                ctx[hd * HD + c] = acc;
            }
        }

        /* Projeção W_o + residual com gamma */
        float h_att[LREF_MAX_D];
        float ss2 = 0.0f;
        for (uint32_t oc = 0; oc < D; ++oc) {
            float acc = (float)b_o[oc] * c_lref.scales[5];
            for (uint32_t ic = 0; ic < D; ++ic) {
                acc += (ctx[ic] * c_lref.scales[4]) * (float)W_o[ic * D + oc];
            }
            float g = (float)gamma[oc] * c_lref.scales[13];
            float v = s_h[t * D + oc] + g * acc;
            h_att[oc] = v;
            ss2 += v * v;
        }

        /* 4) FFN enxuta (RMSNorm + leaky_relu_s3) */
        float inv_rms2 = 1.0f / sqrtf(ss2 / (float)D + 1e-5f);
        float z_norm[LREF_MAX_D];
        for (uint32_t c = 0; c < D; ++c) z_norm[c] = h_att[c] * inv_rms2;

        float ff_hid[2U * LREF_MAX_D];
        for (uint32_t j = 0; j < 2U * D; ++j) {
            float acc = (float)b_ff1[j] * c_lref.scales[9];
            for (uint32_t ic = 0; ic < D; ++ic) {
                acc += (z_norm[ic] * c_lref.scales[8]) * (float)W_ff1[ic * (2U * D) + j];
            }
            ff_hid[j] = d_leaky_relu_s3(acc);
        }
        for (uint32_t oc = 0; oc < D; ++oc) {
            float acc = (float)b_ff2[oc] * c_lref.scales[11];
            for (uint32_t j = 0; j < 2U * D; ++j) {
                acc += (ff_hid[j] * c_lref.scales[10]) * (float)W_ff2[j * D + oc];
            }
            float g = (float)gamma[oc] * c_lref.scales[13];
            s_h[t * D + oc] = h_att[oc] + g * acc;
        }
        __syncthreads();
    }

    /* Cabeça weight-tied: argmax(rms_norm(h_final) @ E_in^T + b_out) */
    if (t < L) {
        float ss = 0.0f;
        for (uint32_t c = 0; c < D; ++c) ss += s_h[t * D + c] * s_h[t * D + c];
        float inv_r = 1.0f / sqrtf(ss / (float)D + 1e-5f);

        uint8_t best_id = my_id;
        float best_sc = -1e30f;
        for (uint32_t vid = 1; vid < V; ++vid) {
            float acc = (float)b_out[vid] * c_lref.scales[1];
            for (uint32_t c = 0; c < D; ++c) {
                acc += (s_h[t * D + c] * inv_r * c_lref.scales[0]) * (float)E_in[vid * D + c];
            }
            if (acc > best_sc) { best_sc = acc; best_id = (uint8_t)vid; }
        }
        out_ids[lid * LREF_SEQ_LEN + t] = best_id;
    }
}

static const char *VOCAB_CHARS = " 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,;:!?-%()/";

static uint8_t char_to_vid(char c) {
    const char *p = strchr(VOCAB_CHARS, c);
    return p ? (uint8_t)((p - VOCAB_CHARS) + 1) : 1U;
}

static char vid_to_char(uint8_t vid) {
    if (vid >= 1U && vid < LREF_MAX_V) return VOCAB_CHARS[vid - 1U];
    return ' ';
}

static int load_lref_file(const char *path, LrefConst *out, uint32_t *default_loops) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    LrefHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return -2; }
    if (memcmp(hdr.magic, "LREF", 4) != 0 || hdr.version != 1U) { fclose(f); return -3; }
    if (hdr.V > LREF_MAX_V || hdr.D > LREF_MAX_D || hdr.n_heads == 0 || (hdr.D % hdr.n_heads) != 0) {
        fclose(f); return -4;
    }
    uint8_t *payload = (uint8_t *)malloc(hdr.payload_bytes);
    if (!payload || fread(payload, 1, hdr.payload_bytes, f) != hdr.payload_bytes) {
        free(payload); fclose(f); return -5;
    }
    fclose(f);

    uint32_t crc = ieee_crc32(payload, hdr.payload_bytes);
    if (crc != hdr.crc32) {
        fprintf(stderr, "CRC32 LREF invalido: calc=0x%08X hdr=0x%08X\n", crc, hdr.crc32);
        free(payload); return -6;
    }

    memset(out, 0, sizeof(*out));
    out->V        = hdr.V;
    out->D        = hdr.D;
    out->n_heads  = hdr.n_heads;
    out->head_dim = hdr.D / hdr.n_heads;
    *default_loops = hdr.n_loops;

    memcpy(out->scales, payload, LREF_N_TENSORS * sizeof(float));
    uint32_t w_bytes = hdr.payload_bytes - (uint32_t)(LREF_N_TENSORS * sizeof(float));
    if (w_bytes > LREF_MAX_BYTES) { free(payload); return -7; }
    memcpy(out->data, payload + LREF_N_TENSORS * sizeof(float), w_bytes);
    free(payload);

    uint32_t V = out->V, D = out->D;
    uint32_t sz[LREF_N_TENSORS] = {
        V * D, V, D * 3U * D, 3U * D, D * D, D,
        5U * D, D, D * 2U * D, 2U * D, 2U * D * D, D, D * D, D
    };
    uint32_t off = 0U;
    for (uint32_t i = 0; i < LREF_N_TENSORS; ++i) {
        out->off[i] = off;
        off += sz[i];
    }
    if (off != w_bytes) {
        fprintf(stderr, "Tamanho LREF divergente: esperado=%u lido=%u\n", off, w_bytes);
        return -8;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("Uso: %s <modelo.lref> <in.md> <out.md> [n_loops=8]\n", argv[0]);
        return 1;
    }
    const char *lref_path = argv[1];
    const char *in_md     = argv[2];
    const char *out_md    = argv[3];

    static LrefConst h_lref;
    uint32_t def_loops = 8U;
    int rc = load_lref_file(lref_path, &h_lref, &def_loops);
    if (rc != 0) {
        fprintf(stderr, "Erro carregando %s (rc=%d)\n", lref_path, rc);
        return 2;
    }
    uint32_t n_loops = (argc >= 5) ? (uint32_t)atoi(argv[4]) : def_loops;
    if (n_loops < 1U) n_loops = 1U;
    if (n_loops > 32U) n_loops = 32U;

    CUDA_CHECK(cudaMemcpyToSymbol(c_lref, &h_lref, sizeof(LrefConst)));
    printf("LREF v1 carregado em __constant__: V=%u D=%u heads=%u loops=%u | CRC32 OK!\n",
           h_lref.V, h_lref.D, h_lref.n_heads, n_loops);

    /* Lê linhas do Markdown */
    FILE *fi = fopen(in_md, "r");
    if (!fi) { fprintf(stderr, "Erro abrindo %s\n", in_md); return 3; }

    size_t cap = 256U, n_lines = 0U;
    char **raw_lines = (char **)malloc(cap * sizeof(char *));
    uint8_t *is_text = (uint8_t *)malloc(cap);
    char buf[1024];
    while (fgets(buf, sizeof(buf), fi)) {
        size_t l = strlen(buf);
        while (l > 0 && (buf[l - 1] == '\n' || buf[l - 1] == '\r')) buf[--l] = '\0';
        if (n_lines == cap) {
            cap *= 2U;
            raw_lines = (char **)realloc(raw_lines, cap * sizeof(char *));
            is_text   = (uint8_t *)realloc(is_text, cap);
        }
        raw_lines[n_lines] = strdup(buf);
        is_text[n_lines] = (l >= 12U && buf[0] != '#' && !(buf[0] == '!' && buf[1] == '[')) ? 1U : 0U;
        n_lines++;
    }
    fclose(fi);

    /* Empacota linhas elegíveis em lote para a GPU */
    size_t n_gpu = 0U;
    for (size_t i = 0; i < n_lines; ++i) if (is_text[i]) n_gpu++;

    uint8_t *h_in  = (uint8_t *)calloc(n_gpu > 0 ? n_gpu * LREF_SEQ_LEN : 1U, 1);
    uint8_t *h_len = (uint8_t *)calloc(n_gpu > 0 ? n_gpu : 1U, 1);
    uint8_t *h_out = (uint8_t *)calloc(n_gpu > 0 ? n_gpu * LREF_SEQ_LEN : 1U, 1);

    size_t gidx = 0U;
    for (size_t i = 0; i < n_lines; ++i) {
        if (!is_text[i]) continue;
        size_t l = strlen(raw_lines[i]);
        if (l > LREF_SEQ_LEN) l = LREF_SEQ_LEN;
        h_len[gidx] = (uint8_t)l;
        for (size_t c = 0; c < l; ++c) h_in[gidx * LREF_SEQ_LEN + c] = char_to_vid(raw_lines[i][c]);
        gidx++;
    }

    float ms = 0.0f;
    if (n_gpu > 0) {
        uint8_t *d_in = NULL, *d_len = NULL, *d_out = NULL;
        CUDA_CHECK(cudaMalloc(&d_in,  n_gpu * LREF_SEQ_LEN));
        CUDA_CHECK(cudaMalloc(&d_len, n_gpu));
        CUDA_CHECK(cudaMalloc(&d_out, n_gpu * LREF_SEQ_LEN));
        CUDA_CHECK(cudaMemcpy(d_in,  h_in,  n_gpu * LREF_SEQ_LEN, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_len, h_len, n_gpu, cudaMemcpyHostToDevice));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        k_looped_refiner_sm30<<<(unsigned int)n_gpu, LREF_SEQ_LEN>>>(d_in, d_len, d_out, n_loops);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

        CUDA_CHECK(cudaMemcpy(h_out, d_out, n_gpu * LREF_SEQ_LEN, cudaMemcpyDeviceToHost));
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_in); cudaFree(d_len); cudaFree(d_out);
    }

    /* Grava Markdown refinado pela GPU */
    FILE *fo = fopen(out_md, "w");
    if (!fo) { fprintf(stderr, "Erro gravando %s\n", out_md); return 4; }
    size_t chars_changed = 0U;
    gidx = 0U;
    for (size_t i = 0; i < n_lines; ++i) {
        if (!is_text[i]) {
            fprintf(fo, "%s\n", raw_lines[i]);
            continue;
        }
        uint8_t l = h_len[gidx];
        for (uint8_t c = 0; c < l; ++c) {
            uint8_t oid = h_out[gidx * LREF_SEQ_LEN + c];
            if (oid != h_in[gidx * LREF_SEQ_LEN + c]) chars_changed++;
            fputc(vid_to_char(oid), fo);
        }
        if (strlen(raw_lines[i]) > LREF_SEQ_LEN) {
            fprintf(fo, "%s", raw_lines[i] + LREF_SEQ_LEN);
        }
        fputc('\n', fo);
        gidx++;
    }
    fclose(fo);

    printf("LOOPED_CUDA_OK: %zu linhas (%u loops) em %.3f ms | chars_refinados=%zu | saida=%s\n",
           n_gpu, n_loops, ms, chars_changed, out_md);

    for (size_t i = 0; i < n_lines; ++i) free(raw_lines[i]);
    free(raw_lines); free(is_text); free(h_in); free(h_len); free(h_out);
    return 0;
}
