/*
 * perona_malik_sm30.cu — Estágio 1 na GPU Kepler sm_30: Difusão Anisotrópica de Perona-Malik
 *
 * Limpa ruído de scanner/foto de celular na página inteira (216 DPI, ex: 1800x2500 px) em < 15 ms,
 * PRESERVANDO bordas finas de serifa (onde |grad I| é alto -> g(grad) -> 0) e apagando ruído de fundo
 * (onde |grad I| é baixo -> g(grad) -> 1).
 *
 * 100% compatível com Kepler sm_30 (GTX 760, CUDA 10.2) e Turing sm_75 (Colab T4):
 *   - Zero intrínsecos sm_35+, zero cuDNN, zero PyTorch.
 *   - Tiling 2D 16x16 com halo em __shared__ (18x18 floats = 1.296 B/bloco <= 48 KB!).
 *
 * Uso:
 *   perona_malik_gpu <in_page.f32> <out_page.f32> <H> <W> [iters=15] [kappa=0.12]
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
        fprintf(stderr, "CUDA erro em %s:%d -> %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
        exit(1);                                                             \
    }                                                                        \
} while (0)

__device__ __forceinline__ float pm_conductance(float grad, float inv_k2) {
    /* Condutância de Perona-Malik (modelo 2): g(d) = 1 / (1 + (d/kappa)^2) */
    return 1.0f / (1.0f + grad * grad * inv_k2);
}

/* Kernel 2D 16x16 com halo 18x19 (+1 padding anti-bank-conflict Kepler, 1.368 B/bloco) */
__global__ void __launch_bounds__(256, 4) k_perona_malik_step_sm30(
    const float * __restrict__ src,
    float       * __restrict__ dst,
    int H, int W,
    float inv_k2,
    float lambda)
{
    __shared__ float tile[18][19];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x  = blockIdx.x * 16 + tx;
    int y  = blockIdx.y * 16 + ty;

    int cx = min(max(x, 0), W - 1);
    int cy = min(max(y, 0), H - 1);
    tile[ty + 1][tx + 1] = src[cy * W + cx];

    /* Carrega bordas do halo */
    if (ty == 0) {
        int ny = min(max(y - 1, 0), H - 1);
        tile[0][tx + 1] = src[ny * W + cx];
    }
    if (ty == 15) {
        int sy = min(max(y + 1, 0), H - 1);
        tile[17][tx + 1] = src[sy * W + cx];
    }
    if (tx == 0) {
        int wx = min(max(x - 1, 0), W - 1);
        tile[ty + 1][0] = src[cy * W + wx];
    }
    if (tx == 15) {
        int ex = min(max(x + 1, 0), W - 1);
        tile[ty + 1][17] = src[cy * W + ex];
    }
    __syncthreads();

    if (x >= W || y >= H) return;

    float c  = tile[ty + 1][tx + 1];
    float dN = tile[ty][tx + 1]     - c;
    float dS = tile[ty + 2][tx + 1] - c;
    float dW = tile[ty + 1][tx]     - c;
    float dE = tile[ty + 1][tx + 2] - c;

    float flux = pm_conductance(dN, inv_k2) * dN
               + pm_conductance(dS, inv_k2) * dS
               + pm_conductance(dW, inv_k2) * dW
               + pm_conductance(dE, inv_k2) * dE;

    float out_v = c + lambda * flux;
    dst[y * W + x] = fminf(fmaxf(out_v, 0.0f), 1.0f);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        printf("Uso: %s <in_page.f32> <out_page.f32> <H> <W> [iters=15] [kappa=0.12]\n", argv[0]);
        return 1;
    }
    const char *in_path  = argv[1];
    const char *out_path = argv[2];
    int H      = atoi(argv[3]);
    int W      = atoi(argv[4]);
    int iters  = (argc >= 6) ? atoi(argv[5]) : 15;
    float kappa = (argc >= 7) ? (float)atof(argv[6]) : 0.12f;
    if (H <= 0 || W <= 0 || iters < 1) return 2;

    size_t npix = (size_t)H * (size_t)W;
    size_t nbytes = npix * sizeof(float);
    float *h_buf = (float *)malloc(nbytes);
    FILE *fi = fopen(in_path, "rb");
    if (!fi || !h_buf || fread(h_buf, 1, nbytes, fi) != nbytes) {
        fprintf(stderr, "Erro lendo %s (%zu B esperados)\n", in_path, nbytes);
        if (fi) fclose(fi);
        free(h_buf);
        return 3;
    }
    fclose(fi);

    float *d_a = NULL, *d_b = NULL;
    CUDA_CHECK(cudaMalloc(&d_a, nbytes));
    CUDA_CHECK(cudaMalloc(&d_b, nbytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_buf, nbytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((unsigned int)((W + 15) / 16), (unsigned int)((H + 15) / 16));
    float inv_k2 = 1.0f / (kappa * kappa + 1e-8f);
    const float LAMBDA = 0.20f; /* estavel em 2D (<= 0.25) */

    CUDA_CHECK(cudaFuncSetCacheConfig(k_perona_malik_step_sm30, cudaFuncCachePreferShared));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    float *cur = d_a, *nxt = d_b;
    for (int it = 0; it < iters; ++it) {
        k_perona_malik_step_sm30<<<grid, block>>>(cur, nxt, H, W, inv_k2, LAMBDA);
        float *tmp = cur; cur = nxt; nxt = tmp;
    }

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    CUDA_CHECK(cudaMemcpy(h_buf, cur, nbytes, cudaMemcpyDeviceToHost));
    FILE *fo = fopen(out_path, "wb");
    if (!fo || fwrite(h_buf, 1, nbytes, fo) != nbytes) {
        if (fo) fclose(fo);
        return 4;
    }
    fclose(fo);

    printf("PERONA_MALIK_CUDA_OK: %dx%d (%d iter, kappa=%.3f) em %.3f ms (%.1f MPix/s)\n",
           W, H, iters, kappa, ms, ((double)npix * (double)iters) / ((double)ms * 1e3));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_a); cudaFree(d_b); free(h_buf);
    return 0;
}
