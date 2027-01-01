# Motor Nativo CUDA C (`sm_30`) — NVIDIA GTX 760 (Kepler, 2 GB VRAM)

Este módulo executa o **mesmo arquivo binário `ocr_md_36kb_v3_int8.ocrm` (`36,66 KB` `int8` + CRC32)** treinado na GPU do Colab (MC 08 v2) diretamente na sua **GTX 760** no Windows (ou Linux), **sem PyTorch, sem JAX e sem cuDNN**.

## Por que funciona na GTX 760?
- **Arquitetura alvo:** Kepler GK104 (`sm_30`, 6 SMs, 1.152 cores, 192 GB/s, 2 GB VRAM).
- **Paralelismo em lote:** `k_ocr_hybrid_batch_sm30<<<batch_n, 256>>>` processa **1 glifo inteiro por bloco CUDA** (15 passadas de `Mini-Diffusion` + `Stem` + 2 blocos `CliffordNet-Micro No-FFN` com produto de Clifford `Inner`/`Wedge` fundido em registradores + `leaky_relu_s3`).
- **Verificação automática:** o próprio executável roda `ocr_infer_glyph` na CPU (Xeon AVX1) e compara com o resultado da GTX 760 (`sm_30`), imprimindo paridade + benchmark em `ms/glifo` e `glifos/s`.

## Compilação no Windows (1 comando)
1. Instale o **Driver NVIDIA R470** (Kepler) + **CUDA Toolkit 10.2** + **Visual Studio 2019 Build Tools** (C++ x64).
2. Baixe `ocr_md_36kb_v3_int8.ocrm` da pasta `Hub_IA/04_Saidas/` do seu Google Drive.
3. Abra o **x64 Native Tools Command Prompt for VS 2019** na pasta `cuda/` e execute:
   ```bat
   build_win_sm30.bat
   ocr_gtx760.exe ocr_md_36kb_v3_int8.ocrm 512
   ```

## Compilação no Linux (CUDA 10.2)
```bash
nvcc -arch=sm_30 -O3 -I.. ocr_kernel_sm30.cu ../ocr_engine.c ../spectral_proj.c -o ocr_gtx760 -lm
./ocr_gtx760 ocr_md_36kb_v3_int8.ocrm 512
```

> **Nota sobre Vulkan Compute:** se no futuro você atualizar o Windows ou quiser rodar o mesmo motor sem instalar o CUDA Toolkit 10.2, o driver R470 da GTX 760 também suporta **Vulkan 1.2** — podemos portar este mesmo arquivo `ocr_kernel_sm30.cu` (~250 linhas) para um *compute shader* GLSL (`ocr_hybrid.comp`) lendo o mesmo `.ocrm`.
