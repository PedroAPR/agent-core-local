# Motor CUDA C Nativo v2 — NVIDIA GeForce GTX 760 (Kepler `sm_30`)

Este diretório contém o motor nativo **OCR-MD Híbrido `36,66 KB`** escrito em **CUDA C puro** (`zero cuDNN`, `zero PyTorch`, `zero OpenCL`), otimizado especificamente para a arquitetura **Kepler GK104 (`sm_30`)**:

- **`__constant__ OcrModel c_model` (`~37,7 KB <= 64 KB`)**: todos os `37.536 B` de pesos `int8` cabem inteiros na Constant Memory da GTX 760 com broadcast em 1 ciclo.
- **`__shared__` ping-pong (`9 KB/bloco`)**: mantém `u0`, `u_cur` e `den_inp` do `Mini-Diffusion 15p` em Shared Memory (5 blocos simultâneos por SM na `sm_30`).
- **Chunking seguro (`512` glifos/launch = `~86 MB` VRAM)**: cabe folgado nos **2 GB de VRAM** da GTX 760 no Windows.
- **Modo produção `--batch-raw` + `cuda/pdf_ocr_gtx760.py`**: lê PDFs reais em `216 DPI` + CCA 2D + `x-height` + `SVC_MD_REFINER` com `TTA 1× / 5× / 9×` direto na GPU.

## Compilação e Uso no Windows (GTX 760)
1. Instale o **Driver NVIDIA R470** (legado Kepler) + **CUDA Toolkit 10.2** + **Visual Studio 2019** (C++ x64).
2. Extraia `pacote_gtx760_win_sm30.zip` (gerado pela MC 09 v2 em `Hub_IA/04_Saidas/`).
3. Abra o **x64 Native Tools Command Prompt for VS 2019** na pasta extraída e execute:
   ```bat
   cuda\build_win_sm30.bat
   ocr_gtx760.exe ocr_md_36kb_v3_int8.ocrm 256
   ```
4. Para converter qualquer PDF real na GTX 760:
   ```bat
   pip install pypdfium2 pypdf scipy pillow numpy
   python cuda\pdf_ocr_gtx760.py --exe ocr_gtx760.exe --model ocr_md_36kb_v3_int8.ocrm --pdf artigo.pdf --out-dir .\saida --pages 2 --tta 5
   ```
