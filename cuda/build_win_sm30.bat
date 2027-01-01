@echo off
REM Compila os 3 motores nativos CUDA C para NVIDIA GTX 760 (Kepler sm_30) no Windows:
REM   1) ocr_gtx760.exe    (Bloco A: OCR 36,66 KB + Adaptive 45p/9x + Viterbi Top-6 GPU)
REM   2) minikg_gtx760.exe (Bloco B: PageRank 30 iter + Poda Adaptativa MoKGR GPU)
REM   3) looped_gtx760.exe (MC 10: Looped Mini-Refiner LREF v1 12-18 KB, K=8 loops GPU)
REM Pre-requisitos: Driver R470 + CUDA Toolkit 10.2 + "x64 Native Tools Command Prompt for VS 2019"

echo [1/4] Compilando Bloco A: ocr_gtx760.exe (-arch=sm_30)...
nvcc -arch=sm_30 -O3 --ptxas-options=-v -I.. ^
  -Xcompiler "/O2 /arch:AVX" ^
  ocr_kernel_sm30.cu ..\ocr_engine.c ..\spectral_proj.c ^
  -o ocr_gtx760.exe
if errorlevel 1 exit /b 1

echo [2/4] Compilando Bloco B: minikg_gtx760.exe (-arch=sm_30)...
nvcc -arch=sm_30 -O3 --ptxas-options=-v -I.. ^
  -Xcompiler "/O2 /arch:AVX" ^
  minikg_gpu_sm30.cu ..\mini_kg.c ..\local_index.c ..\checkpoint.c ..\step.c ^
  -o minikg_gtx760.exe
if errorlevel 1 exit /b 1

echo [3/4] Compilando MC 10: looped_gtx760.exe (-arch=sm_30, Looped Transformer LREF v1)...
nvcc -arch=sm_30 -O3 --ptxas-options=-v ^
  looped_refiner_sm30.cu -o looped_gtx760.exe
if errorlevel 1 exit /b 1

echo [4/4] Build concluido: ocr_gtx760.exe + minikg_gtx760.exe + looped_gtx760.exe
echo Exemplos:
echo   ocr_gtx760.exe ocr_md_36kb_v3_int8.ocrm 256
echo   python cuda\pdf_ocr_gtx760.py --exe ocr_gtx760.exe --model ocr_md_36kb_v3_int8.ocrm --pdf artigo.pdf --out-dir .\saida --adaptive
echo   looped_gtx760.exe looped_refiner_18kb_int8.lref .\saida\artigo.md .\saida\artigo_looped.md 8
echo   minikg_gtx760.exe agent_core_arxiv_cuda.snap.kg 30 0
