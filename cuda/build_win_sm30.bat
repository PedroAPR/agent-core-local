@echo off
REM Compila os motores nativos OCR-MD (Bloco A) e Mini-KG PageRank (Bloco B) para NVIDIA GTX 760 (Kepler sm_30) no Windows.
REM Pre-requisitos: Driver R470 + CUDA Toolkit 10.2 + "x64 Native Tools Command Prompt for VS 2019"

echo [1/3] Compilando Bloco A: ocr_gtx760.exe (-arch=sm_30, Adaptive 45p/9x TTA + Viterbi GPU)...
nvcc -arch=sm_30 -O3 --ptxas-options=-v -I.. ^
  -Xcompiler "/O2 /arch:AVX" ^
  ocr_kernel_sm30.cu ..\ocr_engine.c ..\spectral_proj.c ^
  -o ocr_gtx760.exe
if errorlevel 1 exit /b 1

echo [2/3] Compilando Bloco B: minikg_gtx760.exe (-arch=sm_30, PageRank 30 iter + Poda MoKGR GPU)...
nvcc -arch=sm_30 -O3 --ptxas-options=-v -I.. ^
  -Xcompiler "/O2 /arch:AVX" ^
  minikg_gpu_sm30.cu ..\mini_kg.c ..\local_index.c ..\checkpoint.c ..\step.c ^
  -o minikg_gtx760.exe
if errorlevel 1 exit /b 1

echo [3/3] Build concluido: ocr_gtx760.exe + minikg_gtx760.exe
echo Exemplos:
echo   ocr_gtx760.exe ocr_md_36kb_v3_int8.ocrm 256
echo   python cuda\pdf_ocr_gtx760.py --exe ocr_gtx760.exe --model ocr_md_36kb_v3_int8.ocrm --pdf artigo.pdf --out-dir .\saida --adaptive
echo   minikg_gtx760.exe agent_core_arxiv_cuda.snap.kg 30 140
