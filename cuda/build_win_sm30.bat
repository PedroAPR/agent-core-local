@echo off
REM Compila o motor nativo OCR-MD Hibrido 36,66 KB v2 para NVIDIA GTX 760 (Kepler sm_30) no Windows.
REM Otimizacoes: __constant__ 64 KB (pesos) + __shared__ 9 KB/bloco (Mini-Diffusion) + --batch-raw TTA.
REM Pre-requisitos:
REM   1) Driver NVIDIA Legacy R470 (ex: 474.xx / 475.xx para Kepler)
REM   2) CUDA Toolkit 10.2 (ultimo com suporte oficial a -arch=sm_30)
REM   3) Executar dentro do "x64 Native Tools Command Prompt for VS 2019"

echo [1/2] Compilando ocr_gtx760.exe (-arch=sm_30, __constant__ + __shared__, zero cuDNN/PyTorch)...
nvcc -arch=sm_30 -O3 --ptxas-options=-v -I.. ^
  -Xcompiler "/O2 /arch:AVX" ^
  ocr_kernel_sm30.cu ..\ocr_engine.c ..\spectral_proj.c ^
  -o ocr_gtx760.exe

if errorlevel 1 (
    echo ERRO na compilacao CUDA sm_30! Verifique se esta no x64 Native Tools Prompt e com CUDA 10.2 no PATH.
    exit /b 1
)

echo [2/2] Build concluido: ocr_gtx760.exe
echo Exemplos de execucao:
echo   1) Benchmark + Paridade CPU vs GTX 760:
echo      ocr_gtx760.exe ocr_md_36kb_v3_int8.ocrm 256
echo   2) Converter PDF real usando a GTX 760 (pip install pypdfium2 pypdf scipy pillow numpy):
echo      python cuda\pdf_ocr_gtx760.py --exe ocr_gtx760.exe --model ocr_md_36kb_v3_int8.ocrm --pdf seu_arquivo.pdf --out-dir .\saida --pages 2 --tta 5
