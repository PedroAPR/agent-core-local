@echo off
REM Compila o motor nativo OCR-MD Hibrido 36,66 KB para NVIDIA GTX 760 (Kepler sm_30) no Windows.
REM Pre-requisitos:
REM   1) Driver NVIDIA Legacy R470 (ex: 474.xx / 475.xx para Kepler)
REM   2) CUDA Toolkit 10.2 (ultimo com suporte oficial a -arch=sm_30)
REM   3) Executar dentro do "x64 Native Tools Command Prompt for VS 2019"

echo [1/2] Compilando ocr_gtx760.exe (-arch=sm_30, zero cuDNN, zero PyTorch)...
nvcc -arch=sm_30 -O3 -I.. ^
  -Xcompiler "/O2 /arch:AVX" ^
  ocr_kernel_sm30.cu ..\ocr_engine.c ..\spectral_proj.c ^
  -o ocr_gtx760.exe

if errorlevel 1 (
    echo ERRO na compilacao CUDA sm_30! Verifique se esta no x64 Native Tools Prompt e com CUDA 10.2 no PATH.
    exit /b 1
)

echo [2/2] Build concluido: ocr_gtx760.exe
echo Exemplo de execucao (baixe ocr_md_36kb_v3_int8.ocrm de Hub_IA\04_Saidas):
echo   ocr_gtx760.exe ocr_md_36kb_v3_int8.ocrm 512
