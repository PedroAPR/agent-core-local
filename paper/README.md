# Technical Paper — `agent-core-local`

Este diretório contém o artigo técnico completo do projeto **Compute-First Persistent Agents on Legacy Hardware** (`Xeon AVX1 + GTX 760 Kepler sm_30 + 60 teoremas em Lean 4`).

## Arquivos
- [`paper.tex`](paper.tex): manuscrito completo em LaTeX (padrão arXiv `article`, `booktabs`, `amsmath`, `hyperref`) com todas as tabelas reais das Memórias de Cálculo **MC 01 – MC 18**.

## Como compilar o PDF
No Overleaf, basta subir `paper.tex` e clicar em **Recompile**. Em Linux/Windows com TeX Live:

```bash
pdflatex paper.tex
pdflatex paper.tex
```

## Reprodutibilidade dos números do artigo
- **Verificação formal (60 teoremas, `0 sorry`):** `make lean`
- **Paridade bit-a-bit C11 AVX1 × Lean 4:** `make diff-test`
- **Testes C11 AVX1 (`0` AVX2/FMA/AVX-512):** `make test-ocr test-kg test-deltapc test-etr verify-isa`
- **Motores CUDA C `sm_30` (GTX 760):** branch `cuda-sm30` (`cuda/` + `pacote_gtx760_win_sm30_v5.zip`)
