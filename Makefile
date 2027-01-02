CC          := gcc
CFLAGS_BASE := -std=c11 -O2 -Wall -Wextra -Werror
# Alvo Xeon E3-1270 v2 (Ivy Bridge): AVX1 + SSE4.2, sem AVX2 e sem FMA
CFLAGS_XEON := $(CFLAGS_BASE) -mavx -mno-avx2 -mno-fma
CFLAGS      ?= $(CFLAGS_XEON)
LDLIBS_MATH := -lm

TARGET      := agent_passo1
DIFF_C      := agent_diff_c
BENCH_AVX1  := bench_avx1
TG_CLI      := agent_tg_cli
TG_TEST     := test_telegram
IDX_TEST    := test_index
WATCHER     := agent_watcher
SPEC_TEST   := test_spectral
OCR_TEST    := test_ocr_engine
KG_TEST     := test_mini_kg
DPC_TEST    := test_deltapc
ETR_TEST    := test_mini_etr
LEX_TEST    := test_ptbr_lexicon
SRCS        := step.c checkpoint.c main.c
HDRS        := contracts.h core_layout.h
TG_HDRS     := $(HDRS) telegram_adapter.h local_index.h mini_kg.h
LAKE        := $(HOME)/.elan/bin/lake

.PHONY: all test test-index test-tg test-watcher test-spectral test-ocr test-kg test-deltapc test-etr test-lex sync-drive lean diff-test bench verify-isa clean

all: $(TARGET) $(DIFF_C) $(BENCH_AVX1) $(TG_CLI) $(TG_TEST) $(IDX_TEST) $(WATCHER) $(SPEC_TEST) $(OCR_TEST) $(KG_TEST) $(DPC_TEST) $(ETR_TEST) $(LEX_TEST)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET)

$(DIFF_C): step.c diff_test.c $(HDRS)
	$(CC) $(CFLAGS) step.c diff_test.c -o $(DIFF_C)

$(BENCH_AVX1): step.c bench_avx1.c $(HDRS)
	$(CC) $(CFLAGS_XEON) step.c bench_avx1.c -o $(BENCH_AVX1)

$(IDX_TEST): step.c checkpoint.c local_index.c test_index.c $(HDRS) local_index.h
	$(CC) $(CFLAGS) step.c checkpoint.c local_index.c test_index.c -o $(IDX_TEST) $(LDLIBS_MATH)

$(TG_CLI): step.c checkpoint.c local_index.c mini_kg.c telegram_adapter.c agent_tg_cli.c $(TG_HDRS)
	$(CC) $(CFLAGS) step.c checkpoint.c local_index.c mini_kg.c telegram_adapter.c agent_tg_cli.c -o $(TG_CLI) $(LDLIBS_MATH)

$(TG_TEST): step.c telegram_adapter.c test_telegram.c $(HDRS) telegram_adapter.h
	$(CC) $(CFLAGS) step.c telegram_adapter.c test_telegram.c -o $(TG_TEST)

$(WATCHER): step.c checkpoint.c local_index.c agent_watcher.c $(HDRS) local_index.h
	$(CC) $(CFLAGS) step.c checkpoint.c local_index.c agent_watcher.c -o $(WATCHER) $(LDLIBS_MATH)

$(SPEC_TEST): spectral_proj.c test_spectral.c spectral_proj.h
	$(CC) $(CFLAGS) spectral_proj.c test_spectral.c -o $(SPEC_TEST)

$(OCR_TEST): ocr_engine.c spectral_proj.c test_ocr_engine.c ocr_engine.h spectral_proj.h
	$(CC) $(CFLAGS_XEON) ocr_engine.c spectral_proj.c test_ocr_engine.c -o $(OCR_TEST) $(LDLIBS_MATH)

$(KG_TEST): step.c checkpoint.c local_index.c mini_kg.c test_mini_kg.c $(HDRS) local_index.h mini_kg.h
	$(CC) $(CFLAGS_XEON) step.c checkpoint.c local_index.c mini_kg.c test_mini_kg.c -o $(KG_TEST) $(LDLIBS_MATH)

$(DPC_TEST): deltapc_engine.c test_deltapc.c deltapc_engine.h
	$(CC) $(CFLAGS_XEON) deltapc_engine.c test_deltapc.c -o $(DPC_TEST) $(LDLIBS_MATH)

$(ETR_TEST): mini_etr.c test_mini_etr.c mini_etr.h
	$(CC) $(CFLAGS_XEON) mini_etr.c test_mini_etr.c -o $(ETR_TEST) $(LDLIBS_MATH)

$(LEX_TEST): ptbr_lexicon.c test_ptbr_lexicon.c ptbr_lexicon.h
	$(CC) $(CFLAGS_XEON) ptbr_lexicon.c test_ptbr_lexicon.c -o $(LEX_TEST) $(LDLIBS_MATH)

test: $(TARGET)
	./$(TARGET)

test-index: $(IDX_TEST)
	./$(IDX_TEST)

test-spectral: $(SPEC_TEST)
	./$(SPEC_TEST)

test-ocr: $(OCR_TEST)
	./$(OCR_TEST)

test-kg: $(KG_TEST)
	./$(KG_TEST)

test-deltapc: $(DPC_TEST)
	./$(DPC_TEST)

test-etr: $(ETR_TEST)
	./$(ETR_TEST)

test-lex: $(LEX_TEST)
	./$(LEX_TEST)

test-watcher: $(WATCHER) $(TG_CLI)
	rm -rf /tmp/watcher_inbox /tmp/watcher.snap /tmp/watcher.snap.idx
	mkdir -p /tmp/watcher_inbox
	printf 'Xeon Ivy Bridge AVX1 sem AVX2 e sem FMA\n' > /tmp/watcher_inbox/xeon.md
	printf 'Watchdog silencioso verifica CRC32 e teto de memoria\n' > /tmp/watcher_inbox/watchdog.txt
	./$(WATCHER) --once /tmp/watcher_inbox /tmp/watcher.snap --verbose
	# Segunda execucao silenciosa: 0 novos, 2 duplicados, 0 bytes de saida
	test -z "$$(./$(WATCHER) --once /tmp/watcher_inbox /tmp/watcher.snap)"
	printf '/search watchdog CRC32\n/status\n' | ./$(TG_CLI) /tmp/watcher.snap | tee /tmp/watcher_out.txt
	grep -q 'watchdog.txt' /tmp/watcher_out.txt
	grep -q 'cold_used=2' /tmp/watcher_out.txt
	@echo "WATCHER + WATCHDOG SILENCIOSO OK!"

sync-drive: $(WATCHER)
	python3 scripts/gdrive_inbox_sync.py --verbose

test-tg: $(TG_TEST) $(TG_CLI)
	./$(TG_TEST)
	rm -f /tmp/agent_tg_e2e.snap /tmp/agent_tg_e2e.snap.tmp /tmp/agent_tg_e2e.snap.idx /tmp/agent_tg_e2e.snap.idx.tmp
	printf 'GTX 760 Kepler sm_30 roofline 12 FLOPs por byte\n' > /tmp/e2e_gpu.txt
	printf 'Lean 4 provas formais clamp16 Int.tdiv C11\n' > /tmp/e2e_lean.txt
	printf '/status\n/ingest /tmp/e2e_gpu.txt\n/ingest /tmp/e2e_lean.txt\n/search roofline Kepler\n' | ./$(TG_CLI) /tmp/agent_tg_e2e.snap
	printf '/search provas formais\n/status\n' | ./$(TG_CLI) /tmp/agent_tg_e2e.snap | tee /tmp/e2e_out.txt
	grep -q 'e2e_lean.txt' /tmp/e2e_out.txt
	grep -q 'cold_used=2' /tmp/e2e_out.txt
	python3 -m py_compile scripts/telegram_bridge.py
	@echo "TELEGRAM + INGEST + BM25 E2E OK: persistencia entre reinicios (cold_used=2 + BM25 hits)!"

lean:
	cd lean && $(LAKE) build

diff-test: $(DIFF_C) lean
	./$(DIFF_C) > /tmp/trace_c11.txt
	./lean/.lake/build/bin/agent_core_lean > /tmp/trace_lean.txt
	diff -u /tmp/trace_c11.txt /tmp/trace_lean.txt
	@echo "DIFF-TEST OK: C11 (AVX1) e Lean 4 identicos bit a bit (16 ticks, 4096 celulas)!"

bench: $(BENCH_AVX1)
	./$(BENCH_AVX1)

verify-isa: $(BENCH_AVX1) $(OCR_TEST)
	@echo "Verificando ausencia de instrucoes AVX2/FMA/AVX512 em step_working..."
	@if objdump -d --disassemble=step_working $(BENCH_AVX1) | grep -E "ymm|zmm|vfmadd|vfmsub|vfnmadd"; then \
		echo "ERRO: instrucao fora do envelope Ivy Bridge detectada!"; exit 1; \
	else \
		echo "ISA OK (step_working): apenas VEX 128-bit/SSE4.1 compativeis com Xeon E3-1270 v2!"; \
	fi
	@echo "Verificando ausencia de FMA/AVX512 em ocr_engine..."
	@if objdump -d $(OCR_TEST) | grep -E "zmm|vfmadd|vfmsub|vfnmadd|vfnmsub"; then \
		echo "ERRO: instrucao FMA/AVX512 detectada em ocr_engine!"; exit 1; \
	else \
		echo "ISA OK (ocr_engine): AVX1 float32 limpo (0 FMA, 0 AVX-512), compativel com Xeon Ivy Bridge!"; \
	fi

clean:
	rm -f $(TARGET) $(DIFF_C) $(BENCH_AVX1) $(TG_CLI) $(TG_TEST) $(IDX_TEST) $(WATCHER) $(SPEC_TEST) $(OCR_TEST) \
	      /tmp/agent_passo1.snap /tmp/agent_passo1.snap.tmp \
	      /tmp/agent_tg_e2e.snap /tmp/agent_tg_e2e.snap.tmp \
	      /tmp/agent_tg_e2e.snap.idx /tmp/agent_tg_e2e.snap.idx.tmp \
	      /tmp/test_local.idx /tmp/test_local.idx.tmp \
	      /tmp/trace_c11.txt /tmp/trace_lean.txt /tmp/e2e_out.txt
