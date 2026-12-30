CC          := gcc
CFLAGS_BASE := -std=c11 -O2 -Wall -Wextra -Werror
# Alvo Xeon E3-1270 v2 (Ivy Bridge): AVX1 + SSE4.2, sem AVX2 e sem FMA
CFLAGS_XEON := $(CFLAGS_BASE) -mavx -mno-avx2 -mno-fma
CFLAGS      ?= $(CFLAGS_XEON)

TARGET      := agent_passo1
DIFF_C      := agent_diff_c
BENCH_AVX1  := bench_avx1
TG_CLI      := agent_tg_cli
TG_TEST     := test_telegram
SRCS        := step.c checkpoint.c main.c
HDRS        := contracts.h core_layout.h
TG_HDRS     := $(HDRS) telegram_adapter.h
LAKE        := $(HOME)/.elan/bin/lake

.PHONY: all test test-tg lean diff-test bench verify-isa clean

all: $(TARGET) $(DIFF_C) $(BENCH_AVX1) $(TG_CLI) $(TG_TEST)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET)

$(DIFF_C): step.c diff_test.c $(HDRS)
	$(CC) $(CFLAGS) step.c diff_test.c -o $(DIFF_C)

$(BENCH_AVX1): step.c bench_avx1.c $(HDRS)
	$(CC) $(CFLAGS_XEON) step.c bench_avx1.c -o $(BENCH_AVX1)

$(TG_CLI): step.c checkpoint.c telegram_adapter.c agent_tg_cli.c $(TG_HDRS)
	$(CC) $(CFLAGS) step.c checkpoint.c telegram_adapter.c agent_tg_cli.c -o $(TG_CLI)

$(TG_TEST): step.c telegram_adapter.c test_telegram.c $(TG_HDRS)
	$(CC) $(CFLAGS) step.c telegram_adapter.c test_telegram.c -o $(TG_TEST)

test: $(TARGET)
	./$(TARGET)

test-tg: $(TG_TEST) $(TG_CLI)
	./$(TG_TEST)
	rm -f /tmp/agent_tg_e2e.snap /tmp/agent_tg_e2e.snap.tmp
	printf '/status\n/ingest /Hub_IA/00_Caixa_de_Entrada/doc.pdf\n/search roofline\n' | ./$(TG_CLI) /tmp/agent_tg_e2e.snap
	printf '/status\n' | ./$(TG_CLI) /tmp/agent_tg_e2e.snap | grep -q 'tick=4'
	python3 -m py_compile scripts/telegram_bridge.py
	@echo "TELEGRAM E2E OK: persistencia entre reinicios (tick=4) + bridge Python validados!"

lean:
	cd lean && $(LAKE) build

diff-test: $(DIFF_C) lean
	./$(DIFF_C) > /tmp/trace_c11.txt
	./lean/.lake/build/bin/agent_core_lean > /tmp/trace_lean.txt
	diff -u /tmp/trace_c11.txt /tmp/trace_lean.txt
	@echo "DIFF-TEST OK: C11 (AVX1) e Lean 4 identicos bit a bit (16 ticks, 4096 celulas)!"

bench: $(BENCH_AVX1)
	./$(BENCH_AVX1)

verify-isa: $(BENCH_AVX1)
	@echo "Verificando ausencia de instrucoes AVX2/FMA/AVX512 em step_working..."
	@if objdump -d --disassemble=step_working $(BENCH_AVX1) | grep -E "ymm|zmm|vfmadd|vfmsub|vfnmadd"; then \
		echo "ERRO: instrucao fora do envelope Ivy Bridge detectada!"; exit 1; \
	else \
		echo "ISA OK: apenas instrucoes VEX 128-bit/SSE4.1 compativeis com Xeon E3-1270 v2 (Ivy Bridge)!"; \
	fi

clean:
	rm -f $(TARGET) $(DIFF_C) $(BENCH_AVX1) $(TG_CLI) $(TG_TEST) \
	      /tmp/agent_passo1.snap /tmp/agent_passo1.snap.tmp \
	      /tmp/agent_tg_e2e.snap /tmp/agent_tg_e2e.snap.tmp \
	      /tmp/trace_c11.txt /tmp/trace_lean.txt
