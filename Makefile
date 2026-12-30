CC      := gcc
CFLAGS  := -std=c11 -O2 -Wall -Wextra -Werror
TARGET  := agent_passo1
DIFF_C  := agent_diff_c
SRCS    := step.c checkpoint.c main.c
HDRS    := contracts.h core_layout.h
LAKE    := $(HOME)/.elan/bin/lake

.PHONY: all test lean diff-test clean

all: $(TARGET) $(DIFF_C)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET)

$(DIFF_C): step.c diff_test.c $(HDRS)
	$(CC) $(CFLAGS) step.c diff_test.c -o $(DIFF_C)

test: $(TARGET)
	./$(TARGET)

lean:
	cd lean && $(LAKE) build

diff-test: $(DIFF_C) lean
	./$(DIFF_C) > /tmp/trace_c11.txt
	./lean/.lake/build/bin/agent_core_lean > /tmp/trace_lean.txt
	diff -u /tmp/trace_c11.txt /tmp/trace_lean.txt
	@echo "DIFF-TEST OK: C11 e Lean 4 identicos bit a bit (16 ticks, 4096 celulas, FNV-1a + ActionMsg + ColdZone)!"

clean:
	rm -f $(TARGET) $(DIFF_C) /tmp/agent_passo1.snap /tmp/agent_passo1.snap.tmp /tmp/trace_c11.txt /tmp/trace_lean.txt
