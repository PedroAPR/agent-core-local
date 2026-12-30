CC      := gcc
CFLAGS  := -std=c11 -O2 -Wall -Wextra -Werror
TARGET  := agent_passo1
SRCS    := step.c checkpoint.c main.c
HDRS    := contracts.h core_layout.h

.PHONY: all test clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET)

test: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) /tmp/agent_passo1.snap /tmp/agent_passo1.snap.tmp
