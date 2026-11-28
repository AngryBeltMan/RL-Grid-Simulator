MAKEFLAGS += --no-builtin-rules
CC := gcc
SRC_DIR := ./src
EXAMPLES_DIR := ./examples
BUILD_DIR := ./build

C_FILES := $(shell find $(SRC_DIR) -name '*.c' -not -name 'main.c')
OBJ_FILES := $(C_FILES:%=$(BUILD_DIR)/%.o)

EXAMPLES := $(shell find $(EXAMPLES_DIR) -name '*.c')
# EXAMPLES_OUT := $(basename $(EXAMPLES)) # get only the basename of the examples
EXAMPLES_OUT := $(patsubst $(EXAMPLES_DIR)/%.c,$(BUILD_DIR)/$(EXAMPLES_DIR)/%,$(EXAMPLES))

C_LIBS := -lraylib -lm -lX11 -lssl -lcrypto

OUTPUT := rl_grid_sim
TEST_OUT := test
C_FLAGS := -I./include -Wall

.PHONY: all test examples clean

all: $(BUILD_DIR)/$(OUTPUT) examples

test: $(BUILD_DIR)/$(TEST_OUT)

examples: $(EXAMPLES_OUT)

$(BUILD_DIR)/$(OUTPUT): $(OBJ_FILES) $(SRC_DIR)/main.c
	$(CC) -g $(C_FLAGS) -o $@ $^ $(C_LIBS)

$(BUILD_DIR)/$(TEST_OUT): $(OBJ_FILES) tests/main_test.c
	$(CC) -g $(C_FLAGS) -DTESTING -o $@ $^ $(C_LIBS)

$(BUILD_DIR)/$(EXAMPLES_DIR)/%: $(EXAMPLES_DIR)/%.c $(OBJ_FILES)
	@mkdir -p $(@D)
	$(CC) -g $(C_FLAGS) -o $@ $^ $(C_LIBS)

$(BUILD_DIR)/%.c.o: %.c
	@mkdir -p $(@D)
	$(CC) -g $(C_FLAGS) -c $< -o $@ # $(USER_SET_MACRO)

clean:
	rm -rf $(BUILD_DIR)
