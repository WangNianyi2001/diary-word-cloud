PY ?= python
PIP ?= $(PY) -m pip
OUT ?= output
PAGES ?= pages
TOPK ?= 500
JSON ?= $(OUT)/top500.json
ENCODING ?= utf-16-le
TOKENS_TXT ?= $(OUT)/tokens.txt
TOKENIZER ?= custom
WC_FILL_GAPS ?= 0
WC_MIN_FONT ?= 18
WC_MAX_WORDS ?= 500
WC_GAP_FLAG = $(if $(filter 1,$(WC_FILL_GAPS)),--wordcloud-fill-gaps,)

.PHONY: help install run run-full run-json cloud-from-json json-to-txt clean

help:
	@echo "Targets:"
	@echo "  make install   - Install python dependencies"
	@echo "  make run       - Run with default settings"
	@echo "  make run-full  - Run with tunable SentencePiece options"
	@echo "  make run-json  - Run analysis and only output JSON"
	@echo "  make cloud-from-json - Build wordcloud from existing JSON"
	@echo "  make json-to-txt - Export comma-separated tokens from JSON"
	@echo "  make clean     - Remove generated outputs"
	@echo ""
	@echo "Variables (override with VAR=value):"
	@echo "  PY, PIP, OUT, PAGES, TOPK, JSON, ENCODING, TOKENS_TXT"
	@echo "  TOKENIZER(custom|sentencepiece), WC_FILL_GAPS(0|1), WC_MIN_FONT, WC_MAX_WORDS"

install:
	$(PIP) install --upgrade pip
	$(PIP) install sentencepiece wordcloud

run:
	$(PY) main.py \
		--pages-dir "$(PAGES)" \
		--output-dir "$(OUT)" \
		--tokenizer-backend "$(TOKENIZER)" \
		--text-encoding "$(ENCODING)" \
		$(WC_GAP_FLAG) \
		--wordcloud-min-font-size "$(WC_MIN_FONT)" \
		--wordcloud-max-words "$(WC_MAX_WORDS)" \
		--top-k "$(TOPK)"

run-full:
	$(PY) main.py \
		--pages-dir "$(PAGES)" \
		--output-dir "$(OUT)" \
		--tokenizer-backend "$(TOKENIZER)" \
		--text-encoding "$(ENCODING)" \
		$(WC_GAP_FLAG) \
		--wordcloud-min-font-size "$(WC_MIN_FONT)" \
		--wordcloud-max-words "$(WC_MAX_WORDS)" \
		--top-k "$(TOPK)" \
		--min-count 2 \
		--min-token-len 2 \
		--spm-model-type unigram \
		--spm-vocab-size 8000 \
		--spm-character-coverage 0.9995 \
		--spm-input-sentence-size 1000000 \
		--spm-max-sentencepiece-length 8 \
		--spm-normalization-rule-name nmt_nfkc

run-json:
	$(PY) main.py \
		--pages-dir "$(PAGES)" \
		--output-dir "$(OUT)" \
		--tokenizer-backend "$(TOKENIZER)" \
		--text-encoding "$(ENCODING)" \
		--top-k "$(TOPK)" \
		--json-only

cloud-from-json:
	$(PY) main.py \
		--output-dir "$(OUT)" \
		$(WC_GAP_FLAG) \
		--wordcloud-min-font-size "$(WC_MIN_FONT)" \
		--wordcloud-max-words "$(WC_MAX_WORDS)" \
		--from-json "$(JSON)"

json-to-txt:
	$(PY) main.py \
		--output-dir "$(OUT)" \
		--json-to-txt "$(JSON)" \
		--txt-output "$(TOKENS_TXT)"

clean:
	rm -rf "$(OUT)"
