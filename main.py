from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm
from wordcloud import WordCloud


PUNCT_OR_SPACE_RE = re.compile(r"^[\W_]+$", re.UNICODE)
PURE_DIGITS_RE = re.compile(r"^\d+$")
CHUNK_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")


def format_seconds(seconds: float) -> str:
	if not math.isfinite(seconds) or seconds < 0:
		return "estimating"
	sec = int(seconds)
	h = sec // 3600
	m = (sec % 3600) // 60
	s = sec % 60
	return f"{h:02d}:{m:02d}:{s:02d}"


class ProgressLine:
	def __init__(self, total: int, width: int = 28) -> None:
		self.total = max(total, 1)
		self.width = max(width, 10)
		self.last_render_at = 0.0
		self.last_count = 0
		self.smoothed_rate = 0.0
		self.alpha = 0.2
		self.last_line_len = 0

	def _bar(self, ratio: float) -> str:
		done = int(ratio * self.width)
		done = min(max(done, 0), self.width)
		return "#" * done + "-" * (self.width - done)

	def _truncate_to_terminal(self, line: str) -> str:
		columns = shutil.get_terminal_size((120, 20)).columns
		max_len = max(columns - 1, 40)
		if len(line) <= max_len:
			return line
		if max_len <= 1:
			return line[:max_len]
		return line[: max_len - 1] + "…"

	def update(self, current: int, stage: str, extra: str = "") -> None:
		now = time.time()
		current = min(max(current, 0), self.total)
		ratio = current / self.total

		dt = now - self.last_render_at
		if self.last_render_at > 0 and dt > 0:
			inst_rate = (current - self.last_count) / dt
			if self.smoothed_rate <= 0:
				self.smoothed_rate = inst_rate
			else:
				self.smoothed_rate = self.alpha * inst_rate + (1 - self.alpha) * self.smoothed_rate

		eta = float("inf")
		if self.smoothed_rate > 0:
			eta = (self.total - current) / self.smoothed_rate

		bar = self._bar(ratio)
		percent = ratio * 100
		rate_text = f"{self.smoothed_rate:7.2f}/s" if self.smoothed_rate > 0 else "   --.-/s"
		line = (
			f"[{bar}] {percent:6.2f}% {current}/{self.total} | "
			f"ETA {format_seconds(eta)} | {rate_text} | {stage}"
		)
		if extra:
			line += f" | {extra}"
		line = self._truncate_to_terminal(line)

		pad = max(self.last_line_len - len(line), 0)
		sys.stdout.write("\r" + line + (" " * pad))
		sys.stdout.flush()

		self.last_line_len = len(line)
		self.last_render_at = now
		self.last_count = current

	def finish(self, stage: str) -> None:
		self.update(self.total, stage)
		sys.stdout.write("\n")
		sys.stdout.flush()
		self.last_line_len = 0


@dataclass
class TokenizerConfig:
	model_type: str = "unigram"
	vocab_size: int = 8000
	character_coverage: float = 0.9995
	input_sentence_size: int = 1000000
	shuffle_input_sentence: bool = True
	max_sentencepiece_length: int = 8
	split_by_unicode_script: bool = True
	split_by_whitespace: bool = False
	split_digits: bool = True
	normalization_rule_name: str = "nmt_nfkc"
	random_seed: int = 42
	train_extremely_large_corpus: bool = False
	hard_vocab_limit: bool = False
	nbest_size: int = 1
	alpha: float = 0.1
	enable_sampling: bool = False
	custom_max_word_len: int = 6
	custom_min_count: int = 3
	custom_min_pmi: float = 4.0
	custom_min_entropy: float = 1.0
	custom_token_penalty: float = 1.0
	custom_prob_weight: float = 1.0
	custom_single_char_penalty: float = 1.25
	custom_single_char_rarity_weight: float = 0.6


@dataclass
class PipelineConfig:
	pages_dir: Path
	output_dir: Path
	top_k: int = 500
	min_count: int = 2
	min_token_len: int = 2
	exclude_pure_digits: bool = True
	text_encoding: str = "utf-8"
	tokenizer_backend: str = "custom"
	model_prefix: str = "diary_model"
	model_path: Path | None = None
	json_only: bool = False
	from_json: Path | None = None
	json_to_txt: Path | None = None
	txt_output: Path | None = None
	wordcloud_fill_gaps: bool = False
	wordcloud_min_font_size: int = 18
	wordcloud_max_words: int = 500


class TokenizerBackend(ABC):
	def __init__(self, config: TokenizerConfig) -> None:
		self.config = config

	@abstractmethod
	def train(self, corpus_path: Path, model_prefix: Path) -> Path:
		pass

	@abstractmethod
	def load(self, model_path: Path) -> None:
		pass

	@abstractmethod
	def tokenize(self, text: str) -> list[str]:
		pass

	def tokenize_batch(self, texts: Sequence[str]) -> Iterable[list[str]]:
		for text in texts:
			yield self.tokenize(text)


class SentencePieceTokenizer(TokenizerBackend):
	def __init__(self, config: TokenizerConfig) -> None:
		super().__init__(config)
		self.processor = spm.SentencePieceProcessor()

	def train(self, corpus_path: Path, model_prefix: Path) -> Path:
		cmd = (
			f"--input={corpus_path} "
			f"--model_prefix={model_prefix} "
			f"--model_type={self.config.model_type} "
			f"--vocab_size={self.config.vocab_size} "
			f"--character_coverage={self.config.character_coverage} "
			f"--input_sentence_size={self.config.input_sentence_size} "
			f"--shuffle_input_sentence={'true' if self.config.shuffle_input_sentence else 'false'} "
			f"--max_sentencepiece_length={self.config.max_sentencepiece_length} "
			f"--split_by_unicode_script={'true' if self.config.split_by_unicode_script else 'false'} "
			f"--split_by_whitespace={'true' if self.config.split_by_whitespace else 'false'} "
			f"--split_digits={'true' if self.config.split_digits else 'false'} "
			f"--normalization_rule_name={self.config.normalization_rule_name} "
			f"--seed_sentencepiece_size={self.config.vocab_size * 2} "
			f"--train_extremely_large_corpus={'true' if self.config.train_extremely_large_corpus else 'false'} "
			f"--hard_vocab_limit={'true' if self.config.hard_vocab_limit else 'false'} "
			"--minloglevel=2"
		)
		spm.SentencePieceTrainer.Train(cmd)
		return model_prefix.with_suffix(".model")

	def load(self, model_path: Path) -> None:
		ok = self.processor.load(str(model_path))
		if not ok:
			raise RuntimeError(f"failed to load sentencepiece model: {model_path}")

	def tokenize(self, text: str) -> list[str]:
		if self.config.enable_sampling:
			pieces = self.processor.encode(
				text,
				out_type=str,
				enable_sampling=True,
				nbest_size=self.config.nbest_size,
				alpha=self.config.alpha,
			)
		else:
			pieces = self.processor.encode(text, out_type=str)

		normalized = []
		for piece in pieces:
			token = piece.replace("▁", "").strip()
			if token:
				normalized.append(token)
		return normalized


class CustomStatTokenizer(TokenizerBackend):
	def __init__(self, config: TokenizerConfig) -> None:
		super().__init__(config)
		self.max_word_len = max(2, config.custom_max_word_len)
		self.vocab: set[str] = set()
		self.word_freq: dict[str, int] = {}
		self.total_word_freq: int = 0
		self.single_char_rarity: dict[str, float] = {}
		self.default_rarity = 1.0

	def _iter_chunks(self, text: str) -> Iterable[str]:
		for m in CHUNK_RE.finditer(text):
			yield m.group(0)

	def _iter_chunks_from_corpus(self, corpus_path: Path) -> Iterable[str]:
		with corpus_path.open("r", encoding="utf-8") as f:
			for line in f:
				for chunk in self._iter_chunks(line):
					yield chunk

	def _ngram_count_pass(self, corpus_path: Path) -> tuple[list[Counter[str]], list[int], int]:
		counters = [Counter() for _ in range(self.max_word_len + 1)]
		totals = [0 for _ in range(self.max_word_len + 1)]
		chunks = list(self._iter_chunks_from_corpus(corpus_path))
		progress = ProgressLine(max(1, len(chunks)))
		for idx, chunk in enumerate(chunks, start=1):
			n = len(chunk)
			for i in range(n):
				max_l = min(self.max_word_len, n - i)
				for l in range(1, max_l + 1):
					w = chunk[i : i + l]
					counters[l][w] += 1
					totals[l] += 1
			progress.update(idx, "Custom train pass1", extra="count ngrams")
		progress.finish("Custom train pass1 done")
		return counters, totals, len(chunks)

	def _min_pmi(self, word: str, counters: Sequence[Counter[str]], totals: Sequence[int]) -> float:
		wl = len(word)
		cw = counters[wl][word]
		if cw <= 0 or totals[wl] <= 0:
			return float("-inf")
		pw = cw / totals[wl]
		best = float("inf")
		for k in range(1, wl):
			l = word[:k]
			r = word[k:]
			cl = counters[k][l]
			cr = counters[wl - k][r]
			if cl <= 0 or cr <= 0 or totals[k] <= 0 or totals[wl - k] <= 0:
				continue
			pl = cl / totals[k]
			pr = cr / totals[wl - k]
			pmi = math.log2(max(pw / (pl * pr), 1e-12))
			if pmi < best:
				best = pmi
		if best == float("inf"):
			return float("-inf")
		return best

	def _entropy(self, counter: Counter[str]) -> float:
		total = sum(counter.values())
		if total <= 0:
			return 0.0
		h = 0.0
		for c in counter.values():
			p = c / total
			h -= p * math.log2(max(p, 1e-12))
		return h

	def _build_candidates(
		self,
		counters: Sequence[Counter[str]],
		totals: Sequence[int],
	) -> set[str]:
		candidates: set[str] = set(counters[1].keys())
		for l in range(2, self.max_word_len + 1):
			for word, cnt in counters[l].items():
				if cnt < self.config.custom_min_count:
					continue
				if self._min_pmi(word, counters, totals) >= self.config.custom_min_pmi:
					candidates.add(word)
		return candidates

	def _neighbor_entropy_filter(self, corpus_path: Path, candidates: set[str]) -> set[str]:
		left_neighbors: dict[str, Counter[str]] = {}
		right_neighbors: dict[str, Counter[str]] = {}
		multi_candidates = {w for w in candidates if len(w) > 1}
		chunks = list(self._iter_chunks_from_corpus(corpus_path))
		progress = ProgressLine(max(1, len(chunks)))
		for idx, chunk in enumerate(chunks, start=1):
			n = len(chunk)
			for i in range(n):
				max_l = min(self.max_word_len, n - i)
				for l in range(2, max_l + 1):
					w = chunk[i : i + l]
					if w not in multi_candidates:
						continue
					if i > 0:
						left_neighbors.setdefault(w, Counter())[chunk[i - 1]] += 1
					if i + l < n:
						right_neighbors.setdefault(w, Counter())[chunk[i + l]] += 1
			progress.update(idx, "Custom train pass2", extra="entropy filter")
		progress.finish("Custom train pass2 done")

		final_vocab = {w for w in candidates if len(w) == 1}
		for w in multi_candidates:
			hl = self._entropy(left_neighbors.get(w, Counter()))
			hr = self._entropy(right_neighbors.get(w, Counter()))
			if min(hl, hr) >= self.config.custom_min_entropy:
				final_vocab.add(w)
		return final_vocab

	def _calc_single_char_rarity(self, unigram_counter: Counter[str], unigram_total: int) -> None:
		rarity: dict[str, float] = {}
		for ch, cnt in unigram_counter.items():
			p = cnt / max(unigram_total, 1)
			rarity[ch] = -math.log(max(p, 1e-12))
		if rarity:
			values = sorted(rarity.values())
			self.default_rarity = values[len(values) // 2]
		else:
			self.default_rarity = 1.0
		self.single_char_rarity = rarity

	def train(self, corpus_path: Path, model_prefix: Path) -> Path:
		counters, totals, chunk_count = self._ngram_count_pass(corpus_path)
		if chunk_count == 0:
			raise RuntimeError("no valid chunks found for custom tokenizer training")

		candidates = self._build_candidates(counters, totals)
		self.vocab = self._neighbor_entropy_filter(corpus_path, candidates)
		self.word_freq = {}
		for w in self.vocab:
			self.word_freq[w] = counters[len(w)][w]
		self.total_word_freq = sum(self.word_freq.values())
		self._calc_single_char_rarity(counters[1], totals[1])

		model_path = model_prefix.with_suffix(".custom.json")
		model_payload = {
			"type": "custom_stat",
			"max_word_len": self.max_word_len,
			"vocab": sorted(self.vocab),
			"word_freq": self.word_freq,
			"total_word_freq": self.total_word_freq,
			"single_char_rarity": self.single_char_rarity,
			"default_rarity": self.default_rarity,
			"config": {
				"custom_min_count": self.config.custom_min_count,
				"custom_min_pmi": self.config.custom_min_pmi,
				"custom_min_entropy": self.config.custom_min_entropy,
				"custom_token_penalty": self.config.custom_token_penalty,
				"custom_prob_weight": self.config.custom_prob_weight,
				"custom_single_char_penalty": self.config.custom_single_char_penalty,
				"custom_single_char_rarity_weight": self.config.custom_single_char_rarity_weight,
			},
		}
		model_path.write_text(json.dumps(model_payload, ensure_ascii=False), encoding="utf-8")
		return model_path

	def load(self, model_path: Path) -> None:
		payload = json.loads(model_path.read_text(encoding="utf-8"))
		self.max_word_len = int(payload["max_word_len"])
		self.vocab = set(payload["vocab"])
		self.word_freq = {str(k): int(v) for k, v in payload["word_freq"].items()}
		self.total_word_freq = int(payload.get("total_word_freq", sum(self.word_freq.values())))
		raw_rarity = payload.get("single_char_rarity", {})
		self.single_char_rarity = {str(k): float(v) for k, v in raw_rarity.items()}
		self.default_rarity = float(payload.get("default_rarity", 1.0))

	def _token_cost(self, token: str) -> float:
		freq = self.word_freq.get(token, 0)
		vocab_size = max(len(self.vocab), 1)
		p = (freq + 1) / (self.total_word_freq + vocab_size)
		cost = self.config.custom_token_penalty + self.config.custom_prob_weight * (-math.log(p))
		if len(token) == 1:
			rarity = self.single_char_rarity.get(token, self.default_rarity)
			cost += self.config.custom_single_char_penalty
			cost += self.config.custom_single_char_rarity_weight * rarity
		return cost

	def _segment_chunk(self, chunk: str) -> list[str]:
		n = len(chunk)
		dp = [float("inf")] * (n + 1)
		next_len = [1] * n
		dp[n] = 0.0

		for i in range(n - 1, -1, -1):
			best_cost = float("inf")
			best_l = 1
			max_l = min(self.max_word_len, n - i)
			for l in range(1, max_l + 1):
				token = chunk[i : i + l]
				if l > 1 and token not in self.vocab:
					continue
				cost = self._token_cost(token) + dp[i + l]
				if cost < best_cost:
					best_cost = cost
					best_l = l
			dp[i] = best_cost
			next_len[i] = best_l

		out = []
		i = 0
		while i < n:
			l = next_len[i]
			out.append(chunk[i : i + l])
			i += l
		return out

	def tokenize(self, text: str) -> list[str]:
		result: list[str] = []
		last = 0
		for m in CHUNK_RE.finditer(text):
			if m.start() > last:
				last = m.end()
			chunk = m.group(0)
			if not chunk:
				continue
			result.extend(self._segment_chunk(chunk))
			last = m.end()
		return result


def create_tokenizer(backend: str, config: TokenizerConfig) -> TokenizerBackend:
	if backend == "sentencepiece":
		return SentencePieceTokenizer(config)
	if backend == "custom":
		return CustomStatTokenizer(config)
	raise ValueError(f"unsupported tokenizer backend: {backend}")


def discover_text_files(pages_dir: Path) -> list[Path]:
	if not pages_dir.exists() or not pages_dir.is_dir():
		raise FileNotFoundError(f"pages directory not found: {pages_dir}")
	files = sorted(pages_dir.rglob("*.txt"))
	if not files:
		raise FileNotFoundError(f"no .txt files found under: {pages_dir}")
	return files


def read_text_with_fallback(path: Path, preferred_encoding: str) -> str:
	encodings = [preferred_encoding, "utf-8", "utf-8-sig", "utf-16-le", "gb18030"]
	seen: set[str] = set()
	ordered = []
	for enc in encodings:
		normalized = enc.strip().lower()
		if normalized and normalized not in seen:
			seen.add(normalized)
			ordered.append(normalized)

	for enc in ordered:
		try:
			return path.read_text(encoding=enc)
		except UnicodeDecodeError:
			continue
	return path.read_text(encoding="utf-8", errors="ignore")


def should_keep_token(token: str, cfg: PipelineConfig) -> bool:
	token = token.strip()
	if not token:
		return False
	if len(token) < cfg.min_token_len:
		return False
	if PUNCT_OR_SPACE_RE.match(token):
		return False
	if cfg.exclude_pure_digits and PURE_DIGITS_RE.match(token):
		return False
	return True


def build_training_corpus(
	files: Sequence[Path], output_dir: Path, preferred_encoding: str, progress: ProgressLine
) -> Path:
	corpus_path = output_dir / "training_corpus.txt"
	with corpus_path.open("w", encoding="utf-8") as out:
		for idx, file_path in enumerate(files, start=1):
			text = read_text_with_fallback(file_path, preferred_encoding=preferred_encoding)
			text = text.replace("\x00", " ").strip()
			if text:
				out.write(text)
				out.write("\n")
			progress.update(idx, "Reading corpus", extra=file_path.name)
	progress.finish("Reading corpus done")
	return corpus_path


def count_tokens(
	files: Sequence[Path], tokenizer: TokenizerBackend, cfg: PipelineConfig, progress: ProgressLine
) -> Counter[str]:
	counts: Counter[str] = Counter()
	for idx, file_path in enumerate(files, start=1):
		text = read_text_with_fallback(file_path, cfg.text_encoding)
		tokens = tokenizer.tokenize(text)
		for token in tokens:
			if should_keep_token(token, cfg):
				counts[token] += 1
		progress.update(idx, "Tokenizing", extra=file_path.name)

	progress.finish("Tokenizing done")

	if cfg.min_count > 1:
		counts = Counter({k: v for k, v in counts.items() if v >= cfg.min_count})
	return counts


def find_chinese_font() -> str | None:
	candidates = [
		Path("C:/Windows/Fonts/msyh.ttc"),
		Path("C:/Windows/Fonts/msyh.ttf"),
		Path("C:/Windows/Fonts/simhei.ttf"),
		Path("C:/Windows/Fonts/simsun.ttc"),
	]
	for font in candidates:
		if font.exists():
			return str(font)
	return None


def write_topk_json(counter: Counter[str], top_k: int, out_path: Path) -> list[tuple[str, int]]:
	top_items = counter.most_common(top_k)
	payload = {
		"top_k": top_k,
		"generated_at": int(time.time()),
		"items": [{"token": token, "count": count} for token, count in top_items],
	}
	out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
	return top_items


def load_topk_json(json_path: Path) -> list[tuple[str, int]]:
	payload = json.loads(json_path.read_text(encoding="utf-8"))
	items = payload.get("items", [])
	top_items: list[tuple[str, int]] = []
	for item in items:
		token = str(item.get("token", "")).strip()
		count = int(item.get("count", 0))
		if token and count > 0:
			top_items.append((token, count))
	return top_items


def write_tokens_txt(tokens: Sequence[str], out_path: Path) -> None:
	out_path.parent.mkdir(parents=True, exist_ok=True)
	content = ",".join(tokens)
	out_path.write_text(content, encoding="utf-8")


def draw_wordcloud(
	freq_items: Sequence[tuple[str, int]],
	out_path: Path,
	font_path: str | None,
	fill_gaps: bool,
	min_font_size: int,
	max_words: int,
) -> None:
	frequencies = {token: count for token, count in freq_items}
	wc = WordCloud(
		width=1600,
		height=900,
		background_color="white",
		font_path=font_path,
		collocations=False,
		repeat=fill_gaps,
		min_font_size=max(4, min_font_size),
		max_words=max(1, max_words),
	)
	wc.generate_from_frequencies(frequencies)
	wc.to_file(str(out_path))


def parse_args() -> tuple[PipelineConfig, TokenizerConfig]:
	parser = argparse.ArgumentParser(description="Build word frequency and wordcloud from diary pages.")

	parser.add_argument("--pages-dir", type=Path, default=Path("pages"))
	parser.add_argument("--output-dir", type=Path, default=Path("output"))
	parser.add_argument("--top-k", type=int, default=500)
	parser.add_argument("--min-count", type=int, default=2)
	parser.add_argument("--min-token-len", type=int, default=2)
	parser.add_argument("--text-encoding", default="utf-8")
	parser.add_argument("--keep-pure-digits", action="store_true")
	parser.add_argument("--tokenizer-backend", choices=["custom", "sentencepiece"], default="custom")
	parser.add_argument("--model-prefix", default="diary_model")
	parser.add_argument("--model-path", type=Path, default=None)
	parser.add_argument("--json-only", action="store_true")
	parser.add_argument("--from-json", type=Path, default=None)
	parser.add_argument("--json-to-txt", type=Path, default=None)
	parser.add_argument("--txt-output", type=Path, default=None)
	parser.add_argument("--wordcloud-fill-gaps", action="store_true")
	parser.add_argument("--wordcloud-min-font-size", type=int, default=None)
	parser.add_argument("--wordcloud-max-words", type=int, default=500)

	parser.add_argument("--spm-model-type", default="unigram")
	parser.add_argument("--spm-vocab-size", type=int, default=8000)
	parser.add_argument("--spm-character-coverage", type=float, default=0.9995)
	parser.add_argument("--spm-input-sentence-size", type=int, default=1000000)
	parser.add_argument("--spm-shuffle-input-sentence", action="store_true", default=True)
	parser.add_argument("--no-spm-shuffle-input-sentence", dest="spm_shuffle_input_sentence", action="store_false")
	parser.add_argument("--spm-max-sentencepiece-length", type=int, default=8)
	parser.add_argument("--spm-split-by-unicode-script", action="store_true", default=True)
	parser.add_argument("--no-spm-split-by-unicode-script", dest="spm_split_by_unicode_script", action="store_false")
	parser.add_argument("--spm-split-by-whitespace", action="store_true", default=False)
	parser.add_argument("--spm-split-digits", action="store_true", default=True)
	parser.add_argument("--no-spm-split-digits", dest="spm_split_digits", action="store_false")
	parser.add_argument("--spm-normalization-rule-name", default="nmt_nfkc")
	parser.add_argument("--spm-random-seed", type=int, default=42)
	parser.add_argument("--spm-train-extremely-large-corpus", action="store_true")
	parser.add_argument("--spm-hard-vocab-limit", action="store_true")
	parser.add_argument("--spm-enable-sampling", action="store_true")
	parser.add_argument("--spm-nbest-size", type=int, default=1)
	parser.add_argument("--spm-alpha", type=float, default=0.1)

	parser.add_argument("--custom-max-word-len", type=int, default=6)
	parser.add_argument("--custom-min-count", type=int, default=3)
	parser.add_argument("--custom-min-pmi", type=float, default=4.0)
	parser.add_argument("--custom-min-entropy", type=float, default=1.0)
	parser.add_argument("--custom-token-penalty", type=float, default=1.0)
	parser.add_argument("--custom-prob-weight", type=float, default=1.0)
	parser.add_argument("--custom-single-char-penalty", type=float, default=1.25)
	parser.add_argument("--custom-single-char-rarity-weight", type=float, default=0.6)

	args = parser.parse_args()

	default_min_font_size = 4 if args.wordcloud_fill_gaps else 18
	wordcloud_min_font_size = args.wordcloud_min_font_size
	if wordcloud_min_font_size is None:
		wordcloud_min_font_size = default_min_font_size

	pipeline_cfg = PipelineConfig(
		pages_dir=args.pages_dir,
		output_dir=args.output_dir,
		top_k=args.top_k,
		min_count=args.min_count,
		min_token_len=args.min_token_len,
		text_encoding=args.text_encoding,
		exclude_pure_digits=not args.keep_pure_digits,
		tokenizer_backend=args.tokenizer_backend,
		model_prefix=args.model_prefix,
		model_path=args.model_path,
		json_only=args.json_only,
		from_json=args.from_json,
		json_to_txt=args.json_to_txt,
		txt_output=args.txt_output,
		wordcloud_fill_gaps=args.wordcloud_fill_gaps,
		wordcloud_min_font_size=wordcloud_min_font_size,
		wordcloud_max_words=args.wordcloud_max_words,
	)

	tokenizer_cfg = TokenizerConfig(
		model_type=args.spm_model_type,
		vocab_size=args.spm_vocab_size,
		character_coverage=args.spm_character_coverage,
		input_sentence_size=args.spm_input_sentence_size,
		shuffle_input_sentence=args.spm_shuffle_input_sentence,
		max_sentencepiece_length=args.spm_max_sentencepiece_length,
		split_by_unicode_script=args.spm_split_by_unicode_script,
		split_by_whitespace=args.spm_split_by_whitespace,
		split_digits=args.spm_split_digits,
		normalization_rule_name=args.spm_normalization_rule_name,
		random_seed=args.spm_random_seed,
		train_extremely_large_corpus=args.spm_train_extremely_large_corpus,
		hard_vocab_limit=args.spm_hard_vocab_limit,
		nbest_size=args.spm_nbest_size,
		alpha=args.spm_alpha,
		enable_sampling=args.spm_enable_sampling,
		custom_max_word_len=args.custom_max_word_len,
		custom_min_count=args.custom_min_count,
		custom_min_pmi=args.custom_min_pmi,
		custom_min_entropy=args.custom_min_entropy,
		custom_token_penalty=args.custom_token_penalty,
		custom_prob_weight=args.custom_prob_weight,
		custom_single_char_penalty=args.custom_single_char_penalty,
		custom_single_char_rarity_weight=args.custom_single_char_rarity_weight,
	)

	return pipeline_cfg, tokenizer_cfg


def save_run_meta(
	output_dir: Path,
	pipeline_cfg: PipelineConfig,
	tokenizer_cfg: TokenizerConfig,
	file_count: int,
	unique_tokens: int,
) -> None:
	meta = {
		"file_count": file_count,
		"unique_tokens": unique_tokens,
		"pipeline": {
			"pages_dir": str(pipeline_cfg.pages_dir),
			"output_dir": str(pipeline_cfg.output_dir),
			"top_k": pipeline_cfg.top_k,
			"min_count": pipeline_cfg.min_count,
			"min_token_len": pipeline_cfg.min_token_len,
			"text_encoding": pipeline_cfg.text_encoding,
			"exclude_pure_digits": pipeline_cfg.exclude_pure_digits,
			"tokenizer_backend": pipeline_cfg.tokenizer_backend,
			"model_prefix": pipeline_cfg.model_prefix,
			"model_path": str(pipeline_cfg.model_path) if pipeline_cfg.model_path else None,
			"json_only": pipeline_cfg.json_only,
			"from_json": str(pipeline_cfg.from_json) if pipeline_cfg.from_json else None,
			"wordcloud_fill_gaps": pipeline_cfg.wordcloud_fill_gaps,
			"wordcloud_min_font_size": pipeline_cfg.wordcloud_min_font_size,
			"wordcloud_max_words": pipeline_cfg.wordcloud_max_words,
		},
		"tokenizer": {
			"model_type": tokenizer_cfg.model_type,
			"vocab_size": tokenizer_cfg.vocab_size,
			"character_coverage": tokenizer_cfg.character_coverage,
			"input_sentence_size": tokenizer_cfg.input_sentence_size,
			"shuffle_input_sentence": tokenizer_cfg.shuffle_input_sentence,
			"max_sentencepiece_length": tokenizer_cfg.max_sentencepiece_length,
			"split_by_unicode_script": tokenizer_cfg.split_by_unicode_script,
			"split_by_whitespace": tokenizer_cfg.split_by_whitespace,
			"split_digits": tokenizer_cfg.split_digits,
			"normalization_rule_name": tokenizer_cfg.normalization_rule_name,
			"random_seed": tokenizer_cfg.random_seed,
			"train_extremely_large_corpus": tokenizer_cfg.train_extremely_large_corpus,
			"hard_vocab_limit": tokenizer_cfg.hard_vocab_limit,
			"enable_sampling": tokenizer_cfg.enable_sampling,
			"nbest_size": tokenizer_cfg.nbest_size,
			"alpha": tokenizer_cfg.alpha,
			"custom_max_word_len": tokenizer_cfg.custom_max_word_len,
			"custom_min_count": tokenizer_cfg.custom_min_count,
			"custom_min_pmi": tokenizer_cfg.custom_min_pmi,
			"custom_min_entropy": tokenizer_cfg.custom_min_entropy,
			"custom_token_penalty": tokenizer_cfg.custom_token_penalty,
			"custom_prob_weight": tokenizer_cfg.custom_prob_weight,
			"custom_single_char_penalty": tokenizer_cfg.custom_single_char_penalty,
			"custom_single_char_rarity_weight": tokenizer_cfg.custom_single_char_rarity_weight,
		},
	}
	(output_dir / "run_meta.json").write_text(
		json.dumps(meta, ensure_ascii=False, indent=2),
		encoding="utf-8",
	)


def main() -> int:
	pipeline_cfg, tokenizer_cfg = parse_args()
	pipeline_cfg.output_dir.mkdir(parents=True, exist_ok=True)

	if pipeline_cfg.from_json:
		json_path = pipeline_cfg.from_json
		if not json_path.exists():
			raise FileNotFoundError(f"top words json not found: {json_path}")
		top_items = load_topk_json(json_path)
		if not top_items:
			raise RuntimeError(f"no valid items found in json: {json_path}")
		font_path = find_chinese_font()
		wordcloud_path = pipeline_cfg.output_dir / "wordcloud.png"
		draw_wordcloud(
			top_items,
			wordcloud_path,
			font_path,
			fill_gaps=pipeline_cfg.wordcloud_fill_gaps,
			min_font_size=pipeline_cfg.wordcloud_min_font_size,
			max_words=pipeline_cfg.wordcloud_max_words,
		)
		print(f"Wordcloud: {wordcloud_path}")
		if not font_path:
			print("Warning: no common Chinese font found, wordcloud may render incorrectly.")
		return 0

	if pipeline_cfg.json_to_txt:
		json_path = pipeline_cfg.json_to_txt
		if not json_path.exists():
			raise FileNotFoundError(f"top words json not found: {json_path}")
		top_items = load_topk_json(json_path)
		tokens = [token for token, _ in top_items]
		txt_path = pipeline_cfg.txt_output or (pipeline_cfg.output_dir / "tokens.txt")
		write_tokens_txt(tokens, txt_path)
		print(f"Tokens TXT: {txt_path}")
		return 0

	files = discover_text_files(pipeline_cfg.pages_dir)
	total_units = len(files) * 2 + 4
	overall = ProgressLine(total_units)
	done_units = 0

	overall.update(done_units, "Preparing")
	tokenizer = create_tokenizer(pipeline_cfg.tokenizer_backend, tokenizer_cfg)

	read_progress = ProgressLine(len(files))
	corpus_path = build_training_corpus(
		files,
		pipeline_cfg.output_dir,
		pipeline_cfg.text_encoding,
		read_progress,
	)
	done_units += len(files)
	overall.update(done_units, "Corpus ready")

	if pipeline_cfg.model_path:
		model_path = pipeline_cfg.model_path
		tokenizer.load(model_path)
		done_units += 1
		overall.update(done_units, "Loaded existing model")
	else:
		model_prefix = pipeline_cfg.output_dir / pipeline_cfg.model_prefix
		overall.update(done_units, f"Training {pipeline_cfg.tokenizer_backend}")
		model_path = tokenizer.train(corpus_path, model_prefix)
		tokenizer.load(model_path)
		done_units += 1
		overall.update(done_units, "Model trained")

	token_progress = ProgressLine(len(files))
	token_counts = count_tokens(files, tokenizer, pipeline_cfg, token_progress)
	done_units += len(files)
	overall.update(done_units, "Token counts ready")

	top500_path = pipeline_cfg.output_dir / "top500.json"
	top_items = write_topk_json(token_counts, pipeline_cfg.top_k, top500_path)
	done_units += 1
	overall.update(done_units, "Wrote top500.json")

	font_path = None
	wordcloud_path = pipeline_cfg.output_dir / "wordcloud.png"
	if not pipeline_cfg.json_only:
		font_path = find_chinese_font()
		draw_wordcloud(
			top_items,
			wordcloud_path,
			font_path,
			fill_gaps=pipeline_cfg.wordcloud_fill_gaps,
			min_font_size=pipeline_cfg.wordcloud_min_font_size,
			max_words=pipeline_cfg.wordcloud_max_words,
		)
		done_units += 1
		overall.update(done_units, "Wrote wordcloud.png")

	save_run_meta(
		pipeline_cfg.output_dir,
		pipeline_cfg,
		tokenizer_cfg,
		file_count=len(files),
		unique_tokens=len(token_counts),
	)
	done_units += 1
	overall.finish("Done")

	print(f"Tokenizer backend: {pipeline_cfg.tokenizer_backend}")
	print(f"Model: {model_path}")
	print(f"Top words JSON: {top500_path}")
	if not pipeline_cfg.json_only:
		print(f"Wordcloud: {wordcloud_path}")
	else:
		print("Wordcloud: skipped (--json-only)")
	print(f"Run meta: {pipeline_cfg.output_dir / 'run_meta.json'}")
	if not pipeline_cfg.json_only and not font_path:
		print("Warning: no common Chinese font found, wordcloud may render incorrectly.")

	return 0


if __name__ == "__main__":
	os.environ.setdefault("PYTHONUTF8", "1")
	sys.exit(main())
