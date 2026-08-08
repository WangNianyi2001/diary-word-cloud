# 日记词云

一个基于 Python 的中文日记词频与词云小工具。

特点：

- 支持两种分词后端：
	- 自定义统计分词（默认）
	- SentencePiece 外源分词
- 支持批量读取 `pages/` 下数千篇 txt。
- 输出前 500 词频 JSON。
- 输出词云图。
- 支持从已有 JSON 直接生成词云。
- 支持从 JSON 导出逗号分隔 token 文本。
- 长任务支持进度条和 ETA 行内刷新。

## 目录结构

```text
日记词云/
  main.py
  Makefile
  pages/        # 日记 txt 文件目录
  output/       # 运行产物目录（默认）
```

## 环境要求

- Python 3.10+
- Windows / macOS / Linux

## 安装依赖

```bash
make install
```

## 常用命令

### 1) 全流程：分词 + JSON + 词云

```bash
make run
```

### 2) 全流程（显式参数版）

```bash
make run-full
```

### 3) 只输出 JSON

```bash
make run-json
```

### 4) 使用已有 JSON 直接生成词云

```bash
make cloud-from-json
```

### 5) 从 JSON 导出 token 文本（半角逗号分隔）

```bash
make json-to-txt
```

## 常用可调参数（Makefile 变量）

```text
TOKENIZER   分词后端：custom 或 sentencepiece（默认 custom）
ENCODING    输入文本编码（默认 utf-16-le）
TOPK        输出词频数量（默认 500）
OUT         输出目录（默认 output）
JSON        词频 JSON 路径（默认 output/top500.json）
TOKENS_TXT  token 文本路径（默认 output/tokens.txt）
WC_FILL_GAPS 词云是否允许小词填缝（0/1，默认 0）
WC_MIN_FONT 词云最小字号（默认 18）
WC_MAX_WORDS 词云最多词数（默认 500）
```

示例：

```bash
# 用 SentencePiece 跑全流程
make run TOKENIZER=sentencepiece

# 开启词云填缝
make cloud-from-json WC_FILL_GAPS=1 WC_MIN_FONT=4

# 指定文本编码
make run ENCODING=utf-16-le
```

## 输出文件

默认在 `output/` 目录下：

- `top500.json`：前 500 词频
- `wordcloud.png`：词云图
- `tokens.txt`：逗号分隔 token（执行 json-to-txt 后生成）
- `run_meta.json`：运行参数与统计信息
- `diary_model.custom.json` 或 `*.model`：分词模型文件

## 上传 GitHub 建议

- `pages/` 是你的私有日记数据，建议不要上传。
- `output/` 是生成物，建议不要上传。
- 如需公开示例，可手动放一个脱敏后的小样本目录。
