# EvoCode-Agent

Self-evolving local coding & scientific debugging agent built with **vLLM (Qwen3-32B)**, **LangGraph**, **MCP 2.3.0**, **Docker Sandbox**, **Inspect AI**, and an **RRSI-style Evolution Ledger**.

## Benchmark Results (Single 6000D 85GB GPU)

| Version / Model | Dataset | Pass@1 | Avg Steps | Total Tokens | Wasted Tokens | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v0` (`Qwen2.5-Coder-7B`) | 10 tasks | 40.0% | 8.5 | 368,376 | 348,228 (94.5%) | Baseline |
| `v1-R1 / R2` (7B Prompt-only RRSI) | 10 tasks | 20% / 30% | 8.3 / 8.0 | 349k / 416k | 89% / 91% | **REJECTED** |
| `v0_32b` (`Qwen3-32B`, default `<think>`) | 10 tasks | 50.0% | 3.9 | 108,028 | 35,214 (32.6%) | Baseline (32B) |
| `v1_32b` (`Qwen3-32B`, `enable_thinking=false`) | 10 tasks | **90.0%** | 5.9 | **67,155** | **16,580 (24.7%)** | **ACCEPTED** (-52.9% waste) |
| `v1_32b_20` (`Qwen3-32B` + Docker Sandbox) | 20 tasks | **85.0%** | 4.95 | 116,029 | 48,054 (41.4%) | Full Docker Suite |

## Quickstart

```bash
make test           # Run offline unit tests (no GPU required)
make build-sandbox  # Build non-root Docker sandbox image
make eval           # Run 20-task Inspect AI evaluation inside Docker
```
