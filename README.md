# llm-48gb-bench — local LLM benchmark harness (llama.cpp / Windows CUDA)

Measure how far 8B–72B quantized GGUF models go on a 48 GiB GPU.
Public release snapshot of `track2-bench` for the Zenn / note articles.

- GPU used for sample results: NVIDIA RTX A6000 48 GiB (Windows 11, driver 551.61, CUDA 12.4)
- Tool: llama.cpp official Windows CUDA 12.4 build (`llama-bench`, b13642)
- Models: Qwen3-8B / Qwen3-32B / Llama-3.3-70B (Q4_K_M / Q3_K_M) / Qwen2.5-72B (Q4_K_M)

## Requirements

- Windows 11, NVIDIA driver with CUDA 12.4, Python 3.10+, `curl`
- Free disk: ~63 GiB (core preset) / ~139 GiB (full preset) + ~0.8 GB tools
- Internet connection to Hugging Face and GitHub

## Quick start

```powershell
python bench.py setup                  # download llama.cpp official CUDA 12.4 build (~760 MB)
python bench.py download --preset core # 3 models (~63 GiB, resumable)
python bench.py run --preset core      # wait for idle GPU, run llama-bench, update report
# or: --preset full  -> 5 models (~139 GiB)
```

Results:

- `results/results.md` — Markdown table (tok/s, verdict)
- `results/results.csv` — CSV summary (means, stddev, status)
- `results/runs.jsonl` — raw records (per-test averages, GPU samples)
- `results/sysinfo.json` — GPU / CPU / RAM / llama.cpp build

Additional commands:

```powershell
python bench.py report                 # rebuild report from results/runs.jsonl
python bench.py status                 # GPU state, model presence, last benchmark status
python bench.py run --ids qwen3-8b-q4km --no-wait
```

## Benchmark method

- Full GPU offload: `-ngl 99`, Flash Attention on (`-fa on`), f16 KV cache
- Tests: `pp512` + `tg128` (main) and `pp4096` (long context) in separate processes
  so an OOM on pp4096 keeps pp512 / tg128 results
- `-r 3` repetitions (llama-bench reports average and stddev)
- Before running, waits until GPU util <= 15 % and VRAM used <= 3000 MiB for 20 s
  (avoids contention with other GPU jobs such as Ollama)
- Samples GPU utilization / VRAM / temperature / power every second during each test

## Sample results (RTX A6000 48 GiB, 2026-12-23)

| Model | Quant | Weights | pp512 (tok/s) | pp4096 (tok/s) | tg128 (tok/s) | Max VRAM | Headroom | Verdict |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B-Instruct | Q4_K_M | 4.68 GiB | 4,962.65 | 4,760.62 | 122.13 | 6,209 MiB | 42,931 MiB | OK |
| Qwen3-32B | Q4_K_M | 18.40 GiB | 1,300.49 | 1,225.28 | 32.66 | 20,639 MiB | 28,501 MiB | OK |
| Llama-3.3-70B-Instruct | Q4_K_M | 39.59 GiB | 604.09 | 574.56 | 15.75 | 42,407 MiB | 6,733 MiB | OK |
| Llama-3.3-70B-Instruct | Q3_K_M | 31.91 GiB | 615.88 | 576.72 | 18.68 | 34,716 MiB | 14,424 MiB | OK |
| Qwen2.5-72B-Instruct | Q4_K_M | 44.15 GiB | 598.02 | 566.08 | 13.84 | 47,066 MiB | 2,074 MiB | OK |

Raw files: `sample-results.md`, `sample-results.csv`.
Your numbers will vary with driver, llama.cpp build, thermals and desktop load.

## Models

| id | Model | Quant | Repo |
|---|---|---|---|
| `qwen3-8b-q4km` | Qwen3-8B-Instruct | Q4_K_M | Qwen/Qwen3-8B-GGUF |
| `qwen3-32b-q4km` | Qwen3-32B | Q4_K_M | Qwen/Qwen3-32B-GGUF |
| `llama33-70b-q4km` | Llama-3.3-70B-Instruct | Q4_K_M | bartowski/Llama-3.3-70B-Instruct-GGUF |
| `llama33-70b-q3km` | Llama-3.3-70B-Instruct | Q3_K_M | bartowski/Llama-3.3-70B-Instruct-GGUF |
| `qwen25-72b-q4km` | Qwen2.5-72B-Instruct | Q4_K_M | bartowski/Qwen2.5-72B-Instruct-GGUF |

Model weights are downloaded at runtime and are **not** included in this repository.
Each model is governed by its own license — check the model card.

## Articles

- Zenn: https://zenn.dev/aifacwac/articles/c408e1a86666f4
- note (paid, detailed data & troubleshooting): https://note.com/ai_dreamer/n/n79bba2f58baa

## License

Code in this repository is released under the MIT License (see `LICENSE`).
llama.cpp is a separate project by ggml-org; its binaries are downloaded by `setup`.
