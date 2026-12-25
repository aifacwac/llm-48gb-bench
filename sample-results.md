# Benchmark results

- GPU: NVIDIA RTX A6000, 551.61, 49140 MiB, 300.00 W
- CPU / RAM: 13th Gen Intel(R) Core(TM) i7-13700KF / 63.8 GB
- llama.cpp: version: 1.2.0-dev (build 13642, commit b580dc116)
- 計測条件: prompt=[512, 4096] tokens, gen=128 tokens, reps=3, -ngl 99, -fa on, threads=8
- 集計日時: 2026-12-23T19:29:00+09:00

| モデル | 量子化 | 重みサイズ (GiB) | GPU layers | PP512 (tok/s) | PP4096 (tok/s) | TG128 (tok/s) | 判定 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B-Instruct | Q4_K_M | 4.7 GiB | 99 | 4,962.65 | 4,760.62 | 122.13 | OK |
| Qwen3-32B | Q4_K_M | 18.4 GiB | 99 | 1,300.49 | 1,225.28 | 32.66 | OK |
| Llama-3.3-70B-Instruct | Q4_K_M | 39.6 GiB | 99 | 604.09 | 574.56 | 15.75 | OK |
| Llama-3.3-70B-Instruct | Q3_K_M | 31.9 GiB | 99 | 615.88 | 576.72 | 18.68 | OK |
| Qwen2.5-72B-Instruct | Q4_K_M | 44.2 GiB | 99 | 598.02 | 566.08 | 13.84 | OK |
