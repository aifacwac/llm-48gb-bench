#!/usr/bin/env python3
"""Local LLM benchmark harness for RTX A6000 48GB (llama.cpp llama-bench).

Subcommands:
  setup      install llama.cpp official Windows CUDA build if missing
  download   download GGUF models from Hugging Face (resumable) -> ../models
  run        wait for GPU idle, run llama-bench per model, append results/runs.jsonl
  report     build results/results.md + results.csv and inject table into the article
  status     show GPU state, downloaded models, and recorded runs
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
TOOLS = (ROOT / CFG["llama_cpp"]["dir"]).resolve()
BENCH_EXE = TOOLS / "llama-bench.exe"
MODELS_DIR = (ROOT / CFG["paths"]["models_dir"]).resolve()
RESULTS_DIR = (ROOT / CFG["paths"]["results_dir"]).resolve()
ARTICLE = (ROOT / CFG["paths"]["article"]).resolve()
RUNS = RESULTS_DIR / "runs.jsonl"
SYSINFO = RESULTS_DIR / "sysinfo.json"

try:  # make Japanese output safe in any console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sh(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
    )


def gpu_stats() -> dict | None:
    try:
        p = sh(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            timeout=15,
        )
    except Exception:
        return None
    if p.returncode != 0 or not p.stdout.strip():
        return None
    parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]

    def num(x: str):
        m = re.search(r"-?\d+(?:\.\d+)?", x)
        return float(m.group()) if m else None

    vals = [num(x) for x in parts]
    return {
        "util": vals[0],
        "mem_used_mb": vals[1],
        "mem_total_mb": vals[2],
        "temp_c": vals[3],
        "power_w": vals[4] if len(vals) > 4 else None,
    }


def sysinfo() -> dict:
    gpu = sh(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"]
    ).stdout.strip()
    v = sh([str(BENCH_EXE), "--version"])
    ver_lines = [l.strip() for l in (v.stdout + "\n" + v.stderr).splitlines() if l.strip()]
    ver = next((l for l in ver_lines if l.lower().startswith("version")), ver_lines[-1] if ver_lines else "")
    cpu = sh(
        ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
    ).stdout.strip()
    ram = sh(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)",
        ]
    ).stdout.strip()
    return {
        "captured_at": now(),
        "gpu": gpu,
        "llama_cpp_version": ver,
        "cpu": cpu,
        "ram_gb": ram,
        "os": sys.platform,
        "bench_exe": str(BENCH_EXE),
    }


def ensure_results() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- setup
def cmd_setup(_args) -> int:
    rel = CFG["llama_cpp"]
    if BENCH_EXE.exists():
        info = sysinfo()
        print("[ok] llama-bench already installed:", info["llama_cpp_version"])
        return 0
    TOOLS.mkdir(parents=True, exist_ok=True)
    dl = TOOLS / "_dl"
    dl.mkdir(exist_ok=True)
    for asset in rel["assets"]:
        z = dl / asset
        if not z.exists():
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{rel['tag']}/{asset}"
            print("[get]", url)
            rc = subprocess.run(["curl.exe", "-L", "--fail", "--retry", "3", "-sS", "-o", str(z), url]).returncode
            if rc != 0:
                print("[FAIL] download failed:", asset)
                return 1
        rc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", f"Expand-Archive -Path '{z}' -DestinationPath '{TOOLS}' -Force"]
        ).returncode
        if rc != 0:
            print("[FAIL] extract failed:", asset)
            return 1
    print("[ok] installed to", TOOLS)
    return 0


# ------------------------------------------------------------------------ download
def select_models(args) -> list[dict]:
    models = CFG["models"]
    ids = getattr(args, "ids", None)
    if ids:
        id_list = [s.strip() for s in ids.split(",") if s.strip()] if isinstance(ids, str) else list(ids)
        by = {m["id"]: m for m in models}
        missing = [i for i in id_list if i not in by]
        if missing:
            raise SystemExit(f"unknown model id(s): {missing}; available: {list(by)}")
        return [by[i] for i in id_list]
    preset = getattr(args, "preset", None) or CFG["bench"].get("default_preset", "core")
    if preset == "all":
        return models
    chosen = [m for m in models if preset in m.get("presets", [])]
    if not chosen:
        raise SystemExit(f"no models in preset '{preset}'")
    return chosen


def hf_size(repo: str, file: str) -> int | None:
    url = f"https://huggingface.co/api/models/{repo}/tree/main"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            tree = json.loads(r.read().decode("utf-8"))
        for e in tree:
            if e.get("path") == file:
                return int(e["size"])
    except Exception as e:  # noqa: BLE001
        print("  warn: HF size lookup failed:", e)
    return None


def download_one(m: dict) -> bool:
    path = MODELS_DIR / m["file"]
    expected = hf_size(m["repo"], m["file"])
    if path.exists():
        got = path.stat().st_size
        if expected is None or got == expected:
            print(f"[skip] {m['id']}: already present ({got / 2**30:.2f} GiB)")
            return True
        print(f"[warn] {m['id']}: size mismatch on disk ({got} vs {expected}); re-downloading")
        path.unlink()
    url = f"https://huggingface.co/{m['repo']}/resolve/main/{m['file']}"
    part = path.with_name(path.name + ".part")
    exp_s = f"{expected / 2**30:.2f} GiB" if expected else "unknown size"
    before = part.stat().st_size if part.exists() else 0
    if before:
        print(f"[resume] {m['id']}: {before / 2**30:.2f} GiB already in .part", flush=True)
    print(f"[get ] {m['id']}: {m['repo']}/{m['file']} -> {path} ({exp_s})", flush=True)
    t0 = time.time()
    rc = 1
    # Outer retry loop: curl's own --retry does not cover every transient TLS
    # error (e.g. exit 56 "schannel: ... close_notify" on long downloads).
    # Each attempt resumes from the existing .part file with -C -.
    for attempt in range(1, 7):
        rc = subprocess.run(
            [
                "curl.exe", "-L", "--fail", "--retry", "3", "--retry-delay", "5",
                "--no-progress-meter", "-C", "-", "-o", str(part), url,
            ]
        ).returncode
        if rc == 0:
            break
        have = part.stat().st_size if part.exists() else 0
        print(
            f"[retry] {m['id']}: curl rc={rc} (attempt {attempt}/6, have {have / 2**30:.2f} GiB); resume in 10s",
            flush=True,
        )
        time.sleep(10)
    if rc != 0:
        print(f"[FAIL] {m['id']}: curl rc={rc} after retries", flush=True)
        return False
    got = part.stat().st_size
    if expected is not None and got != expected:
        print(f"[FAIL] {m['id']}: size mismatch got={got} expected={expected}", flush=True)
        return False
    part.replace(path)
    dt = max(time.time() - t0, 1)
    gained = max(got - before, 0)
    print(
        f"[done] {m['id']}: {got / 2**30:.2f} GiB (+{gained / 2**30:.2f} GiB in {dt / 60:.1f} min, "
        f"{gained / 2**20 / dt:.1f} MiB/s)",
        flush=True,
    )
    return True


def cmd_download(args) -> int:
    ensure_results()
    models = select_models(args)
    total = sum(m.get("size_gb", 0) for m in models)
    print(f"models: {[m['id'] for m in models]} (~{total:.1f} GB)")
    ok = True
    for m in models:
        ok = download_one(m) and ok
    print("[download]", "ALL OK" if ok else "SOME FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- run
def wait_for_gpu_idle(b: dict) -> None:
    threshold = b.get("gpu_idle_util", 15)
    mem_threshold = b.get("gpu_idle_mem_mb", 3000)
    hold = b.get("gpu_idle_hold_seconds", 20)
    poll = b.get("gpu_poll_seconds", 5)
    stable = 0.0
    last_note = 0.0
    print(f"[wait] waiting for GPU idle (util<={threshold}%, mem<={mem_threshold} MiB for {hold}s)...", flush=True)
    while True:
        s = gpu_stats()
        if s and s["util"] is not None and s["mem_used_mb"] is not None and s["util"] <= threshold and s["mem_used_mb"] <= mem_threshold:
            stable += poll
            print(f"[wait] idle {stable:.0f}/{hold}s (util={s['util']:.0f}% mem={s['mem_used_mb']:.0f} MiB)", flush=True)
            if stable >= hold:
                return
        else:
            stable = 0.0
            if time.time() - last_note >= 30:
                last_note = time.time()
                if s:
                    print(
                        f"[wait] busy: util={s['util']:.0f}% mem={s['mem_used_mb']:.0f} MiB "
                        f"temp={s['temp_c']:.0f}C power={s['power_w']}W -- still waiting",
                        flush=True,
                    )
        time.sleep(poll)


class GpuSampler(threading.Thread):
    def __init__(self, interval: float = 1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.samples: list[dict] = []

    def run(self) -> None:
        while not self._stop_evt.is_set():
            s = gpu_stats()
            if s:
                self.samples.append(s)
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=5)

    def summary(self) -> dict:
        if not self.samples:
            return {}

        def agg(key: str, fn):
            vals = [s[key] for s in self.samples if s.get(key) is not None]
            return round(fn(vals), 1) if vals else None

        return {
            "max_util": agg("util", max),
            "max_temp_c": agg("temp_c", max),
            "max_power_w": agg("power_w", max),
            "min_mem_mb": agg("mem_used_mb", min),
            "max_mem_used_mb": agg("mem_used_mb", max),
            "n_samples": len(self.samples),
        }


def row_test(r: dict) -> str:
    """Derive a stable test label (pp512 / pp4096 / tg128) from a llama-bench jsonl row.

    b13642 emits {"n_prompt":512,"n_gen":0,...} for prefill and
    {"n_prompt":0,"n_gen":128,...} for decode (no "test"/"type" key).
    Older builds used "test":"pp512".
    """
    t = r.get("test")
    if isinstance(t, str) and t:
        return t
    typ = r.get("type") or r.get("test_type")
    if typ in ("pp", "tg"):
        return f"{typ}{r.get('n_prompt') if typ == 'pp' else r.get('n_gen')}"
    n_prompt, n_gen = r.get("n_prompt"), r.get("n_gen")
    has_pp = isinstance(n_prompt, (int, float)) and n_prompt > 0
    has_tg = isinstance(n_gen, (int, float)) and n_gen > 0
    if has_pp and not has_tg:
        return f"pp{int(n_prompt)}"
    if has_tg and not has_pp:
        return f"tg{int(n_gen)}"
    return str(t or "?")


def row_ts(r: dict) -> float | None:
    for k in ("avg_ts", "avg_tokens_per_second", "tokens_per_second", "ts"):
        v = r.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def row_std(r: dict) -> float | None:
    for k in ("stddev_ts", "std_ts", "tokens_per_second_stddev"):
        v = r.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def parse_jsonl(text: str) -> list[dict]:
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        elif isinstance(obj, list):
            rows.extend(x for x in obj if isinstance(x, dict))
    return rows


def bench_one(m: dict, b: dict) -> dict:
    path = MODELS_DIR / m["file"]
    rec: dict = {
        "run_at": now(),
        "model_id": m["id"],
        "label": m["label"],
        "quant": m["quant"],
        "params_b": m["params_b"],
        "repo": m["repo"],
        "file": m["file"],
        "status": "missing",
        "rows": [],
    }
    if not path.exists():
        print(f"[skip] {m['id']}: file not downloaded ({path})", flush=True)
        return rec
    rec["file_size_bytes"] = path.stat().st_size
    pps = [int(x) for x in b["prompt_tokens"]]
    # Independent llama-bench invocations: an OOM in the long-context prefill
    # (pp4096) must not discard the pp512 / tg128 results of the same model.
    groups: list[tuple[str, list[int], int]] = []
    if pps:
        groups.append(("main", [pps[0]], int(b["gen_tokens"])))
        if len(pps) > 1:
            groups.append(("pp_long", pps[1:], 0))
    all_rows: list[dict] = []
    group_recs: list[dict] = []
    errors: list[str] = []
    for gname, g_pp, g_gen in groups:
        cmd = [
            str(BENCH_EXE), "-m", str(path),
            "-p", ",".join(str(x) for x in g_pp), "-n", str(g_gen), "-d", "0",
            "-ngl", str(b["gpu_layers"]), "-fa", b["flash_attn"],
            "-t", str(b["threads"]), "-r", str(b["repetitions"]), "-o", "jsonl",
        ]
        print(f"[run:{gname}]", " ".join(cmd), flush=True)
        sampler = GpuSampler()
        sampler.start()
        t0 = time.time()
        try:
            p = sh(cmd, timeout=b.get("timeout_seconds", 2400))
            out, err, rc = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            rc = -9
        elapsed = time.time() - t0
        sampler.stop()
        rows = parse_jsonl(out)
        g_status = "ok" if (rc == 0 and rows) else ("partial" if rows else "fail")
        err_lines = [l for l in (err or "").splitlines() if l.strip()]
        err_tail = None if g_status == "ok" else "\n".join(err_lines[-10:])[-1500:]
        group_recs.append({
            "group": gname, "cmd": cmd, "returncode": rc, "elapsed_s": round(elapsed, 1),
            "status": g_status, "rows": rows, "error_tail": err_tail, "gpu": sampler.summary(),
        })
        all_rows.extend(rows)
        if g_status == "ok":
            for r in rows:
                ts, std = row_ts(r), row_std(r)
                t = row_test(r)
                if ts is not None:
                    print(f"   {m['id']:<20} {t:<8} {ts:8.2f} t/s" + (f" (±{std:.2f})" if std else ""), flush=True)
            g = group_recs[-1]["gpu"]
            if g:
                print(f"   gpu: max_power={g.get('max_power_w')}W max_temp={g.get('max_temp_c')}C max_mem={g.get('max_mem_used_mb')}MiB", flush=True)
        else:
            print(f"[{'FAIL' if g_status == 'fail' else 'PARTIAL'}] {m['id']}/{gname}: rc={rc} elapsed={elapsed:.1f}s", flush=True)
            if err_tail:
                errors.append(f"[{gname}] {err_tail}")
                print("   " + err_tail.replace("\n", "\n   "), flush=True)
    if all_rows and all(g["status"] == "ok" for g in group_recs):
        status = "ok"
    elif all_rows:
        status = "partial"
    else:
        status = "fail"
    gpu_keys = ("max_util", "max_temp_c", "max_power_w", "min_mem_mb", "max_mem_used_mb")
    gpu_combined = {
        k: max((g["gpu"].get(k) or 0) for g in group_recs)
        for k in gpu_keys
        if any(g["gpu"].get(k) is not None for g in group_recs)
    }
    rec.update({
        "status": status,
        "cmd": group_recs[0]["cmd"] if group_recs else None,
        "elapsed_s": round(sum(g["elapsed_s"] for g in group_recs), 1),
        "rows": all_rows,
        "groups": group_recs,
        "error_tail": "\n".join(errors)[-1500:] if errors else None,
        "gpu": gpu_combined,
    })
    return rec


def cmd_run(args) -> int:
    ensure_results()
    if not BENCH_EXE.exists():
        print("[FAIL] llama-bench not installed; run: python bench.py setup")
        return 1
    b = CFG["bench"]
    models = select_models(args)
    if not args.no_wait:
        wait_for_gpu_idle(b)
    info = sysinfo()
    SYSINFO.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    run_records = []
    for m in models:
        rec = bench_one(m, b)
        run_records.append(rec)
        with RUNS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # refresh report automatically
    cmd_report(argparse.Namespace())
    ok = sum(1 for r in run_records if r["status"] in ("ok", "partial"))
    print(f"[run] done: {ok}/{len(run_records)} with results (ok/partial)", flush=True)
    return 0


# -------------------------------------------------------------------------- report
def latest_runs() -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if RUNS.exists():
        for line in RUNS.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[rec["model_id"]] = rec
    return latest


def test_order(keys: list[str]) -> list[str]:
    b = CFG["bench"]

    def rank(k: str):
        m = re.match(r"(pp|tg)(\d+)", k)
        if not m:
            return (9, 0)
        kind, n = m.group(1), int(m.group(2))
        if kind == "pp":
            want = list(b["prompt_tokens"])
            return (0, want.index(n) if n in want else 50 + n)
        return (1, n)

    return sorted(keys, key=rank)


def build_report() -> tuple[str, list[dict]]:
    latest = latest_runs()
    info = json.loads(SYSINFO.read_text(encoding="utf-8")) if SYSINFO.exists() else {}
    md_rows: list[dict] = []
    md_lines: list[str] = []
    csv_rows: list[dict] = []
    for m in CFG["models"]:
        rec = latest.get(m["id"])
        tests: dict[str, tuple[float | None, float | None]] = {}
        if rec and rec.get("status") in ("ok", "partial"):
            for r in rec.get("rows", []):
                ts = row_ts(r)
                if ts is not None:
                    tests[row_test(r)] = (ts, row_std(r))
        md_rows.append({"model": m, "rec": rec, "tests": tests})
        csv_rows.append({"model_id": m["id"], "label": m["label"], "quant": m["quant"], **{f"{k}_ts": (v[0] if v else None) for k, v in tests.items()}})

    all_keys: list[str] = []
    for r in md_rows:
        for k in r["tests"]:
            if k not in all_keys:
                all_keys.append(k)
    keys = test_order(all_keys) if all_keys else [f"pp{n}" for n in CFG["bench"]["prompt_tokens"]] + [f"tg{CFG['bench']['gen_tokens']}"]

    def fmt(v, nd=2):
        return "—" if v is None else f"{v:,.{nd}f}"

    head = ["モデル", "量子化", "重みサイズ (GiB)", "GPU layers"] + [k.upper() + " (tok/s)" for k in keys] + ["判定"]
    md_lines.append("| " + " | ".join(head) + " |")
    md_lines.append("|" + "|".join(["---"] * len(head)) + "|")
    for r in md_rows:
        m, rec, tests = r["model"], r["rec"], r["tests"]
        size = f"{m['size_gb']:.1f} GiB"
        if rec and rec.get("status") in ("ok", "partial"):
            vals = [fmt(tests.get(k, (None, None))[0]) for k in keys]
            ngl = rec["rows"][0].get("n_gpu_layers", CFG["bench"]["gpu_layers"]) if rec.get("rows") else CFG["bench"]["gpu_layers"]
            verdict = "OK" if rec["status"] == "ok" else "一部FAIL (VRAM不足/エラー)"
        elif rec and rec.get("status") == "fail":
            vals = ["—"] * len(keys)
            ngl = CFG["bench"]["gpu_layers"]
            verdict = "FAIL (VRAM不足/エラー)"
        else:
            vals = ["—"] * len(keys)
            ngl = "—"
            verdict = "未計測"
        md_lines.append("| " + " | ".join([m["label"], m["quant"], size, str(ngl)] + vals + [verdict]) + " |")

    # CSV
    fieldnames = ["model_id", "label", "quant", "size_gb", "pp512_ts", "pp512_std", "pp4096_ts", "pp4096_std", "tg128_ts", "tg128_std", "status"]
    with (RESULTS_DIR / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in md_rows:
            m, rec, tests = r["model"], r["rec"], r["tests"]
            def get(k, i):
                v = tests.get(k)
                return None if not v else v[i]
            w.writerow({
                "model_id": m["id"], "label": m["label"], "quant": m["quant"], "size_gb": m["size_gb"],
                "pp512_ts": get("pp512", 0), "pp512_std": get("pp512", 1),
                "pp4096_ts": get("pp4096", 0), "pp4096_std": get("pp4096", 1),
                "tg128_ts": get("tg128", 0), "tg128_std": get("tg128", 1),
                "status": (rec or {}).get("status", "not_run"),
            })

    b = CFG["bench"]
    meta_lines = []
    if info:
        meta_lines.append(f"- GPU: {info.get('gpu', '')}")
        meta_lines.append(f"- CPU / RAM: {info.get('cpu', '')} / {info.get('ram_gb', '')} GB")
        meta_lines.append(f"- llama.cpp: {info.get('llama_cpp_version', '')}")
    meta_lines.append(f"- 計測条件: prompt={b['prompt_tokens']} tokens, gen={b['gen_tokens']} tokens, reps={b['repetitions']}, -ngl {b['gpu_layers']}, -fa {b['flash_attn']}, threads={b['threads']}")
    meta_lines.append(f"- 集計日時: {now()}")

    table_md = "\n".join(md_lines)
    meta_md = "\n".join(meta_lines)
    (RESULTS_DIR / "results.md").write_text(
        "# Benchmark results\n\n" + meta_md + "\n\n" + table_md + "\n", encoding="utf-8"
    )
    return table_md, meta_md, csv_rows


def inject(article: Path, start: str, end: str, content: str) -> bool:
    if not article.exists():
        return False
    text = article.read_text(encoding="utf-8")
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pat.search(text):
        return False
    new = pat.sub(start + "\n" + content + "\n" + end, text, count=1)
    article.write_text(new, encoding="utf-8")
    return True


def cmd_report(_args) -> int:
    ensure_results()
    table_md, meta_md, csv_rows = build_report()
    inject(ARTICLE, "<!-- BENCH:TABLE:START -->", "<!-- BENCH:TABLE:END -->", table_md)
    inject(ARTICLE, "<!-- BENCH:META:START -->", "<!-- BENCH:META:END -->", meta_md)
    print(table_md)
    print("\n[report] wrote results/results.md, results/results.csv and updated article markers")
    return 0


# -------------------------------------------------------------------------- status
def cmd_status(_args) -> int:
    s = gpu_stats()
    print("GPU:", s)
    if SYSINFO.exists():
        print("sysinfo:", json.loads(SYSINFO.read_text(encoding="utf-8")).get("llama_cpp_version", ""))
    latest = latest_runs()
    for m in CFG["models"]:
        p = MODELS_DIR / m["file"]
        have = p.exists() and p.stat().st_size >= m["size_gb"] * 1e9 * 0.98
        rec = latest.get(m["id"])
        st = rec["status"] if rec else "-"
        print(f"  {m['id']:<20} file={'OK' if have else 'missing':<7} bench={st}")
    print("runs.jsonl:", RUNS if RUNS.exists() else "(none)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    dl = sub.add_parser("download")
    dl.add_argument("--preset", choices=["core", "full", "all"])
    dl.add_argument("--ids")
    rn = sub.add_parser("run")
    rn.add_argument("--preset", choices=["core", "full", "all"])
    rn.add_argument("--ids")
    rn.add_argument("--no-wait", action="store_true", help="do not wait for the GPU to become idle")
    sub.add_parser("report")
    sub.add_parser("status")
    args = ap.parse_args()
    return {"setup": cmd_setup, "download": cmd_download, "run": cmd_run, "report": cmd_report, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
