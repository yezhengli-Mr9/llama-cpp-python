"""Reproduce cache admission using candidate Python code and a native runtime."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import llama_cpp
import llama_cpp.llama_cache
import pytest

def load_cache(repo, baseline=False):
    path = repo / "llama_cpp" / "llama_cache.py"
    if baseline:
        source = subprocess.check_output(
            ["git", "-C", str(repo), "show", "c4efd1b:llama_cpp/llama_cache.py"],
            text=True,
        )
    else:
        source = path.read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location("llama_cpp.llama_cache", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def test(repo, baseline):
    module = load_cache(repo, baseline)
    with (
        patch.dict(sys.modules, {"llama_cpp.llama_cache": module}),
        patch.object(llama_cpp, "llama_cache", module),
    ):
        return pytest.main(
            ["-q", str(repo / "tests" / "test_llama_cache.py"), "--import-mode=importlib"]
        )


def experiment(repo, model, output, repeats):
    rows = []
    with model.open("rb") as stream:
        model_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    llm = llama_cpp.Llama(
        model_path=str(model), n_ctx=512, n_batch=128, n_threads=4,
        n_threads_batch=4, n_gpu_layers=0, seed=42, verbose=False,
    )
    original_eval = llm.eval
    evaluated = [0]

    def count_eval(tokens):
        evaluated[0] += len(tokens)
        return original_eval(tokens)

    llm.eval = count_eval
    # Distinct leading token sequences prevent incidental cross-prompt reuse.
    prompts = [
        "def aggregate_stock_bars(rows):\n" + "    # group OHLCV by symbol and UTC day\n" * 10,
        "class FuturesExpiry:\n" + "    # keep delivery months separate when summing volume\n" * 10,
        "SELECT symbol, SUM(volume) FROM market_bars\n" + "-- use stable ordering and UTC dates\n" * 35,
    ]
    token_prompts = [llm.tokenize(p.encode()) for p in prompts]
    token_prompts[0] = token_prompts[0][:128]
    token_prompts[1] = token_prompts[1][:128]
    token_prompts[2] = token_prompts[2][:384]
    # Capture genuine native snapshot sizes before fixing one capacity for both arms.
    sizes = []
    for tokens in token_prompts:
        llm.set_cache(None)
        llm.reset()
        llm.create_completion(prompt=tokens, max_tokens=8, temperature=0, seed=42)
        sizes.append(llm.save_state().llama_state_size)
    capacity = sum(sizes[:2])
    if sizes[2] <= capacity:
        raise RuntimeError(f"Outlier is not oversized: sizes={sizes}, capacity={capacity}")
    try:
        for repeat in range(repeats):
            arms = [("baseline", True), ("patched", False)]
            if repeat % 2:
                arms.reverse()
            for label, baseline in arms:
                cache = load_cache(repo, baseline).LlamaRAMCache(capacity)
                llm.set_cache(cache)
                resident_keys = []
                for index in (0, 1, 2, 0, 1):
                    llm.reset()
                    evaluated[0] = 0
                    start = time.perf_counter()
                    completion = llm.create_completion(
                        prompt=token_prompts[index], max_tokens=8, temperature=0, seed=42,
                    )
                    elapsed = time.perf_counter() - start
                    keys = list(cache.cache_state)
                    if len(resident_keys) < 2:
                        resident_keys.append(keys[-1])
                    rows.append(dict(
                        repeat=repeat, revision=label, prompt=index,
                        revisit=len([r for r in rows if r["repeat"] == repeat and r["revision"] == label and r["prompt"] == index]) > 0,
                        prompt_tokens=len(token_prompts[index]),
                        evaluated_tokens=evaluated[0], elapsed_seconds=elapsed,
                        completion_text=completion["choices"][0]["text"],
                        completion_tokens=completion["usage"]["completion_tokens"],
                        resident_entries=len(keys), cache_size=cache.cache_size,
                        original_residents=sum(key in cache.cache_state for key in resident_keys),
                    ))
    finally:
        llm.close()
    summary = []
    for label in ("baseline", "patched"):
        revisits = [r for r in rows if r["revision"] == label and r["revisit"]]
        after_outlier = [r for r in rows if r["revision"] == label and r["prompt"] == 2]
        summary.append(dict(
            revision=label, revisit_requests=len(revisits),
            evaluated_tokens=sum(r["evaluated_tokens"] for r in revisits),
            median_revisit_seconds=statistics.median(r["elapsed_seconds"] for r in revisits),
            resident_entries_after_outlier=[r["resident_entries"] for r in after_outlier],
            original_residents_after_outlier=[r["original_residents"] for r in after_outlier],
        ))
    for repeat in range(repeats):
        before = [r["completion_text"] for r in rows if r["repeat"] == repeat and r["revision"] == "baseline"]
        after = [r["completion_text"] for r in rows if r["repeat"] == repeat and r["revision"] == "patched"]
        if before != after:
            raise RuntimeError(f"Greedy completion mismatch in repetition {repeat}")
    if summary[0]["original_residents_after_outlier"] != [0] * repeats:
        raise RuntimeError("The baseline did not reproduce loss of the warm working set")
    if summary[1]["original_residents_after_outlier"] != [2] * repeats:
        raise RuntimeError("The patch did not preserve both warm snapshots")
    if summary[1]["evaluated_tokens"] >= summary[0]["evaluated_tokens"]:
        raise RuntimeError("The patch did not reduce actual evaluation work")
    result = dict(
        baseline=subprocess.check_output(["git", "-C", str(repo), "rev-parse", "c4efd1b"], text=True).strip(),
        python=sys.version, platform=platform.platform(), runtime_version=llama_cpp.__version__,
        runtime_package=llama_cpp.__file__, model_sha256=model_digest,
        capacity_bytes=capacity, native_snapshot_sizes=sizes,
        n_ctx=512, n_threads=4, n_gpu_layers=0, repeats=repeats,
        identical_greedy_completions=True, rows=rows, summary=summary,
        limitations=[
            "Real CPU inference with the imported llama_cpp runtime and baseline/candidate cache source.",
            "Short synthetic code/SQL prompts, one tiny model, sequential requests; not a coding-quality benchmark.",
            "Evaluated tokens count actual Llama.eval input, including decode tokens, not API prompt-token accounting.",
            "Capacity uses existing native snapshot-byte accounting, not Python/NumPy/RSS footprint.",
            "Prompt state is reset between calls to prevent the live context from hiding cache misses.",
            "Azure provisioning remains Forbidden; no Azure or GPU execution claimed.",
        ],
    )
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.model:
        experiment(args.repo, args.model, args.output, args.repeats)
    else:
        raise SystemExit(test(args.repo, args.baseline))
