"""Compare RAM-cache eviction metadata work, not model inference throughput."""

import argparse
import gc
import importlib.util
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from llama_cpp import LlamaState

BASELINE = "c4efd1b38fdf97a6c6c132ae5fa8c80f6bfbd400"


def cache_class(repo, baseline):
    source = (
        subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{BASELINE}:llama_cpp/llama_cache.py"],
            text=True,
        )
        if baseline
        else (repo / "llama_cpp" / "llama_cache.py").read_text(encoding="utf-8")
    )
    spec = importlib.util.spec_from_loader("llama_cpp.eviction_benchmark", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, "llama_cache.py", "exec"), module.__dict__)
    return module.LlamaRAMCache


def state(size):
    return LlamaState(
        input_ids=np.empty(0, dtype=np.intc),
        scores=np.empty((0, 0), dtype=np.single),
        n_tokens=0,
        llama_state=b"x" * size,
        llama_state_size=size,
        seed=42,
    )


def equivalent(baseline, candidate):
    rng = random.Random(42)
    operations = 0
    for _ in range(100):
        caches = [baseline(64), candidate(64)]
        for _ in range(200):
            operation = rng.randrange(3)
            if operation == 0:
                capacity = rng.randrange(129)
                for cache in caches:
                    cache.capacity_bytes = capacity
            elif operation == 1 and caches[0].cache_state:
                key = rng.choice(list(caches[0].cache_state))
                assert caches[0][key] is caches[1][key]
            else:
                key, value = (rng.randrange(1, 21),), state(rng.randrange(65))
                for cache in caches:
                    cache[key] = value
            assert list(caches[0].cache_state) == list(caches[1].cache_state)
            assert all(
                caches[0].cache_state[key] is caches[1].cache_state[key]
                for key in caches[0].cache_state
            )
            assert caches[0].cache_size == caches[1].cache_size
            operations += 1
    return operations


def run(repo, output):
    baseline, candidate = cache_class(repo, True), cache_class(repo, False)
    operations = equivalent(baseline, candidate)
    rows = []
    for count in (128, 512, 2048, 8192):
        resident, incoming = state(4), state(count * 4)
        # Setup is outside timing: isolate one exact-capacity replacement.
        for repeat in range(7):
            arms = [("baseline", baseline), ("patched", candidate)]
            if repeat % 2:
                arms.reverse()
            for label, cls in arms:
                cache = cls(count * 4)
                cache.cache_state.update(((index,), resident) for index in range(count))
                gc.collect()
                enabled = gc.isenabled()
                gc.disable()
                try:
                    start = time.perf_counter_ns()
                    cache[(count,)] = incoming
                    elapsed = time.perf_counter_ns() - start
                finally:
                    if enabled:
                        gc.enable()
                assert list(cache.cache_state) == [(count,)]
                assert cache.cache_size == count * 4
                assert cache.cache_state[(count,)] is incoming
                rows.append(dict(residents=count, repeat=repeat, revision=label, ns=elapsed))
    summary = []
    for count in (128, 512, 2048, 8192):
        times = {
            label: statistics.median(
                row["ns"] for row in rows
                if row["residents"] == count and row["revision"] == label
            )
            for label in ("baseline", "patched")
        }
        summary.append(dict(
            residents=count,
            baseline_median_ms=times["baseline"] / 1e6,
            patched_median_ms=times["patched"] / 1e6,
            speedup=times["baseline"] / times["patched"],
        ))
    result = dict(
        baseline=BASELINE, python=sys.version, platform=platform.platform(),
        randomized_operations=operations, seed=42, paired_repeats=7,
        summary=summary, rows=rows,
        limitations=[
            "Synthetic LlamaState payloads; this isolates Python cache metadata eviction.",
            "Residents share one immutable snapshot fixture; no model inference is timed.",
            "Setup, state creation, model work, lookup, and serialization are outside timing.",
            "No GPU, ROCm versus CUDA, generated-token, or end-to-end speed claim.",
            "Existing native-byte accounting retained; total RSS is not measured.",
        ],
    )
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-tests", action="store_true")
    args = parser.parse_args()
    if args.baseline_tests:
        from unittest.mock import patch

        import llama_cpp.llama_cache
        import pytest

        with patch.object(
            llama_cpp.llama_cache, "LlamaRAMCache", cache_class(args.repo, True)
        ):
            raise SystemExit(pytest.main([
                "-q", str(args.repo / "tests" / "test_ram_cache_eviction.py"),
                "--import-mode=importlib",
            ]))
    if args.output is None:
        parser.error("--output is required for the experiment")
    run(args.repo, args.output)
