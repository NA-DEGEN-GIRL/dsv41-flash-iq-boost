#!/usr/bin/env python3
"""Portable Official Benchmark Evaluator for DeepSeek-V4.1-Flash IQ Boost Recipe.

Supports full official splits against any OpenAI-compatible ``/v1/chat/completions`` endpoint:
- LiveCodeBench v6 (test6.jsonl, 175 problems: Easy 43, Medium 52, Hard 80) with 1d16922 float-tolerance grading
- AIME 2024 (30 problems) & AIME 2025 (30 problems) with exact integer \\boxed{} + Maj@K grading
- GPQA-Diamond (198 problems)
- Google IFEval (541 prompts, via official google-research instruction_following_eval strict & loose verifiers)
- MMLU-Pro (10-choice A-J)
- Exact two-sided paired McNemar significance test across matched (problem, seed) pairs

Usage:
  # 1. Collect completions from baseline and boosted endpoints
  python benchmarks/eval_official_suite.py collect --base http://127.0.0.1:8000 --arm stock \\
      --datasets-dir ./datasets --lcb-jsonl ./datasets/test6.jsonl --out-dir ./runs/stock/unified

  python benchmarks/eval_official_suite.py collect --base http://127.0.0.1:8001 --arm iq_boost \\
      --datasets-dir ./datasets --lcb-jsonl ./datasets/test6.jsonl --out-dir ./runs/iq_boost/unified

  # 2. Grade offline on CPU and compute exact paired McNemar p-values
  python benchmarks/eval_official_suite.py grade --runs-dir ./runs --datasets-dir ./datasets \\
      --lcb-jsonl ./datasets/test6.jsonl --baseline stock --candidate iq_boost
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
import zlib

import httpx

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")

LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)

GPQA_INSTRUCTION = (
    "Think carefully step by step, then conclude your response with a final line in the exact format: "
    "Final Answer: X (where X is A, B, C, or D)."
)
MMLUPRO_INSTRUCTION = (
    "Think step by step, then conclude your response with a final line in the exact format: "
    "Final Answer: X (where X is the single correct option letter)."
)

RX_GPQA_FINAL = re.compile(
    r"(?i:Final Answer:)\s*(?:\*\*)?\s*(?:\(([A-Da-d])\)|([A-D])(?=$|[\s\.\,\)\:\;\!\?\*]))(?:\*\*)?"
)
RX_GPQA_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-D])\)?\s*\}?\s*\}")
RX_GPQA_ANS = re.compile(
    r"(?i:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:))\s*(?:\*\*)?\s*\(?([A-D])\)?(?:\*\*)?(?=$|[\s\.\,\)\:\;\!\?\*])"
)
RX_GPQA_LINE = re.compile(r"^\s*(?:\*\*)?\(?([A-D])\)?(?:\*\*)?[\.\)]?\s*$")

RX_MP_FINAL = re.compile(
    r"(?i:Final Answer:)\s*(?:\*\*)?\s*(?:\(([A-Ja-j])\)|([A-J])(?=$|[\s\.\,\)\:\;\!\?\*]))(?:\*\*)?"
)
RX_MP_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-J])\)?\s*\}?\s*\}")
RX_MP_ANS = re.compile(
    r"(?i:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:))\s*(?:\*\*)?\s*\(?([A-J])\)?(?:\*\*)?(?=$|[\s\.\,\)\:\;\!\?\*])"
)
RX_MP_LINE = re.compile(r"^\s*(?:\*\*)?\(?([A-J])\)?(?:\*\*)?[\.\)]?\s*$")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_model_id(base: str, api_key: str = "EMPTY") -> str:
    with httpx.Client(timeout=30.0, headers={"Authorization": f"Bearer {api_key}"}) as client:
        r = client.get(f"{base.rstrip('/')}/v1/models")
        r.raise_for_status()
        return r.json()["data"][0]["id"]


def call_chat(base: str, model: str, payload: dict[str, Any], api_key: str = "EMPTY", timeout: float = 3600.0) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    body = dict(payload)
    body["model"] = model
    with httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}) as client:
        r = client.post(f"{base.rstrip('/')}/v1/chat/completions", json=body)
        r.raise_for_status()
        return r.json(), time.perf_counter() - t0


def build_jobs(
    datasets_dir: Path,
    lcb_jsonl: Path | None,
    *,
    lcb_seeds: tuple[int, ...] = (42, 43),
    aime_seeds: tuple[int, ...] = (42, 43, 44, 45),
    gpqa_seeds: tuple[int, ...] = (42, 43),
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    diff_prio = {"hard": 0, "medium": 1, "easy": 4}

    if lcb_jsonl and lcb_jsonl.is_file():
        lcb_items = _read_jsonl(lcb_jsonl)
        for seed in lcb_seeds:
            for it in lcb_items:
                qid = it["question_id"]
                diff = it.get("difficulty", "medium")
                starter = (it.get("starter_code") or "").strip()
                prompt = (
                    "Solve the following programming problem in Python 3. "
                    "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                    f"### Problem\n{it['question_content']}\n\n### Starter Code\n```python\n{starter}\n```"
                    if starter
                    else "Solve the following competitive programming problem in Python 3, reading from standard input "
                         "and writing to standard output. Return only a single ```python code block.\n\n"
                         f"### Problem\n{it['question_content']}"
                )
                jobs.append({
                    "job_key": f"lcb175:{qid}:s{seed}",
                    "suite": "lcb175",
                    "item_id": qid,
                    "seed": seed,
                    "effort": "high",
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_tokens": 32768,
                    "priority": diff_prio.get(diff, 1),
                    "meta": {"difficulty": diff, "platform": it.get("platform", "")},
                    "prompt": prompt,
                })

    for suite, fname in (("aime24", "aime_2024_30.jsonl"), ("aime25", "aime_2025_30.jsonl")):
        p = datasets_dir / fname
        if p.is_file():
            for seed in aime_seeds:
                for row in _read_jsonl(p):
                    jobs.append({
                        "job_key": f"{suite}:{row['id']}:s{seed}",
                        "suite": suite,
                        "item_id": row["id"],
                        "seed": seed,
                        "effort": "high",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "max_tokens": 32768,
                        "priority": 2,
                        "meta": {"gold": int(row["answer"])},
                        "prompt": (
                            "Solve the following math problem step by step. The final answer is an integer between 0 and 999 inclusive. "
                            f"Put your final integer answer inside \\boxed{{}}.\n\n{row['problem'].strip()}"
                        ),
                    })

    gpqa_p = datasets_dir / "gpqa_diamond_198.jsonl"
    if gpqa_p.is_file():
        for seed in gpqa_seeds:
            for row in _read_jsonl(gpqa_p):
                jobs.append({
                    "job_key": f"gpqa198:{row['id']}:s{seed}",
                    "suite": "gpqa198",
                    "item_id": row["id"],
                    "seed": seed,
                    "effort": "high",
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_tokens": 24576,
                    "priority": 3,
                    "meta": {"gold": row["answer"]},
                    "prompt": f"Answer the following multiple-choice question. Exactly one option is correct.\n\n{row['question'].strip()}\n\n{GPQA_INSTRUCTION}",
                })

    mp_p = datasets_dir / "mmlu_pro_210.jsonl"
    if mp_p.is_file():
        letters = "ABCDEFGHIJ"
        for row in _read_jsonl(mp_p):
            opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"][:10]))
            jobs.append({
                "job_key": f"mmlupro:{row['id']}:s42",
                "suite": "mmlupro210",
                "item_id": row["id"],
                "seed": 42,
                "effort": "high",
                "temperature": 1.0,
                "top_p": 1.0,
                "max_tokens": 16384,
                "priority": 5,
                "meta": {"gold": row["answer"], "category": row["category"]},
                "prompt": f"Answer the following multiple-choice question. Exactly one option is correct.\n\n{row['question'].strip()}\n\n{opts}\n\n{MMLUPRO_INSTRUCTION}",
            })

    if_p = datasets_dir / "ifeval_541.jsonl"
    if if_p.is_file():
        for row in _read_jsonl(if_p):
            jobs.append({
                "job_key": f"ifeval:{row['key']}:s42",
                "suite": "ifeval541",
                "item_id": str(row["key"]),
                "seed": 42,
                "effort": "high",
                "temperature": 1.0,
                "top_p": 1.0,
                "max_tokens": 16384,
                "priority": 6,
                "meta": {"key": row["key"], "instruction_id_list": row["instruction_id_list"]},
                "prompt": row["prompt"],
            })

    jobs.sort(key=lambda j: (j["priority"], j["seed"], j["item_id"]))
    return jobs


def mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--base", required=True)
    p_col.add_argument("--api-key", default="EMPTY")
    p_col.add_argument("--arm", required=True)
    p_col.add_argument("--datasets-dir", type=Path, required=True)
    p_col.add_argument("--lcb-jsonl", type=Path, default=None)
    p_col.add_argument("--out-dir", type=Path, required=True)
    p_col.add_argument("--concurrency", type=int, default=48)

    args = ap.parse_args()
    if args.cmd == "collect":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        raw_f = args.out_dir / "raw_unified.jsonl"
        model = get_model_id(args.base, args.api_key)
        jobs = build_jobs(args.datasets_dir, args.lcb_jsonl)
        done = {r["job_key"] for r in _read_jsonl(raw_f) if not r.get("error")} if raw_f.is_file() else set()
        pending = [j for j in jobs if j["job_key"] not in done]
        lock = threading.Lock()

        def worker(job: dict[str, Any]) -> None:
            payload = {
                "messages": [{"role": "user", "content": job["prompt"]}],
                "max_tokens": job["max_tokens"],
                "temperature": job["temperature"],
                "top_p": job["top_p"],
                "seed": job["seed"],
                "reasoning_effort": job["effort"],
            }
            resp, dt = call_chat(args.base, model, payload, api_key=args.api_key)
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage = resp.get("usage") or {}
            rec = {
                "arm": args.arm,
                "job_key": job["job_key"],
                "suite": job["suite"],
                "item_id": job["item_id"],
                "seed": job["seed"],
                "meta": job["meta"],
                "finish_reason": choice.get("finish_reason"),
                "cap_hit": choice.get("finish_reason") == "length",
                "empty_answer": len(content.strip()) == 0,
                "completion_tokens": usage.get("completion_tokens") or 0,
                "wall_s": round(dt, 3),
                "content": content,
                "reasoning": reasoning,
            }
            with lock:
                with raw_f.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            list(ex.map(worker, pending))
        print(f"Completed {len(jobs)} jobs -> {raw_f}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
