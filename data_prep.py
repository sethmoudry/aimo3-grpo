#!/usr/bin/env python3
"""Extract {problem, answer, trace_tokens} from golden_v5 for GRPO training.

Reads sft_golden_v5.jsonl (Harmony traces) and reference.csv.
Buckets by actual trace token count into short/medium/long tiers.
Outputs:
  - grpo_problems.jsonl: ~200 deduplicated problems with trace_tokens field
  - eval_problems.jsonl: 5 reference problems for quick eval

Usage:
  python3 grpo_data_prep.py
"""

import json, re, csv, hashlib, random
from pathlib import Path
from collections import Counter

GOLDEN_V5 = Path(__file__).parent.parent / "training-datasets" / "sft_golden_v5.jsonl"
REFERENCE_CSV = Path(__file__).parent.parent / "reference.csv"
OUTPUT_DIR = Path(__file__).parent
NUM_PROBLEMS = 200
SEED = 42

# 5 eval problems (selected for signal quality + speed)
EVAL_IDS = {"dd7f5e", "424e18", "a295e9", "26de63", "9c1c5f"}

# Tier boundaries by trace token count
SHORT_MAX = 4000     # <4K tokens
MEDIUM_MAX = 12000   # 4K-12K tokens
# LONG = 12K-32K tokens


def extract_problem_answer(text: str) -> tuple[str, str] | None:
    """Extract (problem_text, boxed_answer) from a Harmony trace."""
    parts = text.split("<|start|>user<|message|>")
    if len(parts) < 2:
        return None

    user_msg = parts[1].split("<|start|>")[0].strip()
    if len(user_msg) < 50:
        return None

    matches = re.findall(r"\\\\boxed\{([^}]+)\}", text)
    if not matches:
        matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if not matches:
        return None

    answer = matches[-1].strip()
    try:
        val = int(answer.replace(",", ""))
        if not (0 <= val <= 99999):
            return None
        answer = str(val)
    except ValueError:
        return None

    return user_msg, answer


def problem_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def main():
    random.seed(SEED)

    print(f"Reading {GOLDEN_V5}...")
    raw = [json.loads(l) for l in open(GOLDEN_V5)]
    print(f"  Total traces: {len(raw)}")

    # Group by problem, track trace lengths
    seen = {}  # hash -> {problem, answer, trace_tokens: [list of trace token counts]}
    n_failed = 0
    for row in raw:
        text = row["text"]
        result = extract_problem_answer(text)
        if result is None:
            n_failed += 1
            continue
        problem, answer = result
        h = problem_hash(problem)
        # Estimate trace tokens: ~4 chars per token for Harmony traces
        trace_tokens = len(text) // 4
        if h not in seen:
            seen[h] = {"problem": problem, "answer": answer, "trace_tokens": [trace_tokens]}
        else:
            seen[h]["trace_tokens"].append(trace_tokens)

    print(f"  Parsed: {len(raw) - n_failed}, Failed: {n_failed}")
    print(f"  Unique problems: {len(seen)}")

    # Use median trace length per problem
    for v in seen.values():
        toks = sorted(v["trace_tokens"])
        v["median_tokens"] = toks[len(toks) // 2]

    # Bucket into tiers
    short = [v for v in seen.values() if v["median_tokens"] < SHORT_MAX]
    medium = [v for v in seen.values() if SHORT_MAX <= v["median_tokens"] < MEDIUM_MAX]
    long = [v for v in seen.values() if v["median_tokens"] >= MEDIUM_MAX]

    print(f"\n  Tier counts: short(<{SHORT_MAX})={len(short)}, "
          f"medium({SHORT_MAX}-{MEDIUM_MAX})={len(medium)}, "
          f"long(>{MEDIUM_MAX})={len(long)}")

    # Select ~200 with good tier mix: 60 short, 80 medium, 60 long
    n_short = min(60, len(short))
    n_medium = min(80, len(medium))
    n_long = min(60, len(long))

    random.shuffle(short)
    random.shuffle(medium)
    random.shuffle(long)

    selected = short[:n_short] + medium[:n_medium] + long[:n_long]

    # If we didn't get 200, fill from largest tier
    deficit = NUM_PROBLEMS - len(selected)
    if deficit > 0:
        remaining = [v for v in seen.values() if v not in selected]
        random.shuffle(remaining)
        selected.extend(remaining[:deficit])

    print(f"  Selected: {n_short} short + {n_medium} medium + {n_long} long = {len(selected)}")

    # Stats
    sel_toks = sorted(v["median_tokens"] for v in selected)
    print(f"  Token range: min={sel_toks[0]}, median={sel_toks[len(sel_toks)//2]}, max={sel_toks[-1]}")

    # Write grpo_problems.jsonl — order: short, medium, long (tier-sequential)
    # Shuffle within each tier
    out_short = [v for v in selected if v["median_tokens"] < SHORT_MAX]
    out_medium = [v for v in selected if SHORT_MAX <= v["median_tokens"] < MEDIUM_MAX]
    out_long = [v for v in selected if v["median_tokens"] >= MEDIUM_MAX]
    random.shuffle(out_short)
    random.shuffle(out_medium)
    random.shuffle(out_long)
    ordered = out_short + out_medium + out_long

    out_path = OUTPUT_DIR / "grpo_problems.jsonl"
    with open(out_path, "w") as f:
        for p in ordered:
            f.write(json.dumps({
                "problem": p["problem"],
                "answer": p["answer"],
                "trace_tokens": p["median_tokens"],
            }) + "\n")
    print(f"  Wrote {out_path} ({len(ordered)} problems)")

    # --- Eval problems from reference.csv ---
    print(f"\nReading {REFERENCE_CSV}...")
    eval_problems = []
    with open(REFERENCE_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["id"] in EVAL_IDS:
                eval_problems.append({
                    "id": row["id"],
                    "problem": row["problem"],
                    "answer": row["answer"],
                })

    eval_problems.sort(key=lambda x: ["dd7f5e", "424e18", "a295e9", "26de63", "9c1c5f"].index(x["id"]))

    eval_path = OUTPUT_DIR / "eval_problems.jsonl"
    with open(eval_path, "w") as f:
        for p in eval_problems:
            f.write(json.dumps(p) + "\n")
    print(f"  Wrote {eval_path} ({len(eval_problems)} eval problems)")

    for p in eval_problems:
        print(f"    {p['id']}: answer={p['answer']}, problem={p['problem'][:60]}...")

    ans_counts = Counter(p["answer"] for p in ordered)
    print(f"\n  Answer distribution: {len(ans_counts)} unique answers")
    print(f"  Most common: {ans_counts.most_common(5)}")


if __name__ == "__main__":
    main()
