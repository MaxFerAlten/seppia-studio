#!/usr/bin/env python3
"""Paired per-token NLL comparison across N engines scoring the same teacher-forced run.

Inputs are JSONL dumps from `seppia ppl --dump-nll` ({doc,pos,target,logprob,nll}) or
`ds4 --perplexity-file --dump-nll` ({pos,target,logprob,nll}), aligned by absolute
token position. For every engine pair it reports whether the PPL delta is symmetric
rounding noise or a systematic bias.
"""
import argparse
import json
import math
import statistics
import sys


def load_dump(name, path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        sys.exit(f"{name}: empty dump {path}")
    return rows


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def pair_stats(name_a, name_b, nll_a, nll_b, rows_a, rows_b, top):
    delta = [a - b for a, b in zip(nll_a, nll_b)]
    n = len(delta)
    mean_d = statistics.mean(delta)
    sd_d = statistics.stdev(delta) if n > 1 else 0.0
    se = sd_d / math.sqrt(n) if n else 0.0
    t = mean_d / se if se > 0 else 0.0
    if sd_d == 0.0:
        verdict = "bit-identical"
    elif abs(t) < 2.0:
        verdict = "symmetric rounding noise (|t| < 2): kernel numerics, not quality"
    elif mean_d > 0:
        verdict = f"systematic bias: {name_a} NLL consistently higher"
    else:
        verdict = f"systematic bias: {name_b} NLL consistently higher"
    worst = sorted(
        ({"pos": a["pos"], "target": a["target"], "nll_a": a["nll"], "nll_b": b["nll"],
          "delta": x}
         for a, b, x in zip(rows_a, rows_b, delta)),
        key=lambda r: abs(r["delta"]), reverse=True)[:top]
    return {
        "delta_mean": mean_d, "delta_stdev": sd_d, "delta_stderr": se, "t": t,
        "delta_min": min(delta), "delta_max": max(delta),
        "delta_mean_abs": statistics.mean(abs(x) for x in delta),
        "delta_rmse": math.sqrt(statistics.mean(x * x for x in delta)),
        "delta_median": statistics.median(delta),
        "frac_a_lower": sum(1 for x in delta if x < 0) / n,
        "pearson_nll": pearson(nll_a, nll_b),
        "verdict": verdict,
        "worst_tokens": worst,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", action="append", required=True, metavar="NAME=JSONL",
                    help="engine dump, repeatable (NAME=path), at least two")
    ap.add_argument("--out", default="ppl-token-diff.json")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    engines = []
    for spec in args.engine:
        if "=" not in spec:
            sys.exit(f"--engine expects NAME=PATH, got {spec}")
        name, path = spec.split("=", 1)
        engines.append((name, path))
    if len(engines) < 2:
        sys.exit("need at least two --engine dumps")

    names = [n for n, _ in engines]
    dumps = [load_dump(n, p) for n, p in engines]
    n = len(dumps[0])
    for name, rows in zip(names, dumps):
        if len(rows) != n:
            sys.exit(f"token count mismatch: {names[0]}={n} {name}={len(rows)}")
    ref = [(r["pos"], r["target"]) for r in dumps[0]]
    for name, rows in zip(names[1:], dumps[1:]):
        if [(r["pos"], r["target"]) for r in rows] != ref:
            sys.exit(f"tokenization diverges: {name} scores a different (pos,target) sequence")

    nll = [[r["nll"] for r in rows] for rows in dumps]
    result = {"tokens": n, "tokenization": {"identical": True}, "engines": {}}
    for name, rows, series in zip(names, dumps, nll):
        mean_nll = statistics.mean(series)
        result["engines"][name] = {"mean_nll": mean_nll, "ppl": math.exp(mean_nll),
                                   "nll_stdev": statistics.stdev(series)}

    result["pairs"] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            stats = pair_stats(names[i], names[j], nll[i], nll[j],
                               dumps[i], dumps[j], args.top)
            key = f"{names[i]}_minus_{names[j]}"
            result["pairs"][key] = stats

    print(f"paired tokens: {n} (tokenization identical across {len(names)} engines)")
    print(f"\n{'engine':<14} {'mean_nll':>10} {'ppl':>10} {'nll_stdev':>10}")
    for name in names:
        e = result["engines"][name]
        print(f"{name:<14} {e['mean_nll']:>10.6f} {e['ppl']:>10.4f} {e['nll_stdev']:>10.4f}")
    print(f"\n{'pair':<28} {'delta_mean':>11} {'stdev':>9} {'t':>6} "
          f"{'frac_first_lower':>18} {'pearson':>8}")
    for key, st in result["pairs"].items():
        print(f"{key:<28} {st['delta_mean']:>+11.6f} {st['delta_stdev']:>9.6f} "
              f"{st['t']:>+6.2f} {st['frac_a_lower']:>18.1%} {st['pearson_nll']:>8.4f}")
    print()
    for key, st in result["pairs"].items():
        print(f"{key}: {st['verdict']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
