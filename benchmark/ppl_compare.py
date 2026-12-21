#!/usr/bin/env python3
"""Cross-engine teacher-forced perplexity comparison: seppia-hip vs ds4-studio.

Methodology (identical for both engines):
  * the first 32 tokens are a context-only prefix (ds4 hardcodes prefix_len=32
    in run_perplexity_file; seppia gets eval_start=32 per JSON-corpus doc),
  * every remaining token is scored exactly once with full preceding context;
    corpus text is chunked to fit --window so no sliding window or ctx
    truncation kicks in on either side,
  * engines run sequentially on the same host (unified-memory GPUs cannot host
    both models at once), speculative decoding off, native model quantization.

The two engines run different model families with different tokenizers
(seppia: Qwen4-35B-A3B GGUF, ds4: DeepSeek-V4-Flash GGUF), so PPL is a
stack-level quality metric, not a numerical-parity check. Per-document scored
token counts are reported to expose tokenizer divergence and truncation.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS4_REPO_DEFAULT = REPO.parent / "ds4-studio"
DEF_SEPPIA_BIN = REPO / "build/gfx1151/seppia"
DEF_SEPPIA_MODEL = REPO / "Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DEF_DS4_BIN = DS4_REPO_DEFAULT / "ds4"
DEF_DS4_MODEL = DS4_REPO_DEFAULT / "ds4flash.gguf"
PREFIX_TOKENS = 32

DS4_LINE_RE = re.compile(
    r"tokens=(\d+) scored=(\d+) nll=([0-9.eE+-]+) avg_nll=([0-9.eE+-]+) ppl=([0-9.eE+-]+)")


def git_rev(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def gpu_info():
    for cmd in (["rocm-smi", "--showproductname"], ["lspci"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
            if cmd[0] == "rocm-smi":
                return out.strip() or None
            lines = [l for l in out.splitlines() if "VGA" in l or "Display" in l]
            if lines:
                return "; ".join(lines)
        except Exception:
            pass
    return None


def ram_total_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except Exception:
        pass
    return None


def chunk_text(text, chunk_chars, min_chars):
    paras = [p.strip() for p in re.split(r"\n{2,}", text.replace("\r\n", "\n")) if p.strip()]
    docs, cur = [], ""

    def flush():
        nonlocal cur
        if cur:
            docs.append(cur)
            cur = ""

    for p in paras:
        while len(p) > chunk_chars:
            cut = p.rfind(" ", 0, chunk_chars)
            if cut <= chunk_chars // 2:
                cut = chunk_chars
            flush()
            docs.append(p[:cut])
            p = p[cut:].lstrip()
        if not cur:
            cur = p
        elif len(cur) + 2 + len(p) <= chunk_chars:
            cur = cur + "\n\n" + p
        else:
            flush()
            cur = p
    flush()
    kept = [d for d in docs if len(d) >= min_chars]
    return docs, kept


def load_corpus(path, chunk_chars, min_chars):
    path = Path(path)
    if path.is_dir():
        sources = sorted(path.glob("*.txt"))
        if not sources:
            sys.exit(f"ppl_compare: no .txt files in {path}")
    elif path.is_file():
        sources = [path]
    else:
        sys.exit(f"ppl_compare: corpus not found: {path}")

    docs = []
    for src in sources:
        text = src.read_text(encoding="utf-8", errors="replace")
        domain = src.stem if path.is_dir() else "corpus"
        raw, kept = chunk_text(text, chunk_chars, min_chars)
        dropped = len(raw) - len(kept)
        if dropped:
            print(f"ppl_compare: {src.name}: dropped {dropped} chunk(s) below "
                  f"{min_chars} chars (< {PREFIX_TOKENS} scorable tokens)", file=sys.stderr)
        for i, d in enumerate(kept):
            docs.append({"id": f"{src.stem}:{i:02d}", "domain": domain, "text": d})
    if not docs:
        sys.exit("ppl_compare: corpus produced no scoreable documents")
    return docs


def run_seppia(args, docs, tmpdir):
    corpus_path = Path(tmpdir) / "seppia_corpus.json"
    out_path = Path(tmpdir) / "seppia_result.json"
    corpus_path.write_text(json.dumps(
        [{"id": d["id"], "domain": d["domain"], "text": d["text"],
          "eval_start": PREFIX_TOKENS} for d in docs], ensure_ascii=False), encoding="utf-8")

    cmd = [args.seppia_bin, "ppl", args.seppia_model,
           "--corpus", str(corpus_path), "--window", str(args.window),
           "--out", str(out_path)]
    for extra in args.seppia_arg:
        cmd += shlex.split(extra)
    print(f"ppl_compare: seppia: {' '.join(cmd)}", flush=True)

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"seppia ppl failed (rc={proc.returncode}):\n{proc.stderr[-4000:]}")
    report = json.loads(out_path.read_text(encoding="utf-8"))
    report["elapsed_s"] = elapsed
    report["cmd"] = cmd
    return report


def run_ds4_doc(args, doc, tmpdir):
    doc_path = Path(tmpdir) / f"ds4_{doc['id'].replace(':', '_')}.txt"
    doc_path.write_text(doc["text"], encoding="utf-8")

    cmd = [args.ds4_bin, "-m", args.ds4_model,
           "--perplexity-file", str(doc_path),
           "-c", str(args.window), "-n", str(args.window)]
    if args.ds4_backend:
        cmd += ["--backend", args.ds4_backend]
    print(f"ppl_compare: ds4: {' '.join(cmd)}", flush=True)

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    elapsed = time.monotonic() - t0
    m = DS4_LINE_RE.search(proc.stdout)
    if proc.returncode != 0 or not m:
        raise RuntimeError(f"ds4 perplexity failed (rc={proc.returncode}) on {doc['id']}:\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return {"id": doc["id"], "domain": doc["domain"],
            "tokens": int(m.group(1)), "scored": int(m.group(2)),
            "sum_nll": float(m.group(3)), "mean_nll": float(m.group(4)),
            "ppl": float(m.group(5)), "elapsed_s": elapsed, "cmd": cmd}


def aggregate(seppia_report, ds4_docs):
    s_tokens = seppia_report["tokens"]
    s_nll = seppia_report["sum_nll"]
    d_tokens = sum(d["scored"] for d in ds4_docs)
    d_nll = sum(d["sum_nll"] for d in ds4_docs)
    s_mean = s_nll / s_tokens if s_tokens else 0.0
    d_mean = d_nll / d_tokens if d_tokens else 0.0
    return {"seppia": {"scored_tokens": s_tokens, "sum_nll": s_nll,
                       "mean_nll": s_mean, "ppl": math.exp(s_mean)},
            "ds4": {"scored_tokens": d_tokens, "sum_nll": d_nll,
                    "mean_nll": d_mean, "ppl": math.exp(d_mean)}}


def print_table(docs, seppia_report, ds4_docs, agg, same_model):
    seppia_by_id = {d["id"]: d for d in seppia_report.get("documents", [])}
    ds4_by_id = {d["id"]: d for d in ds4_docs}

    print(f"\n{'doc':<16} {'sep_ppl':>10} {'ds4_ppl':>10} {'d%':>8} "
          f"{'sep_tok':>8} {'ds4_tok':>8}")
    for doc in docs:
        s = seppia_by_id.get(doc["id"])
        d = ds4_by_id.get(doc["id"])
        if not s or not d:
            print(f"{doc['id']:<16} {'MISSING':>10} {'MISSING':>10}")
            continue
        dpct = (d["ppl"] - s["ppl"]) / s["ppl"] * 100.0 if s["ppl"] else 0.0
        print(f"{doc['id']:<16} {s['ppl']:>10.4f} {d['ppl']:>10.4f} {dpct:>8.2f} "
              f"{s['scored_tokens']:>8} {d['scored']:>8}")

    s, d = agg["seppia"], agg["ds4"]
    delta = (d["ppl"] - s["ppl"]) / s["ppl"] * 100.0 if s["ppl"] else 0.0
    print(f"{'OVERALL':<16} {s['ppl']:>10.4f} {d['ppl']:>10.4f} {delta:>8.2f} "
          f"{s['scored_tokens']:>8} {d['scored_tokens']:>8}")
    print(f"\nlower PPL = better predicted text; delta = (ds4 - seppia) / seppia")
    if same_model:
        print("same model on both engines: delta measures engine numerics divergence, "
              "scored-token gap must be 0")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="text file or directory of .txt documents")
    ap.add_argument("--window", type=int, default=4096,
                    help="shared context length for both engines (default 4096)")
    ap.add_argument("--chars-per-token", type=float, default=3.5,
                    help="corpus chunking estimate (default 3.5)")
    ap.add_argument("--margin", type=float, default=0.9,
                    help="safety factor on chunk size vs window (default 0.9)")
    ap.add_argument("--max-docs", type=int, default=0, help="cap documents (0 = all)")
    ap.add_argument("--seppia-bin", default=str(DEF_SEPPIA_BIN))
    ap.add_argument("--seppia-model", default=str(DEF_SEPPIA_MODEL))
    ap.add_argument("--seppia-arg", action="append", default=[],
                    help="extra flag for seppia ppl (repeatable, shell-quoted)")
    ap.add_argument("--ds4-bin", default=str(DEF_DS4_BIN))
    ap.add_argument("--ds4-model", default=str(DEF_DS4_MODEL))
    ap.add_argument("--ds4-backend", default="rocm", help="ds4 --backend (rocm|cuda|cpu, '' = default)")
    ap.add_argument("--skip-seppia", action="store_true")
    ap.add_argument("--skip-ds4", action="store_true")
    ap.add_argument("--timeout", type=int, default=7200, help="per engine run timeout seconds")
    ap.add_argument("--out", default="ppl-compare-result.json")
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print chunk plan and exit")
    args = ap.parse_args()

    chunk_chars = max(1024, int(args.window * args.chars_per_token * args.margin))
    min_chars = int(PREFIX_TOKENS * 2 * args.chars_per_token)
    docs = load_corpus(args.corpus, chunk_chars, min_chars)
    if args.max_docs > 0:
        docs = docs[: args.max_docs]

    print(f"ppl_compare: window={args.window} chunk_chars={chunk_chars} docs={len(docs)}")
    for d in docs:
        print(f"  {d['id']:<16} {len(d['text']):>7} chars (~{len(d['text']) // args.chars_per_token} tok)")
    if args.dry_run:
        return

    for label, path, skip in (("seppia bin", args.seppia_bin, args.skip_seppia),
                              ("seppia model", args.seppia_model, args.skip_seppia),
                              ("ds4 bin", args.ds4_bin, args.skip_ds4),
                              ("ds4 model", args.ds4_model, args.skip_ds4)):
        if not skip and not Path(path).exists():
            sys.exit(f"ppl_compare: {label} not found: {path}")

    tmpdir = tempfile.mkdtemp(prefix="ppl_compare_")
    result = {
        "test": "ppl_compare",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": {"platform": platform.platform(), "gpu": gpu_info(),
                 "ram_total_gb": ram_total_gb()},
        "window": args.window,
        "corpus": {"path": str(Path(args.corpus).resolve()),
                   "sha256": hashlib.sha256(
                       b"".join(d["text"].encode() for d in docs)).hexdigest(),
                   "docs": len(docs)},
        "prefix_tokens": PREFIX_TOKENS,
        "errors": {},
    }

    seppia_report = None
    if not args.skip_seppia:
        try:
            seppia_report = run_seppia(args, docs, tmpdir)
            result["seppia"] = {"bin": args.seppia_bin, "model": args.seppia_model,
                                "git": git_rev(REPO), **{k: seppia_report.get(k) for k in
                                ("mode", "vocab_size", "window", "stride", "elapsed_s",
                                 "tok_per_s", "corpus_token_ids_fnv1a64")},
                                "documents": seppia_report.get("documents", [])}
        except Exception as e:
            result["errors"]["seppia"] = str(e)
            print(f"ppl_compare: SEPPIA FAILED: {e}", file=sys.stderr)

    ds4_docs = []
    if not args.skip_ds4:
        for doc in docs:
            try:
                ds4_docs.append(run_ds4_doc(args, doc, tmpdir))
            except Exception as e:
                result["errors"][f"ds4:{doc['id']}"] = str(e)
                print(f"ppl_compare: DS4 FAILED on {doc['id']}: {e}", file=sys.stderr)

    if not args.keep_tmp:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if seppia_report is None and not ds4_docs:
        sys.exit("ppl_compare: both engines failed; see errors above")

    if seppia_report and ds4_docs:
        agg = aggregate(seppia_report, ds4_docs)
        same_model = Path(args.seppia_model).resolve() == Path(args.ds4_model).resolve()
        result["aggregate"] = agg
        result["ds4"] = {"bin": args.ds4_bin, "model": args.ds4_model,
                         "git": git_rev(Path(args.ds4_bin).parent),
                         "documents": ds4_docs}
        result["comparison"] = {
            "same_model": same_model,
            "ppl_delta_ds4_minus_seppia": agg["ds4"]["ppl"] - agg["seppia"]["ppl"],
            "ppl_delta_pct": (agg["ds4"]["ppl"] - agg["seppia"]["ppl"]) / agg["seppia"]["ppl"] * 100.0
            if agg["seppia"]["ppl"] else None,
            "scored_token_gap": agg["seppia"]["scored_tokens"] - agg["ds4"]["scored_tokens"],
            "note": ("same model on both engines: PPL delta is engine numerics divergence "
                     "(kernels, dequant, accumulation order); scored_token_gap must be 0 "
                     "or tokenization diverges (e.g. BOS handling)"
                     if same_model else
                     "different model families and tokenizers: PPL is a stack-level quality "
                     "metric, not numerical parity; scored_token_gap exposes tokenizer divergence"),
        }
        print_table(docs, seppia_report, ds4_docs, agg, same_model)
    elif seppia_report:
        print(f"\nseppia only: ppl={seppia_report['ppl']:.4f} tokens={seppia_report['tokens']}")
    else:
        tokens = sum(d["scored"] for d in ds4_docs)
        nll = sum(d["sum_nll"] for d in ds4_docs)
        print(f"\nds4 only: ppl={math.exp(nll / tokens):.4f} tokens={tokens}")

    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"ppl_compare: wrote {args.out}")
    if result["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
