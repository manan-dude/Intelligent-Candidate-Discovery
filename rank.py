#!/usr/bin/env python3
"""
Single-command entry point for the Redrob candidate-ranking challenge.

    python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv

Pipeline (designed to run on CPU, no network, under 5 minutes for 100K):

    1. Load the candidate pool (streaming JSONL / .gz) and the job description.
    2. Stage A  - cheap lexical pre-filter over the whole pool -> ~2,500 shortlist.
    3. Stage B  - semantic similarity (MiniLM, offline; TF-IDF fallback) on the
                  shortlist only, then JD-aware hybrid scoring + honeypot guard.
    4. Sort by score desc (ties broken by candidate_id asc, per the spec), take
       the top 100, and write the submission CSV with fact-grounded reasoning.

Embedding only the shortlist (not all 100K) is what keeps Stage B inside the
compute budget; the lexical pre-filter is recall-oriented so genuine matches are
not dropped before re-ranking.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_candidates, load_job_description  # noqa: E402
from src.prefilter import shortlist  # noqa: E402
from src.embedder import SemanticScorer  # noqa: E402
from src.scorer import CandidateScorer  # noqa: E402
from src import jd_profile as jd  # noqa: E402

DEFAULT_CANDIDATES = ROOT / "data" / "candidates.jsonl"
DEFAULT_JD = ROOT / "data" / "job_description.docx"
DEFAULT_OUT = ROOT / "output" / "submission.csv"

HEADER = ["candidate_id", "rank", "score", "reasoning"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Redrob top-100 candidate ranker")
    p.add_argument("--candidates", "-c", default=str(DEFAULT_CANDIDATES),
                   help="Path to candidates .jsonl or .jsonl.gz")
    p.add_argument("--job", "-j", default=str(DEFAULT_JD),
                   help="Path to job description (.docx / .md / .txt)")
    p.add_argument("--out", "-o", default=str(DEFAULT_OUT),
                   help="Output submission CSV path")
    p.add_argument("--shortlist", type=int, default=2500,
                   help="Candidates kept after the lexical pre-filter (Stage A)")
    p.add_argument("--top", type=int, default=100,
                   help="Number of ranked rows to emit (spec requires 100)")
    p.add_argument("--no-embeddings", action="store_true",
                   help="Skip MiniLM and use the offline TF-IDF cosine backend")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()

    def stamp(msg, since):
        print(f"   ({time.time() - since:5.1f}s) {msg}")

    # 1. Load -----------------------------------------------------------------
    print("[1/4] Loading candidates and job description...")
    t = time.time()
    candidates = load_candidates(args.candidates)
    load_job_description(args.job)  # validate it parses; we embed a distilled query
    stamp(f"loaded {len(candidates)} candidates", t)

    # 2. Stage A: lexical pre-filter -----------------------------------------
    print(f"[2/4] Stage A - lexical pre-filter -> top {args.shortlist} shortlist...")
    t = time.time()
    kept = shortlist(candidates, top_n=args.shortlist)
    stamp(f"shortlisted {len(kept)} candidates", t)

    # 3. Stage B: semantic + hybrid scoring ----------------------------------
    print("[3/4] Stage B - semantic similarity + JD-aware hybrid scoring...")
    t = time.time()
    cand_texts = [ev["all_text"] for (_, _, ev) in kept]
    sem = SemanticScorer(use_embeddings=not args.no_embeddings)
    sims = sem.score(cand_texts, jd.JD_QUERY.lower())
    stamp(f"semantic backend = {sem.backend}", t)

    t = time.time()
    scorer = CandidateScorer()
    scored = []
    for pos, (_, cand, ev) in enumerate(kept):
        result = scorer.score(cand, ev, sims[pos])
        result["score"] = round(result["score"], 6)
        scored.append(result)
    stamp(f"scored {len(scored)} candidates", t)

    # 4. Rank + write ---------------------------------------------------------
    # Sort by score desc, then candidate_id asc so equal scores satisfy the
    # validator's deterministic tie-break rule.
    scored.sort(key=lambda r: (-r["score"], r["candidate_id"]))
    top = scored[: args.top]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for rank, r in enumerate(top, 1):
            writer.writerow([r["candidate_id"], rank, f"{r['score']:.6f}", r["reasoning"]])

    # Report ------------------------------------------------------------------
    honeypots = sum(1 for r in top if "honeypot" in r["flags"])
    print(f"[4/4] Wrote {len(top)} rows -> {out_path}")
    print(f"      honeypots in top-{len(top)}: {honeypots} "
          f"({100.0 * honeypots / max(1, len(top)):.1f}%) "
          f"[disqualified above 10%]")
    if len(top) < args.top:
        print(f"      WARNING: only {len(top)} candidates available "
              f"(<{args.top}); submission will be incomplete.")
    print("\n      Top 5 preview:")
    for rank, r in enumerate(top[:5], 1):
        print(f"        {rank}. {r['candidate_id']}  score={r['score']:.4f}  {r['components']}")
        print(f"           {r['reasoning']}")
    print(f"\nTotal wall-clock: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
