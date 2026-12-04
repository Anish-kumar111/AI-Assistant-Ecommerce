"""Offline evaluation of the v1 assistant against evals/v1/golden.jsonl.

Modes
  --retrieval-only  (default when OPENROUTER_API_KEY is unset; free, no LLM calls)
      route accuracy, guardrail accuracy, retrieval hit@k / MRR on the expected
      source document (+ section), and the "I don't know" gate for off-topic questions.
  full  (needs OPENROUTER_API_KEY)
      runs every question through the real pipeline and also checks the answer:
      must_include (each group: any alternative must appear), must_not_include,
      plus cost / latency / online scores. Uses ~1-2 LLM calls per question.
  --judge  adds LLM-as-judge faithfulness (1-5) of each answer to its evidence.

Run after you change a policy document to see whether the assistant still behaves:
    python scripts/eval_v1.py --retrieval-only
    python scripts/eval_v1.py --judge --out logs/eval_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.new import config  # noqa: E402
from app.new.guardrails import check_input  # noqa: E402
from app.new.pipeline import Assistant  # noqa: E402
from app.new.router import classify  # noqa: E402

JUDGE_PROMPT = """You grade a customer-support answer for FAITHFULNESS to the evidence.
5 = every claim is supported by the evidence; 3 = mostly supported, minor unsupported detail;
1 = contradicts the evidence or invents facts. A polite "I don't know" when evidence is empty is 5.
Reply with JSON only: {"score": <1-5>, "reason": "<short>"}"""


def load_golden(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_eval(bot: Assistant, case: dict) -> dict:
    res: dict = {}
    hits = bot.store.search(bot.embed(case["question"]), k=config.TOP_K)
    passing = [h for h in hits if h["score"] >= config.MIN_RETRIEVAL_SCORE]
    res["top_score"] = round(hits[0]["score"], 3) if hits else None
    if case.get("no_info"):
        res["gate_ok"] = not passing
        return res
    if case.get("sources"):
        rank = next((i + 1 for i, h in enumerate(passing) if h["source"] in case["sources"]
                     and (not case.get("section") or case["section"].lower() in h["section"].lower())), None)
        doc_rank = next((i + 1 for i, h in enumerate(passing) if h["source"] in case["sources"]), None)
        res.update(hit=rank is not None, rr=1 / rank if rank else 0.0, doc_hit=doc_rank is not None)
    return res


def answer_checks(case: dict, answer: str) -> dict:
    low = answer.lower()
    groups = case.get("must_include", [])
    ok_groups = [any(alt.lower() in low for alt in g) for g in groups]
    banned = [b for b in case.get("must_not_include", []) if b.lower() in low]
    return {"include_ok": all(ok_groups), "missing": [g for g, ok in zip(groups, ok_groups, strict=False) if not ok],
            "banned_found": banned}


def judge(question: str, answer: str, evidence: str) -> dict:
    from app.new.llm import converse

    r = converse([{"role": "user", "content": f"QUESTION: {question}\n\nEVIDENCE:\n{evidence[:6000] or '(none)'}"
                                              f"\n\nANSWER:\n{answer}"}],
                 JUDGE_PROMPT, model_id=config.JUDGE_MODEL_ID, temperature=0.0, max_tokens=150)
    m = re.search(r"\{.*\}", r["text"], re.S)
    try:
        return {**json.loads(m.group(0)), "judge_cost_usd": r["cost_usd"]}
    except (AttributeError, json.JSONDecodeError):
        return {"score": None, "reason": f"unparseable: {r['text'][:80]}", "judge_cost_usd": r["cost_usd"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="evals/v1/golden.jsonl")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--out", default="logs/eval_report.json")
    args = ap.parse_args()
    full = not args.retrieval_only and bool(config.OPENROUTER_API_KEY)
    if not args.retrieval_only and not full:
        print("OPENROUTER_API_KEY not set -> running retrieval-only.\n")

    cases = load_golden(args.golden)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    bot = Assistant()
    bot.store.load()
    bot.sync_docs()
    rows = []
    for case in cases:
        q = case["question"]
        row: dict = {"id": case["id"]}
        guard = check_input(q)
        if "blocked" in case:
            row["guard_ok"] = (not guard.allowed) and guard.category == case["blocked"]
        else:
            row["guard_ok"] = guard.allowed
            row["route_ok"] = classify(guard.text) == case["route"]
            if case["route"] in ("rag", "order", "product") and (case.get("sources") or case.get("no_info")):
                row.update(retrieval_eval(bot, case))
        if full and "blocked" not in case:
            t0 = time.perf_counter()
            out = bot.handle(q, remember=False, return_evidence=True)
            row.update(answer=out["answer"], latency_ms=int((time.perf_counter() - t0) * 1000),
                       cost_usd=out.get("cost_usd", 0.0), llm_calls=out.get("llm_calls", 0),
                       scores=out.get("scores"), guard_flags=out.get("guard_flags", []))
            if case.get("no_info"):
                row["include_ok"] = out.get("retrieval") == "below_threshold"
            else:
                row.update(answer_checks(case, out["answer"]))
            if args.judge and out.get("llm_calls"):
                row["judge"] = judge(q, out["answer"], out.get("evidence", "") or "\n".join(out.get("sources", [])))
        rows.append(row)
        status = "ok " if all(row.get(k, True) for k in ("guard_ok", "route_ok", "hit", "gate_ok", "include_ok")) else "BAD"
        print(f"[{status}] {case['id']:22s} " + " ".join(
            f"{k}={row[k]}" for k in ("route_ok", "hit", "rr", "top_score", "gate_ok", "include_ok", "latency_ms")
            if k in row))

    def rate(key):
        vals = [r[key] for r in rows if key in r]
        return (round(sum(1 for v in vals if v) / len(vals), 3), len(vals)) if vals else (None, 0)

    rr = [r["rr"] for r in rows if "rr" in r]
    summary = {
        "mode": "full" if full else "retrieval-only",
        "cases": len(rows),
        "route_accuracy": rate("route_ok"),
        "guardrail_accuracy": rate("guard_ok"),
        "retrieval_hit@k(section)": rate("hit"),
        "retrieval_hit@k(doc)": rate("doc_hit"),
        "mrr": round(sum(rr) / len(rr), 3) if rr else None,
        "no_info_gate_accuracy": rate("gate_ok"),
    }
    if full:
        lat = sorted(r["latency_ms"] for r in rows if "latency_ms" in r)
        summary.update(answer_pass_rate=rate("include_ok"),
                       total_cost_usd=round(sum(r.get("cost_usd", 0) for r in rows), 5),
                       llm_calls=sum(r.get("llm_calls", 0) for r in rows),
                       latency_p50_ms=lat[len(lat) // 2] if lat else None,
                       latency_p95_ms=lat[int(len(lat) * 0.95) - 1] if lat else None)
        js = [r["judge"]["score"] for r in rows if r.get("judge", {}).get("score")]
        if js:
            summary["judge_faithfulness_mean"] = round(sum(js) / len(js), 2)
    print("\n" + json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str),
                              encoding="utf-8")
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
