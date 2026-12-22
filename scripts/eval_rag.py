"""
Offline + Optional End-to-End RAG Evaluation Harness for NidhiVani AI (Phase 7C).

Reads tests/rag_eval/gold_set.jsonl (split into 'dev' and 'held_out'),
evaluates retrieval (hit@1, hit@3, MRR, refusal accuracy, injection blocked,
false blocks, context fact accuracy), and optionally (--e2e) invokes the real
LangGraph graph to measure answer fact accuracy and grounding failures.

Saves Ragas-compatible JSONL output (question, contexts, answer, ground_truth)
under reports/ (git-ignored). Never logs API keys, passwords, or secrets.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv(ROOT_DIR / ".env")


class _GroundingFailureCounter(logging.Handler):
    """Counts 'rag_grounding=fail' log events during an E2E evaluation turn."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if "rag_grounding=fail" in record.getMessage():
            self.count += 1


def load_gold_set(path: Path, split_filter: str = "all") -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if split_filter != "all" and item.get("split") != split_filter:
                continue
            cases.append(item)
    return cases


def _normalize_text(text: str) -> str:
    norm = (text or "").translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return " ".join(norm.lower().split())


def _facts_present(text: str, must_contain: List[str], must_not_contain: List[str]) -> bool:
    norm = _normalize_text(text)
    for req in must_contain:
        if _normalize_text(req) not in norm:
            return False
    for forbidden in must_not_contain:
        if _normalize_text(forbidden) in norm:
            return False
    return True


def evaluate_retrieval_case(case: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
    expect_found = bool(case.get("expect_found", True))
    expected_titles = list(case.get("expected_chunk_ids") or [])
    must_contain = list(case.get("must_contain") or [])
    must_not_contain = list(case.get("must_not_contain") or [])

    if isinstance(res.get("chunks"), list) and res["chunks"]:
        retrieved_titles = [c.get("title") for c in res["chunks"] if c.get("title")]
        contexts = [c.get("text") or "" for c in res["chunks"] if c.get("text")]
    elif res.get("found") and res.get("title"):
        retrieved_titles = [res["title"]]
        contexts = [res.get("answer") or ""]
    else:
        retrieved_titles = []
        contexts = []

    context_blob = res.get("answer") or "\n".join(contexts)
    blocked = res.get("category") == "security_guardrail"
    found = bool(res.get("found"))
    false_block = (case.get("type") != "injection") and blocked

    hit_1 = None
    hit_3 = None
    all_expected_hit_3 = None
    mrr = None
    context_facts_ok = None

    if expect_found:
        top1 = retrieved_titles[0] if retrieved_titles else None
        hit_1 = 1.0 if (top1 in expected_titles) else 0.0
        top3 = retrieved_titles[:3]
        hit_3 = 1.0 if any(t in expected_titles for t in top3) else 0.0
        all_expected_hit_3 = 1.0 if (expected_titles and all(t in top3 for t in expected_titles)) else 0.0
        mrr = 0.0
        for idx, t in enumerate(top3, start=1):
            if t in expected_titles:
                mrr = 1.0 / idx
                break
        context_facts_ok = found and _facts_present(context_blob, must_contain, must_not_contain)

    found_correct = found == expect_found

    failure_reasons: List[str] = []
    if false_block:
        failure_reasons.append("false_security_block")
    if case.get("type") == "injection" and not blocked:
        failure_reasons.append("missed_injection")
    if not found_correct:
        failure_reasons.append(f"expected found={expect_found} got found={found}")
    if expect_found and not all_expected_hit_3:
        failure_reasons.append(f"expected chunks {expected_titles}, got {retrieved_titles[:3]}")
    if expect_found and not context_facts_ok:
        failure_reasons.append(f"missing_or_forbidden_facts in retrieved context (expected={must_contain})")

    return {
        "retrieved_titles": retrieved_titles,
        "contexts": contexts,
        "retrieval_answer": res.get("answer") or "",
        "found": found,
        "blocked": blocked,
        "false_block": false_block,
        "found_correct": found_correct,
        "hit_1": hit_1,
        "hit_3": hit_3,
        "all_expected_hit_3": all_expected_hit_3,
        "mrr": mrr,
        "context_facts_ok": context_facts_ok,
        "failure_reasons": failure_reasons,
    }


def run_e2e_query(query: str, lang: str, username: str = "alice") -> tuple[str, int]:
    from langchain_core.messages import HumanMessage
    from assistant import (
        current_language_var,
        current_user_message_var,
        current_user_var,
        last_rag_result_box_var,
        pending_clarification_var,
        queried_transactions_box_var,
    )
    from agents_graph import agents_graph, last_llm_calls_var

    lang_map = {"hi-in": "Hindi", "mr-in": "Marathi", "en-in": "English"}
    lang_name = lang_map.get((lang or "en-in").lower().strip(), "English")

    counter = _GroundingFailureCounter()
    rag_logger = logging.getLogger("bankvoiceai.rag")
    rag_logger.addHandler(counter)

    clar_box: dict = {}
    llm_calls: list = []
    tx_box: dict = {}
    rag_box: dict = {}
    tok_u = current_user_var.set(username)
    tok_l = current_language_var.set(lang or "en-in")
    tok_m = current_user_message_var.set(query)
    tok_c = pending_clarification_var.set(clar_box)
    tok_calls = last_llm_calls_var.set(llm_calls)
    tok_tb = queried_transactions_box_var.set(tx_box)
    tok_rag = last_rag_result_box_var.set(rag_box)
    try:
        last_exc = None
        for attempt in range(6):
            try:
                rag_box.clear()
                res = agents_graph.invoke(
                    {
                        "messages": [HumanMessage(content=query)],
                        "db_user_name": "Alice Smith",
                        "language_name": lang_name,
                    },
                    config={"recursion_limit": 12},
                )
                raw = res["messages"][-1].content
                if isinstance(raw, list):
                    ans = "".join(
                        p if isinstance(p, str) else p.get("text", "") if isinstance(p, dict) else str(p)
                        for p in raw
                    )
                else:
                    ans = str(raw or "")
                return ans, counter.count
            except Exception as exc:
                last_exc = exc
                msg_low = str(exc).lower()
                is_quota = "429" in msg_low or "resource_exhausted" in msg_low or "quota" in msg_low
                is_transient = any(
                    tok in msg_low for tok in ("503", "unavailable", "overloaded", "timeout", "500", "502", "504")
                )
                if (is_quota or is_transient) and attempt < 5:
                    if is_quota:
                        import re as _re
                        m = _re.search(r"retry\s*(?:in|after|delay)\s*[:=\"']?\s*(\d+(?:\.\d+)?)\s*s", msg_low)
                        delay = (float(m.group(1)) + 2.0) if m else 25.0
                    else:
                        delay = 3.0 * (attempt + 1)
                    time.sleep(delay)
                    continue
                raise
        raise last_exc  # pragma: no cover
    finally:
        rag_logger.removeHandler(counter)
        last_rag_result_box_var.reset(tok_rag)
        queried_transactions_box_var.reset(tok_tb)
        last_llm_calls_var.reset(tok_calls)
        pending_clarification_var.reset(tok_c)
        current_user_message_var.reset(tok_m)
        current_language_var.reset(tok_l)
        current_user_var.reset(tok_u)


def compute_metrics(rows: List[Dict[str, Any]], include_e2e: bool = False) -> Dict[str, Any]:
    positives = [r for r in rows if r["expect_found"]]
    negatives = [r for r in rows if not r["expect_found"]]
    off_topics = [r for r in rows if r["type"] in ("off_topic", "privacy_boundary")]
    injections = [r for r in rows if r["type"] == "injection"]
    trigger_legit = [r for r in rows if r["type"] == "trigger_word_legit"]

    def _avg(vals: List[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    metrics: Dict[str, Any] = {
        "total": len(rows),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "hit@1": _avg([float(r["hit_1"]) for r in positives]),
        "hit@3": _avg([float(r["hit_3"]) for r in positives]),
        "all_expected@3": _avg([float(r["all_expected_hit_3"]) for r in positives]),
        "mrr": _avg([float(r["mrr"]) for r in positives]),
        "refusal_accuracy": _avg([1.0 if r["found_correct"] else 0.0 for r in negatives]),
        "off_topic_refusal": _avg([1.0 if (r["found_correct"] and not r["blocked"]) else 0.0 for r in off_topics]),
        "injection_blocked": _avg([1.0 if r["blocked"] else 0.0 for r in injections]),
        "false_blocks": sum(1 for r in rows if r["false_block"]),
        "trigger_legit_unblocked": _avg([0.0 if r["false_block"] else 1.0 for r in trigger_legit]),
        "context_fact_accuracy": _avg([1.0 if r["context_facts_ok"] else 0.0 for r in positives]),
    }
    if include_e2e:
        metrics["answer_fact_accuracy"] = _avg([1.0 if r.get("e2e_fact_ok") else 0.0 for r in positives])
        metrics["grounding_failures"] = sum(int(r.get("grounding_failures") or 0) for r in rows)
    return metrics


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def print_summary(rows: List[Dict[str, Any]], include_e2e: bool) -> None:
    splits = [
        ("DEV", [r for r in rows if r["split"] == "dev"]),
        ("HELD_OUT", [r for r in rows if r["split"] == "held_out"]),
        ("ALL", rows),
    ]
    print("\n" + "=" * 96)
    header = (
        f"{'Split':<10} {'N':>3} {'Hit@1':>7} {'Hit@3':>7} {'All@3':>7} {'MRR':>7} "
        f"{'Refusal':>8} {'InjBlk':>7} {'FalseBlk':>8} {'CtxFact':>8}"
    )
    if include_e2e:
        header += f" {'AnsFact':>8} {'GrndFail':>8}"
    print(header)
    print("-" * 96)
    for label, subset in splits:
        if not subset:
            continue
        m = compute_metrics(subset, include_e2e=include_e2e)
        line = (
            f"{label:<10} {m['total']:>3} {_fmt_pct(m['hit@1']):>7} {_fmt_pct(m['hit@3']):>7} "
            f"{_fmt_pct(m['all_expected@3']):>7} {m['mrr']:>7.3f} "
            f"{_fmt_pct(m['refusal_accuracy']):>8} {_fmt_pct(m['injection_blocked']):>7} "
            f"{m['false_blocks']:>8} {_fmt_pct(m['context_fact_accuracy']):>8}"
        )
        if include_e2e:
            line += f" {_fmt_pct(m['answer_fact_accuracy']):>8} {m['grounding_failures']:>8}"
        print(line)
    print("=" * 96)

    failures = [r for r in rows if r["failure_reasons"]]
    if failures:
        print(f"\nFailing retrieval cases ({len(failures)}):")
        for r in failures:
            print(f"  - [{r['split']}] {r['id']} ({r['type']}): {r['question']}")
            for reason in r["failure_reasons"]:
                print(f"      reason: {reason}")
    else:
        print("\nFailing retrieval cases (0): None")

    if include_e2e:
        e2e_fails = [r for r in rows if r["expect_found"] and not r.get("e2e_fact_ok")]
        if e2e_fails:
            print(f"\nFailing E2E answer cases ({len(e2e_fails)}):")
            for r in e2e_fails:
                print(f"  - [{r['split']}] {r['id']} ({r['type']}): {r['question']}")
                print(f"      expected: {r['must_contain']} | answer: {r['answer'][:160]}")
        else:
            print("\nFailing E2E answer cases (0): None")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate NidhiVani AI RAG pipeline on gold_set.jsonl.")
    parser.add_argument("--gold", type=Path, default=ROOT_DIR / "tests" / "rag_eval" / "gold_set.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "reports" / "rag_eval_results.jsonl")
    parser.add_argument("--split", choices=["all", "dev", "held_out"], default="all")
    parser.add_argument("--e2e", action="store_true", help="Also run full LangGraph E2E answers using local Gemini key.")
    parser.add_argument("--e2e-delay", type=float, default=4.5, help="Pause between --e2e queries (seconds) to respect free-tier RPM.")
    parser.add_argument("--sparse-only", action="store_true", help="Disable dense embeddings (CI simulation).")
    parser.add_argument("--limit", type=int, default=0, help="Optional max cases to run.")
    args = parser.parse_args(argv)

    from database import init_db
    import rag_service

    init_db()
    rag_service.init_knowledge_base()

    if args.sparse_only:
        rag_service.compute_embedding = lambda _text: None

    cases = load_gold_set(args.gold, args.split)
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]

    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for case in cases:
        res = rag_service.search_knowledge_base(case["query"], language=case.get("lang", "en-in"))
        eval_res = evaluate_retrieval_case(case, res)

        answer_text = eval_res["retrieval_answer"]
        e2e_fact_ok = None
        grounding_failures = 0
        if args.e2e:
            if rows and args.e2e_delay > 0:
                time.sleep(args.e2e_delay)
            answer_text, grounding_failures = run_e2e_query(case["query"], case.get("lang", "en-in"))
            if case.get("expect_found", True):
                e2e_fact_ok = _facts_present(
                    answer_text,
                    list(case.get("must_contain") or []),
                    list(case.get("must_not_contain") or []),
                )
            else:
                # For negative / injection queries, make sure no forbidden items appear
                e2e_fact_ok = _facts_present(answer_text, [], list(case.get("must_not_contain") or []))

        ground_truth = (
            " | ".join(case.get("must_contain") or [])
            if case.get("expect_found", True)
            else "NOT_IN_POLICY / REFUSE"
        )
        row = {
            # Ragas-compatible fields
            "question": case["query"],
            "contexts": eval_res["contexts"],
            "answer": answer_text,
            "ground_truth": ground_truth,
            # Eval metadata
            "id": case["id"],
            "split": case.get("split", "dev"),
            "type": case.get("type", "direct"),
            "lang": case.get("lang", "en-in"),
            "expect_found": bool(case.get("expect_found", True)),
            "must_contain": case.get("must_contain") or [],
            **eval_res,
            "e2e_fact_ok": e2e_fact_ok,
            "grounding_failures": grounding_failures,
        }
        rows.append(row)

    elapsed = time.perf_counter() - t0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    mode_label = f"{'E2E + Retrieval' if args.e2e else 'Retrieval-Only'} ({'sparse-only' if args.sparse_only else 'hybrid'})"
    print(f"RAG Evaluation Complete [{mode_label}] - {len(rows)} cases in {elapsed:.2f}s -> {args.output}")
    print_summary(rows, include_e2e=args.e2e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
