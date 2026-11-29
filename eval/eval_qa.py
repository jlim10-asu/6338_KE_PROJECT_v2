"""FR-5 to FR-8 evaluation: GraphRAG vs. vector-only baseline on eval/gold/eval_queries.json.

  routing           graph only: template_id matches the gold (FR-5 to FR-7); out-of-scope questions must be declined (FR-5)
  flagged           sentences with a missing or unknown citation (FR-8)
  faithfulness      judge splits the answer into claims; supported / all, against the retrieved rows (RAGAS)
  answer_relevancy  judge writes 3 questions the answer answers; mean cosine to the real question (RAGAS)
  context_recall    gold claims supported by the retrieved rows / all gold claims (RAGAS)
  timing            route, retrieval, generation and end-to-end ms; reported only (it depends on the API, so no target)
Judge = Claude Opus 5.5, a different model from the generator (Sonnet 5.5). Gold questions are drafted outside the Claude
family. Graph vs. baseline is compared per question: mean difference, wins / ties / losses, bootstrap 95% CI (seed 42).
Out-of-scope ("unsupported") questions run on the graph system only and are not judged; they test that it declines.

  python eval/eval_qa.py --check                       validate eval_queries.json (no database, no API calls)
  python eval/eval_qa.py [--fresh] [--only Q01,Q02]    run the evaluation (cached LLM calls unless --fresh)
  python eval/eval_qa.py --score-rubric [--second results/qa_rubric_llm.csv]
Outputs: results/eval_qa.json, eval_qa_rows.csv, qa_rubric.csv, qa_rubric_key.json; --score-rubric: qa_rubric_summary.json
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from config import RESULTS
from s8_qa.schemas import TEMPLATE_PATH

GOLD = Path(__file__).resolve().parent / "gold" / "eval_queries.json"
JUDGE_MODEL, JUDGE_EFFORT, JUDGE_VERSION = "claude-opus-5-5", "medium", "j1"
SYSTEMS = ("graph", "baseline")
METRICS = ("faithfulness", "answer_relevancy", "context_recall")
EXPECTED_MIX = {"local": 8, "cross_paper": 4, "aggregate": 5, "global": 3, "unsupported": 2}
FAITH_MIN, ROUTING_MIN, RUBRIC_MIN = 0.80, 0.85, 3.5
SEED, N_BOOT = 42, 2000


# ---------------- Gold set ----------------
def load_gold(path=None):
    """Read the gold questions and list every problem that would break or bias the run."""
    path = path or GOLD
    if not path.exists():
        sys.exit(f"{path} not found: draft it first (eval/export_qa_candidates.py, then the gold-question brief)")
    qs = json.load(open(path))["questions"]
    errors, ids = [], [q.get("id") for q in qs]
    if dups := sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"duplicate ids: {dups}")
    for q in qs:
        qid, pt, tid = q.get("id", "?"), q.get("path_type"), q.get("template_id")
        errors += [f"{qid}: missing {f}" for f in ("id", "question", "path_type", "gold_answer") if not q.get(f)]
        if pt == "unsupported":
            if tid is not None:
                errors.append(f"{qid}: template_id must be null for an unsupported question")
        elif TEMPLATE_PATH.get(tid) != pt:
            errors.append(f"{qid}: template_id {tid!r} does not answer {pt!r} questions")
        elif not q.get("gold_claims"):
            errors.append(f"{qid}: gold_claims is empty (context recall divides by its length)")
    mix = Counter(q.get("path_type") for q in qs)
    warnings = [f"{pt}: {mix.get(pt, 0)} questions, planned {n}" for pt, n in EXPECTED_MIX.items() if mix.get(pt, 0) != n]
    return qs, errors, warnings, dict(mix)


# ---------------- Judge (RAGAS-style metrics) ----------------
class Claim(BaseModel):
    claim: str = Field(description="One atomic factual claim made by the answer")
    supported: bool = Field(description="True only if the context states it or it follows directly")


class Faithfulness(BaseModel):
    claims: list[Claim]


class GoldVerdict(BaseModel):
    n: int = Field(description="Number of the gold claim")
    in_context: bool = Field(description="True if the context supports the gold claim")


class Recall(BaseModel):
    verdicts: list[GoldVerdict]


class Relevancy(BaseModel):
    questions: list[str] = Field(description="Exactly 3 different questions this answer would answer")


FAITH = ("Split the answer into atomic factual claims and decide for each whether the context supports it (states it or it "
         "follows directly). Numbers must match exactly. Judge only against the context.")
RECALL = "For each numbered gold claim, decide whether the context supports it. Return one verdict per gold claim."
RELEVANCY = "Write exactly 3 different questions that the answer would be a good answer to, based only on its content."


def judge(schema, system, user, metric):
    from core.llm import llm_json, LLMStop
    try:
        raw, _ = llm_json(schema, system, user, tag=f"judge_{metric}", version=JUDGE_VERSION, effort=JUDGE_EFFORT, model=JUDGE_MODEL)
        return schema.model_validate_json(raw)
    except LLMStop:
        return None


def metrics(q, out):
    from core.embed import qa_embed
    from s8_qa.graphrag import render_rows
    ctx = render_rows(out["retrieval"]["results"]) or "(no rows)"
    ans = " ".join(s["text"] for s in out["sentences"])
    gold = "\n".join(f"{i}. {c}" for i, c in enumerate(q["gold_claims"], 1))
    m = {}
    if f := judge(Faithfulness, FAITH, f"<context>\n{ctx}\n</context>\n<answer>{ans}</answer>", "faith"):
        m["faithfulness"] = round(float(np.mean([c.supported for c in f.claims])), 3) if f.claims else None
    if r := judge(Recall, RECALL, f"<gold_claims>\n{gold}\n</gold_claims>\n<context>\n{ctx}\n</context>", "recall"):
        hits = {v.n for v in r.verdicts if v.in_context}
        m["context_recall"] = round(len(hits & set(range(1, len(q["gold_claims"]) + 1))) / len(q["gold_claims"]), 3)
    if (rel := judge(Relevancy, RELEVANCY, f"<answer>{ans}</answer>", "relevancy")) and rel.questions:
        qv, gv = np.array(qa_embed([q["question"]])[0]), np.array(qa_embed(rel.questions[:3]))
        m["answer_relevancy"] = round(float(np.mean(gv @ qv)), 3)
    return m


# ---------------- Statistics ----------------
def mean(d, col):
    return round(float(d[col].mean()), 3) if col in d and d[col].notna().any() else None


def paired(df, col):
    """Graph minus baseline, per question: mean difference, wins / ties / losses and a bootstrap 95% CI."""
    if col not in df:
        return None
    w = df.pivot(index="id", columns="system", values=col).dropna()
    if w.empty or not set(SYSTEMS) <= set(w.columns):
        return None
    d = (w["graph"] - w["baseline"]).to_numpy(dtype=float)
    boots = np.random.default_rng(SEED).choice(d, (N_BOOT, len(d))).mean(axis=1)
    return {"n": len(d), "mean_diff": round(float(d.mean()), 3),
            "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}


def timing(d):
    return {c: {"median": float(d[c].median()), "p95": float(np.percentile(d[c], 95))}
            for c in ("route_ms", "retrieval_ms", "generate_ms", "end_to_end_ms") if c in d and len(d)}


def summary(d):
    return {"n": len(d), **{m: mean(d, m) for m in METRICS}, "flagged_sentences": int(d.flagged.sum()),
            "routing_accuracy": mean(d, "route_ok"), "timing_ms": timing(d)}


# ---------------- Run ----------------
def run(args):
    from core.embed import QA_EMBED_MODEL, qa_embed
    from s8_qa import graphrag
    qs, errors, warnings, mix = load_gold()
    if errors:
        sys.exit("eval_queries.json has errors (run --check):\n  " + "\n  ".join(errors))
    for w in warnings:
        print("warning:", w)
    qs = [q for q in qs if not args.only or q["id"] in args.only.split(",")]
    qa_embed(["warm up"])  # load the embedding model once, outside the timers

    rows, outs = [], {}
    for q in qs:
        unsupported = q["path_type"] == "unsupported"
        for mode in ("graph",) if unsupported else SYSTEMS:  # sequential, one call at a time
            out = outs[(q["id"], mode)] = graphrag.answer(q["question"], mode=mode, use_cache=not args.fresh)
            graph = mode == "graph"
            row = {"id": q["id"], "system": mode, "gold_path": q["path_type"], "gold_template": q["template_id"],
                   "path_type": out["path_type"], "template_id": out["template_id"],
                   "route_ok": float(out["template_id"] == q["template_id"]) if graph else np.nan,
                   "declined": out["template_id"] is None if graph else None,
                   "flagged": len(out["flagged"]), "insufficient_context": out["insufficient_context"],
                   "uncached": out["uncached"], **{f"{k}_ms": v for k, v in out["timing_ms"].items()}}
            if not unsupported:
                row.update(metrics(q, out))
            rows.append(row)
            print({k: row[k] for k in row if not k.endswith("_ms")})
    df = pd.DataFrame(rows)

    ans = df[df.gold_path != "unsupported"]
    S = {s: summary(ans[ans.system == s]) for s in SYSTEMS}
    G, B = S["graph"], S["baseline"]
    out_of_scope = df[df.gold_path == "unsupported"]
    by_path = {p: {"routing_accuracy": mean(g[g.system == "graph"], "route_ok"),
                   **{s: {m: mean(g[g.system == s], m) for m in METRICS} for s in SYSTEMS}}
               for p, g in ans.groupby("gold_path")}
    misroutes = ans[(ans.system == "graph") & (ans.route_ok == 0)][["id", "gold_template", "template_id"]].to_dict("records")
    ge = lambda m: None if G[m] is None or B[m] is None else G[m] >= B[m]
    targets = {f"FR-5 faithfulness (graph) >= {FAITH_MIN}": None if G["faithfulness"] is None else G["faithfulness"] >= FAITH_MIN,
               **{f"FR-5 graph >= baseline: {m}": ge(m) for m in METRICS},
               "FR-5 out-of-scope questions declined": bool(out_of_scope.declined.all()) if len(out_of_scope) else None,
               f"FR-5 to FR-7 routing accuracy >= {ROUTING_MIN}": None if G["routing_accuracy"] is None
               else G["routing_accuracy"] >= ROUTING_MIN,
               "FR-8 no flagged sentences (graph)": G["flagged_sentences"] == 0}

    # Blind A/B sheet for the 1-5 rubric (answerable questions only); the key says which slot is which system
    rng, sheet, key = random.Random(SEED), [], {}
    for q in qs:
        if q["path_type"] == "unsupported":
            continue
        order = rng.sample(SYSTEMS, 2)
        key[q["id"]] = dict(zip("AB", order))
        sheet += [{"id": q["id"], "slot": s, "question": q["question"], "gold_answer": q["gold_answer"],
                   "answer": outs[(q["id"], m)]["answer"], "score_1to5": "", "notes": ""} for s, m in zip("AB", order)]

    report = {"embed_model": QA_EMBED_MODEL, "generator": graphrag.GENERATOR_MODEL, "router": graphrag.ROUTER_MODEL,
              "judge": JUDGE_MODEL, "fresh": args.fresh, "questions": mix, "targets": targets, "summary": S,
              "paired_graph_minus_baseline": {m: paired(ans, m) for m in METRICS}, "by_path_type": by_path,
              "misroutes": misroutes, "out_of_scope": out_of_scope[["id", "path_type", "declined"]].to_dict("records")}
    json.dump(report, open(RESULTS / "eval_qa.json", "w"), indent=2, default=str)
    df.to_csv(RESULTS / "eval_qa_rows.csv", index=False)
    pd.DataFrame(sheet).to_csv(RESULTS / "qa_rubric.csv", index=False)
    json.dump(key, open(RESULTS / "qa_rubric_key.json", "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("targets", "summary", "paired_graph_minus_baseline")}, indent=2, default=str))


# ---------------- Rubric scoring ----------------
def weighted_kappa(a, b, k=5):
    """Quadratic-weighted Cohen's kappa for two raters' 1..k scores."""
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1
    obs = np.zeros((k, k))
    np.add.at(obs, (a, b), 1)
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    return None if (w * exp).sum() == 0 else round(float(1 - (w * obs).sum() / (w * exp).sum()), 3)


def read_scores(path):
    s = pd.read_csv(path, dtype={"id": str, "slot": str})
    s["score"] = pd.to_numeric(s.score_1to5, errors="coerce")
    if bad := s[~s.score.isin([1, 2, 3, 4, 5])][["id", "slot"]].values.tolist():
        sys.exit(f"{path}: {len(bad)} rows without a 1-5 score: {bad[:10]}")
    return s


def score_rubric(args):
    key = json.load(open(RESULTS / "qa_rubric_key.json"))
    path_of = {q["id"]: q["path_type"] for q in load_gold()[0]}
    s = read_scores(RESULTS / "qa_rubric.csv")
    s["system"] = [key[i][slot] for i, slot in zip(s.id, s.slot)]
    s["gold_path"] = s.id.map(path_of)
    per = {m: {"n": len(g), "mean": round(float(g.score.mean()), 2), "median": float(g.score.median())}
           for m, g in s.groupby("system")}
    out = {"per_system": per, "paired_graph_minus_baseline": paired(s, "score"),
           "by_path_type": {p: {m: round(float(x.score.mean()), 2) for m, x in g.groupby("system")} for p, g in s.groupby("gold_path")},
           "target": {f"graph mean > {RUBRIC_MIN}": per.get("graph", {}).get("mean", 0) > RUBRIC_MIN}}
    if args.second:  # agreement with a second scorer on the same sheet (e.g., an LLM outside the Claude family)
        t = read_scores(args.second).merge(s[["id", "slot", "score"]], on=["id", "slot"], suffixes=("_2", ""))
        out["agreement"] = {"n": len(t), "exact": round(float((t.score == t.score_2).mean()), 3),
                            "within_1": round(float(((t.score - t.score_2).abs() <= 1).mean()), 3),
                            "weighted_kappa": weighted_kappa(t.score, t.score_2)}
    json.dump(out, open(RESULTS / "qa_rubric_summary.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


def check():
    qs, errors, warnings, mix = load_gold()
    print(f"{len(qs)} questions: {mix}")
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("error:", e)
    print("ok" if not errors else f"{len(errors)} errors")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="validate eval_queries.json only")
    ap.add_argument("--fresh", action="store_true", help="bypass the LLM cache (costs API calls)")
    ap.add_argument("--only", help="comma-separated question IDs")
    ap.add_argument("--score-rubric", action="store_true", help="unblind and score the filled qa_rubric.csv")
    ap.add_argument("--second", help="a second scorer's filled copy of qa_rubric.csv, for agreement")
    a = ap.parse_args()
    check() if a.check else score_rubric(a) if a.score_rubric else run(a)
