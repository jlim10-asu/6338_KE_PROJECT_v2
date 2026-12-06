"""FR-2 check: every press release and abstract was extracted, each finding has all required fields, and each finding is
stored as structured relations linked to its source. Structural only (no LLM calls, no hand grading).

  python eval/fr2_check.py   -> prints PASS/FAIL per check, writes results/FR2_check.json; exit code 1 if any check fails

FR-2: The system will extract the research findings reported in each press release and paper abstract. Each finding
identifies an exposure, an outcome, the direction of the effect, how strongly the relationship is asserted and the
supporting text, and is stored as structured relations linked to its source.

SQLite (data/pipeline.db) is always checked. The Neo4j graph is checked too when it is reachable, and skipped otherwise.
"""
import json
import logging
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import NEO4J_DB, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER, RESULTS, SQLITE_PATH

con = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)


def count(sql):
    return con.execute(sql).fetchone()[0]


# ---- 1. SQLite checks: each query counts the rows that break the check, so 0 = pass ----
SQL_CHECKS = {
    "every press release and abstract was extracted":
        "SELECT count(*) FROM chunks WHERE chunk_id NOT IN (SELECT chunk_id FROM extraction_log)",
    "exposure present":
        "SELECT count(*) FROM findings WHERE trim(coalesce(exposure, '')) = ''",
    "outcome present":
        "SELECT count(*) FROM findings WHERE trim(coalesce(outcome, '')) = ''",
    "direction is increase / decrease / no_effect / unclear":
        "SELECT count(*) FROM findings WHERE coalesce(direction, '') NOT IN ('increase', 'decrease', 'no_effect', 'unclear')",
    "claim strength is 0-3":
        "SELECT count(*) FROM findings WHERE coalesce(claim_strength, -1) NOT IN (0, 1, 2, 3)",
    "supporting text present":
        "SELECT count(*) FROM findings WHERE trim(coalesce(evidence_span, '')) = ''",
    "linked to its source text (extraction unit of the same source)":
        "SELECT count(*) FROM findings f WHERE NOT EXISTS "
        "(SELECT 1 FROM chunks k WHERE k.chunk_id = f.chunk_id AND k.source_id = f.source_id)",
    "linked to its source record (press: euid, abstract: DOI)":
        "SELECT count(*) FROM findings WHERE NOT ((source_type = 'press' AND source_id IN (SELECT euid FROM records)) "
        "OR (source_type = 'abstract' AND source_id IN (SELECT doi FROM records)))",
    "HAS_EXPOSURE relation stored":
        "SELECT count(*) FROM findings f WHERE NOT EXISTS (SELECT 1 FROM triples t "
        "WHERE t.finding_id = f.finding_id AND t.predicate = 'HAS_EXPOSURE' AND t.object = f.exposure)",
    "HAS_OUTCOME relation stored":
        "SELECT count(*) FROM findings f WHERE NOT EXISTS (SELECT 1 FROM triples t "
        "WHERE t.finding_id = f.finding_id AND t.predicate = 'HAS_OUTCOME' AND t.object = f.outcome)",
}
failing = {name: count(sql) for name, sql in SQL_CHECKS.items()}

# ---- 2. Supporting text is the source's own sentences: the cited sentence IDs rebuild evidence_span exactly ----
sentences = {(chunk_id, sid): text for chunk_id, sid, text in con.execute("SELECT chunk_id, sid, text FROM sentences")}
bad = 0
for chunk_id, evidence_ids, evidence_span in con.execute("SELECT chunk_id, evidence_ids, evidence_span FROM findings"):
    keys = [(chunk_id, sid) for sid in json.loads(evidence_ids or "[]")]
    if not keys or any(k not in sentences for k in keys) or " ".join(sentences[k] for k in keys) != evidence_span:
        bad += 1
failing["supporting text = cited source sentences, verbatim"] = bad

# ---- 3. Summary counts ----
n = count("SELECT count(*) FROM findings")
coverage = {}
for source_type in ("press", "abstract"):
    coverage[source_type] = {
        "sources": count(f"SELECT count(DISTINCT source_id) FROM chunks WHERE source_type = '{source_type}'"),
        "with_findings": count(f"SELECT count(DISTINCT source_id) FROM findings WHERE source_type = '{source_type}'"),
        "findings": count(f"SELECT count(*) FROM findings WHERE source_type = '{source_type}'"),
    }
direction_counts = dict(con.execute("SELECT direction, count(*) FROM findings GROUP BY direction"))
strength_counts = {str(k): v for k, v in con.execute("SELECT claim_strength, count(*) FROM findings GROUP BY claim_strength")}

# ---- 4. Neo4j graph (skipped if Neo4j is not running) ----
graph = {"status": "skipped"}
try:
    from neo4j import GraphDatabase
    logging.getLogger("neo4j").setLevel(logging.ERROR)
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD), connection_timeout=5) as driver:
        driver.verify_connectivity()   # fail fast instead of the driver's ~30 s of retries

        def graph_count(cypher):
            return driver.execute_query(cypher, database_=NEO4J_DB).records[0][0]

        statements = graph_count("MATCH (s:Statement)-[:APPEARS_IN]->(:SourceRelease) RETURN count(DISTINCT s)")
        claims = graph_count("MATCH (:Paper)-[:REPORTS]->(c:ScientificClaim) RETURN count(DISTINCT c)")
        missing_fields = graph_count("MATCH (n) WHERE (n:Statement OR n:ScientificClaim) AND (n.direction IS NULL "
                                     "OR n.claim_strength IS NULL OR n.evidence_span IS NULL) RETURN count(n)")
        failing["graph: press findings as Statement -[APPEARS_IN]-> SourceRelease"] = abs(coverage["press"]["findings"] - statements)
        failing["graph: abstract findings as Paper -[REPORTS]-> ScientificClaim"] = abs(coverage["abstract"]["findings"] - claims)
        failing["graph: nodes carry direction, strength and supporting text"] = missing_fields
        graph = {"status": "checked", "entity_edges": {
            pred: graph_count(f"MATCH ()-[e:{pred}]->(:MedicalEntity) RETURN count(e)") for pred in ("HAS_EXPOSURE", "HAS_OUTCOME")}}
except Exception as e:   # graph not loaded / not running: the SQLite checks still stand
    graph = {"status": "skipped", "reason": f"{type(e).__name__}: {e}"[:200]}

# ---- 5. Report ----
passed = all(bad == 0 for bad in failing.values())
RESULTS.mkdir(exist_ok=True)
out = RESULTS / "FR2_check.json"
out.write_text(json.dumps({"requirement": "FR-2", "pass": passed, "findings": n, "coverage": coverage,
                           "direction_counts": direction_counts, "strength_counts": strength_counts,
                           "failing": failing, "graph": graph}, indent=2))

print(f"FR-2 extraction: {n} findings")
for source_type, c in coverage.items():
    print(f"  {source_type:8} {c['findings']:5} findings from {c['with_findings']}/{c['sources']} sources")
for name, bad in failing.items():
    print(f"  [{'PASS' if bad == 0 else 'FAIL'}] {name}" + (f"  ({bad} failing)" if bad else ""))
if graph["status"] == "skipped":
    print(f"  [SKIP] Neo4j graph checks: {graph['reason']}")
print(f"FR-2 {'PASS' if passed else 'FAIL'} -> results/{out.name}")
sys.exit(0 if passed else 1)
