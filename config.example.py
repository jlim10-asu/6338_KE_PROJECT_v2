"""All settings. Copy this file to config.py (not tracked) and edit it there: cp config.example.py config.py
Secrets come only from environment variables (ANTHROPIC_API_KEY, NEO4J_PASSWORD, OPENALEX_API_KEY, CONTACT_EMAIL, ...);
leave their defaults empty here."""
import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SQLITE_PATH = DATA / "pipeline.db"
CORPUS_CSV = DATA / "raw" / "corpus.csv"
DOID_OWL = DATA / "raw" / "doid.owl"
HETIONET_NODES = DATA / "raw" / "hetionet-v1.0-nodes.tsv"

# Study corpus (s1_corpus/): built from the EurekAlert! SQLite file your ETL notebooks produced
# (releases: Eurekalert_local_etl_1; papers: academic_papers_enriched_2; fulltext: Eurekalert_press_papers_full_3)
EUREKA_DB = DATA / "raw" / "eurekalert_2025.sqlite"
SCOPE = {
    "fields": ["Medicine", "Neuroscience"],   # OpenAlex fields, as stored in papers.primary_field
    "subfields": [2728, 2738, 2717,           # REQUIRED. Brain and mind starting point; revise after: python run.py 1c -- --list
                  2805, 2802, 2803, 2808],    #   Medicine: Clinical Neurology, Psychiatry and Mental Health, Geriatrics and Gerontology
                                              #   Neuroscience: Cognitive, Behavioral, Biological Psychiatry, Neurology
    "topics": [],           # optional OpenAlex topic IDs ("T10123") to narrow further; [] = no topic filter
    "year_min": 2018,       # release year (post_time) bounds; None = open
    "year_max": None,
}
SAMPLE_SIZE = 500           # releases in corpus.csv: the first SAMPLE_SIZE by rank that have press body text
SAMPLE_SEED = 42            # seeds the rank order of the scoped pool
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "")   # free key: openalex.org/settings/api
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "")         # sent to EurekAlert, Crossref and Europe PMC to identify you
CRAWL_DELAY = 1.0           # seconds between EurekAlert requests; robots.txt asks for Crawl-delay: 1, never go lower
ABSTRACT_SOURCES_CSV = DATA / "raw" / "abstract_sources.csv"   # fetched abstracts for the corpus (written by 1g, read by 3a)
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")         # optional: 10 NCBI requests/s instead of 3
S2_API_KEY = os.environ.get("S2_API_KEY", "")             # optional Semantic Scholar key; empty = shared pool

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DB = os.environ.get("NEO4J_DB", "neo4j")

LLM_MODEL = "claude-haiku-5-5"
EXTRACT_EFFORT = "high"
# Prompt versions live next to each stage's prompts (EXTRACT_VERSION, NED_VERSION, ADJUDICATE_VERSION, COMMUNITY_VERSION)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEV_LIMIT = 0               # 0 = every record in corpus.csv; set e.g. 20 for a smoke test (seed 42 sample)
BATCH_SIZE = 1000
# Ingestion: abstract choice rules (used by 1f to judge and by the units stage to choose) and press units
PRESS_WINDOW_WORDS = 2000   # a release up to this many words is one extraction unit; longer ones split into paragraph windows
ABSTRACT_SOURCE_PRIORITY = ["pmc", "pubmed", "crossref", "corpus"]   # first candidate without a blocking quality flag is used
ABSTRACT_MIN_WORDS = 80     # shorter abstracts are flagged too_short (blocking)
ABSTRACT_MAX_WORDS = 600    # longer abstracts are flagged too_long (recorded only)
ABSTRACT_SKIP_FLAGGED = True  # no extraction unit for an abstract whose every candidate has a blocking flag
NED_CANDIDATES = 10

# the anchor stage: broader anchors for unlinked mentions (browsing and communities only; never merges entities)
ANCHOR_MIN_DEPTH = 2       # MeSH anchors need a tree number with at least this many levels (A08.186.211 = 3)
ANCHOR_STOPLIST = ["Brain", "Nervous System", "Central Nervous System", "Behavior", "Cognition", "Mental Processes",
                   "Psychological Phenomena", "Disease", "Syndrome", "Physiological Phenomena", "Neurons"]

# Exaggeration scoring (statement -> claim in the release's own paper)
EX_MODE = "llm"            # "llm": Claude adjudicates the top candidates; "embed": cosine-threshold baseline only (always computed for comparison)
RESOLVE_THRESHOLD = 0.60   # embed: minimum cosine similarity for a semantic (non-entity) match
RESOLVE_MARGIN = 0.05      # embed: best match must beat the runner-up by this much, else "ambiguous"
ADJ_TOP_K = 3              # llm: candidates shown per statement (entity matches first)
ADJ_FLOOR = 0.40           # llm: minimum cosine for a non-entity candidate
ADJ_EFFORT = "high"        # llm: low | medium | high
ADJ_WORKERS = 8            # llm: parallel API calls

# Community detection (the communities stage): Leiden over ScientificClaim nodes linked by shared MedicalEntity
COMM_GRAPH = "claim-communities"  # GDS in-memory projection name (dropped after each run)
COMM_MIN_SIZE = 2          # communities smaller than this get no communityId, so no one-claim Community nodes
COMM_SEED = 42             # Leiden randomSeed (with concurrency 1) for reproducible communities
COMM_CROSS_PAPER_ONLY = True  # True: ignore links between claims of the same paper, so communities reflect cross-paper topics
COMM_ANCHOR_WEIGHT = 0.5    # weight of a shared broader anchor vs 1.0 per shared exact entity; 0 = exact links only
COMM_EXCLUDE_ENTITIES = ["mortality", "all-cause mortality", "survival", "overall survival", "Adverse reaction", "Apoptosis", "age", "sex", "female sex", "male sex"]

# Community summaries (s7b)
SUM_MAX_CLAIMS = 40         # claims shown per community report (round-robin across papers so no paper dominates)
SUM_EFFORT = "medium"       # LLM effort for community reports

# MeSH branches the mesh stage loads (tree-number prefix: kind). A descriptor in several branches takes the first match,
# so list specific prefixes before general ones. Brain-and-mind starting set; see https://meshb.nlm.nih.gov/treeView
MESH_BRANCHES = {
    "C10": "Disease",          # Nervous System Diseases
    "F03": "Disease",          # Mental Disorders
    "C23": "Symptom",          # Pathological Conditions, Signs and Symptoms
    "F01": "Behavior",         # Behavior and Behavior Mechanisms
    "F02": "Mental Process",   # Psychological Phenomena (cognition, memory, emotion)
    "G11.561": "Physiology",   # Nervous System Physiological Phenomena (incl. sleep)
    "A08": "Anatomy",          # Nervous System (brain regions, neurons)
    "D27.505": "Drug Class",   # Pharmacologic Actions (antidepressants, antipsychotics)
    "E01": "Procedure",        # Diagnosis (incl. neuroimaging, neuropsychological tests)
    "E02": "Procedure",        # Therapeutics
    "E04": "Procedure",        # Surgical Procedures
    "F04": "Procedure",        # Behavioral Disciplines and Activities (psychotherapy)
}
# the ned stage: ontology kinds each extracted entity type may link to; a type not listed (or with []) is left unlinked
# without an LLM call (method not_in_vocab).
NED_KINDS_BY_TYPE = {
    "disorder": ["Disease", "Symptom", "Side Effect"],
    "chemical_drug": ["Compound", "Drug Class"],
    "procedure": ["Procedure", "Cognitive Task"],
    "physiology": ["Physiology", "Mental Process", "Anatomy"],
    "behavior": ["Behavior", "Mental Process"],
}


DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
