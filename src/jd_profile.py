"""
JD profile for India Runs Hackathon.

This module encodes the released Senior AI Engineer JD as a structured set of
weighted *signal groups* and *disqualifier patterns*. It is the "reading between
the lines" layer: the JD explicitly says the right answer is NOT "most AI
keywords", so we model what the role actually rewards (production retrieval /
ranking / search, vector search, evaluation rigor, NLP/IR, product-company
experience, availability) and what it explicitly penalizes (consulting-only
careers, pure research, recent-LangChain-only, CV/speech/robotics without
NLP/IR, non-tech titles, behavioral unavailability).

Each group is compiled into a single regex with alphanumeric-boundary
lookarounds so short tokens (rag, ner, ndcg, e5, bge, hcl) don't match inside
unrelated words (storage, runner, ...). Matching is whole-group presence, which
is cheap enough to run over the full 100K pool.
"""

import re
from datetime import date

# Reference "today" for recency / consistency checks. The synthetic dataset is
# anchored around mid-2026 (last_active dates cluster there).
REF_DATE = date(2026, 6, 28)
CURRENT_YEAR = REF_DATE.year

# JD: "Experience Required: 5-9 years"; ideal profile "6-8 years total, of which
# 4-5 are in applied ML/AI roles at product companies."
EXP_IDEAL_LOW, EXP_IDEAL_HIGH = 6, 8
EXP_RANGE_LOW, EXP_RANGE_HIGH = 5, 9


# Distilled "ideal candidate" query used for the semantic embedding step. The
# released JD is long and discursive and MiniLM truncates at ~256 tokens, so we
# embed a focused restatement of what the role actually rewards rather than the
# raw document. This is a deliberate, defensible modelling choice.
JD_QUERY = (
    "Senior AI engineer who has built and shipped production retrieval, ranking, "
    "search and recommendation systems for real users at scale. Hands-on with "
    "embeddings-based retrieval (sentence-transformers, BGE, E5), vector databases "
    "and hybrid search (FAISS, Pinecone, Qdrant, Weaviate, Elasticsearch), and "
    "rigorous ranking evaluation (NDCG, MRR, MAP, offline-to-online, A/B testing). "
    "Strong Python and applied machine-learning / NLP / information-retrieval "
    "background at product companies, roughly six to eight years of experience, "
    "still writing code rather than only architecting. Based in or willing to "
    "relocate to Pune, Noida, Hyderabad, Mumbai or Delhi NCR in India, and active "
    "and responsive on the hiring platform."
)


def _compile(terms):
    """Compile an alternation with alphanumeric-boundary lookarounds.

    Longer terms are placed first so the regex prefers the most specific match.
    """
    parts = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(parts) + r")(?![a-z0-9])", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Positive domain signal groups -> (compiled regex, weight).
# Weights sum to ~1.0 and define the maximum achievable domain score. The
# "absolutely need" pillars from the JD (retrieval/ranking, embeddings, vector
# DBs, evaluation) carry the most weight.
# ---------------------------------------------------------------------------
DOMAIN_GROUPS = {
    "retrieval_ranking": (
        _compile([
            "retrieval", "ranking", "learning to rank", "learning-to-rank", "ltr",
            "recommendation", "recommender", "recommendations", "recommendation system",
            "search", "semantic search", "vector search", "information retrieval",
            "bm25", "reranking", "re-ranking", "rerank", "candidate ranking",
            "personalization", "relevance", "matching engine",
        ]),
        0.26,
    ),
    "embeddings": (
        _compile([
            "embedding", "embeddings", "sentence transformers", "sentence-transformers",
            "bge", "e5", "word2vec", "fasttext", "glove", "dense retrieval",
            "two-tower", "two tower", "bi-encoder", "biencoder", "cross-encoder",
        ]),
        0.14,
    ),
    "vector_db": (
        _compile([
            "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
            "elasticsearch", "vector database", "vector db", "hnsw", "annoy", "scann",
            "approximate nearest neighbor", "nearest neighbor search",
        ]),
        0.12,
    ),
    "eval": (
        _compile([
            "ndcg", "mrr", "mean average precision", "a/b test", "a/b testing",
            "ab test", "ab testing", "offline evaluation", "online evaluation",
            "ranking metrics", "evaluation framework", "precision@k", "recall@k",
            "offline metrics", "offline-to-online",
        ]),
        0.12,
    ),
    "production": (
        _compile([
            "production", "deployed", "in production", "real users", "at scale",
            "latency", "serving", "served", "throughput", "low latency", "scalable",
            "production deployment", "mlops", "ci/cd", "kubernetes", "real-time",
        ]),
        0.12,
    ),
    "nlp_ir": (
        _compile([
            "nlp", "natural language processing", "natural language",
            "information retrieval", "text classification", "named entity", "ner",
            "question answering", "semantic similarity", "topic modeling",
            "text mining", "entity resolution",
        ]),
        0.10,
    ),
    "llm": (
        _compile([
            "llm", "llms", "large language model", "language model", "rag",
            "retrieval augmented", "retrieval-augmented", "transformer", "transformers",
            "bert", "fine-tuning", "fine tuning", "finetuning", "lora", "qlora", "peft",
        ]),
        0.08,
    ),
    "python": (
        _compile([
            "python", "pytorch", "tensorflow", "scikit-learn", "scikit", "numpy",
            "pandas", "jax", "keras",
        ]),
        0.06,
    ),
}

# ---------------------------------------------------------------------------
# Negative / disqualifier groups (JD "Things we explicitly do NOT want").
# ---------------------------------------------------------------------------

# Indian IT-services / consulting houses. JD: candidates who have ONLY worked at
# these in their entire career are not a fit (prior product experience is fine).
CONSULTING_FIRMS = _compile([
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "tech mahindra", "hcl", "hcltech", "mindtree", "ltimindtree",
    "l&t infotech", "larsen", "mphasis", "mphasis", "genpact", "syntel",
    "hexaware", "birlasoft", "coforge", "persistent systems", "igate",
    "deloitte", "pwc", "kpmg", "ernst", "ey",
])

# Pure-research signals. Only disqualifying when combined with no production.
RESEARCH_TITLES = _compile([
    "research scientist", "researcher", "research fellow", "postdoc",
    "post-doc", "phd student", "research assistant", "research associate",
    "professor", "lecturer", "academic",
])

# Computer-vision / speech / robotics. Disqualifying as a *primary* expertise
# when NLP/IR and retrieval are absent.
CV_SPEECH_ROBOTICS = _compile([
    "computer vision", "image classification", "object detection",
    "image segmentation", "speech recognition", "text to speech", "text-to-speech",
    "tts", "asr", "robotics", "self-driving", "autonomous vehicle", "opencv",
    "point cloud", "lidar", "ocr", "pose estimation", "face recognition",
])

# Framework-tutorial tells. JD penalizes "framework enthusiasts" and
# recent-LangChain-only profiles with no real retrieval/eval systems.
FRAMEWORK_ONLY = _compile([
    "langchain", "llama index", "llamaindex", "autogen", "crewai", "haystack tutorial",
])

# Non-technical current titles (the "Marketing Manager with all the AI keywords"
# trap).
NON_TECH_TITLES = _compile([
    "marketing", "sales", "account manager", "product manager", "program manager",
    "project manager", "recruiter", "talent", "human resources", "people ops",
    "finance", "accountant", "operations manager", "business analyst", "growth",
    "content writer", "customer success", "support",
])

# Engineering individual-contributor titles.
TECH_IC_TITLES = _compile([
    "engineer", "developer", "scientist", "programmer", "sde", "swe",
    "machine learning", "ml engineer", "applied scientist", "research engineer",
    "data scientist", "data engineer", "architect",
])

# AI / ML / data titles - the directly relevant disciplines for this role.
AI_DATA_TITLES = _compile([
    "ai engineer", "ml engineer", "machine learning", "applied scientist",
    "research scientist", "research engineer", "data scientist", "data engineer",
    "nlp engineer", "deep learning", "mlops", "search engineer", "relevance engineer",
    "recommendation", "ranking engineer", "ai/ml", "ai engineer", "ml scientist",
    "analytics engineer",
])

# General software-engineering titles - adjacent and acceptable (the JD values
# product-engineers who shipped ranking/search even without an "AI" title).
SWE_TITLES = _compile([
    "software engineer", "backend engineer", "back-end engineer", "backend developer",
    "full stack", "fullstack", "full-stack", "platform engineer", "sde", "swe",
    "software developer", "senior engineer", "staff engineer", "developer", "programmer",
])

# Wrong-discipline engineering / design titles. Strong negatives when the
# candidate has no genuine AI/ML or software role anywhere - these are the
# "all the AI keywords but the title doesn't match" traps.
OFF_DISCIPLINE_TITLES = _compile([
    "mechanical engineer", "civil engineer", "electrical engineer", "chemical engineer",
    "hardware engineer", "industrial engineer", "biomedical", "graphic designer",
    "ui designer", "ux designer", "web designer", "interior designer", "network engineer",
    "qa engineer", "test engineer", "sales engineer", "support engineer",
])

# Pure management / non-coding senior titles (JD: hasn't written code in 18mo).
MANAGEMENT_TITLES = _compile([
    "manager", "director", "vice president", "vp", "head of", "chief",
    "cto", "principal architect", "enterprise architect", "tech lead", "team lead",
])

# Hands-on coding verbs (used to confirm a senior still builds).
CODING_VERBS = _compile([
    "built", "build", "implemented", "implement", "developed", "wrote", "coded",
    "shipped", "ship", "designed and built", "engineered", "prototyped", "deployed",
])

# Product / tech industries (positive company signal vs IT-services).
PRODUCT_INDUSTRY = _compile([
    "internet", "software", "saas", "product", "technology", "e-commerce",
    "ecommerce", "fintech", "consumer", "marketplace", "social", "gaming",
    "edtech", "healthtech", "ai", "machine learning",
])

# Services / consulting industries (negative company signal).
SERVICES_INDUSTRY = _compile([
    "it services", "consulting", "outsourcing", "staffing", "bpo",
    "system integrator", "professional services",
])

# Target Indian locations (JD: Pune/Noida preferred; Hyderabad, Pune, Mumbai,
# Delhi NCR welcome; relocation candidates from Tier-1 Indian cities).
TARGET_CITIES = _compile([
    "pune", "noida", "hyderabad", "mumbai", "navi mumbai", "delhi", "new delhi",
    "gurgaon", "gurugram", "ncr", "bengaluru", "bangalore",
])

INDIA_TERMS = _compile(["india"])


def group_present(text, group_name):
    """Whether a positive DOMAIN group appears in `text` (already lowercased)."""
    pattern, _ = DOMAIN_GROUPS[group_name]
    return pattern.search(text) is not None


def matches(pattern, text):
    """Convenience: whether a standalone compiled pattern appears in `text`."""
    return pattern.search(text) is not None


def experience_score(yoe):
    """Smooth fit curve for years of experience around the JD's 5-9 band.

    Peaks at 1.0 in [6, 8], ~0.9 at the 5/9 edges, tapers gently outside.
    """
    try:
        yoe = float(yoe)
    except (TypeError, ValueError):
        return 0.4
    if EXP_IDEAL_LOW <= yoe <= EXP_IDEAL_HIGH:
        return 1.0
    if EXP_RANGE_LOW <= yoe < EXP_IDEAL_LOW:        # 5..6
        return 0.85 + 0.15 * (yoe - EXP_RANGE_LOW)
    if EXP_IDEAL_HIGH < yoe <= EXP_RANGE_HIGH:      # 8..9
        return 1.0 - 0.10 * (yoe - EXP_IDEAL_HIGH)
    if yoe < EXP_RANGE_LOW:                          # under 5: ramp from ~0.3
        return max(0.25, 0.3 + 0.11 * yoe)
    # over 9: gentle decline, JD will "seriously consider" if other signals strong
    return max(0.45, 0.9 - 0.05 * (yoe - EXP_RANGE_HIGH))
