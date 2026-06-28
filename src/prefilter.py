"""
Stage-A lexical pre-filter.

Embedding 100K candidates on CPU does not fit the 5-minute budget, so we first
run a cheap, embedding-free pass over the whole pool and keep only the most
promising shortlist (default ~2,500). Stage B then embeds and re-ranks just that
shortlist. The pre-filter score is deliberately simple and recall-oriented: it
should let every plausible candidate through, not make the final ranking.

`build_evidence` is the shared text view of a candidate, reused by the scorer so
text construction lives in exactly one place.
"""

from . import jd_profile as jd


def _join(*parts):
    return " ".join(p for p in parts if p)


def build_evidence(candidate):
    """Return lowercased text views used for lexical and semantic matching.

    history_text : hard-to-fake evidence (headline, summary, titles, role
                   descriptions, industries). Keyword stuffing in the skills
                   array does NOT reach here.
    skills_text  : the self-declared skills array (easily stuffed -> discounted).
    all_text     : everything, used for the semantic embedding.
    """
    profile = candidate.get("profile", {}) or {}

    history_parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_company", ""),
        profile.get("current_industry", ""),
    ]
    for job in candidate.get("career_history", []) or []:
        history_parts.append(job.get("title", ""))
        history_parts.append(job.get("company", ""))
        history_parts.append(job.get("industry", ""))
        history_parts.append(job.get("description", ""))

    skills_parts = [sk.get("name", "") for sk in candidate.get("skills", []) or []]

    history_text = _join(*history_parts).lower()
    skills_text = _join(*skills_parts).lower()
    all_text = _join(history_text, skills_text)
    return {
        "history_text": history_text,
        "skills_text": skills_text,
        "all_text": all_text,
    }


def prefilter_score(candidate, evidence):
    """Cheap recall-oriented score for shortlisting (no embeddings)."""
    history_text = evidence["history_text"]
    skills_text = evidence["skills_text"]

    # Domain coverage: full credit when a pillar shows up in real history,
    # half credit when it only appears in the (stuffable) skills list.
    score = 0.0
    for name, (pattern, weight) in jd.DOMAIN_GROUPS.items():
        if pattern.search(history_text):
            score += weight
        elif pattern.search(skills_text):
            score += weight * 0.5

    # Experience proximity to the 5-9 band.
    profile = candidate.get("profile", {}) or {}
    score += 0.25 * jd.experience_score(profile.get("years_of_experience", 0))

    # Light penalties (full disqualifier logic runs in the scorer on the
    # shortlist; here we only nudge obvious misfits down).
    current_title = (profile.get("current_title", "") or "").lower()
    if jd.matches(jd.NON_TECH_TITLES, current_title) and not jd.matches(jd.TECH_IC_TITLES, current_title):
        score -= 0.20

    companies = [profile.get("current_company", "")]
    companies += [j.get("company", "") for j in candidate.get("career_history", []) or []]
    companies = [c for c in companies if c]
    if companies and all(jd.matches(jd.CONSULTING_FIRMS, c.lower()) for c in companies):
        score -= 0.15

    return score


def shortlist(candidates, top_n=2500):
    """Score every candidate cheaply and return (kept, evidence_by_index).

    Returns a list of (index, candidate, evidence) for the top `top_n`
    candidates by pre-filter score, so Stage B never rebuilds the text.
    """
    scored = []
    evidence_cache = {}
    for i, cand in enumerate(candidates):
        ev = build_evidence(cand)
        evidence_cache[i] = ev
        scored.append((prefilter_score(cand, ev), i))

    scored.sort(key=lambda x: x[0], reverse=True)
    kept = scored[:top_n]
    return [(i, candidates[i], evidence_cache[i]) for _, i in kept]
