"""
Stage-B JD-aware hybrid scorer + reasoning generator.

For each shortlisted candidate we combine six interpretable components, then
apply multiplicative disqualifier penalties drawn straight from the JD's
"Things we explicitly do NOT want" section. The component design mirrors the
scoring weights (NDCG@10 is 50% of the composite), so the top picks must be
unambiguous strong fits, not keyword matches.

The reasoning string is assembled from facts that actually exist in the
candidate's profile (title, company, years, the specific domain pillars found in
their role history, concrete signal values, and an honest concern). Nothing is
invented, and each string is candidate-specific, satisfying the Stage-4 checks
(specific facts, JD connection, honest concerns, no hallucination, variation,
rank-consistent tone).
"""

from . import jd_profile as jd
from .honeypot import detect_honeypot, _parse_date

# Base component weights (sum to 1.0). Domain evidence and role relevance
# dominate because together they separate genuine fits from keyword-stuffed
# traps (real AI/ML/SWE role + real retrieval/ranking evidence).
WEIGHTS = {
    "domain": 0.30,
    "role": 0.20,
    "semantic": 0.15,
    "experience": 0.12,
    "company": 0.11,
    "behavioral": 0.12,
}

# Multiplicative penalties for JD disqualifiers (smaller = harsher).
PENALTIES = {
    "honeypot": 0.04,
    "role_mismatch": 0.30,
    "consulting_only": 0.45,
    "research_only": 0.40,
    "cv_speech_primary": 0.50,
    "framework_only": 0.60,
    "behaviorally_unavailable": 0.50,
    "outside_india_no_relocate": 0.72,
}

PILLAR_PHRASES = {
    "retrieval_ranking": "retrieval/ranking",
    "embeddings": "embeddings",
    "vector_db": "vector search",
    "eval": "ranking evaluation (NDCG/MRR/MAP)",
    "production": "production-scale systems",
    "nlp_ir": "NLP/IR",
    "llm": "LLM",
    "python": "Python",
}


def _fmt_years(yoe):
    try:
        return f"{float(yoe):g}y"
    except (TypeError, ValueError):
        return "?y"


def _current_role(candidate):
    history = candidate.get("career_history", []) or []
    for job in history:
        if job.get("is_current"):
            return job
    return history[0] if history else {}


def _recency_days(signals):
    last = _parse_date(signals.get("last_active_date"))
    if last is None:
        return None
    return (jd.REF_DATE - last).days


def _recency_score(days):
    if days is None:
        return 0.5
    if days <= 7:
        return 1.0
    if days <= 30:
        return 0.85
    if days <= 90:
        return 0.65
    if days <= 180:
        return 0.40
    return 0.15


def _location_fit(profile, signals):
    location = (profile.get("location", "") or "").lower()
    country = (profile.get("country", "") or "").lower()
    relocate = bool(signals.get("willing_to_relocate"))
    in_india = jd.matches(jd.INDIA_TERMS, country) or "india" in location
    if jd.matches(jd.TARGET_CITIES, location):
        return 1.0, in_india, relocate
    if in_india and relocate:
        return 0.8, in_india, relocate
    if in_india:
        return 0.6, in_india, relocate
    if relocate:
        return 0.5, in_india, relocate
    return 0.25, in_india, relocate


class CandidateScorer:
    def score(self, candidate, evidence, semantic_score):
        profile = candidate.get("profile", {}) or {}
        signals = candidate.get("redrob_signals", {}) or {}
        history_text = evidence["history_text"]
        skills_text = evidence["skills_text"]
        yoe = profile.get("years_of_experience", 0)

        # --- Component: domain evidence (history full credit, skills discounted) ---
        domain = 0.0
        matched_history, matched_skills = [], []
        for name, (pattern, weight) in jd.DOMAIN_GROUPS.items():
            if pattern.search(history_text):
                domain += weight
                matched_history.append(name)
            elif pattern.search(skills_text):
                domain += weight * 0.45
                matched_skills.append(name)
        domain = min(1.0, domain)

        # --- Component: experience fit ---
        experience = jd.experience_score(yoe)

        # --- Component: company type (product vs services) ---
        company, _is_services, has_product_role, product_company = self._company(candidate, profile)

        # --- Component: role relevance (genuine AI/ML/SWE role + still coding) ---
        role, role_mismatch = self._role(candidate, profile)

        # --- Component: behavioral availability ---
        behavioral, beh_facts = self._behavioral(profile, signals)

        base = (
            WEIGHTS["domain"] * domain
            + WEIGHTS["role"] * role
            + WEIGHTS["semantic"] * float(semantic_score)
            + WEIGHTS["experience"] * experience
            + WEIGHTS["company"] * company
            + WEIGHTS["behavioral"] * behavioral
        )

        # --- Disqualifier multipliers ---
        flags, penalty_reasons = self._disqualifiers(
            candidate, profile, matched_history, matched_skills,
            history_text, has_product_role, role_mismatch, beh_facts,
        )
        multiplier = 1.0
        for f in flags:
            multiplier *= PENALTIES[f]

        final = max(0.0, min(1.0, base * multiplier))

        reasoning = self._reasoning(
            profile, yoe, matched_history, matched_skills, product_company,
            flags, penalty_reasons, beh_facts,
        )

        return {
            "candidate_id": candidate.get("candidate_id", ""),
            "score": final,
            "reasoning": reasoning,
            "flags": flags,
            "components": {
                "domain": round(domain, 3),
                "semantic": round(float(semantic_score), 3),
                "experience": round(experience, 3),
                "company": round(company, 3),
                "role": round(role, 3),
                "behavioral": round(behavioral, 3),
                "multiplier": round(multiplier, 3),
            },
        }

    # ------------------------------------------------------------------ #
    def _company(self, candidate, profile):
        roles = [
            (profile.get("current_company", ""), profile.get("current_industry", ""), True),
        ]
        for job in candidate.get("career_history", []) or []:
            roles.append((job.get("company", ""), job.get("industry", ""), bool(job.get("is_current"))))

        has_product_role = False
        product_company = None
        current_is_services = False
        for comp, industry, is_current in roles:
            il = (industry or "").lower()
            cl = (comp or "").lower()
            is_services = jd.matches(jd.SERVICES_INDUSTRY, il) or jd.matches(jd.CONSULTING_FIRMS, cl)
            is_product = jd.matches(jd.PRODUCT_INDUSTRY, il) and not is_services
            if is_product:
                has_product_role = True
                if product_company is None and comp:
                    product_company = comp
            if is_current and is_services:
                current_is_services = True

        score = 0.5
        if has_product_role:
            score += 0.35
        if current_is_services:
            score -= 0.20
        return max(0.0, min(1.0, score)), current_is_services, has_product_role, product_company

    def _role(self, candidate, profile):
        """Role relevance: is this a genuine AI/ML/SWE engineer who still codes?

        Keyword-stuffed traps (Graphic Designer / Mechanical Engineer / Marketing
        Manager with AI terms in their descriptions) are caught here because the
        *title* and career roles, not the stuffable text, drive this signal.
        """
        current = (profile.get("current_title", "") or "").lower()
        titles = [current] + [
            (j.get("title", "") or "").lower() for j in candidate.get("career_history", []) or []
        ]
        ai_current = jd.matches(jd.AI_DATA_TITLES, current)
        swe_current = jd.matches(jd.SWE_TITLES, current)
        ai_any = any(jd.matches(jd.AI_DATA_TITLES, t) for t in titles)
        swe_any = any(jd.matches(jd.SWE_TITLES, t) for t in titles)
        off_current = (
            (jd.matches(jd.OFF_DISCIPLINE_TITLES, current) or jd.matches(jd.NON_TECH_TITLES, current))
            and not ai_current and not swe_current
        )

        role_obj = _current_role(candidate)
        role_text = ((role_obj.get("description", "") or "") + " " + (profile.get("summary", "") or "")).lower()
        recent_coding = jd.matches(jd.CODING_VERBS, role_text)
        is_mgmt = jd.matches(jd.MANAGEMENT_TITLES, current)

        if ai_current:
            score = 1.0
        elif swe_current and ai_any:
            score = 0.85
        elif swe_current:
            score = 0.72
        elif ai_any:
            score = 0.78
        elif swe_any:
            score = 0.55
        else:
            score = 0.18

        # A genuine AI/ML or SWE role anywhere rescues an off-discipline current title;
        # absent that, this is a wrong-role trap.
        role_mismatch = off_current and not ai_any and not swe_any
        if role_mismatch:
            score = 0.08
        if recent_coding:
            score = min(1.0, score + 0.05)
        if is_mgmt and not recent_coding:
            score = max(0.0, score - 0.18)
        return max(0.0, min(1.0, score)), role_mismatch

    def _behavioral(self, profile, signals):
        def num(key, default):
            v = signals.get(key, default)
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        response = max(0.0, min(1.0, num("recruiter_response_rate", 0.4)))
        days = _recency_days(signals)
        recency = _recency_score(days)
        open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.4
        interview = max(0.0, min(1.0, num("interview_completion_rate", 0.5)))
        notice = num("notice_period_days", 60)
        notice_fit = 1.0 if notice <= 30 else max(0.0, 1.0 - (notice - 30) / 150.0)
        loc_fit, in_india, relocate = _location_fit(profile, signals)

        score = (
            0.30 * response
            + 0.22 * recency
            + 0.13 * open_to_work
            + 0.10 * interview
            + 0.10 * notice_fit
            + 0.15 * loc_fit
        )
        facts = {
            "response": response,
            "days_inactive": days,
            "open_to_work": bool(signals.get("open_to_work_flag")),
            "notice": int(notice),
            "loc_fit": loc_fit,
            "in_india": in_india,
            "relocate": relocate,
            "location": profile.get("location", ""),
        }
        return max(0.0, min(1.0, score)), facts

    def _disqualifiers(self, candidate, profile, matched_history,
                       matched_skills, history_text, has_product_role,
                       role_mismatch, beh_facts):
        flags, reasons = [], {}

        is_hp, hp_reasons = detect_honeypot(candidate)
        if is_hp:
            flags.append("honeypot")
            reasons["honeypot"] = "; ".join(hp_reasons[:2]) if hp_reasons else "internal inconsistencies"

        if role_mismatch:
            flags.append("role_mismatch")
            reasons["role_mismatch"] = profile.get("current_title", "")

        title = (profile.get("current_title", "") or "").lower()
        companies = [profile.get("current_company", "")]
        companies += [j.get("company", "") for j in candidate.get("career_history", []) or []]
        companies = [c for c in companies if c]
        if companies and all(jd.matches(jd.CONSULTING_FIRMS, c.lower()) for c in companies) and not has_product_role:
            flags.append("consulting_only")

        production_in_history = "production" in matched_history
        retrieval_in_history = "retrieval_ranking" in matched_history
        vector_in_history = "vector_db" in matched_history
        if jd.matches(jd.RESEARCH_TITLES, title) and not production_in_history and not retrieval_in_history and not vector_in_history:
            flags.append("research_only")

        if (jd.matches(jd.CV_SPEECH_ROBOTICS, history_text)
                and "nlp_ir" not in matched_history
                and "retrieval_ranking" not in matched_history):
            flags.append("cv_speech_primary")

        if (jd.matches(jd.FRAMEWORK_ONLY, history_text + " " + " ".join(matched_skills))
                and "retrieval_ranking" not in matched_history
                and "vector_db" not in matched_history
                and "eval" not in matched_history):
            flags.append("framework_only")

        days = beh_facts["days_inactive"]
        if days is not None and days > 180 and beh_facts["response"] < 0.12:
            flags.append("behaviorally_unavailable")

        country = (profile.get("country", "") or "").lower()
        if not beh_facts["in_india"] and not beh_facts["relocate"] and "india" not in country:
            flags.append("outside_india_no_relocate")

        return flags, reasons

    # ------------------------------------------------------------------ #
    def _reasoning(self, profile, yoe, matched_history, matched_skills,
                   product_company, flags, penalty_reasons, beh_facts):
        title = profile.get("current_title", "") or "Candidate"
        company = profile.get("current_company", "") or "current employer"
        ident = f"{title} at {company} ({_fmt_years(yoe)})"

        # Positive evidence clause from the strongest history pillars. When a hard
        # disqualifier is present we describe the evidence skeptically ("profile
        # lists ...") instead of crediting it as genuine experience, so the tone
        # stays consistent with the (low) rank.
        hard_flags = {"honeypot", "role_mismatch", "consulting_only",
                      "research_only", "cv_speech_primary", "framework_only"}
        flagged = any(f in flags for f in hard_flags)
        pillars = [PILLAR_PHRASES[m] for m in matched_history if m in PILLAR_PHRASES][:2]
        if pillars and flagged:
            ev = "profile lists " + " and ".join(pillars) + " terms"
        elif pillars:
            ev = "role history shows " + " and ".join(pillars) + " work"
            if product_company and product_company.lower() != company.lower():
                ev += f" (incl. product-company experience at {product_company})"
            elif product_company:
                ev = "product-company " + ev
        elif matched_skills:
            ev = "AI skills are self-declared but show little depth in actual role history"
        else:
            ev = "limited direct retrieval/ranking signal in role history"

        # Pick the single most important honest concern.
        concern = self._concern(flags, penalty_reasons, matched_history, matched_skills, beh_facts, yoe)

        first = f"{ident}; {ev}."
        if concern:
            return f"{first} {concern}."
        # No material concern -> strong fit: close on the JD connection.
        return f"{first} Strong fit for the embeddings-retrieval and ranking-evaluation focus of the role."

    def _concern(self, flags, penalty_reasons, matched_history, matched_skills, beh_facts, yoe):
        if "honeypot" in flags:
            return f"Profile has internal inconsistencies ({penalty_reasons.get('honeypot','')}), so treated as not credible"
        if "role_mismatch" in flags:
            return f"Concern: current role ({penalty_reasons.get('role_mismatch','')}) is outside AI/ML engineering and no such role appears in their history, despite the AI keywords"
        if "consulting_only" in flags:
            return "Concern: entire career at IT-services firms with no product-company experience"
        if "research_only" in flags:
            return "Concern: research-oriented background with little production-deployment signal the JD requires"
        if "cv_speech_primary" in flags:
            return "Concern: expertise centres on CV/speech rather than the NLP/IR retrieval this role needs"
        if "framework_only" in flags:
            return "Concern: AI experience looks framework-led (LangChain) without retrieval/evaluation depth"
        if "behaviorally_unavailable" in flags:
            d = beh_facts["days_inactive"]
            return f"Concern: inactive ~{d}d with {int(beh_facts['response']*100)}% recruiter response, likely not reachable"
        if "outside_india_no_relocate" in flags:
            return f"Concern: based outside India ({beh_facts['location']}) and not open to relocating; no visa sponsorship"
        # Softer concerns for otherwise-fine candidates.
        if beh_facts["notice"] > 30:
            return f"Minor concern: {beh_facts['notice']}-day notice exceeds the sub-30-day preference"
        if matched_skills and len(matched_history) <= 1:
            return "Minor concern: relevant skills are mostly self-declared rather than evidenced in role history"
        try:
            y = float(yoe)
            if y > 9:
                return f"Minor concern: {_fmt_years(yoe)} is above the 5-9y band"
            if y < 5:
                return f"Minor concern: {_fmt_years(yoe)} is below the 5-9y band"
        except (TypeError, ValueError):
            pass
        if not beh_facts["in_india"] and beh_facts["relocate"]:
            return "Note: based outside India but open to relocating to a Tier-1 city"
        return None
