"""
Honeypot / impossible-profile detection.

The dataset embeds ~80 honeypots with subtly impossible profiles (forced to
relevance tier 0 in the ground truth). Submissions with honeypot rate > 10% in
the top 100 are disqualified at Stage 3. The spec gives concrete examples:

  * "8 years of experience at a company founded 3 years ago"
  * "'expert' proficiency in 10 skills with 0 years used"

We do NOT special-case the ground truth; we detect *internal contradictions* a
real profile cannot have. Rules are intentionally conservative: a false positive
risks dropping a genuine top candidate, while our JD scoring already pushes most
honeypots (keyword stuffers with no real production evidence) far down. We only
flag clear impossibilities.

Each rule returns a human-readable reason. A profile is a honeypot if it trips
any STRONG rule, or two or more MODERATE rules.
"""

from datetime import date

from .jd_profile import REF_DATE, CURRENT_YEAR

# Months of slack allowed before a quantity is treated as impossible (accounts
# for rounding, overlapping roles, pre-career internships, etc.).
SLACK_MONTHS = 12


def _parse_date(s):
    if not s or not isinstance(s, str):
        return None
    try:
        parts = s.split("-")
        return date(int(parts[0]), int(parts[1]), int(parts[2]))
    except (ValueError, IndexError):
        return None


def _months_between(start, end):
    return (end.year - start.year) * 12 + (end.month - start.month)


def detect_honeypot(candidate):
    """Return (is_honeypot, reasons).

    `reasons` is a list of short strings describing each contradiction found.
    """
    strong = []
    moderate = []

    profile = candidate.get("profile", {}) or {}
    try:
        yoe = float(profile.get("years_of_experience", 0) or 0)
    except (TypeError, ValueError):
        yoe = 0.0
    yoe_months = yoe * 12.0

    # --- Rule 1: a skill used longer than the entire career is impossible. ---
    for sk in candidate.get("skills", []) or []:
        dm = sk.get("duration_months")
        if isinstance(dm, (int, float)) and yoe > 0 and dm > yoe_months + SLACK_MONTHS:
            strong.append(
                f"claims {int(dm)}mo on skill '{sk.get('name','?')}' but only "
                f"{yoe:.1f}y total experience"
            )
            break

    # --- Rule 2: expert/advanced proficiency with explicit 0 months used. ---
    expert_zero = [
        sk.get("name", "?")
        for sk in candidate.get("skills", []) or []
        if sk.get("proficiency") in ("advanced", "expert")
        and sk.get("duration_months") == 0
    ]
    if len(expert_zero) >= 5:
        strong.append(
            f"{len(expert_zero)} skills marked advanced/expert with 0 months used"
        )
    elif len(expert_zero) >= 3:
        moderate.append(
            f"{len(expert_zero)} advanced/expert skills with 0 months used"
        )

    # --- Rule 3: a single role longer than the whole stated career. ---
    for job in candidate.get("career_history", []) or []:
        dm = job.get("duration_months")
        if isinstance(dm, (int, float)) and yoe > 0 and dm > yoe_months + SLACK_MONTHS + 6:
            strong.append(
                f"tenure at '{job.get('company','?')}' ({int(dm)}mo) exceeds total "
                f"experience ({yoe:.1f}y)"
            )
            break

    # --- Rule 4: career-history dates internally inconsistent. ---
    for job in candidate.get("career_history", []) or []:
        start = _parse_date(job.get("start_date"))
        end = _parse_date(job.get("end_date")) if job.get("end_date") else REF_DATE
        if start is None or end is None:
            continue
        if end < start:
            strong.append(f"'{job.get('company','?')}' end_date precedes start_date")
            break
        dm = job.get("duration_months")
        if isinstance(dm, (int, float)):
            actual = _months_between(start, end)
            if abs(actual - dm) > 24:
                strong.append(
                    f"'{job.get('company','?')}' duration ({int(dm)}mo) contradicts "
                    f"its dates (~{actual}mo)"
                )
                break

    # --- Rule 5 (moderate): experience predates plausible education start. ---
    edu_starts = [
        e.get("start_year")
        for e in candidate.get("education", []) or []
        if isinstance(e.get("start_year"), int)
    ]
    if edu_starts and yoe > 0:
        earliest = min(edu_starts)
        years_since_edu = CURRENT_YEAR - earliest
        if yoe > years_since_edu + 2:
            moderate.append(
                f"{yoe:.1f}y experience but education only began {earliest} "
                f"({years_since_edu}y ago)"
            )

    reasons = strong + moderate
    is_honeypot = bool(strong) or len(moderate) >= 2
    return is_honeypot, reasons
