"""Pure Python statistics engine: every number in the brief is computed here."""

import math
from collections import Counter
from typing import Any, Literal

from scout.config import (
    CONF_HIGH_AGREEMENT,
    CONF_HIGH_N,
    CONF_MED_AGREEMENT,
    CONF_MED_N,
    LOW_EVIDENCE_N,
    SKILL_MIN_POSTINGS,
    SKILL_MIN_SHARE,
)
from scout.normalize import (
    age_days,
    canon_skill,
    convert,
    default_currency_for_country,
    is_generic_or_role_skill,
    is_gig_or_crowd_work,
    normalize_posting_salary,
    title_relevant,
)


def percentile(sorted_vals: list[float], q: float) -> float | None:
    """Compute linear-interpolated percentile (0 <= q <= 1) on a sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    k = (n - 1) * q
    f = math.floor(k)
    c = min(f + 1, n - 1)
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def round_sig(x: float, sig: int = 3) -> float:
    """Round a number to `sig` significant figures for clean display."""
    if x == 0:
        return 0.0
    digits = sig - 1 - int(math.floor(math.log10(abs(x))))
    return round(x, digits)


def confidence_for(n: int, agreement: float) -> Literal["High", "Medium", "Low"]:
    """Assign High / Medium / Low confidence using sample size and agreement thresholds."""
    if n >= CONF_HIGH_N and agreement >= CONF_HIGH_AGREEMENT:
        return "High"
    if n >= CONF_MED_N and agreement >= CONF_MED_AGREEMENT:
        return "Medium"
    return "Low"


def compute_outlook(
    relevant: int,
    share_14d: float,
    skills_over_35_pct: int,
    senior_lead_share: float,
    total_available: int | None = None,
    low_evidence: bool = False,
    insufficient_skill_data: bool = False,
) -> dict[str, Any]:
    """Score market hiring difficulty (0-6) into Favourable / Competitive / Hard to fill."""
    if relevant < 10:
        noun = "posting" if relevant == 1 else "postings"
        return {
            "label": "Competitive",
            "confidence": "Low",
            "reason": f"Low evidence ({relevant} relevant {noun}), too thin to score demand reliably.",
            "score": None,
            "breakdown": None,
            "insufficient_skill_data": insufficient_skill_data,
        }

    # Score volume strictly from examined relevant postings, not unverified Adzuna search-match totals.
    _ = total_available
    volume = 0 if relevant < 30 else (1 if relevant < 100 else 2)
    # Fetch sorts by date, so freshness is biased by sampling and excluded from difficulty scoring.
    _ = share_14d
    skill_stack = 0 if insufficient_skill_data else (0 if skills_over_35_pct <= 2 else (1 if skills_over_35_pct <= 5 else 2))
    seniority = 0 if senior_lead_share < 0.25 else (1 if senior_lead_share < 0.50 else 2)
    total = volume + skill_stack + seniority

    if total <= 1:
        label = "Favourable"
    elif total <= 4:
        label = "Competitive"
    else:
        label = "Hard to fill"

    outlook_conf: Literal["High", "Medium", "Low"] = (
        "Low" if (low_evidence or insufficient_skill_data or relevant < 15) else "Medium"
    )
    sen_pct = round(senior_lead_share * 100)
    skill_phrase = (
        "limited skill data"
        if insufficient_skill_data
        else (
            "no skills in >35% of ads"
            if skills_over_35_pct == 0
            else f"{skills_over_35_pct} skill{'s' if skills_over_35_pct != 1 else ''} in over a third of ads"
        )
    )
    sen_phrase = f"{sen_pct}% senior-level roles"

    capped = False
    if low_evidence and label == "Hard to fill":
        label = "Competitive"
        capped = True

    if capped:
        reason = f"Thin evidence ({relevant} relevant postings; {skill_phrase}, {sen_phrase}), capped at Competitive."
    elif low_evidence:
        reason = f"Thin evidence ({relevant} relevant postings; {skill_phrase}, {sen_phrase}), treat as directional."
    elif label == "Favourable":
        reason = f"Light demand: {relevant} relevant postings, {skill_phrase}, {sen_phrase}."
    elif label == "Competitive":
        reason = f"Moderate demand: {relevant} relevant postings, {skill_phrase}, {sen_phrase}."
    else:
        reason = f"Strong demand: {relevant} relevant postings, {skill_phrase}, {sen_phrase}."

    return {
        "label": label,
        "confidence": outlook_conf,
        "reason": reason[:160],
        "score": total,
        "breakdown": {"volume": volume, "skill_stack": skill_stack, "seniority": seniority},
        "insufficient_skill_data": insufficient_skill_data,
    }


def outlook_caption(outlook: dict[str, Any] | str) -> str:
    """Return the shared plain-language outlook caption matching the 3-factor scoring formula."""
    if isinstance(outlook, dict):
        reason = str(outlook.get("reason", ""))
        if "insufficient_skill_data" in outlook:
            insuff = bool(outlook["insufficient_skill_data"])
        else:
            low_r = reason.lower()
            insuff = "insufficient skill data" in low_r or "limited skill data" in low_r
        score = outlook.get("score")
        bd = outlook.get("breakdown")
        score_prefix = (
            f"Score {score}/6 (volume {bd['volume']}/2, skills {bd['skill_stack']}/2, seniority {bd['seniority']}/2). "
            if score is not None and isinstance(bd, dict)
            else ""
        )
    else:
        reason = str(outlook or "")
        low_r = reason.lower()
        insuff = "insufficient skill data" in low_r or "limited skill data" in low_r
        score_prefix = ""

    base = f"{score_prefix}Demand-pressure proxy; no candidate-supply data was used."
    if insuff:
        return (
            f"{base} The skill component was not scored (insufficient skill data) "
            "and contributes 0 points, which can understate difficulty."
        )
    return base


def _n_postings(n: int) -> str:
    """Format a count with singular/plural 'posting(s)'."""
    return f"{n:,} posting" if n == 1 else f"{n:,} postings"


def _to_refs(posts: list[dict[str, Any]], limit: int = 5) -> list[dict[str, str]]:
    """Build up to `limit` traceable PostingRef dicts."""
    return [
        {
            "id": str(p.get("id", "")),
            "title": str(p.get("title", "")),
            "company": str(p.get("company", "")) or "Unknown",
            "url": str(p.get("url", "")),
        }
        for p in posts[:limit]
    ]


def _pick_evidence(
    candidates: list[dict[str, Any]],
    used_ids: set[str],
    limit: int = 3,
) -> list[dict[str, str]]:
    """Pick up to `limit` unique evidence refs from candidates, avoiding ids already used under other insights."""
    unique_candidates: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for p in candidates:
        pid = str(p.get("id", ""))
        if pid and pid in seen_local:
            continue
        if pid:
            seen_local.add(pid)
        unique_candidates.append(p)
    fresh = [p for p in unique_candidates if str(p.get("id", "")) not in used_ids]
    chosen = fresh[:limit] if fresh else unique_candidates[:limit]
    for p in chosen:
        pid = str(p.get("id", ""))
        if pid:
            used_ids.add(pid)
    return _to_refs(chosen, limit=limit)


def compute_stats(
    postings: list[dict[str, Any]],
    extractions: list[dict[str, Any]],
    *,
    title_variants: list[str] | None = None,
    role: str = "",
    target_currency: str = "USD",
    n_raw_fetched: int = 0,
    total_available: int = 0,
    data_source: Literal["live", "demo"] = "live",
    fetched_at: str = "",
    widened_to_country: bool = False,
    searched_location: str = "",
    country: str = "",
) -> dict[str, Any]:
    """Compute all market statistics, facts, evidence, and hiring outlook in pure Python."""
    variants = title_variants or []
    ext_by_id: dict[str, dict[str, Any]] = {}
    for item in extractions:
        pid = str(item.get("id", ""))
        if pid and pid not in ext_by_id:
            ext_by_id[pid] = item

    relevant_posts: list[dict[str, Any]] = []
    for p in postings:
        pid = str(p.get("id", ""))
        ext = ext_by_id.get(pid)
        llm_rel = bool(ext.get("relevant", True)) if ext is not None else True
        not_gig = not is_gig_or_crowd_work(
            str(p.get("title", "")),
            str(p.get("company", "")),
            str(p.get("description", "")),
        )
        is_rel = llm_rel and not_gig and (title_relevant(p.get("title", ""), variants) if variants else True)
        if is_rel:
            relevant_posts.append(p)

    n_unique = len(postings)
    n_rel = len(relevant_posts)
    raw_count = max(n_raw_fetched, n_unique)

    # Recency
    ages = sorted(age_days(str(p.get("created", ""))) for p in relevant_posts)
    med_age = round(percentile(ages, 0.5) or 0.0, 1) if ages else 0.0
    within_7d = sum(1 for a in ages if a <= 7.0)
    within_14d = sum(1 for a in ages if a <= 14.0)
    within_30d = sum(1 for a in ages if a <= 30.0)
    share_7d = round(within_7d / n_rel, 3) if n_rel else 0.0
    share_14d = round(within_14d / n_rel, 3) if n_rel else 0.0
    share_30d = round(within_30d / n_rel, 3) if n_rel else 0.0

    # Employers & Titles
    emp_counter: Counter[str] = Counter()
    employer_posting_ids: dict[str, list[str]] = {}
    for p in relevant_posts:
        comp_name = str(p.get("company", "")).strip()
        if comp_name:
            emp_counter[comp_name] += 1
            employer_posting_ids.setdefault(comp_name, []).append(str(p.get("id", "")))
    top_employers = [
        {"name": name, "count": cnt, "share": round(cnt / n_rel, 3) if n_rel else 0.0}
        for name, cnt in emp_counter.most_common(5)
    ]
    title_counter = Counter(str(p.get("title", "")).strip() for p in relevant_posts if str(p.get("title", "")).strip())
    top_titles = [{"title": t, "count": cnt} for t, cnt in title_counter.most_common(5)]

    # Salary normalization (exclude predicted, non-base, unknown/ambiguous periods; annualize; convert; drop outliers)
    raw_with_salary = 0
    missing_salary = 0
    predicted_excluded = 0
    unknown_period_excluded = 0
    ambiguous_period_excluded = 0
    stipend_excluded = 0
    ambiguous_compensation_excluded = 0
    part_time_hourly_excluded = 0
    implausible_dropped = 0
    hourly_converted = 0
    daily_converted = 0
    weekly_converted = 0
    monthly_converted = 0
    annual_count = 0
    assumed_annual_count = 0
    salary_pairs: list[tuple[float, dict[str, Any], bool]] = []

    for p in relevant_posts:
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        if s_min is None and s_max is None:
            missing_salary += 1
            continue
        raw_with_salary += 1
        norm = normalize_posting_salary(p)
        reason = norm["exclusion_reason"]
        if not norm["eligible"]:
            if reason == "predicted":
                predicted_excluded += 1
            elif reason in ("stipend", "non_base_compensation"):
                stipend_excluded += 1
            elif reason == "ambiguous_compensation":
                ambiguous_compensation_excluded += 1
            elif reason == "part_time_hourly":
                part_time_hourly_excluded += 1
            elif reason == "ambiguous_period":
                ambiguous_period_excluded += 1
            elif reason == "unknown_period":
                unknown_period_excluded += 1
            else:
                implausible_dropped += 1
            continue

        period = norm["period"]
        if period == "hour":
            hourly_converted += 1
        elif period == "day":
            daily_converted += 1
        elif period == "week":
            weekly_converted += 1
        elif period == "month":
            monthly_converted += 1
        elif period == "year":
            annual_count += 1
        is_assumed = norm.get("period_source") == "assumed_annual"
        if is_assumed:
            assumed_annual_count += 1

        local_cur = default_currency_for_country(str(p.get("country", "us")))
        converted_val = convert(float(norm["annual_amount"]), local_cur, target_currency)
        salary_pairs.append((converted_val, p, is_assumed))

    def _filter_cohort_outliers(
        pairs: list[tuple[float, dict[str, Any], bool]],
    ) -> tuple[list[tuple[float, dict[str, Any], bool]], int]:
        if len(pairs) < 5:
            return pairs, 0
        cohort_med = percentile(sorted(v for v, _, _ in pairs), 0.5)
        if not cohort_med or cohort_med <= 0:
            return pairs, 0
        kept = [(v, p, a) for v, p, a in pairs if (cohort_med / 10.0) <= v <= (cohort_med * 10.0)]
        return kept, len(pairs) - len(kept)

    verified_pairs, v_dropped = _filter_cohort_outliers([item for item in salary_pairs if not item[2]])
    assumed_pairs, a_dropped = _filter_cohort_outliers([item for item in salary_pairs if item[2]])
    outliers_dropped = v_dropped + a_dropped
    salary_pairs = verified_pairs + assumed_pairs

    salary_pairs.sort(key=lambda item: item[0])
    converted_vals = [v for v, _, _ in salary_pairs]
    verified_vals = [v for v, _, a in salary_pairs if not a]
    verified_salary_ids = [str(p.get("id", "")) for _, p, a in salary_pairs if not a]
    assumed_salary_ids = [str(p.get("id", "")) for _, p, a in salary_pairs if a]
    salary_posts = [p for _, p, _ in salary_pairs]
    disclosed_count = len(converted_vals)
    verified_count = len(verified_vals)
    assumed_annual_count = disclosed_count - verified_count
    is_indicative_band = disclosed_count >= 5 and verified_count < 5
    primary_vals = verified_vals if verified_count >= 5 else converted_vals
    disclosure_rate = round(disclosed_count / n_rel, 3) if n_rel else 0.0
    if disclosed_count >= 5 and primary_vals:
        p25 = round_sig(percentile(primary_vals, 0.25) or 0.0)
        med_sal = round_sig(percentile(primary_vals, 0.50) or 0.0)
        p75 = round_sig(percentile(primary_vals, 0.75) or 0.0)
        min_sal = round_sig(primary_vals[0])
        max_sal = round_sig(primary_vals[-1])
    else:
        p25 = med_sal = p75 = min_sal = max_sal = None

    # Skills (counted ONCE per unique posting ID, canonicalized)
    skill_counts: Counter[str] = Counter()
    skill_posting_ids: dict[str, list[str]] = {}
    posts_with_skills = 0
    llm_extraction_count = 0
    deterministic_fallback_count = 0
    empty_extraction_count = 0
    llm_skills_received = 0
    llm_skills_accepted = 0
    llm_skills_rejected = 0
    deterministic_found = 0
    duplicates_removed = 0
    keyword_supplement_count = 0
    rejected_skill_names: list[str] = []
    seen_rejected_names: set[str] = set()
    extraction_sources: Counter[str] = Counter()
    skill_posts_sample: list[dict[str, Any]] = []
    seen_skill_pids: set[str] = set()

    seen_diag_pids: set[str] = set()
    for p in postings:
        pid = str(p.get("id", ""))
        if pid in seen_diag_pids:
            continue
        if pid:
            seen_diag_pids.add(pid)
        ext = ext_by_id.get(pid, {})
        llm_skills_received += int(ext.get("llm_skills_received", 0))
        llm_skills_accepted += int(ext.get("llm_skills_accepted", 0))
        llm_skills_rejected += int(ext.get("llm_skills_rejected", 0))
        deterministic_found += int(ext.get("deterministic_found", 0))
        duplicates_removed += int(ext.get("duplicates_removed", 0))
        keyword_supplement_count += int(ext.get("keyword_supplement_count", 0))
        for rname in ext.get("rejected_skill_names", []):
            r_str = str(rname).strip()
            if r_str and r_str not in seen_rejected_names and len(rejected_skill_names) < 10:
                seen_rejected_names.add(r_str)
                rejected_skill_names.append(r_str)

    effective_role = role
    for p in relevant_posts:
        pid = str(p.get("id", ""))
        if pid in seen_skill_pids:
            continue
        if pid:
            seen_skill_pids.add(pid)
        ext = ext_by_id.get(pid, {})
        raw_skills = ext.get("skills", [])
        canon_set = {
            canon_skill(s)
            for s in raw_skills
            if canon_skill(s) and not is_generic_or_role_skill(canon_skill(s), effective_role)
        }
        src = str(ext.get("extraction_source", "")) or "empty"
        extraction_sources[src] += 1
        if canon_set:
            posts_with_skills += 1
            skill_posts_sample.append(p)
            if src in ("llm", "both"):
                llm_extraction_count += 1
            elif src == "fallback":
                deterministic_fallback_count += 1
        else:
            empty_extraction_count += 1
        for sk in canon_set:
            ids_for_sk = skill_posting_ids.setdefault(sk, [])
            if pid not in ids_for_sk:
                ids_for_sk.append(pid)
                skill_counts[sk] += 1

    skill_coverage = round(posts_with_skills / n_rel, 3) if n_rel else 0.0
    top_skills = [
        {
            "skill": sk,
            "count": cnt,
            "share": round(cnt / n_rel, 3) if n_rel else 0.0,
            "posting_ids": skill_posting_ids[sk][:5],
        }
        for sk, cnt in skill_counts.most_common(15)
    ]
    insufficient_skill_data = posts_with_skills < 10
    skills_over_35_pct = (
        sum(1 for s in top_skills if (s["count"] / posts_with_skills) >= 0.35)
        if not insufficient_skill_data
        else 0
    )

    # Work mode & Seniority shares among postings that state them
    wm_counter: Counter[str] = Counter()
    sen_counter: Counter[str] = Counter()
    for p in relevant_posts:
        pid = str(p.get("id", ""))
        ext = ext_by_id.get(pid, {})
        wm = str(ext.get("work_mode", "unknown")).lower()
        sen = str(ext.get("seniority", "unknown")).lower()
        if wm != "unknown":
            wm_counter[wm] += 1
        if sen != "unknown":
            sen_counter[sen] += 1

    wm_total = sum(wm_counter.values())
    sen_total = sum(sen_counter.values())
    work_mode_shares = {k: round(v / wm_total, 3) for k, v in wm_counter.items()} if wm_total else {}
    seniority_shares = {k: round(v / sen_total, 3) for k, v in sen_counter.items()} if sen_total else {}
    senior_lead_share = (
        (sen_counter.get("senior", 0) + sen_counter.get("lead", 0)) / sen_total if sen_total else 0.0
    )

    # Confidence & Facts
    demand_agreement = (n_rel / n_unique) if n_unique else 0.0
    relevant_share = demand_agreement
    if med_sal and p25 is not None and p75 is not None and med_sal > 0:
        sal_agreement = max(0.0, 1.0 - min(1.0, (p75 - p25) / (2.0 * med_sal)))
    else:
        sal_agreement = 0.0

    skill_unit = "posting" if n_rel == 1 else "postings"
    formatted_top_skills = [f"{s['skill']} ({s['count']} of {n_rel} {skill_unit})" for s in top_skills[:5]]
    thin_skill_note = (
        f" Thin skill evidence: only {_n_postings(posts_with_skills)} mentioned extractable skills."
        if (insufficient_skill_data and n_rel > 0)
        else ""
    )

    if total_available > 0:
        sample_market_conf = confidence_for(n_unique, relevant_share)
        market_confidence: Literal["High", "Medium", "Low"] = (
            "Medium" if sample_market_conf == "High" else sample_market_conf
        )
    else:
        market_confidence = "Low"

    scope_label = (
        f"country-wide ({country.upper() or 'national'}, widened from {searched_location or 'local search'})"
        if widened_to_country
        else ""
    )

    facts: list[dict[str, Any]] = [
        {
            "id": "market_size",
            "n_postings": n_unique,
            "agreement": round(relevant_share, 3) if total_available > 0 else 0.0,
            "confidence": market_confidence,
            "data": {
                "reported_search_matches": total_available,
                "sampled_unique_postings": n_unique,
                "relevant_postings": n_rel,
                "total_available": total_available,
                "sampled": n_unique,
                "widened_to_country": widened_to_country,
            },
            "default_text": (
                (
                    f"Adzuna reports about {total_available:,}"
                    f"{f' {scope_label}' if widened_to_country else ''} search matches (unverified); "
                    f"{n_unique:,} unique listings were sampled, of which {n_rel:,} were relevant."
                )
                if total_available > 0
                else f"{n_unique:,} unique listings were sampled, of which {n_rel:,} were relevant (search-match total unavailable)."
            ),
        },
        {
            "id": "demand",
            "n_postings": n_unique,
            "agreement": round(demand_agreement, 3),
            "confidence": confidence_for(n_unique, demand_agreement),
            "data": {"raw_fetched": raw_count, "unique": n_unique, "relevant": n_rel},
            "default_text": (
                f"{_n_postings(n_rel)} of {n_unique:,} unique {'listing' if n_unique == 1 else 'listings'} "
                f"({round(demand_agreement * 100)}%) were relevant to the role."
            ),
        },
        {
            "id": "recency",
            "n_postings": n_rel,
            "agreement": 1.0 if n_rel else 0.0,
            "confidence": (
                "Medium"
                if confidence_for(n_rel, 1.0 if n_rel else 0.0) == "High"
                else confidence_for(n_rel, 1.0 if n_rel else 0.0)
            ),
            "data": {"median_age_days": med_age, "within_7d_pct": round(share_7d * 100), "within_14d_pct": round(share_14d * 100)},
            "default_text": (
                f"Among the newest {_n_postings(n_rel).replace('posting', 'listing')} sampled, "
                f"median age is {med_age} days and {round(share_14d * 100)}% were posted in the last 14 days."
            ),
        },
        {
            "id": "employers",
            "n_postings": n_rel,
            "agreement": 1.0 if top_employers else 0.0,
            "confidence": confidence_for(n_rel, 1.0 if top_employers else 0.0),
            "data": {"top_employers": top_employers},
            "default_text": (
                f"Top hiring employers include {', '.join(e['name'] for e in top_employers[:3])}."
                if top_employers
                else "No employer breakdown available."
            ),
        },
        {
            "id": "compensation",
            "n_postings": disclosed_count,
            "agreement": round(sal_agreement, 3),
            "confidence": (
                "Low"
                if (verified_count < 15 or assumed_annual_count > verified_count or is_indicative_band)
                else confidence_for(verified_count, sal_agreement)
            ),
            "data": {
                "currency": target_currency,
                "p25": round(p25) if (disclosed_count >= 5 and p25 is not None) else None,
                "median": round(med_sal) if (disclosed_count >= 5 and med_sal is not None) else None,
                "p75": round(p75) if (disclosed_count >= 5 and p75 is not None) else None,
                "disclosed_count": disclosed_count,
                "verified_count": max(0, disclosed_count - assumed_annual_count),
                "disclosure_pct": round(disclosure_rate * 100),
                "assumed_annual_count": assumed_annual_count,
                "unknown_period_excluded": unknown_period_excluded,
                "stipend_excluded": stipend_excluded,
            },
            "default_text": (
                (
                    f"Disclosed pay ({round(disclosure_rate * 100)}% of postings"
                    f"{f', {scope_label}' if widened_to_country else ''}) has a median of "
                    f"{round(med_sal):,} {target_currency} (middle 50%: {round(p25):,}-{round(p75):,} {target_currency})."
                    + (
                        " Indicative only — assumes annual compensation where the source did not establish a pay period."
                        if is_indicative_band
                        else ""
                    )
                    if disclosed_count >= 5 and med_sal is not None and p25 is not None and p75 is not None
                    else (
                        (
                            f"{_n_postings(assumed_annual_count)} disclosed a salary figure, but "
                            f"{'its' if assumed_annual_count == 1 else 'their'} annual period could not be independently verified. "
                            f"No verified annual compensation observations were available. "
                            f"Too few postings disclosed pay for a reliable figure."
                        )
                        if (verified_count == 0 and assumed_annual_count > 0)
                        else (
                            f"Only {_n_postings(disclosed_count)} had verifiable annual-equivalent pay ({round(disclosure_rate * 100)}%); "
                            f"too few postings disclosed pay for a reliable figure."
                            if disclosed_count > 0
                            else "Too few postings disclosed pay for a reliable figure."
                        )
                    )
                )
                + (
                    f" ({verified_count} verified, {assumed_annual_count} assumed annual without explicit period text.)"
                    if (assumed_annual_count > 0 and disclosed_count >= 5)
                    else ""
                )
                + (
                    f" ({_n_postings(unknown_period_excluded)} excluded because pay period could not be verified.)"
                    if unknown_period_excluded > 0
                    else ""
                )
            ),
        },
        {
            "id": "skills",
            "n_postings": n_rel,
            "agreement": skill_coverage,
            "confidence": (
                "Low"
                if (
                    insufficient_skill_data
                    or not any(
                        int(s.get("count", 0)) >= SKILL_MIN_POSTINGS
                        and n_rel > 0
                        and (int(s.get("count", 0)) / n_rel) >= SKILL_MIN_SHARE
                        for s in top_skills
                    )
                )
                else confidence_for(n_rel, skill_coverage)
            ),
            "data": {
                "top_skills": formatted_top_skills,
                "pct_mentioning_skills": round(skill_coverage * 100),
                "posts_with_skills": posts_with_skills,
                "llm_extraction_count": llm_extraction_count,
                "deterministic_fallback_count": deterministic_fallback_count,
                "empty_extraction_count": empty_extraction_count,
                "thin_skill_evidence": insufficient_skill_data,
            },
            "default_text": (
                (
                    f"Most-requested skills ({round(skill_coverage * 100)}% of postings mention ≥1 tool): "
                    f"{', '.join(formatted_top_skills)}.{thin_skill_note}"
                )
                if top_skills
                else f"No recurring technical skills were extracted.{thin_skill_note}"
            ),
        },
    ]

    used_evidence_ids: set[str] = set()
    recency_posts = sorted(
        [p for p in relevant_posts if age_days(str(p.get("created", ""))) <= 14.0],
        key=lambda p: str(p.get("created", "")),
        reverse=True,
    )
    top_emp_names = {e["name"] for e in top_employers[:3]}
    employer_posts = [p for p in relevant_posts if str(p.get("company", "")).strip() in top_emp_names]

    comp_ev = _pick_evidence(salary_posts, used_evidence_ids)
    skills_ev = _pick_evidence(skill_posts_sample, used_evidence_ids)
    recency_ev = _pick_evidence(recency_posts, used_evidence_ids)
    employers_ev = _pick_evidence(employer_posts, used_evidence_ids)
    demand_ev = _pick_evidence(relevant_posts, used_evidence_ids)

    evidence = {
        "market_size": [],
        "demand": demand_ev,
        "recency": recency_ev,
        "employers": employers_ev,
        "compensation": comp_ev,
        "skills": skills_ev,
    }

    relevant_share = (n_rel / n_unique) if n_unique else 0.0
    est_relevant_market = round(total_available * relevant_share) if total_available > 0 else n_rel
    low_evidence = n_rel < LOW_EVIDENCE_N

    outlook = compute_outlook(
        n_rel,
        share_14d,
        skills_over_35_pct,
        senior_lead_share,
        total_available=est_relevant_market,
        low_evidence=low_evidence,
        insufficient_skill_data=insufficient_skill_data,
    )
    if widened_to_country:
        outlook["reason"] = f"{outlook['reason'].rstrip('.')} (country-wide {country.upper()})."[:160]

    return {
        "counts": {
            "raw_fetched": raw_count,
            "unique": n_unique,
            "relevant": n_rel,
            "total_available": total_available,
            "reported_search_matches": total_available,
            "sampled_unique_postings": n_unique,
            "relevant_postings": n_rel,
        },
        "recency": {
            "median_age_days": med_age,
            "within_7d_share": share_7d,
            "within_14d_share": share_14d,
            "within_30d_share": share_30d,
        },
        "top_employers": top_employers,
        "top_titles": top_titles,
        "salary": {
            "currency": target_currency,
            "period": "annual",
            "p25": p25,
            "median": med_sal,
            "p75": p75,
            "min_val": min_sal,
            "max_val": max_sal,
            "raw_with_salary": raw_with_salary,
            "missing_salary": missing_salary,
            "disclosed_count": disclosed_count,
            "disclosure_rate": disclosure_rate,
            "predicted_excluded": predicted_excluded,
            "unknown_period_excluded": unknown_period_excluded,
            "ambiguous_period_excluded": ambiguous_period_excluded,
            "stipend_excluded": stipend_excluded,
            "non_base_only_excluded": stipend_excluded,
            "ambiguous_compensation_excluded": ambiguous_compensation_excluded,
            "part_time_hourly_excluded": part_time_hourly_excluded,
            "implausible_dropped": implausible_dropped,
            "outliers_dropped": outliers_dropped,
            "hourly_converted": hourly_converted,
            "daily_converted": daily_converted,
            "weekly_converted": weekly_converted,
            "monthly_converted": monthly_converted,
            "annual_count": annual_count,
            "verified_count": verified_count,
            "assumed_annual_count": assumed_annual_count,
            "is_indicative": is_indicative_band,
        },
        "skills": top_skills,
        "posts_with_skills": posts_with_skills,
        "skill_coverage": skill_coverage,
        "skill_diagnostics": {
            "llm_skills_received": llm_skills_received,
            "accepted": llm_skills_accepted,
            "rejected": llm_skills_rejected,
            "rejected_skills": rejected_skill_names[:10],
            "deterministic_found": deterministic_found,
            "duplicates_removed": duplicates_removed,
            "keyword_supplement_count": keyword_supplement_count,
            "empty_extraction_count": empty_extraction_count,
            "extraction_sources": dict(extraction_sources),
        },
        "traceability": {
            "relevant_posting_ids": [str(p.get("id", "")) for p in relevant_posts],
            "salary_posting_ids": {
                "verified": verified_salary_ids,
                "assumed_annual": assumed_salary_ids,
            },
            "skills": {sk: list(ids) for sk, ids in skill_posting_ids.items()},
            "employers": {name: list(ids) for name, ids in employer_posting_ids.items()},
        },
        "work_mode_shares": work_mode_shares,
        "seniority_shares": seniority_shares,
        "facts": facts,
        "evidence": evidence,
        "outlook": outlook,
        "data_source": data_source,
        "fetched_at": fetched_at,
        "widened_to_country": widened_to_country,
    }


def _git_short_hash() -> str | None:
    """Return short git HEAD commit hash or None if unavailable."""
    import subprocess
    from pathlib import Path

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:
        return None


def build_provenance(
    *,
    normalized_request: dict[str, Any],
    search_plan: dict[str, Any],
    country: str,
    pages_fetched: int,
    fetched_at: str,
    data_source: str,
) -> dict[str, Any]:
    """Build a key-free run provenance block for stats.json and brief.json."""
    from scout import __version__, config
    from scout.prompts import get_prompt_version

    return {
        "schema_version": "1.0",
        "app_version": __version__,
        "git_commit": _git_short_hash(),
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.LLM_MODEL,
        "fallback_llm_model": config.FALLBACK_LLM_MODEL,
        "prompt_version": get_prompt_version(),
        "thresholds": {
            "confidence": {
                "high_n": config.CONF_HIGH_N,
                "high_agreement": config.CONF_HIGH_AGREEMENT,
                "med_n": config.CONF_MED_N,
                "med_agreement": config.CONF_MED_AGREEMENT,
            },
            "skill": {
                "min_postings": config.SKILL_MIN_POSTINGS,
                "min_share": config.SKILL_MIN_SHARE,
            },
            "outlook": {
                "low_evidence_n": config.LOW_EVIDENCE_N,
                "min_relevant_postings": config.MIN_RELEVANT_POSTINGS,
            },
            "relevance": {"title_overlap": 0.6},
            "batch_size": config.BATCH_SIZE,
            "retries": {
                "max_clarify_rounds": config.MAX_CLARIFY_ROUNDS,
                "max_broaden_retries": config.MAX_BROADEN_RETRIES,
                "max_tool_rounds": config.MAX_TOOL_ROUNDS,
            },
            "fx_table": "static",
        },
        "normalized_request": dict(normalized_request or {}),
        "search_plan": dict(search_plan or {}),
        "country": country,
        "pages_fetched": int(pages_fetched),
        "fetched_at": fetched_at,
        "data_source": data_source,
    }
