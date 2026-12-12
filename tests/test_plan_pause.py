"""Tests for the second human-in-the-loop pause: approve_plan and parse_plan_edits."""

from scout.runner import advance, initial_state, new_config, parse_plan_edits, resume


def test_parse_plan_edits() -> None:
    """parse_plan_edits handles valid edits, empty input, unknown keys, and bad numbers."""
    assert parse_plan_edits("") == {}
    assert parse_plan_edits("   ") == {}
    assert parse_plan_edits("unknown_key=123 bad_num=abc") == {}
    assert parse_plan_edits("max_days_old=abc location=Pune") == {"location": "Pune"}

    parsed = parse_plan_edits("max_days_old=14 location=Pune titles=Data Analyst;BI Analyst")
    assert parsed == {
        "max_days_old": 14,
        "location": "Pune",
        "title_variants": ["Data Analyst", "BI Analyst"],
    }


def test_plan_pause_happens_before_fetch_and_approves(fake, graph) -> None:
    """With require_plan_approval=True, graph pauses before any fetch and resumes on same thread_id."""
    cfg = new_config("plan-approve")
    pause = advance(
        graph,
        initial_state(
            {"role": "Data Analyst", "location": "Bangalore"},
            use_mock_jobs=True,
            require_plan_approval=True,
        ),
        cfg,
    )
    assert pause is not None
    assert pause["type"] == "approve_plan"
    snap = graph.get_state(cfg)
    assert snap.next == ("approve_plan",)
    assert snap.values["postings"] == []
    assert snap.values["n_raw_fetched"] == 0

    pause2 = resume(graph, {"approved": True}, cfg)
    assert pause2 is None
    final_vals = graph.get_state(cfg).values
    assert len(final_vals["postings"]) > 0
    assert any("approved by the user" in n.lower() for n in final_vals["run_notes"])


def test_plan_pause_applies_valid_edit_and_ignores_invalid(fake, graph) -> None:
    """Valid edits update search_plan; invalid edits are ignored and logged."""
    cfg = new_config("plan-edit")
    pause = advance(
        graph,
        initial_state(
            {"role": "Data Analyst", "location": "Bangalore"},
            use_mock_jobs=True,
            require_plan_approval=True,
        ),
        cfg,
    )
    assert pause and pause["type"] == "approve_plan"

    pause2 = resume(graph, {"plan": {"max_days_old": 14}}, cfg)
    assert pause2 is None
    vals = graph.get_state(cfg).values
    assert vals["search_plan"]["max_days_old"] == 14
    assert any("edited by the user" in n.lower() for n in vals["run_notes"])

    cfg_bad = new_config("plan-bad-edit")
    advance(
        graph,
        initial_state(
            {"role": "Data Analyst", "location": "Bangalore"},
            use_mock_jobs=True,
            require_plan_approval=True,
        ),
        cfg_bad,
    )
    resume(graph, {"plan": {"max_days_old": "not-a-number"}}, cfg_bad)
    vals_bad = graph.get_state(cfg_bad).values
    assert vals_bad["search_plan"]["max_days_old"] == 30
    assert any("invalid and ignored" in n.lower() for n in vals_bad["run_notes"])


def test_flag_false_skips_plan_pause(fake, graph) -> None:
    """When require_plan_approval=False, approve_plan is skipped."""
    cfg = new_config("plan-skip")
    pause = advance(
        graph,
        initial_state(
            {"role": "Data Analyst", "location": "Bangalore"},
            use_mock_jobs=True,
            require_plan_approval=False,
        ),
        cfg,
    )
    assert pause is None
    assert not any("approved by the user" in n.lower() for n in graph.get_state(cfg).values["run_notes"])


def test_clarify_followed_by_plan_pause(fake, graph) -> None:
    """An ambiguous request with require_plan_approval=True triggers clarify then approve_plan."""
    cfg = new_config("double-pause")
    p1 = advance(
        graph,
        initial_state(
            {"role": "Engineer", "location": "Texas"},
            use_mock_jobs=True,
            require_plan_approval=True,
        ),
        cfg,
    )
    assert p1 and p1["type"] == "clarify"

    p2 = resume(graph, ["Software engineer"], cfg)
    assert p2 and p2["type"] == "approve_plan"
    assert graph.get_state(cfg).values["postings"] == []

    p3 = resume(graph, {"approved": True}, cfg)
    assert p3 is None
    assert graph.get_state(cfg).values["request"]["role"] == "Software Engineer"


def test_editing_plan_changes_what_is_fetched(fake, graph) -> None:
    """Editing location in approve_plan changes the postings fetched and triggers broadening for Smalltown."""
    cfg_orig = new_config("plan-fetch-orig")
    advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True, require_plan_approval=False),
        cfg_orig,
    )
    orig_vals = graph.get_state(cfg_orig).values

    cfg_edit = new_config("plan-fetch-edit")
    pause = advance(
        graph,
        initial_state({"role": "Data Analyst", "location": "Bangalore"}, use_mock_jobs=True, require_plan_approval=True),
        cfg_edit,
    )
    assert pause and pause["type"] == "approve_plan"
    resume(graph, {"plan": {"location": "Smalltown", "country": "us"}}, cfg_edit)
    edited_vals = graph.get_state(cfg_edit).values

    assert edited_vals["search_plan"]["location"] != "Bangalore"
    assert edited_vals["n_raw_fetched"] != orig_vals["n_raw_fetched"]
    assert edited_vals["retry_count"] >= 1
    assert any("Smalltown" in str(p.get("location", "")) or "US" in str(p.get("location", "")) for p in edited_vals["postings"])

