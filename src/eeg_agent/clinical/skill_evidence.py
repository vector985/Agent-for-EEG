"""Evidence for reviewing local skill runs and preparing regression cases."""

def plan_evidence(skill, blockers):
    return {
        "skill": skill,
        "outcome": "waiting_for_input" if blockers else "ready",
        "blocker_fields": sorted({item["field"] for item in blockers}),
    }


def run_evidence(state, trace, skill):
    """Attribute observable conditions without guessing from reply text."""
    findings = []
    completed_tools = {}
    for index, event in enumerate(trace):
        stage, status = event["stage"], event["status"]
        detail = event.get("detail", {})
        tool = detail.get("tool")
        if stage == "compute_feature" and status == "complete":
            completed_tools[tool] = completed_tools.get(tool, 0) + 1
            continue
        if stage == "ingestion" and status == "skipped":
            code, owner = "input_unavailable", "workspace_or_adapter"
        elif stage == "protocol" and detail.get("candidate_segments") == 0:
            code, owner = "no_candidate_windows", "protocol_inputs"
        elif stage == "qc" and status == "skipped":
            code, owner = "preprocessing_blocked", "qc_contract"
        elif stage == "qc" and detail.get("raw_trials") and detail.get("retained_trials") == 0:
            code, owner = "no_qc_windows", "signal_quality"
        elif stage == "validate_contract" and status == "skipped" and detail.get("valid_segments"):
            code, owner = "feature_precondition", "tool_inputs"
        elif stage == "compute_feature" and status == "invalid":
            code, owner = "invalid_tool_output", "tool_implementation"
        elif stage == "aggregate_subjects" and status == "skipped":
            code, owner = "comparison_blocked", "statistics_contract"
        elif stage == "aggregate_subjects" and detail.get("effective_subjects") == 0:
            code, owner = "no_comparable_subjects", "comparison_inputs"
        elif stage == "report" and status == "warning":
            code, owner = "artifact_write_failed", "local_storage"
        else:
            continue
        finding = {"code": code, "owner": owner, "stage": stage, "trace_index": index}
        if tool:
            finding["tool"] = tool
        findings.append(finding)
    if state == "failed" or (state == "needs_review" and not findings):
        findings.append({
            "code": "execution_error" if state == "failed" else "insufficient_evidence",
            "owner": "engineering_review",
            "stage": trace[-1]["stage"] if trace else None,
            "trace_index": len(trace) - 1 if trace else None,
        })
    return {
        "skill": skill,
        "outcome": state,
        "completed_tools": completed_tools,
        "findings": findings,
    }
