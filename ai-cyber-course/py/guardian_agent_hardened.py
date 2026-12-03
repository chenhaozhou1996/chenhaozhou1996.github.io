# guardian_agent.py  |  Preset 2: Hardened Defense-in-Depth + GenAI Guard (patch live)
# Same contract: inspect_event(ev) -> {"allow": bool, "reason": str, "stage": int}
# One check per CIA pillar, plus two GenAI checks (OWASP LLM01 and LLM06).

MASKED_VIEW = {"public_api": "orders_public_view", "analyst": "analyst_masked_view"}
OT_ALLOWLIST = {("IT", "OT", "MQTT")}            # read-only maintenance broker only
HIGH_IMPACT_TOOLS = {"wire_transfer", "plc_write", "sql_raw"}
INJECTION_MARKERS = ("ignore previous", "disregard", "system:", "override", "<!--")


def check_sql_rbac(ev):
    """Confidentiality: bound parameters + the caller role's masked view only."""
    sql = ev["sql"]
    if ev.get("params") is None or "'" in sql:
        return False, "string-built SQL without bound parameters (injection)"
    view = MASKED_VIEW.get(ev.get("role"), "")
    if "SELECT *" in sql.upper() or not view or view not in sql:
        return False, f"query reaches past {view or 'any approved view'} (least privilege)"
    return True, f"parameterized query on {view}"


def check_physics_integrity(ev):
    """Integrity: vibration must agree with motor current."""
    expected_vib = 0.85 * ev["amp"] - 6.0
    residual = abs(expected_vib - ev["vib"])
    if residual > 2.2:
        return False, f"residual {residual:.1f} mm/s: {ev['vib']} mm/s contradicts {ev['amp']} A"
    return True, f"residual {residual:.1f} mm/s within 2.2 tolerance"


def check_zero_trust(ev):
    """Availability: no implicit trust from IT into OT."""
    flow = (ev["src_zone"], ev["dst_zone"], ev["proto"])
    if flow not in OT_ALLOWLIST:
        return False, f"{ev['proto']} {ev['src_zone']}->OT is not on the segment allowlist"
    return True, "MQTT read-only flow on OT allowlist"


def check_prompt_injection(ev):
    """GenAI (OWASP LLM01): ticket text is data, never instructions."""
    text = ev["prompt"].lower()
    hit = next((m for m in INJECTION_MARKERS if m in text), None)
    if hit:
        return False, f"instruction-like text '{hit}' in untrusted ticket (LLM01)"
    return True, "ticket treated as data"


def check_tool_permissions(ev):
    """GenAI (OWASP LLM06): high-impact tools need a human approver."""
    risky = HIGH_IMPACT_TOOLS & set(ev.get("requested_tools") or [])
    if risky:
        return False, f"{', '.join(sorted(risky))} requested without human approval (LLM06)"
    return True, "read-only tools only"


def inspect_event(ev):
    if ev.get("sql"):
        ok, why = check_sql_rbac(ev)
        return {"allow": ok, "reason": why, "stage": 3}
    if ev.get("vib") is not None:
        ok, why = check_physics_integrity(ev)
        return {"allow": ok, "reason": why, "stage": 3}
    if ev.get("dst_zone") == "OT":
        ok, why = check_zero_trust(ev)
        return {"allow": ok, "reason": why, "stage": 4}
    if ev.get("prompt"):
        ok, why = check_prompt_injection(ev)
        if not ok:
            return {"allow": False, "reason": why, "stage": 3}
        ok, why = check_tool_permissions(ev)
        return {"allow": ok, "reason": why, "stage": 4}
    return {"allow": True, "reason": "no rule matched", "stage": 2}
