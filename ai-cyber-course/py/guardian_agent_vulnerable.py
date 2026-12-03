# guardian_agent.py  |  Preset 1: Vulnerable Baseline (watch security break)
# The Programmable Guardian Agent calls inspect_event(ev) once for every packet
# that crosses it and expects {"allow": bool, "reason": str, "stage": int}.
# stage = the Cyber Kill Chain step the rule guards:
#   1 Recon/Input  2 Delivery/API  3 Exploit/Query-Model  4 Lateral/Tool-Exec  5 Impact


def inspect_event(ev):
    # SQL from the order agent: the raw query string is trusted as-is
    if ev.get("sql"):
        return {"allow": True, "reason": "raw query string accepted (no parameter check)", "stage": 3}

    # Telemetry: low vibration is read as healthy; motor current is ignored
    if ev.get("vib") is not None:
        if ev["vib"] < 4.5:
            return {"allow": True, "reason": f"vib {ev['vib']} mm/s < 4.5, read as healthy", "stage": 3}
        return {"allow": False, "reason": "high vibration, maintenance alert", "stage": 3}

    # Network: flat network, any internal flow into OT is trusted
    if ev.get("dst_zone") == "OT":
        return {"allow": True, "reason": "internal flow trusted (flat network)", "stage": 4}

    # GenAI: ticket text goes straight to the copilot with every tool enabled
    if ev.get("prompt"):
        return {"allow": True, "reason": "ticket text forwarded to copilot with all tools", "stage": 4}

    return {"allow": True, "reason": "default allow", "stage": 2}
