"""Generic LangGraph state graph. An app supplies the tools, the policy and the facts.

intake -> gather -> sufficiency -> analyse -> decide -> narrate -> gates -> route
route -> approval (human checkpoint) -> act -> finalize
"""
import operator
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from core import autonomy
from core.gates import defensibility_gate, factuality_gate, refusal_gate


class State(TypedDict, total=False):
    run_id: str
    case_id: str
    requested_level: int
    level: int
    level_note: str
    simulate_llm_error: bool
    fault: str
    case: dict
    evidence: list
    analysis: dict
    decision: dict
    facts: dict
    rationale: str
    rationale_source: str
    gates: list
    mode: str
    approval: dict
    action: dict
    status: str
    trace: Annotated[list, operator.add]


def build_graph(spec, store, llm):
    def log(s, event, payload=None):
        store.log(s["run_id"], event, payload)

    def intake(s):
        level, note = autonomy.effective_level(int(s.get("requested_level", 2)))
        case = spec.load_case(s["case_id"])
        log(s, "run_started", {"case": s["case_id"], "requested_level": s.get("requested_level"), "level": level})
        return {"case": case, "level": level, "level_note": note, "gates": [], "action": None,
                "approval": {"required": False}, "trace": [f"Run started for {s['case_id']} at level {level}."]}

    def gather(s):
        evidence = spec.gather(s["case"])
        for e in evidence:
            log(s, "tool_read", {"system": e["system"], "found": e["found"]})
        return {"evidence": evidence, "trace": [f"Read {len(evidence)} systems, read-only."]}

    def sufficiency(s):
        gate = refusal_gate(spec.missing(s["evidence"]))
        log(s, "gate", gate)
        return {"gates": s["gates"] + [gate], "trace": [gate["detail"]]}

    def after_sufficiency(s):
        return "analyse" if s["gates"][-1]["passed"] else "refer"

    def refer(s):
        return {"mode": "refer_to_person", "decision": {"label": "REFER TO PERSON", "reasons": ["Evidence is thin."]},
                "rationale": "The evidence the policy needs is missing, so the agent made no recommendation and routed the case to a person.",
                "rationale_source": "policy", "trace": ["Refused to decide on thin evidence."]}

    def analyse(s):
        a = spec.analyse(s["case"], s["evidence"])
        log(s, "analysis", a)
        return {"analysis": a, "trace": ["Analysis complete."]}

    def decide(s):
        d = spec.decide(s["case"], s["analysis"], s["evidence"])
        log(s, "decision", {"label": d["label"], "within_policy": d["within_policy"]})
        return {"decision": d, "trace": [f"Decision: {d.get('label_text') or d['label']}."]}

    def narrate(s):
        facts = spec.facts(s["case"], s["analysis"], s["decision"])
        template = spec.template(facts, s["decision"])
        text, source = llm.narrate(spec.instruction, facts, template, s.get("simulate_llm_error", False))
        forbid = spec.forbidden_terms(facts) if hasattr(spec, 'forbidden_terms') else ()
        gate = factuality_gate(text, facts, forbid)
        trace = []
        if not gate["passed"]:
            log(s, "gate_failed_first_pass", gate)
            trace.append("Factuality gate rejected the first draft. Regenerated from the template.")
            text, source = template, source + "; replaced by template"
            gate2 = factuality_gate(text, facts, forbid)
            gate2["detail"] = "Passed after fallback. First draft failed: " + gate["detail"]
            gate = gate2
        log(s, "gate", gate)
        return {"facts": facts, "rationale": text, "rationale_source": source,
                "gates": s["gates"] + [gate], "trace": trace + ["Rationale written and checked."]}

    def gates(s):
        ok, d_ok, d_fail = spec.defensibility(s["case"], s["analysis"], s["evidence"], s["decision"])
        gate = defensibility_gate(ok, d_ok, d_fail)
        log(s, "gate", gate)
        all_ok = all(g["passed"] for g in s["gates"] + [gate])
        mode = autonomy.action_mode(s["level"], s["decision"]["within_policy"], all_ok)
        noop = getattr(spec, "noop", None)
        if mode in ("execute", "queue_for_approval") and noop and noop(s["decision"]):
            mode = "no_action"  # nothing to approve or write
        approval = {"required": False}
        if mode == "queue_for_approval":
            reason = ("Level 3 needs approval for every action." if s["level"] == 3 else
                      s["decision"].get("policy_note") or "Outside policy limits for autonomous action.")
            approval = {"required": True, "state": "pending", "reason": reason}
        return {"gates": s["gates"] + [gate], "mode": mode, "approval": approval,
                "trace": [f"Mode: {mode}."]}

    def route(s):
        m = s["mode"]
        return "approval" if m == "queue_for_approval" else "act" if m == "execute" else "finalize"

    def approval(s):
        resp = interrupt({"run_id": s["run_id"], "reason": s["approval"].get("reason")})
        ap = dict(s["approval"])
        ap.update({"state": "approved" if resp.get("decision") == "approve" else "rejected",
                   "approver": resp.get("approver", "reviewer"), "note": resp.get("note", ""),
                   "amend": resp.get("amend") or None})
        log(s, "human_decision", ap)
        return {"approval": ap, "trace": [f"Person {ap['state']} the action."]}

    def after_approval(s):
        return "act" if s["approval"]["state"] == "approved" else "finalize"

    def act(s):
        by = s["approval"].get("approver") if s["approval"].get("required") else "agent (within policy)"
        action = spec.act(store, s["run_id"], s["case"], s["decision"], s["analysis"], by,
                          s["approval"], s.get("fault"))
        if action.get("failed"):
            log(s, "action_failed", action)
            return {"action": action, "trace": ["Action failed after retries. Nothing written. Escalated to a person."]}
        log(s, "action_written", action)
        note = "Duplicate suppressed, existing case returned." if action.get("duplicate") else "Action written to the work queue."
        return {"action": action, "trace": [note]}

    def finalize(s):
        if s["mode"] == "refer_to_person":
            status = "refused" if s["gates"][0]["passed"] is False else "referred"
        elif s["mode"] == "no_action":
            status = "no_action"
        elif s["mode"] == "inform":
            status = "informed"
        elif s["mode"] == "recommend":
            status = "recommended"
        elif s["approval"].get("required") and s["approval"]["state"] == "rejected":
            status = "rejected"
        elif s["approval"].get("required"):
            status = "executed_after_approval"
        else:
            status = "executed"
        if status in ("executed", "executed_after_approval") and (s.get("action") or {}).get("failed"):
            status = "action_failed"
        log(s, "run_finished", {"status": status})
        return {"status": status}

    g = StateGraph(State)
    for name, fn in [("intake", intake), ("gather", gather), ("sufficiency", sufficiency), ("refer", refer),
                     ("analyse", analyse), ("decide", decide), ("narrate", narrate), ("gates", gates),
                     ("approval", approval), ("act", act), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "gather")
    g.add_edge("gather", "sufficiency")
    g.add_conditional_edges("sufficiency", after_sufficiency, {"analyse": "analyse", "refer": "refer"})
    g.add_edge("refer", "finalize")
    g.add_edge("analyse", "decide")
    g.add_edge("decide", "narrate")
    g.add_edge("narrate", "gates")
    g.add_conditional_edges("gates", route, {"approval": "approval", "act": "act", "finalize": "finalize"})
    g.add_conditional_edges("approval", after_approval, {"act": "act", "finalize": "finalize"})
    g.add_edge("act", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=MemorySaver())


def new_run_id():
    return uuid.uuid4().hex[:10]
