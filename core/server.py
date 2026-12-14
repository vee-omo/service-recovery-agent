"""Generic FastAPI backend and web UI for any app that implements the AppSpec methods."""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.types import Command
from pydantic import BaseModel

from core import autonomy
from core.audit import Store
from core.graph import build_graph, new_run_id
from core.llm import LLM

UI = Path(__file__).parent / "ui" / "index.html"


class RunReq(BaseModel):
    case_id: str
    level: int = 2
    simulate_llm_error: bool = False
    fault: str | None = None


class ApproveReq(BaseModel):
    run_id: str
    decision: str
    approver: str = "Reviewer"
    note: str = ""
    amend: str | None = None


def snapshot(graph, run_id):
    cfg = {"configurable": {"thread_id": run_id}}
    st = graph.get_state(cfg)
    v = dict(st.values)
    paused = bool(st.next)
    if paused:
        v["status"] = "awaiting_approval"
    v["run_id"] = run_id
    return v, paused


def create_app(spec, store, llm=None):
    llm = llm or LLM()
    graph = build_graph(spec, store, llm)
    app = FastAPI(title=spec.name)

    def run_case(case_id, level, simulate=False, g=None, st=None, fault=None):
        g, st = g or graph, st or store
        run_id = new_run_id()
        cfg = {"configurable": {"thread_id": run_id}}
        g.invoke({"run_id": run_id, "case_id": case_id, "requested_level": level,
                      "simulate_llm_error": simulate, "fault": fault or "", "trace": []}, cfg)
        v, paused = snapshot(g, run_id)
        st.save_run(run_id, v)
        return v

    @app.get("/")
    def index():
        return FileResponse(UI)

    @app.get("/api/meta")
    def meta():
        return {"name": spec.name, "tagline": spec.tagline, "board_metric": spec.board_metric,
                "levels": autonomy.LEVELS, "regulated": autonomy.regulated(),
                "provider": llm.provider, "cases": spec.list_cases(), "labels": spec.labels}

    @app.post("/api/run")
    def run(req: RunReq):
        if spec.load_case(req.case_id) is None:
            raise HTTPException(404, "Unknown case")
        return run_case(req.case_id, req.level, req.simulate_llm_error, fault=req.fault)

    @app.post("/api/approve")
    def approve(req: ApproveReq):
        cfg = {"configurable": {"thread_id": req.run_id}}
        st = graph.get_state(cfg)
        if not st.next:
            raise HTTPException(409, "Run is not waiting for approval")
        check = getattr(spec, "amend_ok", None)
        if req.amend and (not check or not check(st.values.get("decision") or {}, req.amend)):
            raise HTTPException(400, "That offer is not on the eligible list for this customer")
        graph.invoke(Command(resume={"decision": req.decision, "approver": req.approver, "note": req.note,
                                     "amend": req.amend}), cfg)
        v, _ = snapshot(graph, req.run_id)
        store.save_run(req.run_id, v)
        return v

    @app.get("/api/audit")
    def audit(run_id: str | None = None):
        return store.audit(run_id)

    @app.get("/api/kpis")
    def kpis():
        return spec.kpis(store)

    @app.post("/api/eval")
    def evaluate():
        rows, passed = [], 0
        for g in spec.golden_cases():
            scratch = Store(":memory:")  # each case gets its own queue, so the real queue and audit are never touched
            eval_graph = build_graph(spec, scratch, llm)
            v = None
            for _ in range(g.get("repeat", 1)):
                v = run_case(g["case_id"], g["level"], g.get("simulate_llm_error", False), eval_graph, scratch,
                             g.get("fault"))
            if g.get("resume") and v["status"] == "awaiting_approval":
                cfg = {"configurable": {"thread_id": v["run_id"]}}
                eval_graph.invoke(Command(resume=g["resume"]), cfg)
                v, _ = snapshot(eval_graph, v["run_id"])
            got = (v.get("decision") or {}).get("label")
            ok = got == g["expect_decision"] and v["status"] == g["expect_status"]
            probe = spec.probe(scratch, v) if hasattr(spec, "probe") else {}
            for k, want in (g.get("expect_probe") or {}).items():
                ok = ok and probe.get(k) == want
            passed += ok
            extra = "; ".join(f"{k}={probe.get(k)}" for k in (g.get("expect_probe") or {}))
            rows.append({"name": g["name"], "case_id": g["case_id"], "level": g["level"],
                         "expect": f'{g["expect_decision"]} / {g["expect_status"]}' + (f' ({", ".join(f"{k}={w}" for k, w in g["expect_probe"].items())})' if g.get("expect_probe") else ""),
                         "got": f'{got} / {v["status"]}' + (f" ({extra})" if extra else ""), "passed": bool(ok)})
        return {"passed": passed, "total": len(rows), "rows": rows}

    extra_routes = getattr(spec, "extra_routes", None)
    if extra_routes:
        extra_routes(app, store, graph, snapshot)

    return app


def data_dir():
    return Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
