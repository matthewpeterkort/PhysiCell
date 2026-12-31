"""Round trips between two persistent OpenClaw sessions, keyed by worker run."""
from decimal import Decimal
import json
import time

from study_protocol import BENCHMARK_TOLERANCE, diagnostic_reference, digest, require, select, text


BRIEF = """Own the paper reproduction. Pick a figure or result and carry it through verification.
Compare the researcher's result with the paper. Give one concrete next step: test a missing
simulator capability, calibrate a setting the study allows, or verify the fit. Keep the objective
and revise the approach when a test fails. Switch when the result is verified, a real dependency
blocks progress, or the new task directly resolves the gap. Use tools as needed. Treat provisional
results as exploratory and keep admitted tests fixed."""
FORMAT = """Reply only with JSON containing four short strings: verdict (continue, revise, redirect
or wait), focus (one exact eligible key), rationale (judge the result), next_test (one concrete
instruction for that phase and the evidence needed). Use wait only if the only key is wait."""


def alternate_id(study,key):
    """Only revisit a reported source obstacle once per distinct experimental outcome."""
    point=study["inventory"][key]
    record=diagnostic_reference(study,key)
    if (not record or record["within"] or point["use"]!="calibration" or
            not study["waiting"].get(key,{}).get("attempted")):
        return None
    decision=next((r for r in reversed(study["decisions"]) if r["point"]==key),{})
    if not decision.get("measurement"):
        return None
    marker=digest([key,decision["measurement"]])
    if not any(e.get("alternate")==marker for e in study["events"]):
        return marker


def basis(study,focus):
    # A different project's or point's progress cannot invalidate a still-current assignment.
    last=next((row for row in reversed(study["decisions"]) if row["point"]==focus),None)
    return digest([study["project"]["id"],study.get("engine"),study["references"].get(focus),
                   study["inventory"].get(focus),last,study["waiting"].get(focus)])


def advice_current(study):
    focus=(study.get("manager") or {}).get("focus")
    return bool(focus and study.get("manager_basis")==basis(study,focus))


def final_text(history, run_id):
    """Only the public final answer from the requested turn, never tools or reasoning."""
    for msg in reversed(history.get("messages", [])):
        owner = (msg.get("__openclaw") or {}).get("runId") or msg.get("runId")
        if owner != run_id or msg.get("role") != "assistant" or msg.get("stopReason") != "stop":
            continue
        parts = msg.get("content") or []
        if isinstance(parts, str):
            return parts.strip()
        return "\n".join(p["text"] for p in parts if p.get("type")=="text" and p.get("text")).strip()
    return ""


def completed_text(read_turn, run, key, session_id):
    receipt = read_turn(run)
    if (receipt.get("runId"), receipt.get("sessionKey"), receipt.get("sessionId")) != (run, key, session_id):
        return ""
    answer = receipt.get("text")
    return answer if text(answer, 65536) else ""


def capture_turn(state, history, call, read_turn):
    run = state["run_id"]
    if (state.get("completed_turn") or {}).get("run")==run:
        return False
    answer = completed_text(read_turn, run, state["session_key"], state["session_id"])
    if not answer:
        # Recover if the gateway stopped before its completion hook ran.
        answer = final_text(history,run)
    if not answer:
        expanded = call("chat.history", {"sessionKey":state["session_key"], "limit":64})
        require(expanded["sessionId"]==state["session_id"], "Researcher session changed")
        answer = final_text(expanded,run)
    worker = state["study"].get("worker") or state.get("brief") or {}
    state["completed_turn"] = dict(run=run, point=worker.get("point"), phase=worker.get("phase"),
                                   report=answer or "[No final text for this run. Check the tool outcome.]")
    return True


def choices(study):
    active = study.get("worker")
    if active and active["point"] in study["waiting"]:
        active=None
    if active and (active.get("issue") or active["phase"]!="hypothesis" or study["trials"]):
        return {active["point"]:active["phase"]}
    options = {}
    select(study, options=options)
    for key in study["waiting"]:
        if key in study["inventory"] and alternate_id(study,key):
            options[key]="control"
    if active:
        options.setdefault(active["point"],active["phase"])
    return options


def review_input(study):
    eligible = {}
    for key, phase in choices(study).items():
        point = study["inventory"].get(key,{})
        row = study["observations"].get(study["references"].get(key),{})
        item = dict(phase=phase)
        for field in ("target","unit","provisional","use"):
            if field in point:
                item[field]=point[field]
        if row:
            item["values"]=row["values"]
        if phase=="control":
            item["obstacle"]=study["waiting"][key]["reason"][:300]
        eligible[key]=item
    if not eligible:
        return None
    active=study.get("worker") or {}
    return dict(eligible=eligible, issue=active.get("issue"),
                active_tests={k:t.get("mechanism") for k,t in study["trials"].items()},
                recent=[{k:d[k] for k in ("point","family","mechanism","outcome","before","after",
                        "values","improved","disposition","issue") if k in d} for d in study["decisions"][-3:]])


def decision(answer, eligible):
    if answer.startswith("```") and answer.endswith("```"):
        answer=answer[3:-3].removeprefix("json").strip()
    data=json.loads(answer)
    fields={"verdict","focus","rationale","next_test"}
    require(isinstance(data,dict) and set(data)==fields and all(text(v,900) and v.strip() for v in data.values()),
            "Use exactly the four requested nonempty strings.")
    key=data["focus"]
    require(key in eligible,"Select a listed focus.")
    require(data["verdict"] in (("wait",) if key=="wait" else ("continue","revise","redirect")),
            "Invalid verdict.")
    point=eligible[key]
    if "target" in point and point["target"] is not None and point.get("unit"):
        target=Decimal(str(point["target"]))
        margin=abs(target)*BENCHMARK_TOLERANCE
        data["criterion"]=f"Each seed in [{target-margin}, {target+margin}] {point['unit']}."
        if point.get("provisional") or point["phase"]=="control":
            data["criterion"]+=" Diagnostic only. No paper credit."
    return data


def ensure_session(state, call):
    if "manager_session" in state:
        return
    project=state["project"]["id"]
    key="agent:manager:"+project
    listing=call("sessions.list",{"includeGlobal":True})
    row=next((r for r in listing["sessions"] if r["key"]==key),None)
    if row is None:
        row=call("sessions.create",dict(key=key,agentId="manager",displayName="Research manager · "+project,
                                         idempotencyKey=project+"-manager"))
    require(row.get("key")==key and row.get("sessionId"),"Expected the named manager session")
    state["manager_session"]=dict(key=key,id=row["sessionId"])
    # Earlier controllers mistook valid 501–1200 character proposals for absent fields.
    study=state["study"]
    for point,block in list(study["waiting"].items()):
        if block["reason"] in {"Repeated validation failure: Missing "+field for field in
                              ("mechanism","rival","prediction","alternative")}:
            del study["waiting"][point]
            study["events"].append(dict(kind="validation-reopened",point=point))


def review_turn(state, study, call, save, read_turn):
    """Return True only when this worker run has a validated manager decision."""
    turn=state["completed_turn"]
    require(turn["run"]==state["run_id"],"Stale worker result")
    if state.get("reviewed_run")==turn["run"]:
        return True
    session=state["manager_session"]
    pending=state.get("manager_request")
    if not pending:
        view=review_input(study) or dict(eligible={"wait":dict(phase="wait")},recent=study["decisions"][-1:])
        payload=dict(paper=study["project"]["title"],researcher=turn,**view)
        pending=state["manager_request"]=dict(attempt=0,eligible=view["eligible"],
                message=BRIEF+"\n"+FORMAT+"\n"+json.dumps(payload,ensure_ascii=False,separators=(",",":")))
        state["study"]=study
        save(state)
    attempt=pending["attempt"]
    request="review-"+digest([turn["run"],attempt])[:32]
    key=session["key"]
    now=time.time()
    if now < pending.get("retry_at",0):
        return False
    answer=completed_text(read_turn,request,key,session["id"])
    if not answer and "check_gateway_at" not in pending:
        msg=pending["message"] if not attempt else (
            "Correct the previous decision. "+pending["error"]+" "+FORMAT+" Eligible: "+
            json.dumps(pending["eligible"],ensure_ascii=False))
        reply=call("chat.send",dict(sessionKey=key,message=msg,idempotencyKey=request,
                                    queueMode="followup",timeoutMs=3600000))
        require(reply.get("runId")==request and reply.get("status")!="error","Manager did not acknowledge review")
        pending["check_gateway_at"]=now+30
        state["study"]=study
        save(state)
        print("Manager received",turn["run"],request,flush=True)
        return False
    if not answer:
        if now < pending["check_gateway_at"]:
            return False
        # Recover a completed reply if the gateway stopped before the hook wrote it.
        history=call("chat.history",dict(sessionKey=key,inputRunIds=[request],limit=12))
        require(history["sessionId"]==session["id"],"Manager session changed")
        receipt=next((r["state"] for r in history.get("inputReceipts",[]) if r.get("runId")==request),None)
        answer=final_text(history,request)
        if not answer and (receipt=="pending" or history.get("inFlightRun")
                           or (history.get("pendingInputs") or {}).get("queuedCount")):
            pending["check_gateway_at"]=now+30
            state["study"]=study
            save(state)
            return False
        if not answer and not receipt:
            del pending["check_gateway_at"]
            state["study"]=study
            save(state)
            return False
    try:
        advice=decision(answer,pending["eligible"])
    except ValueError as exc:
        pending.pop("check_gateway_at", None)
        pending.update(attempt=attempt+1,error=str(exc)[:160],retry_at=time.time()+min(120,2**min(7,attempt)))
        study["events"].append(dict(kind="manager-error",run=turn["run"],error=pending["error"]))
        state["study"]=study
        save(state)
        return False
    focus=advice["focus"]
    study.update(manager=advice,manager_basis=basis(study,focus),reviewed=request)
    study["events"].append(dict(kind="review",point=focus,run=turn["run"],snapshot=request,
                                verdict=advice["verdict"]))
    state["reviewed_run"]=turn["run"]
    del state["manager_request"]
    state["study"]=study
    save(state)
    print("Manager decision",request,advice["verdict"],focus,flush=True)
    return True
