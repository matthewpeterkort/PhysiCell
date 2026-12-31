"""Structured controller. The host decides which single action, if any, to dispatch."""
from copy import deepcopy
from pathlib import Path
import subprocess
import json
import time

from study_protocol import (
    admit_design, advance, assign, batch_request, bind_sources, build_record, digest, finish_setting,
    finish_settlement, fixed_design, follow_up, freeze, label, park, propose, reject, require, reserve_regression,
    select, summary, text,
    validate_reduction, validate_reply,
)

SCRIPT = "/sandbox/.openclaw/research/study_worker.py"
PYTHON = "/opt/physicell-venv/bin/python"
BATCH = "/sandbox/.openclaw/research/research-batch.py"


def exchange(sandbox, operation, **fields):
    body = json.dumps(dict(operation=operation, **fields), allow_nan=False)
    require(len(body) < 900000, "Split the submission into smaller artifacts")
    reply = sandbox(PYTHON, SCRIPT, *(body[i:i+24000] for i in range(0,len(body),24000)), timeout=120)
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply


def accept(study, response, io):
    tool, args = validate_reply(study,response)
    action = study["worker"]
    key = action["point"]
    if tool=="report_dependency":
        require(all(text(args.get(k)) for k in ("missing","attempted")) and label(args.get("wake_file")),
                "Name the missing evidence, alternate route tried and the new file to wait for")
        wake = args["wake_file"]
        require(wake.endswith((".md",".txt",".csv",".json")), "Use a compact research file")
        existing = io("wake",files=[wake])
        if study.get("job"):
            study.setdefault("suspended",{})[key] = study.pop("job")
        study["trials"].pop(key,None)
        park(study,key,args["missing"],wake)
        study["waiting"][key].update(attempted=args["attempted"], before=existing.get(wake))
    elif tool=="cite_source":
        result = io("inventory",reply=response)
        bind_sources(study,result["points"])
        if action["phase"]=="baseline":
            revised=result["points"]
            original=study["inventory"][key]
            require(revised[key].get("conditions")!=original.get("conditions") or
                    revised[key].get("seed_paths")!=original.get("seed_paths"),
                    "A baseline correction must fix an invalid condition or seed path")
            for point,old in study["inventory"].items():
                if old["role"] in ("paper","derived"):
                    require(all(old[field]==revised[point].get(field) for field in
                                ("target","unit","observable","estimator","seeds","use")),
                            "Preserve targets and comparison rules when repairing YAML bindings")
        freeze(study,result["points"],result["source"],args.get("reason"))
        study["events"][-1]["entry"] = result["entry"]
        study.update(worker=None,focus=None)
    elif tool=="interpret_result":
        require(text(args.get("conclusion")) and text(args.get("limitation")), "State conclusion and limitations")
        exclusion = action["phase"]=="implementation"
        result = io("finding",reply=response,exclusion=exclusion)
        if exclusion:
            trial = study["trials"][key]
            baseline = study["observations"][trial["baseline"]]
            upper = result["bound"]
            point = study["inventory"][key]
            require(result["engine"]==baseline["engine"] and upper.get("observable")==point["observable"]
                    and upper.get("unit")==point["unit"] and text(upper.get("method"))
                    and type(upper.get("maximum")) in (int,float) and 0<=upper["maximum"]<trial["min_effect"],
                    "Need an unchanged baseline and a bound below the predicted minimum in the same units")
            study["exclusions"][trial["id"]] = result["entry"]
            study["trials"].pop(key)
            study["decisions"].append(dict(point=key, family="analysis", test=trial["id"],
                                           outcome="excluded-before-build", improved=False,
                                           evidence=result["entry"], mechanism=trial["mechanism"]))
        study["findings"][key]=dict(entry=result["entry"],conclusion=args["conclusion"],
                                    limitation=args["limitation"])
        study.update(worker=None,focus=None)
        if exclusion:
            follow_up(study,study["decisions"][-1],trial["if_rejected"])
    elif tool=="propose_test":
        require(key in study["references"], "Register and measure a numerical baseline first.")
        test = propose(study,key,args)
        assign(study,"implementation" if test["kind"]=="engine" else "design",key)
    elif tool=="submit_artifact":
        if action["phase"] in ("interpret", "source", "baseline", "hypothesis") and not study.get("job"):
            question = io("design_question", reply=response)
            measurement = question.get("point", key)
            require(label(measurement) and measurement in study["inventory"] and
                    study["inventory"][measurement]["role"] in ("paper", "derived"),
                    "Set point in the design to a numerical benchmark. Use cite_source to register a missing provisional measurement.")
            if measurement in study["references"]:
                test = question.get("test")
                require(isinstance(test, dict) and test.get("kind") in ("analysis", "control", "calibration"),
                        "Supply a test proposal for this comparison. Use propose_test before engine changes.")
                propose(study, measurement, test)
            else:
                require("test" not in question, "Collect a baseline before proposing a comparison")
            key = measurement
        kind = study["trials"].get(key,{}).get("kind","baseline")
        design = io("prepare",reply=response,protocol=study["inventory"][key],
                    kind=kind,base=study.get("checkout",{}).get("base"))
        if kind == "engine":
            require(design["checkout"] == study["checkout"]["candidate"] and
                    design["candidate"] == design["checkout"]["commit"], "Candidate changed during submission")
        if action["phase"]=="diagnose" and study.get("job"):
            job = study["job"]
            previous = job["design"]
            require(previous["engine"]==design["engine"] and previous["settings"]==design["settings"]
                    and [a.get("point") for a in previous["analyzers"]]==[a.get("point") for a in design["analyzers"]],
                    "Preserve all inputs and fix the failed analyzer only")
            index = job["analyzer"]
            require(all(a["digest"]==b["digest"] for n,(a,b) in enumerate(zip(previous["analyzers"],design["analyzers"])) if n!=index)
                    and previous["analyzers"][index]["digest"]!=design["analyzers"][index]["digest"],
                    "Change only the failed analyzer")
            from study_protocol import case_id
            for n in range(job["index"], len(job["ids"])):
                ident = digest([case_id(study,key), digest(design["settings"][n]["inputs"]),
                                design["engine"], [a["digest"] for a in design["analyzers"]]])
                require(ident not in study["observations"], "Corrected reduction already exists")
                job["ids"][n] = ident
            job["design"] = design
            job["phase"] = "submit"
            study["worker"] = None
        else:
            admit_design(study,key,design,action["action"])
    study["events"].append(dict(kind=tool,action=action["action"],point=key,revision=action["revision"],
                                content=digest(response)))


def step_job(study, io, submit, remaining):
    job = study["job"]
    key = job["point"]
    if job["phase"]=="archive":
        record = build_record(study)
        proof = io("snapshot",record=record)
        finish_setting(study,record,proof)
        return "measurement-saved"
    if job["phase"]=="cleanup":
        # A retained run belongs to an earlier attempt. Only the recorded owner may release it.
        if job.get("release") and not job.get("retried"):
            receipt = submit(job["proof"],release=True)
            require(receipt.get("status")=="released", "Cleanup needs review. Keep the archived observations.")
        advance(study)
        return "measurement-scored"
    require(job["phase"] in ("submit","running"), "Invalid batch phase")
    if job["phase"]=="submit" and remaining is not None and remaining <= job["design"]["seconds"]:
        return "draining"
    request = batch_request(job)
    result = submit(request)
    status = result["status"]
    if status=="running":
        job["phase"]="running"
        return "waiting-for-batch"
    fact = result.get("fact") or {}
    if fact:
        require(all(request[k]==fact[k] for k in ("id","benchmark","batch")) and
                fact["status"]==status and fact["path"]==result["path"], "Unrelated receipt")
        study["attempts"][digest(request)] = fact
    if status == "analysis-failed" and fact and not job.get("retried") and not study.get("checkout"):
        job.update(phase="diagnose", retried=True, retry_records=[
            "research/"+row["run"]+"/result.json" for row in fact["runs"]])
        assign(study,"diagnose",key,"Fix the analyzer only. Reuse "+fact["path"])
        return "analysis-repair"
    if status != "completed" or not fact:
        raise ValueError(f"{status}: {str(result.get('detail') or result.get('path') or 'missing receipt')[:280]}")
    reduction = io("outcome",batch=fact)
    validate_reduction(study,fact,reduction)
    return "reduction-verified"


def recover_sources(study, sandbox, now):
    """Fetch only the operator's public paper identifier and title. Keep receipts outside the worker."""
    prior = study.get("access",{})
    if prior.get("receipt") or prior.get("next_retry",0)>now:
        return False
    project = {k:study["project"][k] for k in ("title","source")}
    try:
        code = (Path(__file__).resolve().parents[1] / "research" / "paper_sources.py").read_text()
        result = sandbox("/usr/bin/python3.12","-I","-c",code,"recover",json.dumps(project),timeout=150)
        if "receipt" not in result:
            raise ValueError(result.get("error","missing source response"))
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        result = dict(receipt=None,attempts=[dict(reason=type(exc).__name__)])
    tries = prior.get("tries",0)+1
    result["tries"] = tries
    if not result.get("receipt"):
        result["next_retry"] = now + min(3600,300*2**min(tries-1,4))
    study["access"] = result
    if not prior and study["inventory"]:
        revised = deepcopy(study["inventory"])
        bind_sources(study,revised)
        if revised != study["inventory"]:
            inherited=study["references"].copy()
            freeze(study,revised,project["source"],"Recheck inherited measurements against primary source receipts")
            # Revisit affected points once with the new source and binding repair tools.
            # Keep historical measurements visible without scoring them on the revised protocol.
            study["references"].update(inherited)
    if result.get("receipt"):
        for key in list(study["waiting"]):
            point = study["inventory"].get(key,{})
            if key=="inventory" or point.get("provisional") or point.get("role")=="unavailable":
                del study["waiting"][key]
    study["events"].append(dict(kind="source-check",attempt=tries,available=bool(result.get("receipt"))))
    return True


def manager_alternative(study):
    """Keep a missing source on record while investigating a different explanation."""
    from manager import advice_current, alternate_id
    memo=study.get("manager")
    if not memo or not advice_current(study):
        return None
    key=memo["focus"]
    marker=alternate_id(study,key)
    if not marker:
        return None
    obstacle=study["waiting"].pop(key)
    study.setdefault("source_waits",{})[key]=obstacle
    study["events"].append(dict(kind="manager-alternative",point=key,alternate=marker))
    action=assign(study,"hypothesis",key)
    action["pending_source"]=obstacle
    action["instruction"]+=" Leave the source-dependent claim open."
    return action


def reopen_control(study,io):
    """Reissue a blocked design once when declared controls become available."""
    focus=(study.get("manager") or {}).get("focus")
    for key in sorted(study["waiting"],key=lambda k:k!=focus):
        block=study["waiting"][key]
        point=study["inventory"].get(key,{})
        reason=str(block.get("reason",""))
        if not any(path in reason for path in point.get("conditions",{})):
            continue
        events=[e for e in study["events"] if e.get("point")==key]
        if not events or events[-1]["kind"]!="report_dependency":
            continue
        proposal=next((e for e in reversed(events) if e["kind"]=="propose_test"),None)
        if not proposal or any(key in change["changed"] for change in study["history"][proposal["revision"]-1:]):
            continue
        if any(e.get("reopened")==proposal["action"] for e in events):
            continue
        response=io("reply",action=proposal["action"])
        if digest(response)!=proposal["content"] or response["args"].get("kind") not in ("control","calibration"):
            continue
        try:
            trial=propose(study,key,dict(response["args"],kind="control"))
            trial["original_kind"]=response["args"]["kind"]
        except ValueError:
            continue
        del study["waiting"][key]
        study["events"].append(dict(kind="control-resumed",point=key,reopened=proposal["action"]))
        action=assign(study,"design",key)
        action["resolved_dependency"]=reason
        action["instruction"]="Resume the saved prediction as a diagnostic only. "+action["instruction"]
        return action


def dispatch_next(state, event, row, *, sandbox, save, report, dispatch, backup_time=0, publish=None, gateway=None):
    """Commit a transition. During an owned run only the waiting tool can receive the next step."""
    study = deepcopy(state["study"])
    io = lambda op, **args: exchange(sandbox,op,**args)

    def submit(req, release=False):
        return sandbox(PYTHON,BATCH,*(["--release"] if release else []),json.dumps(req),timeout=90)

    def persist(phase):
        if study.get("manager"):
            from manager import advice_current
            if not advice_current(study):
                study.pop("manager")
        state["study"]=study
        save(state)
        report(phase,event,work=dict(study=summary(study), active=study["worker"],
                                    batch=(study.get("job") or {}).get("phase")))

    def finish_inline(reason):
        waiting = study.pop("inline")
        persist("investigation-complete")
        publish(dict(previous=waiting["action"],done=reason,measurement=last_result(waiting)))

    def last_result(waiting):
        if len(study["decisions"]) > waiting["decisions"]:
            row = study["decisions"][-1]
            return {k:row[k] for k in ("point","outcome","values","after","disposition","limitations") if k in row}

    remaining = backup_time-time.time() if backup_time else None
    if remaining is not None and remaining<=0:
        report("backup-window",event)
        return
    errors=(ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError)
    current = study.get("worker")
    checkout = study.get("checkout")
    inline = study.get("inline")
    if publish is None:
        study.pop("inline",None)
    elif not inline and not (current and current.get("sent") and current.get("investigate")):
        return
    elif inline and inline["run"] != state["run_id"]:
        return
    elif inline and current and current.get("sent") and current.get("previous")==inline["action"]:
        # Replaying the same brief after a crash is safe. No second chat request.
        publish(current)
        del study["inline"]
        persist("investigating")
        return
    if study.get("settlement") and not study.get("job"):
        pending = study["settlement"]
        try:
            require(checkout and checkout.get("candidate"), "Missing candidate checkpoint")
            result = io("settle",base=checkout["base"],candidate=checkout["candidate"],keep=pending["keep"])
            require(result == checkout["candidate" if pending["keep"] else "base"], "Checkout verification failed")
        except errors as exc:
            report("checkout-conflict",event,work=dict(study=summary(study),issue=str(exc)[:300]))
            return
        study["events"].append(dict(kind="retained-engine" if pending["keep"] else "restored-engine",
                                    candidate=checkout["candidate"]["commit"], base=checkout["base"]["commit"]))
        finish_settlement(study)
        persist("engine-retained" if pending["keep"] else "engine-restored")
        return True
    if current and current.get("sent"):
        try:
            response = io("reply",action=current["action"])
            if publish is not None:
                if not response or not response.get("wait"):
                    return
                validate_reply(study,response)
                study["inline"] = dict(action=current["action"],point=current["point"],
                                       run=state["run_id"],decisions=len(study["decisions"]))
            elif not response and current.pop("previous",None):
                # The model ended before consuming the inline brief. Resume the same action once.
                current.pop("sent",None)
                persist("resuming-investigation")
                return True
            require(response,"No study tool response. Use the allowed tool in current-work.json.")
            if checkout:
                checkout["candidate"] = io("checkpoint")
            candidate = deepcopy(study)
            accept(candidate,response,io)
            study = candidate
        except errors as exc:
            reject(study,str(exc))
            if study["worker"] is None:
                study["trials"].pop(current["point"],None)
                if study.get("job"):
                    study.setdefault("suspended",{})[current["point"]] = study.pop("job")
        if checkout and checkout["point"] not in study["trials"]:
            study["settlement"] = dict(keep=False)
        persist("worker-returned")
        return True
    if not current and study.get("job"):
        try:
            phase = step_job(study,io,submit,remaining)
        except errors as exc:
            job=study["job"]
            key=job["point"]
            if job["phase"]=="cleanup":
                # A retention failure must never schedule the completed experiment again.
                study["events"].append(dict(kind="retained", point=key, detail=str(exc)[:250]))
                advance(study)
                persist("measurement-saved-outputs-retained")
                return True
            study.setdefault("suspended",{})[key]=study.pop("job")
            study["events"].append(dict(kind="check-failed",point=key,detail=str(exc)[:320]))
            if checkout:
                study["trials"].pop(key,None)
                pending = study.setdefault("settlement",{})
                pending.update(keep=False,issue=str(exc)[:300])
                if not pending.get("measurement"):
                    trial = job["trial"]
                    study["decisions"].append(dict(point=key,family="engine",test=trial["id"],
                                                   outcome="check-failed",improved=False,
                                                   mechanism=trial["mechanism"],issue=str(exc)[:300],
                                                   candidate=checkout["candidate"]["commit"]))
                    study["findings"][key] = dict(issue=str(exc)[:300],candidate=checkout["candidate"]["commit"])
                    follow_up(study,study["decisions"][-1],trial["if_unclear"])
                persist("engine-check-failed")
                return True
            failure = digest([key, job["ids"][job["index"]],str(exc)[:100]])
            if failure in study.setdefault("failed_checks", []):
                park(study, key, str(exc)[:300], "correction-"+failure[:16]+".json")
                study["trials"].pop(key,None)
            else:
                study["failed_checks"].append(failure)
                assign(study,"diagnose",key,str(exc))
            phase="diagnosing"
        if phase=="draining":
            report(phase,event)
        else:
            persist(phase)
        return phase not in ("draining","waiting-for-batch")
    if publish is not None and inline:
        if current is None and (study.get("pending_regression") or select(study)[1]!=inline["point"]):
            finish_inline("The controller will schedule the next question.")
            return
    if (publish is None and current is None and study["project"].get("controller")=="structured"
            and not study.get("pending_regression") and (remaining is None or remaining>180)
            and recover_sources(study,sandbox,time.time())):
        persist("source-retrieved" if study["access"]["receipt"] else "source-retry-scheduled")
    if current is None and study.get("pending_regression"):
        current = reserve_regression(study,*study.pop("pending_regression"))
    if current is None and publish is None and study["waiting"]:
        current = reopen_control(study,io)
    if current is None:
        waiting = study["waiting"]
        files = [d["wake"] for d in waiting.values() if label(d["wake"])]
        if files:
            revisions=io("wake", files=files)
            for key, row_ in list(waiting.items()):
                if row_["wake"] in revisions and revisions[row_["wake"]]!=row_.get("before"):
                    del waiting[key]
                    study["events"].append(dict(kind="wake", point=key))
    if gateway is not None and publish is not None and inline and len(study["decisions"])>inline["decisions"]:
        finish_inline("Report the result and remaining uncertainty to the manager. End this turn.")
        return
    if gateway is not None and publish is None:
        from manager import review_turn
        if remaining is not None and remaining<60:
            report("draining",event)
            return
        if not review_turn(state,study,gateway,save):
            report("manager-review",event,work=dict(study=summary(study),session=state["manager_session"]["key"]))
            return
        focus=study["manager"]["focus"] if study.get("manager") else None
        if (current and current["phase"]=="hypothesis" and not current.get("issue")
                and not study["trials"] and focus and focus!=current["point"]):
            if current.get("follow_up"):
                for i in reversed(range(len(study["decisions"]))):
                    if study["decisions"][i].get("routed")==current["action"]:
                        study.setdefault("deferred",{})[current["point"]]=i
                        break
            study["worker"]=current=None
    # A finished comparison is a decision boundary, even inside a long-running chat.
    # Never interrupt an admitted trial, validation repair, or a pending regression.
    if (not study["trials"] and not study.get("pending_regression") and
            (not current or current["phase"]=="hypothesis" and not current.get("issue"))):
        alternate=manager_alternative(study)
        if alternate:
            if current and current.get("follow_up") and current["point"]!=alternate["point"]:
                previous=next((i for i,d in reversed(list(enumerate(study["decisions"])))
                               if d.get("routed")==current["action"]),None)
                if previous is not None:
                    study.setdefault("deferred",{})[current["point"]]=previous
            current=alternate
    if current is None:
        waiting=study["waiting"]
        phase,key=select(study)
        if phase=="waiting" or key in waiting:
            if publish is not None:
                finish_inline("No more work on this question.")
                return
            report("waiting-for-evidence" if waiting else "awaiting-operator",event,
                   work=dict(study=summary(study)))
            return
        if phase == "hypothesis" and study.get("engine"):
            ref = study["references"][key]
            before = study["observations"][ref]
            if before["engine"] != study["engine"]:
                try:
                    design = fixed_design(before,study["engine"])
                    admit_design(study,key,design,digest(["refresh",ref,study["engine"]]))
                    study["job"]["refresh"] = True
                    persist("refreshing-baseline")
                except ValueError as exc:
                    park(study,key,str(exc),"correction-"+ref[:16]+".json")
                    persist("baseline-needs-review")
                return
        deferred = study.get("deferred",{}).pop(key,None)
        if phase=="hypothesis" and deferred is not None:
            decision = study["decisions"][deferred]
            follow_up(study,decision,decision["next_action"])
            current = study["worker"]
        else:
            current=assign(study,phase,key)
    # Do not mutate the active assignment until the same chat can accept it.
    if remaining is not None and remaining<60:
        report("draining",event)
        return
    if current["phase"] == "implementation" and checkout is None:
        base = io("checkpoint")
        if base["engine"] != current["baseline"]["engine"]:
            report("checkout-conflict",event,work=dict(study=summary(study),issue="Baseline engine changed before implementation"))
            return
        study["checkout"] = dict(point=current["point"],base=base)
    manager=study.get("manager") or {}
    if manager.get("focus")==current["point"]:
        current["manager"]=manager
        if current["phase"]=="hypothesis" and not current.get("issue") and not current.get("pending_source"):
            from study_protocol import direction_for
            current["instruction"]=direction_for(study,current)
        study["events"].append(dict(kind="manager-advice",point=current["point"],
                                    action=current["action"],snapshot=study.get("reviewed")))
    current.update(sent=True,investigate=True)
    if publish is not None:
        current["previous"]=inline["action"]
        measurement=last_result(inline)
        if measurement:
            current["measurement"]=measurement
        persist("publishing-investigation")
        publish(current)
        del study["inline"]
        study["events"].append(dict(kind="inline",action=current["action"],previous=inline["action"],
                                    point=current["point"],phase=current["phase"],run=inline["run"]))
        persist("investigating")
        return
    state["study"]=study
    report("dispatching-study",event,work=dict(study=summary(study),active=current))
    message = current["instruction"]
    if current["phase"]!="hypothesis":
        message = current["point"]+" · "+message
    if current.get("manager",{}).get("verdict"):
        memo=current["manager"]
        message="Manager · "+memo["verdict"]+" · "+current["point"]+" — "+memo["next_test"]
        if current["phase"]!="hypothesis" or current.get("issue"):
            message+=" "+current["instruction"]
    if not study.get("investigation_guide_sent"):
        if study.get("resume"):
            message += " Continuing from "+str(study["resume"]["records"])+" archived measurements. Review prior and saved designs before testing."
        message += " Read /sandbox/.openclaw/research/study-guide.md. Continue through tool results in this turn."
        study["investigation_guide_sent"]=True
    message += " See research/current-work.json."
    dispatch(state,event,message)
