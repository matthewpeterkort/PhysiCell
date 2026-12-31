"""Host-owned research protocol. No shell, gateway, filesystem or model calls."""
from decimal import Decimal
from graphlib import TopologicalSorter
import hashlib
import itertools
import json
import math
import re

from benchmark_scoring import BENCHMARK_TOLERANCE


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def text(value, limit=1200):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit


def number(value):
    return type(value) in (float, int) and abs(value) < 1e100 and math.isfinite(value)


def label(key):
    return isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", key)


def case_id(study, key):
    points = study["inventory"]
    pending = [key]
    dependencies = {}
    while pending:
        selected = pending.pop()
        if selected not in dependencies:
            dependencies[selected] = points[selected]
            pending.extend(points[selected].get("depends_on", []))
    return digest([key, dependencies])


def new_study(project):
    return dict(project=project, revision=0, inventory={}, references={}, history=[], attempts={},
                observations={}, findings={}, exclusions={}, waiting={}, decisions=[], credits={},
                trials={}, repairs={}, events=[], worker=None, job=None, focus=None, sequence=0)


def validate_point(key, point):
    require(label(key) and key!="inventory" and isinstance(point, dict), "Expected a stable point ID and object")
    for field in ("claim", "locator", "observable", "unit", "estimator", "method", "uncertainty"):
        require(text(point.get(field)), f"{key} needs {field}")
    role = point.get("role")
    require(role in ("paper", "derived", "qualitative", "method", "diagnostic", "unavailable"),
            f"{key} needs an evidence role")
    require(label(point["claim"]), "Use a stable claim ID")
    if role == "derived":
        require(text(point.get("derivation")), "Supply the derivation")
    if role == "qualitative":
        require(text(point.get("supports")) and text(point.get("falsifies")), "Specify both qualitative predicates")
    if role in ("method", "unavailable", "qualitative", "diagnostic"):
        return
    require(number(point.get("target")), f"{key} needs a finite numerical target")
    require(point.get("origin") in ("publication","dataset"), "A simulation or fit cannot be a paper target")
    require(point.get("use") in ("calibration", "validation"), "Declare calibration or validation")
    require(type(point.get("provisional")) is bool, "Declare uncertainty explicitly")
    conditions = point.get("conditions")
    require(isinstance(conditions, dict) and conditions and all(text(k, 200) and
            (text(v, 200) or number(v) or type(v) is bool) for k, v in conditions.items()),
            "Bind each physical condition to a YAML key path")
    seeds = point.get("seeds")
    require(isinstance(seeds, list) and 1 <= len(seeds) <= 8 and all(type(n) is int and n >= 0 for n in seeds)
            and len(seeds) == len(set(seeds)), "Require 1-8 distinct seeds")
    require(isinstance(point.get("seed_paths"), list) and point["seed_paths"] and
            all(text(p, 200) for p in point["seed_paths"]) and not set(conditions).intersection(point["seed_paths"]),
            "Bind separate seed paths")


def bind_sources(study, points):
    """A worker cannot promote its own notes, metadata or unconfirmed OCR to primary evidence."""
    receipt = study.get("access",{}).get("receipt") or {}
    for point in points.values():
        if point.get("role") not in ("paper","derived"):
            continue
        page = receipt.get("pages",{}).get(point.get("document")) or {}
        if (receipt.get("source")==study["project"]["source"] and page.get("method") in ("xml","pdf")
                and page.get("sha256") and page["sha256"]==point.get("document_hash")
                and point.get("origin")=="publication"):
            point["evidence"] = dict(document=receipt["sha256"],page=page["number"],method=page["method"])
        else:
            point["provisional"] = True
            point["evidence"] = {"method":"ocr" if page.get("method")=="ocr" else "unverified"}


def freeze(study, points, source, reason=None):
    """Preserve the denominator. Each point binds its own source content and extraction."""
    require(isinstance(points, dict) and 0 < len(points) <= 512, "Expected a nonempty inventory")
    old = study["inventory"]
    require(not old.keys() - points.keys(), "A revision cannot drop a point")
    require(source == study["project"]["source"], "Wrong paper")
    for key, row in points.items():
        validate_point(key, row)
        require(text(row.get("source_hash"), 64) and re.fullmatch("[0-9a-f]{64}", row["source_hash"]),
                "Bind each point to a source artifact")
        if key in old:
            require(row["claim"] == old[key]["claim"], "Keep the original claim ID")
            if old[key]["role"] in ("paper", "derived"):
                if old[key]["target"] != row.get("target"):
                    require(old[key]["source_hash"] != row["source_hash"], "Changed target requires new source evidence")
                require(row["role"] in ("paper", "derived") and row["use"] == old[key]["use"]
                        and set(row["seeds"]) >= set(old[key]["seeds"]), "Do not drop required replicates or roles")
    graph = {}
    for key, row in points.items():
        deps = row.get("depends_on", [])
        require(isinstance(deps,list) and all(label(d) and d in points for d in deps), "Unknown source dependency")
        graph[key] = deps
    changed = {key for key, row in points.items() if row != old.get(key)}
    for key in TopologicalSorter(graph).static_order():
        if set(graph[key]) & changed:
            changed.add(key)
    require(changed, "Inventory is unchanged")
    if old:
        require(text(reason), "A source revision needs a reason")
        study["history"].append(dict(inventory=old, reason=reason, changed=sorted(changed)))
    for key in changed:
        study["references"].pop(key, None)
        claim = points[key]["claim"]
        if claim in study["credits"]:
            study["credits"][claim]["invalidated"] = study["revision"]+1
        study["trials"].pop(key,None)
        study.get("deferred",{}).pop(key,None)
        study["waiting"].pop(key, None)
        study.get("source_waits",{}).pop(key,None)
        study["findings"].pop(key, None)
    study.update(inventory=points, revision=study["revision"]+1)
    study["events"].append(dict(kind="inventory", changed=sorted(changed), revision=study["revision"]))


def assessment(study, key):
    point = study["inventory"][key]
    if point["role"] not in ("paper", "derived"):
        return "documented" if study["findings"].get(key) else point["role"]
    ref = study["references"].get(key)
    if not ref:
        return "unmeasured"
    record = study["observations"][ref]
    if record["point_hash"] != case_id(study, key):
        return "provisional" if point["provisional"] else "stale"
    if record["limitations"] or point["provisional"] or any(assessment(study,k) not in
            ("matched", "calibrated", "documented") for k in point.get("depends_on", [])):
        return "provisional"
    if point["use"] == "calibration":
        return "calibrated" if record["within"] else "open"
    return "matched" if record["within"] else "open"


def summary(study):
    states = {k: assessment(study, k) for k in study["inventory"]}
    claims = {}
    for k, row in study["inventory"].items():
        if row["role"] != "diagnostic":
            claims.setdefault(row["claim"], []).append(k)
    closed = [c for c, keys in claims.items() if all(states[k] == "matched" for k in keys)]
    builds = {(study["observations"][study["references"][k]]["engine"],
               study["observations"][study["references"][k]]["binary"])
              for k,v in states.items() if v=="matched"}
    exposed = sorted({event["point"] for event in study["events"] if event["kind"]=="validation-exposed"})
    return dict(revision=study["revision"], states=states, closed=closed, registered=len(claims),
                joint_numeric_match=bool(claims) and len(closed)==len(claims) and len(builds)==1,
                previously_exposed=exposed, compatible_builds=len(builds)<=1,
                source_access=access_summary(study),manager=study.get("manager"),resume=study.get("resume"),
                pending_sources=sorted(study.get("source_waits",{})),
                in_turn_steps=sum(e["kind"]=="inline" for e in study["events"]),
                manager_reviews=sum(e["kind"]=="review" for e in study["events"]),
                manager_handoffs=sum(e["kind"]=="manager-advice" for e in study["events"]),
                measurements=len(study["observations"]), archived_decisions=len(study["decisions"]),
                exclusions=len(study["exclusions"]), waiting=study["waiting"], focus=study["focus"],
                verified_reductions=len(study["attempts"]),
                improved_points=sum(int(r["improved"]) for r in study["decisions"]),
                engine_tests=sum(r["family"]=="engine" for r in study["decisions"]),
                regression_credits=study["credits"],
                repairs=sum(study["repairs"].values()), operator_acceptance_required=True)


def access_summary(study):
    access = study.get("access",{})
    receipt = access.get("receipt") or {}
    return dict(document=receipt.get("sha256"),pages=len(receipt.get("pages",{})),
                provisional=sum(p.get("provisional") is True for p in study["inventory"].values()),
                providers=access.get("providers",{}),next_retry=access.get("next_retry"),
                attempts=access.get("attempts",[]))


SOURCE_LIMIT = "Unverified source or mapping. No paper credit."


def diagnostic_reference(study, key):
    """An unverified calibration target can guide a paired test, never certify a match."""
    point=study["inventory"][key]
    record=study["observations"].get(study["references"].get(key))
    if (record and point.get("provisional") and point.get("use")=="calibration"
            and record["point_hash"]==case_id(study,key) and record["limitations"]==[SOURCE_LIMIT]):
        return record
    return None


def select(study, *, options=None):
    """Never ask a worker to schedule itself."""
    if not study["inventory"]:
        return ("waiting", None) if "inventory" in study["waiting"] else ("intake", "inventory")
    candidates = []
    for key, row in study["inventory"].items():
        state = assessment(study, key)
        if state in ("matched", "documented", "calibrated") or key in study["waiting"]:
            continue
        diagnostic = diagnostic_reference(study,key) if state=="provisional" else None
        if diagnostic and not study.get("access",{}).get("receipt"):
            if diagnostic["within"]:
                continue
            phase = "hypothesis"
        elif (state=="provisional" and key in study["findings"] and
                row.get("evidence",{}).get("method")=="unverified" and
                not study.get("access",{}).get("receipt")):
            continue
        elif (state=="unmeasured" and row.get("provisional") and
                row.get("evidence",{}).get("method")=="unverified" and
                not study.get("access",{}).get("receipt")):
            phase = "baseline"
        elif state in ("unavailable", "provisional", "stale") or row.get("provisional"):
            phase = "source"
        elif state in ("method", "qualitative", "diagnostic"):
            phase = "interpret"
        elif state == "unmeasured":
            phase = "baseline"
        else:
            phase = "hypothesis"
        if any(assessment(study, dep) not in ("matched","calibrated","documented")
               for dep in row.get("depends_on", [])):
            continue
        # The same absolute error can mean very different things across units.
        gap = Decimal(0)
        if phase == "hypothesis":
            scale = abs(Decimal(str(row["target"])))
            error = Decimal(study["observations"][study["references"][key]]["error"])
            gap = error / scale if scale else Decimal("Infinity")
        peers = sum(key in v.get("depends_on", []) for v in study["inventory"].values())
        visits = sum(r["point"] == key for r in study["decisions"])
        priority = {"hypothesis":0, "source":1, "baseline":2, "interpret":3}[phase]
        if options is not None:
            options[key]=phase
        preferred=(study.get("manager") or {}).get("focus")==key
        candidates.append((not preferred, priority, bool(diagnostic), -gap, -peers, visits, key, phase))
    if not candidates:
        return "waiting", None
    *_, key, phase = min(candidates)
    return phase, key


PROMPTS = {
    "intake": "Inventory the paper with source locations, conditions and estimators. Submit cite_source.",
    "source": "Resolve the cited condition or source conflict. Submit a corrected inventory or report_dependency.",
    "baseline": "Prepare one baseline model and a fixture-tested analyzer. Use submit_artifact.",
    "design": "Prepare the prespecified comparison. Reuse the locked inputs. Use submit_artifact.",
    "hypothesis": "Investigate the discrepancy. Compare plausible causes, then use propose_test to test the strongest explanation.",
    "implementation": "Implement the scoped candidate and its test in the candidate checkout. Submit submit_artifact.",
    "interpret": "Investigate the evidence. If a measurement is missing, submit a design on a numerical point that answers this question. Otherwise report what the evidence establishes.",
    "diagnose": "Resolve the specific failed check. Preserve valid inputs and reuse completed runs.",
}
TOOLS = {"intake":"cite_source", "source":"cite_source", "baseline":"submit_artifact",
    "hypothesis":"propose_test", "design":"submit_artifact", "implementation":"submit_artifact", "interpret":"interpret_result",
         "diagnose":"submit_artifact"}


def compatible_baselines(study,key):
    point=study["inventory"][key]
    return [other for other,row in study["inventory"].items()
            if other!=key and other not in study["waiting"] and other not in study["trials"]
            and assessment(study,other)=="unmeasured"
            and all(row.get(f)==point.get(f) for f in ("seeds","conditions","seed_paths","use","provisional"))
            and all(assessment(study,d) in ("calibrated","matched","documented") for d in row.get("depends_on",[]))]


def control_conditions(point,kind,changes):
    original=point["conditions"]
    require(isinstance(changes,dict) and (not changes or kind=="control"),
            "Only a diagnostic control can vary registered conditions")
    for path,new in changes.items():
        require(path in original and path not in point["seed_paths"] and new!=original[path]
                and ((number(new) and number(original[path])) or
                     (text(new,200) and isinstance(original[path],str)) or
                     type(new) is type(original[path]) is bool),
                "Control changes must name an existing condition and a different value of the same type")
    return {**original,**changes}


def direction_for(study,action):
    """Turn measured error and the preceding decision into a short, specific question."""
    key=action["point"]
    p=action.get("protocol",{})
    phase=action["phase"]
    if action.get("issue"):
        return "Repair "+key+" using the failed check in current-work.json. "+action["issue"][:180]
    if phase=="hypothesis":
        ref=action["baseline"]
        low,high=min(ref["values"]),max(ref["values"])
        target=p["target"]
        status="provisional " if p.get("provisional") else ""
        evidence=f"{key} measured {low:.5g}–{high:.5g} {p['unit']} against {status}{target:g}."
        latest=action["prior"][-1] if action["prior"] else {}
        if latest.get("test"):
            evidence+=f" Last {latest['family']} was {latest['outcome']}."
            if latest.get("before") is not None and latest.get("after") is not None:
                before,after=float(latest["before"]),float(latest["after"])
                evidence+=f" Worst error went from {before:.4g} to {after:.4g}."
        manager=study.get("manager") or {}
        if manager.get("focus")==key:
            action["manager"]=manager
            return evidence+" "+manager["next_test"]
        if latest.get("outcome")=="supported" and float(latest["after"])>float(latest["before"]):
            return evidence+" The response moved as predicted but missed the target by more. Test for overshoot or a confound."
        if latest.get("outcome") in ("rejected","excluded-before-build"):
            return evidence+" Test a different explanation for the residual. See the rejected mechanism in prior."
        if latest.get("outcome")=="inconclusive":
            return evidence+" Separate noise from the predicted effect using a paired control."
        if low<=target<=high:
            return evidence+" Explain seed variability before changing the mean."
        return evidence+(" Test what drives the excess." if low>target else " Test what suppresses the response.")
    if phase in ("design","implementation") and action.get("test"):
        trial=action["test"]
        if trial["kind"]=="control":
            return ("Test the proposed control on the same seeds. List any changed fixed conditions in "
                    "control_overrides in the design JSON. Keep the inventory unchanged.")
        if trial.get("prediction"):
            return f"Test the predicted {trial['direction']} of at least {trial['min_effect']} {p['unit']}. "+action["instruction"]
    return action["instruction"]


def assign(study, phase, key, issue=None):
    study["sequence"] += 1
    study["focus"] = key
    identity=[study["project"]["id"],study["revision"],study["sequence"],phase,key]
    if study.get("resume"):
        identity.append(study["resume"]["commit"])
    token=digest(identity)[:24]
    action = dict(action=token, revision=study["revision"], point=key, phase=phase,
                  allowed=[TOOLS[phase], "report_dependency"], instruction=PROMPTS[phase])
    if issue:
        action["issue"] = issue[:400]
    action["paper"] = study["project"]["source"]
    if phase=="baseline" and key not in study["references"]:
        action["allowed"].append("cite_source")
        peers=compatible_baselines(study,key)
        if peers:
            action["compatible_baselines"]=peers
        if study["inventory"][key].get("provisional"):
            action["instruction"] = "Run a diagnostic baseline with submit_artifact. Keep indirect values provisional."
        action["instruction"] += " If YAML paths are invalid, fix the inventory with cite_source before running."
        if peers:
            action["instruction"] += " Measure compatible baselines on the same runs using additional analyzers."
    if phase in ("source","intake") and study.get("access"):
        action["source_access"] = access_summary(study)
        receipt = study["access"].get("receipt")
        if receipt:
            action["source_access"]["manifest"] = "research/source-"+receipt["sha256"][:20]+".json"
            action["instruction"] += " Read the source manifest and cite its page files."
        else:
            action["instruction"] += " Keep indirect values provisional. Use diagnostic runs when useful."
    if key in study["inventory"]:
        action["protocol"] = study["inventory"][key]
        if phase in ("interpret", "source", "baseline", "hypothesis"):
            action["allowed"] = list(dict.fromkeys([TOOLS[phase], *TOOLS.values(), "report_dependency"]))
            action["instruction"] += " To measure another numerical point, set point in the design JSON. Include test for a comparison with an existing baseline."
        if phase in ("source","interpret") and diagnostic_reference(study,key) and not diagnostic_reference(study,key)["within"]:
            action["instruction"] += " If the source is unavailable, use propose_test for a distinct diagnostic test."
        if phase=="source" and key not in study["references"] and action["protocol"]["role"] in ("paper","derived"):
            action["diagnostic"] = "An unmapped baseline may establish a provisional finding only. Explain its limits."
        if phase=="implementation":
            action["allowed"].append("interpret_result")
            action["exclusion"] = "Before editing, cite a numerical upper bound below min_effect to exclude this mechanism."
        action["input_evidence"] = {
            dep:study["references"].get(dep) or study["findings"].get(dep)
            for dep in action["protocol"].get("depends_on", [])}
        ref = study["references"].get(key)
        if ref:
            action["baseline"] = study["observations"][ref]
        action["prior"] = [r for r in study["decisions"] if r["point"] == key][-3:]
        if key in study["trials"]:
            action["test"] = study["trials"][key]
    action["instruction"]=direction_for(study,action)
    study["worker"] = action
    return action


def reject(study, issue):
    action = study["worker"]
    key, phase = action["point"], action["phase"]
    ident = digest([key, phase, study["revision"], study["references"].get(key),
                    study["trials"].get(key,{}).get("id"), issue[:200]])
    count = study["repairs"].get(ident, 0)
    study["worker"] = None
    if count == 0:
        study["repairs"][ident] = 1
        retry = assign(study, phase, key, issue)
        for field in ("follow_up", "result", "verdict"):
            if field in action:
                retry[field] = action[field]
        return retry
    park(study, key, "Repeated validation failure: " + issue[:300], "correction-"+ident[:16]+".json")


def park(study, key, reason, wake):
    study["waiting"][key] = dict(reason=reason, wake=wake)
    study.update(worker=None, focus=None)


def validate_reply(study, response):
    active = study["worker"]
    require(isinstance(response, dict) and active is not None and response.get("action")==active["action"]
            and response.get("revision")==active["revision"], "Stale action or revision")
    require(response.get("tool") in active["allowed"] and isinstance(response.get("args"),dict),
            "Use an allowed tool for this step")
    return response["tool"], response["args"]


BRANCHES = {"supported":"if_supported", "rejected":"if_rejected", "inconclusive":"if_unclear"}
FOLLOW_UP = {"propose_test":"hypothesis", "cite_source":"source", "interpret_result":"interpret"}


def follow_up(study, decision, branch):
    """Bind one next assignment to the actual observation, never evaluate worker text."""
    decision["next_action"] = branch
    key = decision["point"]
    if assessment(study, key) in ("matched", "calibrated") or (diagnostic_reference(study,key) or {}).get("within"):
        decision["routed"] = "closed"
        return
    # Only in-flight studies created before structured branches have plain text here.
    if isinstance(branch, str):
        branch = dict(tool="interpret_result", instruction=branch)
    if branch["tool"] == "propose_test" and select(study)[1] != key:
        decision["routed"] = "deferred"
        study.setdefault("deferred",{})[key] = study["decisions"].index(decision)
        return
    action = assign(study, FOLLOW_UP[branch["tool"]], key)
    action["follow_up"] = branch
    action["result"] = study["observations"].get(decision.get("measurement")) or study["findings"][key]
    action["verdict"] = {k:decision[k] for k in ("outcome","disposition","guard","regression","issue")
                         if k in decision}
    decision["routed"] = action["action"]


def propose(study, key, args):
    for name in ("mechanism", "rival", "prediction", "alternative"):
        require(text(args.get(name)), f"Expected 1–1200 characters for {name}")
    defaults = {
        "if_supported":"Check the remaining gap against the supported mechanism.",
        "if_rejected":"Test the rival or a distinct mechanism using the negative result.",
        "if_unclear":"Resolve the uncertainty with a discriminating control.",
    }
    args = dict(args)
    choices = set()
    for name in BRANCHES.values():
        step = args.setdefault(name,dict(tool="propose_test",instruction=defaults[name]))
        require(isinstance(step,dict) and set(step)=={"tool","instruction"} and
                isinstance(step["tool"],str) and step["tool"] in FOLLOW_UP and
                text(step["instruction"], 300), f"Invalid {name} action")
        choices.add((step["tool"], step["instruction"].strip().casefold()))
    require(args["mechanism"] != args["rival"] and args["prediction"] != args["alternative"]
            and len(choices)==3, "Predictions and downstream decisions must differ")
    require(args.get("kind") in ("analysis","calibration","engine","control"), "Unknown test family")
    require(args.get("direction") in ("increase","decrease") and number(args.get("min_effect"))
            and args["min_effect"]>0, "Prespecify the direction and detectable change")
    point = study["inventory"][key]
    require(point["use"] != "validation" or args["kind"] != "calibration", "Never tune on validation data")
    diagnostic=diagnostic_reference(study,key)
    require(assessment(study,key)=="open" or (diagnostic and not diagnostic["within"]
            and not study.get("access",{}).get("receipt")), "Need a comparable, unresolved measurement")
    require(args["mechanism"].strip().casefold()!=args["rival"].strip().casefold(),
            "Supply an independent rival")
    family = args["kind"]
    prior = [r for r in study["decisions"] if r["point"]==key and r.get("family")==family]
    if len(prior)>=3 and all(r.get("outcome")=="inconclusive" for r in prior[-3:]):
        require(any(r["point"]==key and r.get("family")!=family for r in
                    study["decisions"][study["decisions"].index(prior[-1])+1:]), "Change the test family after three inconclusive tests")
    test = dict(args, baseline=study["references"][key])
    test["id"] = digest([digest(point), test["baseline"], args["mechanism"].casefold().strip(),
                         args["prediction"].casefold().strip()])
    require(not any(row.get("test")==test["id"] for row in prior), "Question already tested on this evidence")
    study["trials"][key] = test
    return test


def grid(point, axes):
    require(isinstance(axes, dict) and len(axes)<=4, "Expected a bounded parameter grid")
    pinned = set(point["conditions"]) | set(point["seed_paths"])
    require(all(text(k,200) and k not in pinned and isinstance(v,list) and v and
                all(number(n) for n in v) and len(v)==len(set(v)) for k,v in axes.items()),
            "Use distinct numerical parameters outside the frozen condition and seed paths")
    require(math.prod(map(len,axes.values()))<=32, "Split the design into at most 32 settings")
    names=sorted(axes)
    return [dict(zip(names,values)) for values in itertools.product(*(axes[k] for k in names))]


def classify(point, before, after, test):
    target = Decimal(str(point["target"]))
    errors = [abs(Decimal(str(v))-target) for v in after]
    within = all(e <= abs(target)*BENCHMARK_TOLERANCE for e in errors)
    if not before:
        return "baseline", within, str(max(errors))
    sign = 1 if test["direction"]=="increase" else -1
    differences = [sign*(Decimal(str(y))-Decimal(str(x))) for x,y in zip(before,after,strict=True)]
    floor = Decimal(str(test["min_effect"]))
    outcome = ("supported" if min(differences)>=floor else
               "rejected" if max(differences)<=0 else "inconclusive")
    return outcome, within, str(max(errors))


def reserve_regression(study, new_claim, key, engine):
    """Reserve exactly one fixed-input rerun on a different, previously matched claim."""
    credit = study["credits"].get(new_claim)
    require(credit and not credit.get("spent") and not credit.get("invalidated"),
            "No unused credit for this closure")
    target = study["inventory"][key]["claim"]
    closed = summary(study)["closed"]
    require(new_claim in closed and target in closed and target != new_claim, "Need two distinct matched claims")
    previous = study["references"][key]
    prior = study["observations"][previous]
    require(prior["engine"] != engine and study["observations"][credit["earned"]]["engine"]==engine,
            "Only a changed, newly validated engine warrants a regression")
    credit["spent"] = key
    study["trials"][key] = dict(kind="regression", baseline=previous, engine=engine, credit=new_claim,
                                binary=study["observations"][credit["earned"]]["binary"])
    return assign(study,"design",key,"Reuse exactly the registered conditions, seeds and analyzer for this regression.")


def admit_design(study, key, design, nonce):
    """Bind an immutable physical design before any external side effect."""
    point = study["inventory"][key]
    test = study["trials"].get(key)
    settings = design["settings"]
    overrides=design.get("control_overrides",{})
    control_conditions(point,(test or {}).get("kind"),overrides)
    if overrides:
        test["control_overrides"]=overrides
    require(0 < len(settings) <= 32 and design["analyzers"], "Missing design or analyzer")
    linked=[a["point"] for a in design["analyzers"] if "point" in a]
    if linked:
        require(not test and key not in study["references"] and "point" not in design["analyzers"][0]
                and len(set(linked))==len(linked) and set(linked)<=set(compatible_baselines(study,key)),
                "Additional points must be unmeasured baselines with identical conditions and seeds")
    if assessment(study,key) in ("matched","calibrated"):
        require(test and test["kind"]=="regression", "Frozen benchmark requires a credit")
    if len(settings) > 1:
        require(test and test["kind"] == "calibration" and point["use"] == "calibration",
                "Sweeps require a calibration question and calibration data")
    prior = study["observations"].get(study["references"].get(key))
    ids = []
    for setting in settings:
        inputs = setting["inputs"]
        require(len(inputs)==len(point["seeds"]) and len(set(x["sha256"] for x in inputs))==len(inputs),
                "One distinct configuration per seed is required")
        conditions = digest(inputs)
        evaluator = design["analyzers"][0]["digest"]
        if test and prior:
            if test["kind"] in ("engine", "regression"):
                if test["kind"]=="regression":
                    require(test["engine"]==design["engine"], "Wrong regression build")
                require(prior["engine"] != design["engine"], "Expected an engine change")
                require(conditions == prior["conditions"] and evaluator == prior["estimator"],
                        "Engine comparisons require the same inputs and estimator")
            else:
                require(prior["engine"] == design["engine"], "Submit engine edits as an engine test")
                if test["kind"] == "analysis":
                    require(conditions == prior["conditions"] and evaluator != prior["estimator"],
                            "Change only the estimator in an analysis test")
                else:
                    require(evaluator == prior["estimator"], "Keep the baseline estimator fixed")
        ident = digest([case_id(study,key), conditions, design["engine"], [a["digest"] for a in design["analyzers"]]])
        require(ident not in ids and ident not in study["observations"],
                "Already measured. Use the saved evidence or change the test.")
        ids.append(ident)
    study["job"] = dict(point=key, design=design, ids=ids, trial=test, nonce=nonce, index=0, analyzer=0,
                        release=design.get("release", False),
                        reductions=[], phase="submit", results=[])
    study["worker"] = None


def batch_request(job):
    design = job["design"]
    current = design["settings"][job["index"]]
    number_ = job["analyzer"]
    analyzer = design["analyzers"][number_]
    owner = "trial-" + digest([job["nonce"],job["index"]])[:24]
    request = dict(id=owner, benchmark=job["point"], batch=f"analysis-{number_}",
                   analyzer=analyzer["script"], output_gib=design["output_gib"])
    if number_ or job.get("retry_records"):
        request["records"] = job.get("retry_records") or [row["record"] for row in job["reductions"][0]["rows"]]
        if job.get("retry_records"):
            request["batch"] += "-retry-" + analyzer["digest"][:12]
    else:
        request["configs"] = [row["config"] for row in current["inputs"]]
        if (job["trial"] or {}).get("kind") == "engine":
            request["check_engine"] = True
            request["fresh_reason"] = "Verify the pinned candidate with its regression tests"
    return request


def validate_reduction(study, fact, reduction):
    job = study["job"]
    design = job["design"]
    point = study["inventory"][job["point"]]
    req = batch_request(job)
    require(all(fact[k]==req[k] for k in ("id","benchmark","batch")) and fact["status"]=="completed"
            and fact["evidence_entry"]==reduction["entry"] and text(reduction["entry"]),
            "Wrong batch owner, receipt or archive")
    rows = reduction["rows"]
    inputs = design["settings"][job["index"]]["inputs"]
    require(len(rows)==len(inputs)==len(fact["runs"]), "Incomplete reduction")
    analyzer = design["analyzers"][job["analyzer"]]
    if "point" in analyzer:
        point=study["inventory"][analyzer["point"]]
    for data, run, config in zip(rows, fact["runs"], inputs):
        require(data["work_id"]==req["id"] and data["run_id"]==run["run"] and
                data["status"] in ("passed","reused") and data["engine"]==design["engine"] and
                data["config"]==config["sha256"] and data["external"]==config["external"] and
                data["analyzer"]==analyzer["digest"] and data["binary"] and data["binary"]==run["binary"],
                "Unbound input, estimator, source, binary or run ID")
        if (job["trial"] or {}).get("kind")=="engine":
            require(data["candidate"] == design.get("candidate") and
                    data["checked"] and data["checked"] > 0 and data["candidate"] and data["status"]=="passed",
                    "Candidate needs a fresh checked build and a preserved Git ref")
        result = data["result"]
        require(isinstance(result, dict) and number(result.get("value")) and type(result.get("n")) is int
                and result["n"]>0 and text(result.get("uncertainty")), "Expected value, sample count and uncertainty")
        if not job["analyzer"] or "point" in analyzer:
            require(result.get("unit")==point["unit"] and result.get("observable")==point["observable"]
                    and result.get("estimator")==point["estimator"], "Wrong unit, observable or estimator")
    require(len({row["binary"] for row in rows})==1, "Mixed builds")
    if job["analyzer"]:
        first = job["reductions"][0]["rows"]
        require([r["record"] for r in rows] == [r["record"] for r in first],
                "All analyzers must reduce the same runs")
    else:
        job["receipt"] = fact["path"]
    job["reductions"].append(reduction)
    job.pop("retry_records", None)
    job["analyzer"] += 1
    job["phase"] = "archive" if job["analyzer"] == len(design["analyzers"]) else "submit"


def build_record(study, index=0):
    job = study["job"]
    analyzers=job["design"]["analyzers"]
    key = analyzers[index].get("point",job["point"])
    protocol = study["inventory"][key]
    rows = job["reductions"][index]["rows"]
    test = job["trial"]
    base = study["observations"].get((test or {}).get("baseline"))
    values = [r["result"]["value"] for r in rows]
    regression = (test or {}).get("kind")=="regression"
    outcome, within, error = classify(protocol, None if regression else base and base["values"], values, test)
    if regression:
        require(rows[0]["binary"] == test["binary"], "Regression did not use the candidate binary")
        outcome = "preserved" if within else "regressed"
    if test and test["kind"]=="engine":
        require(base["binary"]!=rows[0]["binary"], "Candidate binary is unchanged")
        require(len({r["candidate"] for r in rows})==1, "Mixed engine candidates")
    limitations = sorted({r["result"]["limitation"] for r in rows if text(r["result"].get("limitation"))})
    if protocol["provisional"]:
        limitations.append(SOURCE_LIMIT)
    if test and test["kind"] in ("analysis","control"):
        limitations.append("Diagnostic comparison only. Verify the protocol separately.")
    if regression and limitations:
        outcome = "unverified"
    setting = job["design"]["settings"][job["index"]]
    own=[{k:v for k,v in analyzers[index].items() if k!="point"}] if index else [
        a for a in analyzers if "point" not in a]
    record=dict(owner=rows[0]["work_id"], point=key, point_hash=case_id(study,key), receipt=job["receipt"],
                source=study["project"]["source"], protocol=protocol, trial=job["trial"],
                primary_run=rows[0]["run_id"], checked=rows[0]["checked"],
                seeds=protocol["seeds"], runner_inputs=setting["inputs"], analyzers=own,
                budget={k:job["design"][k] for k in ("seconds","output_gib")},
                sample_counts=[r["result"]["n"] for r in rows],
                uncertainty=[r["result"]["uncertainty"] for r in rows],
                conditions=digest(setting["inputs"]), estimator=rows[0]["analyzer"], binary=rows[0]["binary"],
                engine=rows[0]["engine"], candidate=rows[0].get("candidate"), parameters=setting["setting"],
                values=values, limitations=limitations, within=within, error=error, outcome=outcome,
                sources=[r["entry"] for r in job["reductions"]], design=job["design"]["entry"])
    if not index:
        related=[build_record(study,i) for i,a in enumerate(analyzers) if "point" in a]
        if related:
            record["related"]=related
    return record


def finish_setting(study, record, proof):
    job = study["job"]
    key = job["point"]
    ident = job["ids"][job["index"]]
    require(record==build_record(study) and proof["id"]==record["owner"]
            and proof["receipt"]==record["receipt"] and text(proof["evidence_entry"]), "Unverified observation")
    for peer in record.get("related",[]):
        peer_id=digest([peer["point_hash"],peer["conditions"],peer["engine"],[peer["estimator"]]])
        require(peer_id not in study["observations"],"Related baseline already archived")
        study["observations"][peer_id]=dict(peer,proof=proof)
        job.setdefault("related",[]).append(peer_id)
        study["events"].append(dict(kind="observed",point=peer["point"],id=peer_id))
    study["observations"][ident] = dict(record, proof=proof)
    job["results"].append(ident)
    study["events"].append(dict(kind="observed", point=key, id=ident))
    job.update(phase="cleanup", proof=proof)


def improves(study, ref, *, diagnostic=False):
    row = study["observations"][ref]
    test = row["trial"]
    if not test or row["outcome"] != "supported":
        return False
    if row["limitations"] and not (diagnostic and test["kind"]=="calibration"
            and row["protocol"]["use"]=="calibration" and row["limitations"]==[SOURCE_LIMIT]):
        return False
    base = study["observations"][test["baseline"]]
    target = Decimal(str(row["protocol"]["target"]))
    def error(v):
        return abs(Decimal(str(v)) - target)
    return Decimal(row["error"]) < Decimal(base["error"]) and all(
        error(new) <= error(old) for new, old in zip(row["values"], base["values"], strict=True))


def score(study, ref, promote, disposition=None):
    row = study["observations"][ref]
    key, test = row["point"], row["trial"]
    previous = set(summary(study)["closed"])
    old = study["observations"].get(study["references"].get(key))
    if promote:
        study["references"][key] = ref
    family = (test or {}).get("kind", "baseline")
    outcome = row["outcome"]
    decision = dict(point=key, family=family, outcome=outcome, measurement=ref,
                    before=old and old["error"], after=row["error"], values=row["values"],
                    improved=promote and improves(study,ref), limitations=row["limitations"])
    if disposition:
        decision["disposition"] = disposition
        decision["candidate"] = row["candidate"]
    study["decisions"].append(decision)
    closed = set(summary(study)["closed"])
    for claim in closed - previous:
        study["credits"][claim] = dict(earned=ref, spent=None)
        if family != "engine":
            for other, other_ref in sorted(study["references"].items()):
                peer = study["inventory"][other]["claim"]
                if peer != claim and peer in closed and study["observations"][other_ref]["engine"] != row["engine"]:
                    study["pending_regression"] = [claim,other,row["engine"]]
                    break
    if assessment(study,key)=="open" and study["inventory"][key]["use"]=="validation":
        study["events"].append(dict(kind="validation-exposed", point=key, observation=ref))
    if family == "engine" and study.get("settlement",{}).get("guard"):
        pending = study["settlement"]
        decision.update(guard=pending["guard"],regression=pending.get("regression"))
        if pending.get("issue"):
            decision["issue"] = pending["issue"]
    if test and family!="regression":
        decision.update(test=test["id"], mechanism=test["mechanism"])
        if outcome=="rejected":
            study["exclusions"][test["id"]] = ref
        follow_up(study, decision, test[BRANCHES[outcome]])
    elif row["limitations"] and not test and not diagnostic_reference(study,key):
        assign(study,"interpret",key)["result"] = row
    if promote and family=="calibration" and row["limitations"]:
        decision["disposition"]="exploratory-only"


def fixed_design(prior, engine):
    require(prior.get("budget"), "Missing saved execution budget")
    return dict(engine=engine, entry=prior["design"], analyzers=prior["analyzers"],
                settings=[dict(inputs=prior["runner_inputs"],setting=prior["parameters"])],
                **prior["budget"])


def stage_engine(study, ref):
    """Delay credit until the sandbox confirms the selected checkout."""
    row = study["observations"][ref]
    pending = study["settlement"] = dict(measurement=ref, keep=improves(study,ref))
    if not pending["keep"] or not row["within"]:
        return
    key = row["point"]
    claim = row["protocol"]["claim"]
    projected = dict(study, references={**study["references"], key:ref})
    closed = summary(projected)["closed"]
    if claim not in closed:
        return
    # Spend one new closure on a fixed-input check of a different matched claim.
    for other, prior_ref in sorted(study["references"].items()):
        prior = study["observations"][prior_ref]
        peer = prior["protocol"]["claim"]
        if peer == claim or peer not in closed or prior["engine"] == row["engine"]:
            continue
        pending.update(keep=False, guard=other)
        study["trials"][other] = dict(kind="regression", baseline=prior_ref, engine=row["engine"],
                                      binary=row["binary"], credit=claim)
        try:
            admit_design(study,other,fixed_design(prior,row["engine"]),digest(["regression",ref,prior_ref]))
        except ValueError as exc:
            study["trials"].pop(other)
            pending["issue"] = str(exc)
        return


def finish_settlement(study):
    pending = study["settlement"]
    study.pop("checkout",None)
    ref = pending.get("measurement")
    if not ref:
        del study["settlement"]
        return
    keep = pending["keep"]
    if keep:
        study["engine"] = study["observations"][ref]["engine"]
    if pending.get("regression"):
        score(study,pending["regression"],keep)
    score(study,ref,keep,"retained" if keep else "restored")
    if keep and pending.get("guard"):
        claim = study["observations"][ref]["protocol"]["claim"]
        study["credits"][claim]["spent"] = pending["guard"]
    del study["settlement"]


def advance(study):
    job = study["job"]
    if job["index"]+1 < len(job["ids"]):
        job.pop("retried", None)
        job.update(index=job["index"]+1, phase="submit", analyzer=0, reductions=[])
        return
    key = job["point"]
    study["trials"].pop(key,None)
    records = study["observations"]
    best = min(job["results"], key=lambda ref:(not improves(study,ref,diagnostic=True),
               bool(records[ref]["limitations"]), Decimal(records[ref]["error"])))
    row = records[best]
    family = (job["trial"] or {}).get("kind","baseline")
    study.update(job=None, focus=None)
    for related in job.get("related",[]):
        score(study,related,True)
    if family == "engine":
        stage_engine(study,best)
    elif family == "regression":
        preserved = row["outcome"] == "preserved"
        if study.get("settlement"):
            study["settlement"].update(regression=best,keep=preserved)
        else:
            score(study,best,preserved)
    else:
        score(study,best,key not in study["references"] or improves(study,best,diagnostic=True) or job.get("refresh",False))


def replay_case(case):
    """Read-only adapter for legacy receipts, including dropped worker replies."""
    task, plan = case["task"], case["benchmarks"]
    from experiment_plan import provisional_observation
    entry = provisional_observation(task, plan)
    if not entry:
        return dict(state="unverified", issue="Missing or inconsistent archived measurement")
    update = case.get("update") or {}
    has_finding = all(text(update.get(k)) for k in ("verdict","action_taken","limitation"))
    return dict(state="provisional" if has_finding else "measured", observation=entry,
                next="independent" if has_finding else "interpret_result",
                missing=[k for k in ("verdict","action_taken","limitation") if not text(update.get(k))],
                paper_credit=False, simulations=0)
