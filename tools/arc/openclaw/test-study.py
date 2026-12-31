"""Offline acceptance checks. No network calls, model, scheduler or CUDA required."""
from argparse import Namespace
from contextlib import chdir
from unittest.mock import patch
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from experiment_store import ExperimentStore
from study_protocol import (
    advance, admit_design, assessment, assign, batch_request, build_record,
    classify, digest, finish_setting, finish_settlement, freeze, grid, new_study, propose, reject, replay_case,
    reserve_regression, select,
    summary, validate_reduction, validate_reply,
)
from study_control import accept, dispatch_next, recover_sources, reopen_control, step_job
from study_manager import capture_turn, decision, final_text, review_input
import paper_sources
from study_replay import CASES, METRIC, from_bundle, replay
from study_worker import materialize

RECIPE=Path(__file__).resolve().parent
PROJECT=dict(id="sample",source="10.1000/example",title="Synthetic example")
TARGET=dict(claim="curve", observable="mean", unit="s", target=10, method="table", source_hash="a"*64, origin="publication",
            locator="Table 1", uncertainty="reported", use="validation", role="paper", provisional=False,
            estimator="mean-v1", seeds=[7,42], conditions={"field.control":10}, seed_paths=["options.seed"])
PROPOSAL=dict(kind="engine", mechanism="missing transition", rival="clock rounding",
              prediction="longer", alternative="unchanged", direction="increase", min_effect=1,
              if_supported=dict(tool="propose_test",instruction="check controls"),
              if_rejected=dict(tool="cite_source",instruction="check rounding in source"),
              if_unclear=dict(tool="interpret_result",instruction="check variance"))


def fresh():
    state=new_study(PROJECT)
    freeze(state,{"duration":deepcopy(TARGET)},PROJECT["source"])
    return state


def design(engine="base"):
    inputs=[dict(sha256=digest(seed),config=f"research/{seed}.yaml",external={}) for seed in TARGET["seeds"]]
    return dict(engine=engine,candidate="abc",settings=[dict(inputs=inputs,setting={})],seconds=120,output_gib=1,
                entry="archived-design",analyzers=[dict(digest="abc",script="research/stats.py")])


def measurement(state, values, engine="base"):
    job=state["job"]
    req=batch_request(job)
    runs=[dict(run=f"r{i}",binary=engine+"-bin",status="passed",analysis="ok") for i in range(len(values))]
    fact=dict(id=req["id"],benchmark=req["benchmark"],batch=req["batch"],path="batches/x/result.json",
              status="completed",evidence_entry="observation",runs=runs)
    rows=[]
    for inp,run,n in zip(job["design"]["settings"][0]["inputs"],runs,values):
        rows.append(dict(work_id=req["id"],run_id=run["run"],binary=run["binary"],engine=engine,
                         status="passed",config=inp["sha256"],external={},analyzer="abc",
                         record="research/"+run["run"]+"/result.json",candidate="abc" if engine!="base" else None,
                         checked=12 if engine!="base" else 0,
                         result=dict(value=n,n=5,unit="s",observable="mean",estimator="mean-v1",uncertainty="test")))
    return fact,dict(entry=fact["evidence_entry"],rows=rows)


def complete(state,values,engine="base",key="duration"):
    admit_design(state,key,design(engine),"pilot")
    reduce_current(state,values,engine)


def reduce_current(state,values,engine):
    validate_reduction(state,*measurement(state,values,engine))
    row=build_record(state)
    finish_setting(state,row,dict(receipt=row["receipt"],id=row["owner"],evidence_entry="saved"))
    advance(state)


class StudyTests(unittest.TestCase):
    def test_inherited_notes_are_downgraded_and_source_retries_are_bounded(self):
        study=fresh()
        complete(study,[10,10])
        self.assertEqual(summary(study)["closed"],["curve"])
        calls=[]
        def unavailable(*args,**kwargs):
            calls.append(json.loads(args[-1]))
            return dict(receipt=None,providers={"OpenAlex":0})
        self.assertTrue(recover_sources(study,unavailable,100))
        self.assertTrue(study["inventory"]["duration"]["provisional"])
        self.assertFalse(summary(study)["closed"])
        self.assertEqual(len(study["observations"]),1)
        self.assertEqual(assessment(study,"duration"),"provisional")
        self.assertEqual(select(study),("source","duration"))
        self.assertFalse(recover_sources(study,unavailable,200))
        self.assertEqual(calls,[dict(source=PROJECT["source"],title=PROJECT["title"])])
        study["waiting"]["duration"]=dict(wake="paper.txt")
        receipt=dict(source=PROJECT["source"],pages={},sha256="a"*64)
        self.assertTrue(recover_sources(study,lambda *a,**kw:dict(receipt=receipt),500))
        self.assertNotIn("duration",study["waiting"])
        self.assertFalse(recover_sources(study,unavailable,5000))

    def test_baseline_can_repair_bindings_without_altering_targets(self):
        state=fresh()
        point=state["inventory"]["duration"]
        action=assign(state,"baseline","duration")
        self.assertIn("cite_source",action["allowed"])
        reply=dict(tool="cite_source",args=dict(reason="Correct YAML paths"),action=action["action"],revision=1)
        revised=dict(point,conditions={"field.density":10},target=50,source_hash="c"*64)
        def inventory(*a,**kw):
            return dict(points=dict(duration=revised),source=PROJECT["source"],entry="receipt")
        with self.assertRaisesRegex(ValueError,"Preserve targets"):
            accept(state,reply,inventory)
        revised["target"]=10
        accept(state,reply,inventory)
        self.assertTrue(state["inventory"]["duration"]["provisional"])
        self.assertEqual(select(state),("baseline","duration"))

    def test_source_pages_are_bound_to_exact_text_and_paper(self):
        from study_protocol import bind_sources
        state=fresh()
        for source,method,sha,verified in (
                (PROJECT["source"],"pdf","a",True),(PROJECT["source"],"xml","a",True),
                (PROJECT["source"],"ocr","a",False),(PROJECT["source"],"title-only","a",False),
                ("another","pdf","a",False),(PROJECT["source"],"pdf","b",False)):
            points={"duration":dict(TARGET,document="research/p.txt",document_hash="a")}
            state["access"]=dict(receipt=dict(source=source,sha256="d"*64,
                pages={"research/p.txt":dict(number=1,method=method,sha256=sha)}))
            bind_sources(state,points)
            self.assertEqual(points["duration"]["provisional"],not verified)

    def test_six_missing_handoffs_cannot_create_paper_credit(self):
        records={k:[dict(id=k,benchmark=METRIC,path=k,batch="sample",status="completed",
                         runs=[dict(analysis="sha")],evidence_entry=k)] for k in CASES}
        self.assertEqual(replay(records)["archived_observations"],6)
        self.assertEqual(replay(records)["paper_matches"],0)
        records[CASES[-1]][0]["runs"]=[]
        with self.assertRaises(ValueError):
            replay(records)

    def test_hard_point_and_source_correction(self):
        state=new_study(PROJECT)
        points={"a":TARGET,"b":dict(TARGET,depends_on=["a"]),"c":dict(TARGET,claim="other")}
        freeze(state,points,PROJECT["source"])
        state["references"]=dict(a="first",b="second",c="third")
        with self.assertRaises(ValueError):
            freeze(state,{"a":TARGET},PROJECT["source"],"drop")
        with self.assertRaises(ValueError):
            freeze(state,dict(points,a=dict(TARGET,depends_on=["b"])),PROJECT["source"],"cycle")
        freeze(state,dict(points,a=dict(TARGET,source_hash="b"*64)),PROJECT["source"],"source corrected")
        self.assertEqual(state["references"],{"c":"third"})
        self.assertEqual(len(state["history"]),1)

    def test_condition_seeds_and_grid(self):
        model=dict(options=dict(seed=0),field=dict(control=0),run=dict(speed=1))
        with self.assertRaisesRegex(ValueError,"Condition"):
            materialize(TARGET,model,{})
        model["field"]["control"]=10
        records=materialize(TARGET,model,{"run.speed":3})
        self.assertEqual([r["options"]["seed"] for r in records],[7,42])
        self.assertEqual(model["run"]["speed"],1)
        self.assertEqual(len(grid(TARGET,{"a":[1,2],"b":[3,4]})),4)
        for bad in ({"field.control":[1,2]}, {"options.seed":[1]}, {"run.speed":[2,2]}, {"a":list(range(33))}):
            with self.assertRaises(ValueError):
                grid(TARGET,bad)

    def test_matches_need_every_observation(self):
        for y, verdict in (([9.5,10.5],"matched"),([10,10.500001],"open")):
            state=fresh()
            complete(state,y)
            self.assertEqual(assessment(state,"duration"),verdict)
            self.assertEqual(summary(state)["joint_numeric_match"],verdict=="matched")
        self.assertFalse(classify(dict(target=0),None,[0.00001],None)[1])

    def test_model_diagnostic_and_uncertain_points_never_validate(self):
        state=new_study(PROJECT)
        freeze(state,dict(sensitivity=dict(TARGET,role="diagnostic"),duration=dict(TARGET,provisional=True)),
               PROJECT["source"])
        complete(state,[10,10])
        self.assertFalse(summary(state)["closed"])
        self.assertEqual(assessment(state,"duration"),"provisional")
        self.assertEqual(select(state),("source","duration"))

    def test_interpretation_can_submit_a_verified_comparison(self):
        study=fresh()
        complete(study,[6,7])
        action=assign(study,"interpret","duration")
        reply=dict(action=action["action"],revision=study["revision"],tool="submit_artifact",
                   args={"path":"research/comparison.json"})
        candidate=design()
        candidate["analyzers"][0]["digest"]="f"*64
        def io(op, **kwargs):
            if op=="design_question":
                return dict(test=dict(PROPOSAL,kind="analysis"))
            self.assertEqual(op,"prepare")
            self.assertEqual(kwargs["kind"],"analysis")
            return candidate
        accept(study,reply,io)
        self.assertEqual(study["job"]["point"],"duration")
        self.assertEqual(study["job"]["trial"]["kind"],"analysis")

    def test_proposal_uses_the_same_text_limit_as_the_openclaw_tool(self):
        study=fresh()
        complete(study,[6,7])
        propose(study,"duration",dict(PROPOSAL,mechanism="m"*1200))
        with self.assertRaisesRegex(ValueError,"1200 characters"):
            propose(study,"duration",dict(PROPOSAL,mechanism="m"*1201))

    def test_trial_cannot_overwrite_fixed_conditions(self):
        state=fresh()
        complete(state,[7,8])
        with self.assertRaisesRegex(ValueError,"validation"):
            propose(state,"duration",dict(PROPOSAL,kind="calibration"))
        propose(state,"duration",PROPOSAL)
        changed=design("candidate")
        changed["settings"][0]["inputs"][0]["sha256"]="mismatch"
        with self.assertRaisesRegex(ValueError,"same inputs"):
            admit_design(state,"duration",changed,"trial")
        complete(state,[10,9.7],"candidate")
        self.assertTrue(state["settlement"]["keep"])
        self.assertEqual(assessment(state,"duration"),"open")
        finish_settlement(state)
        self.assertTrue(state["decisions"][-1]["improved"])
        self.assertEqual(state["decisions"][-1]["outcome"],"supported")
        self.assertEqual(assessment(state,"duration"),"matched")
        self.assertIsNone(state["worker"])

    def test_select_relative_error_before_focus_and_exclude_ineligible_points(self):
        state=new_study(PROJECT)
        points=dict(big=dict(TARGET,target=1000), small=dict(TARGET,target=-1),
                    zero=dict(TARGET,target=0), provisional=dict(TARGET,provisional=True),
                    waiting=dict(TARGET,target=1), dependent=dict(TARGET,depends_on=["big"]))
        freeze(state,points,PROJECT["source"])
        for key,y in (("big",900),("small",-1.4),("provisional",1000),("waiting",50),("dependent",50)):
            complete(state,[y,y],key=key)
        state["focus"]="big"
        state["waiting"]["waiting"] = dict(wake="new.json")
        self.assertEqual(select(state),("hypothesis","small"))
        complete(state,[0,0.0001],key="zero")
        self.assertEqual(select(state),("hypothesis","zero"))

    def test_smaller_follow_up_waits_behind_larger_gap_and_refreshes_old_engine(self):
        study=new_study(PROJECT)
        freeze(study,dict(duration=TARGET,other=dict(TARGET,claim="other")),PROJECT["source"])
        complete(study,[7,7],key="other")
        complete(study,[5,5])
        propose(study,"duration",PROPOSAL)
        complete(study,[9,9],"candidate")
        finish_settlement(study)
        self.assertIsNone(study["worker"])
        state=dict(study=study)
        calls=[]
        def tick():
            dispatch_next(state,{}, {},sandbox=None,save=lambda s:None,report=lambda *a,**k:None,
                          dispatch=lambda *args:calls.append("dispatch"))
        tick()
        self.assertEqual(state["study"]["job"]["point"],"other")
        self.assertTrue(state["study"]["job"]["refresh"])
        self.assertFalse(calls)
        reduce_current(state["study"],[10,10],"candidate")
        tick()
        self.assertEqual(state["study"]["worker"]["follow_up"],PROPOSAL["if_supported"])
        self.assertEqual(calls,["dispatch"])

    def test_three_branches_survive_repair_and_do_not_authorize_commands(self):
        for values,phase,branch,keep in (([7,8],"hypothesis","if_supported",True),
                                         ([5,6],"source","if_rejected",False),
                                         ([6.1,7.2],"interpret","if_unclear",False)):
            with self.subTest(branch=branch):
                state=fresh()
                complete(state,[6,7])
                for bad in ("run a shell",dict(tool="exec",instruction="run")):
                    with self.assertRaises(ValueError):
                        propose(state,"duration",dict(PROPOSAL,if_rejected=bad))
                propose(state,"duration",PROPOSAL)
                complete(state,values,"candidate")
                self.assertEqual(state["settlement"]["keep"],keep)
                finish_settlement(state)
                worker=state["worker"]
                self.assertEqual(worker["phase"],phase)
                self.assertEqual(worker["follow_up"],PROPOSAL[branch])
                self.assertEqual(worker["result"]["values"],values)
                self.assertEqual(worker["allowed"][0],PROPOSAL[branch]["tool"])
                retry=reject(state,"missing artifact")
                self.assertEqual(retry["result"],worker["result"])
                self.assertEqual(retry["follow_up"],worker["follow_up"])

    def test_one_worse_replicate_or_failed_check_prevents_promotion(self):
        state=fresh()
        complete(state,[6,9.9])
        old=state["references"]["duration"]
        propose(state,"duration",PROPOSAL)
        admit_design(state,"duration",design("candidate"),"trial")
        for field,bad in (("candidate","another"),("checked",0)):
            fact,reduction=measurement(state,[9,11],"candidate")
            reduction["rows"][0][field]=bad
            with self.assertRaises(ValueError):
                validate_reduction(state,fact,reduction)
        reduce_current(state,[9,11],"candidate")
        self.assertFalse(state["settlement"]["keep"])
        finish_settlement(state)
        self.assertEqual(state["references"]["duration"],old)
        self.assertEqual(state["decisions"][-1]["disposition"],"restored")

    def test_automatic_regression_is_fixed_input_and_both_references_commit_together(self):
        for passes in (True,False):
            state=new_study(PROJECT)
            freeze(state,dict(duration=TARGET,other=dict(TARGET,claim="other")),PROJECT["source"])
            complete(state,[10,10],key="other")
            complete(state,[7,7])
            old=state["references"].copy()
            propose(state,"duration",PROPOSAL)
            complete(state,[10,10],"candidate")
            self.assertEqual(state["references"],old)
            self.assertIsNone(state["worker"])
            job=state["job"]
            self.assertEqual(job["point"],"other")
            self.assertEqual(job["design"]["settings"],design()["settings"])
            with self.assertRaisesRegex(ValueError,"binary"):
                fact,red=measurement(state,[10,10],"candidate")
                for run,row in zip(fact["runs"],red["rows"]):
                    run["binary"]=row["binary"]="wrong"
                copy=deepcopy(state)
                validate_reduction(copy,fact,red)
                build_record(copy)
            reduce_current(state,[10,10] if passes else [9,10],"candidate")
            self.assertEqual(state["references"],old)
            self.assertEqual(state["settlement"]["keep"],passes)
            finish_settlement(state)
            self.assertEqual(summary(state)["joint_numeric_match"],passes)
            if passes:
                self.assertEqual(state["credits"]["curve"]["spent"],"other")
            else:
                self.assertEqual(state["references"],old)
                self.assertNotIn("curve",state["credits"])
                self.assertEqual(state["decisions"][-2]["outcome"],"regressed")

    def test_diagnostic_control_can_change_condition_without_changing_baseline(self):
        from study_protocol import control_conditions
        state=fresh()
        complete(state,[6,7])
        ref=state["references"]["duration"]
        proposal=dict(PROPOSAL,kind="calibration")
        report=dict(args=proposal)
        state["waiting"]["duration"]=dict(reason="Need field.control to vary")
        state["events"].extend([dict(kind="propose_test",action="a",content=digest(report),point="duration",revision=1),
                                dict(kind="report_dependency",point="duration")])
        action=reopen_control(state,lambda *a,**k:report)
        self.assertEqual(action["test"]["kind"],"control")
        self.assertIn("control_overrides",action["instruction"])
        for kind in ("calibration","engine","baseline"):
            with self.assertRaises(ValueError):
                control_conditions(TARGET,kind,{"field.control":4})
        with self.assertRaises(ValueError):
            control_conditions(TARGET,"control",{"options.seed":5})
        candidate=dict(design(),control_overrides={"field.control":4})
        candidate["settings"][0]["inputs"][0]["sha256"]="other"
        admit_design(state,"duration",candidate,"diagnostic")
        reduce_current(state,[10,10],"base")
        self.assertEqual(state["references"]["duration"],ref)
        self.assertEqual(state["inventory"]["duration"]["conditions"],{"field.control":10})
        self.assertFalse(summary(state)["closed"])

    def test_native_reviews_use_the_exact_final_and_persist_across_restart(self):
        study=new_study(PROJECT)
        freeze(study,dict(duration=TARGET,other=dict(TARGET,claim="other")),PROJECT["source"])
        complete(study,[6,7])
        complete(study,[4,5],key="other")
        assign(study,"hypothesis","other")
        instance=dict(study=study,run_id="worker-1",manager_session=dict(key="agent:manager:sample",id="m"))
        def final(run,text):
            return dict(role="assistant",stopReason="stop",__openclaw=dict(runId=run),
                        content=[dict(type="thinking",thinking="private"),dict(type="text",text=text)])
        history=dict(messages=[final("worker-1","A failed check"),final("different","unrelated")])
        self.assertTrue(capture_turn(instance,history,None))
        self.assertEqual(instance["completed_turn"]["report"],"A failed check")
        out=[]
        sent=[]
        reply=dict(sessionId="m")
        def gateway(method,params):
            self.assertEqual(params["sessionKey"],"agent:manager:sample")
            if method=="chat.history":
                return reply
            self.assertEqual(method,"chat.send")
            out.append(params)
            return dict(runId=params["idempotencyKey"])
        def step():
            dispatch_next(instance,{}, {},gateway=gateway,sandbox=None,save=lambda s:None,
                          report=lambda *a,**k:None,dispatch=lambda s,e,m:sent.append((s["study"]["worker"],m)))
        step()
        self.assertIn("A failed check",out[0]["message"])
        self.assertNotIn("private",out[0]["message"])
        instance=json.loads(json.dumps(instance))
        step()  # Simulate lost acknowledgement. The Gateway deduplicates this key.
        self.assertEqual(out[0],out[1])
        key=out[0]["idempotencyKey"]
        reply.update(inputReceipts=[dict(runId=key,state="consumed")],inFlightRun={"events":[{"stream":"compaction"}]})
        step()
        self.assertEqual(len(out),2)
        self.assertFalse(sent)
        reply.pop("inFlightRun")
        memo=dict(focus="duration",verdict="redirect",next_test="Test rounding.",rationale="Control issue")
        reply["messages"]=[final(key,json.dumps(memo)),final("stale","unrelated")]
        step()
        self.assertEqual(len(sent),1)
        self.assertEqual(sent[0][0]["point"],"duration")
        self.assertIn("Test rounding.",sent[0][1])
        self.assertEqual(instance["reviewed_run"],"worker-1")
        self.assertEqual(instance["study"]["events"][-1]["snapshot"],key)

    def test_manager_cannot_select_closed_or_unlisted_work(self):
        study=fresh()
        complete(study,[6,7])
        eligible=review_input(study)["eligible"]
        for focus,verdict in (("unknown","redirect"),("duration","wait")):
            with self.assertRaises(ValueError):
                decision(json.dumps(dict(focus=focus,verdict=verdict,next_test="x",rationale="y")),eligible)
        self.assertEqual(final_text(dict(messages=[dict(role="assistant",stopReason="toolUse",
                         __openclaw=dict(runId="a"),content="commentary")]),"a"),"")

    def test_manager_can_bypass_a_missing_source_only_for_new_diagnostics(self):
        from study_manager import basis
        state=fresh()
        state["inventory"]["duration"].update(provisional=True,use="calibration")
        complete(state,[6,7])
        block=dict(reason="Missing full text",attempted="metadata",wake="scan.txt")
        state["waiting"]["duration"]=block
        state["manager"]=dict(focus="duration",next_test="Test time resolution on existing inputs.")
        state["manager_basis"]=basis(state,"duration")
        sent=[]
        instance=dict(study=state)
        dispatch_next(instance,{}, {},sandbox=lambda *a,**kw:{},save=lambda s:None,report=lambda *a,**k:None,
                      dispatch=lambda s,e,m:sent.append(m))
        state=instance["study"]
        self.assertIn("Test time resolution",sent[0])
        self.assertEqual(state["worker"]["phase"],"hypothesis")
        self.assertEqual(state["source_waits"]["duration"],block)
        self.assertFalse(summary(state)["closed"])
        state["waiting"]["duration"]=block
        self.assertIsNone(review_input(state))

    def test_manager_alternative_reaches_the_worker_before_another_hypothesis(self):
        from study_manager import basis
        study=new_study(PROJECT)
        freeze(study,dict(duration=dict(TARGET,provisional=True,use="calibration"),
                          other=dict(TARGET,claim="other",provisional=True,use="calibration")),PROJECT["source"])
        complete(study,[6,7])
        complete(study,[8,8],key="other")
        study["waiting"]["duration"]=dict(reason="Missing paper",attempted="search",wake="paper.txt")
        study["manager"]=dict(focus="duration",next_test="Measure timer discretization.")
        study["manager_basis"]=basis(study,"duration")
        assign(study,"hypothesis","other")
        study["inline"]=dict(action="first",point="other",run="active",decisions=1)
        state=dict(study=study,run_id="active")
        calls=[]
        dispatch_next(state,{}, {},sandbox=None,save=lambda s:None,report=lambda *a,**k:None,
                      dispatch=lambda *a:self.fail("Unexpected chat"),publish=calls.append)
        self.assertEqual(calls[0]["point"],"duration")
        self.assertEqual(calls[0]["previous"],"first")
        self.assertEqual(calls[0]["manager"]["next_test"],"Measure timer discretization.")
        self.assertEqual(summary(state["study"])["manager_handoffs"],1)

    def test_related_baselines_require_same_design_and_exact_observable(self):
        state=new_study(PROJECT)
        freeze(state,dict(duration=TARGET,other=dict(TARGET,claim="second",observable="other mean"),
                          different=dict(TARGET,conditions={"field.control":12})),PROJECT["source"])
        action=assign(state,"baseline","duration")
        self.assertEqual(action["compatible_baselines"],["other"])
        plan=design()
        plan["analyzers"].append(dict(plan["analyzers"][0],point="different"))
        with self.assertRaisesRegex(ValueError,"identical"):
            admit_design(state,"duration",plan,"test")
        plan["analyzers"][1]["point"]="other"
        admit_design(state,"duration",plan,"test")
        validate_reduction(state,*measurement(state,[9,9]))
        fact,red=measurement(state,[10,10])
        with self.assertRaisesRegex(ValueError,"observable"):
            validate_reduction(state,fact,red)
        for r in red["rows"]:
            r["result"]["observable"]="other mean"
        validate_reduction(state,fact,red)
        record=build_record(state)
        finish_setting(state,record,dict(receipt=record["receipt"],id=record["owner"],evidence_entry="proof"))
        advance(state)
        self.assertEqual(assessment(state,"duration"),"open")
        self.assertEqual(assessment(state,"other"),"matched")
        self.assertEqual(assessment(state,"different"),"unmeasured")

    def test_wrong_owner_analyzer_config_binary_and_partial_receipts_fail(self):
        state=fresh()
        admit_design(state,"duration",design(),"one")
        for field in ("config","external","analyzer","work_id","binary","engine","run_id","status"):
            fact,receipt=measurement(state,[9,10])
            receipt["rows"][1][field]="wrong"
            with self.assertRaises(ValueError,msg=field):
                validate_reduction(state,fact,receipt)
        fact,receipt=measurement(state,[10])
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            validate_reduction(state,fact,receipt)
        self.assertFalse(state["observations"])

    def test_duplicate_execution_and_late_tool_response(self):
        state=fresh()
        old=assign(state,"baseline","duration")
        reply=dict(action=old["action"],revision=1,tool="submit_artifact",args={})
        reject(state,"wrong file")
        with self.assertRaisesRegex(ValueError,"Stale"):
            validate_reply(state,reply)
        reject(state,"wrong file")
        self.assertEqual(select(state),("waiting",None))
        self.assertEqual(sum(state["repairs"].values()),1)
        complete(state,[9,10])
        with self.assertRaisesRegex(ValueError,"Already measured"):
            admit_design(state,"duration",design(),"different")

    def test_source_roles_and_claim_pinning(self):
        state=fresh()
        for change in (dict(origin="simulation"),dict(seeds=[7]),dict(claim="different"),dict(target=11)):
            with self.assertRaises(ValueError):
                freeze(state,{"duration":dict(TARGET,**change)},PROJECT["source"],"revision")
        self.assertEqual(state["revision"],1)

    def test_regression_requires_a_new_closure_and_cannot_double_spend(self):
        state=new_study(PROJECT)
        freeze(state,dict(duration=TARGET,second=dict(TARGET,claim="other")),PROJECT["source"])
        complete(state,[10,10])
        with self.assertRaisesRegex(ValueError,"distinct"):
            reserve_regression(state,"curve","duration","base")
        complete(state,[10,10],"new-build",key="second")
        self.assertFalse(summary(state)["joint_numeric_match"])
        credit,key,engine=state.pop("pending_regression")
        reserve_regression(state,credit,key,engine)
        with self.assertRaisesRegex(ValueError,"unused"):
            reserve_regression(state,credit,key,engine)
        complete(state,[13,14],"new-build",key="duration")
        self.assertEqual(assessment(state,"duration"),"matched")
        self.assertFalse(summary(state)["joint_numeric_match"])
        self.assertEqual(state["decisions"][-1]["outcome"],"regressed")

    def test_receipt_failure_cannot_advance_or_trigger_new_simulation(self):
        state=fresh()
        admit_design(state,"duration",design(),"one")
        fact,_=measurement(state,[7,8])
        fact["status"]="analysis-failed"
        outcome=step_job(state,None,lambda request:dict(status="analysis-failed",fact=fact,path=fact["path"]),1000)
        self.assertEqual(outcome,"analysis-repair")
        original=batch_request(state["job"])
        self.assertIn("records",original)
        self.assertNotIn("configs",original)
        action=state["worker"]
        corrected=design()
        corrected["analyzers"][0]["digest"]="new"
        accept(state,dict(action=action["action"],revision=1,tool="submit_artifact",args={"path":"plan.json"}),
               lambda *a,**k:corrected)
        retry=batch_request(state["job"])
        self.assertEqual(retry["id"],fact["id"])
        self.assertEqual(retry["records"],["research/r0/result.json","research/r1/result.json"])
        self.assertNotIn("configs",retry)

    def test_prebuild_exclusion_cannot_claim_change(self):
        state=fresh()
        complete(state,[6,8])
        test=propose(state,"duration",PROPOSAL)
        action=assign(state,"implementation","duration")
        reply=dict(action=action["action"],revision=1,tool="interpret_result",
                   args=dict(evidence=["research/bound.json"],conclusion="Too small",limitation="Model bound"))
        proof=dict(entry="git-proof",engine="base",
                   bound=dict(maximum=3,method="Measured upper bound",unit="s",observable="mean"))
        with self.assertRaisesRegex(ValueError,"bound"):
            accept(state,reply,lambda *a,**k:proof)
        proof["bound"]["maximum"]=0.2
        accept(state,reply,lambda *a,**k:proof)
        self.assertEqual(state["exclusions"][test["id"]],"git-proof")
        self.assertEqual(state["worker"]["follow_up"],PROPOSAL["if_rejected"])
        self.assertEqual(summary(state)["engine_tests"],0)
        self.assertFalse(summary(state)["closed"])

    def test_failed_build_restores_before_dispatch_and_survives_restart(self):
        study=fresh()
        complete(study,[5,6])
        propose(study,"duration",PROPOSAL)
        admit_design(study,"duration",design("candidate"),"failed")
        base=dict(commit="original",engine="base")
        candidate=dict(commit="abc",engine="candidate")
        study["checkout"]=dict(point="duration",base=base,candidate=candidate)
        calls=[]
        def sandbox(*args,**kwargs):
            if args[1].endswith("research-batch.py"):
                calls.append("build")
                return dict(status="build-failed")
            request=json.loads("".join(args[2:]))
            self.assertEqual(request["operation"],"settle")
            self.assertFalse(request["keep"])
            calls.append("restore")
            return base
        state=dict(study=study)
        for _ in range(3):
            dispatch_next(state,{}, {},sandbox=sandbox,save=lambda s:None,report=lambda *a,**k:None,
                          dispatch=lambda *args:calls.append("dispatch"))
            state=json.loads(json.dumps(state))
        self.assertEqual(calls,["build","restore","dispatch"])
        self.assertEqual(state["study"]["worker"]["follow_up"],PROPOSAL["if_unclear"])
        self.assertEqual(state["study"]["references"],study["references"])

    def test_investigation_handles_baseline_prediction_and_trial_in_one_chat_run(self):
        study=fresh()
        study["inventory"]["duration"].update(provisional=True,use="calibration")
        state=dict(study=study,run_id="one-run")
        initial=assign(study,"baseline","duration")
        initial.update(sent=True,investigate=True)
        replies={}
        published=[]
        def sandbox(*args,**kwargs):
            job=state["study"].get("job")
            if args[1].endswith("research-batch.py"):
                fact,_=measurement(state["study"],[10,10] if job["trial"] else [6,7])
                return dict(status="completed",fact=fact,path=fact["path"])
            req=json.loads("".join(args[2:]))
            op=req["operation"]
            if op=="reply":
                return replies.get(req["action"],{})
            if op=="design_question":
                return {}
            if op=="prepare":
                plan=design()
                if req["kind"]=="calibration":
                    for inp in plan["settings"][0]["inputs"]:
                        inp["sha256"]=digest(inp)
                return plan
            if op=="outcome":
                return measurement(state["study"],[10,10] if job["trial"] else [6,7])[1]
            if op=="snapshot":
                r=req["record"]
                return dict(id=r["owner"],receipt=r["receipt"],evidence_entry="fixture")
            self.fail(op)
        def step():
            return dispatch_next(state,{}, {},sandbox=sandbox,save=lambda s:None,report=lambda *a,**k:None,
                                 dispatch=lambda *args:self.fail("duplicate chat"),publish=published.append)
        self.assertIsNone(step())
        self.assertFalse(state["study"]["repairs"])
        for tool,params in (("submit_artifact",{"path":"a.json"}),
                            ("propose_test",{k:v for k,v in dict(PROPOSAL,kind="calibration").items()
                                             if not k.startswith("if_")}),
                            ("submit_artifact",{"path":"b.json"})):
            action=state["study"]["worker"]["action"]
            replies[action]=dict(action=action,revision=1,tool=tool,args=params,wait=True)
            for _ in range(10):
                ready=step()
                state=json.loads(json.dumps(state))
                if not ready:
                    break
            self.assertEqual(published[-1]["previous"],action)
        self.assertEqual([b.get("phase") for b in published],["hypothesis","design",None])
        self.assertEqual(published[0]["measurement"]["values"],[6,7])
        self.assertTrue(published[-1]["done"])
        self.assertEqual(state["study"]["decisions"][-1]["disposition"],"exploratory-only")
        self.assertEqual(assessment(state["study"],"duration"),"provisional")
        self.assertFalse(summary(state["study"])["closed"])
        self.assertEqual(select(state["study"]),("waiting",None))

    def test_inline_timeout_resumes_same_action_once(self):
        study=fresh()
        current=assign(study,"baseline","duration")
        current.update(sent=True,investigate=True,previous="finished")
        state=dict(study=study,run_id="ended")
        sends=[]
        def tick():
            return dispatch_next(state,{}, {},sandbox=lambda *a,**kw:{},save=lambda s:None,
                                 report=lambda *a,**kw:None,dispatch=lambda *a:sends.append(a))
        self.assertTrue(tick())
        tick()
        self.assertEqual(len(sends),1)
        self.assertEqual(state["study"]["worker"]["action"],current["action"])
        self.assertFalse(state["study"]["repairs"])

    def test_no_submission_at_allocation_end(self):
        state=fresh()
        admit_design(state,"duration",design(),"pilot")
        self.assertEqual(step_job(state,None,None,100),"draining")

    def test_session_store_recovers_original_action(self):
        with TemporaryDirectory() as d:
            store=ExperimentStore(Path(d))
            state=dict(run_id="start",session_id="same",study=fresh())
            sends=[]
            def dispatch(state,event,message):
                sends.append(message)
                store.save(state)
            params=dict(sandbox=None,save=store.save,report=lambda *a,**k:None,dispatch=dispatch)
            dispatch_next(state,{}, {},**params)
            state=store.load()
            self.assertTrue(state["study"]["worker"]["sent"])
            action=state["study"]["worker"]
            def gateway(*a,**k):
                return dict(action=action["action"],revision=1,tool="report_dependency",
                            args=dict(missing="source table",attempted="archive",wake_file="source.txt")) if '"reply"' in a[2] else {}
            params["sandbox"]=gateway
            dispatch_next(state,{}, {},**params)
            self.assertEqual(len(sends),1)
            self.assertIn("duration",store.load()["study"]["waiting"])


class RetrievalTests(unittest.TestCase):
    def test_reject_unrelated_redirects_and_unsafe_urls(self):
        for url in ("http://www.nature.com/x","https://127.0.0.1/x","https://www.nature.com@localhost/x",
                    "https://example.org/x","https://www.nature.com:444/x","https://www.nature.com.evil/x"):
            with self.assertRaises(ValueError):
                paper_sources.get(url,document=True)
        with patch("paper_sources.subprocess.run",return_value=Namespace(returncode=0,stdout=b"302\nhttps://127.0.0.1/")) as call:
            with self.assertRaises(ValueError):
                paper_sources.get("https://www.nature.com/paper",document=True)
            self.assertEqual(call.call_count,1)

    def test_cross_provider_ranking_and_exact_doi(self):
        def fake(provider,query):
            if provider=="OpenAlex":
                raise ValueError("unavailable")
            return [("Howard University Home","10.1234/other","https://example.org",[]),
                    ("Chemotaxis in Escherichia coli","10.1038/239500a0","https://doi.org/10.1038/239500a0",
                     ["http://www.nature.com/articles/239500a0.pdf"])]
        with patch.object(paper_sources,"metadata",side_effect=fake):
            data=paper_sources.search("Howard Berg 10.1038/239500a0 PDF","web")
        self.assertEqual(len(data["records"]),1)
        self.assertEqual(data["records"][0]["doi"],"10.1038/239500a0")
        self.assertEqual(data["records"][0]["fulltext"],["https://www.nature.com/articles/239500a0.pdf"])
        self.assertEqual(data["providers"]["OpenAlex"],"unavailable")
        with patch.object(paper_sources,"get",return_value=(b"[Howard University](https://howard.edu/)","unused")):
            self.assertEqual(list(paper_sources.web_results("Howard Berg Douglas Brown chemotaxis PDF")),[])

    def test_article_identity_and_fallback(self):
        project=dict(source=PROJECT["source"],title="Motion in controlled fields")
        xml=("<article><front><article-meta><article-id pub-id-type='doi'>10.1000/example</article-id>"
             "<title-group><article-title>Motion in controlled fields</article-title></title-group>"
             "</article-meta></front><body><sec><p>"+"Sample result 42. "*70+"</p></sec></body></article>").encode()
        links=["https://www.nature.com/first","https://www.ebi.ac.uk/second"]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(paper_sources,"search",return_value=dict(records=[dict(fulltext=links)],providers={})), \
                 patch.object(paper_sources,"get",side_effect=[(b"<html>login</html>",links[0]),(xml,links[1])]):
                report=paper_sources.recover(project,root)
            self.assertEqual(report["receipt"]["url"],links[1])
            path,page=next(iter(report["receipt"]["pages"].items()))
            self.assertEqual(page["sha256"],hashlib.sha256((root/Path(path).name).read_bytes()).hexdigest())
            self.assertEqual(page["method"],"xml")
            for wrong in (dict(project,source="10.1001/other"),dict(project,title="Another paper entirely")):
                with self.assertRaises(ValueError):
                    paper_sources.extract(xml,links[1],wrong,root)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace=Path(tmp.name).resolve()
        self.root=self.workspace/"research"
        self.root.mkdir()
        self.enterContext(chdir(self.workspace))
        for file in ("study_worker.py","study_protocol.py","benchmark_scoring.py","decision_evidence.py",
                     "research_ids.py","run-verified-cuda.py","research-batch.py"):
            shutil.copyfile(RECIPE/file,self.root/file)
        subprocess.run(["git","init","-q"],check=True)
        subprocess.run(["git","-c","user.name=Test","-c","user.email=test@example.com","commit","-qm",
                        "fixture","--allow-empty"],check=True)
        (self.workspace/"src/core").mkdir(parents=True)
        (self.workspace/"src/core/model.h").write_text("// test engine")
        (self.workspace/"Makefile").write_text("project_gpu:\n")
        # External test double. No real simulation or device claim.
        exe=self.workspace/"project_gpu"
        exe.write_text('#!/bin/sh\nset -eu\necho run >> launches\nmkdir -p "$3"\necho 10 > "$3/output1.json"\n')
        exe.chmod(0o700)
        self.handle=runpy.run_path(str(self.root/"study_worker.py"))["handle"]

    def io(self,operation,**values):
        return self.handle(dict(operation=operation,**values))

    def submit(self,req,release=False):
        cmd=[sys.executable,str(self.root/"research-batch.py")]
        if release:
            cmd.append("--release")
        return json.loads(subprocess.check_output([*cmd,json.dumps(req)],text=True,timeout=20))

    def test_git_restore_preserves_dirty_baseline_index_and_candidate(self):
        model=self.workspace/"src/core/model.h"
        note=self.workspace/"note.txt"
        note.write_text("staged")
        subprocess.run(["git","add","note.txt"],check=True)
        note.write_text("unstaged")
        base=self.io("checkpoint")
        test=self.workspace/"tests/cpp/test_candidate.cpp"
        test.parent.mkdir(parents=True)
        test.write_text("// trial")
        model.write_text("// change")
        candidate=self.io("checkpoint")
        args=dict(base=base,candidate=candidate)
        self.assertEqual(self.io("settle",**args,keep=True),candidate)
        self.assertEqual(model.read_text(),"// change")
        model.write_text("// later edit")
        with self.assertRaisesRegex(ValueError,"changed after"):
            self.io("settle",**args,keep=False)
        self.assertEqual(model.read_text(),"// later edit")
        model.write_text("// change")
        for _ in range(2):
            self.assertEqual(self.io("settle",**args,keep=False),base)
        self.assertFalse(test.exists())
        self.assertEqual(model.read_text(),"// test engine")
        self.assertEqual(note.read_text(),"unstaged")
        self.assertEqual(subprocess.check_output(["git","show",":note.txt"]),b"staged")
        saved=candidate["commit"]+":tests/cpp/test_candidate.cpp"
        self.assertEqual(subprocess.check_output(["git","show",saved]),b"// trial")

    def test_intake_grid_multiple_reductions_duplicate_delivery_and_release(self):
        state=new_study(PROJECT)
        action=assign(state,"intake","inventory")
        (self.root/"source.txt").write_text("Mean duration 10 s")
        page=dict(method="xml",number=1,sha256=hashlib.sha256(b"Mean duration 10 s").hexdigest())
        state["access"]=dict(receipt=dict(source=PROJECT["source"],sha256="c"*64,
                                         pages={"research/source.txt":page}))
        doc=dict(source=PROJECT["source"],points={"duration":dict(TARGET,document="research/source.txt",
                                                                  excerpt="Mean duration 10 s")})
        doc["points"]["paired"]=dict(doc["points"]["duration"],claim="second")
        (self.root/"inventory.json").write_text(json.dumps(doc))
        accept(state,dict(action=action["action"],revision=0,tool="cite_source",
                          args={"path":"research/inventory.json","reason":"orig"}),self.io)
        self.assertEqual(select(state),("baseline","duration"))
        action=assign(state,"baseline","duration")
        (self.root/"input.yaml").write_text("options: {seed: 1}\nfield: {control: 10}\n")
        (self.root/"fixture.json").write_text("10")
        expected=dict(value=10,n=1,observable="mean",unit="s",estimator="mean-v1",uncertainty="fixture")
        analyzers=[]
        for n in range(2):
            name=f"analyze{n}.py"
            (self.root/name).write_text("import sys,json,pathlib\n"
                "p=pathlib.Path(sys.argv[1])\n"
                "file=p/('fixture.json' if sys.argv[2]=='fixture' else 'output1.json')\n"
                f"print(json.dumps(dict({expected!r},value=json.loads(file.read_text()))))\n# {n}\n")
            analyzers.append(dict(script="research/"+name,fixture="research/fixture.json",expected=expected))
        analyzers[1]["point"]="paired"
        plan=dict(template="research/input.yaml",analyzers=analyzers,seconds=30,output_gib=0.001,
                  release_after_reduction=True)
        (self.root/"plan.json").write_text(json.dumps(plan))
        accept(state,dict(action=action["action"],revision=1,tool="submit_artifact",
                          args=dict(path="research/plan.json")),self.io)
        initial=deepcopy(state)
        self.assertEqual(step_job(state,self.io,self.submit,180),"waiting-for-batch")
        # Simulate a crash after submit but before the state update.
        state=initial
        deadline=time.monotonic()+30
        while state.get("job") and time.monotonic()<deadline:
            status=step_job(state,self.io,self.submit,180)
            if status=="waiting-for-batch":
                time.sleep(0.1)
        self.assertIsNone(state.get("job"))
        self.assertEqual(summary(state)["closed"],["curve","second"])
        self.assertEqual(len(state["observations"]),2)
        self.assertEqual(len(state["attempts"]),2)
        self.assertEqual((self.workspace/"launches").read_text().splitlines(),["run","run"])
        self.assertFalse(list((self.workspace/"build/runs").glob("*/output1.json")))
        self.assertTrue(runpy.run_path(str(self.root/"decision_evidence.py"))["verify"]()["entries"]>=5)

    def test_archived_cases_replay_without_booting_a_worker(self):
        ledger=runpy.run_path(str(self.root/"decision_evidence.py"))
        for key in CASES:
            token=hashlib.sha256(json.dumps([key,"probe"]).encode()).hexdigest()[:24]
            folder=self.root/"batches"/("batch-"+token)
            folder.mkdir(parents=True)
            record=self.root/(folder.name+"-01")
            record.mkdir()
            path=str(folder.relative_to(self.root))
            (record/"result.json").write_text(json.dumps(dict(work_id=key,simulation_exit=0,status="passed")))
            (folder/"analysis-01.json").write_text('{"sample_count":10}')
            (folder/"request.json").write_text(json.dumps(dict(id=key,batch="probe",benchmark=METRIC,
                 configs=["test.yaml"],analyzer="measure.py")))
            attempt=dict(record=record.name+"/result.json",config="test.yaml",status="passed",
                         analysis=dict(exit=0,path=path+"/analysis-01.json"))
            (folder/"result.json").write_text(json.dumps(dict(status="completed",work_id=key,
                                                    batch="probe",attempts=[attempt])))
            ledger["batch_fact"](path+"/result.json",archive=True)
        archive=self.workspace/"six.bundle"
        subprocess.run(["git","bundle","create",str(archive),"refs/reproduction/evidence"],check=True)
        snapshot=from_bundle(archive)
        self.assertEqual(replay(snapshot)["archived_observations"],6)
        self.assertFalse((self.workspace/"launches").exists())

    def test_large_study_payload_crosses_relay_without_large_exec_request(self):
        with patch.dict(os.environ, ARC_OPENCLAW_BASE=str(self.workspace)):
            sandbox=runpy.run_path(str(RECIPE/"visible-work-loop.py"))["sandbox"]
        payload=["x"*23000, "μ"*12000, "quotes' and spaces"]
        invoke=subprocess.check_output
        def relay(cmd,**kwargs):
            self.assertLess(len(json.dumps(cmd)),24000)
            start=cmd.index("/usr/bin/python3.12")
            return invoke([sys.executable,*cmd[start+1:]],**kwargs)
        with patch.object(subprocess,"check_output",side_effect=relay):
            actual=sandbox("/usr/bin/python3.12","-c","import json,sys; print(json.dumps(sys.argv[1:]))",*payload)
        self.assertEqual(actual,payload)

    def test_structured_bootstrap_and_resume_share_one_session(self):
        self.enterContext(patch.dict(os.environ, ARC_OPENCLAW_BASE=str(self.workspace),
                                     ARC_OPENCLAW_SANDBOX="fixture",ARC_STUDY_MODE="structured"))
        init=runpy.run_path(str(RECIPE/"visible-work-loop.py"))["initialize"]
        env=init.__globals__
        calls=[]
        def gateway(method,params):
            calls.append(method)
            if method=="sessions.create":
                return {}
            if method=="chat.history":
                return {"sessionId":"stable"}
            if method=="chat.send":
                return {"runId":params["idempotencyKey"]}
            self.fail(method)
        def sandbox(*args,**kwargs):
            if args[2]==env["INITIALIZE_SANDBOX"]:
                _,files=json.loads("".join(args[3:]))
                self.assertIn("research/study_worker.py",files.keys())
                self.assertNotIn("research/handoff.json",files)
            return dict(mode="ready",goal=1,handoff=2,wake=0)
        env.update(call=gateway,sandbox=sandbox,BACKUP_TIME=0,ALLOCATION_END=0)
        args=Namespace(init="pilot",title="Example",source=PROJECT["source"],revision="f"*40,gpu_uuid="fake")
        state=init(args)
        self.assertEqual(state["study"]["worker"]["phase"],"intake")
        self.assertEqual(state["session_id"],"stable")
        self.assertEqual(init(args)["run_id"],state["run_id"])
        self.assertEqual(calls,["sessions.create","chat.history","chat.send"])

    def test_plugin_uses_current_action_and_refuses_overwrites(self):
        node = """
import assert from 'node:assert/strict';
import {writeFileSync,readFileSync} from 'node:fs';
const {submit, registerStudy, continuation}=await import(process.argv[1]);
const brief={action:'b'.repeat(24),revision:4,allowed:['submit_artifact']};
writeFileSync('current-work.json',JSON.stringify(brief));
assert.throws(()=>submit('.', 'cite_source', {}));
const args={path:'research/design.json'};
submit('.', 'submit_artifact', args);
submit('.', 'submit_artifact', args);
assert.throws(()=>submit('.', 'submit_artifact', {path:'different'}));
assert.equal(JSON.parse(readFileSync('reply-'+brief.action+'.json')).revision,4);
brief.action='c'.repeat(24);
brief.allowed=['propose_test'];
writeFileSync('current-work.json',JSON.stringify(brief));
const proposal={kind:'engine',mechanism:'m',prediction:'p',rival:'r',alternative:'a',
  direction:'increase',min_effect:1,if_supported:{tool:'propose_test',instruction:'follow'},
  if_rejected:{tool:'cite_source',instruction:'check'},if_unclear:{tool:'interpret_result',instruction:'inspect'}};
assert.throws(()=>submit('.', 'propose_test', {...proposal,if_supported:'shell'}));
assert.throws(()=>submit('.', 'propose_test', {...proposal,if_unclear:{tool:'exec',instruction:'cmd'}}));
submit('.', 'propose_test',proposal);
assert.deepEqual(JSON.parse(readFileSync('reply-'+brief.action+'.json')).args,proposal);
const tools={};
registerStudy({registerTool(tool){tools[tool.name]=tool;}},'.');
brief.investigate=true;
brief.action='d'.repeat(24);
writeFileSync('current-work.json',JSON.stringify(brief));
const {if_supported,if_rejected,if_unclear,...short}=proposal;
const pending=tools.propose_test.execute('test',short);
assert.equal(JSON.parse(readFileSync('reply-'+brief.action+'.json')).wait,true);
writeFileSync('current-work.json',JSON.stringify({previous:brief.action,action:'e'.repeat(24),phase:'implementation'}));
assert.match((await pending).content[0].text,/Continue now.*implementation/);
writeFileSync('current-work.json',JSON.stringify({previous:'stale',action:'e'.repeat(24)}));
assert.match((await continuation('.',brief)).content[0].text,/without resubmitting/);
"""
        subprocess.run(["node","--input-type=module","-e",node,(RECIPE/"arc-research/study.mjs").as_uri()],check=True)

    def test_launcher_never_submits_during_dry_run(self):
        launch=RECIPE/"launch-arc-reproduction.sh"
        for opts in (["--structured"],[]):
            result=json.loads(subprocess.check_output(["bash",launch,*opts,"--dry-run","trial",
                                                       "Test paper","10.1000/test"],text=True))
            self.assertEqual(result.get("controller","legacy"),"structured")

    def test_resume_requires_one_pinned_study(self):
        launch=RECIPE/"launch-arc-reproduction.sh"
        command=["bash",launch,"--dry-run","--resume","123","--days","2"]
        paper=["trial","Test paper","10.1000/test"]
        request=json.loads(subprocess.check_output([*command,*paper,"a"*40]))
        self.assertEqual(request["resume_job"],"123")
        self.assertEqual(request["controller"],"structured")
        self.assertEqual(request["duration"],"2-00:00:00")
        for args in (paper,[*paper,"refs/heads/main"],["--smoke",*paper,"a"*40]):
            with self.subTest(args=args):
                failed=subprocess.run([*command,*args],capture_output=True)
                self.assertNotEqual(failed.returncode,0)


if __name__=="__main__":
    unittest.main()
