"""Recover a structured study from its Git evidence inside the new sandbox."""
import json
from pathlib import Path
import re
import runpy
import sys

from study_protocol import SOURCE_LIMIT, bind_sources, case_id, digest, freeze, new_study, require
from study_worker import ROOT, ledger, materialize, sha, store


def restore(project, job):
    api=ledger()
    git=api["git"]
    head=git("rev-parse",api["REF"]).decode().strip()
    require(git("rev-parse","HEAD").decode().strip()==project["revision"],"Wrong checkout revision")
    paths=git("log","--reverse","--no-renames","--format=","--name-only","--diff-filter=A",
              head,"--","*/decision.json").decode().splitlines()
    entries={}
    results=[]
    files={}
    inventory=None
    for path in filter(None,paths):
        key=path.split("/")[0]
        item=api["verify_entry"](head,key)
        entries[key]=item
        for name in item["artifacts"]:
            if not re.fullmatch(r"research/[A-Za-z0-9][A-Za-z0-9_.-]*\.(json|yaml|yml|txt|csv|tsv|md|py)",name):
                continue
            filename=Path(name).name
            if filename in {"current-work.json","study-guide.md","handoff.json","paper-benchmarks.json"} or filename.startswith("reply-"):
                continue
            if filename.endswith(".py") and item["status"]!="estimator":
                continue
            # A script may have several revisions. Compare local files with the last one below.
            files[filename]=key
            if item["status"]=="inventory" and filename.endswith(".json"):
                inventory=filename
            if item["status"]=="decide" and re.fullmatch(r"result-[0-9a-f]{64}\.json",filename):
                results.append((key,filename))
    require(inventory and results,"Backup has no structured inventory or measurements")
    def read(key,name):
        require(name in entries[key]["artifacts"],"Missing evidence file")
        return git("show",head+":"+key+"/"+name)
    doc=json.loads(read(files[inventory],"research/"+inventory))
    require(doc["source"]==project["source"],"Backup belongs to another paper")
    for name,key in files.items():
        data=read(key,"research/"+name)
        target=ROOT/name
        require(not target.is_symlink() and (not target.exists() or target.read_bytes()==data),
                "Refusing to overwrite "+name)
        store(name,data)
    study=new_study(project)
    points=doc["points"]
    for row in points.values():
        name=row["document"]
        require(name.startswith("research/") and Path(name).parent==Path("research"),
                "Expected a source record under research")
        data=read(files[Path(name).name],name)
        require(row["excerpt"] in data.decode(),"Excerpt missing from source record")
        row["document_hash"]=sha(data)
        row["source_hash"]=digest([row["document_hash"],row["locator"],row["excerpt"]])
    bind_sources(study,points)
    freeze(study,points,doc["source"])
    engine=runpy.run_path(str(ROOT/"run-verified-cuda.py"))["engine_source"](Path.cwd())
    for entry,name in results:
        item=entries[entry]
        row=json.loads(read(entry,"research/"+name))
        point=row["point"]
        require(row["source"]==project["source"] and item["id"]==row["owner"] and
                row["receipt"]==item["batch_receipt"] and point==item["benchmark"] and
                all(source in entries for source in row["sources"]), "Unbound measurement")
        ref=digest([row["point_hash"],row["conditions"],row["engine"],[a["digest"] for a in row["analyzers"]]])
        trial=row.get("trial") or {}
        row["proof"]=dict(id=row["owner"],analysis=name,receipt=row["receipt"],evidence_entry=entry,
                          sha256=item["artifacts"]["research/"+name])
        study["observations"][ref]=row
        old=study["observations"].get(trial.get("baseline"))
        decision=dict(point=point,family=trial.get("kind","baseline"),outcome=row["outcome"],measurement=ref,
                      before=old and old["error"],after=row["error"],values=row["values"],
                      improved=False,limitations=row["limitations"],archived=True)
        if trial:
            decision.update(test=trial["id"],mechanism=trial["mechanism"])
            if row["outcome"]=="rejected":
                study["exclusions"][trial["id"]]=ref
        elif (point in points and row["point_hash"]==case_id(study,point) and row["engine"]==engine
              and row["protocol"]==points[point] and SOURCE_LIMIT in row["limitations"]):
            restore_inputs(row,entries,read)
            study["references"][point]=ref
        study["decisions"].append(decision)
    study["resume"]=dict(job=job,commit=head,entries=len(entries),records=len(results),
                         baselines=len(study["references"]))
    study["events"].append(dict(kind="resumed",**study["resume"]))
    return study


def restore_inputs(row,entries,read):
    import yaml
    design=row["design"]
    plan=next(json.loads(read(design,name)) for name in entries[design]["artifacts"] if name.endswith(".json"))
    template=yaml.safe_load(read(design,plan["template"]))
    for analyzer in row["analyzers"]:
        path=Path(analyzer["script"])
        require(path.parent==Path("research") and sha((ROOT/path.name).read_bytes())==analyzer["digest"],
                "Baseline analyzer changed: "+str(path))
    for model,inp in zip(materialize(row["protocol"],template,row["parameters"]),row["runner_inputs"],strict=True):
        data=json.dumps(model,sort_keys=True,allow_nan=False).encode()
        name="study-"+sha(data)+".yaml"
        require(inp["sha256"]==sha(data) and inp["config"]=="research/"+name,"Baseline configuration changed")
        store(name,data)


if __name__=="__main__":
    print(json.dumps(restore(json.loads(sys.argv[1]),sys.argv[2]),allow_nan=False))
