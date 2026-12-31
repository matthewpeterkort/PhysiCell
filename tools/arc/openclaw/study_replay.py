#!/usr/bin/env python3
"""Reconstruct the six archived measurement cases without OpenClaw, Slurm or CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from decision_evidence import REF, entry_key
from study_protocol import replay_case, require

CASES = tuple("pr76-figure5-aspartate-" + suffix for suffix in (
    "g0-C10000", "spread0-C1000", "adopted-C0.05", "adopted-C10-multiseed",
    "adopted-C100-multiseed", "adopted-C10000-multiseed"))
METRIC = "figure5-aspartate-homogeneous-response"


def restore_batch(entry, raw, read):
    row = json.loads(raw)
    require(entry_key(row["id"],raw)==entry, "Evidence manifest digest changed")
    files = {}
    for path, expected in row["artifacts"].items():
        data = read(path)
        require(hashlib.sha256(data).hexdigest()==expected, "Changed reduction or receipt")
        files[path]=json.loads(data)
    path = row["batch_receipt"]
    folder = "research/"+str(Path(path).parent)
    result,request = files["research/"+path],files[folder+"/request.json"]
    require(row["id"]==result["work_id"]==request["id"] and row["benchmark"]==METRIC==request["benchmark"]
            and result["status"]=="completed" and result["batch"]==request["batch"]
            and len(result["attempts"])==len(request["configs"])>0, "Unrelated or incomplete batch")
    runs=[]
    for n,attempt in enumerate(result["attempts"],1):
        measurement = f"{folder}/analysis-{n:02d}.json"
        require(attempt["analysis"]["exit"]==0 and "research/"+attempt["analysis"]["path"]==measurement
                and attempt["status"] in ("passed","reused") and attempt["config"]==request["configs"][n-1]
                and files[measurement], "Unverified measurement")
        runs.append(dict(analysis=row["artifacts"][measurement]))
    return dict(id=row["id"],benchmark=METRIC,batch=request["batch"],path=path,status="completed",
                evidence_entry=entry,runs=runs)


def from_bundle(bundle):
    records={}
    with tempfile.TemporaryDirectory() as scratch:
        def git(*args):
            return subprocess.check_output(["git","-c","core.hooksPath=/dev/null",*args],
                                           cwd=scratch,timeout=120)
        git("init","-q","--bare")
        git("fetch","--quiet","--no-tags",str(bundle.resolve()),f"{REF}:{REF}")
        for entry in git("ls-tree","--name-only",REF).decode().splitlines():
            raw = git("show",f"{REF}:{entry}/decision.json")
            item=json.loads(raw)
            if (item.get("id") in CASES and item.get("status")=="observed"
                    and item.get("result_kind")=="completed"):
                batch=restore_batch(entry,raw,lambda name:git("show",f"{REF}:{entry}/{name}"))
                records.setdefault(batch["id"],[]).append(batch)
    return records


def replay(records):
    # Only batch data is archival. Old model payloads were not part of Git backup.
    seen={}
    for case in CASES:
        batches=records.get(case,[])
        require(len(batches)==1, f"{case}: expected one unambiguous completed observation")
        batch=batches[0]
        simulated=dict(id=case,benchmark=METRIC,baseline_finished=True,baseline_point="unmapped",
                       batch_receipt=batch["path"],receipts={batch["batch"]:batch})
        view=dict(states={METRIC:"open"},gaps={METRIC:{"unmeasured":["unmapped"]}})
        result=replay_case(dict(task=simulated,benchmarks=view))
        require(result.get("state")=="measured" and not result["paper_credit"],"Unexpected promotion")
        require(result["observation"] not in seen,"Observation assigned twice")
        seen[result["observation"]]=case
    return dict(reconstructed_handoffs=True,archived_observations=len(seen),cases=list(seen.values()),
                interpretation_missing=len(seen),paper_matches=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle",type=Path,required=True)
    print(json.dumps(replay(from_bundle(cli.parse_args().bundle)),indent=2))
