"""Transactional experiment records for a single allocation. Only the host controller writes them."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time


SCHEMA = """
CREATE TABLE IF NOT EXISTS controller(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    generation INTEGER NOT NULL, session TEXT NOT NULL,
    transport TEXT NOT NULL, scheduler TEXT, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments(
    id TEXT PRIMARY KEY, benchmark TEXT NOT NULL, question TEXT, criterion TEXT,
    phase TEXT NOT NULL CHECK(phase IN ('ready','active','waiting','decided','retired')),
    position INTEGER NOT NULL, details TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS single_active ON experiments(phase) WHERE phase='active';
CREATE TABLE IF NOT EXISTS prerequisites(
    owner TEXT REFERENCES experiments(id), position INTEGER NOT NULL, reference TEXT NOT NULL,
    target TEXT REFERENCES experiments(id), PRIMARY KEY(owner,position), CHECK(owner<>target)
);
CREATE TABLE IF NOT EXISTS waits(
    owner TEXT PRIMARY KEY REFERENCES experiments(id),
    kind TEXT NOT NULL CHECK(kind IN ('file','experiment')), reference TEXT NOT NULL,
    target TEXT REFERENCES experiments(id), stamp INTEGER,
    CHECK ((kind='experiment')=(target IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS conclusions(
    experiment TEXT PRIMARY KEY REFERENCES experiments(id), verdict TEXT,
    recorded REAL, evidence_entry TEXT, outcome TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batches(
    experiment TEXT REFERENCES experiments(id), name TEXT NOT NULL, request TEXT,
    status TEXT NOT NULL, receipt TEXT, evidence_entry TEXT, facts TEXT,
    PRIMARY KEY(experiment,name)
);
CREATE TABLE IF NOT EXISTS evidence_names(
    reference TEXT, owner TEXT REFERENCES experiments(id), entry TEXT NOT NULL,
    digest TEXT NOT NULL, PRIMARY KEY(reference,owner)
);
CREATE TABLE IF NOT EXISTS benchmarks(
    name TEXT PRIMARY KEY, state TEXT NOT NULL, score TEXT NOT NULL,
    targets TEXT NOT NULL, panel TEXT NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS transitions(
    sequence INTEGER PRIMARY KEY, generation INTEGER NOT NULL, experiment TEXT,
    previous TEXT, phase TEXT NOT NULL, recorded REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS deliveries(
    run_id TEXT PRIMARY KEY, session TEXT NOT NULL, experiment TEXT,
    payload TEXT NOT NULL, brief TEXT, pending INTEGER NOT NULL, created REAL NOT NULL
);
"""
GROUPS = (("decided", "decided"), ("deferred", "waiting"), ("ready", "ready"), ("active", "active"))
CONCLUSION = {"verdict", "action_taken", "decided_at", "evidence", "artifacts", "panel_change",
              "metric_state", "score_after", "retention", "resolved_gap"}
TASK_FIELDS = {"id", "benchmark", "decision", "criterion", "requires", "dependency", "dependency_stamp",
               "dependency_kind", "receipts"}
QUEUE_FIELDS = {k for k, _ in GROUPS} | {"last_decision", "evidence_names"}
DELIVERY_FIELDS = {"payload", "brief", "needs_send"}


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def tasks(queue):
    for bucket, phase in GROUPS:
        group = queue.get(bucket)
        if not group:
            continue
        entries = [group] if bucket == "active" else group if bucket == "ready" else group.values()
        for position, task in enumerate(entries):
            yield phase, position, task


def _save_batch(db, key, name, request=None, result=None):
    prior = db.execute("SELECT request,facts,status FROM batches WHERE experiment=? AND name=?", (key, name)).fetchone()
    if request and prior and prior[2] in ("invalid-request", "needs-space") and not prior[1]:
        # Preflight never created a manifest. A corrected request can reuse this name.
        db.execute("UPDATE batches SET request=?, status='pending' WHERE experiment=? AND name=?",
                   (encode(request), key, name))
        return
    if prior and request and prior[0] and json.loads(prior[0]) != request:
        raise ValueError(f"Batch {name} already has a different request")
    if prior and prior[1] and result and json.loads(prior[1]) != result:
        raise ValueError(f"Recorded batch {name} changed")
    result = result or {}
    db.execute("""INSERT INTO batches VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(experiment,name) DO UPDATE SET
                  request=coalesce(batches.request,excluded.request),
                  status=excluded.status,receipt=excluded.receipt,
                  evidence_entry=excluded.evidence_entry,facts=excluded.facts
                WHERE batches.facts IS NULL AND excluded.facts IS NOT NULL""",
               (key, name, encode(request) if request else None, result.get("status", "pending"),
                result.get("path"), result.get("evidence_entry"), encode(result) if result else None))


def _save_experiments(db, work, generation, now):
    rows = list(tasks(work))
    keys = {item["id"] for _, _, item in rows}
    if len(keys) != len(rows):
        raise ValueError("An experiment cannot occupy two queue positions")
    old = dict(db.execute("SELECT id,phase FROM experiments WHERE phase <> 'retired'"))
    for key in old.keys() - keys:
        db.execute("UPDATE experiments SET phase='retired' WHERE id=?", (key,))
    for phase, position, item in rows:
        key = item["id"]
        if old.get(key) == "decided" and phase == "decided":
            # Accepted experiments are immutable. Their order survives a restart.
            continue
        fields = TASK_FIELDS | CONCLUSION if phase == "decided" else TASK_FIELDS
        data = {k: v for k, v in item.items() if k not in fields}
        db.execute("""INSERT INTO experiments VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET phase=excluded.phase,position=excluded.position,
                  details=excluded.details
                WHERE (phase,position,details)<>(excluded.phase,excluded.position,excluded.details)""",
                   (key, item["benchmark"], item.get("decision"), item.get("criterion"),
                    phase, position, encode(data)))
        if old.get(key) != phase:
            db.execute("""INSERT INTO transitions(generation,experiment,previous,phase,recorded)
                          VALUES(?,?,?,?,?)""", (generation, key, old.get(key), phase, now))
        if phase == "decided":
            result = {k: v for k, v in item.items() if k in CONCLUSION}
            db.execute("INSERT OR REPLACE INTO conclusions VALUES(?,?,?,?,?)",
                       (key, item.get("verdict"), item.get("decided_at"),
                        (item.get("evidence") or {}).get("entry"), encode(result)))
        for name, result in item.get("receipts", {}).items():
            _save_batch(db, key, name, result=result)
    # Insert all experiments before their edges. Forward references within a plan are legal.
    for phase, _, item in rows:
        key = item["id"]
        if old.get(key) == phase == "decided":
            continue
        refs = [(n, ref, ref if ref in keys else None) for n, ref in enumerate(item.get("requires", []))]
        if refs != db.execute("SELECT position,reference,target FROM prerequisites WHERE owner=? ORDER BY position",
                              (key,)).fetchall():
            db.execute("DELETE FROM prerequisites WHERE owner=?", (key,))
            db.executemany("INSERT INTO prerequisites VALUES(?,?,?,?)", [(key, *ref) for ref in refs])
        dep = item.get("dependency")
        if dep:
            kind = item.get("dependency_kind") or ("experiment" if dep in keys else "file")
            db.execute("""INSERT INTO waits VALUES(?,?,?,?,?) ON CONFLICT(owner) DO UPDATE SET
                          kind=excluded.kind,reference=excluded.reference,target=excluded.target,stamp=excluded.stamp
                          WHERE kind<>excluded.kind OR reference<>excluded.reference OR stamp IS NOT excluded.stamp""",
                       (key, kind, dep, dep if kind == "experiment" else None, item.get("dependency_stamp")))
        else:
            db.execute("DELETE FROM waits WHERE owner=?", (key,))
        request = item.get("request") if item.get("batch_status") else None
        if phase == "active" and work.get("batch"):
            request = work["batch"]
        rejected = item.get("rejected_request")
        if request and isinstance(request.get("batch"), str):
            _save_batch(db, key, request["batch"], request=request)
        if request and (item.get("batch_status") == "invalid-request" or item.get("gate") == "space"
                        or (phase == "active" and work.get("space_review"))):
            status = "invalid-request" if item.get("batch_status") == "invalid-request" else "needs-space"
            if isinstance(request.get("batch"), str):
                db.execute("UPDATE batches SET status=? WHERE experiment=? AND name=? AND facts IS NULL",
                           (status, key, request["batch"]))
        if rejected and not request and isinstance(rejected.get("batch"), str):
            db.execute("UPDATE batches SET status='invalid-request' WHERE experiment=? AND name=? AND facts IS NULL",
                       (key, rejected["batch"]))
    for ref, owners in work.get("evidence_names", {}).items():
        for key, proof in owners.items():
            if key in keys:
                db.execute("INSERT OR IGNORE INTO evidence_names VALUES(?,?,?,?)",
                           (ref, key, proof["entry"], proof["digest"]))


def _load_experiments(db, work):
    work.update(ready=[], deferred={}, active=None, decided={}, evidence_names={})
    records = {}
    for key, metric, question, criterion, phase, data in db.execute(
            "SELECT id,benchmark,question,criterion,phase,details FROM experiments WHERE phase<>'retired' ORDER BY position"):
        item = dict(json.loads(data), id=key, benchmark=metric)
        if question is not None:
            item["decision"] = question
        if criterion is not None:
            item["criterion"] = criterion
        records[key] = item
        if phase == "active":
            work["active"] = item
        elif phase == "ready":
            work["ready"].append(item)
        else:
            work["decided" if phase == "decided" else "deferred"][key] = item
    for key, data in db.execute("SELECT experiment,outcome FROM conclusions"):
        if key in work["decided"]:
            records[key].update(json.loads(data))
    for owner, ref in db.execute("SELECT owner,reference FROM prerequisites ORDER BY owner,position"):
        if owner in records:
            records[owner].setdefault("requires", []).append(ref)
    for key, kind, name, stamp in db.execute("SELECT owner,kind,reference,stamp FROM waits"):
        if key in records:
            records[key].update(dependency=name, dependency_kind=kind, dependency_stamp=stamp or 0)
    for owner, name, facts in db.execute("SELECT experiment,name,facts FROM batches WHERE facts IS NOT NULL"):
        if owner in records:
            records[owner].setdefault("receipts", {})[name] = json.loads(facts)
    for ref, owner, entry, digest in db.execute("SELECT * FROM evidence_names"):
        if owner in work["decided"]:
            work["evidence_names"].setdefault(ref, {})[owner] = {"entry": entry, "digest": digest}
    work["last_decision"] = next(reversed(work["decided"].values()), None)
    return work


class ExperimentStore:
    """One host writer. Save the action and its outbox entry before invoking an external service."""

    def __init__(self, directory):
        self.path = Path(directory) / "experiments.sqlite3"

    def connect(self, *, readonly=False):
        if readonly:
            return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=10)
        if self.path.is_symlink():
            raise ValueError("Unsafe experiment database location")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nPRAGMA user_version=1;\nCOMMIT;")
        elif version != 1:
            db.close()
            raise ValueError(f"Unsupported experiment database version {version}")
        return db

    def progress(self, now=None):
        """Measure scientific changes separately from GPU and chat activity."""
        now = time.time() if now is None else now
        result = {}
        with closing(self.connect(readonly=True)) as db:
            db.execute("BEGIN")
            rows = db.execute("""SELECT c.recorded,c.outcome,e.details FROM conclusions c
                JOIN experiments e ON e.id=c.experiment
                WHERE c.evidence_entry IS NOT NULL AND c.recorded BETWEEN ? AND ?""", (now - 86400, now))
            decisions = [(stamp, json.loads(outcome), json.loads(details)) for stamp, outcome, details in rows]
            batches = [json.loads(facts) for (facts,) in db.execute(
                "SELECT facts FROM batches WHERE status='completed' AND facts IS NOT NULL")]
        for name, hours in (("last_hour", 1), ("last_24h", 24)):
            since = now - hours * 3600
            window = [(outcome, details) for stamp, outcome, details in decisions if stamp >= since]
            completed = [batch for batch in batches if since <= (batch.get("finished") or 0) <= now]
            changes = [row.get("panel_change") or {} for row, _ in window]
            trials = [data for _, data in window if data.get("engine_trial")]
            result[name] = dict(
                completed_batches=len(completed),
                fresh_runs_in_batches=sum(run["status"] == "passed" for batch in completed for run in batch["runs"]),
                archived_decisions=len(window),
                improved_panels=sum(c.get("status") == "improved" for c in changes),
                unchanged_panels=sum(c.get("status") == "unchanged" for c in changes),
                points_entered_tolerance=sum(c.get("entered", 0) for c in changes if not c.get("lost")),
                points_left_tolerance=sum(c.get("left", 0) for c in changes if not c.get("lost")),
                gaps_resolved=sum(bool(row.get("resolved_gap")) for row, _ in window),
                provisional_findings=sum(bool(data.get("provisional_result")) for _, data in window),
                ruled_out_by_analysis=sum(data.get("engine_result") == "ruled-out-by-analysis" for _, data in window),
                tested_engine_changes=len(trials),
                closer_engine_trials=sum((t.get("comparison") or {}).get("direction") == "closer" for t in trials),
            )
        return result

    def benchmark_baselines(self):
        if not self.path.exists() or not self.path.stat().st_size:
            return {}
        with closing(self.connect(readonly=True)) as db:
            return {name: {"points": (json.loads(score) or {}).get("points", 0),
                           "targets": json.loads(targets),
                           "counts": {k: row.get("count", 0) for k, row in json.loads(panel).items()}}
                    for name, score, targets, panel in db.execute(
                        "SELECT name,score,targets,panel FROM benchmarks")}

    def load(self):
        if not self.path.exists() or not self.path.stat().st_size:
            return None
        with closing(self.connect(readonly=True)) as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ValueError("Unsupported experiment database")
            row = db.execute("SELECT generation,session,transport,scheduler FROM controller").fetchone()
            if not row:
                return None
            generation, session, transport, scheduler = row
            state = dict(json.loads(transport), session_id=session, generation=generation)
            if scheduler is not None:
                state["work_queue"] = _load_experiments(db, json.loads(scheduler))
            delivery = db.execute("SELECT payload,brief,pending FROM deliveries WHERE run_id=?",
                                  (state.get("run_id"),)).fetchone()
            if delivery:
                state.update(payload=json.loads(delivery[0]), needs_send=bool(delivery[2]))
                if delivery[1]:
                    state["brief"] = json.loads(delivery[1])
            return state

    def save(self, state):
        work = state.get("work_queue")
        transport = {k: v for k, v in state.items()
                     if k not in DELIVERY_FIELDS | {"work_queue", "session_id", "generation"}}
        scheduler = None if work is None else encode({k: v for k, v in work.items() if k not in QUEUE_FIELDS})
        session = state["session_id"]
        generation = state.get("generation", 0) + 1
        now = time.time()
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT generation,session FROM controller").fetchone()
            if (current or (0, session)) != (generation - 1, session):
                raise ValueError("Refusing a stale controller generation or a different OpenClaw session")
            if work is not None:
                _save_experiments(db, work, generation, now)
            if state.get("payload"):
                db.execute("""INSERT INTO deliveries VALUES(?,?,?,?,?,?,?)
                              ON CONFLICT(run_id) DO UPDATE SET pending=excluded.pending""",
                           (state["run_id"], session, ((work or {}).get("active") or {}).get("id"),
                            encode(state["payload"]), encode(state["brief"]) if state.get("brief") else None,
                            int(state.get("needs_send", False)), state.get("sent_at", now)))
            event = state.get("event") or {}
            plan = event.get("benchmarks") or {}
            for name, status in plan.get("states", {}).items():
                if status == "invalid":
                    continue  # Keep the last valid comparison during a repair.
                db.execute("""INSERT INTO benchmarks VALUES(?,?,?,?,?,?)
                    ON CONFLICT(name) DO UPDATE SET state=excluded.state,score=excluded.score,
                    targets=excluded.targets,panel=excluded.panel,updated=excluded.updated
                    WHERE (state,score,targets,panel)<>(excluded.state,excluded.score,excluded.targets,excluded.panel)""",
                           (name, status, encode(plan.get("scores", {}).get(name)),
                            encode(event.get("targets", {}).get(name, [])),
                            encode(event.get("panels", {}).get(name, {})), now))
            db.execute("INSERT OR REPLACE INTO controller VALUES(1,?,?,?,?,?)",
                       (generation, session, encode(transport), scheduler, now))
        state["generation"] = generation
