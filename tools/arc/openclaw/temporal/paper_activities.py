"""Activities on ARC. Agent and simulator commands run through OpenShell."""

import asyncio
import contextlib
import json
import os
import re
import signal
import ssl
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, ProxyHandler, build_opener

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from temporalio import activity
from temporalio.exceptions import ApplicationError

from paper_workflow import LABEL, identity

MAX_REPLY = 1024 * 1024
ALLOWED_WORK = {"research", "simulation", "analysis", "release", "source", "review", "finding"}
TERMINAL_SLURM_STATES = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
                         "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT"}

MANAGER_CONTRACT = """You manage one paper reproduction study. Research and engine edits can be
requested through bounded researcher assignments. Never launch a simulator yourself.
Return one JSON object with summary, dispositions, work, questions and optionally inventory.
Dispositions maps each supplied evidence ID to how it changes the next decision, why it is
irrelevant, or what evidence would resolve it. Account for all supplied evidence, including misses.
Inventory, if supplied, lists source-backed claims, protocols and unresolved coverage.
Work is an ordered list. Each item has id (unique lowercase letters, digits or hyphens), kind,
requires (work IDs with usable results), needs_answers (question IDs), and payload. IDs cannot
be reused with revised inputs. A research payload is {"assignment":"..."}. Give one concrete
question with a deliverable. A simulation payload specifies id,
batch, benchmark, configs (exactly one YAML input), output_gib and optionally measurement_spec.
Include candidate_engine_sha256 (verified_cuda.engine_source digest) and input_digests (the
files mapping from verified_cuda.experiment_inputs). A CPU analysis payload uses the same
request shape with analyzer, analyzer_sha256 and no configs or records. List the simulation work IDs in requires;
the worker supplies their verified receipt references.
Use release only when raw snapshots are no longer needed. List the verified analysis work ID
as its only prerequisite and provide an empty payload.
A source work item names one paper object with title and source, and one route. Use
{"method":"direct","url":"https://..."} for a primary source, or
{"method":"discover","provider":"EuropePMC","query":"public DOI or title"} for a lookup.
Use review or finding to submit a structured scientific decision to the Git evidence checker.
List the archived simulation or analysis work in requires. The payload is the scoped review or
finding document described in study-tool-reference.md. Review credit applies only to its named claim.
A question has id, question, attempted,
and affected (work or claim IDs). Ask only for an input genuinely requiring the operator.
Return JSON only. Never claim full paper reproduction from these exploratory experiments."""


def decode(data):
    if len(data) > MAX_REPLY:
        raise ValueError("Response exceeded the 1 MiB limit")
    def reject_constant(value):
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(data, parse_constant=reject_constant)


def validate_decision(value, evidence):
    if not isinstance(value, dict) or not isinstance(value.get("summary"), str) or not value["summary"].strip():
        raise ValueError("A manager decision needs a summary")
    dispositions = value.get("dispositions")
    if (not isinstance(dispositions, dict) or set(dispositions) != set(evidence)
            or any(not isinstance(text, str) or not text.strip() for text in dispositions.values())):
        raise ValueError("Account for each evidence item in dispositions")
    work, questions = value.get("work"), value.get("questions")
    if not isinstance(work, list) or not isinstance(questions, list) or len(work) > 16 or len(questions) > 8:
        raise ValueError("Supply bounded work and question lists")
    ids = set()
    for item in [*work, *questions]:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not LABEL.fullmatch(item["id"]) or item["id"] in ids):
            raise ValueError("Each proposed work or question needs a unique label")
        ids.add(item["id"])
    for item in work:
        if item.get("kind") not in ALLOWED_WORK or not isinstance(item.get("payload"), dict):
            raise ValueError("Work requires a supported kind and payload")
        for field in ("requires", "needs_answers"):
            dependencies = item.get(field)
            if not isinstance(dependencies, list) or any(
                not isinstance(dep, str) or dep == item["id"] or not LABEL.fullmatch(dep) for dep in dependencies
            ):
                raise ValueError(f"Invalid {field} for {item['id']}")
    for question in questions:
        if (any(not isinstance(question.get(name), str) or not question[name].strip()
                for name in ("question", "attempted")) or not isinstance(question.get("affected"), list)
                or not question["affected"] or any(not isinstance(dep, str) for dep in question["affected"])):
            raise ValueError("Operator questions require attempted steps and affected work")
    return value


class Activities:
    def __init__(self, sandbox, dsn, allocation, *, model=None, agent="main",
                 health_url=None, ca_file=None, park_file=None, gpu_uuid=None):
        self.sandbox = tuple(sandbox)
        self.dsn = dsn
        self.allocation = allocation
        self.model = model
        self.agent = agent
        self.health_url = health_url
        self.ca_file = ca_file
        self.park_file = Path(park_file) if park_file else None
        self.gpu_uuid = gpu_uuid
        if park_file and not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", gpu_uuid or ""):
            raise ValueError("The shared-device guard needs the allocation's verified GPU UUID")
        if health_url:
            endpoint = urlsplit(health_url)
            if endpoint.scheme != "https" or endpoint.hostname != "127.0.0.1" or endpoint.path != "/health":
                raise ValueError("Pinned Muse health endpoint must use local HTTPS")

    async def wait_for_model(self):
        if not self.health_url:
            return
        tls = ssl.create_default_context(cafile=self.ca_file)
        opener = build_opener(ProxyHandler({}), HTTPSHandler(context=tls))

        def ready():
            try:
                with opener.open(self.health_url, timeout=2) as response:
                    return response.status == 200
            except (OSError, URLError):
                return False

        while not await asyncio.to_thread(ready):
            activity.heartbeat("waiting-for-muse", self.allocation)
            await asyncio.sleep(1)

    async def park_model(self):
        if self.park_file is None:
            return
        self.park_file.touch()
        parked = self.park_file.with_suffix(".parked")
        while not parked.is_file():
            activity.heartbeat("waiting-for-gpu-release", self.allocation)
            await asyncio.sleep(.25)
        device = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--id", self.gpu_uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await asyncio.wait_for(device.communicate(), timeout=10)
        except (TimeoutError, asyncio.CancelledError):
            with contextlib.suppress(ProcessLookupError):
                device.kill()
            await device.wait()
            raise
        if device.returncode or output.strip():
            raise ApplicationError("The assigned shared GPU still has a compute process")

    def resume_model(self):
        if self.park_file is not None:
            self.park_file.unlink(missing_ok=True)

    async def command(self, args, input_data=None):
        proc = await asyncio.create_subprocess_exec(*self.sandbox, *args, start_new_session=True,
                                                    stdin=asyncio.subprocess.PIPE if input_data is not None
                                                    else asyncio.subprocess.DEVNULL,
                                                    stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE)
        result = asyncio.create_task(proc.communicate(input_data))
        try:
            while not result.done():
                activity.heartbeat(self.allocation, proc.pid)
                await asyncio.wait({result}, timeout=5)
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(asyncio.shield(result), timeout=10)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await result
            raise
        stdout, stderr = result.result()
        return proc.returncode, stdout, stderr

    async def turn(self, agent, session, timeout, prompt):
        await self.wait_for_model()
        selector = "--session-key" if session.startswith("agent:") else "--session-id"
        args = ["openclaw", "agent", "--agent", agent, selector, session,
                "--timeout", str(max(1, timeout - 15)), "--json", "--message-file", "-"]
        if self.model:
            args.extend(["--model", self.model])
        started = time.monotonic()
        code, stdout, _ = await self.command(args, prompt.encode())
        if code:
            raise ApplicationError(f"OpenClaw {agent} turn exited {code}")
        data = decode(stdout)
        result = data.get("result", data)
        payloads = result.get("payloads", [])
        usage = (result.get("meta", {}).get("agentMeta") or {}).get("usage") or {}
        metrics = {key: value for key, value in usage.items() if type(value) is int}
        metrics["elapsed_seconds"] = round(time.monotonic() - started, 3)
        text = "\n".join(row["text"] for row in payloads if isinstance(row.get("text"), str)).strip()
        return text, metrics

    @activity.defn
    async def manager(self, data: dict) -> dict:
        session = f"agent:manager:{data['study_id']}"
        prompt = MANAGER_CONTRACT + "\n\nStudy and evidence:\n" + json.dumps(data, ensure_ascii=False)
        answer, metrics = await self.turn("manager", session, data["study"]["turn_timeout"], prompt)
        text = re.sub(r"\A\s*```(?:json)?\s*|\s*```\s*\Z", "", answer)
        return dict(validate_decision(decode(text), data["evidence"]), metrics=metrics)

    @activity.defn
    async def source(self, data: dict) -> dict:
        route = data["route"]
        if route["method"] == "discover":
            action, request = "discover", {"provider": route["provider"], "query": route["query"]}
        else:
            action, request = "retrieve", {"paper": data["paper"], "route": route}
        _, stdout, _ = await self.command(["/usr/bin/python3.12",
            "/sandbox/.openclaw/research/paper_sources.py", action, json.dumps(request)])
        result = decode(stdout)
        if action == "discover" and "records" in result:
            return {"status": "discovered", "records": result["records"]}
        receipt = result.get("receipt")
        if isinstance(receipt, dict) and receipt.get("sha256"):
            sha = receipt["sha256"]
            return {"status": "reported", "source_sha256": sha,
                    "identity": receipt.get("identity"),
                    "manifest": result.get("manifest") or f"research/source-{sha[:20]}.json",
                    "pages": len(receipt.get("pages", []))}
        return {"status": result.get("status", "unavailable"),
                "detail": result.get("detail", "The source adapter returned no receipt")}

    @activity.defn
    async def research(self, data: dict) -> dict:
        assignment = data["work"]["payload"].get("assignment")
        if not isinstance(assignment, str) or not assignment.strip():
            return {"status": "invalid-request", "detail": "A concrete assignment is required"}
        session = identity([data["study_id"], "research", data["work"]["id"]])[:32]
        prompt = ("Investigate this paper as one contributor. Do not run GPU work. Return a concise finding "
                  "with source locators, durable workspace paths or candidate inputs, and what you would test next. "
                  "If this is a separate worktree, commit deliverables on its branch and report the commit "
                  "so the manager can integrate them into the study checkout. "
                  "Report a specific missing prerequisite and what you tried when needed.\n"
                  + json.dumps(data, ensure_ascii=False))
        text, metrics = await self.turn(self.agent, session, data["study"]["turn_timeout"], prompt)
        return {"status": "reported" if text else "empty-result", "finding": text[:16000],
                "agent": self.agent, "metrics": metrics}

    async def step(self, action, payload):
        _, stdout, _ = await self.command(["/opt/physicell-venv/bin/python",
            "/sandbox/.openclaw/research/experiment_steps.py", action, json.dumps(payload, allow_nan=False)])
        result = decode(stdout)
        if not isinstance(result, dict) or not isinstance(result.get("status"), str):
            raise ValueError("The sandbox did not return an Activity result")
        return result

    async def evidence_step(self, action, payload):
        result = await self.step(action, payload)
        attempts = result.get("attempts", [])
        return {"status": "passed" if result["status"] == "completed" else result["status"],
                "receipt": result.get("path"), "fact": result.get("fact"), "detail": result.get("detail"),
                "records": [row["record"] for row in attempts if row["status"] in {"passed", "reused", "retained"}]}

    @activity.defn
    async def analysis(self, data: dict) -> dict:
        payload = data["work"]["payload"]
        records = [record for result in data["inputs"].values() for record in result.get("records", [])]
        if not records or not isinstance(payload.get("analyzer"), str) or "configs" in payload:
            return {"status": "invalid-request", "detail": "Use a verified run dependency and a CPU analyzer"}
        return await self.evidence_step("reduce", dict(payload, records=records))

    @activity.defn
    async def archive(self, data: dict) -> dict:
        result = await self.evidence_step("archive", {"receipt": data["receipt"]})
        if result["status"] == "operation-error":
            raise ApplicationError(result["detail"])
        return result

    async def scientific_record(self, action, data):
        inputs = [result.get("fact") or {} for result in data["inputs"].values()]
        entries = {item.get("evidence_entry") for item in inputs if item.get("evidence_entry")}
        field = "evidence_entry" if action == "review" else "observation"
        payload = data["work"]["payload"]
        if payload.get(field) not in entries:
            return {"status": "invalid-request", "detail": "Cite an archived observation in this work's prerequisites"}
        return await self.step(action, payload)

    @activity.defn
    async def review(self, data: dict) -> dict:
        return await self.scientific_record("review", data)

    @activity.defn
    async def finding(self, data: dict) -> dict:
        return await self.scientific_record("finding", data)

    @activity.defn
    async def release(self, data: dict) -> dict:
        inputs = list(data["inputs"].values())
        fact = (inputs[0].get("fact") or {}) if len(inputs) == 1 else {}
        if not fact.get("evidence_entry") or not inputs[0].get("receipt"):
            return {"status": "invalid-request", "detail": "Snapshot release requires a single archived analysis"}
        return await self.step("release", {"receipt": inputs[0]["receipt"],
                                           "evidence_entry": fact["evidence_entry"]})

    @activity.defn
    async def prepare(self, data: dict) -> dict:
        payload = data["work"]["payload"]
        checked = payload.get("check_engine") is True
        if checked:
            await self.park_model()
        result = await self.step("prepare", payload)
        if checked:
            self.resume_model()
        return result

    async def reconcile_prior_allocation(self, conn, study):
        search = await conn.execute(
            "SELECT allocation FROM paper_gpu_attempt WHERE study = %s AND result IS NULL", (study,),
        )
        row = await search.fetchone()
        if not row or row[0] == self.allocation or not re.fullmatch(r"arc-[0-9]+", row[0]):
            return
        job = row[0].removeprefix("arc-")
        try:
            check = await asyncio.create_subprocess_exec(
                "sacct", "-X", "-n", "-P", "-j", job, "-o", "JobIDRaw,State",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return
        try:
            output, _ = await asyncio.wait_for(check.communicate(), timeout=10)
        except (TimeoutError, asyncio.CancelledError) as error:
            with contextlib.suppress(ProcessLookupError):
                check.kill()
            await check.wait()
            if isinstance(error, asyncio.CancelledError):
                raise
            return
        states = [state.split()[0] for value in output.decode().splitlines()
                  for job_id, _, state in [value.partition("|")] if job_id == job and state.strip()]
        if check.returncode == 0 and len(states) == 1 and states[0] in TERMINAL_SLURM_STATES:
            result = {"status": "allocation-ended", "detail": f"Slurm confirmed {row[0]} ended ({states[0]})"}
            await conn.execute(
                "UPDATE paper_gpu_attempt SET result = %s WHERE study = %s AND allocation = %s AND result IS NULL",
                (Jsonb(result), study, row[0]),
            )

    @activity.defn
    async def simulation(self, data: dict) -> dict:
        payload = data["work"]["payload"]
        configs, digests = payload.get("configs"), payload.get("input_digests")
        sha256 = r"[a-f0-9]{64}"
        if (not isinstance(configs, list) or len(configs) != 1 or not isinstance(configs[0], str)
                or not isinstance(digests, dict) or not digests
                or any(not isinstance(hex_digest, str) or not re.fullmatch(sha256, hex_digest)
                       for hex_digest in digests.values())
                or not re.fullmatch(sha256, str(payload.get("candidate_engine_sha256")))
                or "analyzer" in payload or "records" in payload):
            return {"status": "invalid-request", "detail": "Pin one config, its files, and the candidate engine"}
        payload = dict(payload, prepared=data["prepared"])
        study, key = data["study_id"], data["work"]["id"]
        async with await AsyncConnection.connect(self.dsn) as conn:
            fence = await conn.execute(
                "SELECT allocation FROM paper_study_allocation WHERE study = %s FOR UPDATE", (study,),
            )
            row = await fence.fetchone()
            if not row or row[0] != self.allocation:
                return {"status": "allocation-ended", "detail": "The allocation no longer owns this study"}
            await self.reconcile_prior_allocation(conn, study)
            insert = await conn.execute(
                """INSERT INTO paper_gpu_attempt (study, work, allocation, request_digest)
                   VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING work""",
                (study, key, self.allocation, identity(payload)),
            )
            if await insert.fetchone() is None:
                select = await conn.execute(
                    "SELECT request_digest, result, allocation FROM paper_gpu_attempt WHERE study = %s AND work = %s",
                    (study, key),
                )
                row = await select.fetchone()
                if not row or row[0] != identity(payload):
                    return {"status": "launch-unconfirmed", "detail": "A previous attempt still owns GPU dispatch"}
                if row[1] is not None:
                    return row[1]
                if row[2] != self.allocation:
                    return {"status": "launch-unconfirmed", "detail": "The previous allocation has not been reconciled"}
                result = await self.evidence_step("inspect", payload)
                if result["receipt"] is None:
                    return {"status": "launch-unconfirmed", "detail": "No verified terminal receipt for this launch"}
            else:
                await self.park_model()
                await conn.commit()
                result = await self.evidence_step("simulate", payload)
            if result["status"] in {"running", "interrupted", "launch-unconfirmed"}:
                return result
            await conn.execute("UPDATE paper_gpu_attempt SET result = %s WHERE study = %s AND work = %s",
                               (Jsonb(result), study, key))
            self.resume_model()
            return result


async def initialize(dsn):
    async with await AsyncConnection.connect(dsn) as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_study_allocation (
                study text PRIMARY KEY, allocation text NOT NULL, epoch bigint NOT NULL
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_gpu_attempt (
                study text NOT NULL, work text NOT NULL, allocation text NOT NULL,
                request_digest text NOT NULL, result jsonb,
                PRIMARY KEY (study, work)
            )
        """)
        await conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS paper_gpu_attempt_open
            ON paper_gpu_attempt (study) WHERE result IS NULL
        """)


async def register_allocation(dsn, study, allocation):
    async with await AsyncConnection.connect(dsn) as conn:
        result = await conn.execute("""
            INSERT INTO paper_study_allocation (study, allocation, epoch) VALUES (%s, %s, %s)
            ON CONFLICT (study) DO UPDATE SET allocation = EXCLUDED.allocation, epoch = EXCLUDED.epoch
            WHERE paper_study_allocation.epoch < EXCLUDED.epoch OR
                  (paper_study_allocation.epoch = EXCLUDED.epoch AND
                   paper_study_allocation.allocation = EXCLUDED.allocation)
            RETURNING allocation
        """, (study, allocation["id"], allocation["epoch"]))
        if await result.fetchone() is None:
            raise ValueError("This allocation is older than the current study allocation")


def command_prefix(path):
    value = decode(Path(path).read_bytes())
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise ValueError("Expected an operator-configured OpenShell exec argv")
    if Path(value[0]).name != "openshell" or "exec" not in value or "--" not in value:
        raise ValueError("The worker command must enter an OpenShell sandbox")
    return value
