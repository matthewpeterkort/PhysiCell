#!/usr/bin/env python3
"""Start and operate a Temporal paper study from an ARC allocation."""

import argparse
import asyncio
import json
import os
import signal
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path

from temporalio.client import Client
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.worker import Worker

from paper_activities import Activities, command_prefix, initialize, register_allocation
from paper_workflow import LABEL, PaperStudy, queue


def private_text(path):
    file = Path(path)
    info = file.stat()
    if not file.is_file() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError(f"Use a private ARC-owned file for {file.name}")
    return file.read_text().strip()


def validated_request(path):
    request = json.loads(Path(path).read_text())
    defaults = {"budget_seconds": 36 * 3600, "manager_turns": 40, "work_limit": 80,
                "turn_timeout": 1800, "trial_timeout": 3600}
    for field in ("source", "title", "revision"):
        if not isinstance(request.get(field), str) or not request[field].strip():
            raise ValueError(f"A study needs {field}")
    for name, default in defaults.items():
        value = request.setdefault(name, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if min(request["turn_timeout"], request["trial_timeout"]) < 60:
        raise ValueError("Activity time limits must be at least one minute")
    return request


async def serve(client, args):
    profile = json.loads(Path(args.profile).read_text())
    dsn = os.environ.get("ARC_PAPER_STUDY_DSN") or private_text(args.dsn_file)
    await initialize(dsn)
    allocation = {"id": args.allocation, "epoch": args.epoch, "research": len(profile["research"]),
                  "reserved_manager": bool(profile.get("manager")), "simulation": 1,
                  "shared_research": int(bool(profile.get("shared_research"))),
                  "analysis": profile["analysis"].get("slots", 1)}
    if args.expires_at is not None:
        allocation["expires_at"] = args.expires_at
    if profile.get("checkpoint"):
        allocation["checkpoint"] = True
    if (not allocation["research"] and not allocation["shared_research"]
            or type(allocation["analysis"]) is not int or allocation["analysis"] < 1):
        raise ValueError("Provide at least one Muse researcher instance and one CPU analysis slot")
    if allocation["shared_research"] != int(bool(profile["simulation"].get("park_file"))):
        raise ValueError("Shared simulation and inference require a model parking path")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        loop.add_signal_handler(sig, stop.set)
    handle = client.get_workflow_handle(args.study)
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(Worker(client, task_queue=queue(args.study, "workflow"),
                                              workflows=[PaperStudy]))
        entries = [("research", endpoint, 1) for endpoint in profile["research"]]
        if profile.get("shared_research"):
            entries.append(("shared-research", profile["shared_research"], 1))
        if profile.get("manager"):
            entries.append(("manager", profile["manager"], 1))
        entries.extend([("simulation", profile["simulation"], 1),
                        ("analysis", profile["analysis"], allocation["analysis"])])
        if profile.get("checkpoint"):
            entries.append(("checkpoint", profile["checkpoint"], 1))
        for role, endpoint, slots in entries:
            bridge = Activities(command_prefix(endpoint["command_file"]), dsn, args.allocation,
                                model=endpoint.get("model"), agent=endpoint.get("agent", "main"),
                                health_url=endpoint.get("health_url"), ca_file=endpoint.get("ca_file"),
                                park_file=endpoint.get("park_file"), gpu_uuid=endpoint.get("gpu_uuid"),
                                backup_script=endpoint.get("backup_script"))
            functions = ([bridge.manager, bridge.research] if role in ("research", "shared-research")
                         else [getattr(bridge, role)])
            if role == "analysis":
                functions.extend([bridge.source, bridge.archive, bridge.release, bridge.review, bridge.finding,
                                  bridge.prepare, bridge.promote, bridge.accept, bridge.lookup_trial,
                                  bridge.invalidate_evidence])
            if role == "simulation":
                functions.extend([bridge.prepare, bridge.reconcile_gpu])
            await stack.enter_async_context(Worker(client, task_queue=queue(args.allocation, role),
                                                  activities=functions, max_concurrent_activities=slots,
                                                  graceful_shutdown_timeout=timedelta(seconds=30)))
        if args.request:
            try:
                handle = await client.start_workflow(PaperStudy.run, validated_request(args.request),
                    id=args.study, task_queue=queue(args.study, "workflow"),
                    id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE)
            except WorkflowAlreadyStartedError:
                if not args.resume:
                    raise
        await register_allocation(dsn, args.study, allocation)
        await handle.signal(PaperStudy.attach, allocation)
        print(json.dumps({"study": args.study, "allocation": allocation}), flush=True)
        result = asyncio.create_task(handle.result())
        shutdown = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait({result, shutdown}, return_when=asyncio.FIRST_COMPLETED)
            if result in done:
                status = result.result()
                print(json.dumps(status), flush=True)
                if allocation.get("checkpoint") and status.get("checkpoints", {}).get(args.allocation, {}).get("status") != "saved":
                    raise RuntimeError("The study closed without a verified checkout backup")
            else:
                status = await asyncio.wait_for(
                    handle.execute_update(PaperStudy.drain_and_checkpoint, args.allocation), timeout=540,
                )
                print(json.dumps(status), flush=True)
                if allocation.get("checkpoint") and status["status"] != "saved":
                    raise RuntimeError("The allocation did not publish a verified checkout backup")
        finally:
            for task in (result, shutdown):
                if not task.done():
                    task.cancel()
            await asyncio.gather(result, shutdown, return_exceptions=True)


async def main(args):
    if not LABEL.fullmatch(args.study):
        raise ValueError("Use a lowercase study ID with letters, digits and hyphens")
    address = os.environ.get("TEMPORAL_ADDRESS") or private_text(args.address_file)
    client = await Client.connect(address, namespace=args.namespace,
                                  tls=os.getenv("TEMPORAL_TLS", "1") != "0")
    if args.action == "worker":
        if not LABEL.fullmatch(args.allocation) or args.epoch < 0:
            raise ValueError("Use a valid allocation label and nonnegative epoch")
        await serve(client, args)
        return
    handle = client.get_workflow_handle(args.study)
    if args.action == "status":
        result = await handle.query(PaperStudy.progress)
    elif args.action == "answer":
        result = await handle.execute_update(PaperStudy.answer, {"id": args.question, "answer": args.reply})
    elif args.action == "invalidate":
        result = await handle.execute_update(PaperStudy.invalidate, {"id": args.work, "reason": args.reason})
    elif args.action == "drain":
        result = await handle.execute_update(PaperStudy.drain_and_checkpoint, args.allocation)
    else:
        await handle.signal(PaperStudy.stop)
        result = {"stopping": args.study}
    print(json.dumps(result, indent=2))
    if result.get("accepted") is False or args.action == "invalidate" and result["status"] != "invalidated":
        raise SystemExit(2)


if __name__ == "__main__":
    config = Path.home() / ".config/physicell"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default=os.getenv("TEMPORAL_NAMESPACE", "default"))
    parser.add_argument("--address-file", default=config / "temporal-address")
    actions = parser.add_subparsers(dest="action", required=True)
    worker = actions.add_parser("worker")
    worker.add_argument("study")
    worker.add_argument("--allocation", required=True)
    worker.add_argument("--epoch", type=int, required=True)
    worker.add_argument("--expires-at", type=int)
    worker.add_argument("--profile", required=True)
    worker.add_argument("--dsn-file", default=config / "paper-study-dsn")
    worker.add_argument("--request")
    worker.add_argument("--resume", action="store_true")
    actions.add_parser("status").add_argument("study")
    actions.add_parser("stop").add_argument("study")
    drain = actions.add_parser("drain")
    drain.add_argument("study")
    drain.add_argument("allocation")
    answer = actions.add_parser("answer")
    answer.add_argument("study")
    answer.add_argument("question")
    answer.add_argument("reply")
    invalidate = actions.add_parser("invalidate")
    invalidate.add_argument("study")
    invalidate.add_argument("work")
    invalidate.add_argument("reason")
    asyncio.run(main(parser.parse_args()))
