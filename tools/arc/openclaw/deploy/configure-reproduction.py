#!/usr/bin/env python3
"""Write job-local ARC gateway, device, policy, and OpenClaw configuration."""
import ctypes
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
from uuid import UUID


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def submission(path):
    request = json.loads(path.read_text())
    papers = request["papers"]
    if len(papers) > 1:
        # A queued array can start over several days. Resolve each shared ref
        # once so sibling patches have the same base even when main advances.
        refs = sorted({paper["ref"] for paper in papers if paper["ref"].startswith("refs/")})
        if refs:
            remote = "https://github.com/matthewpeterkort/PhysiCell.git"
            lines = subprocess.check_output(["git", "ls-remote", remote, *refs], text=True,
                                            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=60)
            revisions = {ref: sha for sha, ref in (line.split() for line in lines.splitlines())}
            for ref in refs:
                if not re.fullmatch("[0-9a-f]{40}", revisions.get(ref, "")):
                    sys.exit(f"Failed to resolve PhysiCell revision {ref}")
            for paper in papers:
                paper["ref"] = revisions.get(paper["ref"], paper["ref"])
            write_json(path, request)
    print(papers[0]["project"], len(papers), request["parallel"], request["duration"])


def assigned_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise ValueError("The Slurm step must expose exactly one CUDA device")
    cuda = ctypes.CDLL("libcuda.so.1")

    def check(operation, *args):
        result = getattr(cuda, operation)(*args)
        if result:
            raise RuntimeError(f"{operation} failed with CUDA error {result}")

    count = ctypes.c_int()
    check("cuInit", 0)
    check("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 1:
        raise ValueError(f"Slurm exposed {count.value} CUDA devices, expected one")
    device = ctypes.c_int()
    check("cuDeviceGet", ctypes.byref(device), 0)
    name = ctypes.create_string_buffer(128)
    check("cuDeviceGetName", name, len(name), device)
    if name.value != b"NVIDIA A40":
        raise ValueError(f"Expected NVIDIA A40, got {name.value.decode()}")
    identifier = (ctypes.c_ubyte * 16)()
    check("cuDeviceGetUuid", ctypes.byref(identifier), device)
    return f"GPU-{UUID(bytes=bytes(identifier))}"


def node_config(base, gpu):
    spec = json.load(sys.stdin)
    spec["devices"] = [device for device in spec["devices"] if device["name"] == gpu]
    if len(spec["devices"]) != 1:
        raise ValueError(f"NVIDIA CDI spec lacks a unique device entry for {gpu}")
    write_json(base / "cdi/nvidia.json", spec)
    nodes = [node["path"] for node in spec["devices"][0]["containerEdits"]["deviceNodes"]]
    gpu_nodes = [node for node in nodes if re.fullmatch(r"/dev/nvidia[0-9]+", node)]
    if len(gpu_nodes) != 1:
        raise ValueError("Expected one physical GPU device in the allocated CDI entry")
    with socket.socket() as gateway, socket.socket() as model, socket.socket() as browser:
        for listener in (gateway, model, browser):
            listener.bind(("127.0.0.1", 0))
        gateway_port, model_port, browser_port = (listener.getsockname()[1] for listener in (gateway, model, browser))
    for name, value in {"gateway.port": gateway_port, "model.port": model_port,
                        "browser.port": browser_port, "gpu.uuid": gpu}.items():
        (base / name).write_text(f"{value}\n")
    (base / "model-api.key").write_text(secrets.token_urlsafe(32) + "\n")
    (base / "gateway.toml").write_text(f"""\
[openshell]
version = 2
[openshell.gateway]
name = "arc"
bind_address = "127.0.0.1:{gateway_port}"
compute_driver = "podman"
guest_tls_ca = "{base}/tls/ca.crt"
[openshell.gateway.tls]
cert_path = "{base}/tls/server/tls.crt"
key_path = "{base}/tls/server/tls.key"
client_ca_path = "{base}/tls/ca.crt"
[openshell.gateway.auth]
allow_unauthenticated_users = false
[openshell.gateway.mtls_auth]
enabled = true
operator_enabled = true
[openshell.gateway.gateway_jwt]
signing_key_path = "{base}/tls/jwt/signing.pem"
public_key_path = "{base}/tls/jwt/public.pem"
kid_path = "{base}/tls/jwt/kid"
gateway_id = "arc"
[openshell.drivers.podman]
socket_path = "{base}/podman.sock"
ssh_socket_path = "{base}/ssh.sock"
network_name = "arc-openshell-{os.environ['SLURM_JOB_ID']}"
grpc_endpoint = "https://127.0.0.1:{gateway_port}"
host_gateway_ip = "127.0.0.1"
allow_driver_config = true
enable_bind_mounts = false
image_pull_policy = "if_not_present"
sandbox_runtime_image = "ghcr.io/nvidia/openshell/sandbox:0.1.5@sha256:e9adf9ecde328122414ad2ee8c6fc5d5b389e4cf168daf4357c46f5a77d55851"
supervisor_image = "ghcr.io/nvidia/openshell/supervisor:0.1.5@sha256:fabcd01f656e9d23df4386f82e80b4f48b90f3452d7d5c58889007643a069161"
""")
    (base / "containers.conf").write_text('''\
[engine]
lock_type="file"
cgroup_manager="cgroupfs"
[containers]
cgroups="disabled"
cgroupns="host"
''')
    public_hosts = (
        "api.crossref.org", "doi.org", "r.jina.ai", "duckduckgo.com", "html.duckduckgo.com",
        "www.google.com", "github.com", "raw.githubusercontent.com", "api.github.com", "www.nature.com",
        "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov", "arxiv.org",
        "www.ebi.ac.uk", "api.openalex.org", "api.semanticscholar.org", "europepmc.org",
        "www.biorxiv.org", "www.medrxiv.org", "journals.plos.org",
        "link.springer.com", "www.science.org", "www.pnas.org", "elifesciences.org",
    )
    executables = ["/usr/local/bin/node", "/usr/bin/curl", "/usr/bin/python3.12",
                   "/usr/bin/git", "/usr/lib/git-core/git-remote-https"]
    public_policy = {
        "name": "public_read_only", "binaries": [{"path": path} for path in executables],
        "endpoints": [dict(host=host, port=443, protocol="rest", access="read-only",
                           enforcement="enforce") for host in public_hosts],
    }
    exa_policy = {"name": "exa_research", "binaries": [{"path": path} for path in executables[:2]],
                  "endpoints": [{"host": "mcp.exa.ai", "port": 443, "path": "/mcp", "protocol": "mcp",
                                 "enforcement": "enforce", "mcp": {"versions": ["2025-03-26", "2025-06-18", "2025-11-25"]},
                                 "rules": [{"allow": {"method": method}} for method in
                                           ("initialize", "notifications/initialized", "ping", "tools/list")] +
                                 [{"allow": {"method": "tools/call", "tool": {"any": ["web_search_exa", "web_fetch_exa"]}}}]}]}
    common_devices = ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset", "null", "zero", "tty")
    write_json(base / "policy.json", {
        "version": 1,
        "filesystem_policy": {"include_workdir": True,
                              "read_only": ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt", "/proc", "/dev"],
                              "read_write": ["/sandbox", "/tmp", *gpu_nodes, *(f"/dev/{name}" for name in common_devices)]},
        "landlock": {"compatibility": "hard_requirement"},
        "process": {"run_as_user": "1500", "run_as_group": "1500"},
        "network_policies": {"public_read_only": public_policy, "exa_research": exa_policy},
    })
    write_json(base / "model-provider.json", {
        "id": "arc-muse", "display_name": "ARC local Muse", "category": "inference", "inference_capable": True,
        "credentials": [{"name": "api_key", "env_vars": ["ARC_MUSE_API_KEY"], "required": True,
                         "auth_style": "bearer", "header_name": "authorization"}],
        "endpoints": [{"host": "host.openshell.internal", "port": model_port, "protocol": "rest",
                       "access": "read-write", "enforcement": "enforce"}],
        "binaries": executables[:2],
    })


STUDY_AGENTS = {
    "ownership": "explicit",
    "entries": {
        "main": {"name": "Researcher"},
        "manager": {
            "name": "Research manager", "workspace": "/sandbox/workspace",
            "thinkingDefault": "high",
        },
    },
}


def openclaw_config(model_port, browser_port):
    # A 360k-token summary took 594 seconds on one A40. Allow for a slower
    # prefill and longer summaries within the controller's one-hour RPC.
    request_timeout = 1800
    model = {"id": "muse", "name": "Muse Glimmer 1.5", "reasoning": True, "input": ["text"],
             "contextWindow": 500000, "maxTokens": 16384,
             "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0),
             "compat": {"supportedReasoningEfforts": ["low", "medium", "high", "xhigh"],
                        "reasoningEffortMap": {"ultra": "xhigh"}}}
    provider = {"baseUrl": f"http://host.openshell.internal:{model_port}/v1",
                "api": "openai-completions", "apiKey": "${ARC_MUSE_API_KEY}", "models": [model],
                "timeoutSeconds": request_timeout}
    root = Path("/sandbox/.openclaw")
    path = root / "openclaw.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(path, {
        "gateway": {"mode": "local", "bind": "loopback", "port": 18789,
                    "auth": {"mode": "token", "token": secrets.token_urlsafe(32)},
                    "controlUi": {"allowedOrigins": [f"http://127.0.0.1:{browser_port}"]}},
        "models": {"mode": "merge", "providers": {"muse-main": provider}},
        "agents": {**STUDY_AGENTS,
                   "defaults": {"workspace": "/sandbox/workspace", "model": {"primary": "muse-main/muse"},
                                "maxConcurrent": 2, "thinkingDefault": "xhigh",
                                "subagents": {"maxConcurrent": 1, "maxChildrenPerAgent": 1,
                                              "model": "muse-main/muse"},
                                "compaction": {"enabled": True, "keepRecentTokens": 12000,
                                               "timeoutSeconds": request_timeout}}},
        "plugins": {"load": {"paths": [str(root / "plugin")]},
                    "allow": ["arc-research", "skill-workshop"],
                    "entries": {"arc-research": {"hooks": {"allowConversationAccess": True}}}},
        "tools": {"profile": "full", "alsoAllow": ["paper_search", "cite_source", "propose_test",
                                "submit_artifact", "interpret_result", "report_dependency"],
                  "web": {"search": {"enabled": False}, "fetch": {"enabled": True}}},
    })


def dependency_pins(checkout):
    makefile = (Path(checkout) / "Makefile").read_text()
    pins = []
    for repository in ("kokkos/kokkos", "google/googletest"):
        url = re.escape(f"https://github.com/{repository}.git")
        match = re.search(r"git clone --depth 1 --branch ([\w.][\w.\-]*) " + url +
                          r' (\S+?)(?:; *\\)?\n\s*test "\$\$\(git -C \2 rev-parse HEAD\)"\s*=\s*([0-9a-f]{40})\b',
                          makefile)
        if not match:
            raise ValueError(f"The PhysiCell Makefile needs a recognized pinned {repository} dependency")
        pins.append((match[1], match[3]))
    return pins


if __name__ == "__main__":
    os.umask(0o077)
    command, *args = sys.argv[1:]
    if command == "submission":
        submission(Path(args[0]))
    elif command == "gpu":
        print(assigned_gpu())
    elif command == "node":
        node_config(Path(args[0]), args[1])
    elif command == "openclaw":
        openclaw_config(int(args[0]), int(args[1]))
    elif command == "dependency-pins":
        print(*(field for pin in dependency_pins(args[0]) for field in pin))
    else:
        sys.exit(f"Unknown configuration command: {command}")
