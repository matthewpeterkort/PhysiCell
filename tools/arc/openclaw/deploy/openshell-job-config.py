#!/usr/bin/env python3
"""Generate OpenShell gateway and policy files for an ARC study job."""
import ctypes
import json
import os
import re
import secrets
import socket
import stat
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID

SEARCH_HOST = "searxng.world"
SEARCH_PLUGIN = "/usr/local/lib/node_modules/@openclaw/searxng-plugin"
TINYFISH_VERSION = "0.2.0"
TINYFISH_ARCHIVE = f"tinyfish-openclaw-{TINYFISH_VERSION}.tgz"
TINYFISH_SHA256 = "53040610115a56208a17bffe49c64edfa049abc6afd0fa06981d3b166877a0e5"
TINYFISH_URL = ("https://clawhub.ai/api/v1/packages/%40tiny-fish%2Fopenclaw-plugin/"
               f"versions/{TINYFISH_VERSION}/artifact/download")
TINYFISH_PLUGIN = "/sandbox/.openclaw/tinyfish-search"
WEB_FETCH_HOSTS = (
    "api.crossref.org", "r.jina.ai", "www.nature.com", "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov",
)
EFFORTS = ["low", "medium", "high", "xhigh"]


def study_settings(default_path, override_path):
    try:
        import yaml
    except ImportError:
        sys.exit("Install PyYAML for the launcher with python3 -m pip install PyYAML.")
    def read_yaml(path):
        try:
            with open(path) as stream:
                return yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML in {path}: {error}") from error

    settings = read_yaml(default_path)
    if override_path:
        overrides = read_yaml(override_path)
        if not isinstance(overrides, dict):
            raise ValueError("Study configuration must be a mapping")
        for name, values in overrides.items():
            if name not in settings or not isinstance(values, dict) or values.keys() - settings[name].keys():
                raise ValueError(f"Unknown or invalid study configuration section {name}")
            settings[name].update(values)
    slurm, storage, muse = (settings[key] for key in ("slurm", "storage", "muse"))
    for section, keys in ((slurm, ("cpus", "memory_gib", "days")),
                          (storage, ("compiler_cache_gib",)),
                          (muse, ("replicas", "slots", "total_context_tokens", "context_tokens_per_slot",
                                  "output_tokens"))):
        for key in keys:
            if type(section[key]) is not int or section[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
    for key in ("account", "node", "partition", "qos"):
        value = slurm[key]
        if value is None and key in ("account", "node", "qos"):
            continue
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
            raise ValueError(f"slurm.{key} must be a Slurm name")
    repository = settings["physicell"]["repository"]
    if not isinstance(repository, str) or not re.fullmatch(r"https://github\.com/[\w-]+/[\w-][\w.-]*", repository):
        raise ValueError("physicell.repository must be a public GitHub HTTPS repository URL")
    openclaw = settings["openclaw"]
    if openclaw["search_provider"] not in ("searxng", "tinyfish-free"):
        raise ValueError("openclaw.search_provider must be searxng or tinyfish-free")
    if openclaw["fetch_provider"] not in ("builtin", "tinyfish"):
        raise ValueError("openclaw.fetch_provider must be builtin or tinyfish")
    if type(openclaw["browser_port"]) is not int or not 1024 <= openclaw["browser_port"] <= 65535:
        raise ValueError("openclaw.browser_port must be an integer between 1024 and 65535")
    for key in ("manager_thinking", "researcher_thinking"):
        if openclaw[key] not in EFFORTS:
            raise ValueError(f"openclaw.{key} must be one of {', '.join(EFFORTS)}")
    if type(storage["reuse_node_image"]) is not bool:
        raise ValueError("storage.reuse_node_image must be true or false")
    for key in ("runtime_root", "ubuntu_sif", "compiler_cache_dir", "podman_path"):
        value = storage[key]
        if value is not None and (not isinstance(value, str) or not value.startswith("/")
                                  or any(char in value for char in "\r\n\0")):
            raise ValueError(f"storage.{key} must be an absolute ARC path or null")
    if muse["simulation_gpu"] not in {"shared", "dedicated"} or type(muse["reserve_manager"]) is not bool:
        raise ValueError("Use muse.simulation_gpu shared or dedicated and a Boolean reserve_manager")
    if (muse["slots"] * muse["context_tokens_per_slot"] > muse["total_context_tokens"]
            or muse["output_tokens"] >= muse["context_tokens_per_slot"]):
        raise ValueError("Muse needs enough context for all slots and output below per-slot context")
    return settings


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def write_openshell_host_config(base, gpu, search_provider, replicas=1):
    spec = json.load(sys.stdin)
    spec["devices"] = [device for device in spec["devices"] if device["name"] == gpu]
    if len(spec["devices"]) != 1:
        raise ValueError(f"NVIDIA CDI spec lacks a unique device entry for {gpu}")
    write_json(base / "cdi/nvidia.json", spec)
    nodes = [node["path"] for node in spec["devices"][0]["containerEdits"]["deviceNodes"]]
    gpu_nodes = [node for node in nodes if re.fullmatch(r"/dev/nvidia[0-9]+", node)]
    if len(gpu_nodes) != 1:
        raise ValueError("Expected one physical GPU device in the allocated CDI entry")
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in range(2 + replicas)]
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
        gateway_port, paper_port, *model_ports = (listener.getsockname()[1] for listener in listeners)
    (base / "model.ports").write_text("".join(f"{port}\n" for port in model_ports))
    for name, value in {"gateway.port": gateway_port, "model.port": model_ports[0],
                        "paper.port": paper_port, "gpu.uuid": gpu}.items():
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
sandbox_runtime_path = "{base}/bin/openshell-sandbox"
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
        "api.crossref.org", "doi.org", "r.jina.ai",
        "www.google.com", "github.com", "raw.githubusercontent.com", "api.github.com", "www.nature.com",
        "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov", "arxiv.org",
        "www.ebi.ac.uk", "api.openalex.org", "api.semanticscholar.org", "europepmc.org",
        "www.biorxiv.org", "www.medrxiv.org", "journals.plos.org",
        "link.springer.com", "www.science.org", "www.pnas.org", "elifesciences.org",
    )
    def public_reads(binaries, hosts):
        return {
            "binaries": [{"path": path} for path in binaries],
            "endpoints": [dict(host=host, port=443, protocol="rest",
                               access="read-only", enforcement="enforce") for host in hosts],
        }

    node = "/usr/local/bin/node"
    curl = "/usr/bin/curl"
    search_hosts = (SEARCH_HOST,) if search_provider == "searxng" else ()
    openclaw_web = public_reads([node], (*search_hosts, *WEB_FETCH_HOSTS))
    if search_provider == "tinyfish-free":
        openclaw_web["endpoints"].append({
            "host": "agent.tinyfish.ai", "port": 443, "protocol": "rest", "enforcement": "enforce",
            "rules": [{"allow": {"method": "POST", "path": "/mcp"}}],
        })
    common_devices = ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset", "null", "zero", "tty")
    write_json(base / "policy.json", {
        "version": 1,
        "filesystem_policy": {"include_workdir": True,
                              "read_only": ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt", "/proc", "/dev"],
                              "read_write": ["/sandbox", "/tmp", *gpu_nodes, *(f"/dev/{name}" for name in common_devices)]},
        "landlock": {"compatibility": "hard_requirement"},
        "process": {"run_as_user": "1500", "run_as_group": "1500"},
        "network_policies": {
            "paper_lookup": public_reads([curl], public_hosts),
            "paper_download": {
                "binaries": [{"path": curl}],
                "endpoints": [{
                    "host": "host.openshell.internal", "port": paper_port,
                    "protocol": "rest", "enforcement": "enforce",
                    "rules": [{"allow": {"method": "GET", "path": "/v1/papers/**"}}],
                }],
            },
            "openclaw_web": openclaw_web,
            "git_https": public_reads(
                ["/usr/bin/git", "/usr/lib/git-core/git-remote-https"], ("github.com",),
            ),
        },
    })
    write_json(base / "model-provider.json", {
        "id": "arc-muse", "display_name": "ARC local Muse", "category": "inference", "inference_capable": True,
        "credentials": [{"name": "api_key", "env_vars": ["ARC_MUSE_API_KEY"], "required": True,
                         "auth_style": "bearer", "header_name": "authorization"}],
        # Muse uses a job-local CA and listens on compute-node loopback.
        "endpoints": [{"host": "host.openshell.internal", "port": port, "protocol": "rest",
                       "enforcement": "enforce",
                       "rules": [{"allow": {"method": "POST", "path": "/v1/chat/completions"}},
                                 {"allow": {"method": "GET", "path": "/v1/models"}}]} for port in model_ports],
        "binaries": [node],
    })


def tinyfish_key_path():
    path = Path.home() / ".config/physicell/tinyfish-api-key"
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Use a private regular file owned by the ARC user (chmod 600).")
        if not 0 < info.st_size <= 4096 or not re.fullmatch(rb"[^\s\x00]+\n?", path.read_bytes()):
            raise ValueError("Store one nonempty TinyFish API key in the file.")
    except (OSError, ValueError) as error:
        sys.exit(f"TinyFetch requires a valid key at {path}. {error}")
    return path


def tinyfetch_profile():
    return {
        "id": "arc-tinyfetch", "display_name": "TinyFetch", "category": "knowledge",
        "credentials": [{"name": "api_key", "env_vars": ["TINYFISH_API_KEY"], "required": True,
                         "auth_style": "header", "header_name": "x-api-key"}],
        "endpoints": [{"host": "api.fetch.tinyfish.ai", "port": 443, "protocol": "rest",
                       "enforcement": "enforce", "rules": [{"allow": {"method": "POST", "path": "/"}}]}],
        "binaries": ["/usr/local/bin/node"],
    }


def prepare_slurm_submission(path):
    request = json.loads(path.read_text())
    papers = request["papers"]
    project = papers[0]["project"]
    muse_root = Path(request.get("muse_root") or Path.home() / ".local/share/arc-reproduction/muse-runtime")
    assets = muse_root / "runtime/reproduction-v6"
    checksums = assets / "SHA256SUMS"
    if not checksums.is_file() or not checksums.stat().st_size:
        sys.exit(f"No prepared ARC runtime at {assets}.\n"
                 "From the PhysiCell checkout on ARC, run tools/arc/openclaw/arc-openclaw prepare.")
    openclaw = request["settings"]["openclaw"]
    if openclaw["fetch_provider"] == "tinyfish":
        tinyfish_key_path()
    if ((openclaw["search_provider"] == "tinyfish-free" or openclaw["fetch_provider"] == "tinyfish")
            and not (muse_root / "downloads" / TINYFISH_ARCHIVE).is_file()):
        sys.exit("The TinyFish plugin has not been prepared. Run arc-openclaw prepare with the same study config.")
    if (resume := request.get("resume_job")):
        backup = Path.home() / ".local/share/arc-reproduction/backups" / f"{project}-{resume}.tar.gz"
        if not backup.is_file() or not backup.stat().st_size:
            sys.exit(f"No backup for {project}-{resume}")
    if len(papers) > 1:
        # A queued array can start over several days. Resolve each shared ref
        # once so sibling patches have the same base even when main advances.
        refs = sorted({paper["ref"] for paper in papers if paper["ref"].startswith("refs/")})
        if refs:
            remote = request["settings"]["physicell"]["repository"]
            lines = subprocess.check_output(["git", "ls-remote", remote, *refs], text=True,
                                            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=60)
            revisions = {ref: sha for sha, ref in (line.split() for line in lines.splitlines())}
            for ref in refs:
                if not re.fullmatch("[0-9a-f]{40}", revisions.get(ref, "")):
                    sys.exit(f"Failed to resolve PhysiCell revision {ref}")
            for paper in papers:
                paper["ref"] = revisions.get(paper["ref"], paper["ref"])
            write_json(path, request)
    slurm = request["settings"]["slurm"]
    muse = request["settings"]["muse"]
    gpus = 1 if request["mode"] == "smoke" else muse["replicas"] + (muse["simulation_gpu"] == "dedicated")
    print(project, len(papers), request["parallel"], request["duration"],
          slurm["cpus"], slurm["memory_gib"], slurm["account"] or "-", slurm["node"] or "-",
          slurm["partition"], slurm["qos"] or "-", gpus)


def assigned_gpus(expected):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if len([item for item in visible.split(",") if item]) != expected:
        raise ValueError(f"The Slurm step must expose {expected} CUDA devices")
    cuda = ctypes.CDLL("libcuda.so.1")

    def check(operation, *args):
        result = getattr(cuda, operation)(*args)
        if result:
            raise RuntimeError(f"{operation} failed with CUDA error {result}")

    count = ctypes.c_int()
    check("cuInit", 0)
    check("cuDeviceGetCount", ctypes.byref(count))
    if count.value != expected:
        raise ValueError(f"Slurm exposed {count.value} CUDA devices, expected {expected}")
    for slot in range(expected):
        device = ctypes.c_int()
        check("cuDeviceGet", ctypes.byref(device), slot)
        name = ctypes.create_string_buffer(128)
        check("cuDeviceGetName", name, len(name), device)
        if name.value != b"NVIDIA A40":
            raise ValueError(f"Expected NVIDIA A40, got {name.value.decode()}")
        identifier = (ctypes.c_ubyte * 16)()
        check("cuDeviceGetUuid", ctypes.byref(identifier), device)
        yield f"GPU-{UUID(bytes=bytes(identifier))}"


def write_openclaw_config(model_ports, browser_port, context_tokens, output_tokens, manager, researcher,
                         search_provider, fetch_provider):
    ports = [int(port) for port in model_ports.split(",")]
    # Allow time for the full response at 20 tokens per second.
    request_timeout = max(1800, (output_tokens + 19) // 20)
    model = {"id": "muse", "name": "Muse Glimmer 1.5", "reasoning": True, "input": ["text"],
             "contextWindow": context_tokens, "maxTokens": output_tokens,
             "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0),
             "compat": {"supportedReasoningEfforts": EFFORTS,
                        "reasoningEffortMap": {"ultra": "xhigh"}}}
    providers = {
        f"muse-{index}": {"baseUrl": f"https://host.openshell.internal:{port}/v1",
                          "api": "openai-completions", "apiKey": "${ARC_MUSE_API_KEY}", "models": [model],
                          "timeoutSeconds": request_timeout}
        for index, port in enumerate(ports)
    }
    managed_tools = {"deny": ["create_goal", "update_goal", "sessions_spawn"]}
    agents = {"manager": {"name": "Research manager", "workspace": "/sandbox/workspace",
                          "thinkingDefault": manager, "tools": managed_tools,
                          "model": "muse-0/muse"}}
    for index in range(len(ports)):
        agent = "main" if index == 0 else f"research-{index}"
        workspace = "/sandbox/workspace" if len(ports) == 1 else f"/sandbox/agent-workspaces/agent-{index}"
        agents[agent] = {"name": f"Researcher {index + 1}", "workspace": workspace,
                         "thinkingDefault": researcher, "tools": managed_tools, "model": f"muse-{index}/muse"}
    root = Path("/sandbox/.openclaw")
    path = root / "openclaw.json"
    if path.exists():
        raise FileExistsError(path)
    plugin_paths, plugin_entries = [], {}
    if search_provider == "searxng":
        plugin_paths.append(SEARCH_PLUGIN)
        plugin_entries["searxng"] = {"enabled": True, "config": {
            "webSearch": {"baseUrl": f"https://{SEARCH_HOST}"}}}
    if search_provider == "tinyfish-free" or fetch_provider == "tinyfish":
        plugin_paths.append(TINYFISH_PLUGIN)
        plugin_entries["tinyfish"] = {"enabled": True}
    fetch = {"enabled": True, "ssrfPolicy": {"allowedHostnames": list(WEB_FETCH_HOSTS)}}
    if fetch_provider == "tinyfish":
        fetch["provider"] = "tinyfish"
    write_json(path, {
        "gateway": {"mode": "local", "bind": "loopback", "port": 18789,
                    "auth": {"mode": "token", "token": secrets.token_urlsafe(32)},
                    "controlUi": {"allowedOrigins": [f"http://127.0.0.1:{browser_port}"]}},
        "models": {"mode": "merge", "providers": providers},
        "agents": {
            "ownership": "explicit",
            "entries": agents,
            "defaults": {"skipBootstrap": True, "model": {"primary": "muse-0/muse"},
                         "maxConcurrent": len(ports) + 1, "thinkingDefault": researcher,
                         "subagents": {"maxConcurrent": 1, "maxChildrenPerAgent": 1,
                                       "model": "muse-0/muse", "thinking": researcher},
                         "compaction": {"enabled": True, "keepRecentTokens": 12000,
                                        "timeoutSeconds": 1800}},
        },
        "plugins": {"load": {"paths": plugin_paths}, "entries": plugin_entries},
        "tools": {"profile": "full", "alsoAllow": ["sessions_spawn", "sessions_yield", "sessions_send"],
                  "deny": ["tinyfish_agent", "tinyfish_agent_status"] if fetch_provider == "tinyfish" else [],
                  "exec": {"pathPrepend": ["/opt/physicell-venv/bin"]},
                  "web": {"search": {"enabled": True, "provider": search_provider},
                          "fetch": fetch}},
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
        prepare_slurm_submission(Path(args[0]))
    elif command == "settings":
        try:
            print(json.dumps(study_settings(*args)))
        except (OSError, ValueError) as error:
            sys.exit(f"Study configuration: {error}")
    elif command == "gpu":
        print(*assigned_gpus(int(args[0]) if args else 1), sep="\n")
    elif command == "openshell-host":
        write_openshell_host_config(Path(args[0]), args[1], args[2], int(args[3]) if len(args) > 3 else 1)
    elif command == "openclaw":
        write_openclaw_config(args[0], *map(int, args[1:4]), *args[4:])
    elif command == "dependency-pins":
        print(*(field for pin in dependency_pins(args[0]) for field in pin))
    elif command == "tinyfish-asset":
        print(TINYFISH_URL, TINYFISH_ARCHIVE, TINYFISH_SHA256)
    elif command == "tinyfish-key-path":
        print(tinyfish_key_path())
    elif command == "tinyfetch-profile":
        print(json.dumps(tinyfetch_profile()))
    else:
        sys.exit(f"Unknown configuration command: {command}")
