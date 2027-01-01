#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash $0 [--config STUDY.yaml] [--pdf PAPER.pdf] [--resume JOB_ID] [--smoke] [--dry-run] [--days N] PROJECT_ID 'Paper title' DOI_OR_URL [GIT_REF]"
  echo "       bash $0 [--dry-run] [--days N] [--parallel N] --manifest PAPERS.json"
}

mode=research
resume=
manifest=
days=
config=
pdf=
parallel=
dry_run=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help) usage; exit 0 ;;
    --structured) shift ;;
    --resume) resume=${2:?Supply a completed research job ID}; shift 2 ;;
    --smoke) mode=smoke; shift ;;
    --dry-run) dry_run=true; shift ;;
    --days) days=${2:?Supply the number of days}; shift 2 ;;
    --pdf)
      if [[ -n "$pdf" ]]; then echo 'Supply at most one --pdf file.' >&2; exit 2; fi
      pdf=${2:?Supply one local PDF file}; shift 2 ;;
    --config) config=${2:?Supply a deployment YAML file}; shift 2 ;;
    --parallel) parallel=${2:?Supply the maximum simultaneous jobs}; shift 2 ;;
    --manifest) manifest=${2:?Supply a JSON file}; shift 2 ;;
    --*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
if [[ -n $resume && ( ! $resume =~ ^[0-9]+$ || -n $manifest || $mode != research || $# != 4 ) ]]; then
  echo 'Resume requires one paper, its saved Git revision and a numeric job ID.' >&2
  exit 2
fi
if [[ -n "$pdf" && -n "$manifest" ]]; then
  echo '--pdf is supported for a single paper launch.' >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
arc=${ARC_SSH_TARGET:-$(id -un)@arc.ohsu.edu}
connection=(ssh)
if [[ -n ${ARC_SSH_ADDRESS:-} ]]; then
  [[ "$ARC_SSH_ADDRESS" =~ ^[0-9.]+$ ]] || { echo 'ARC_SSH_ADDRESS must be an IPv4 address.' >&2; exit 2; }
  connection+=(-o "HostName=$ARC_SSH_ADDRESS" -o "HostKeyAlias=${arc#*@}" -o StrictHostKeyChecking=yes)
fi
umask 077
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
settings=$(python3 "$root/deploy/openshell-job-config.py" settings "$root/study-config.yaml" "$config")
python3 - "$stage/request.json" "$settings" "$manifest" "$days" "$parallel" "$mode" "$resume" "$pdf" "$@" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

path, settings, manifest, days, parallel, mode, resume, pdf, *args = sys.argv[1:]
settings = json.loads(settings)
browser_port = os.environ.get("ARC_REPRODUCTION_BROWSER_PORT") or str(settings["openclaw"]["browser_port"])
days = days or str(settings["slurm"]["days"])
if manifest:
    if args:
        sys.exit("Supply either --manifest or a single paper.")
    papers = json.loads(Path(manifest).read_text())
    if not isinstance(papers, list) or not papers:
        sys.exit("The manifest must be a nonempty JSON list of papers.")
elif len(args) in (3, 4):
    papers = [dict(zip(("project", "title", "source", "ref"), args))]
else:
    sys.exit("Supply PROJECT_ID TITLE DOI_OR_URL [GIT_REF] or --manifest PAPERS.json.")
parallel = parallel or str(len(papers))
if not re.fullmatch(r"[1-9][0-9]*", parallel) or int(parallel) > len(papers):
    sys.exit("--parallel must be between one and the paper count.")
if not re.fullmatch(r"[1-9][0-9]*", days):
    sys.exit("--days must be a positive integer.")
if not re.fullmatch(r"[0-9]{4,5}", browser_port) or not 1024 <= int(browser_port) <= 65536 - len(papers):
    sys.exit("Choose a browser port range within 1024–65535.")
seen = set()
for index, paper in enumerate(papers):
    if not isinstance(paper, dict) or set(paper) - {"project", "title", "source", "ref"}:
        sys.exit(f"Expected project, title, source and optional ref at index {index}.")
    paper.setdefault("ref", settings["physicell"]["ref"])
    if not all(isinstance(paper.get(k), str) for k in ("project", "title", "source", "ref")):
        sys.exit(f"Missing or invalid paper details at index {index}.")
    project, title, source, ref = (paper[k] for k in ("project", "title", "source", "ref"))
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", project) or project in seen:
        sys.exit(f"Use unique lowercase project slugs of up to 32 characters (index {index}).")
    seen.add(project)
    if not title.strip() or len(title) > 250 or any(c in title for c in "\r\n\0"):
        sys.exit(f"Supply a one-line title of up to 250 characters for {project}.")
    if not re.fullmatch(r"(?:https://|10\.\d{4,}/)\S+", source) or len(source) > 1000 or "\0" in source:
        sys.exit(f"Supply an HTTPS paper URL or a DOI for {project}.")
    if not re.fullmatch(r"refs/(?:heads|tags)/[A-Za-z0-9/._-]+|refs/pull/[0-9]+/head|[0-9a-f]{40}", ref):
        sys.exit(f"Supply a full branch, tag, PR ref or commit for {project}.")
    paper["browser_port"] = int(browser_port) + index
duration = "00:25:00" if mode == "smoke" else f"{days}-00:00:00"
request = dict(papers=papers, mode=mode, duration=duration, parallel=int(parallel), settings=settings)
if resume:
    if not re.fullmatch("[0-9a-f]{40}",papers[0]["ref"]):
        sys.exit("Pin the saved commit when resuming.")
    request["resume_job"]=resume
for field, variable, setting in (("muse_root", "ARC_REPRODUCTION_MUSE_ROOT", "runtime_root"),
                                 ("sif", "ARC_REPRODUCTION_SIF", "ubuntu_sif")):
    value = os.environ.get(variable) or settings["storage"][setting]
    if value:
        if not value.startswith("/") or any(c in value for c in "\r\n\0"):
            sys.exit(f"{variable} must be an absolute path on ARC.")
        request[field] = value
if pdf:
    max_pdf_bytes = 32 * 1024**2
    try:
        with os.fdopen(os.open(pdf, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                sys.exit("--pdf takes one regular PDF file.")
            data = stream.read(max_pdf_bytes + 1)
    except OSError as exc:
        sys.exit(f"Cannot read the supplied PDF: {exc.strerror}")
    if len(data) > max_pdf_bytes or not data.startswith(b"%PDF-"):
        sys.exit("Supply a PDF no larger than 32 MiB.")
    request["pdf_sha256"] = hashlib.sha256(data).hexdigest()
    Path(path).with_name("paper-input.pdf").write_bytes(data)
Path(path).write_text(json.dumps(request))
PY

if [[ "$dry_run" == true ]]; then
  python3 -m json.tool "$stage/request.json"
  exit 0
fi
# Keep the sandbox path used by saved evidence and run receipts.
cp -R "$root/study-tools" "$stage/research"
payload=(request.json research)
if [[ -n "$pdf" ]]; then payload+=(paper-input.pdf); fi
COPYFILE_DISABLE=1 tar --format=pax --no-xattrs --exclude=__pycache__ -czf "$stage/payload.tgz" \
  -C "$stage" "${payload[@]}" -C "$root" deploy
job=$("${connection[@]}" "$arc" '
  set -eu
  umask 077
  submissions="$HOME/.local/share/arc-reproduction/submissions"
  backups="$HOME/.local/share/arc-reproduction/backups"
  mkdir -p "$submissions" "$backups"
  chmod 700 "$HOME/.local/share/arc-reproduction" "$submissions" "$backups"
  input=$(mktemp -d "$submissions/launch.XXXXXXXX")
  cleanup_unsubmitted_pdf() { rm -f -- "$input/paper-input.pdf"; }
  trap cleanup_unsubmitted_pdf EXIT
  tar --warning=no-unknown-keyword -xzf - -C "$input"
  read -r project count parallel duration cpus memory account node partition qos < <(python3 "$input/deploy/openshell-job-config.py" submission "$input/request.json")
  args=(--time="$duration" --cpus-per-task="$cpus" --mem="${memory}G" --partition="$partition")
  if [[ "$qos" != - ]]; then args+=(--qos="$qos"); fi
  if [[ "$account" != - ]]; then args+=(--account="$account"); fi
  if [[ "$node" != - ]]; then args+=(--nodelist="$node"); fi
  if (( count > 1 )); then
    project=papers
    args+=(--array="0-$((count-1))%$parallel")
  fi
  job=$(sbatch --parsable --job-name="repro-$project" --chdir="$input" \
    --output="$input/slurm-%j.log" "${args[@]}" "$input/deploy/run-openshell-study.sbatch" "$input")
  trap - EXIT
  printf "%s\n" "$job"
' < "$stage/payload.tgz")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected ARC submission response: $job" >&2; exit 1; }
if [[ -n "$manifest" ]]; then
  python3 - "$stage/request.json" "$job" <<'PY'
import json, sys
papers = json.load(open(sys.argv[1]))["papers"]
for index, paper in enumerate(papers):
    job = sys.argv[2] if len(papers) == 1 else f"{sys.argv[2]}_{index}"
    print(job, paper["project"], "browser port", paper["browser_port"])
PY
  printf 'Use bash %q status --job JOB_ID for each entry.\n' "$root/arc-openclaw"
  exit 0
fi
project=$1
printf 'ARC job %s queued for %s.\n' "$job" "$project"
if [[ "$mode" == research ]]; then
  printf 'Repository backup on ARC: ~/.local/share/arc-reproduction/backups/%s-%s.tar.gz\n' "$project" "$job"
  printf 'Connect when ready with:\n  '
  if [[ -n ${ARC_SSH_ADDRESS:-} ]]; then printf 'ARC_SSH_ADDRESS=%q ' "$ARC_SSH_ADDRESS"; fi
  printf 'bash %q attach --job %q\n' "$root/arc-openclaw" "$job"
fi
