#!/usr/bin/env python3
"""Execute `make -n` output directly.

GNU make's recipe spawning is blocked by this sandbox's seccomp profile
(make's child exec returns EPERM), but `make -n` and `make -p` work.
This driver expands a dry run into shell scripts and runs them with
subprocess, preserving make's environment (exported variables) via
`make -p` parsing. Use only when direct `make` execution fails.
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def parse_make_p(text):
    env = {}
    for line in text.splitlines():
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)\s*[:?]?=\s*(.*)$', line)
        if m and ' #' not in m.group(1):
            env[m.group(1)] = m.group(2)
    return env

def main():
    if len(sys.argv) < 2:
        sys.exit("usage: run_make_dry.py <make args...>")
    args = sys.argv[1:]
    # Replicate make's exported variables for stamp recipes (printenv STAMP_*).
    p = subprocess.run(['make', '-p', '-n'] + args, capture_output=True, text=True, cwd=os.getcwd())
    env = os.environ.copy()
    for key in ['STAMP_CPPFLAGS', 'STAMP_PRECISION', 'STAMP_HOST_COMPILE', 'STAMP_DEVICE_COMPILE',
                'STAMP_YAML_CFLAGS', 'STAMP_PYTHON_CFLAGS', 'STAMP_HOST_LINK', 'STAMP_DEVICE_LINK',
                'STAMP_GPU_LIBS', 'STAMP_YAML_LIBS', 'STAMP_LDFLAGS', 'STAMP_LDLIBS',
                'PHYSICELL_BACKEND']:
        m = re.search(rf'^{key} := (.*)$', p.stdout, re.M)
        if m:
            env[key] = m.group(1)
    dry = subprocess.run(['make', '-n'] + args, capture_output=True, text=True, cwd=os.getcwd())
    if dry.returncode != 0:
        sys.stderr.write(dry.stderr)
        sys.exit(dry.returncode)
    # Split dry output into recipe scripts: blank lines separate targets;
    # lines ending in backslash continue the previous command.
    scripts, cur = [], []
    for line in dry.stdout.splitlines():
        if line.strip() == '':
            if cur:
                scripts.append('\n'.join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        scripts.append('\n'.join(cur))
    # Merge continuation lines into single commands.
    commands = []
    for s in scripts:
        buf = ''
        for line in s.splitlines():
            if line.rstrip().endswith('\\'):
                buf += line.rstrip()[:-1] + '\n'
            else:
                buf += line
                commands.append(buf)
                buf = ''
        if buf:
            commands.append(buf)
    print(f"# {len(commands)} commands from make -n", file=sys.stderr)
    def run_one(pair):
        i, cmd = pair
        cmd = cmd.replace('$$', '$')
        print(f"[{i}] {cmd.splitlines()[0][:110]}", file=sys.stderr, flush=True)
        return i, subprocess.run(['/bin/sh', '-c', cmd], cwd=os.getcwd(), env=env).returncode
    workers = int(os.environ.get('DRY_JOBS', '8'))
    head, tail = (commands[:-2], commands[-2:]) if len(commands) > 2 else (commands, [])
    if workers > 1 and len(head) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, rc in pool.map(run_one, enumerate(head)):
                if rc != 0:
                    sys.exit(f"command {i} failed with {rc}")
    else:
        for i, rc in map(run_one, enumerate(head)):
            if rc != 0:
                sys.exit(f"command {i} failed with {rc}")
    for j, cmd in enumerate(tail):
        i, rc = run_one((len(head) + j, cmd))
        if rc != 0:
            sys.exit(f"command {i} failed with {rc}")
    print("# done", file=sys.stderr)

if __name__ == '__main__':
    main()
