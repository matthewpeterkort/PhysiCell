"""Check repository-relative Markdown links, headings and benchmark citations."""

import argparse
import re
import subprocess
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit


def tracked_files(root: Path) -> set[Path]:
    raw = subprocess.check_output(["git", "-C", root, "ls-files", "-z"])
    return {root / name for name in raw.decode().split("\0") if name}


def markdown_lines(path: Path):
    fence = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if fence:
            if re.fullmatch(r" {0,3}" + fence + r"\s*", line):
                fence = None
            continue
        match = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if match:
            marker = match[1]
            fence = marker[0] + "{" + str(len(marker)) + ",}"
            continue
        yield number, line


@cache
def anchors(path: Path) -> set[str]:
    used = set()
    for _, line in markdown_lines(path):
        used.update(re.findall(r"""<(?:a|h[1-6])\b[^>]*?(?:id|name)=["']([^"']+)["']""", line))
        heading = re.match(r" {0,3}#{1,6}\s+(.+)", line)
        if not heading:
            continue
        label = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading[1]).strip()
        stem = re.sub(r"[^\w -]", "", label.lower()).replace(" ", "-")
        anchor, suffix = stem, 0
        while anchor in used:
            suffix += 1
            anchor = f"{stem}-{suffix}"
        used.add(anchor)
    return used


def links(line: str):
    line = re.sub(r"(`+).*?\1", "", line)
    for match in re.finditer(r"\]\(\s*(?:<([^>]+)>|((?:[^\s()]|\([^()]*\))+))", line):
        yield match[1] or match[2]
    definition = re.match(r" {0,3}\[[^]]+\]:\s*<?([^\s>]+)", line)
    if definition:
        yield definition[1]


@cache
def yaml_records(path: Path) -> set[str]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return set(data.get("records", {})) if isinstance(data, dict) else set()


def check(root: Path) -> list[str]:
    files = tracked_files(root)
    pages = {path for path in files if path.suffix.lower() == ".md" and path.is_file()}
    benchmark_dir = root / "docs/benchmarks"
    uncited = {path for path in files - pages if path.is_relative_to(benchmark_dir)}
    problems = []
    for page in sorted(pages):
        for number, line in markdown_lines(page):
            for link in links(line):
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                relative = unquote(url.path)
                base = root if relative.startswith("/") else page.parent
                target = (base / relative.lstrip("/")).resolve() if relative else page
                anchor = unquote(url.fragment)
                source = f"{page.relative_to(root)}:{number}"
                if not target.is_relative_to(root) or not target.exists():
                    problems.append(f"{source} missing target {link}")
                elif anchor and target.suffix.lower() == ".md" and anchor not in anchors(target):
                    problems.append(f"{source} missing heading {link}")
                elif anchor and target.suffix.lower() in {".yaml", ".yml"} and anchor not in yaml_records(target):
                    problems.append(f"{source} missing YAML record {link}")
                else:
                    uncited.discard(target)
    problems.extend(f"Uncited benchmark file {path.relative_to(root)}" for path in sorted(uncited))
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    errors = check(parser.parse_args().root.resolve())
    if errors:
        raise SystemExit("\n".join(errors))
    print("Markdown links, anchors and benchmark citations passed.")
