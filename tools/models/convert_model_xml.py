#!/usr/bin/env python3
"""Migrate legacy PhysiCell XML to the active YAML schema."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import physicell_api as api
import yaml
from physicell import Model, messages

if __package__:
    from .xml_config import read_xml
else:
    from xml_config import read_xml


def write_model(settings, output, *, input_root):
    data = Model.from_object(messages.to_object(settings), input_root=input_root).to_bytes()
    resolved = Model.from_object(api.Model.InitFromPackedBuf(data), input_root=input_root)
    text = yaml.safe_dump(messages.plain(resolved.settings), sort_keys=False, allow_unicode=True)
    Path(output).write_text(text, encoding="utf-8")


def dump_model(root, output, *, input_root=None):
    path = Path(output)
    write_model(read_xml(root), path, input_root=input_root or path.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("yaml", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-root", type=Path, help="Resolve relative XML inputs from this directory (default: XML directory)")
    args = parser.parse_args()
    if (args.yaml is None) == (args.output is None):
        parser.error("Supply one output path as a positional argument or with --output")
    dump_model(ET.parse(args.xml).getroot(), args.output or args.yaml, input_root=args.input_root or args.xml.parent)


if __name__ == "__main__":
    main()
