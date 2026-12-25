#!/usr/bin/env python3
"""Convert a legacy PhysiCell settings file into the standalone YAML schema."""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python" / "physicell"))
try:
    from _xml import convert as convert
    from _xml import xml_to_yaml
    from _xml import yaml_lines as yaml_lines
finally:
    sys.path.pop(0)


def dump_model(root, destination):
    Path(destination).write_text(xml_to_yaml(root), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("yaml", type=Path)
    args = parser.parse_args()
    dump_model(ET.parse(args.xml).getroot(), args.yaml)
