"""Shared command-line arguments for native diagnostics and recorded well studies."""

import argparse
from pathlib import Path


def case_parser(description, *, config=None, capacity=None, parser=None):
    if parser is None:
        parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", required=True, type=Path)
    if config is not None:
        parser.add_argument("--config", type=Path, default=config)
    if capacity is not None:
        parser.add_argument("--capacity", type=int, default=capacity)
    return parser


def study_parser(description, **options):
    parser = case_parser(description, **options)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    return parser
