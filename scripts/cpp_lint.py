"""Shared lexical helpers for source checks that run without a device compiler."""

import re

SUFFIXES = {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".ipp", ".cpp", ".cc", ".cxx", ".cu"}
LITERAL = (
    r'//[^\n]*|/\*[\s\S]*?\*/|R"(?P<delimiter>\w*)\([\s\S]*?\)(?P=delimiter)"'
    r"""|"(?:\\[\s\S]|[^"\\])*"|'(?:\\.|[^'\\])+'"""
)
NON_CODE = re.compile(LITERAL)


def code(source):
    """Blank comments and literals, preserving offsets and newlines."""
    return NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), source)


def pairs(tokens):
    """Index balanced spans, including nested initializer lists and calls."""
    opening = {")": "(", "]": "[", "}": "{"}
    stacks = {k: [] for k in opening.values()}
    result = {}
    for i, token in enumerate(tokens):
        if token in stacks:
            stacks[token].append(i)
        elif token in opening:
            stack = stacks[opening[token]]
            if stack:
                start = stack.pop()
                result[start] = i
                result[i] = start
    return result
