"""Export Python syntax, literal values, and source locations without executing it."""

import ast
import json
import sys
from pathlib import Path


def encode(node):
    if isinstance(node, ast.AST):
        fields = {key: encode(value) for key, value in ast.iter_fields(node)}
        fields["node"] = type(node).__name__
        if isinstance(node, ast.Constant):
            fields["literal_kind"] = type(node.value).__name__
        if hasattr(node, "lineno"):
            fields["line"] = node.lineno
            fields["column"] = node.col_offset
            fields["end_line"] = node.end_lineno
            fields["end_column"] = node.end_col_offset
        return fields
    if isinstance(node, list):
        return [encode(item) for item in node]
    if isinstance(node, (bytes, complex)) or node is Ellipsis:
        return {"literal": repr(node), "type": type(node).__name__}
    return node


def main():
    path = Path(sys.argv[1])
    with path.open("rb") as source:
        tree = ast.parse(source.read(), filename=str(path))
    print(json.dumps(encode(tree), ensure_ascii=True))


if __name__ == "__main__":
    main()
