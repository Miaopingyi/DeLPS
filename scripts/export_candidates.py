"""Export teacher descriptions from a Python dictionary to JSON."""

import ast
import json
import sys
from pathlib import Path

tree = ast.parse(Path(sys.argv[1]).read_text())
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        getattr(n, "id", None) == "BIOMEDCOOP_TEMPLATES" for n in node.targets
    ):
        with Path(sys.argv[2]).open("x") as out:
            json.dump(ast.literal_eval(node.value), out, ensure_ascii=False, indent=2)
        break
else:
    sys.exit("No literal BIOMEDCOOP_TEMPLATES found")
