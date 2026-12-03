"""Assemble notebooks/final_ml_project.ipynb from nb_part*.py and (optionally) execute it.

    python src/build_notebook.py          # only build
    python src/build_notebook.py run      # build + execute (trains everything, exports the model)
"""
import re
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import nbhelp  # noqa: E402
import nb_part1, nb_part2, nb_part3, nb_part4  # noqa: E402,F401  (importing builds the cell list)

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
for kind, text in nbhelp.cells:
    nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "markdown" else nbf.v4.new_code_cell(text))
out = ROOT / "notebooks" / "final_ml_project.ipynb"
out.parent.mkdir(exist_ok=True)

if len(sys.argv) > 1 and sys.argv[1] == "run":
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    try:
        NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
    except CellExecutionError as exc:
        nbf.write(nb, out)
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(exc))
        print("FAILED CELL:")
        print(msg[:2500])
        print("...")
        print(msg[-1500:])
        sys.exit(1)
nbf.write(nb, out)
print("wrote", out.relative_to(ROOT), "with", len(nb.cells), "cells")
