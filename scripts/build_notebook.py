"""Convert the percent-format experiment script into a Jupyter notebook.

Usage: python scripts/build_notebook.py notebooks/run_experiment.py notebooks/run_experiment.ipynb
"""
import re
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def convert(src, dst):
    text = open(src, encoding="utf-8").read()
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    cells = []
    if parts[0].strip():
        cells.append(new_code_cell(parts[0].strip()))
    for i in range(1, len(parts), 2):
        tag, body = parts[i], parts[i + 1].strip("\n")
        if "[markdown]" in tag:
            lines = [re.sub(r"^# ?", "", line) for line in body.splitlines()]
            cells.append(new_markdown_cell("\n".join(lines).strip()))
        elif body.strip():
            cells.append(new_code_cell(body.rstrip()))
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    nbformat.write(nb, dst)
    print(dst, len(cells), "cells")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
