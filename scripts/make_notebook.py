"""
Dong bo notebooks/kaggle_dygmf_reproduction.ipynb voi ma nguon: moi o `%%writefile <file>` duoc ghi lai tu <file> trong repo.

    python scripts/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_dygmf_reproduction.ipynb"


def main():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        head, _, _ = "".join(cell["source"]).partition("\n")
        if head.startswith("%%writefile "):
            source = (ROOT / head.split()[1]).read_text(encoding="utf-8").rstrip("\n")
            cell["source"] = f"{head}\n{source}".splitlines(keepends=True)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
