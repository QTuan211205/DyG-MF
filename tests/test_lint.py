import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lint


def codes(tmp_path, src, name="mod.py"):
    path = tmp_path / name
    path.write_text(src, encoding="utf-8")
    return [code for _, _, code, _ in lint.lint_file(path)]


def test_repo_is_clean():
    assert lint.lint_repo() == []


def test_no_comment_flags_comments_and_docstrings(tmp_path):
    src = '"""mo dau"""\nx = 1  # ghi chu\n# dong\ndef f():\n    """doc"""\n    return 1\n'
    assert codes(tmp_path, src).count("no-comment") == 4


def test_no_comment_keeps_markers_shebang_and_argparse_doc(tmp_path):
    src = '#!/usr/bin/env python\n"""help"""\nimport os  # noqa: F401\nprint(__doc__, "# khong phai comment")\n'
    assert codes(tmp_path, src) == []


def test_raw_hash_outside_runlog_is_flagged(tmp_path):
    src = "import hashlib\nh = hashlib.sha256(open('a', 'rb').read()).hexdigest()\n"
    assert codes(tmp_path, src) == ["raw-hash"]


def test_hashing_bytes_in_memory_is_allowed(tmp_path):
    src = "import hashlib\nh = hashlib.sha256(b'abc').hexdigest()\n"
    assert codes(tmp_path, src) == []


def test_hash_update_with_read_bytes_is_flagged(tmp_path):
    src = "import hashlib\nfrom pathlib import Path\nd = hashlib.sha256()\nd.update(Path('a').read_bytes())\n"
    assert codes(tmp_path, src) == ["raw-hash"]


def test_louvain_once_per_node_is_flagged(tmp_path):
    src = "def louvain(G):\n    return {}\n\ndef labels(G, nodes):\n    return [louvain(G)[v] for v in nodes]\n"
    assert codes(tmp_path, src) == ["expensive-in-loop"]


def test_louvain_once_per_seed_is_allowed(tmp_path):
    src = ("def louvain(G, seed):\n    return {}\n\n"
           "def stability(G, seeds):\n    out = []\n    for s in seeds:\n        out.append(louvain(G, seed=s))\n"
           "    return {v: c for c, v in enumerate(louvain(G, seed=0))}\n")
    assert codes(tmp_path, src) == []


def test_louvain_invariant_in_for_body_is_flagged(tmp_path):
    src = "def louvain(G):\n    return {}\n\ndef f(G, nodes):\n    for v in nodes:\n        part = louvain(G)\n"
    assert codes(tmp_path, src) == ["expensive-in-loop"]
