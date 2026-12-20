import ast
import io
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("reproduction", "scripts", "tests")
ALLOWED_COMMENT_MARKERS = ("noqa", "type:", "pragma")
HASH_OWNER = "reproduction/runlog.py"
HASH_FUNCS = {"sha256", "sha1", "md5", "blake2b"}
EXPENSIVE_PREFIXES = ("louvain",)


def _rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _uses_module_doc(tree):
    return any(isinstance(n, ast.Name) and n.id == "__doc__" for n in ast.walk(tree))


def check_no_comment(path, src, tree):
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type != tokenize.COMMENT:
            continue
        if tok.start[0] == 1 and tok.string.startswith("#!"):
            continue
        if any(m in tok.string for m in ALLOWED_COMMENT_MARKERS):
            continue
        out.append((tok.start[0], "no-comment", "xoa comment; dat ten ham/bien ro nghia hoac viet test"))
    keep_module_doc = _uses_module_doc(tree)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            if isinstance(node, ast.Module) and keep_module_doc:
                continue
            out.append((body[0].lineno, "no-comment", "xoa docstring"))
    return out


def _call_name(call):
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


FILE_READERS = {"read_bytes", "read_text", "read", "open"}


def _reads_file(node):
    return any(isinstance(n, ast.Call) and _call_name(n) in FILE_READERS for n in ast.walk(node))


def check_raw_hash(path, src, tree):
    if _rel(path) == HASH_OWNER:
        return []
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name in HASH_FUNCS | {"update", "new", "file_digest"} and any(_reads_file(a) for a in node.args):
            out.append((node.lineno, "raw-hash", "bam noi dung file bang runlog.file_hash / runlog.code_hash (CRLF -> LF)"))
    return out


def _target_names(target):
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _expensive_calls(nodes):
    for root in nodes:
        for n in ast.walk(root):
            if isinstance(n, ast.Call) and _call_name(n).lower().startswith(EXPENSIVE_PREFIXES):
                yield n


def _loop_invariant(call, loop_vars):
    used = set()
    for arg in list(call.args) + [k.value for k in call.keywords]:
        used |= _names(arg)
    return not (used & loop_vars)


def check_expensive_in_loop(path, src, tree):
    out, seen = [], set()

    def flag(call):
        if call.lineno not in seen:
            seen.add(call.lineno)
            out.append((call.lineno, "expensive-in-loop",
                        f"{_call_name(call)}() khong phu thuoc bien vong lap: tinh mot lan ngoai vong lap"))

    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            loop_vars = _target_names(node.target)
            for call in _expensive_calls(node.body):
                if _loop_invariant(call, loop_vars):
                    flag(call)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            gens = node.generators
            loop_vars = set().union(*(_target_names(g.target) for g in gens))
            inner = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            inner += [cond for g in gens for cond in g.ifs] + [g.iter for g in gens[1:]]
            for call in _expensive_calls(inner):
                if _loop_invariant(call, loop_vars):
                    flag(call)
    return out


RULES = (check_no_comment, check_raw_hash, check_expensive_in_loop)


def lint_file(path):
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    problems = []
    for rule in RULES:
        problems += [(_rel(path), line, code, msg) for line, code, msg in rule(path, src, tree)]
    return sorted(problems)


def lint_repo(root=ROOT):
    problems = []
    for folder in FOLDERS:
        for path in sorted((Path(root) / folder).glob("*.py")):
            problems += lint_file(path)
    return problems


def main(argv):
    problems = []
    if argv:
        for name in argv:
            problems += lint_file(name)
    else:
        problems = lint_repo()
    for path, line, code, msg in problems:
        print(f"{path}:{line}: {code}: {msg}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
