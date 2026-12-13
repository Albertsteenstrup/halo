"""The Modal launchers in competition_ft/modal mount and read by default only paths inside this checkout (or a container
path, URL or HF repo id), and no string in them names a person, this machine or the old out-of-repo layout. CPU only,
no Modal account, no network: the files are parsed with `ast`, and only module constants built from `Path` and
`__file__` are evaluated."""

import ast
import re
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_DIR = REPO_ROOT / "competition_ft" / "modal"
LAUNCHERS = sorted(LAUNCHER_DIR.glob("*.py"))
# The eval launcher runs this script from the mounted competition_ft/, so its defaults count too.
MARKER_CHECKED = [*LAUNCHERS, REPO_ROOT / "competition_ft" / "eval_ood_gate.py"]
OUTSIDE_MARKERS = ("albst", "/Users/", "/Volumes/", "workbench", "data_v1")
MOUNT_METHODS = ("add_local_dir", "add_local_file")
CONTAINER_ROOTS = ("/workspace/", "/vol/", "/cache/", "/tmp/")
HF_REPO_ID = re.compile(r"[\w.-]+/[\w.-]+")
DATA_FILE_SUFFIXES = (".jsonl", ".json", ".yaml", ".yml", ".py", ".gz", ".parquet", ".csv", ".txt")


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _evaluate(expr: ast.expr, path: Path, namespace: dict) -> object:
    return eval(compile(ast.Expression(expr), str(path), "eval"), namespace)


def _module_constants(path: Path, tree: ast.Module) -> dict:
    """Module-level names whose value evaluates from `Path`, `__file__` and the local side of `modal.is_local()`."""
    namespace = {"Path": Path, "__file__": str(path), "modal": types.SimpleNamespace(is_local=lambda: True)}
    for node in tree.body:
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        target = node.target if isinstance(node, ast.AnnAssign) and node.value is not None else target
        if isinstance(target, ast.Name):
            try:
                namespace[target.id] = _evaluate(node.value, path, namespace)
            except (NameError, AttributeError):
                continue
    return namespace


def _default_values(tree: ast.Module, namespace: dict) -> list[tuple[str, object]]:
    """(where, value) for every function-parameter default and every module constant named DEFAULT_*."""
    values = [(name, value) for name, value in namespace.items() if name.startswith("DEFAULT_")]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in [*node.args.defaults, *filter(None, node.args.kw_defaults)]:
                if isinstance(default, ast.Constant):
                    values.append((f"{node.name}:{default.lineno}", default.value))
                elif isinstance(default, ast.Name) and default.id in namespace:
                    values.append((f"{node.name}:{default.lineno}", namespace[default.id]))
    return values


def _is_allowed_path_token(token: str) -> bool:
    if "://" in token or token.startswith(CONTAINER_ROOTS):
        return True
    if (REPO_ROOT / token.split("/", 1)[0]).exists() and (REPO_ROOT / token).resolve().is_relative_to(REPO_ROOT):
        return True
    return bool(HF_REPO_ID.fullmatch(token)) and not token.endswith(DATA_FILE_SUFFIXES)


def test_the_three_launchers_are_checked():
    names = {"modal_train.py", "modal_eval_suite.py", "modal_rehearsal_answers.py"}
    assert names <= {p.name for p in LAUNCHERS}


def test_launcher_folder_is_not_a_regular_package():
    # A regular package named `modal` would shadow the Modal SDK for `python competition_ft/<script>.py`.
    assert not (LAUNCHER_DIR / "__init__.py").exists()


@pytest.mark.parametrize("path", MARKER_CHECKED, ids=lambda p: p.name)
def test_no_string_names_a_person_or_an_outside_path(path):
    hits = [
        (node.lineno, node.value)
        for node in ast.walk(_parse(path))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and any(marker in node.value for marker in OUTSIDE_MARKERS)
    ]
    assert hits == []


@pytest.mark.parametrize("path", LAUNCHERS, ids=lambda p: p.name)
def test_every_mount_resolves_inside_the_checkout(path):
    tree = _parse(path)
    namespace = _module_constants(path, tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MOUNT_METHODS:
            source = Path(_evaluate(node.args[0], path, namespace)).resolve()
            assert source.is_relative_to(REPO_ROOT), f"{path.name}:{node.lineno} mounts {source}"
            assert source.exists(), f"{path.name}:{node.lineno} mounts missing {source}"


@pytest.mark.parametrize("path", LAUNCHERS, ids=lambda p: p.name)
def test_every_default_path_resolves_inside_the_checkout(path):
    tree = _parse(path)
    values = _default_values(tree, _module_constants(path, tree))
    flat = [(where, v) for where, value in values for v in (value.values() if isinstance(value, dict) else [value])]
    outside = [
        (where, token)
        for where, value in flat
        if isinstance(value, str)
        for token in value.split()
        if "/" in token and not _is_allowed_path_token(token)
    ]
    assert outside == []
