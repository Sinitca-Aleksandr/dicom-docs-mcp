"""Purity check of the ``dicom_docs_mcp.domain`` package (plan §4, §7.4).

The package must stay pure: no I/O, no logging, no imports outside a small allow-list, no
module-level mutable state and ``from __future__ import annotations`` in every module. The
checker works on the AST of every module, and its own tests feed it violating and pure sources.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[3] / "src" / "dicom_docs_mcp" / "domain"

PURE_IMPORT_ROOTS = {
    "__future__",
    "re",
    "dataclasses",
    "difflib",
    "enum",
    "typing",
    "collections",
    "types",
}
"""Top-level modules the domain package may import: pure computation only."""

PURE_PROJECT_IMPORTS = {"dicom_docs_mcp.constants"}
"""Project modules the domain package may import besides its own."""

FORBIDDEN_CALLS = {
    "print",
    "open",
    "input",
    "breakpoint",
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
}
"""Functions that write to a stream, open a file, or execute and expose code."""

FORBIDDEN_METHODS = {
    "open",
    "read",
    "write",
    "read_text",
    "read_bytes",
    "write_text",
    "write_bytes",
    "readline",
    "readlines",
    "writelines",
    "mkdir",
    "unlink",
    "rmdir",
    "rename",
    "iterdir",
    "rglob",
    "connect",
    "getLogger",
    "basicConfig",
    "import_module",
}
"""Method names that exist only on files, paths, connections, loggers and importers."""

FORBIDDEN_NAMES = {"__builtins__", "__import__", "__loader__", "__spec__"}
"""Names that give indirect access to imports and the module machinery."""

IMMUTABLE_CALLS = {"MappingProxyType", "tuple", "frozenset"}
"""Calls whose result is immutable whatever their arguments are."""


def _called_name(func: ast.expr) -> str:
    """Return the bare or attribute name of the callee ``func``, or ``""``."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_re_compile(func: ast.expr) -> bool:
    """Return True only for ``re.compile``, which yields an immutable pattern."""
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "compile"
        and isinstance(func.value, ast.Name)
        and func.value.id == "re"
    )


def _forbidden_call(node: ast.Call) -> str:
    """Return the callee's name when ``node`` does I/O, logging or code execution, else ``""``."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id if func.id in FORBIDDEN_CALLS else ""
    if isinstance(func, ast.Attribute):
        if _is_re_compile(func):
            return ""
        return func.attr if func.attr in FORBIDDEN_CALLS | FORBIDDEN_METHODS else ""
    return ""


def _import_paths(tree: ast.Module) -> list[tuple[str, int]]:
    """Return ``(dotted path, relative level)`` of every import of ``tree``."""
    paths: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            paths += [(alias.name, 0) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            paths.append((node.module or "", node.level))
    return paths


def _scope_statements(stmts: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the statements of a module or class scope, descending into control flow only."""
    for stmt in stmts:
        yield stmt
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                yield from _scope_statements([child])
            elif isinstance(child, ast.ExceptHandler):
                yield from _scope_statements(child.body)


def _is_immutable(node: ast.expr) -> bool:
    """Return True when ``node`` can only evaluate to an immutable value."""
    if isinstance(node, ast.Constant | ast.Name | ast.Attribute | ast.Compare):
        return True
    if isinstance(node, ast.Tuple):
        return all(_is_immutable(item) for item in node.elts)
    if isinstance(node, ast.Call):
        return _called_name(node.func) in IMMUTABLE_CALLS or _is_re_compile(node.func)
    if isinstance(node, ast.UnaryOp):
        return _is_immutable(node.operand)
    if isinstance(node, ast.Subscript):
        return _is_immutable(node.value)
    if isinstance(node, ast.IfExp):
        return _is_immutable(node.body) and _is_immutable(node.orelse)
    if isinstance(node, ast.BoolOp):
        return all(_is_immutable(value) for value in node.values)
    if isinstance(node, ast.BinOp):
        return _is_immutable(node.left) and _is_immutable(node.right)
    if isinstance(node, ast.JoinedStr):
        return True
    return False


def _state_problems(stmts: list[ast.stmt], where: str) -> list[str]:
    """Return one message per statement of a module or class scope that creates mutable state."""
    problems: list[str] = []
    for stmt in _scope_statements(stmts):
        if isinstance(stmt, ast.AugAssign):
            problems.append(f"{where}:{stmt.lineno} augmented assignment {ast.unparse(stmt)}")
            continue
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
            value = stmt.value
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
            continue
        if not all(isinstance(target, ast.Name) for target in targets):
            problems.append(f"{where}:{stmt.lineno} assignment to a part of an object")
        elif not _is_immutable(value):
            problems.append(f"{where}:{stmt.lineno} mutable value {ast.unparse(stmt)}")
    return problems


def _has_future_annotations(tree: ast.Module) -> bool:
    """Return True when the module starts with ``from __future__ import annotations``."""
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and "annotations" in [alias.name for alias in node.names]
        for node in tree.body
    )


def _purity_problems(tree: ast.Module, where: str) -> list[str]:
    """Return one message per import, call or statement through which a module is impure."""
    problems: list[str] = []
    for path, level in _import_paths(tree):
        allowed = level == 1 or (
            level == 0 and (path.split(".")[0] in PURE_IMPORT_ROOTS or path in PURE_PROJECT_IMPORTS)
        )
        if not allowed:
            problems.append(f"{where}: import of {'.' * level}{path}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = _forbidden_call(node)
            if callee:
                problems.append(f"{where}:{node.lineno} call of {callee}()")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{where}:{node.lineno} use of {node.id}")
        elif isinstance(node, ast.Global | ast.Nonlocal):
            problems.append(f"{where}:{node.lineno} {type(node).__name__.lower()} statement")
    problems += _state_problems(tree.body, where)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            problems += _state_problems(node.body, f"{where}:{node.lineno}")
    if not _has_future_annotations(tree):
        problems.append(f"{where}: missing 'from __future__ import annotations'")
    return problems


DOMAIN_MODULES = {
    path.relative_to(PACKAGE_DIR).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
    for path in sorted(PACKAGE_DIR.rglob("*.py"))
}


def test_purity_check_sees_the_whole_domain_package() -> None:
    assert {"__init__.py", "tags.py", "uids.py", "parts.py"} <= set(DOMAIN_MODULES)


@pytest.mark.parametrize("module", sorted(DOMAIN_MODULES))
def test_domain_modules_are_pure(module: str) -> None:
    assert _purity_problems(DOMAIN_MODULES[module], module) == []


IMPURE_SOURCES = [
    ("import os", "import of os"),
    ("import logging", "import of logging"),
    ("from pathlib import Path", "import of pathlib"),
    ("from dicom_docs_mcp.index import reader", "import of dicom_docs_mcp.index"),
    ("from ..constants import PARTS", "import of ..constants"),
    ("import dicom_docs_mcp.constants, sys", "import of sys"),
    ("X = []", "mutable value X = []"),
    ("X: dict[str, int] = {}", "mutable value"),
    ("X = set()", "mutable value"),
    ("X = [re.compile('a')]", "mutable value"),
    ("X = {i: i for i in range(3)}", "mutable value"),
    ("X = sorted([3, 1])", "mutable value"),
    ("X = make_mutable()", "mutable value"),
    ("COUNT = 0\nCOUNT += 1", "augmented assignment"),
    ("X = [1]\nX[0] = 2", "part of an object"),
    ("X = C()\nX.attr = 1", "part of an object"),
    ("if True:\n    X = []", "mutable value"),
    ("try:\n    X = []\nexcept ImportError:\n    pass", "mutable value"),
    ("class C:\n    NAMES = ['a']", "mutable value"),
    ("def f() -> None:\n    global X", "global statement"),
    ("def f() -> None:\n    def g() -> None:\n        nonlocal y", "nonlocal statement"),
    ("print('x')", "call of print()"),
    ("open('x')", "call of open()"),
    ("path.open('x')", "call of open()"),
    ("path.read_text()", "call of read_text()"),
    ("logging.getLogger('x')", "call of getLogger()"),
    ("eval('1')", "call of eval()"),
    ("compile('1', 'x', 'eval')", "call of compile()"),
    ("other.compile('x')", "call of compile()"),
    ("__import__('os')", "call of __import__()"),
    ("__builtins__['open']", "use of __builtins__"),
]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (f"from __future__ import annotations\n{source}", expected)
        for source, expected in IMPURE_SOURCES
    ],
    ids=[source for source, _ in IMPURE_SOURCES],
)
def test_purity_check_names_every_violation(source: str, expected: str) -> None:
    problems = _purity_problems(ast.parse(source), "bad.py")
    assert len([problem for problem in problems if expected in problem]) == 1


def test_purity_check_reports_a_missing_future_import() -> None:
    assert _purity_problems(ast.parse("X = 1"), "bad.py") == [
        "bad.py: missing 'from __future__ import annotations'"
    ]


PURE_SOURCE = """
from __future__ import annotations

import re
from types import MappingProxyType
from typing import TYPE_CHECKING

from dicom_docs_mcp.constants import PARTS

X = (1, "a")
RE = re.compile("a")
M = MappingProxyType({part.id: part for part in PARTS})
LABEL = f"part {len(PARTS)}"


def f(items: list[str]) -> list[str]:
    result = []
    for item in items:
        result.append(item)
    return result


class C:
    NAMES = ("a", "b")

    def __init__(self) -> None:
        self.values: list[int] = []


if TYPE_CHECKING:
    ALIAS = PARTS
"""


def test_purity_check_accepts_a_pure_module() -> None:
    assert _purity_problems(ast.parse(PURE_SOURCE), "good.py") == []
    assert (
        _purity_problems(ast.parse("from __future__ import annotations\n__all__ = []"), "g") == []
    )
