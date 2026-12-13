"""Checklist mục 3: tự động quét src/ tìm hàm/thư viện bị cấm (RULES.md).

Dùng ast để chỉ xét import và thuộc tính được gọi trong MÃ THẬT (bỏ qua docstring/chú thích).
Oracle dùng np.linalg, scipy, sympy chỉ được nằm trong tests/.
"""
import ast
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
BANNED_MODULES = {"scipy", "sympy", "sklearn", "torch", "jax", "autograd"}
BANNED_ATTR_CHAINS = {"np.linalg", "numpy.linalg", "np.gradient", "np.cov", "np.var", "np.mean", "np.std",
                      "numpy.gradient", "numpy.cov", "numpy.var", "numpy.mean", "numpy.std"}


def _chain(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def violations(source: str, filename: str = "<src>") -> list[str]:
    out = []
    nodes = list(ast.walk(ast.parse(source)))
    aliases = {}
    banned = {"numpy.linalg", "numpy.gradient", "numpy.cov", "numpy.var",
              "numpy.mean", "numpy.std", "numpy.polyfit"}

    def forbidden(name):
        return (name.split(".")[0] in BANNED_MODULES or
                any(name == item or name.startswith(item + ".") for item in banned))

    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name.split(".")[0]] = item.name if item.asname else item.name.split(".")[0]
                if forbidden(item.name):
                    out.append(f"{filename}: import {item.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                full = node.module + "." + item.name
                aliases[item.asname or item.name] = full
                if forbidden(full) or (node.module == "numpy" and item.name == "*"):
                    out.append(f"{filename}: from {node.module} import {item.name}")
    for node in nodes:
        if isinstance(node, ast.Attribute):
            chain = _chain(node)
            first, _, rest = chain.partition(".")
            resolved = aliases.get(first, "numpy" if first == "np" else first)
            if rest:
                resolved += "." + rest
            if forbidden(resolved):
                out.append(f"{filename}: {chain}")
    return out


def test_src_has_no_banned_calls():
    hits = []
    for path in SRC.rglob("*.py"):
        hits += violations(path.read_text(encoding="utf-8"), path.name)
    assert not hits, "Phát hiện hàm bị cấm trong src/:\n" + "\n".join(sorted(set(hits)))


def test_scanner_itself_catches_violations():
    assert violations("import numpy as np\nx = np.linalg.inv(a)")
    assert violations("from scipy import optimize")
    assert violations("y = np.mean(v)")
    assert not violations('"""docstring nhắc np.linalg thì không sao"""\nx = 1')


def test_scanner_catches_alias_and_direct_import():
    assert violations('import numpy as n\nx = n.linalg.solve(a,b)')
    assert violations('from numpy import mean as m\nx = m(a)')
    assert violations('import numpy.linalg as la\nx = la.det(a)')
    assert violations('from numpy import polyfit\nx = polyfit(a,b,1)')
    assert not violations('import numpy as n\nx = n.sum(a)')


def test_scanner_catches_autograd_from_team_rules():
    assert violations('import autograd as ag\nx = ag.grad(f)(x)')
    assert violations('from autograd import grad')
