"""Oracle tests for the actual group Flow's copy and documentation requirements."""
import ast
from pathlib import Path
import numpy as np
import pytest
from ch3calc._validation import finite_array

@pytest.mark.parametrize('value', [np.array([1.,2.]), np.array([[3.]]), np.array([0.]), np.array([[1.,2.],[3.,4.]]), np.random.default_rng(42).normal(size=5)])
def test_finite_array_returns_independent_float64(value):
    expected = value.copy()
    out = finite_array(value, 'value')
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float64
    out.flat[0] = 99.
    np.testing.assert_array_equal(value, expected)

SOURCES = sorted((Path(__file__).resolve().parents[1] / 'src' / 'ch3calc').glob('*.py'))

@pytest.mark.parametrize('path', SOURCES, ids=lambda p:p.name)
def test_numpy_docstrings_and_annotations(path):
    for fn in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if not isinstance(fn, ast.FunctionDef):
            continue
        doc = ast.get_docstring(fn) or ''
        for heading in ('Parameters', 'Returns', 'Raises', 'Complexity'):
            assert heading+'\n' in doc, f'{path.name}:{fn.name} missing {heading}'
        assert fn.returns is not None
        assert all(a.annotation is not None for a in fn.args.args + fn.args.kwonlyargs)
