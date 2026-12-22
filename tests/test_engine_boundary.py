"""The sinc engine does not import the file reader or its FITS dependencies."""

import ast
from pathlib import Path

import sinchole

ENGINE = Path(sinchole.__file__).parent


def _imported_modules(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if not node.level:
                yield node.module


def test_engine_does_not_import_yippy():
    offenders = []
    for path in sorted(ENGINE.rglob("*.py")):
        for module in _imported_modules(path):
            top = module.split(".")
            if top[0] == "yippy":
                offenders.append((path.name, module))
    assert not offenders


def test_engine_does_not_import_astropy():
    offenders = [
        (path.name, module)
        for path in sorted(ENGINE.rglob("*.py"))
        for module in _imported_modules(path)
        if module.split(".")[0] == "astropy"
    ]
    assert not offenders


def test_kernel_weights_and_stencil_stay_importable():
    from sinchole.kernel import stencil, weights

    assert callable(weights)
    assert callable(stencil)
