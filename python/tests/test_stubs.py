"""The stubs in python/raum/_raum.pyi match what the compiled module exports."""

import ast
import inspect
from collections.abc import Callable, Iterable
from pathlib import Path
from types import GetSetDescriptorType

import pytest

import raum._raum as native

# Parsed, not imported: stubs may use typing names that exist only for type checkers.
STUB = ast.parse((Path(__file__).parents[1] / "raum" / "_raum.pyi").read_text())
# Attributes every class has, which a stub need not repeat; __init__ is compared as the signature.
IMPLICIT = set(dir(object)) | {"__dict__", "__module__", "__weakref__"}

type Params = list[tuple[str, object, bool]]
type Def = ast.FunctionDef | ast.ClassDef


def public(names: Iterable[str]) -> set[str]:
    """Drop the names that start with an underscore."""
    return {n for n in names if not n.startswith("_")}


def defs(body: list[ast.stmt]) -> dict[str, Def]:
    """Map the classes and functions in `body` by name; a property maps to its getter."""
    out: dict[str, Def] = {}
    for s in body:
        if isinstance(s, ast.FunctionDef | ast.ClassDef):
            out.setdefault(s.name, s)
    return out


def real_params(obj: Callable[..., object]) -> Params:
    """List name, kind and whether there is a default, for every parameter but self."""
    params = inspect.signature(obj).parameters.values()
    return [(p.name, p.kind, p.default is not p.empty) for p in params if p.name != "self"]


def stub_params(func: ast.FunctionDef) -> Params:
    """List name, kind and whether there is a default, as real_params does, from the stub."""
    a, kind = func.args, inspect.Parameter
    positional: list[tuple[ast.arg, object]] = [(x, kind.POSITIONAL_ONLY) for x in a.posonlyargs]
    positional += [(x, kind.POSITIONAL_OR_KEYWORD) for x in a.args]
    first_default = len(positional) - len(a.defaults)
    out: Params = [(x.arg, k, i >= first_default) for i, (x, k) in enumerate(positional)]
    if a.vararg:
        out.append((a.vararg.arg, kind.VAR_POSITIONAL, False))
    out += [
        (x.arg, kind.KEYWORD_ONLY, d is not None)
        for x, d in zip(a.kwonlyargs, a.kw_defaults, strict=True)
    ]
    if a.kwarg:
        out.append((a.kwarg.arg, kind.VAR_KEYWORD, False))
    return [p for p in out if p[0] != "self"]


def is_property(func: ast.FunctionDef) -> bool:
    """Tell whether the stub declares `func` as a property."""
    return any(isinstance(d, ast.Name) and d.id == "property" for d in func.decorator_list)


def test_module_names() -> None:
    """The stub declares exactly the public names of the module."""
    assert public(defs(STUB.body)) == public(dir(native))


@pytest.mark.parametrize("name", sorted(public(dir(native))))
def test_signatures(name: str) -> None:
    """Every class has the stub's members, and every callable the stub's parameters."""
    real, stub = getattr(native, name), defs(STUB.body)[name]
    if isinstance(stub, ast.FunctionDef):
        assert real_params(real) == stub_params(stub)
        return
    members = defs(stub.body)
    init = members.get("__init__")
    if isinstance(init, ast.FunctionDef):
        assert real_params(real) == stub_params(init)
    assert set(vars(real)) - IMPLICIT == set(members) - IMPLICIT
    for member in sorted(set(members) - IMPLICIT):
        stub_member = members[member]
        assert isinstance(stub_member, ast.FunctionDef), member
        if isinstance(vars(real)[member], GetSetDescriptorType):
            assert is_property(stub_member), member
        else:
            assert real_params(getattr(real, member)) == stub_params(stub_member), member
