"""The stubs in python/raum/_raum.pyi match what the compiled module exports."""

import inspect
import runpy
from collections.abc import Callable, Iterable
from pathlib import Path
from types import GetSetDescriptorType

import pytest

import raum._raum as native

# A .pyi is valid Python, so its classes and functions can be inspected like the module's.
STUB = runpy.run_path(str(Path(__file__).parents[1] / "raum" / "_raum.pyi"))
# Attributes that Python or PyO3 add to every class; __init__ is compared as the signature.
IMPLICIT = {
    "__dict__",
    "__doc__",
    "__final__",
    "__firstlineno__",
    "__init__",
    "__module__",
    "__new__",
    "__qualname__",
    "__static_attributes__",
    "__weakref__",
}


def public(names: Iterable[str]) -> set[str]:
    """Drop the names that start with an underscore."""
    return {n for n in names if not n.startswith("_")}


def params(obj: Callable[..., object]) -> list[tuple[str, object, bool]]:
    """List name, kind and whether there is a default, for every parameter but self."""
    sig = inspect.signature(obj)
    return [
        (p.name, p.kind, p.default is p.empty) for p in sig.parameters.values() if p.name != "self"
    ]


def test_module_names() -> None:
    """The stub declares exactly the public names of the module."""
    declared = [n for n, v in STUB.items() if getattr(v, "__module__", None) == STUB["__name__"]]
    assert public(declared) == public(dir(native))


@pytest.mark.parametrize("name", sorted(public(dir(native))))
def test_signatures(name: str) -> None:
    """Every class has the stub's members, and every callable the stub's parameters."""
    real, stub = getattr(native, name), STUB[name]
    assert params(real) == params(stub)
    if not inspect.isclass(real):
        return
    members = set(vars(real)) - IMPLICIT
    assert members == set(vars(stub)) - IMPLICIT
    for member in members:
        attr, stub_attr = vars(real)[member], vars(stub)[member]
        if isinstance(attr, GetSetDescriptorType):
            assert isinstance(stub_attr, property), member
        else:
            assert params(attr) == params(stub_attr), member
