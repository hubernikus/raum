# Type stubs of the native module built from crates/raum-py.

from os import PathLike
from typing import final

import numpy as np
from numpy.typing import ArrayLike, NDArray

@final
class PointCloud:
    def __init__(self, positions: ArrayLike) -> None: ...
    def __len__(self) -> int: ...
    @property
    def positions(self) -> NDArray[np.float32]: ...
    @property
    def attributes(self) -> dict[str, NDArray[np.float32] | NDArray[np.int32]]: ...
    def transform(self, matrix: ArrayLike) -> None: ...

def read(path: str | PathLike[str]) -> PointCloud: ...

# Keyword-only, so shadowing the builtin is harmless; the name matches the docs.
def write(path: str | PathLike[str], cloud: PointCloud, *, ascii: bool = False) -> None: ...  # noqa: A002
