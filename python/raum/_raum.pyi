# Type stubs of the native module built from crates/raum-py.

from typing import final

import numpy as np
from numpy.typing import ArrayLike, NDArray

@final
class PointCloud:
    def __init__(self, positions: ArrayLike) -> None: ...
    def __len__(self) -> int: ...
    @property
    def positions(self) -> NDArray[np.float32]: ...
    def transform(self, matrix: ArrayLike) -> None: ...
