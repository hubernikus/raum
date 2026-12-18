"""Collision shapes and queries ported from rucoal, a Rust port of coal.

Shapes store float32 sizes in meters; mass properties are computed in float64 from them, as
coal computes them, and rounded to float32 once. `distance` and `collide` run coal's closed
forms, else GJK and EPA, in float64 on pairs of posed shapes and return float32 results.
"""

from raum._raum import Shape, collide, distance

__all__ = ["Shape", "collide", "distance"]
