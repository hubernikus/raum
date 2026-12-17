"""Collision shapes ported from rucoal, a Rust port of coal: primitives and convex polytopes.

Shapes store float32 sizes in meters; mass properties are computed in float64 from them, as
coal computes them, and rounded to float32 once. Distance and collision queries follow in
later releases.
"""

from raum._raum import Shape

__all__ = ["Shape"]
