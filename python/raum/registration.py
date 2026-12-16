"""Local registration: point-to-point, point-to-plane, GICP and VGICP ICP, as small_gicp."""

from raum._raum import (
    RegistrationResult,
    evaluate_registration,
    icp,
    icp_batch,
    preprocess_points,
)

__all__ = [
    "RegistrationResult",
    "evaluate_registration",
    "icp",
    "icp_batch",
    "preprocess_points",
]
