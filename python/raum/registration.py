"""Local registration: point-to-point, point-to-plane, GICP, VGICP, symmetric, colored ICP, NDT."""

from raum._raum import (
    IcpTarget,
    RegistrationResult,
    evaluate_registration,
    icp,
    icp_batch,
    preprocess_points,
)

__all__ = [
    "IcpTarget",
    "RegistrationResult",
    "evaluate_registration",
    "icp",
    "icp_batch",
    "preprocess_points",
]
