"""Registration.

Local: point-to-point, point-to-plane, GICP, VGICP, symmetric, colored ICP, NDT.
Global, from given correspondences: `ransac` as Open3D's
`registration_ransac_based_on_correspondence`, and `robust` as KISS-Matcher's `prune_and_solve`.
"""

from raum._raum import (
    RansacResult,
    RegistrationResult,
    RobustResult,
    evaluate_registration,
    icp,
    icp_batch,
    preprocess_points,
)
from raum._raum import ransac_registration as ransac
from raum._raum import robust_registration as robust

__all__ = [
    "RansacResult",
    "RegistrationResult",
    "RobustResult",
    "evaluate_registration",
    "icp",
    "icp_batch",
    "preprocess_points",
    "ransac",
    "robust",
]
