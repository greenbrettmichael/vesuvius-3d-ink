"""Explicitly cleared 2.5D teacher models for compliant 3D ink distillation."""
from .hybrid_3d2d import (
    Hybrid3D2DTeacher,
    load_hybrid_3d2d_teacher,
    normalize_robust_mad,
    predict_surface_slab_2d,
)

__all__ = [
    "Hybrid3D2DTeacher",
    "load_hybrid_3d2d_teacher",
    "normalize_robust_mad",
    "predict_surface_slab_2d",
]
