"""As-Rigid-As-Possible surface modeling — a small, readable reference
implementation of Sorkine & Alexa (SGP 2007)."""

from .mesh import Mesh
from .deform import ARAP
from .cotangent import cotangent_weights, laplacian
from . import shapes

__all__ = ["Mesh", "ARAP", "cotangent_weights", "laplacian", "shapes"]
