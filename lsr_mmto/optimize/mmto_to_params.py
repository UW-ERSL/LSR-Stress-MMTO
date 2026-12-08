"""MMTO-specific extension of TOParams.

Only the fields the MMTO pipeline reads beyond the base TOParams live here:
  - MaterialFilterRadius : separate filter radius for the latent/material block
  - ElemsFixedMaterial   : elements whose material is fixed (Project.fix_material)
  - FixedMaterialRows    : each one's material, its row in the database
"""
from lsr_mmto.pyto_ad_imports import TOParams  # github base TOParams, via the path-setup layer
from dataclasses import dataclass


@dataclass(slots=True)
class MMTOParams(TOParams):
    MaterialFilterRadius: float | None = None
    ElemsFixedMaterial: "np.ndarray | None" = None   # elements whose material is fixed (Project.fix_material)
    FixedMaterialRows: "np.ndarray | None" = None    # each one's material, its row in the database
