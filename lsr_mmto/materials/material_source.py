"""
material_source.py
==================
Where a run gets each element's material properties from. A material source turns each element's latent
point z into its material's properties with decode(z): {column name: one value per element}, every column
of the database. The run, the final check, the history and the save ask the source; none of them reaches
into the material network itself (tests/code_rules/test_material_source.py checks it).

The sources:
    MaterialEncoder     materials/encoder.py: the material network. z through its decoder, then back to each
                        column's numbers, inside the torch tree, so the gradient reaches z
    PinnedMaterial      this file: the network pinned to one database material: every element that material's
                        properties as the network gives them, at its own latent point; no latent points
    DatabaseMaterials   this file: each element one material of the database, at its database values, with
                        no network. Analyse uses it (optimize/solid_part_analysis.py), and so does a project of
                        one database material (Project.material_source)
    PCAMaterials        this file: the database through a linear map, its principal components, in place of
                        the network: z to each column's numbers inside the torch tree; a project whose
                        material_source is "pca" (a script's choice, not offered in the window)
    OrderedSIMPMaterials this file: the ordered SIMP interpolation of Zuo and Saitou (2017) with the stress
                        interpolation of Xu et al. (2021), in place of the network: one coordinate per element
                        along the materials sorted by density; material_source "ordered_simp" (a script's
                        choice, not offered in the window)

What every source gives (MaterialSource): latent_dim, the numbers in each element's latent point (0 with no
latent points: the design is then the densities only); decode(z); the database material nearest each latent
point (getClosestRealMaterialIndex) and that material's own latent point (getClosestRealMaterialZValues);
the latent points of the lightest and the heaviest material (getLightestMaterial, getHeaviestMaterial), a
run's start; material_properties(), each database material's properties as the source gives them, which a
run saves; network_weights() and reconstruction(), what a run saves of its network (None and [] with no
network); and the database it reads: materialNames, rawData (materials, columns) and materialAttributes
({column: {"idx": its column in rawData, ...}}).

The network's materials as latent points, and its errors, come from where the run makes its source
(optimize/run_setup.py, material_source).
"""
from typing import Any, Protocol

import numpy as np
import torch

_DTYPE = torch.float64


class MaterialSource(Protocol):
    """What the run, the final check, the history and the save read of a material source."""

    materialNames: list[str]
    rawData: np.ndarray
    materialAttributes: dict[str, dict[str, Any]]
    latent_dim: int

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each point's properties, {column: (points,)}, from latent points z (points, latent dimension)."""

    def getClosestRealMaterialIndex(self, zDesign: torch.Tensor) -> torch.Tensor:
        """The database row of the material nearest each point, (points,)."""

    def getClosestRealMaterialZValues(self, zDesign: torch.Tensor) -> np.ndarray:
        """The latent point of the material nearest each point, (points, latent dimension)."""

    def getLightestMaterial(self) -> np.ndarray:
        """The latent point (latent dimension,) of the lightest material."""

    def getHeaviestMaterial(self) -> np.ndarray:
        """The latent point (latent dimension,) of the heaviest material."""

    def material_properties(self) -> dict[str, torch.Tensor]:
        """Each database material's properties as this source gives them, {column: (materials,)}."""

    def network_weights(self) -> dict[str, torch.Tensor] | None:
        """The weights of the network a run saves with it; None for a source with no network."""

    def reconstruction(self) -> list[dict[str, Any]]:
        """Each material's every property as the database gives it and as the network gives it back; [] for a
        source with no network."""


class PinnedMaterial:
    """The network pinned to one database material, row: every element gets that material's properties as the
    network gives them, at the material's own latent point (the network's training_latents). It has no latent
    points (latent_dim 0), so the design is the densities only; what a run saves of its network is the
    network's."""

    latent_dim = 0
    network: Any                         # the MaterialEncoder, read or trained
    row: int                             # the material's row in the database
    materialNames: list[str]
    rawData: np.ndarray
    materialAttributes: dict[str, dict[str, Any]]

    def __init__(self, network: Any, row: int) -> None:
        self.network, self.row = network, int(row)
        self.materialNames, self.rawData = network.materialNames, network.rawData
        self.materialAttributes = network.materialAttributes
        z = torch.as_tensor(network.training_latents[self.row:self.row + 1], dtype=_DTYPE)
        with torch.no_grad():
            self._pinned = {k: v.detach() for k, v in network.decode(z).items()}     # each column, (1,)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pinned material's properties for each of len(z) elements; z's values are not read."""
        return {k: v.repeat(len(z)) for k, v in self._pinned.items()}

    def getClosestRealMaterialIndex(self, zDesign: torch.Tensor) -> torch.Tensor:
        """The pinned material's row, for every point."""
        return torch.full((len(zDesign),), self.row, dtype=torch.long)

    def getClosestRealMaterialZValues(self, zDesign: torch.Tensor) -> np.ndarray:
        """(points, 0): there are no latent points."""
        return np.zeros((len(zDesign), 0))

    def getLightestMaterial(self) -> np.ndarray:
        """(0,): there are no latent points."""
        return np.zeros(0)

    getHeaviestMaterial = getLightestMaterial

    def material_properties(self) -> dict[str, torch.Tensor]:
        """Each database material's properties as the network gives them."""
        return self.network.material_properties()

    def network_weights(self) -> dict[str, torch.Tensor]:
        """The network's weights."""
        return self.network.network_weights()

    def reconstruction(self) -> list[dict[str, Any]]:
        """The network's record of each material, the database's values against its own."""
        return self.network.reconstruction()


class DatabaseMaterials:
    """The database's materials, each element given one of them: rows, its row in the database, one per element,
    or one row for every element.
    decode gives every element its material's database values, whatever the latent points, so a quantity of a
    database material (Mass fraction) reads the database, and the final check's mass is the materials' own.
    It has no latent points (latent_dim 0) and no network: the design is the densities only."""

    latent_dim = 0

    materialNames: list[str]
    rawData: np.ndarray                  # the database's numbers, (materials, attributes)
    rows: np.ndarray                     # each element's material, its row in the database; or one row, for all
    materialAttributes: dict[str, dict[str, Any]]   # {column: {"idx", "unit"}}

    def __init__(self, xlsx: str, rows: np.ndarray | int) -> None:
        from lsr_mmto.materials.databases import database_table
        names, attributes, units, values = database_table(xlsx)
        self.materialNames, self.rawData, self.rows = names, values, np.asarray(rows, dtype=int)
        self.materialAttributes = {a: {"idx": j, "unit": units[j]} for j, a in enumerate(attributes)}

    def _rows(self, n: int) -> np.ndarray:
        """The first n elements' rows."""
        return self.rows[:int(n)] if self.rows.ndim else np.full(int(n), int(self.rows))

    def properties(self, n: int) -> dict[str, torch.Tensor]:
        """{column: each of the first n elements' material's value}, as torch, the way a run's decode gives them."""
        return {a: torch.as_tensor(self.rawData[self._rows(n), c["idx"]], dtype=_DTYPE)
                for a, c in self.materialAttributes.items()}

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """properties(len(z)): the first len(z) elements' materials' values; z's values are not read."""
        return self.properties(len(z))

    def getClosestRealMaterialIndex(self, zDesign: torch.Tensor) -> torch.Tensor:
        """Each of the first len(zDesign) elements' own row: its material is the one it was given."""
        return torch.as_tensor(self._rows(len(zDesign)))

    def getClosestRealMaterialZValues(self, zDesign: torch.Tensor) -> np.ndarray:
        """(points, 0): there are no latent points."""
        return np.zeros((len(zDesign), 0))

    def getLightestMaterial(self) -> np.ndarray:
        """(0,): there are no latent points."""
        return np.zeros(0)

    getHeaviestMaterial = getLightestMaterial

    def material_properties(self) -> dict[str, torch.Tensor]:
        """Each database material's own values, {column: (materials,)}."""
        return {a: torch.as_tensor(self.rawData[:, c["idx"]], dtype=_DTYPE) for a, c in self.materialAttributes.items()}

    def network_weights(self) -> None:
        """None: there is no network."""
        return None

    def reconstruction(self) -> list[dict[str, Any]]:
        """[]: there is no network to compare with the database."""
        return []


class PCAMaterials:
    """The database's materials through a linear map instead of the network: each column scaled to [0, 1] as the
    network's training scales it (databases.normalize), then its first latent_dim principal components
    (materials/pca.py). A material's latent point is its coordinates along them (z_real). decode maps a latent
    point back, mean + z @ components, clamped to [0, 1] (each column's range over the database, so a point
    between the materials never decodes to, say, a negative Young's modulus) and scaled back to the column's
    numbers, inside the torch tree, so the gradient reaches z. With latent_dim below the number of columns, the
    materials themselves come back only as closely as the components kept describe them (reconstruction). No
    network: what a run saves of one is None."""

    materialNames: list[str]
    rawData: np.ndarray                  # the database's numbers, (materials, attributes)
    materialAttributes: dict[str, dict[str, Any]]   # {column: {"idx", "unit", "scaleMin", "scaleMax"}}
    latent_dim: int
    z_real: np.ndarray                   # each material's latent point, (materials, latent_dim)

    def __init__(self, xlsx: str, latent_dim: int) -> None:
        from lsr_mmto.materials.databases import database_table, normalize
        from lsr_mmto.materials.pca import PCA
        names, attributes, units, values = database_table(xlsx)
        scaled, scale_min, scale_max = normalize(values, attributes)
        self.materialNames, self.rawData, self.latent_dim = names, values, int(latent_dim)
        self.materialAttributes = {a: {"idx": j, "unit": units[j], "scaleMin": scale_min[j],
                                       "scaleMax": scale_max[j]} for j, a in enumerate(attributes)}
        pca = PCA(n_components=self.latent_dim).fit(scaled)
        self._scaled = scaled
        self._mean = torch.as_tensor(pca.mean_, dtype=_DTYPE)
        self._components = torch.as_tensor(pca.components_, dtype=_DTYPE)     # (latent_dim, attributes)
        self.z_real = pca.transform(scaled)

    def _scaled_at(self, z: torch.Tensor) -> torch.Tensor:
        """Each point's columns scaled to [0, 1], (points, attributes): the map, then the clamp."""
        return torch.clamp(self._mean + torch.as_tensor(z, dtype=_DTYPE) @ self._components, 0.0, 1.0)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each point's properties, {column: (points,)}, from latent points z (points, latent_dim): the map, the
        clamp, then each column's numbers (normalize undone, and log10 undone for a log-scaled column)."""
        from lsr_mmto.materials.databases import log_scaled
        scaled = self._scaled_at(z)
        out = {}
        for name, a in self.materialAttributes.items():
            column = scaled[:, a["idx"]] * (a["scaleMax"] - a["scaleMin"]) + a["scaleMin"]
            out[name] = 10 ** column if log_scaled(name) else column
        return out

    def getClosestRealMaterialIndex(self, zDesign: torch.Tensor) -> torch.Tensor:
        """The database row of the material whose latent point is closest to each of zDesign, (points,)."""
        with torch.no_grad():
            return torch.argmin(torch.cdist(torch.as_tensor(zDesign, dtype=_DTYPE),
                                            torch.as_tensor(self.z_real, dtype=_DTYPE)), dim=1)

    def getClosestRealMaterialZValues(self, zDesign: torch.Tensor) -> np.ndarray:
        """The latent point of the closest database material to each of zDesign, (points, latent_dim)."""
        return self.z_real[self.getClosestRealMaterialIndex(zDesign).numpy()]

    def _density_extreme(self, pick: Any) -> np.ndarray:
        """The latent point of the material the database gives the density pick (np.argmin or np.argmax) picks."""
        from lsr_mmto.materials.databases import density_column
        column = density_column(self.materialAttributes)
        if column is None:
            raise ValueError("starting from the lightest or the heaviest material needs a database column that "
                             "measures density")
        return self.z_real[int(pick(self.rawData[:, self.materialAttributes[column]["idx"]]))].copy()

    def getLightestMaterial(self) -> np.ndarray:
        """The latent point (latent_dim,) of the database's lowest-density material."""
        return self._density_extreme(np.argmin)

    def getHeaviestMaterial(self) -> np.ndarray:
        """The latent point (latent_dim,) of the database's highest-density material."""
        return self._density_extreme(np.argmax)

    def material_properties(self) -> dict[str, torch.Tensor]:
        """Each database material's properties as the map gives them: decoded at the materials' own latent points."""
        with torch.no_grad():
            return self.decode(torch.as_tensor(self.z_real, dtype=_DTYPE))

    def network_weights(self) -> None:
        """None: there is no network."""
        return None

    def errors_percent(self) -> dict[str, float]:
        """{column: the largest difference over the materials between the database and the map, in % of the
        column's range (of its log10 for a log-scaled column)}, as the network's encodingErrorsPercent."""
        with torch.no_grad():
            diff = np.abs(self._scaled_at(torch.as_tensor(self.z_real, dtype=_DTYPE)).numpy() - self._scaled)
        return {name: 100.0 * float(diff[:, a["idx"]].max()) for name, a in self.materialAttributes.items()}

    def reconstruction(self) -> list[dict[str, Any]]:
        """Each material's every property as the database gives it and as the map gives it back, one dict each,
        with the same keys as the network's (its value under "network")."""
        with torch.no_grad():
            z = torch.as_tensor(self.z_real, dtype=_DTYPE)
            scaled, props = self._scaled_at(z).numpy(), self.decode(z)
        rows = []
        for i, material in enumerate(self.materialNames):
            for name, a in self.materialAttributes.items():
                database, mapped = float(self.rawData[i, a["idx"]]), float(props[name][i])
                rows.append({"material": str(material), "property": name, "unit": a["unit"],
                             "database": database, "network": mapped, "difference": mapped - database,
                             "percent_of_range": 100.0 * abs(float(scaled[i, a["idx"]] - self._scaled[i, a["idx"]]))})
        return rows


# the columns the ordered SIMP interpolation treats by their own laws; every other column but the density is
# interpolated linearly between neighbouring materials
STIFFNESS_COLUMN, STRENGTH_COLUMN, COST_COLUMN = "Youngs_Modulus", "Yield_Strength", "Cost"


def _power(s: torch.Tensor, p: float, eps: float) -> torch.Tensor:
    """s ** p for s in [0, 1], continued linearly below eps (s * eps ** (p - 1)), so the slope stays finite at
    s = 0 for p below 1 while the value at s = 0 is still exactly 0."""
    return torch.where(s >= eps, torch.clamp(s, min=eps) ** p, s * eps ** (p - 1.0))


class OrderedSIMPMaterials:
    """The ordered SIMP interpolation in place of the network: the materials sorted by density, each at its
    normalized density rho_i = density_i / largest density (Xu et al. 2021, eq. 4; Zuo and Saitou 2017, eq. 5),
    and each element one coordinate along them. Between neighbouring materials i and i + 1, with
    s = (rho - rho_i) / (rho_{i+1} - rho_i):
        Young's modulus    E = E_max * (s ** P_E * (E_{i+1} - E_i) / E_max + E_i / E_max)       (Xu, eq. 6)
        yield strength     Y = sigma_Y * eta_E / eta_S, eta_S = s ** P_S * (S_{i+1} - S_i) + S_i,
                           S_i = (sigma_Y / Y_i) * (E_i / E_max), sigma_Y the largest yield strength
                           (Xu, eqs. 12 and 13), so that the run's failure factor, the stress of E over Y, is
                           Xu's scaled stress eta_S * sigma_0 / sigma_Y, and Y_i at each material
        density            rho * largest density, linear (both papers)
        cost               A_C * rho ** (1 / P_E) + B_C through C_i and C_{i+1} (Zuo and Saitou, eqs. 8, 9)
        any other column   linear in s
    P_E is 3 (Xu, Table 2); P_S, stress_exponent, the run's setting. Below s = eps a power is continued linearly
    (_power), so its slope stays finite just past each material while each material's own values are exact.
    The latent coordinate is rho minus the middle of the materials' range, so the latent origin (the usual start)
    is the middle; the bounds of a run are the lightest and the heaviest material. Void is not a material here:
    the element's density x and its SIMP and stress relaxation give it, as in the interval from 0 to the lightest
    material in Xu's eqs. 6 and 12 with P_E = 3 and P_S = 0.5. No network: what a run saves of one is None."""

    latent_dim = 1
    materialNames: list[str]
    rawData: np.ndarray                  # the database's numbers, (materials, attributes)
    materialAttributes: dict[str, dict[str, Any]]   # {column: {"idx", "unit"}}
    z_real: np.ndarray                   # each material's coordinate, (materials, 1), in database order

    def __init__(self, xlsx: str, stress_exponent: float = 0.5, stiffness_exponent: float = 3.0,
                 eps: float = 1e-6) -> None:
        from lsr_mmto.materials.databases import database_table, density_column
        names, attributes, units, values = database_table(xlsx)
        self.materialNames, self.rawData = names, values
        self.materialAttributes = {a: {"idx": j, "unit": units[j]} for j, a in enumerate(attributes)}
        density = density_column(attributes)
        if density is None or STIFFNESS_COLUMN not in attributes:
            raise ValueError("ordered SIMP needs a density column and a Young's modulus column")
        rho_raw = values[:, attributes.index(density)]
        if len(np.unique(rho_raw)) != len(rho_raw):
            raise ValueError("ordered SIMP sorts the materials by density, and two have the same density")
        self._order = np.argsort(rho_raw)                         # sorted position -> database row
        self._density, self._rho_max = density, float(rho_raw.max())
        self._p_e, self._p_s, self._eps = float(stiffness_exponent), float(stress_exponent), float(eps)
        rho = rho_raw / self._rho_max
        self._rho = torch.as_tensor(rho[self._order], dtype=_DTYPE)
        self._mid = float(0.5 * (rho.min() + rho.max()))
        self.z_real = (rho - self._mid).reshape(-1, 1)
        self._sorted = {a: torch.as_tensor(values[self._order, j], dtype=_DTYPE) for j, a in enumerate(attributes)}
        e = self._sorted[STIFFNESS_COLUMN]
        self._e_max = float(e.max())
        if STRENGTH_COLUMN in attributes:
            y = self._sorted[STRENGTH_COLUMN]
            self._sigma_y = float(y.max())
            self._s = (self._sigma_y / y) * (e / self._e_max)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each point's properties, {column: (points,)}, from coordinates z (points, 1), inside the torch tree."""
        rho_s, m = self._rho, len(self._rho)
        t = torch.clamp(torch.as_tensor(z, dtype=_DTYPE)[:, 0] + self._mid, float(rho_s[0]), float(rho_s[-1]))
        with torch.no_grad():
            i = torch.clamp(torch.searchsorted(rho_s, t.detach(), right=True) - 1, 0, m - 2)
        lo, hi = rho_s[i], rho_s[i + 1]
        s = (t - lo) / (hi - lo)
        out = {}
        e = self._sorted[STIFFNESS_COLUMN] / self._e_max
        eta_e = _power(s, self._p_e, self._eps) * (e[i + 1] - e[i]) + e[i]
        for name in self.materialAttributes:
            v = self._sorted[name]
            if name == self._density:
                out[name] = t * self._rho_max
            elif name == STIFFNESS_COLUMN:
                out[name] = eta_e * self._e_max
            elif name == STRENGTH_COLUMN:
                eta_s = _power(s, self._p_s, self._eps) * (self._s[i + 1] - self._s[i]) + self._s[i]
                out[name] = self._sigma_y * eta_e / eta_s
            elif name == COST_COLUMN:
                q = 1.0 / self._p_e
                a = (v[i] - v[i + 1]) / (lo ** q - hi ** q)
                out[name] = a * t ** q + (v[i] - a * lo ** q)
            else:
                out[name] = v[i] + s * (v[i + 1] - v[i])
        out = {name: out[name] for name in self.materialAttributes}     # the database's column order
        return out

    def getClosestRealMaterialIndex(self, zDesign: torch.Tensor) -> torch.Tensor:
        """The database row of the material whose coordinate is closest to each of zDesign, (points,)."""
        with torch.no_grad():
            return torch.argmin(torch.cdist(torch.as_tensor(zDesign, dtype=_DTYPE),
                                            torch.as_tensor(self.z_real, dtype=_DTYPE)), dim=1)

    def getClosestRealMaterialZValues(self, zDesign: torch.Tensor) -> np.ndarray:
        """The coordinate of the closest database material to each of zDesign, (points, latent_dim)."""
        return self.z_real[self.getClosestRealMaterialIndex(zDesign).numpy()]

    def getLightestMaterial(self) -> np.ndarray:
        """The coordinate (latent_dim,) of the lightest material."""
        return self.z_real[int(self._order[0])].copy()

    def getHeaviestMaterial(self) -> np.ndarray:
        """The coordinate (latent_dim,) of the heaviest material."""
        return self.z_real[int(self._order[-1])].copy()

    def material_properties(self) -> dict[str, torch.Tensor]:
        """Each database material's properties as the interpolation gives them: at the materials' own coordinates."""
        with torch.no_grad():
            return self.decode(torch.as_tensor(self.z_real, dtype=_DTYPE))

    def network_weights(self) -> None:
        """None: there is no network."""
        return None

    def errors_percent(self) -> dict[str, float]:
        """{column: the largest difference over the materials between the database and the interpolation at their
        own coordinates, in % of the column's range}: zero up to rounding, since the interpolation passes
        through every material."""
        props = self.material_properties()
        out = {}
        for name, a in self.materialAttributes.items():
            col = self.rawData[:, a["idx"]]
            span = float(col.max() - col.min()) or 1.0
            out[name] = 100.0 * float(np.max(np.abs(props[name].numpy() - col))) / span
        return out

    def reconstruction(self) -> list[dict[str, Any]]:
        """Each material's every property as the database gives it and as the interpolation gives it back, one
        dict each, with the same keys as the network's (its value under "network")."""
        props = self.material_properties()
        rows = []
        for i, material in enumerate(self.materialNames):
            for name, a in self.materialAttributes.items():
                col = self.rawData[:, a["idx"]]
                database, mapped = float(col[i]), float(props[name][i])
                span = float(col.max() - col.min()) or 1.0
                rows.append({"material": str(material), "property": name, "unit": a["unit"],
                             "database": database, "network": mapped, "difference": mapped - database,
                             "percent_of_range": 100.0 * abs(mapped - database) / span})
        return rows



class DMOMaterials:
    """Discrete material optimization (DMO) in place of the network: each element has one weight per database
    material, x_c = z_c + 0.5 in [0, 1], and each material sits at its own corner (its weight 1, every other 0).
    With p = stiffness_exponent (3), q_FI = failure_exponent and the fractions x^_c = x_c / sum_k x_k:
        Young's modulus    E = sum_c w_c E_c, w_c = x_c ** p * prod_{j != c} (1 - x_j ** p)
                           (Stegmann and Lund 2005, eq. 11), at least 1e-9 of the largest E
        density            sum_c w^_c rho_c, w^_c = w_c / sum_k w_k (Stegmann and Lund 2005, eq. 13: the
                           weights of a mass must add up to 1); any other column the same
        yield strength     Y = E / (E_sigma * sum_c w_FI_c / Y_c), E_sigma = sum_c x^_c E_c the linear
                           weights of the stresses, w_FI_c = x^_c / (1 + q_FI * (1 - x^_c)) those of the failure
                           indices (Lund 2018, eq. 16 and Table 1), so that the run's failure factor, the stress
                           of E over Y, is sum_c w_FI_c * FI_c, FI_c the stress of E_sigma over Y_c; exact when
                           every material has the same Poisson's ratio
    The latent origin (the usual start) is every weight 0.5: the uniform start of both papers. The bounds of a
    run are 0 and 1 for every weight. The nearest material is the one with the largest weight. Void is not a
    material here: the element's density x and its SIMP and stress relaxation give it. No network: what a run
    saves of one is None."""

    materialNames: list[str]
    rawData: np.ndarray                  # the database's numbers, (materials, attributes)
    materialAttributes: dict[str, dict[str, Any]]   # {column: {"idx", "unit"}}
    latent_dim: int                      # the number of materials
    z_real: np.ndarray                   # each material's corner, (materials, materials), in database order

    def __init__(self, xlsx: str, failure_exponent: float = 0.0, stiffness_exponent: float = 3.0,
                 tiny: float = 1e-12, stiffness_floor: float = 1e-9) -> None:
        from lsr_mmto.materials.databases import database_table, density_column
        names, attributes, units, values = database_table(xlsx)
        self.materialNames, self.rawData = names, values
        self.materialAttributes = {a: {"idx": j, "unit": units[j]} for j, a in enumerate(attributes)}
        density = density_column(attributes)
        if density is None or STIFFNESS_COLUMN not in attributes:
            raise ValueError("DMO needs a density column and a Young's modulus column")
        self._order = np.argsort(values[:, attributes.index(density)])   # lightest first, as database rows
        self.latent_dim = len(names)
        self.z_real = np.eye(self.latent_dim) - 0.5
        self._p, self._q_fi = float(stiffness_exponent), float(failure_exponent)
        self._tiny, self._floor = float(tiny), float(stiffness_floor)
        self._values = {a: torch.as_tensor(values[:, j], dtype=_DTYPE) for j, a in enumerate(attributes)}

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each point's properties, {column: (points,)}, from weights z (points, materials), inside the torch tree."""
        x = torch.clamp(torch.as_tensor(z, dtype=_DTYPE) + 0.5, 0.0, 1.0)
        xp = x ** self._p
        one = torch.ones_like(xp[:, :1])
        before = torch.cumprod(torch.cat([one, 1.0 - xp[:, :-1]], dim=1), dim=1)          # prod over j < c
        after = torch.flip(torch.cumprod(torch.cat([one, torch.flip(1.0 - xp[:, 1:], [1])], dim=1), dim=1), [1])
        w = xp * before * after                                                            # eq. 11
        w_hat = w / torch.clamp(w.sum(dim=1, keepdim=True), min=self._tiny)                # eq. 13
        x_hat = x / torch.clamp(x.sum(dim=1, keepdim=True), min=self._tiny)
        e_c = self._values[STIFFNESS_COLUMN]
        e = w @ e_c + self._floor * float(e_c.max())
        out = {}
        for name, v in self._values.items():
            if name == STIFFNESS_COLUMN:
                out[name] = e
            elif name == STRENGTH_COLUMN:
                w_fi = x_hat / (1.0 + self._q_fi * (1.0 - x_hat))
                out[name] = e / torch.clamp((x_hat @ e_c) * (w_fi @ (1.0 / v)), min=self._tiny)
            else:
                out[name] = w_hat @ v
        return out

    # the same as ordered SIMP's: they read only the members above (the lightest and heaviest through _order)
    getClosestRealMaterialIndex = OrderedSIMPMaterials.getClosestRealMaterialIndex
    getClosestRealMaterialZValues = OrderedSIMPMaterials.getClosestRealMaterialZValues
    getLightestMaterial = OrderedSIMPMaterials.getLightestMaterial
    getHeaviestMaterial = OrderedSIMPMaterials.getHeaviestMaterial
    material_properties = OrderedSIMPMaterials.material_properties
    network_weights = OrderedSIMPMaterials.network_weights
    errors_percent = OrderedSIMPMaterials.errors_percent
    reconstruction = OrderedSIMPMaterials.reconstruction
