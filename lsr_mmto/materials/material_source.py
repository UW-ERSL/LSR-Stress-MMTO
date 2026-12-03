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

