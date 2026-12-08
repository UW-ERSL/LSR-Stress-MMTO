"""
design_model.py
===============
The optimization callback's differentiable model, one torch tree per MMA iteration (MMTOModelAD).
It knows no physics: the physics' analyse (its front page) does the solve between the decoded
properties and the quantities. The tree below is the structural one.

TREE (arrow = "depends on")
    J      -> svm -> s -> x_phys, E, nu, u   the objective (to_params.Objective, a quantity's name)
    g_k    -> x_phys, z                      the constraints (to_params.Constraints), each g_k <= 0
                                             (every quantity: docs/reference.md)
    Pz     -> x_phys, z                      latent smoothing penalty
    Dp     -> x_phys (frozen), z             distance to the nearest real material
    E, nu, Y, rho -> z                       the material source: the VAE decoder (whichever attributes the
                                             database has); none with one material, whose properties are fixed
    u      -> K -> x_phys, E, nu             K_e = SIMP(x_phys) * (lam_e K_lam + mu_e K_mu)
    x_phys -> x_filt -> x                    Heaviside(density filter(x)), 1 at the elements to keep solid
Each objective and constraint is one entry of QUANTITIES (formulation/quantities.py).
Any other name raises KeyError rather than run something different.
The driver (optimize/optimization_loop.py) combines them: OBJ = J/J0 + w*Pz + gamma*Dp/Sd0.

PyTO-AD sets torch's default dtype to float64 on import; everything here is float64.
"""
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import lsr_mmto.pyto_ad_imports  # noqa: F401  puts PyTO-AD on sys.path (and its float64 default)

from lsr_mmto.design.density_filter_and_projection import SparseOperator, density_filter, heaviside
from lsr_mmto.formulation.quantities import constraint_g, find_quantity, op_of

if TYPE_CHECKING:
    from types import ModuleType

    from scipy.sparse import spmatrix

    from lsr_mmto.formulation.quantities import Quantity
    from lsr_mmto.materials.material_source import MaterialSource
    from lsr_mmto.optimize.mmto_to_params import MMTOParams
    from lsr_mmto.problem.settings import RunSettings

_DTYPE = torch.float64


class MMTOModelAD:
    """The optimization callback's differentiable model, one torch tree per MMA iteration.

        x (raw MMA density) -> density filter -> Heaviside -> x_phys (1 at the elements to keep solid)
        z (latents; each element of a fixed material at its material)
                            -> material source -> props (every property the database has; the VAE decoder,
                                                or with one material, z empty and props fixed)
        x_phys, props       -> physics.analyse (structural: E, nu -> solve -> u -> von Mises)
        -> objective J, constraints, and the penalties (Pz latent smoothing and Dp distance, left out with
           no latent points)

    grad_phys(q) returns dq/d(x_phys, z) in the driver's layout [x (N) ; z latent-major (N*latentDim)],
    the same layout the manual sensitivities returned, so the driver can normalize, override
    and add terms exactly as before. chain_to_x(g) carries the x block back through the
    Heaviside projection and the density filter to the raw MMA variable.
    Every derivative comes from autograd; nothing is derived by hand.

    Built once per run (run_setup.setup); each evaluate() replaces x, z, x_phys, props, J and cons,
    and the physics' analyse adds its own attributes, the ones its quantities read (structural: u, svm;
    thermal: T). grad_phys and chain_to_x differentiate the tree of the last evaluate().
    """

    fe: Any                                  # the physics' solver, whatever its make_solver returns
    physics: "ModuleType"                    # the physics' front page (physics_module)
    enc: "MaterialSource"
    to_params: "MMTOParams"
    settings: "RunSettings"
    N: int                                   # number of elements
    latentDim: int
    H: SparseOperator                        # density filter
    Hs: torch.Tensor                         # its row sums, (N,)
    Hm: SparseOperator                       # material filter
    Hsm: torch.Tensor                        # its row sums, (N,)
    z_real: torch.Tensor                     # the database's materials in latent space, (materials, latentDim)
    elem_volume: float
    quantity_states: dict[tuple[str, str], dict]   # each formulation entry's state between iterations (run_state)
    # set by evaluate()
    x: torch.Tensor                          # raw density, (N,), a leaf; chain_to_x differentiates to it
    z_free: torch.Tensor                     # the optimizer's latents, element-major (N, latentDim), a leaf
    z: torch.Tensor                          # the latents the model uses: z_free with each element of a fixed
                                             # material at its material (the same tensor when none is fixed)
    x_phys: torch.Tensor                     # filtered and projected density, (N,)
    props: dict[str, torch.Tensor]           # every decoded property, per element, by database column
    J: torch.Tensor                          # objective, a scalar
    cons: list[torch.Tensor]                 # constraints g_k (quantities.constraint_g), scalars, met when <= 0

    def __init__(self, fe: Any, physics: "ModuleType", enc: "MaterialSource", H_density: "spmatrix",
                 Hs_density: np.ndarray, H_material: "spmatrix", Hs_material: np.ndarray, z_real: np.ndarray,
                 to_params: "MMTOParams", settings: "RunSettings", elem_volume: float) -> None:
        self.fe, self.physics, self.enc, self.to_params, self.settings = fe, physics, enc, to_params, settings
        self.N = fe.mesh.num_elems
        self.latentDim = enc.latent_dim
        self.H = SparseOperator(H_density)
        self.Hs = torch.as_tensor(np.asarray(Hs_density, dtype=float).ravel(), dtype=_DTYPE)
        self.Hm = SparseOperator(H_material)
        self.Hsm = torch.as_tensor(np.asarray(Hs_material, dtype=float).ravel(), dtype=_DTYPE)
        self.z_real = torch.as_tensor(np.asarray(z_real, dtype=float), dtype=_DTYPE)
        self.elem_volume = float(elem_volume)
        self.quantity_states = {}
        keep = to_params.ElemsToKeep
        self.keep = None if keep is None else torch.as_tensor(np.unique(np.asarray(keep, dtype=np.int64)))
        fixed = getattr(to_params, "ElemsFixedMaterial", None)
        if fixed is not None and not self.latentDim:
            raise ValueError("a fixed material needs the materials' latent points; this material source has none")
        self.fixed = None if fixed is None else torch.as_tensor(np.asarray(fixed, dtype=np.int64))
        self.fixed_z = None if fixed is None else \
            self.z_real[torch.as_tensor(np.asarray(to_params.FixedMaterialRows, dtype=np.int64))]

    def _physical(self, x: torch.Tensor, beta: float, eta: float, use_heaviside: bool,
                  apply_density_filter: bool) -> torch.Tensor:
        """x -> x_phys: the density filter, the Heaviside projection, then the elements to keep solid set to 1."""
        x_filt = density_filter(x, self.H, self.Hs) if apply_density_filter else x
        x_phys = heaviside(x_filt, beta, eta) if use_heaviside else x_filt
        return x_phys if self.keep is None else x_phys.index_fill(0, self.keep, 1.0)

    def _fixed_latents(self, z: torch.Tensor) -> torch.Tensor:
        """z (N, latentDim) with each element of a fixed material at that material's latent point (a passive
        element for the material, as keep solid is for the density: Sigmund 2001); its gradient there is 0."""
        return z if self.fixed is None else z.index_copy(0, self.fixed, self.fixed_z)

    def fixed_design(self, zeta: np.ndarray) -> np.ndarray:
        """A copy of zeta, [x ; z latent-major] in any shape, with each element of a fixed material at its
        material: the design the model evaluates, as records and the final analysis keep it."""
        zeta = np.array(zeta, dtype=float)
        if self.fixed is not None:
            z = zeta.reshape(-1)[self.N:].reshape(self.latentDim, self.N)
            z[:, self.fixed.numpy()] = self.fixed_z.numpy().T
        return zeta

    def evaluate(self, zeta: np.ndarray, beta: float, eta: float, use_heaviside: bool = True,
                 apply_density_filter: bool = True) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Build the tree at design zeta = [x ; z latent-major], N + N*latentDim numbers in any shape; returns J
        and the constraint list. Sets x, z, x_phys, props, J, cons, and runs the physics' analyse; also seconds,
        how long each part took: {filter_and_projection, material_decode, finite_element_analysis,
        objective_and_constraints}."""
        zeta = np.asarray(zeta, dtype=float).ravel()
        N, latentDim = self.N, self.latentDim
        self.x = torch.tensor(zeta[:N], dtype=_DTYPE, requires_grad=True)
        self.z_free = torch.tensor(zeta[N:].reshape(latentDim, N).T.copy(), dtype=_DTYPE, requires_grad=True)
        self.z = self._fixed_latents(self.z_free)   # each element of a fixed material at its material

        t0 = time.perf_counter()
        self.x_phys = self._physical(self.x, beta, eta, use_heaviside, apply_density_filter)
        t1 = time.perf_counter()
        self.props = self.enc.decode(self.z)      # the material source (materials/material_source.py)
        t2 = time.perf_counter()
        self.physics.analyse(self)              # the solve, and what the physics' quantities read
        t3 = time.perf_counter()

        self.J = self._objective()
        self.cons = [self._constraint(c[0], c[1], c[2], op_of(c)) for c in self.to_params.Constraints]
        self.seconds = {"filter_and_projection": t1 - t0, "material_decode": t2 - t1,
                        "finite_element_analysis": t3 - t2, "objective_and_constraints": time.perf_counter() - t3}
        return self.J, self.cons

    def physical_density(self, x: np.ndarray, beta: float, eta: float, use_heaviside: bool = True,
                         apply_density_filter: bool = True) -> np.ndarray:
        """x_phys of a raw density x, numpy in and out, (N,): the filter and projection evaluate uses, outside
        the tree; nothing on the model changes."""
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(x, dtype=float).ravel(), dtype=_DTYPE)
            return self._physical(x, beta, eta, use_heaviside, apply_density_filter).numpy().copy()

    def _value(self, q: "Quantity", opt: dict[str, int | float | str] | None) -> torch.Tensor:
        """q.fn at the current state, after checking the database has the columns it reads."""
        missing = [c for c in q.needs if c not in self.props]
        if missing:
            raise KeyError(f"{q.name} needs a {missing[0]} column in the material database; "
                           f"this one has {', '.join(sorted(self.props))}")
        return q.fn(self, opt)

    def _objective(self) -> torch.Tensor:
        """The objective (to_params.Objective) at the current state, a torch scalar."""
        name, opt = self.to_params.Objective[0], self.to_params.Objective[1]
        return self._value(find_quantity(name), opt)

    def _constraint(self, name: str, opt: dict[str, int | float | str] | None, limit: float,
                    op: str = "<=") -> torch.Tensor:
        """A constraint at the current state as the g the optimizer sees (quantities.constraint_g): value / limit
        - 1 for "<=", 1 - value / limit for ">=", a torch scalar; met when <= 0."""
        return constraint_g(self._value(find_quantity(name), opt), op, limit)

    def grad_phys(self, q: torch.Tensor) -> np.ndarray:
        """dq/d(x_phys, z) as one numpy vector [x (N) ; z latent-major (N*latentDim)], for a scalar q of the last
        evaluate()'s tree; a part q does not depend on is zeros. The tree is kept for further gradients."""
        g_x, g_z = torch.autograd.grad(q, [self.x_phys, self.z_free], retain_graph=True, allow_unused=True)
        g_x = np.zeros(self.N) if g_x is None else g_x.detach().numpy()
        g_z = np.zeros((self.N, self.latentDim)) if g_z is None else g_z.detach().numpy()
        return np.concatenate([g_x, g_z.T.reshape(-1)])

    def chain_to_x(self, g: np.ndarray) -> np.ndarray:
        """A copy of g, a gradient [x_phys (N) ; z], with its x_phys block replaced by the gradient w.r.t. the raw x
        (Heaviside + filter), through the last evaluate()'s tree; the z block is unchanged."""
        g = np.array(g, dtype=float)
        g_xphys = torch.as_tensor(g[:self.N], dtype=_DTYPE)
        (g_x,) = torch.autograd.grad(self.x_phys, self.x, grad_outputs=g_xphys, retain_graph=True)
        g[:self.N] = g_x.detach().numpy()
        return g
