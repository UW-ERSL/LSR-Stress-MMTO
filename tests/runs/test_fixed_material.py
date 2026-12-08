"""
test_fixed_material.py
======================
A selection fixed to one database material (Project.fix_material): the project keeps it through save, load
and its script, and validate and build refuse what cannot run. In the model its elements decode to that
material and the gradient at their latent variables is 0, so the optimizer never moves them; a short run
keeps the material there at every iteration and in the design it hands to the final analysis.

A coarse U-bracket ("left" fixed to material F), set up once and run for 4 iterations, under a minute.

    python tests/runs/test_fixed_material.py        (or: python -m pytest tests)
"""
import inspect
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests", "runs"))

from lsr_mmto.optimize import optimization_loop as M  # noqa: E402
from lsr_mmto.optimize import run_setup  # noqa: E402
from lsr_mmto.problem.project import Project, _run_arguments  # noqa: E402
from test_run_project import ubracket_project  # noqa: E402

REGION, MATERIAL, ROW = "left", "F", 5          # F is the sixth material of 6Materials_AF_3Attr


def fixed_project():
    p = ubracket_project()
    p.fix_material(REGION, MATERIAL)
    return p


def test_the_project_keeps_and_checks_it():
    """Save and load, and the project script, keep the fixed material; validate reports an unknown selection, a
    material the database does not have and a single-material design; build refuses an element fixed to two
    materials, and gives each element of the region its material's database row."""
    p = fixed_project()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fixed.mmto")
        p.save(path)
        assert Project.load(path).fixed_materials == {REGION: MATERIAL}
    p = fixed_project()                                     # save moved p's folder to d
    script = os.path.join(ROOT, "projects", "_fixed_material_test.py")
    try:
        p.save_as_script(script)
        code = open(script).read()
        assert f"p.fix_material({REGION!r}, {MATERIAL!r})" in code
    finally:
        if os.path.exists(script):
            os.remove(script)
    assert not [e for e in p.validate() if "ixed material" in e or "fix_material" in e]
    q = fixed_project()
    q.fix_material("nowhere", "A")
    q.fix_material("corner", "Z")
    text = "\n".join(q.validate())
    assert "fix_material: no selection named 'nowhere'" in text and "Fixed material of corner: 'Z' is not in" in text
    q = fixed_project()
    q.material_source, q.pinned_material = "one_database_material", "A"
    assert "every element is already one material" in "\n".join(q.validate())

    mesh, _, _, _, to_params, _ = p.build()
    region = np.sort(p.evaluate(REGION, mesh, "elements"))
    assert np.array_equal(to_params.ElemsFixedMaterial, region) and set(to_params.FixedMaterialRows) == {ROW}
    q = fixed_project()
    q.add_selection("again", q.selections[REGION])
    q.fix_material("again", "A")
    try:
        q.build()
        raise AssertionError("an element fixed to two materials was built")
    except ValueError as e:
        assert "two selections fixed to different materials" in str(e)
    q.fix_material("again", None)
    assert "again" not in q.fixed_materials


def test_the_model_decodes_it_and_never_moves_it():
    """At a random design the region decodes to the material's own properties, the record's design holds its
    latent point, and the objective's gradient at the region's latent variables is exactly 0 (and not elsewhere)."""
    p = fixed_project()
    with tempfile.TemporaryDirectory() as d:
        args = dict(_run_arguments(p, save_dir=d, verbose=False), project=p)
        state = run_setup.setup(**{k: v for k, v in args.items() if k in inspect.signature(run_setup.setup).parameters})
    model, N, L = state.model, state.num_elems, state.latent_dim
    region = np.asarray(state.to_params.ElemsFixedMaterial)
    z_row = state.z_real[ROW].detach().numpy()
    z0 = state.zeta0.reshape(-1)[N:].reshape(L, N).T
    assert np.allclose(z0[region], z_row)                                   # the start design has it
    rng = np.random.default_rng(0)
    zeta = np.concatenate([rng.uniform(0.2, 1, N), rng.uniform(state.lower[N:, 0], state.upper[N:, 0])])
    J, _ = model.evaluate(zeta, state.beta, 0.5)
    with torch.no_grad():
        want = state.encoder.decode(model.z_real[ROW:ROW + 1])
    for k, v in model.props.items():
        assert torch.allclose(v[region].detach(), want[k].to(v.dtype).expand_as(v[region])), k
    g = model.grad_phys(J)[N:].reshape(L, N).T
    assert np.all(g[region] == 0) and np.abs(np.delete(g, region, axis=0)).max() > 0
    z = model.fixed_design(zeta)[N:].reshape(L, N).T
    assert np.allclose(z[region], z_row) and np.array_equal(np.delete(z, region, 0), np.delete(zeta[N:].reshape(L, N).T,
                                                                                               region, 0))


def test_a_run_keeps_the_material_in_the_region():
    """A 4-iteration run: every iteration the window hears material F in every element of the region, and the
    design handed to the final analysis has F's latent point there."""
    from lsr_mmto.optimize import save_results as run_save
    p = fixed_project()
    seen, final = [], {}
    real_post, real_write = M.run_postprocessing, run_save.WRITE_FILES
    with tempfile.TemporaryDirectory() as d:
        args = dict(_run_arguments(p, save_dir=d, verbose=False), project=p, progress=seen.append)
        region = np.sort(p.evaluate(REGION, p.mesh(), "elements"))
        M.run_postprocessing, run_save.WRITE_FILES = (lambda **kw: final.update(kw)), False
        try:
            M._run_topopt(**args)
        finally:
            M.run_postprocessing, run_save.WRITE_FILES = real_post, real_write
    assert len(seen) >= 4
    assert all(np.all(s["material"][region] == ROW) for s in seen)
    z_row = seen[0]["z_real"][ROW]
    assert all(np.allclose(s["z"][region], z_row) for s in seen)
    N, L = final["num_elems"], final["latentDim"]
    z = np.asarray(final["zetaOptimal"]).reshape(-1)[N:].reshape(L, N).T
    assert np.allclose(z[region], z_row)


if __name__ == "__main__":
    failed = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:                                     # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
