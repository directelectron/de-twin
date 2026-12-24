"""A cryo-EM grid (specimen/cryo.py): vitreous ice of varying thickness in the holes of a holey
carbon film, apoferritin particles in that ice, and the ground truth behind both."""

import numpy as np
import pytest
from scipy import ndimage

from de_twin.optics import Calibration, OpticsConfig, derive_optics
from de_twin.render import Renderer
from de_twin.render.tem import transfer_function
from de_twin.render.testing import StubCamera
from de_twin.specimen import (
    MaterialId,
    Specimen,
    SpecimenConfig,
    ViewWindow,
    from_name,
    ice_mean_free_path_nm,
    raster_nb,
)
from de_twin.specimen.cryo import (
    APOFERRITIN_INNER_FRACTION,
    ICE_CLEARANCE,
    apoferritin_blobs,
    octahedral_rotations,
)
from de_twin.state import AcquisitionRequest, MicroscopeState

PRESET = "Apoferritin on holey carbon"
HT_KV = 300.0


@pytest.fixture(scope="module")
def grid():
    return Specimen(from_name(PRESET, seed=3))


def _optics(world_um, magnification, defocus_um=0.0, n=512):
    """A 300 kV, Cs 2.7 mm column looking at ``world_um`` (the view sits at minus the stage)."""
    state = MicroscopeState()
    state.ht_kv = HT_KV
    state.magnification = magnification
    state.defocus_um = defocus_um
    state.stage.x_um, state.stage.y_um = -world_um[0], -world_um[1]
    return derive_optics(
        state,
        AcquisitionRequest(),
        StubCamera(sensor_shape=(n, n)),
        Calibration.default(),
        OpticsConfig(cs_mm=2.7),
    )


def _square(specimen, target_nm):
    t = specimen.square_ice_thickness_nm()
    return specimen.scene.holder.areas[int(np.argmin(np.abs(t - target_nm)))]


def _hole(specimen, area):
    cx, cy = area.center
    return next(h for h in specimen.holes(cx - 9.0, cy - 9.0, cx + 9.0, cy + 9.0) if h.complete)


def _pixel_world(view):
    rows, cols = np.mgrid[0 : view.ny, 0 : view.nx]
    return view.pixel_to_world(rows, cols)


# -- ice ----------------------------------------------------------------------------------------
def test_ice_thickness_varies_between_squares(grid):
    t = grid.square_ice_thickness_nm()
    areas = grid.scene.holder.areas
    assert t.shape == (len(areas),)
    filmless = np.array([a.film_broken or not a.film_covered for a in areas])
    assert filmless.any() and np.all(t[filmless] == 0.0)
    ice = t[~filmless]
    assert np.all(ice > 0)
    assert 30.0 < np.median(ice) < 65.0  # about the preset's 45 nm
    assert np.std(np.log(ice)) > 0.4
    assert np.mean(ice < 10.0) > 0.01  # a few blotted nearly dry
    assert np.mean(ice > 150.0) > 0.01  # and a few far too thick


def test_raster_carries_the_true_ice_thickness(grid):
    hole = _hole(grid, _square(grid, 45.0))
    view = ViewWindow(center_um=hole.center_um, pixel_um=0.01, shape=(400, 400))
    fm = grid.rasterize(view)
    truth = grid.ice_thickness_nm(*_pixel_world(view))
    ice = fm.material_id == MaterialId.VITREOUS_ICE
    assert ice.mean() > 0.15 and (fm.material_id == MaterialId.AMORPHOUS_CARBON).any()
    np.testing.assert_array_equal(ice, truth > 0)
    np.testing.assert_allclose(fm.thickness_nm[ice], truth[ice], rtol=1e-5, atol=1e-3)
    # the hole's listed thickness is the field at its centre, inside the in-square gradients
    centre = grid.ice_thickness_nm(*hole.center_um)
    assert hole.ice_thickness_nm == pytest.approx(float(centre))
    assert 0.5 < hole.ice_thickness_nm / grid.square_ice_thickness_nm()[hole.area_index] < 2.0


def test_holes_sit_on_the_film_lattice(grid):
    area = _square(grid, 45.0)
    cx, cy = area.center
    holes = grid.holes(cx - 9.0, cy - 9.0, cx + 9.0, cy + 9.0)
    assert len(holes) >= 9
    assert all(h.radius_um == pytest.approx(1.0) and h.area_index == area.index for h in holes)
    centres = np.array([h.center_um for h in holes])
    d = np.hypot(*(centres[:, None] - centres[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    np.testing.assert_allclose(d.min(1), 4.0, rtol=1e-9)  # R2/2: 2 um holes, 4 um apart


def test_ice_thickness_is_recovered_from_images(grid):
    """ln(I_vacuum / I_hole) times the mean free path is the ice thickness: an ice filter."""
    lam = ice_mean_free_path_nm(HT_KV)
    assert 330.0 < lam < 390.0  # ~360 nm at 300 kV
    renderer = Renderer(grid)
    broken = _broken_squares(grid)[0]
    vacuum = renderer.render(_optics(broken.center, 5000.0))
    estimates, truths = [], []
    for target in (8.0, 45.0, 120.0, 300.0):
        hole = _hole(grid, _square(grid, target))
        o = _optics(hole.center_um, 5000.0)
        image = renderer.render(o)
        rows, cols = np.mgrid[0 : o.view.ny, 0 : o.view.nx]
        r0, c0 = o.view.world_to_pixel(*hole.center_um)
        inner = (rows - r0) ** 2 + (cols - c0) ** 2 < (0.4 * hole.radius_um / o.view.pixel_um) ** 2
        estimates.append(lam * np.log(vacuum[inner].mean() / image[inner].mean()))
        truths.append(grid.ice_thickness_nm(*o.view.pixel_to_world(rows[inner], cols[inner])).mean())
    truths = np.array(truths)
    np.testing.assert_allclose(estimates, truths, rtol=0.05, atol=1.0)
    assert truths[0] < 10.0 and truths[-1] > 200.0


def _broken_squares(specimen):
    """Squares whose film broke away, leaving them open (not the torn ones with a bent bar)."""
    holder = specimen.scene.holder
    bars = holder.primitives
    pitch = holder.mesh.pitch_um
    return [
        a
        for a in holder.areas
        if a.film_broken
        and a.film_covered
        and np.all(np.hypot(bars.cx - a.center[0], bars.cy - a.center[1]) > pitch)
        and np.hypot(*a.center) < holder.mesh.disk_radius_um - holder.mesh.rim_width_um - pitch
    ]


def test_broken_squares_stay_vacuum(grid):
    renderer = Renderer(grid)
    broken = _broken_squares(grid)[:3]
    assert broken
    for area in broken:
        o = _optics(area.center, 5000.0)
        image = renderer.render(o)
        fm = grid.rasterize(o.view)
        assert np.all(fm.material_id == MaterialId.VACUUM) and np.all(fm.thickness_nm == 0)
        np.testing.assert_allclose(image, o.dose_e_per_px_s, rtol=1e-4)
        cx, cy = area.center
        assert grid.holes(cx - 9.0, cy - 9.0, cx + 9.0, cy + 9.0) == []
        assert grid.particles(cx - 0.5, cy - 0.5, cx + 0.5, cy + 0.5) == []
        assert np.all(grid.ice_thickness_nm(*_pixel_world(o.view)) == 0)


def test_carbon_is_the_holey_film(grid):
    """Only the holes change: the carbon between them is the plain holey film's."""
    options = dict(grid.config.options, protein_density_per_um2=0.0)
    plain = Specimen(SpecimenConfig(seed=3, preparation="proteins", film="holey", options=options))
    hole = _hole(grid, _square(grid, 45.0))
    view = ViewWindow(center_um=hole.center_um, pixel_um=0.01, shape=(400, 400))
    a, b = grid.rasterize(view), plain.rasterize(view)
    carbon = b.material_id == MaterialId.AMORPHOUS_CARBON
    assert carbon.any()
    np.testing.assert_array_equal(a.material_id[carbon], b.material_id[carbon])
    np.testing.assert_array_equal(a.thickness_nm[carbon], b.thickness_nm[carbon])
    assert np.all(b.material_id[~carbon] == MaterialId.VACUUM)


@pytest.mark.skipif(not raster_nb.AVAILABLE, reason="no numba")
@pytest.mark.parametrize("pixel_um", [0.5, 0.01, 0.0005])
def test_the_numba_ice_is_the_numpy_ice(pixel_um, monkeypatch):
    specimen = Specimen(from_name(PRESET, seed=3))
    hole = _hole(specimen, _square(specimen, 45.0))
    view = ViewWindow(
        center_um=(hole.center_um[0] + 0.6, hole.center_um[1]), pixel_um=pixel_um, shape=(256, 320)
    )
    monkeypatch.setattr(raster_nb, "AVAILABLE", True)
    fast = specimen.rasterize(view)
    monkeypatch.setattr(raster_nb, "AVAILABLE", False)
    ref = specimen.rasterize(view)
    np.testing.assert_array_equal(fast.material_id, ref.material_id)
    np.testing.assert_allclose(fast.thickness_nm, ref.thickness_nm, rtol=1e-6, atol=1e-5)


# -- particles ----------------------------------------------------------------------------------
def test_apoferritin_is_an_octahedral_shell():
    blobs, _, volume = apoferritin_blobs(12.0)
    assert blobs.shape == (48, 3)
    r = np.linalg.norm(blobs, axis=1)
    assert np.all(r > 0.5 * 12.0 * APOFERRITIN_INNER_FRACTION) and np.all(r < 6.0)  # hollow, 8-12 nm
    assert 48 * volume == pytest.approx(24 * 23.6)
    rotations = octahedral_rotations()
    assert rotations.shape == (24, 3, 3)
    for g in rotations:  # the 24 rotations of O map the particle onto itself
        moved = blobs @ g.T
        d = np.linalg.norm(moved[:, None] - blobs[None], axis=-1)
        assert d.min(1).max() < 1e-9
    # but it is not spherical: two views differ
    z1 = np.sort(blobs[:, :2] @ [0.0, 1.0])
    tilt = np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    z2 = np.sort((blobs @ tilt.T)[:, :2] @ [0.0, 1.0])
    assert np.abs(z1 - z2).max() > 0.3


def test_particles_sit_in_ice_thick_enough_for_them(grid):
    for target in (45.0, 120.0):
        hole = _hole(grid, _square(grid, target))
        x, y = hole.center_um
        particles = grid.particles(x - 1.0, y - 1.0, x + 1.0, y + 1.0)
        # ~600 per um^2 over the hole (minus the rim a particle cannot reach)
        assert 0.7 * 600 * np.pi * 0.99**2 < len(particles) < 1.1 * 600 * np.pi
        centres = np.array([p.center_um for p in particles])
        assert np.all(np.hypot(centres[:, 0] - x, centres[:, 1] - y) < hole.radius_um)
        assert np.all(grid.ice_thickness_nm(centres[:, 0], centres[:, 1]) >= ICE_CLEARANCE * 12.0)
        d = np.hypot(*(centres[:, None] - centres[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        assert d.min() * 1000.0 > 11.0  # barely touching at most
        rot = np.array([p.rotation for p in particles])
        np.testing.assert_allclose(
            rot @ rot.transpose(0, 2, 1), np.broadcast_to(np.eye(3), rot.shape), atol=1e-9
        )
        assert np.abs(rot[:, 2, 2].mean()) < 0.1  # orientations spread over the sphere
    dry = _hole(grid, _square(grid, 3.0))
    assert grid.square_ice_thickness_nm()[dry.area_index] < 8.0
    x, y = dry.center_um
    assert grid.particles(x - 1.0, y - 1.0, x + 1.0, y + 1.0) == []


def test_particles_are_drawn_only_when_resolvable(grid):
    hole = _hole(grid, _square(grid, 45.0))
    low = grid.rasterize(ViewWindow(center_um=hole.center_um, pixel_um=0.005, shape=(256, 256)))
    assert low.under_thickness_nm is None
    view = ViewWindow(center_um=hole.center_um, pixel_um=0.0005, shape=(512, 512))
    fm = grid.rasterize(view)
    assert fm.under_thickness_nm is not None
    protein = fm.under_thickness_nm > 0.05
    assert np.all(fm.under_material[protein] == MaterialId.PROTEIN)
    assert np.all(fm.material_id[protein] == MaterialId.VITREOUS_ICE)  # embedded: ice stays the matrix
    # the protein displaces ice: the two add up to the ice thickness
    truth = grid.ice_thickness_nm(*_pixel_world(view))
    np.testing.assert_allclose(fm.thickness_nm + fm.under_thickness_nm, truth, rtol=1e-5, atol=1e-3)
    # each particle's protein is centred on its true position
    for p in grid.particles(*view.bounds_um()):
        r, c = view.world_to_pixel(*p.center_um)
        r, c = round(float(r)), round(float(c))
        if not (20 <= r < view.ny - 20 and 20 <= c < view.nx - 20):
            continue
        patch = fm.under_thickness_nm[r - 20 : r + 21, c - 20 : c + 21]
        cr, cc = ndimage.center_of_mass(patch)
        assert abs(cr - 20) < 1.5 and abs(cc - 20) < 1.5
        # a hollow shell: thinner through the middle than through the walls
        assert patch[20, 20] < patch.max()


def test_rotated_view_draws_the_same_particles(grid):
    hole = _hole(grid, _square(grid, 45.0))
    a = grid.rasterize(ViewWindow(center_um=hole.center_um, pixel_um=0.0005, shape=(384, 384)))
    b = grid.rasterize(
        ViewWindow(center_um=hole.center_um, pixel_um=0.0005, shape=(384, 384), rotation_rad=0.6)
    )
    assert a.under_thickness_nm is not None and b.under_thickness_nm is not None
    # the same protein volume in the shared central disk
    rows, cols = np.mgrid[0:384, 0:384]
    disk = (rows - 191.5) ** 2 + (cols - 191.5) ** 2 < 150**2
    va, vb = a.under_thickness_nm[disk].sum(), b.under_thickness_nm[disk].sum()
    assert va > 0 and vb == pytest.approx(va, rel=0.05)


def test_particles_are_found_in_a_noisy_exposure(grid):
    """At 40 e-/A^2 and 3 um underfocus, a matched filter (a CTF-imaged 8-12 nm shell, low-passed
    to 0.12 / nm) picks the particles at their true positions."""
    hole = _hole(grid, _square(grid, 45.0))
    n = 1024
    o = _optics(hole.center_um, 30000.0, defocus_um=-3.0, n=n)
    p_nm = o.view.pixel_um * 1000.0
    image = Renderer(grid).render(o).astype(np.float64)
    dose = 40.0 * (10.0 * p_nm) ** 2
    image = np.random.default_rng(0).poisson(image / image.mean() * dose).astype(np.float64)
    yy, xx = (np.mgrid[0:n, 0:n] - n // 2) * p_nm
    r2 = xx * xx + yy * yy
    shell = 2.0 * (np.sqrt(np.maximum(36.0 - r2, 0.0)) - np.sqrt(np.maximum(16.0 - r2, 0.0)))
    wave = np.fft.fft2(np.exp(1j * 0.02 * np.fft.ifftshift(shell))) * transfer_function((n, n), p_nm, o)
    template = np.abs(np.fft.ifft2(wave)) ** 2
    ky = np.fft.fftfreq(n, p_nm)[:, None]
    kx = np.fft.fftfreq(n, p_nm)[None, :]
    low_pass = np.exp(-(kx * kx + ky * ky) / (2.0 * 0.12**2))
    score = np.fft.ifft2(
        np.fft.fft2(image - image.mean()) * np.conj(np.fft.fft2(template - template.mean())) * low_pass
    ).real
    margin = int(8.0 / p_nm)
    truth = [p.center_um for p in grid.particles(*o.view.bounds_um())]
    tr, tc = o.view.world_to_pixel(np.array([t[0] for t in truth]), np.array([t[1] for t in truth]))
    keep = (tr > margin) & (tr < n - margin) & (tc > margin) & (tc < n - margin)
    tr, tc = tr[keep], tc[keep]
    assert tr.size >= 15
    peaks = score == ndimage.maximum_filter(score, size=margin)
    peaks[:margin] = peaks[-margin:] = False
    peaks[:, :margin] = peaks[:, -margin:] = False
    pr, pc = np.nonzero(peaks)
    best = np.argsort(score[pr, pc])[::-1][: tr.size]
    d = np.hypot(pr[best][:, None] - tr[None], pc[best][:, None] - tc[None]) * p_nm
    assert (d.min(1) < 1.5).mean() >= 0.9  # the strongest peaks are particles
    assert (d.min(0) < 1.5).mean() >= 0.9  # and they are nearly all of the particles


def test_deterministic_by_seed():
    a, b, c = (Specimen(from_name(PRESET, seed=s)) for s in (3, 3, 4))
    np.testing.assert_array_equal(a.square_ice_thickness_nm(), b.square_ice_thickness_nm())
    assert not np.array_equal(a.square_ice_thickness_nm(), c.square_ice_thickness_nm())
    hole = _hole(a, _square(a, 45.0))
    x, y = hole.center_um
    pa, pb = a.particles(x - 0.3, y - 0.3, x + 0.3, y + 0.3), b.particles(x - 0.3, y - 0.3, x + 0.3, y + 0.3)
    assert [p.center_um for p in pa] == [p.center_um for p in pb]
    np.testing.assert_array_equal([p.rotation for p in pa], [p.rotation for p in pb])
    view = ViewWindow(center_um=hole.center_um, pixel_um=0.0005, shape=(256, 256))
    fa, fb = a.rasterize(view), b.rasterize(view)
    np.testing.assert_array_equal(fa.thickness_nm, fb.thickness_nm)
    np.testing.assert_array_equal(fa.under_thickness_nm, fb.under_thickness_nm)
    pc = c.particles(x - 0.3, y - 0.3, x + 0.3, y + 0.3)
    assert [p.center_um for p in pc] != [p.center_um for p in pa]


def test_no_ice_ground_truth_on_other_films():
    s = Specimen(from_name("Dense Au on holey C"))
    assert s.square_ice_thickness_nm().size == 0
    assert s.holes(-10.0, -10.0, 10.0, 10.0) == []
    assert s.particles(-1.0, -1.0, 1.0, 1.0) == []
    assert np.all(s.ice_thickness_nm(np.zeros(3), np.zeros(3)) == 0)
