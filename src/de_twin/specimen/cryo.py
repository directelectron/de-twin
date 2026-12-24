"""Cryo-EM grids: vitreous ice in the holes of a holey film, and apoferritin in that ice.

The ``holey_ice`` film is the holey (R2/2) carbon film of a mesh grid with plunge-frozen
vitreous ice filling its perforations. The carbon is drawn as the ``holey`` film is; the
ice is drawn by the holder's film pass (:func:`.raster_nb.film_block`) with this module's
thickness model:

    t(x, y) = T_square * (1 + s . (r - c_square)) * (1 + RIM d^2) * F_hole * (1 + MENISCUS rho^2)

* ``T_square`` - one mean per grid square, drawn from the seed: log-normal about the
  ``ice_thickness_nm`` option, tilted by a gradient across the whole grid (blotting leaves
  one side thicker), with a few squares nearly dry and a few far too thick;
* ``s`` - a random in-square slope; ``d`` the distance from the square's centre (1 at its
  edge): the ice thickens toward the bars;
* ``F_hole`` - a per-hole factor (log-uniform scatter, hashed from the hole's lattice index);
* ``rho`` - the distance from the hole's centre over its radius: the meniscus thickens the
  ice toward the carbon edge.

Squares without film (broken or torn) stay vacuum: the reference an ice filter divides by.
Carbon is not covered with ice, so its contrast is unchanged.

Particles (the ``proteins`` preparation on ``holey_ice``) are an apoferritin model: a hollow
shell (outer diameter ``protein_diameter_nm``, inner two thirds of that) of 24 subunits
placed with octahedral (O) symmetry, each subunit two Gaussian blobs, so a projection shows
the particle's orientation. Their centres are a hashed, jittered lattice (density
``protein_density_per_um2``) kept where a hole holds ice at least as thick as a particle,
each with a uniformly random orientation. A particle displaces ice: the raster's primary
layer stays ice with ``t - L`` and the projected protein length ``L`` goes to the under
layer, so the renderer's mean-inner-potential phase and CTF give the weak phase contrast.
They are drawn only when a particle spans at least ``MIN_PARTICLE_PX`` raster pixels.

Ground truth: :meth:`HoleyIce.thickness_nm`, :meth:`HoleyIce.holes`,
:meth:`HoleyIce.square_thickness_nm` and :meth:`ApoferritinModel.particles` (also on
:class:`~de_twin.specimen.Specimen`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..hashing import SeedKind, hash_seed, mix_cell, rng_for, splitmix64, uniform_from_hash
from .geometry import JitteredLattice
from .materials import MaterialId, material
from .raster_nb import HOLE_INDEX_OFFSET  # hole lattice indices are offset positive before hashing
from .structures import Structure

# -- ice thickness model -------------------------------------------------------------------------
ICE_SQUARE_SIGMA_LOG = 0.45  # square-to-square scatter of ln(T_square)
ICE_GRID_GRADIENT = 0.6  # change of ln(T_square) from the grid's centre to its rim
ICE_EMPTY_FRACTION = 0.05  # squares blotted nearly dry
ICE_EMPTY_NM = (1.0, 8.0)
ICE_THICK_FRACTION = 0.06  # squares far too thick to image through
ICE_THICK_NM = (180.0, 450.0)
ICE_SQUARE_SLOPE = 0.25  # largest fractional change from a square's centre to its edge
ICE_SQUARE_RIM = 0.5  # ice thickens toward the bars: x (1 + RIM d^2)
ICE_HOLE_SCATTER = 0.08  # std of ln(F_hole)
ICE_MENISCUS = 0.25  # ice thickens toward the hole's carbon edge: x (1 + MENISCUS rho^2)
ICE_MIN_NM, ICE_MAX_NM = 0.5, 1000.0
ICE_SALT = 0x1CE
SQRT12 = math.sqrt(12.0)

# -- apoferritin -----------------------------------------------------------------------------------
APOFERRITIN_DIAMETER_NM = 12.0  # the geometry below is for this outer diameter, scaled to others
APOFERRITIN_INNER_FRACTION = 2.0 / 3.0
APOFERRITIN_SUBUNITS = 24
#: Volume of one ~20 kDa subunit (1.21 A^3 / Da): 24 of them fill the 8-12 nm shell.
SUBUNIT_VOLUME_NM3 = 23.6
BLOBS_PER_SUBUNIT = 2
BLOB_SIGMA_NM = 0.8
BLOB_HALF_SPACING_NM = 1.2  # the two blobs of a subunit sit this far either side of its centre
#: A generic direction (on no symmetry axis) and tangent for subunit 0; the other 23 are its
#: images under the 24 rotations of the octahedral group.
SUBUNIT_DIRECTION = (0.32, 0.55, 0.77)
SUBUNIT_TANGENT_HINT = (0.9, -0.3, 0.1)
MIN_PARTICLE_PX = 4.0  # outer diameter in raster pixels below which particles are not drawn
PARTICLE_JITTER = 0.35  # jitter of the particle lattice (fraction of a cell, each way)
ICE_CLEARANCE = 1.0  # a particle sits only where the ice is at least this many diameters thick
BLOB_TRUNCATE = 3.0  # blobs are drawn to this many sigma
PARTICLE_SALT = 0xAF0
MAX_PARTICLE_CELLS = 1 << 22
WINDOW_ELEMENTS = 1 << 22  # particle windows are drawn in batches of about this many pixels


def ice_mean_free_path_nm(ht_kv: float) -> float:
    """The renderer's mass-thickness mean free path of vitreous ice at ``ht_kv``: an image of
    ice ``t`` thick is ``exp(-t / that)`` of the vacuum's (300 nm at 200 kV, scaled by the
    Malis relativistic factor; about 360 nm at 300 kV)."""
    return float(material(MaterialId.VITREOUS_ICE).absorption_length_nm(ht_kv))


@dataclass(frozen=True)
class IceHole:
    """One perforation of a ``holey_ice`` film and the ice in it."""

    center_um: tuple[float, float]
    radius_um: float
    area_index: int  # the grid square
    lattice_index: tuple[int, int]  # the perforation's index on the film's hole lattice
    ice_thickness_nm: float  # at the hole's centre
    complete: bool  # the whole hole lies inside the square (not cut by a bar)


@dataclass(frozen=True)
class Particle:
    """One embedded particle: where it is and how it is turned."""

    center_um: tuple[float, float]
    rotation: np.ndarray  # (3, 3): particle frame -> specimen frame (z along the beam)
    area_index: int
    diameter_nm: float


class HoleyIce:
    """The ice of a ``holey_ice`` film on a mesh holder: per-square tables and the thickness
    model (the NumPy reference; the film kernel evaluates the same expressions)."""

    def __init__(self, holder, median_nm: float):
        self.holder = holder
        f = holder.film
        self.pitch_um = float(f.hole_pitch_um)
        self.radius_um = 0.5 * float(f.hole_diameter_um)
        self.seed = np.uint64(hash_seed(holder.seed, SeedKind.SUPPORT_FILM, 0, ICE_SALT))
        median = min(max(float(median_nm), ICE_MIN_NM), ICE_MAX_NM)
        n = len(holder.areas)
        self.mean_nm = np.zeros(n, np.float64)
        self.slope_x = np.zeros(n, np.float64)  # fractional change per um
        self.slope_y = np.zeros(n, np.float64)
        g = rng_for(holder.seed, SeedKind.SUPPORT_FILM, 0, ICE_SALT)
        theta = g.uniform(0.0, 2.0 * math.pi)
        gx, gy = math.cos(theta), math.sin(theta)
        radius = max(holder.mesh.disk_radius_um, 1.0)
        for area in holder.areas:
            if not area.film_covered or area.film_broken:
                continue
            r = rng_for(holder.seed, SeedKind.SUPPORT_FILM, area.index, ICE_SALT)
            u = r.uniform()
            z = r.standard_normal()
            if u < ICE_EMPTY_FRACTION:
                t = r.uniform(*ICE_EMPTY_NM)
            elif u > 1.0 - ICE_THICK_FRACTION:
                t = r.uniform(*ICE_THICK_NM)
            else:
                tilt = ICE_GRID_GRADIENT * (area.center[0] * gx + area.center[1] * gy) / radius
                t = median * math.exp(tilt + ICE_SQUARE_SIGMA_LOG * z)
            self.mean_nm[area.index] = min(max(t, ICE_MIN_NM), ICE_MAX_NM)
            phi = r.uniform(0.0, 2.0 * math.pi)
            amp = r.uniform(0.0, ICE_SQUARE_SLOPE) / max(area.half_span, 1e-9)
            self.slope_x[area.index] = amp * math.cos(phi)
            self.slope_y[area.index] = amp * math.sin(phi)

    # -- lattice ---------------------------------------------------------------------------------
    def _lattice(self, x, y):
        h = self.holder
        ox, oy = h.mesh.offset_um
        return x * h._cos + y * h._sin - ox, -x * h._sin + y * h._cos - oy

    def _world(self, lx, ly):
        h = self.holder
        ox, oy = h.mesh.offset_um
        a, b = lx + ox, ly + oy
        return h._cos * a - h._sin * b, h._sin * a + h._cos * b

    def area_at(self, x, y) -> np.ndarray:
        """Grid-square index under each world point (-1 on a bar, the rim or off the grid)."""
        h = self.holder
        m = h.mesh
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        lx, ly = self._lattice(x, y)
        qx = np.floor(lx / m.pitch_um + 0.5)
        qy = np.floor(ly / m.pitch_um + 0.5)
        u = np.abs(lx - qx * m.pitch_um)
        v = np.abs(ly - qy * m.pitch_um)
        hole = (u < h._half) & (v < h._half)
        if h._corner > 0:
            ic = h._half - h._corner
            du = np.maximum(u - ic, 0.0)
            dv = np.maximum(v - ic, 0.0)
            hole &= (du * du + dv * dv) < h._corner**2
        hole &= (x * x + y * y) <= h._usable2
        n = h._cell_count
        ci = qx - h._cell_origin
        cj = qy - h._cell_origin
        ok = hole & (ci >= 0) & (ci < n) & (cj >= 0) & (cj < n)
        ci = np.clip(ci, 0, n - 1).astype(np.int64)
        cj = np.clip(cj, 0, n - 1).astype(np.int64)
        return np.where(ok, h._cell_area[cj, ci], -1).astype(np.int64)

    def hole_factor(self, kx, ky) -> np.ndarray:
        """``F_hole`` of perforation (kx, ky)."""
        kx = np.asarray(kx, np.int64) + HOLE_INDEX_OFFSET
        ky = np.asarray(ky, np.int64) + HOLE_INDEX_OFFSET
        u = uniform_from_hash(splitmix64(self.seed ^ mix_cell(kx, ky)))
        return np.exp(ICE_HOLE_SCATTER * SQRT12 * (u - 0.5))

    def _thickness(self, x, y, ai, kx, ky, rho2):
        h = self.holder
        cx, cy = h.area_cx[ai], h.area_cy[ai]
        hx = np.where(h.area_hx[ai] > 0, h.area_hx[ai], 1.0)
        hy = np.where(h.area_hy[ai] > 0, h.area_hy[ai], 1.0)
        d = np.clip(np.hypot((x - cx) / hx, (y - cy) / hy), 0.0, 1.0)
        t = self.mean_nm[ai] * (1.0 + self.slope_x[ai] * (x - cx) + self.slope_y[ai] * (y - cy))
        t = t * (1.0 + ICE_SQUARE_RIM * d * d)
        t = t * self.hole_factor(kx, ky)
        t = t * (1.0 + ICE_MENISCUS * rho2)
        return np.maximum(t, 0.0)

    def block_thickness_nm(self, x, y, ai, lx, ly) -> tuple[np.ndarray, np.ndarray]:
        """(in_hole, ice nm) for points with known square ``ai`` and lattice coordinates."""
        p = self.pitch_um
        kx = np.floor(lx / p + 0.5)
        ky = np.floor(ly / p + 0.5)
        hu = lx - kx * p
        hv = ly - ky * p
        r2 = self.radius_um**2
        d2 = hu * hu + hv * hv
        inside = ~(d2 >= r2)
        t = self._thickness(x, y, ai, kx, ky, d2 / r2)
        return inside, np.where(inside, t, 0.0)

    # -- ground truth ----------------------------------------------------------------------------
    def thickness_nm(self, x_um, y_um) -> np.ndarray:
        """True ice thickness (nm) at world points; 0 on carbon, bars and film-less squares."""
        x, y = np.broadcast_arrays(np.asarray(x_um, np.float64), np.asarray(y_um, np.float64))
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        ai = self.area_at(x, y)
        ok = ai >= 0
        ok[ok] = self.mean_nm[ai[ok]] > 0
        out = np.zeros(x.shape, np.float64)
        if ok.any():
            lx, ly = self._lattice(x[ok], y[ok])
            inside, t = self.block_thickness_nm(x[ok], y[ok], ai[ok], lx, ly)
            out[ok] = np.where(inside, t, 0.0)
        return out.reshape(shape)

    def square_thickness_nm(self) -> np.ndarray:
        """``T_square`` of every grid square, by area index (0 where the square has no film)."""
        return self.mean_nm.copy()

    def holes(self, xmin: float, ymin: float, xmax: float, ymax: float) -> list[IceHole]:
        """The perforations whose centres lie in the world box, in squares that hold film."""
        corners_x = np.array([xmin, xmax, xmin, xmax], np.float64)
        corners_y = np.array([ymin, ymin, ymax, ymax], np.float64)
        lx, ly = self._lattice(corners_x, corners_y)
        p = self.pitch_um
        kx = np.arange(math.floor(lx.min() / p) - 1, math.ceil(lx.max() / p) + 2)
        ky = np.arange(math.floor(ly.min() / p) - 1, math.ceil(ly.max() / p) + 2)
        if kx.size * ky.size > MAX_PARTICLE_CELLS:
            raise ValueError("box too large to list its holes; ask for a smaller region")
        KX, KY = np.meshgrid(kx, ky)
        KX, KY = KX.ravel(), KY.ravel()
        X, Y = self._world(KX * p, KY * p)
        keep = (X >= xmin) & (X <= xmax) & (Y >= ymin) & (Y <= ymax)
        KX, KY, X, Y = KX[keep], KY[keep], X[keep], Y[keep]
        ai = self.area_at(X, Y)
        ok = ai >= 0
        ok[ok] = self.mean_nm[ai[ok]] > 0
        KX, KY, X, Y, ai = KX[ok], KY[ok], X[ok], Y[ok], ai[ok]
        t = self._thickness(X, Y, ai, KX, KY, 0.0)
        r = self.radius_um
        whole = np.ones(X.shape, bool)
        for dx, dy in ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r), (0.7 * r, 0.7 * r), (-0.7 * r, -0.7 * r)):
            ex, ey = self._world(KX * p + dx, KY * p + dy)
            whole &= self.area_at(ex, ey) == ai
        return [
            IceHole(
                (float(X[i]), float(Y[i])),
                r,
                int(ai[i]),
                (int(KX[i]), int(KY[i])),
                float(t[i]),
                bool(whole[i]),
            )
            for i in range(X.size)
        ]

    # -- the film kernel's arguments -------------------------------------------------------------
    def kernel_args(self) -> tuple:
        return (
            True,
            self.mean_nm,
            self.slope_x,
            self.slope_y,
            self.seed,
            ICE_SQUARE_RIM,
            ICE_HOLE_SCATTER * SQRT12,
            ICE_MENISCUS,
            np.uint8(MaterialId.VITREOUS_ICE),
        )


def no_ice_kernel_args() -> tuple:
    z = np.zeros(1, np.float64)
    return (False, z, z, z, np.uint64(0), 0.0, 0.0, 0.0, np.uint8(MaterialId.VITREOUS_ICE))


# ---------------------------------------------------------------------------------------------
# Apoferritin
# ---------------------------------------------------------------------------------------------
def octahedral_rotations() -> np.ndarray:
    """The 24 proper rotations of the cube (signed permutation matrices, det +1)."""
    import itertools

    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, s) in enumerate(zip(perm, signs)):
                m[row, col] = s
            if np.linalg.det(m) > 0:
                out.append(m)
    return np.array(out)


def apoferritin_blobs(diameter_nm: float = APOFERRITIN_DIAMETER_NM) -> tuple[np.ndarray, float, float]:
    """(centres (48, 3) nm in the particle frame, blob sigma nm, blob volume nm^3)."""
    scale = float(diameter_nm) / APOFERRITIN_DIAMETER_NM
    r_mid = 0.25 * APOFERRITIN_DIAMETER_NM * (1.0 + APOFERRITIN_INNER_FRACTION)
    n = np.asarray(SUBUNIT_DIRECTION, np.float64)
    n /= np.linalg.norm(n)
    t = np.cross(n, np.asarray(SUBUNIT_TANGENT_HINT, np.float64))
    t /= np.linalg.norm(t)
    sub = np.array([r_mid * n + BLOB_HALF_SPACING_NM * t, r_mid * n - BLOB_HALF_SPACING_NM * t])
    centres = np.einsum("gij,bj->gbi", octahedral_rotations(), sub).reshape(-1, 3)
    volume = SUBUNIT_VOLUME_NM3 / BLOBS_PER_SUBUNIT * scale**3
    return centres * scale, BLOB_SIGMA_NM * scale, volume


def _rotations_from_uniforms(u1, u2, u3) -> np.ndarray:
    """Uniformly distributed rotations (Shoemake's quaternion method), (n, 3, 3)."""
    a, b = np.sqrt(1.0 - u1), np.sqrt(u1)
    x, y = a * np.sin(2 * np.pi * u2), a * np.cos(2 * np.pi * u2)
    z, w = b * np.sin(2 * np.pi * u3), b * np.cos(2 * np.pi * u3)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class ApoferritinModel:
    """Apoferritin particles in the ice of a ``holey_ice`` film (see the module docstring)."""

    def __init__(self, ice: HoleyIce, diameter_nm: float, density_per_um2: float):
        self.ice = ice
        self.diameter_nm = float(diameter_nm)
        self.density = float(density_per_um2)
        self.blobs, self.sigma_nm, self.blob_volume_nm3 = apoferritin_blobs(self.diameter_nm)
        self.reach_nm = 0.5 * self.diameter_nm + BLOB_TRUNCATE * self.sigma_nm
        cell = 1.0 / math.sqrt(self.density) if self.density > 0 else 0.0
        seed = hash_seed(ice.holder.seed, SeedKind.PARTICLE, 0, PARTICLE_SALT)
        self.lattice = JitteredLattice(cell, seed, 0, jitter_frac=PARTICLE_JITTER) if cell > 0 else None

    def particles(self, xmin: float, ymin: float, xmax: float, ymax: float, area_index: int | None = None):
        """Every particle whose centre lies in the world box, as arrays
        ``(x_um, y_um, rotations (n, 3, 3), area_index)``."""
        empty = (np.zeros(0), np.zeros(0), np.zeros((0, 3, 3)), np.zeros(0, np.int64))
        L = self.lattice
        if L is None:
            return empty
        c = L.cell_um
        i0, i1 = math.floor(xmin / c) - 1, math.floor(xmax / c) + 1
        j0, j1 = math.floor(ymin / c) - 1, math.floor(ymax / c) + 1
        if (i1 - i0 + 1) * (j1 - j0 + 1) > MAX_PARTICLE_CELLS:
            raise ValueError("box too large to list its particles; ask for a smaller region")
        I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        x, y, h = L.sites(I.ravel(), J.ravel())
        keep = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        x, y, h = x[keep], y[keep], h[keep]
        ice = self.ice
        ai = ice.area_at(x, y)
        ok = ai >= 0
        ok[ok] = ice.mean_nm[ai[ok]] > 0
        if area_index is not None:
            ok &= ai == area_index
        x, y, h, ai = x[ok], y[ok], h[ok], ai[ok]
        # the whole particle inside its hole and its square
        lx, ly = ice._lattice(x, y)
        p = ice.pitch_um
        hu = lx - np.floor(lx / p + 0.5) * p
        hv = ly - np.floor(ly / p + 0.5) * p
        reach = self.reach_nm / 1000.0
        ok = np.hypot(hu, hv) <= ice.radius_um - reach
        for dx, dy in ((reach, 0.0), (-reach, 0.0), (0.0, reach), (0.0, -reach)):
            ok &= ice.area_at(x + dx, y + dy) == ai
        x, y, h, ai = x[ok], y[ok], h[ok], ai[ok]
        ok = ice.thickness_nm(x, y) >= ICE_CLEARANCE * self.diameter_nm
        x, y, h, ai = x[ok], y[ok], h[ok], ai[ok]
        u = [uniform_from_hash(splitmix64(h ^ np.uint64(k))) for k in (0x51, 0x52, 0x53)]
        return x, y, _rotations_from_uniforms(*u), ai

    def particle_list(self, xmin, ymin, xmax, ymax) -> list[Particle]:
        x, y, rot, ai = self.particles(xmin, ymin, xmax, ymax)
        return [
            Particle((float(x[i]), float(y[i])), rot[i], int(ai[i]), self.diameter_nm) for i in range(x.size)
        ]

    def drawn(self, context) -> bool:
        return self.lattice is not None and self.diameter_nm / (context.pixel_um * 1000.0) >= MIN_PARTICLE_PX

    def paint(self, context, area_index: int) -> None:
        """Draw the particles of square ``area_index`` that reach into the raster: projected
        protein length to the under layer, the same length of ice taken from the primary."""
        if not self.drawn(context):
            return
        reach = self.reach_nm / 1000.0
        b = context.aabb
        x, y, rot, _ = self.particles(
            b.xmin - reach, b.ymin - reach, b.xmax + reach, b.ymax + reach, area_index
        )
        if x.size == 0:
            return
        # Blob centres projected along the beam (z): world um.
        xy = np.matmul(rot[:, :2, :], self.blobs.T) / 1000.0  # (p, 2, b)
        bx = x[:, None] + xy[:, 0]
        by = y[:, None] + xy[:, 1]
        rows, cols = context.to_pixel(bx, by)
        crow, ccol = context.to_pixel(x, y)
        A = np.array([[context.axc, context.axr], [context.ayc, context.ayr]])
        g = A.T @ A
        s2 = 0.5 * (g[0, 0] + g[1, 1])
        separable = abs(g[0, 1]) <= 1e-9 * s2 and abs(g[0, 0] - g[1, 1]) <= 1e-9 * s2
        sigma_um = self.sigma_nm / 1000.0
        amp = self.blob_volume_nm3 / (2.0 * math.pi * self.sigma_nm**2)  # nm of projected protein
        # A fixed window per particle, the reach along each raster axis either side.
        half_c = math.ceil(reach / math.hypot(context.axc, context.ayc)) + 1
        half_r = math.ceil(reach / math.hypot(context.axr, context.ayr)) + 1
        h, w = 2 * half_r + 2, 2 * half_c + 2
        top = np.floor(crow).astype(np.int64) - half_r
        left = np.floor(ccol).astype(np.int64) - half_c
        dr = np.arange(h, dtype=np.float64)
        dc = np.arange(w, dtype=np.float64)
        total = np.zeros(context.npix, np.float64)
        chunk = max(1, WINDOW_ELEMENTS // (h * w * (1 if separable else len(self.blobs))))
        for a in range(0, x.size, chunk):
            sl = slice(a, a + chunk)
            rr = top[sl, None] + dr[None, :]  # (p, h) raster rows
            cc = left[sl, None] + dc[None, :]  # (p, w)
            if separable:
                inv = s2 / (2.0 * sigma_um * sigma_um)
                gy = np.exp(-((rr[:, None, :] - rows[sl, :, None]) ** 2) * inv)  # (p, b, h)
                gx = np.exp(-((cc[:, None, :] - cols[sl, :, None]) ** 2) * inv)  # (p, b, w)
                proj = amp * np.matmul(gy.transpose(0, 2, 1), gx)  # (p, h, w)
            else:
                X, Y = context.world(rr[:, :, None], cc[:, None, :])  # (p, h, w)
                proj = np.zeros(X.shape)
                for k in range(len(self.blobs)):
                    d2 = (X - bx[sl, k, None, None]) ** 2 + (Y - by[sl, k, None, None]) ** 2
                    proj += np.exp(-d2 / (2.0 * sigma_um * sigma_um))
                proj *= amp
            R = np.broadcast_to(rr[:, :, None], proj.shape)
            C = np.broadcast_to(cc[:, None, :], proj.shape)
            m = (proj > 1e-4) & (R >= 0) & (R < context.ny) & (C >= 0) & (C < context.nx)
            flat = (R[m] * context.nx + C[m]).astype(np.int64)
            total += np.bincount(flat, weights=proj[m], minlength=context.npix)
        flat = np.flatnonzero(total)
        if flat.size == 0:
            return
        L = total[flat].astype(np.float32)
        context.add_under(flat, MaterialId.PROTEIN, L)
        context.thick[flat] = np.maximum(context.thick[flat] - L, np.float32(0.0))


class ApoferritinStructure(Structure):
    """The fill of one grid square's owner primitive: its apoferritin particles."""

    required_layers: frozenset = frozenset()
    time_dependent = False

    def __init__(self, model: ApoferritinModel, area_index: int):
        self.model = model
        self.area_index = int(area_index)

    def fill(self, context, owner) -> None:
        self.model.paint(context, self.area_index)

    def numba_fill(self) -> bool:
        return False


__all__ = [
    "ApoferritinModel",
    "ApoferritinStructure",
    "HoleyIce",
    "IceHole",
    "Particle",
    "apoferritin_blobs",
    "ice_mean_free_path_nm",
    "octahedral_rotations",
]
