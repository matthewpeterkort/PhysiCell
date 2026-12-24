"""Observation model for an overdamped sheet coupled only to the substrate."""

import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import Voronoi, cKDTree


def normal_operator(position, reach, coefficient):
    """Independent reconstruction of clipped interfaces from the saved positions."""
    tessellation = Voronoi(position)
    i, j = tessellation.ridge_points.T
    vertices = np.array(tessellation.ridge_vertices)
    mid = (position[i] + position[j])/2
    delta = position[j] - position[i]
    separation = np.linalg.norm(delta, axis=1)
    normal = delta/separation[:, None]
    tangent = np.c_[-normal[:, 1], normal[:, 0]]
    endpoints = ((tessellation.vertices[vertices] - mid[:, None, :])*tangent[:, None, :]).sum(axis=-1)
    outside = ((mid-position.mean(0))*tangent).sum(axis=1) > 0
    coords = np.where(vertices < 0, np.where(outside, np.inf, -np.inf)[:, None], endpoints)
    radius = np.sqrt(np.maximum(0., reach**2 - separation**2/4))
    length = np.ptp(np.clip(coords, -radius[:, None], radius[:, None]), axis=1)
    weight = coefficient*length/separation
    keep = weight > 0
    indices = np.c_[2*i, 2*i+1, 2*j, 2*j+1][keep]
    rows = np.c_[normal, -normal][keep]*np.sqrt(weight[keep, None])
    b = csr_matrix((rows.ravel(), indices.ravel(), 4*np.arange(len(rows)+1)), shape=(len(rows), 2*len(position)))
    return (b.T @ b).tocsc()


def instantaneous_reaction(position, force, active, sheet):
    """Evaluate a static force balance only. Never propagate positions or cell state."""
    drag = sheet["drag_pN_min_per_um"]
    matrix = normal_operator(position, sheet["radius_um"], sheet["normal_drag_pN_min_per_um"])
    rhs = (force + active).ravel()
    rate = spsolve(matrix + drag*eye(len(rhs), format="csc"), rhs)
    dissipative = -(matrix @ rate).reshape(-1, 2)
    result = force + dissipative
    if not np.isfinite(rate).all() or not np.allclose(
            result, drag*rate.reshape(-1, 2)-active, rtol=1e-7, atol=1e-6):
        raise ValueError("Snapshot force balance failed")
    return result


def substrate_resultant(position, radius, elastic, settings, frame, order=None):
    """Total horizontal force on a uniform support for the single-type controls."""
    if len(settings["cell_definitions"]) != 1 or settings["options"]["virtual_wall_at_domain_edge"]:
        raise ValueError("Projection requires one type and no wall force")
    pair = settings["cell_definitions"][0]["phenotype"]["mechanics"]
    adhesion = pair["cell_cell_adhesion_strength"]
    reach = pair["relative_maximum_adhesion_distance"]
    if "cell_adhesion_affinities" in pair or settings.get("cell_rules"):
        raise ValueError("Projection requires constant, unit-affinity pair coefficients")
    repulsion = pair["cell_cell_repulsion_strength"]
    sheet = settings["finite_voronoi"]
    # Stock pair contributions are velocities. Recover force with the same drag
    # used to turn the energy gradient into velocity. Add each pair once.
    drag = sheet["drag_pN_min_per_um"]
    extent = max(1., reach) if adhesion else 1.
    i, j = cKDTree(position).query_pairs(2 * radius.max()*extent, output_type="ndarray").T
    delta = position[i] - position[j]
    dist = np.linalg.norm(delta, axis=1)
    contact = radius[i] + radius[j]
    scale = drag * repulsion * np.maximum(0, 1 - dist / contact)**2 / dist
    if adhesion and reach:
        scale -= drag * adhesion * np.maximum(0, 1 - dist / (contact*reach))**2 / dist
    result = elastic.copy()
    np.add.at(result, i, delta * scale[:, None])
    np.add.at(result, j, -delta * scale[:, None])
    if sheet.get("normal_drag_pN_min_per_um", 0):
        active = frame.cell_column("sheet_edge_drive_pN").astype(float)
        active += drag * frame.cell_column("motility_vector")[:, :2].astype(float)
        if order is not None:
            active = active[order]
        result = instantaneous_reaction(position, result, active, sheet)
    return result


def smooth_field(field, cfg):
    """Symmetric window average. Its transpose has the same centered convolution kernel."""
    width = cfg["traction_window_px"] // cfg["traction_step_px"]
    # Center even box widths by averaging the two adjacent placements per axis.
    for axis in range(2):
        positive = uniform_filter1d(field, width, axis=axis, mode="constant")
        if width % 2 == 0:
            negative = uniform_filter1d(field, width, axis=axis, origin=-1, mode="constant")
            positive = (positive + negative) / 2
        field = positive
    return uniform_filter(field, cfg["bead_smoothing_grid"], mode="constant")


def traction_field(position, force, x, y, cfg, *, audit=None):
    """Map center reactions onto the measurement grid, preserving integral and first moment.

    With no other passive force, substrate drag minus active propulsion equals
    the sheet elastic force. This gives a resultant per cell, not subcellular
    dipoles. The two box filters approximate the bead window and displacement
    averaging in the authors' zero-regularization Fourier analysis.
    """
    pitch = cfg["pixel_um"] * cfg["traction_step_px"]
    col, row = ((position - np.array([x[0, 0], y[0, 0]]) * cfg["pixel_um"]) / pitch).T
    i, j = np.floor(row).astype(int), np.floor(col).astype(int)
    u, v = col - j, row - i
    width = cfg["traction_window_px"] // cfg["traction_step_px"]
    outside = max(0, -i.min(), -j.min(), i.max()+2-x.shape[0], j.max()+2-x.shape[1])
    padding = width // 2 + cfg["bead_smoothing_grid"] // 2 + 1 + outside
    field = np.zeros((x.shape[0]+2*padding, x.shape[1]+2*padding), dtype=complex)
    resultant = force[:, 0] + 1j * force[:, 1]
    for dy, wy in enumerate((1 - v, v)):
        for dx, wx in enumerate((1 - u, u)):
            np.add.at(field, (padding + i + dy, padding + j + dx), resultant * wx * wy / pitch**2)
    field = smooth_field(field, cfg)
    if abs(field.sum() * pitch**2 - resultant.sum()) > 1e-8 * max(1, np.sum(abs(resultant))):
        raise ValueError("Traction projection lost force before cropping")
    cropped = field[padding:-padding, padding:-padding]
    if audit is not None:
        total = abs(field).sum()
        audit["cropped_fraction"] = max(0., 1 - abs(cropped).sum()/total) if total else 0.
    return cropped


def contractile_sites(position, active, load, reach, cfg, mode, disk=None):
    """Opposed pole pairs clipped to each cell's own finite Voronoi region."""
    n = cfg["isotropic_pairs"]
    fraction = cfg["pole_reach_fraction"]
    if not isinstance(n, int) or n < 2 or not 0 < fraction <= 1:
        raise ValueError("Invalid pole placement")
    angles = np.arange(n) * np.pi / n
    axes = np.tile(np.c_[np.cos(angles), np.sin(angles)], (len(position), 1, 1))
    weight = np.full((len(position), n), 1/n)
    if mode == "polar":
        speed = np.linalg.norm(active, axis=1)
        moving = speed > 0
        axes[moving, 0] = active[moving] / speed[moving, None]
        weight[moving] = 0
        weight[moving, 0] = 1
    elif mode != "ring":
        raise ValueError(f"Unknown distribution: {mode}")
    i, j = cKDTree(position).query_pairs(2*reach, output_type="ndarray").T
    delta = position[j] - position[i]
    distance2 = np.einsum("ij,ij->i", delta, delta)
    half = np.full((len(position), n), float(reach))
    for row in (i, j):
        projection = 2 * abs(np.einsum("ij,ikj->ik", delta, axes[row]))
        limit = np.divide(distance2[:, None], projection, out=np.full_like(projection, np.inf), where=projection > 0)
        np.minimum.at(half, row, limit)
    ids, direction = np.nonzero(weight)
    unit = axes[ids, direction]
    pull = unit * (load[ids] * weight[ids, direction] / 2)[:, None]
    span = half[ids, direction] * fraction
    low, high = -span, span
    if disk and not disk["exterior_fraction"]:
        delta = position[ids] - [disk["center_x_um"], disk["center_y_um"]]
        along = (delta*unit).sum(axis=1)
        width = np.sqrt(np.maximum(0., disk["radius_um"]**2 - (delta**2).sum(axis=1) + along**2))
        low = np.maximum(low, -along-width)
        high = np.minimum(high, -along+width)
    use = high > low  # No pair can form on a wholly uncoated segment.
    plus = position[ids[use]] + unit[use]*high[use, None]
    minus = position[ids[use]] + unit[use]*low[use, None]
    return np.vstack([plus, minus]), np.vstack([-pull[use], pull[use]])



def remaining_load(frame, settings):
    sheet = settings["finite_voronoi"]
    load = frame.cell_column("plate_traction_pN").astype(float)
    fraction = sheet.get("edge_propulsion_fraction", 0)
    if fraction:
        free = frame.cell_column("sheet_free_edge_um").astype(float)
        perimeter = frame.cell_column("sheet_perimeter_um").astype(float)
        load *= 1 - fraction * free / perimeter
    return load


def remaining_poles(frame, position, settings, cfg, mode):
    sheet = settings["finite_voronoi"]
    active = frame.cell_column("motility_vector")[:, :2].astype(float)
    load = remaining_load(frame, settings)
    disk = settings["plate_surface"].get("coating_disk")
    if mode.startswith("isolated_"):
        # Observation-only counterfactual. Keep all saved motion and reactions
        # fixed and reserve what was already used for exposed-edge propulsion.
        reserved = frame.cell_column("plate_traction_pN").astype(float) - load
        coverage = frame.cell_column("plate_coated_fraction") if disk else 1.
        load = np.maximum(0., cfg["isolated_cell_load_nN"]*1000*coverage - reserved)
        mode = mode.removeprefix("isolated_")
    return contractile_sites(position, active, load, sheet["radius_um"], cfg, mode, disk)
