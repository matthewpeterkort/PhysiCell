"""Independent equilibrium and traction projection for native fiber allocations."""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from traction import contractile_sites, normal_operator, substrate_resultant, traction_field


def balance(graph, passive, active, resistance):
    if not np.isfinite(resistance).all() or (resistance <= 0).any():
        raise ValueError("Invalid substrate resistance")
    right = (passive+active).ravel()
    lhs = graph + diags(np.repeat(resistance, 2), format="csc")
    rate = spsolve(lhs, right)
    if not np.isfinite(rate).all() or np.linalg.norm(lhs @ rate - right) > 1e-7 * max(1., np.linalg.norm(right)):
        raise ValueError("Static balance residual")
    velocity = rate.reshape(-1, 2)
    reaction = velocity * resistance[:, None] - active
    np.testing.assert_allclose(reaction, passive-(graph@rate).reshape(-1, 2), atol=1e-6)
    return velocity, reaction


def passive_model(model):
    # Both contractile phenotypes use identical, unit-affinity contact laws.
    types = model["cell_definitions"]
    if any(t["phenotype"]["mechanics"] != types[0]["phenotype"]["mechanics"] for t in types):
        raise ValueError("Unequal pair laws need a type-specific reconstruction")
    # The cycle affects geometry through the captured cells. A contact rule
    # would require the actual pair coefficient in each snapshot.
    for rule in model.get("cell_rules", []):
        if "csv_data" not in rule or any(row.split(",")[1:4] != ["volume", "increases", "cycle entry"]
                                         for row in rule["csv_data"].splitlines()):
            raise ValueError("Unsupported rule in passive reconstruction")
    return {**model, "cell_rules": [], "cell_definitions": types[:1],
            "finite_voronoi": {**model["finite_voronoi"], "normal_drag_pN_min_per_um": 0}}


def traction_map(frame, position, model, x, y, cfg):
    def col(name):
        return frame.cell_column(name).astype(float)

    elastic = col("sheet_elastic_force_pN")
    radii = np.sqrt(col("plate_area_um2")/np.pi)
    applied = substrate_resultant(position, radii, elastic, passive_model(model), frame)
    law = model["finite_voronoi"]
    drive = col("sheet_crawl_force_pN")
    edge = col("sheet_edge_drive_pN")
    drag = (col("sheet_drag_pN_min_per_um") if "anchorage" in law
            else np.full(len(position), law["drag_pN_min_per_um"]))
    if law.get("normal_drag_pN_min_per_um", 0):
        graph = normal_operator(position, law["radius_um"], law["normal_drag_pN_min_per_um"])
        _, applied = balance(graph, applied, drive + edge, drag)
    raw = col("plate_traction_pN")
    activation = col("sheet_fiber_recruitment")
    edge_load = col("sheet_edge_load_pN")
    polar = col("sheet_aligned_load_pN")
    ring = col("sheet_isotropic_load_pN")
    crawl = np.linalg.norm(drive, axis=1)
    budget = raw * activation
    residual = abs(crawl + edge_load + polar + ring - budget)
    if (np.any(residual > .001 + 2e-6 * budget) or np.any(np.linalg.norm(edge, axis=1) > edge_load+.001)
            or np.any(polar < 0) or np.any(ring < 0) or np.any(activation > 1) or np.any(activation < 0)):
        raise ValueError("Native force allocation exceeds the recruited load")
    directions = col("motility_vector")[:, :2]
    parts = [position]
    reactions = [applied]
    projected = 0.
    for mode, load in (("polar", polar), ("ring", ring)):
        if not load.any():
            continue
        sites, pulls = contractile_sites(position, directions, load, law["radius_um"], cfg, mode,
                                         model["plate_surface"].get("coating_disk"))
        parts.append(sites)
        reactions.append(pulls)
        projected += np.linalg.norm(pulls, axis=1).sum()
    if projected > (polar+ring).sum() * (1+1e-8):
        raise ValueError("Paired forces exceed the native contractile reserve")
    audit = dict(recruitment=activation.mean(), mean_capacity_nN=raw.mean()/1000,
                 mean_drag_pN_min_per_um=drag.mean(),
                 mean_recruited_nN=budget.mean()/1000, mean_crawl_nN=crawl.mean()/1000,
                 mean_edge_nN=edge_load.mean()/1000, mean_axial_nN=polar.mean()/1000,
                 mean_ring_nN=ring.mean()/1000, unplaced_pN=max(0., (polar+ring).sum()-projected),
                 force_budget_relative=residual.sum()/max(1., budget.sum()),
                 elastic_imbalance=np.linalg.norm(elastic.sum(0))/max(1., np.linalg.norm(elastic, axis=1).sum()))
    field = traction_field(np.vstack(parts), np.vstack(reactions), x, y, cfg, audit=audit)
    return field, audit
