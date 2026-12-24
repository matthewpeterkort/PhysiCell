"""Reconcile each observed field and the fates of the cells visible at dosing."""

import numpy as np
import pandas as pd


def verify_population(folder, lives, protocol, interval):
    """Check the closed AU565 plate, including daughter identities and pre-wash snapshots."""
    census = pd.read_csv(folder / "reconciliation.csv")
    if not np.array_equal(census.time_min, np.arange(0, protocol["end_min"] + interval, interval)):
        raise ValueError(f"Incomplete native census in {folder}")
    roots = lives.index.get_level_values("generation") == 0
    if roots.sum() != protocol["plated_cells"] or not lives.loc[roots, "start_min"].eq(0).all():
        raise ValueError(f"Unmatched initial seeding in {folder}")
    divisions = lives[lives.outcome == "division"]
    if (not divisions.division_min.eq(divisions.end_min).all()
            or not lives.division_min.notna().eq(lives.outcome == "division").all()
            or not lives.death_min.notna().eq(lives.outcome == "death").all()):
        raise ValueError(f"Inconsistent native terminal events in {folder}")
    children = lives[~roots].reset_index()
    parents = ["parent_id", "parent_generation"]
    births = children.join(divisions.division_min.rename("birth"), on=parents)
    sizes = births.groupby(parents).size()
    retained = births[births.cell_id == births.parent_id]
    if (not births.start_min.eq(births.birth).all() or births[parents].isna().any().any()
            or not births.generation.eq(births.parent_generation + 1).all()
            or len(sizes) != len(divisions) or not sizes.eq(2).all()
            or len(retained) != len(divisions)):
        raise ValueError(f"Unmatched daughter lineage in {folder}")

    def count(times):
        return np.searchsorted(np.sort(times.dropna()), census.time_min, side="right")

    removed = lives.loc[lives.outcome == "live_removal", "end_min"]
    # Ordinary losses precede the image. Same-time wash losses follow it.
    losses = count(removed)
    if protocol["plate_washes"]:
        wash = pd.read_csv(folder / "wash_census.csv")
        discarded = wash[wash.viability == "live"].groupby("time_min").discarded.sum()
        if sorted(discarded.index) != sorted(w["time"] for w in protocol["plate_washes"]):
            raise ValueError(f"Incomplete wash census in {folder}")
        losses = losses - census.time_min.map(discarded).fillna(0)
    expected = dict(division=count(lives.division_min), death_onset=count(lives.death_min),
                    live_removal=losses)
    expected["live"] = protocol["plated_cells"] + expected["division"] - expected["death_onset"] - losses
    invalid = census[list(expected)].ne(pd.DataFrame(expected)).any(axis=1)
    if invalid.any():
        first = census.time_min[invalid].iloc[0]
        raise ValueError(f"Unreconciled live population at {first:g} min in {folder}")


def drug_ledger(folder, case):
    """Reconstruct the drug balance from raw pools and extents, without the study's inventory weights."""
    material = pd.read_csv(folder / "material.csv")
    columns = material.pivot(index="time_min", columns=["compartment", "quantity"], values="fmol")
    fields = columns["field"]
    resident = columns["intracellular"].add(columns["removed"], fill_value=0)
    extents = columns["reaction_extent"].add(columns["removed"], fill_value=0)

    def flux(reaction):
        return extents["chemical_extent_epithelial." + reaction]

    def pool(species):
        return resident["chemical_pool_" + species]

    mobile = ["drug"]
    amount = resident.membrane_drug + resident.dna_analog
    for tag in ("dFdCMP", "dFdCDP", "dFdCTP", "RNR_adduct", "lost_analog", "excised_gemcitabine"):
        amount += pool(tag)
    if "dFdU" in fields:
        mobile += ["dFdU", "complex"]
        amount += resident.membrane_dFdU + pool("dFdUMP") + pool("dFdUDP") + pool("dFdUTP")
    else:
        amount += pool("deaminated")
    transfers = pd.read_csv(folder / "exchanges.csv")
    transfers = transfers[transfers.substrate.isin(mobile)]
    fresh = transfers.groupby("time_min")[["incoming_fmol", "discarded_fmol"]].sum()
    # At an exchange timestamp the native snapshot precedes the transfer receipt.
    exchanged = fresh.cumsum().reindex(fields.index, method="ffill").shift(fill_value=0).fillna(0)
    total = amount + fields[mobile].sum(axis=1) + flux("clearance") + exchanged.discarded_fmol
    residual = total - total.iloc[0] - exchanged.incoming_fmol
    triphosphate = (pool("dFdCTP") + resident.dna_analog + pool("lost_analog")
                    + pool("excised_gemcitabine") + flux("hydrolyze_dFdCTP"))
    return pd.DataFrame(dict(well=case["well"], seed=case["seed"], supplied_fmol=exchanged.incoming_fmol,
                             discarded_fmol=exchanged.discarded_fmol, residual_fmol=residual,
                             dFdCDP_residual_fmol=pool("dFdCDP")+flux("inhibit_RNR")+flux("third_phosphate")
                             - flux("second_phosphate"),
                             dFdCTP_residual_fmol=triphosphate-flux("third_phosphate"))).reset_index()


def native_lifetimes(folder, protocol, interval):
    keys = ["cell_id", "generation"]
    parents = {"parent_id": "Int64", "parent_generation": "Int64"}
    columns = [*keys, *parents, "start_min", "end_min", "outcome", "s_entry_min", "division_min", "death_min"]
    lives = pd.read_csv(folder / "lifetimes.csv", dtype=parents, usecols=columns).set_index(keys)
    if not lives.index.is_unique:
        raise ValueError(f"Duplicate native lifetime in {folder}")
    verify_population(folder, lives, protocol, interval)
    return lives


def field_ledger(folder, case, protocol, fields, lives):
    keys = ["cell_id", "generation"]
    # write_rows omits a table with no events. The baseline and every frame must still balance.
    path = folder / "crossings.csv"
    events = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=[*keys, "field", "time_min", "event"])
    start = protocol["treatment_min"]
    for name, rows in fields[~fields.field.isin(["sampled", "well"])].groupby("field"):
        tracks = pd.read_csv(folder / f"observed_lifetimes_{name}.csv")
        cohort = tracks[(tracks.start_min == start) & tracks.excluded_reason.isna()
                        & ~(tracks.death_onset_min <= start)]
        census = lives.loc[pd.MultiIndex.from_frame(cohort[keys])]
        active = census.s_entry_min <= start
        # A left-censored G2/M founder can have no recorded S entry.
        unknown = census.s_entry_min.isna() & (census.index.get_level_values("generation") == 0)
        pre_s = ~active & ~unknown
        images = rows.loc[rows.available & (rows.minutes_since_dosing >= 0)].set_index("time_min").sort_index()
        if images.empty or images.index[0] != start:
            raise ValueError(f"Missing first post-exchange image in {folder}/{name}")
        initial = tracks[(tracks.start_min == start) & tracks.excluded_reason.isna()]
        present = set(initial[keys].itertuples(index=False, name=None))
        if (len(present) != len(initial) or len(present) != images.visible_nuclei.iloc[0]
                or len(census) != images.live_cells.iloc[0]):
            raise ValueError(f"Unmatched baseline cohort at {start:g} min in {folder}/{name}")
        # Assign events during a gap in the acquisition to the next usable image.
        changes = events[(events.field == name) & (events.time_min > start)
                         & (events.time_min <= images.index[-1])].copy()
        bin_index = images.index.searchsorted(changes.time_min)
        changes["frame"] = images.index[bin_index]
        changes["previous"] = images.index[bin_index - 1]
        changes = changes.join(lives[["start_min", "outcome"]], on=keys, validate="many_to_one")
        if changes.start_min.isna().any():
            raise ValueError(f"Unknown lifetime among {name} field crossings in {folder}")
        for event in changes.sort_values("time_min", kind="stable").itertuples():
            key = event.cell_id, event.generation
            if event.event == "visible" and key not in present:
                present.add(key)
            elif event.event in ("field_exit", "lifetime_end") and key in present:
                present.remove(key)
            else:
                raise ValueError(f"Invalid {event.event} for {key} at {event.time_min:g} min in {folder}/{name}")
        visible = changes.event == "visible"
        born = visible & (changes.start_min > changes.previous)
        ended = changes.event == "lifetime_end"
        division = ended & (changes.outcome == "division")
        counts = pd.DataFrame(dict(visible_births=born, entries=visible & ~born, field_exits=changes.event == "field_exit",
                                   dividing_mothers=division, live_removals=ended & changes.outcome.eq("live_removal"),
                                   corpse_removals=ended & changes.outcome.eq("death"), other_removals=ended & ~division))
        counts = counts.groupby(changes.frame).sum().reindex(images.index, fill_value=0)
        counts["visible_change"] = (counts.visible_births + counts.entries - counts.field_exits
                                    - counts.dividing_mothers - counts.other_removals)
        baseline = images.visible_nuclei.iloc[0]
        mismatch = (counts.visible_change.cumsum() + baseline).ne(images.visible_nuclei)
        if mismatch.any():
            raise ValueError(f"Unreconciled counts at {images.index[mismatch][0]:g} min in {folder}/{name}")
        for t, row in counts.iterrows():
            divided = census.division_min <= t
            lengths = census.loc[divided & active, ["division_min", "s_entry_min"]]
            yield dict(well=case["well"], seed=case["seed"], field=name, elapsed_min=t-start,
                       visible=images.at[t, "visible_nuclei"], baseline=baseline,
                       dead_present=images.at[t, "dead_present"], **row.to_dict(),
                       initial_live=len(census), in_s_or_later=active.sum(),
                       divided_from_s_or_later=(divided & active).sum(), divided_from_g1=(divided & pre_s).sum(),
                       initial_phase_unknown=unknown.sum(), divided_from_unknown=(divided & unknown).sum(),
                       native_deaths=(census.death_min <= t).sum(), tracked_divisions=divided.sum(),
                       median_s_to_division_h=(lengths.division_min-lengths.s_entry_min).median()/60)
