"""Reconcile each observed field and the fates of the cells visible at dosing."""

import numpy as np
import pandas as pd


def verify_population(folder, lives, protocol):
    """Recount the native pre-wash snapshots from lifetimes, independently of field visibility."""
    census = pd.read_csv(folder / "reconciliation.csv")

    def count(times, side="right"):
        return np.searchsorted(np.sort(times.dropna()), census.time_min, side=side)

    removed = lives.loc[lives.outcome == "live_removal", "end_min"]
    expected = protocol["plated_cells"] + count(lives.division_min) - count(lives.death_min) - count(removed, "left")
    if not census.live.eq(expected).all():
        first = census.time_min[census.live != expected].iloc[0]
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


def native_lifetimes(folder, protocol):
    keys = ["cell_id", "generation"]
    lives = pd.read_csv(folder / "lifetimes.csv", usecols=keys+[
        "start_min", "end_min", "outcome", "s_entry_min", "division_min", "death_min"
    ]).set_index(keys, verify_integrity=True)
    verify_population(folder, lives, protocol)
    return lives


def field_ledger(folder, case, protocol, fields, lives):
    events = pd.read_csv(folder / "crossings.csv")
    keys = ["cell_id", "generation"]
    start = protocol["treatment_min"]
    for name, rows in fields[~fields.field.isin(["sampled", "well"])].groupby("field"):
        tracks = pd.read_csv(folder / f"observed_lifetimes_{name}.csv")
        cohort = tracks[(tracks.start_min == start) & tracks.excluded_reason.isna()
                        & ~(tracks.death_onset_min <= start)]
        census = lives.loc[pd.MultiIndex.from_frame(cohort[keys])]
        active = census.s_entry_min <= start
        images = rows.loc[rows.available & (rows.minutes_since_dosing >= 0)].set_index("time_min").sort_index()
        if images.empty or images.index[0] != start:
            raise ValueError(f"Missing first post-exchange image in {folder}/{name}")
        # Assign events during a gap in the acquisition to the next usable image.
        changes = events[(events.field == name) & (events.time_min > start)
                         & (events.time_min <= images.index[-1])].copy()
        bin_index = images.index.searchsorted(changes.time_min)
        changes["frame"] = images.index[bin_index]
        changes["previous"] = images.index[bin_index - 1]
        changes = changes.join(lives[["start_min", "outcome"]], on=keys, validate="many_to_one")
        if changes.start_min.isna().any():
            raise ValueError(f"Unknown lifetime among {name} field crossings in {folder}")
        visible = changes.event == "visible"
        born = visible & (changes.start_min > changes.previous)
        ended = changes.event == "lifetime_end"
        division = ended & (changes.outcome == "division")
        counts = pd.DataFrame(dict(visible_births=born, entries=visible & ~born, field_exits=changes.event == "field_exit",
                                   dividing_mothers=division, other_removals=ended & ~division))
        counts = counts.groupby(changes.frame).sum().reindex(images.index, fill_value=0)
        counts["visible_change"] = (counts.visible_births + counts.entries - counts.field_exits
                                    - counts.dividing_mothers - counts.other_removals)
        baseline = images.visible_nuclei.iloc[0]
        if not (counts.visible_change.cumsum() + baseline).eq(images.visible_nuclei).all():
            raise ValueError(f"Unreconciled counts for {name} in {folder}")
        for t, row in counts.iterrows():
            divided = census.division_min <= t
            lengths = census.loc[divided & active, ["division_min", "s_entry_min"]]
            yield dict(well=case["well"], seed=case["seed"], field=name, elapsed_min=t-start,
                       visible=images.at[t, "visible_nuclei"], baseline=baseline,
                       dead_present=images.at[t, "dead_present"], **row.to_dict(),
                       initial_live=len(census), in_s_or_later=active.sum(),
                       divided_from_s_or_later=(divided & active).sum(), divided_from_g1=(divided & ~active).sum(),
                       native_deaths=(census.death_min <= t).sum(), tracked_divisions=divided.sum(),
                       median_s_to_division_h=(lengths.division_min-lengths.s_entry_min).median()/60)
