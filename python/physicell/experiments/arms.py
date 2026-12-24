"""Named study arms with independent protocols and a shared input root."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..composition.sources import resolve_input
from ..config_schema import validate_config
from ..study_profiles import Profile, fingerprint, read_input
from .comparison import check_labels, run_studies

if TYPE_CHECKING:
    from ..study import WellStudy


def _apply(study, label, *, plates=None, protocol=None, observation=None, profiles=(), parameters=None,
           compound=None, condition=None, environment=None, numerics=None, append_readouts=(), remove_readouts=()):
    """Replace complete protocol fields. Model changes follow ordinary profile ownership rules."""
    if not all(isinstance(seq, (list, tuple)) for seq in (profiles, append_readouts, remove_readouts)):
        raise ValueError(f"Expected lists of profiles and readouts in {label}")
    changes = {}
    if environment is not None:
        changes["environment"] = environment
    if numerics is not None:
        changes["numerics"] = {**(study.numerics or {}), **numerics}
    for key, data in (("protocol", protocol), ("observation", observation)):
        if data is not None:
            original = getattr(study, key)
            options = {"plates": plates} if key == "protocol" else {}
            try:
                original_data = asdict(original, dict_factory=lambda fields: {
                    name: value for name, value in fields if value is not None
                })
                changes[key] = type(original).read({**original_data, **data}, **options)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{label} ({key}): {error}") from error
    observation = changes.get("observation", study.observation)
    if append_readouts or remove_readouts:
        columns = [c for c in observation.cell_readouts if c not in remove_readouts] + list(append_readouts)
        if set(remove_readouts) - set(observation.cell_readouts) or len(set(columns)) != len(columns):
            raise ValueError(f"Unknown removal or duplicate cell readout in {label}")
        changes["observation"] = replace(observation, cell_readouts=tuple(columns))
    files = dict(study.files)
    for key, reference in (("compound", compound), ("condition", condition)):
        if reference is not None:
            name, checksum, profile = Profile.read_reference(study.input_root, reference)
            if files.setdefault(name, checksum) != checksum:
                raise ValueError(f"Study input changed after loading: {name}")
            changes[key] = profile
    study = replace(study, **changes, files=files)
    for profile in profiles:
        if isinstance(profile, str):
            study = study.with_profile(study.input_root / profile)
        else:
            extra = Profile.read(profile, source=label)
            study = replace(study, additional_profiles=(*study.additional_profiles, extra))
    return study.with_parameters(parameters, reason=label)


@dataclass(frozen=True)
class StudySet:
    study: "WellStudy"
    common: Mapping
    arms: Mapping
    source: Path
    checksum: str
    plates: Mapping = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path):
        from ..study import WellStudy

        source, record = resolve_input(path)
        shared = {"plates": {}}
        spec = read_input(record, shared=shared)
        plates = spec.pop("plates", shared["plates"])
        spec.pop("records", None)
        validate_config(spec, "experiment", "studySet", source=str(record))
        common = spec.pop("common", {})
        if set(spec) != {"study", "arms"} or not isinstance(common, Mapping):
            raise ValueError("Expected study, optional common settings and named arms")
        check_labels(spec["arms"])
        return cls(WellStudy.from_yaml(source.parent / spec["study"]), common, spec["arms"],
                   source, fingerprint(source), plates)

    def arm(self, name, *, base=None):
        if name not in self.arms:
            raise ValueError(f"Unknown arm {name} in {self.source}")
        study = base or self.study
        study = replace(study, files={**study.files, str(self.source): self.checksum})
        if self.common:
            study = _apply(study, f"{self.source}#common", plates=self.plates, **self.common)
        return _apply(study, f"{self.source}#{name}", plates=self.plates, **self.arms[name])

    def studies(self, *, profiles=(), readouts=()):
        for name in self.arms:
            study = self.arm(name)
            for profile in profiles:
                study = study.with_profile(profile)
            if readouts:
                study = _apply(study, name, append_readouts=readouts)
            yield name, study

    def run(self, output, *, profiles=(), readouts=(), **options):
        studies = self.studies(profiles=profiles, readouts=readouts)
        return run_studies(studies, output, self.arms, matched=False, **options)
