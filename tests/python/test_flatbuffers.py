import flatbuffers
import pytest
from physicell import Model
from physicell_api import CountedProtein, CountedProteinT, TranslationActivity, TranslationActivityT
from physicell_api.CountedProtein import AddInitialMolecules, End, Start


def pack(record):
    builder = flatbuffers.Builder(0)
    builder.Finish(record.Pack(builder))
    return builder.Output()


@pytest.mark.parametrize("count", [None, 0, 1_000_000])
def test_counted_protein(count):
    builder = flatbuffers.Builder(0)
    Start(builder)
    if count is not None:
        AddInitialMolecules(builder, count)
    builder.Finish(End(builder))
    record = CountedProteinT.InitFromPackedBuf(builder.Output())
    assert record.initialMolecules == count
    assert CountedProtein.GetRootAs(pack(record)).InitialMolecules() == count


@pytest.mark.parametrize("rate", [None, 0.0, 0.125])
def test_translation_activity(rate):
    record = TranslationActivityT(onRatePerMin=rate, offRatePerMin=2.5, initial="on", daughter="inherit")
    table = TranslationActivity.GetRootAs(pack(record))
    assert table.OnRatePerMin() == rate
    assert table.OffRatePerMin() == 2.5
    assert table.Initial() == b"on"
    assert table.Daughter() == b"inherit"
    restored = TranslationActivityT.InitFromObj(table)
    assert restored.onRatePerMin == rate
    assert restored.offRatePerMin == 2.5
    assert restored.initial == b"on"
    assert restored.daughter == b"inherit"


def test_model_import():
    from physicell import CountedProtein as ModelCountedProtein

    assert Model.__module__.startswith("physicell.")
    assert ModelCountedProtein(initial_molecules=0).initial_molecules == 0
