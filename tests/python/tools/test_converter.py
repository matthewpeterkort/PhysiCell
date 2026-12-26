"""Conversion must preserve rule order, units and strings with YAML meanings."""

import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml

from tools.models.convert_model_xml import dump_model


def test_conversion(tmp_path):
    model = ET.fromstring("""
        <PhysiCell_settings>
          <microenvironment_setup>
            <variable name="on" units="mmHg" ID="0"><initial_condition>1.5</initial_condition></variable>
            <variable name="off" units="mM" ID="1"><initial_condition>0</initial_condition></variable>
          </microenvironment_setup>
          <cell_rules><rulesets><ruleset version="3.0" enabled="true">
            <filename>rules.csv</filename>
          </ruleset></rulesets></cell_rules>
          <cell_definitions><cell_definition name="tumor" ID="0"><phenotype><cycle>
            <transition_rates><rate start_index="0" end_index="0">0.1</rate></transition_rates>
          </cycle></phenotype></cell_definition></cell_definitions>
          <user_parameters><threshold units="mmHg" type="double">0.5</threshold></user_parameters>
        </PhysiCell_settings>
    """)
    output = tmp_path / "model.yaml"
    dump_model(model, output)
    config = yaml.safe_load(output.read_text())
    substrates = config["microenvironment_setup"]["substrates"]
    assert [s["name"] for s in substrates] == ["on", "off"]
    assert substrates[0]["units"] == "mmHg"
    assert config["cell_rules"] == [{"version": 3.0, "enabled": True, "filename": "rules.csv"}]
    cycle = config["cell_definitions"][0]["phenotype"]["cycle"]
    assert cycle["phase_transition_rates"] == [{"start_index": 0, "end_index": 0, "value": 0.1}]
    assert config["user_parameters"]["threshold"] == {"units": "mmHg", "type": "double", "value": 0.5}


@pytest.mark.parametrize(
    "xml",
    [
        "<wrong_root/>",
        "<PhysiCell_settings><domain/><domain/></PhysiCell_settings>",
    ],
)
def test_reject_invalid_model(tmp_path, xml):
    output = tmp_path / "model.yaml"
    with pytest.raises(ValueError):
        dump_model(ET.fromstring(xml), output)
    assert not output.exists()


def test_extended_example_can_start():
    result = subprocess.run(
        [sys.executable, "-m", "tools.models.convert_tumor_immune_extended", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Convert the upstream extended" in result.stdout
