"""Conversion must preserve rule order, units and strings with YAML meanings."""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from tools.models.convert_model_xml import dump_model
from tools.models.convert_tumor_immune_extended import prepare
from tools.models.xml_config import canonical_identifier, canonical_namespace, read_xml, xml_domain


@pytest.mark.parametrize(("original", "expected"), [
    ("CD8 T cell", "cd8_t_cell"),
    ("IFN-γ", "ifn_gamma"),
    ("glucoseUptake", "glucose_uptake"),
    ("EGFRExpression", "egfr_expression"),
    (" 3D tumor ", "id_3d_tumor"),
    ("café", "cafe"),
    ("---", "unnamed"),
])
def test_canonical_identifier(original, expected):
    assert canonical_identifier(original) == expected


def test_canonical_namespace_reserves_existing_identifiers():
    names = ["T cell", "t_cell", "T-cell", "t_cell_2"]
    assert list(canonical_namespace(names).values()) == ["t_cell_3", "t_cell", "t_cell_4", "t_cell_2"]
    with pytest.raises(ValueError, match="Duplicate XML declaration"):
        canonical_namespace(["T cell", "T cell"])


def test_xml_domain_preserves_planar_voxel_thickness():
    domain = dict(x_min="-100", x_max="100", y_min="-100", y_max="100",
                  z_min="-5", z_max="5", dx="200", dy="200", dz="50", use_2D="True")
    assert xml_domain(domain) == {
        "x": ["-100", "100"], "y": ["-100", "100"], "spacing": "200", "thickness": "50",
    }
    with pytest.raises(ValueError, match="spacing must match"):
        xml_domain(dict(domain, use_2D=False))
    assert xml_domain(dict(domain, use_2D=False, dz="200"))["z"] == ["-5", "5"]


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
    substrates = config["substrates"]
    assert list(substrates) == ["on", "off"]
    assert substrates["on"]["units"] == "mmHg"
    assert config["rule_files"] == [{"filename": str(tmp_path / "rules.csv")}]
    cycle = config["cells"]["tumor"]["cycle"]
    assert cycle["transitions"] == [{"start": 0, "end": 0, "rate": 0.1}]
    assert config["parameters"]["threshold"] == {"units": "mmHg", "number": 0.5}


@pytest.mark.parametrize("attributes", [
    'protocol="other"', 'version="2.0"', 'version="4.0"', 'format="json"',
])
def test_xml_rejects_unsupported_enabled_rules(attributes):
    root = ET.fromstring(f"""
        <PhysiCell_settings><cell_rules><rulesets>
          <ruleset enabled="true" {attributes}><filename>rules.csv</filename></ruleset>
        </rulesets></cell_rules></PhysiCell_settings>
    """)
    with pytest.raises(ValueError, match="Enabled XML cell rules require CBHG v3 CSV"):
        read_xml(root)


def test_xml_enabled_rule_file_requires_filename():
    root = ET.fromstring("""
        <PhysiCell_settings><cell_rules><rulesets>
          <ruleset enabled="true"/>
        </rulesets></cell_rules></PhysiCell_settings>
    """)
    with pytest.raises(ValueError, match="Enabled XML cell rules require a filename"):
        read_xml(root)


def test_xml_rule_files_keep_order_paths_and_disabled_entries():
    root = ET.fromstring("""
        <PhysiCell_settings><cell_rules><rulesets>
          <ruleset enabled="true" format="CSV"><filename>first.csv</filename></ruleset>
          <ruleset protocol="other"><folder>config</folder><filename>disabled.csv</filename></ruleset>
          <ruleset enabled="true" version="3"><folder>config</folder><filename>second.csv</filename></ruleset>
          <ruleset enabled="false"/>
        </rulesets></cell_rules></PhysiCell_settings>
    """)
    assert read_xml(root)["rule_files"] == [
        {"filename": "first.csv"},
        {"filename": "config/disabled.csv", "enabled": False},
        {"filename": "config/second.csv"},
    ]


def test_xml_run_control_precedence():
    assert read_xml(ET.fromstring("<PhysiCell_settings/>")) == {}
    assert read_xml(ET.fromstring("<PhysiCell_settings><options/></PhysiCell_settings>")) == {
        "options": {"clock_seed": True},
    }
    root = ET.fromstring("""
        <PhysiCell_settings>
          <options>
            <random_seed>15</random_seed>
            <disable_automated_spring_adhesions>false</disable_automated_spring_adhesions>
          </options>
          <initial_conditions>
            <cell_positions type="csv"><folder>data</folder><filename>cells.csv</filename></cell_positions>
          </initial_conditions>
          <user_parameters>
            <random_seed type="int">-1</random_seed>
            <number_of_cells type="int">2</number_of_cells>
            <trace_flag type="bool">false</trace_flag>
          </user_parameters>
        </PhysiCell_settings>
    """)
    converted = read_xml(root)
    assert converted["options"] == {"seed": 2**32 - 1, "automated_spring_adhesions": True}
    assert converted["initial"] == {"filename": "data/cells.csv", "enabled": False, "random_per_type": 2}
    assert converted["parameters"] == {"trace_flag": {"flag": False}}


def test_xml_default_cell_becomes_an_explicit_parent():
    root = ET.fromstring("""
        <PhysiCell_settings>
          <cell_definitions>
            <cell_definition name="tumor" ID="0"><phenotype><cycle code="5"/></phenotype></cell_definition>
            <cell_definition name="immune" ID="1"><phenotype><motility><speed>2</speed></motility></phenotype>
            </cell_definition>
          </cell_definitions>
        </PhysiCell_settings>
    """)
    config = read_xml(root)
    first, second = config["cells"].values()
    assert "parent" not in first
    assert second["parent"] == "tumor"
    assert second["motility"] == {
        "speed": "2",
        "enabled": False,
        "chemotaxis": {"enabled": False},
        "advanced_chemotaxis": {"enabled": False, "sensitivities": {}},
    }
    assert second["secretion"] == {}


def test_xml_names_and_references_are_canonical():
    root = ET.fromstring("""
        <PhysiCell_settings>
          <microenvironment_setup>
            <variable name="IFN-gamma" units="dimensionless" ID="0"/>
          </microenvironment_setup>
          <cell_definitions>
            <cell_definition name="CD8 T cell" ID="0">
              <phenotype><secretion><substrate name="IFN-gamma">
                <secretion_rate>1</secretion_rate>
              </substrate></secretion></phenotype>
              <custom_data><EGFR units="mM">1</EGFR></custom_data>
              <initial_parameter_distributions enabled="true">
                <distribution type="Log10Normal" behavior="IFN-gamma secretion"><mu>0</mu></distribution>
              </initial_parameter_distributions>
            </cell_definition>
            <cell_definition name="immune" ID="1"/>
          </cell_definitions>
        </PhysiCell_settings>
    """)
    config = read_xml(root)
    assert list(config["cells"]) == ["cd8_t_cell", "immune"]
    assert config["cells"]["immune"]["parent"] == "cd8_t_cell"
    assert config["cells"]["cd8_t_cell"]["secretion"] == {"ifn_gamma": {"rate": "1"}}
    assert config["cells"]["cd8_t_cell"]["custom_data"] == {"egfr": {"value": 1.0, "units": "mM"}}
    assert config["cells"]["cd8_t_cell"]["distributions"] == [
        {"behavior": {"secretion": "ifn_gamma"}, "type": "log10_normal", "mu": "0"},
    ]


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


def test_xml_cli_output_flag_matches_positional_output(tmp_path):
    xml = tmp_path / "settings.xml"
    xml.write_text("<PhysiCell_settings><overall><max_time>0</max_time></overall></PhysiCell_settings>")
    positional = tmp_path / "positional.yaml"
    flagged = tmp_path / "flagged.yaml"
    command = [sys.executable, "-m", "tools.models.convert_model_xml", str(xml)]
    subprocess.run([*command, str(positional)], check=True)
    subprocess.run([*command, "--output", str(flagged)], check=True)
    assert flagged.read_bytes() == positional.read_bytes()


def test_xml_cli_resolves_nested_project_paths(tmp_path):
    config = tmp_path / "base" / "config"
    config.mkdir(parents=True)
    xml = config / "PhysiCell_settings.xml"
    xml.write_text("""
        <PhysiCell_settings>
          <initial_conditions><cell_positions type="csv" enabled="true">
            <folder>config</folder><filename>cells.csv</filename>
          </cell_positions></initial_conditions>
          <cell_rules><rulesets><ruleset version="3.0" enabled="true">
            <folder>config</folder><filename>rules.csv</filename>
          </ruleset></rulesets></cell_rules>
        </PhysiCell_settings>
    """)
    script = Path(__file__).resolve().parents[3] / "tools/models/convert_model_xml.py"
    output = tmp_path / "model.yaml"
    subprocess.run(
        [sys.executable, str(script), str(xml), str(output), "--input-root", "base"],
        cwd=tmp_path,
        check=True,
    )
    model = yaml.safe_load(output.read_text())
    assert model["initial"]["filename"] == str(config / "cells.csv")
    assert model["rule_files"][0]["filename"] == str(config / "rules.csv")


def test_extended_converter_writes_canonical_csv_inputs(tmp_path):
    xml = tmp_path / "settings.xml"
    xml.write_text("""
        <PhysiCell_settings>
          <domain>
            <x_min>-100</x_min><x_max>100</x_max><y_min>-100</y_min><y_max>100</y_max>
            <z_min>-10</z_min><z_max>10</z_max><dx>20</dx><dy>20</dy><dz>20</dz><use_2D>true</use_2D>
          </domain>
          <overall><max_time>0</max_time></overall>
          <options><random_seed>17</random_seed></options>
          <save><folder>output</folder></save>
          <microenvironment_setup><variable name="IFN-gamma" units="dimensionless" ID="0"/></microenvironment_setup>
          <cell_definitions>
            <cell_definition name="CD8 T cell" ID="0">
              <custom_data><EGFR units="dimensionless">1</EGFR></custom_data>
            </cell_definition>
            <cell_definition name="tumor" ID="1"/>
          </cell_definitions>
          <cell_rules><rulesets><ruleset version="3.0" enabled="true">
            <filename>upstream.csv</filename>
          </ruleset></rulesets></cell_rules>
          <user_parameters>
            <number_of_cells type="int">1</number_of_cells>
            <min_position_cells type="double">0</min_position_cells>
            <max_position_cells type="double">30</max_position_cells>
          </user_parameters>
        </PhysiCell_settings>
    """)
    rules = tmp_path / "upstream.csv"
    rules.write_text(
        "// retain rule order\n"
        "CD8 T cell,IFN-gamma,increases,attack tumor,1,0.5,2,0\n"
        "CD8 T cell,contact with tumor,increases,custom:EGFR,2,0.5,2,0\n"
        "tumor,contact with CD8 T cell,decreases,IFN-gamma secretion,3,0.5,2,0\n"
    )
    output = tmp_path / "converted"
    prepare(xml, rules, output)
    config = yaml.safe_load((output / "model.yaml").read_text())
    assert config["rule_files"] == [{"filename": str(output / "cell_rules.csv")}]
    assert (output / "cell_rules.csv").read_text() == (
        "// retain rule order\n"
        "cd8_t_cell,ifn_gamma,increases,attack tumor,1,0.5,2,0\n"
        "cd8_t_cell,contact with tumor,increases,custom:egfr,2,0.5,2,0\n"
        "tumor,contact with cd8_t_cell,decreases,ifn_gamma secretion,3,0.5,2,0\n"
    )
    assert [row.rsplit(",", 1)[-1] for row in (output / "cells.csv").read_text().splitlines()] == [
        "type", "cd8_t_cell", "tumor",
    ]
