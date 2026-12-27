"""Conversion must preserve rule order, units and strings with YAML meanings."""

import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml

from tools.models.convert_model_xml import dump_model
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
    assert config["rules"] == [{"version": 3.0, "enabled": True, "filename": str(tmp_path / "rules.csv")}]
    cycle = config["cells"]["tumor"]["cycle"]
    assert cycle["transitions"] == [{"start": 0, "end": 0, "rate": 0.1}]
    assert config["parameters"]["threshold"] == {"units": "mmHg", "number": 0.5}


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


def test_xml_names_are_canonical_and_external_names_are_preserved():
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
    assert config["native_names"] == {
        "cells": {"cd8_t_cell": "CD8 T cell"},
        "substrates": {"ifn_gamma": "IFN-gamma"},
        "custom_data": {"egfr": "EGFR"},
    }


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
