from pathlib import Path

import pytest

from scripts.check_simulation import model_records, violations


def check(source):
    return list(violations(Path("example.h"), source, {"Outer": {"rate"}, "Inner": {"time"}}))


def test_native_reads_use_the_checked_record():
    source = """
    node.check_keys(physicell_api::Outer::Traits::field_names, "outer");
    node.require("rate");
    other.get("time");
    {
        node.check_keys(physicell_api::Inner::Traits::field_names, "inner");
        node.get("time");
        node.require("rate");
    }
    node.get(
        "time");
    """
    assert check(source) == ["example.h:8: rate is not a field of Inner", "example.h:10: time is not a field of Outer"]


def test_reader_matches_generated_fields():
    source = """node.check_keys(physicell_api::LiveExtrusion::Traits::field_names, "extrusion");
    node.require("initiation_per_min");
    node.get("initiation_per_mim");
    item.check_keys(physicell_api::Missing::Traits::field_names, "item");
    """
    assert list(violations(Path("input.cpp"), source, dict(model_records()))) == [
        "input.cpp:3: initiation_per_mim is not a field of LiveExtrusion",
        "input.cpp:4: unknown physicell_api::Missing",
    ]


@pytest.mark.parametrize("source", [
    "real decay_per_min{.25f};",
    "p.decay_per_min = BioFVM::real(1e-3);",
    "const double binding_per_mM_min = 1;",
    "real substrate_km_mM = real{2.0};",
    "p.off_per_min = -0.02;",
])
def test_kinetic_literal(source):
    issue, = check(source)
    assert "experiment config" in issue


def test_zero_and_computed_kinetics():
    assert not check("""
        real decay_per_min{}, growth_per_min{0.0f};
        double association_per_mM_min = -0e-4;
        p.oxygen_km_mM = real(0);
        p.speed_per_min = 60 * speed;
        p.rate_per_min = real{0.5} * rate;
        p.rate_per_min = real(config.rate_per_min);
        constexpr real pi = 3.14159;
    """)


@pytest.mark.parametrize("annotation", ["PC_HOST_DEVICE", "KOKKOS_FUNCTION", "KOKKOS_INLINE_FUNCTION", "KOKKOS_LAMBDA"])
def test_device_math(annotation):
    source = f"""{annotation} (real x) {{
        if (x > 0) {{ return std::sqrt(x); }}
        return expf(x);
    }}
    double host(double x) {{ return std::sqrt(x); }}
    """
    first, second = check(source)
    assert "example.h:2" in first and "std::sqrt" in first
    assert "example.h:3" in second and "expf" in second


def test_host_math_and_portable_device_calls():
    assert not check("""
        PC_HOST_DEVICE real declared(real x);
        double host(double x) { return std::pow(x, 2); }
        KOKKOS_LAMBDA(real x) {
            const double total = 0.5;
            return std::isfinite(x) ? Kokkos::sqrt(x) : ::exp(x);
        }
    """)


def test_ignore_comments_and_literals():
    assert not check(r'''
        node.check_keys(physicell_api::Outer::Traits::field_names, "outer");
        // node.get("typo");
        PC_HOST_DEVICE void f() {
            /* } std::sqrt(x); */
            const char brace = '}';
            log("escaped \" std::pow(x, 2)");
            log(R"msg(" } rate_per_min = 1; expf(x);)msg");
        }
    ''')
