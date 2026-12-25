from pathlib import Path

import pytest

from scripts.check_simulation import violations


def check(source):
    return list(violations(Path("example.h"), source))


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
        // double decay_per_min = 2;
        PC_HOST_DEVICE void f() {
            /* } std::sqrt(x); */
            const char brace = '}';
            log("escaped \" std::pow(x, 2)");
            log(R"msg(" } rate_per_min = 1; expf(x);)msg");
        }
    ''')


@pytest.mark.parametrize("expr", ["std::cout << x", "std :: cerr << x", 'printf("value")'])
def test_raw_device_output(expr):
    for path, source in [
        (Path("kernel.cpp"), f"KOKKOS_LAMBDA(int i) {{ {expr}; }}"),
        (Path("device/step.inl"), expr),
        (Path("helper.cuh"), expr),
    ]:
        issue, = violations(path, "\n" + source)
        assert f"{path}:2: PC502" in issue and "\nFix: " in issue
    assert not check(f"void host() {{ {expr}; }}")
    assert not check(f'KOKKOS_FUNCTION void f() {{ /* {expr} */ R"({expr})"; }}')


@pytest.mark.parametrize(("expr", "rule"), [
    ("std::ofstream file", "PC502"),
    ('fopen("report", "w")', "PC502"),
    ("std::filesystem::exists(file)", "PC502"),
    ("return sqrtf(rate)", "PC503"),
    ("unsigned int slot = i", "PC503"),
    ("std::uint32_t daughter_slot = i", "PC503"),
    ("real activation_per_min = 1", "PC003"),
])
def test_new_system_device_rules(expr, rule):
    path = Path("simulation/immune/response.h")
    issue, = violations(path, f"KOKKOS_FUNCTION void run(cell_slot i) {{\n{expr}; }}")
    assert f"{path}:2: {rule} " in issue and "\nFix: " in issue
    assert not list(violations(path, "KOKKOS_FUNCTION real run(cell_slot slot) { return Kokkos::sqrt(x[slot]); }"))
