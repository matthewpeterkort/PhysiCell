#include "simulation/mechanics/motion/temporal.h"
#include "simulation/mechanics/motion/directions.h"
// Host-only analytic checks for the temporal chemotaxis primitives.
// Build: g++ -std=c++20 -DPHYSICELL_FP32=1 -Isrc/core -o /tmp/temporal_primitives_test tools/dev/temporal_primitives_test.cpp
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace BioFVM;

static int failures = 0;
static void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

int main() {
    const double tol = 2e-6; // fp32
    // Occupancy fraction f(C) = C/(K+C)
    check(near(temporal_chemotaxis_fraction(1.0, 1.0), 0.5, tol), "fraction(1,1)=0.5");
    check(near(temporal_chemotaxis_fraction(3.0, 1.0), 0.75, tol), "fraction(3,1)=0.75");
    check(temporal_chemotaxis_fraction(-5.0, 1.0) == 0.0, "fraction clamps negative C to 0");
    check(near(temporal_chemotaxis_fraction(0.0, 1.0), 0.0, tol), "fraction(0)=0");
    // Signal = f(C) - p
    check(near(temporal_chemotaxis_signal(1.0, 1.0, 0.25), 0.25, tol), "signal = f(C)-p");
    // Adaptation: exponential approach p(t) = f + (p0 - f) exp(-dt/tau)
    check(near(temporal_chemotaxis_step(0.25, 0.75, 0.5, 0.25), 0.75 + (0.25 - 0.75) * std::exp(-0.5), tol),
          "adaptation step matches exponential");
    check(near(temporal_chemotaxis_step(0.25, 0.75, 0.5, 1e6), 0.75, 1e-6), "adaptation converges to fixed point");
    check(temporal_chemotaxis_step(0.25, 0.75, 0.5, 0.0) == 0.25, "adaptation step dt=0 is identity");
    // Tumble probability: p = 1 - exp(-(1/tau)*exp(-alpha*s)*dt)
    {
        const double rate = (1.0 / 2.0) * std::exp(-2.0 * 0.25); // tau=2, alpha=2, s=0.25
        const double expected = 1.0 - std::exp(-rate * 0.5);
        check(near(temporal_chemotaxis_probability(0.25, 2.0, 2.0, 0.5), expected, tol),
              "probability matches rate formula");
    }
    check(temporal_chemotaxis_probability(0.25, 2.0, 2.0, 0.0) == 0.0, "probability dt=0 is 0");
    // Increasing attractant (positive signal) must suppress tumbling; decreasing must enhance it.
    check(temporal_chemotaxis_probability(0.5, 2.0, 2.0, 0.1) < temporal_chemotaxis_probability(0.0, 2.0, 2.0, 0.1),
          "positive signal suppresses tumble");
    check(temporal_chemotaxis_probability(-0.5, 2.0, 2.0, 0.1) > temporal_chemotaxis_probability(0.0, 2.0, 2.0, 0.1),
          "negative signal enhances tumble");
    // At s=0, rate = 1/tau exactly (the baseline tumble rate).
    check(near(temporal_chemotaxis_probability(0.0, 2.0, 2.0, 0.5), 1.0 - std::exp(-0.25), tol),
          "probability at s=0 is 1-exp(-dt/tau)");
    // VMF cos(theta) inversion: endpoints, kappa->0 limit, monotonicity,
    // and the mean cos(theta) = coth(kappa) - 1/kappa (midpoint rule).
    check(near(vmf_cos_theta(0.0, 1.25), -1.0, 1e-5), "vmf_cos_theta(0)= -1");
    check(near(vmf_cos_theta(1.0, 1.25), 1.0, 1e-5), "vmf_cos_theta(1)= 1");
    check(near(vmf_cos_theta(0.3, 0.0), -0.4, 1e-6), "vmf kappa=0 is 2u-1");
    {
        double prev = -2.0;
        bool monotone = true;
        for (int i = 0; i <= 20; ++i) {
            const double v = vmf_cos_theta(i / 20.0, 1.25);
            if (v < prev - 1e-12) monotone = false;
            prev = v;
        }
        check(monotone, "vmf_cos_theta monotone in u");
    }
    {
        const int n = 20000;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += vmf_cos_theta((i + 0.5) / n, 1.25);
        const double expected = 1.0 / std::tanh(1.25) - 1.0 / 1.25; // coth(k) - 1/k
        check(near(sum / n, expected, 1e-4), "vmf mean cos(theta) = coth(k) - 1/k");
    }
    // turn_direction: unit output, dot with heading equals vmf_cos_theta.
    {
        real heading[3] = {0.0, 0.0, 1.0};
        real out[3];
        turn_direction(heading, 0.75, 0.3, 1.25, out);
        double norm = 0.0;
        for (int a = 0; a < 3; ++a) norm += double(out[a]) * out[a];
        check(near(std::sqrt(norm), 1.0, 1e-5), "turn_direction unit output");
        check(near(double(out[2]), vmf_cos_theta(0.75, 1.25), 1e-5), "turn_direction dot = vmf cos theta");
    }
    std::printf(failures ? "%d FAILURES\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}
