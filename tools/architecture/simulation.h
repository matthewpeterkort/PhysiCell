#pragma once
#include "source.h"
#include <cstdlib>

namespace audit
{
inline bool kinetic_literal(const Tokens& t, int i)
{
    if (t[i] == "=")
        ++i;
    if (t.at(i, {"BioFVM", "::"}))
        i += 2;
    if (t[i] == "real")
        ++i;
    int start = i;
    if (one(t[i], {"(", "{"}))
        i = t.end(i) + 1;
    else
        while (i < t.size() && !one(t[i], {";", ",", ")", "}", "{"}))
            ++i;
    if (!one(t[i], {";", ",", ")"}))
        return false;
    auto literal = t.join(start, i);
    if (literal.size() > 1 && one(t[start], {"(", "{"}))
        literal = literal.substr(1, literal.size() - 2);
    if (literal.ends_with('F') || literal.ends_with('f'))
        literal.pop_back();
    char* end = nullptr;
    double value = std::strtod(literal.c_str(), &end);
    return end == literal.c_str() + literal.size() && value != 0;
}
inline void simulation(Report& r, const string& path, const Tokens& t)
{
    bool file = has(path, "/device/") || path.ends_with(".cu") || path.ends_with(".cuh");
    int finish = -1;
    bool pending = false;
    for (int i = 0; i < t.size(); ++i)
    {
        auto& w = t[i];
        auto issue = [&](const string& rule, const string& reason, const string& fix)
        { r.add("src/core/" + path, t.line(i), rule, w + " " + reason, fix); };
        if (one(w, {"PC_HOST_DEVICE", "KOKKOS_FUNCTION", "KOKKOS_INLINE_FUNCTION", "KOKKOS_FORCEINLINE_FUNCTION",
                    "KOKKOS_CLASS_LAMBDA", "KOKKOS_LAMBDA"}))
            pending = true;
        if (w == "{" && pending)
            finish = std::max(finish, t.end(i));
        if (w == "{" || w == ";")
            pending = false;
        bool standard = t.at(i - 2, {"std", "::"});
        if (file || finish >= i)
        {
            if ((standard && one(w, {"cout", "cerr", "clog", "cin", "filesystem", "ifstream", "ofstream", "fstream",
                                     "print", "println"})) ||
                (t[i + 1] == "(" && one(w, {"printf", "fprintf", "fopen", "fread", "fwrite", "puts", "perror"})))
                issue("PC502", "performs device I/O", "Return status to the host.");
        }
        if ((file || pending || finish >= i) && path != "simulation/population/output/capture/snapshot.cpp" &&
            one(t[i - 1], {"unsigned", "signed", "int", "int32_t", "uint32_t"}) &&
            one(w, {"slot", "daughter_slot", "parent_slot", "cell_slot_index"}))
            issue("PC503", "truncates wide slots", "Use BioFVM::cell_slot.");
        if (finish >= i && t[i + 1] == "(" && (standard || w.ends_with('f')) &&
            one(w.ends_with('f') ? w.substr(0, w.size() - 1) : w,
                {"sqrt", "pow", "exp", "expm1", "log", "log1p", "sin", "cos", "tan", "fabs", "fmin", "fmax"}))
            issue("PC503", "is not portable device math", "Use the Kokkos math overload with real arguments.");
        if ((w.ends_with("_per_min") || w.ends_with("_per_mM_min") || w.ends_with("_km_mM")) &&
            one(t[i + 1], {"=", "{"}) && kinetic_literal(t, i + 1))
            issue("PC003", "has a hard-coded nonzero default", "Set the value in the experiment config.");
    }
}
} // namespace audit
