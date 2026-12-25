"""Guard packed chemistry, metabolic release and allocation write sites."""

import re
import sys
from pathlib import Path

if __package__:
    from .cpp_lint import SUFFIXES, code
else:
    from cpp_lint import SUFFIXES, code

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r"\w+|->|::|==|!=|<=|>=|\S")
MUTATE = set(
    "push_back pop_back emplace_back insert insert_or_assign try_emplace emplace resize assign clear erase swap append_range".split()
)
FIX = {
    "PC101": "Emit packed reactions with Reaction_Builder::emit in intracellular/setup/reaction_builder.h.",
    "PC102": "Use Reaction_Builder::emit and builder.identities in intracellular/setup/reaction_builder.h; finalize flux_names in pack_network.cpp.",
    "PC103": "Use metabolic_producers() and Metabolic_Producer::exchange in cell/metabolism/setup/producers.h; pack yields in pack_metabolism.",
    "PC201": "Resolve policy in chemistry_setup::resolve_allocation in intracellular/setup/allocation.h.",
    "PC202": "Build reaction_batch with profile.allocation in intracellular/population/commit.h::react and call synthesis_step::allocate before products. Keep dispatch in intracellular/device/allocation.h.",
}


def pairs(tokens):
    """Index balanced spans, including nested initializer lists and calls."""
    opening = {")": "(", "]": "[", "}": "{"}
    stacks = {k: [] for k in opening.values()}
    result = {}
    for i, token in enumerate(tokens):
        if token in stacks:
            stacks[token].append(i)
        elif token in opening:
            stack = stacks[opening[token]]
            if stack:
                start = stack.pop()
                result[start] = i
                result[i] = start
    return result


def declared(text, kind):
    return set(re.findall(rf"\b{kind} (?:const )?(?:[&*] )*(\w+)", text))


def mutation(t, spans, i):
    j = i + 1
    if t[j] == "[":
        j = spans.get(j, j) + 1
    return t[j] == "=" or (t[j] in (".", "->") and t[j + 1] in MUTATE and t[j + 2] == "(")


def violations(path, source):
    name = Path(path).as_posix().split("simulation/")[-1]
    setup = name.startswith("intracellular/setup/")
    matches = list(TOKEN.finditer(code(source)))
    t = [m[0] for m in matches]
    spans = pairs(t)
    text = " ".join(t)
    setup = setup or "chemistry_program" in t or "Reaction_Builder" in t
    programs = declared(text, "chemistry_program") | {"program", "packed"}
    builders = declared(text, "Reaction_Builder") | {"builder"}
    reactions = declared(text, "chemical_reaction") | {"reaction"}
    producers = declared(text, "Metabolic_Producers") | {"producers"}
    requests = declared(text, r"Requests(?: < \w+ >)?") | {"requests"}
    requests.update(re.findall(r"(\w+) = \w+ (?:\.|->) requests \( \)", text))
    releases = declared(text, "product_release")
    releases.update(re.findall(r"(\w+) = \w+ (?:\.|->) yields \. emplace_back \( \)", text))

    # Padding gives fixed-width lookahead and lookbehind at file boundaries.
    t += [""] * 8
    scopes = []
    allocated = set()

    def owner(file, function):
        return name == file and function in scopes

    def issue(rule, reason):
        line = source.count("\n", 0, matches[i].start()) + 1
        return f"{path}:{line}: {rule} {reason}\nFix: {FIX[rule]}"

    for i, match in enumerate(matches):
        word = match[0]
        if word == "{":
            j = i - 1
            while t[j] in ("const", "noexcept", "override"):
                j -= 1
            function = t[spans[j] - 1] if t[j] == ")" and j in spans else ""
            scopes.append(function)
            if function == "react":
                allocated.clear()
            continue
        if word == "}":
            if scopes:
                scopes.pop()
            continue

        member = t[i - 1] in (".", "->")
        receiver = t[i - 2] if member else ""
        following = t[i + 1]
        emitting = owner("intracellular/setup/reaction_builder.h", "emit")
        if setup and not emitting:
            if word in ("terms", "reactions") and receiver in programs and mutation(t, spans, i):
                auxiliary = (
                    word == "terms"
                    and t[i + 2] == "push_back"
                    and name == "intracellular/setup/replication/forks.cpp"
                    and {"pack_response", "pack_nucleotides"}.intersection(scopes)
                )
                if not auxiliary:
                    yield issue("PC101", f"direct mutation of {receiver}.{word}")
            if word in ("first", "products", "end") and following == "=" and member:
                start = spans.get(i - 2)
                if receiver in reactions or (receiver == "]" and start and t[start - 1] == "reactions"):
                    yield issue("PC101", f"manual packed reaction offset {word}")
            if word in ("names", "identities") and receiver in builders and mutation(t, spans, i):
                yield issue("PC102", f"independent mutation of {receiver}.{word}")
            if (
                word == "flux_names"
                and member
                and mutation(t, spans, i)
                and not owner("intracellular/setup/pack_network.cpp", "pack_intracellular_chemistry")
            ):
                yield issue("PC102", "direct mutation of program.flux_names")
            if word == "reactions" and following == "[":
                index = t[i + 2 : spans.get(i + 1, i + 2)]
                if "reaction_first" in index and "-" in index and "begin" in index:
                    yield issue("PC102", "packed index inferred from authored reaction order")
            if word == "add_flux_name" and following == "(":
                args = t[i + 2 : spans.get(i + 1, i + 2)]
                if "reaction" in args and "name" in args:
                    yield issue("PC102", "readout constructed from authored reaction.name")
            if word == "append_generated_reaction" or (
                word == "reaction_names" and mutation(t, spans, i) and following != "="
            ):
                yield issue("PC102", f"independent reaction name list {word}")

        producer_file = "cell/metabolism/setup/producers.h"
        if not owner(producer_file, "exchange"):
            if word == "product_release" and t[i - 1] != "struct":
                j = i + 2 if following.isidentifier() else i + 1
                if t[j] == "{" and t[j + 1] != "}":
                    yield issue("PC103", "raw product_release construction")
            if word in releases and t[i + 1 : i + 3] == ["=", "{"] and t[i + 3] != "}":
                yield issue("PC103", f"raw product_release assignment to {word}")
        if name != producer_file:
            if word == "Metabolic_Producer" and t[i - 1] != "struct":
                j = i + 2 if following.isidentifier() else i + 1
                if t[j] == "=":
                    j += 1
                if t[j] in ("{", ";"):
                    yield issue("PC103", "raw Metabolic_Producer construction")
            if (
                word in producers
                and (t[i + 2] in {"insert", "emplace", "try_emplace", "insert_or_assign"} or following == "[")
                and mutation(t, spans, i)
            ):
                yield issue("PC103", f"independent producer map mutation {word}")
            if (
                word == "yields"
                and member
                and mutation(t, spans, i)
                and not owner("cell/metabolism/setup/pack.cpp", "pack_metabolism")
            ):
                yield issue("PC103", "direct mutation of metabolic_program.yields")
            if owner("cell/input/rules/load.cpp", "parse_csv_rule_v3") and word == "metabolic_release":
                for field in t[i + 1 :]:
                    if field == ";":
                        break
                    if field in ("glycolysis", "conversions", "oxidation"):
                        yield issue("PC103", f"release availability inferred from {field}")
                        break

        if (
            word in ("allocation", "redistribute")
            and member
            and following == "="
            and not owner("intracellular/setup/allocation.h", "resolve_allocation")
        ):
            yield issue("PC201", f"feature writes {word}")
        if (
            word == "AllocationPolicy"
            and following.isidentifier()
            and t[i + 2] == "("
            and not name.startswith("primitives/")
        ):
            yield issue("PC201", f"feature policy selector {following}()")

        if word == "AllocationPolicy" and t[i - 1] == "->" and t[i - 2] == ")":
            yield issue("PC201", "feature returns AllocationPolicy")
        if (
            word in ("legacy", "share")
            and following in ("(", "<")
            and not owner("intracellular/device/allocation.h", "allocate")
        ):
            if (
                member
                and (receiver in requests or t[i - 4 : i - 1] == ["requests", "(", ")"])
                or t[i - 2 : i] == ["Requests", "::"]
                or (t[i - 5 : i - 3] == ["Requests", "<"] and t[i - 2 : i] == [">", "::"])
            ):
                yield issue("PC202", f"direct Requests::{word} dispatch")
        if word == "reaction_batch" and t[i - 1] != "struct":
            j = i + 2 if following.isidentifier() else i + 1
            if t[j] == "=":
                j += 1
            if t[j] in ("{", "(", ";"):
                args = t[j + 1 : spans.get(j, j)]
                if args and args[-1] == ",":
                    args.pop()
                if not owner("intracellular/population/commit.h", "react") or args[-3:] != [
                    "profile",
                    ".",
                    "allocation",
                ]:
                    yield issue("PC202", "reaction_batch construction bypasses resolved profile policy")
        if owner("intracellular/population/commit.h", "react") and member:
            if word == "allocate" and following == "(":
                allocated.add(receiver)
            if word == "policy" and following == "(":
                yield issue("PC202", "feature policy dispatch in react")
            if word == "products" and following == "(" and receiver not in allocated:
                yield issue("PC202", "products computed before allocation")


def main():
    issues = []
    for path in sorted((ROOT / "src/core/simulation").rglob("*")):
        if path.suffix in SUFFIXES:
            issues.extend(violations(path.relative_to(ROOT), path.read_text()))
    if issues:
        sys.exit("\n".join(issues))


if __name__ == "__main__":
    main()
