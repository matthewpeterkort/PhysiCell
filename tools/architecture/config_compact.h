#pragma once
#include "config_lattice.h"
#include "config_schema.h"

namespace audit
{
class CompactConfig
{
    struct CellContext
    {
        const ConfigNode* profile = nullptr;
        std::optional<std::size_t> parent;
        bool resolved = true;
    };

    Report& report;
    const string& path;
    const Schema& schema;
    const ConfigNode& model;
    const ConfigNode& cells;
    const ConfigNode& substrates;
    std::vector<CellContext> contexts;

    void issue(int line, const string& code, const string& reason, const string& fix)
    {
        report.add(path, line, code, reason, fix);
    }

    const ConfigNode* trait(std::size_t index, std::string_view key) const
    {
        if (const auto* own = cells.children[index].get(key))
            return own;
        return contexts[index].profile ? contexts[index].profile->get(key) : nullptr;
    }

    static const ConfigNode* child(const ConfigNode* record, std::string_view key)
    {
        if (!record || record->kind == ConfigNode::unknown)
            return record;
        return record->get(key);
    }

    struct Relationship
    {
        string trait, property, nested;
        double baseline;
        bool substrate_targets = false;
    };

    const ConfigNode* relationship(std::size_t index, const Relationship& family) const
    {
        auto* row = trait(index, family.trait);
        if (!family.property.empty())
            row = child(row, family.property);
        if (!family.nested.empty())
            row = child(row, family.nested);
        return row;
    }

    using Values = std::vector<std::optional<double>>;
    Values incoming(std::size_t index, const std::vector<Values>& states, std::size_t size, double baseline)
    {
        const auto& cell = contexts[index];
        if (!cell.resolved)
            return Values(size);
        return cell.parent ? states[*cell.parent] : Values(size, baseline);
    }

    static bool empty_collection(const ConfigNode& node)
    {
        return (node.kind == ConfigNode::mapping || node.kind == ConfigNode::sequence) && node.children.empty();
    }

    static bool full_map(const ConfigNode& row, const ConfigNode& targets)
    {
        return targets.known_mapping() && !targets.keys.empty() && row.known_mapping() && row.keys.size() == targets.keys.size() &&
               std::ranges::all_of(targets.keys, [&](const auto& name) { return row.get(name); });
    }

    void sparse(const Relationship& family)
    {
        const auto& targets = family.substrate_targets ? substrates : cells;
        if (!targets.known_mapping() || targets.keys.empty())
            return;
        struct Evidence
        {
            const ConfigNode* row;
            string field;
            Names redundant;
        };
        std::vector<Evidence> authored;
        std::vector<Values> states;
        for (std::size_t index = 0; index < cells.children.size(); ++index)
        {
            auto values = incoming(index, states, targets.keys.size(), family.baseline);
            if (const auto* row = relationship(index, family))
            {
                if (empty_collection(*row))
                    std::ranges::fill(values, family.baseline);
                else if (!row->known_mapping())
                    std::ranges::fill(values, std::nullopt);
                else
                {
                    Names redundant;
                    for (std::size_t target = 0; target < targets.keys.size(); ++target)
                        if (const auto* entry = row->get(targets.keys[target]))
                        {
                            const auto value = entry->numeric();
                            if (value && value == values[target])
                                redundant.insert(targets.keys[target]);
                            values[target] = value;
                        }
                    const auto prior = std::ranges::find(authored, row, &Evidence::row);
                    if (prior == authored.end())
                        authored.push_back({row, "cells." + cells.keys[index] + "." + family.trait +
                                            (family.property.empty() ? "" : "." + family.property) +
                                            (family.nested.empty() ? "" : "." + family.nested), std::move(redundant)});
                    else
                        std::erase_if(prior->redundant, [&](const auto& name) { return !redundant.contains(name); });
                }
            }
            states.push_back(std::move(values));
        }
        const auto size = targets.keys.size();
        const auto all_redundant = [&](const Evidence& row) { return row.redundant.size() == size && full_map(*row.row, targets); };
        const auto repeated = size >= 2 && std::ranges::count_if(authored, all_redundant) >= 2;
        for (const auto& evidence : authored)
        {
            const auto& [row, field, redundant] = evidence;
            const auto entries = row->keys.size();
            const auto unchanged = redundant.size();
            if ((size >= 3 && entries * 4 >= size * 3 && unchanged >= 3 && unchanged * 5 >= entries * 3) ||
                (repeated && all_redundant(evidence)))
                issue(row->line, "PC712", field + " repeats " + std::to_string(unchanged) + " unchanged values out of " +
                      std::to_string(entries) + ".", "Keep only changed targets, including zeros that clear inherited values.");
            else if (family.property == "affinities")
                for (const auto& name : redundant)
                    issue(row->at(name).line, "PC712", field + "." + name + " repeats its incoming affinity.",
                          "Omit the entry to keep the incoming value.");
        }
    }

    void cell_defaults()
    {
        const auto omit_defaults = [&](const ConfigNode& row, const string& prefix,
                                       std::initializer_list<std::pair<std::string_view, double>> defaults) {
            for (const auto& [field, baseline] : defaults)
                if (const auto& value = row.at(field); value.numeric() == baseline)
                    issue(value.line, "PC713", prefix + "." + string(field) + " repeats its cell default.",
                          "Omit the field to use the engine default.");
        };
        for (std::size_t i = 0; i < cells.children.size(); ++i)
        {
            const auto& context = contexts[i];
            if (!context.resolved || context.parent || context.profile)
                continue;
            const auto& cell = cells.children[i];
            const auto prefix = "cells." + cells.keys[i];
            // Root cells start from Mechanics and Secretion's built-in values.
            omit_defaults(cell.at("mechanics"), prefix + ".mechanics",
                          {{"attachment_rate", 0}, {"detachment_rate", 0}, {"attachment_elastic_constant", 0.01},
                           {"cell_cell_adhesion_strength", 0.4}, {"cell_cell_repulsion_strength", 10},
                           {"cell_bm_adhesion_strength", 4}, {"cell_bm_repulsion_strength", 100},
                           {"relative_maximum_adhesion_distance", 1.25}, {"maximum_number_of_attachments", 12}});
            const auto& secretion = cell.at("secretion");
            if (secretion.known_mapping())
                for (std::size_t s = 0; s < secretion.keys.size(); ++s)
                    omit_defaults(secretion.children[s], prefix + ".secretion." + secretion.keys[s],
                                  {{"rate", 0}, {"uptake", 0}, {"target", 0}, {"export_rate", 0}});
        }
    }

    void secretion_targets()
    {
        if (!substrates.known_mapping())
            return;
        std::vector<Values> states;
        std::map<const ConfigNode*, bool> redundant;
        for (std::size_t index = 0; index < cells.children.size(); ++index)
        {
            auto values = incoming(index, states, substrates.keys.size(), 0);
            const auto& context = contexts[index];
            if (const auto* secretion = trait(index, "secretion"))
            {
                if (empty_collection(*secretion))
                    std::ranges::fill(values, 0);
                else if (!secretion->known_mapping())
                    std::ranges::fill(values, std::nullopt);
                else
                    for (std::size_t target = 0; target < substrates.keys.size(); ++target)
                        if (const auto* row = secretion->get(substrates.keys[target]))
                        {
                            const auto* concentration = child(row, "target");
                            if (row->known_mapping() && row->keys.size() == 1 && concentration)
                            {
                                // Deleting the last local entry can expose a different profile block.
                                const bool exposes_profile = secretion->keys.size() == 1 && context.profile &&
                                    context.profile->get("secretion") && cells.children[index].get("secretion");
                                const auto value = concentration->numeric();
                                const bool unchanged = !exposes_profile && value && value == values[target] &&
                                    (context.parent || context.profile);
                                const auto [found, inserted] = redundant.try_emplace(row, unchanged);
                                if (!inserted)
                                    found->second &= unchanged;
                            }
                            if (concentration)
                                values[target] = concentration->numeric();
                        }
            }
            states.push_back(std::move(values));
        }
        for (const auto& [row, unchanged] : redundant)
            if (unchanged)
                issue(row->line, "PC713", "A target-only secretion entry repeats its incoming saturation concentration.",
                      "Omit the entry. If it stands alone, omit the entire secretion block to preserve inherited coefficients.");
    }

    void inactive()
    {
        struct State
        {
            std::optional<bool> division, weighted, single;
            Values sensitivities;
            bool equilibrium = false;
        };
        const auto count = substrates.keys.size();
        std::vector<State> states;
        std::set<const ConfigNode*> redundant_equilibria;
        std::set<const ConfigNode*> meaningful_inactive;
        std::map<const ConfigNode*, string> redundant_inactive;
        for (std::size_t i = 0; i < cells.children.size(); ++i)
        {
            const auto& context = contexts[i];
            auto state = !context.resolved ? State{{}, {}, {}, Values(count), true} :
                context.parent ? states[*context.parent] : State{false, false, false, Values(count, 0), false};
            const auto* division = child(trait(i, "cycle"), "asymmetric_division");
            if (division && division->kind == ConfigNode::unknown)
                state.division.reset();
            else if (division)
            {
                const auto& probabilities = division->at("probabilities");
                if (division->at("enabled").flag() == false && state.division == false &&
                    (!division->get("probabilities") || (probabilities.known_mapping() && !probabilities.children.empty() &&
                     std::ranges::all_of(probabilities.children, [](const auto& item) { return item.numeric().has_value(); }))))
                    redundant_inactive.try_emplace(division, "A disabled asymmetric division block leaves the incoming division state unchanged.");
                else
                    meaningful_inactive.insert(division);
                if (const auto* enabled = division->get("enabled"))
                    state.division = enabled->flag();
            }
            const auto* motility = trait(i, "motility");
            if (const auto* simple = child(motility, "chemotaxis"))
            {
                if (simple->kind == ConfigNode::unknown ||
                    (simple->get("enabled") && !simple->at("enabled").flag()))
                {
                    state.weighted.reset();
                    state.single.reset();
                }
                else if (!simple->get("enabled") || simple->at("enabled").flag() == true)
                {
                    state.weighted = false;
                    state.single = true;
                }
                else
                {
                    if (state.single == false && !simple->get("substrate") && !simple->get("direction"))
                        redundant_inactive.try_emplace(simple, "A disabled simple chemotaxis block leaves the incoming bias unchanged.");
                    else
                        meaningful_inactive.insert(simple);
                    state.single = false;
                }
            }
            const auto* advanced = child(motility, "advanced_chemotaxis");
            if (advanced && advanced->kind == ConfigNode::unknown)
            {
                state.weighted.reset();
                state.single.reset();
                std::ranges::fill(state.sensitivities, std::nullopt);
            }
            else if (advanced)
            {
                const auto& weights = advanced->at("sensitivities");
                if (advanced->at("enabled").flag() == false && state.weighted == false &&
                    (!advanced->get("sensitivities") ||
                     ((weights.known_mapping() || empty_collection(weights)) &&
                      std::ranges::all_of(weights.children, [](const auto& item) { return item.numeric() == 0; }) &&
                      std::ranges::all_of(state.sensitivities, [](auto weight) { return weight == 0; }))))
                    redundant_inactive.try_emplace(advanced, "A disabled advanced chemotaxis block leaves the incoming bias and sensitivities unchanged.");
                else
                    meaningful_inactive.insert(advanced);
                state.weighted = advanced->get("enabled") ? advanced->at("enabled").flag() : std::optional<bool>(true);
                if (state.weighted == true)
                    state.single = false;
                else if (!state.weighted)
                    state.single.reset();
                if (advanced->get("sensitivities"))
                {
                    if (empty_collection(weights))
                        std::ranges::fill(state.sensitivities, 0);
                    else if (!weights.known_mapping())
                        std::ranges::fill(state.sensitivities, std::nullopt);
                    else
                        for (std::size_t target = 0; target < count; ++target)
                            if (const auto* value = weights.get(substrates.keys[target]))
                                state.sensitivities[target] = value->numeric();
                }
            }
            if (const auto* mechanics = trait(i, "mechanics"))
            {
                const auto* relative = mechanics->get("relative_equilibrium");
                const auto* absolute = mechanics->get("absolute_equilibrium");
                if (relative && absolute && relative->at("enabled").flag() == false && absolute->at("enabled").flag() == false)
                {
                    if (!state.equilibrium)
                        redundant_equilibria.insert(mechanics);
                    else
                        meaningful_inactive.insert(mechanics);
                }
                state.equilibrium |= mechanics->kind == ConfigNode::unknown ||
                    (relative && relative->at("enabled").flag() != false) ||
                    (absolute && absolute->at("enabled").flag() != false);
            }
            states.push_back(std::move(state));
        }
        for (const auto* node : meaningful_inactive)
        {
            redundant_inactive.erase(node);
            redundant_equilibria.erase(node);
        }
        for (const auto& [node, reason] : redundant_inactive)
            issue(node->line, "PC713", reason, "Omit the unused map and the redundant disabled block.");
        if (redundant_equilibria.size() >= 2)
            for (const auto* mechanics : redundant_equilibria)
                issue(mechanics->line, "PC713", "Cells repeat disabled relative and absolute equilibrium settings.",
                      "Omit equilibrium records that never set the equilibrium distance.");
    }

    void boundaries()
    {
        for (const auto& substrate : substrates.children)
        {
            const auto& boundary = substrate.at("boundary");
            const auto& faces = substrate.at("faces");
            if ((substrate.get("faces") && !faces.known_mapping()) ||
                (substrate.get("boundary") && !boundary.known_mapping()))
                continue;
            const auto enabled_at = [](const ConfigNode& record) {
                return record.get("enabled") ? record.at("enabled").flag() : std::optional<bool>(false);
            };
            const auto enabled = enabled_at(boundary);
            const auto value = boundary.get("value") ? boundary.at("value").numeric() : std::optional<double>(0);
            if (!enabled || !value)
                continue;
            if (!*enabled)
            {
                for (const auto& face : faces.children)
                    if (face.known_mapping() && enabled_at(face) == false)
                        issue(face.line, "PC713", "A face override repeats the disabled general boundary.",
                              "Omit the face override.");
                if (substrate.get("boundary") && (*value == 0 ||
                    std::ranges::all_of(faces.children, [&](const auto& face) {
                        return face.known_mapping() && (face.get("value") || enabled_at(face) == false);
                    })))
                    issue(boundary.line, "PC713", "The disabled general boundary supplies no active face settings.",
                          "Omit the boundary block.");
                continue;
            }
            const auto repeated = std::ranges::count_if(faces.children, [&](const auto& face) {
                return face.known_mapping() && enabled_at(face) == enabled &&
                    (face.get("value") ? face.at("value").numeric() : value) == value;
            });
            if (repeated >= 3)
                issue(faces.line, "PC713", std::to_string(repeated) + " face overrides duplicate the general boundary.",
                      "Keep the general boundary and only the face-specific differences.");
        }
    }

    std::optional<string> bundled_csv(const ConfigNode& filename) const
    {
        if (filename.str().empty())
            return {};
        const auto folder = fs::weakly_canonical(fs::path(path).parent_path());
        const auto input = fs::weakly_canonical(folder / filename.value);
        const auto relative = input.lexically_relative(folder);
        if (relative.empty() || *relative.begin() == ".." || !fs::is_regular_file(input))
            return {};
        return read(input);
    }

    void sequential_ids()
    {
        if (cells.keys.size() < 3 || (model.get("initial") && !model.at("initial").known_mapping()) ||
            (model.get("insertions") && model.at("insertions").kind != ConfigNode::sequence))
            return;
        for (std::size_t i = 0; i < cells.keys.size(); ++i)
            if (cells.children[i].at("id").numeric() != static_cast<double>(i))
                return;
        const auto named = [](const string& csv) {
            auto header = csv.substr(0, csv.find_first_of("\r\n"));
            const auto fields = split_csv(header);
            return fields.size() >= 4 && fields[0] == "x" && fields[1] == "y" && fields[2] == "z" && fields[3] == "type";
        };
        const auto uses_numeric = [&](const ConfigNode& population, const string& key) {
            if (population.kind == ConfigNode::unknown)
                return true;
            if (const auto* file = population.get(key))
            {
                const auto content = bundled_csv(*file);
                if (!content || !named(*content))
                    return true;
            }
            if (const auto* data = population.get("csv_data"))
                return data->kind != ConfigNode::text || !named(data->value);
            return false;
        };
        if ((!model.get("initial") || !uses_numeric(model.at("initial"), "filename")) &&
            std::ranges::none_of(model.at("insertions").children, [&](const auto& row) { return uses_numeric(row, "positions"); }))
            issue(cells.children.front().at("id").line, "PC713", "All cell IDs repeat their declaration indices.",
                  "Omit sequential IDs and keep cell declaration order.");
    }

    std::map<string, string> external_names(const ConfigNode& declarations, std::string_view family) const
    {
        std::map<string, string> names;
        const auto& native = model.at("native_names");
        const auto& aliases = native.at(family);
        if (model.get("native_names") && (!native.known_mapping() ||
            (native.get(family) && !aliases.known_mapping())))
            return {};
        for (const auto& name : declarations.keys)
        {
            const auto alias = aliases.at(name).str();
            if (aliases.get(name) && alias.empty())
                return {};
            names.emplace(alias.empty() ? name : string(alias), name);
        }
        return names;
    }

    void regular_placement(const ConfigNode& source, const string& location, const string& csv_key)
    {
        const auto& domain = model.at("domain");
        const auto spacing = domain.at("spacing").numeric();
        if (!spacing || (domain.get("z") && domain.at("z").kind != ConfigNode::sequence) ||
            (source.get("enabled") && source.at("enabled").flag() != true))
            return;
        const bool planar = domain.at("z").children.empty();
        std::vector<PlacementRow> rows;
        const ConfigNode* candidate = source.get("cells");
        if (candidate)
        {
            if (candidate->kind != ConfigNode::sequence || candidate->children.size() < 128)
                return;
            const auto& defaults = source.at("defaults");
            if (source.get("defaults") && (!defaults.known_mapping() ||
                std::ranges::any_of(defaults.keys, [](const auto& key) { return key != "cell_type"; })))
                return;
            for (const auto& cell : candidate->children)
            {
                if (!cell.known_mapping() || std::ranges::any_of(cell.keys, [](const auto& key) {
                    return key != "cell_type" && key != "position_um";
                }))
                    return;
                const auto& type = cell.get("cell_type") ? cell.at("cell_type") : defaults.at("cell_type");
                const auto& position = cell.at("position_um");
                if (type.str().empty() || !cells.get(type.str()) ||
                    position.kind != ConfigNode::sequence || position.children.size() != 3)
                    return;
                PlacementRow row{type.value};
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    auto coordinate = position.children[axis].numeric();
                    if (!coordinate)
                        return;
                    row.position[axis] = *coordinate;
                }
                rows.push_back(row);
            }
        }
        else
        {
            string csv;
            if ((candidate = source.get("csv_data")))
                csv = candidate->str();
            else if ((candidate = source.get(csv_key)))
                csv = bundled_csv(*candidate).value_or("");
            if (csv.empty())
                return;
            std::map<string, string> ids;
            for (std::size_t i = 0; i < cells.keys.size(); ++i)
            {
                const auto id = cells.children[i].get("id") ? cells.children[i].at("id").numeric() : std::optional<double>(i);
                if (id && *id >= 0 && *id <= std::numeric_limits<int>::max() && std::trunc(*id) == *id)
                    ids.emplace(std::to_string(static_cast<int>(*id)), cells.keys[i]);
            }
            rows = placement_csv(csv, external_names(cells, "cells"), ids);
        }
        if (const auto grid = prove_lattice(rows, *spacing, planar))
        {
            const auto [nx, ny, nz] = grid->counts;
            issue(candidate->line, "PC714", location + " contains " + std::to_string(rows.size()) +
                  " positions exactly reproduced by a " + std::to_string(nx) + " x " + std::to_string(ny) +
                  " x " + std::to_string(nz) + " lattice.",
                  "Use " + location + ".lattice with counts, origin_um, spacing_um and " +
                  (grid->groups == 1 && nx * ny * nz == rows.size() ? "cell_type" : "ordered groups") +
                  (grid->centered ? " and nearest_center: true." : "."));
        }
    }

    static bool matches_selector(const string& value, const std::map<string, string>& names,
                                 std::string_view prefix, std::string_view suffix = "")
    {
        return value.starts_with(prefix) && value.ends_with(suffix) && value.size() >= prefix.size() + suffix.size() &&
               names.contains(value.substr(prefix.size(), value.size() - prefix.size() - suffix.size()));
    }

    void typed_rules()
    {
        const auto cell_names = external_names(cells, "cells");
        const auto field_names = external_names(substrates, "substrates");
        std::map<string, string> custom;
        for (std::size_t i = 0; i < cells.keys.size(); ++i)
            if (const auto* data = trait(i, "custom_data"))
                custom.merge(external_names(*data, "custom_data"));
        const auto signal = [&](const string& value) {
            if (one(value, {"pressure", "volume", "damage", "dead", "contact with live cell", "contact with dead cell",
                            "contact with apoptotic cell", "contact with necrotic cell", "contact with other dead cell",
                            "contact with basement membrane", "time", "attacking", "damage delivered", "total attack time",
                            "apoptotic", "necrotic", "hypoxia memory", "oxidative ATP production", "glycolytic ATP production",
                            "total ATP production", "extracellular pH", "biomass production"}))
                return true;
            if (matches_selector(value, cell_names, "contact with ") || matches_selector(value, custom, "custom:"))
                return true;
            for (auto prefix : {"", "internalized ", "gradient of ", "metabolic uptake of ",
                                "metabolic consumption of ", "metabolic release of ", "intracellular concentration of "})
                if (matches_selector(value, field_names, prefix))
                    return true;
            return false;
        };
        const auto behavior = [&](const string& value) {
            if (one(value, {"cycle entry", "apoptosis", "necrosis", "migration speed", "migration bias",
                            "migration persistence time", "is_movable", "damage rate", "damage repair rate", "cell-cell adhesion",
                            "cell-cell adhesion elastic constant", "relative maximum adhesion distance", "cell-cell repulsion",
                            "cell-BM adhesion", "cell-BM repulsion", "phagocytose apoptotic cell", "phagocytose necrotic cell",
                            "phagocytose other dead cell", "cell attachment rate", "cell detachment rate",
                            "maximum number of cell attachments", "volume", "attack damage rate", "attack duration"}))
                return true;
            for (auto prefix : {"attack ", "transform to ", "adhesive affinity to ", "phagocytose ", "fuse to ",
                                "asymmetric division to ", "immunogenicity to "})
                if (matches_selector(value, cell_names, prefix))
                    return true;
            for (auto suffix : {" secretion", " secretion target", " uptake", " export"})
                if (matches_selector(value, field_names, "", suffix))
                    return true;
            constexpr std::string_view phase = "exit from cycle phase ";
            return matches_selector(value, field_names, "chemotactic sensitivity to ") ||
                   matches_selector(value, custom, "custom:") ||
                   (value.starts_with(phase) && value.size() > phase.size() &&
                    value.find_first_not_of("0123456789", phase.size()) == string::npos);
        };
        for (const auto& program : model.at("rules").children)
        {
            const auto& csv = program.at("csv_data");
            if (csv.str().empty() || (program.get("enabled") && program.at("enabled").flag() != true))
                continue;
            std::istringstream input(csv.value);
            string line;
            bool convertible = true, saw_rule = false;
            while (std::getline(input, line))
            {
                if (line.ends_with('\r')) line.pop_back();
                const auto first = line.find_first_not_of(" \t");
                if (first == string::npos || line.compare(first, 2, "//") == 0)
                    continue;
                auto fields = split_csv(line);
                if (fields.size() != 8)
                    fields = split_csv(line, '\t');
                convertible = fields.size() == 8 && cell_names.contains(fields[0]) &&
                    signal(fields[1]) && one(fields[2], {"increases", "decreases"}) && behavior(fields[3]) &&
                    std::ranges::all_of(fields.begin() + 4, fields.end(), [](const auto& token) {
                        return ConfigNode(ConfigNode::number, 1, token).numeric().has_value();
                    });
                if (!convertible)
                    break;
                saw_rule = true;
            }
            if (convertible && saw_rule)
                issue(csv.line, "PC715", "Inline rule CSV hides typed signals and behaviors.",
                      "Use rules[].rows with cell, signal, response, behavior, limit, half_max and hill.");
        }
    }

    bool same_profile(std::size_t a, std::size_t b) const
    {
        const auto* first = cells.children[a].get("profile");
        const auto* second = cells.children[b].get("profile");
        return (!first && !second) || (first && second && first->equivalent(*second));
    }

    bool same_property(const ConfigField& field, const ConfigNode& left, const ConfigNode& right) const
    {
        if (field.type.starts_with('[') && field.qualified != "CustomDatum.value")
        {
            if (left.kind != right.kind || left.keys != right.keys || left.children.size() != right.children.size() ||
                (left.kind != ConfigNode::sequence && !left.known_mapping()))
                return false;
            const auto element = field.type.substr(1, field.type.size() - 2);
            const auto projected = schema.attribute(field.qualified, "map_value");
            const auto value = projected.size() > 2 ?
                config_field(schema, element, projected.substr(1, projected.size() - 2)) : std::nullopt;
            for (std::size_t row = 0; row < left.children.size(); ++row)
                if (!same_property(value.value_or(ConfigField{"", element}), left.children[row], right.children[row]))
                    return false;
            return true;
        }
        if (field.type == "bool")
            return left.flag() && left.flag() == right.flag();
        if (field.type == "double")
        {
            const auto first = left.numeric(), second = right.numeric();
            return first && second && same_coordinate(*first, *second);
        }
        if (one(field.type, {"long", "uint", "ulong"}))
            return left.numeric() && right.numeric() && left.value == right.value;
        if (!schema.wire.contains(field.type) || one(field.type, {"NumberMap", "YamlValue"}))
            return left.equivalent(right);
        if (!left.known_mapping() || !right.known_mapping() || left.keys.size() != right.keys.size())
            return left.equivalent(right);
        for (const auto& key : left.keys)
        {
            const auto* other = right.get(key);
            const auto property = config_field(schema, field.type, key);
            if (!other || (property ? !same_property(*property, left.at(key), *other) : !left.at(key).equivalent(*other)))
                return false;
        }
        return true;
    }

    bool same_trait(const ConfigNode& first, const ConfigNode& other, const string& key) const
    {
        const auto property = config_field(schema, "CellTraits", key);
        return property && other.get(key) && same_property(*property, first.at(key), other.at(key));
    }

    void repeated_traits()
    {
        for (std::size_t i = 0; i < cells.keys.size(); ++i)
            for (std::size_t j = i + 1; j < cells.keys.size(); ++j)
            {
                if (!contexts[i].resolved || !contexts[j].resolved || !same_profile(i, j))
                    continue;
                const auto& first = cells.children[i];
                const auto& second = cells.children[j];
                Words shared;
                for (const auto& name : first.keys)
                    if (schema.attribute("CellTraits." + name, "profile_block") == "true" &&
                        same_trait(first, second, name))
                        shared.push_back(name);
                if (shared.size() < 2)
                    continue;
                if (shared.size() >= 3 && contexts[i].parent == contexts[j].parent)
                {
                    std::size_t leaves = 0;
                    for (const auto& name : shared)
                        leaves += first.at(name).leaves();
                    if (leaves >= 7)
                    {
                        issue(first.at(shared.front()).line, "PC716", "Two sibling cells repeat at least three complete trait blocks.",
                              "Use a shared cell profile or inherit the common traits from one cell.");
                        return;
                    }
                }
                for (std::size_t k = j + 1; k < cells.keys.size(); ++k)
                {
                    if (!contexts[k].resolved || !same_profile(i, k))
                        continue;
                    std::size_t leaves = 0, blocks = 0;
                    for (const auto& name : shared)
                        if (same_trait(first, cells.children[k], name))
                        {
                            leaves += first.at(name).leaves();
                            ++blocks;
                        }
                    if (blocks >= 2 && leaves >= 16)
                    {
                        issue(first.at(shared.front()).line, "PC716", "Three or more cells repeat complete trait blocks.",
                              "Extract the identical blocks into cell_profiles and reference the profile from each cell.");
                        return;
                    }
                }
            }
    }

public:
    CompactConfig(Report& report, const string& path, const Schema& schema, const ConfigNode& model)
        : report(report), path(path), schema(schema), model(model), cells(model.at("cells")), substrates(model.at("substrates")) {}

    void check()
    {
        boundaries();
        if (!cells.known_mapping())
            return;
        for (std::size_t i = 0; i < cells.keys.size(); ++i)
        {
            const auto& cell = cells.children[i];
            CellContext context;
            context.resolved = cell.known_mapping();
            if (cell.get("profile"))
            {
                const auto& profiles = model.at("cell_profiles");
                const auto name = cell.at("profile").str();
                context.profile = profiles.get(name);
                context.resolved &= profiles.known_mapping() && context.profile && context.profile->known_mapping();
            }
            if (cell.get("parent"))
            {
                const auto name = cell.at("parent").str();
                const auto parent = std::ranges::find(cells.keys, name);
                if (parent < cells.keys.begin() + i)
                    context.parent = static_cast<std::size_t>(parent - cells.keys.begin());
                else
                    context.resolved = false;
            }
            contexts.push_back(context);
        }
        for (const auto& family : {Relationship{"interactions", "attack", "", 0},
                                   Relationship{"interactions", "fusion", "", 0},
                                   Relationship{"interactions", "live_phagocytosis", "", 0},
                                   Relationship{"transformations", "", "", 0},
                                   Relationship{"mechanics", "affinities", "", 1},
                                   Relationship{"motility", "advanced_chemotaxis", "sensitivities", 0, true}})
            sparse(family);
        cell_defaults();
        secretion_targets();
        inactive();
        sequential_ids();
        regular_placement(model.at("initial"), "initial", "filename");
        for (const auto& event : model.at("insertions").children)
            regular_placement(event, "insertions[]", "positions");
        typed_rules();
        repeated_traits();
    }
};
} // namespace audit
