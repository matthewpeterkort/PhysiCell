#pragma once

#include "io/snapshot/flux_projection.h"
#include "io/snapshot/snapshot_format.h"
#include "simulation/cell/model/custom.h"
#include "simulation/population/snapshot.h"
#include "simulation/mechanics/contact/axial_extent.h"

#include <limits>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
class Phenotype;
enum class Sharing { dense, shareable, projected, imported, shared_volume };

// Resolve packed offsets once from the selected definition, including empty frames.
struct Custom_Layout
{
    struct Column
    {
        const Variable_Metadata& metadata;
        std::size_t offset, width;
    };
    std::vector<Column> columns;
    std::size_t width{};

    Custom_Layout(const Custom_Cell_Data& custom, const BioFVM::resident_snapshot& snapshot)
    {
        columns.reserve(custom.scalar_count() + custom.vector_count());
        const auto append = [&](const Variable_Metadata& metadata, std::size_t components) {
            columns.push_back({metadata, width, components});
            width += components;
        };
        for (std::size_t i = 0; i < custom.scalar_count(); ++i)
            append(custom.scalar_metadata(i), 1);
        for (std::size_t i = 0; i < custom.vector_count(); ++i)
            append(custom.vector_metadata(i), custom.vector_value(i).size());
        const auto records = snapshot.projection.profile_indices.empty() ? snapshot.size() : snapshot.records.cells.size();
        const auto packed = snapshot.custom_data.values.size();
        if (packed && (!records || packed % records || packed / records != width))
            throw std::logic_error("Invalid packed custom data width");
    }
};

struct Snapshot_Schema
{
    const BioFVM::resident_snapshot& snapshot;
    const Custom_Cell_Data& custom;
    std::span<const std::string> fields;
    Snapshot_Format format;
    const Flux_Projection& flux;
    unsigned int type_count{};
    std::size_t death_count{};
    bool imported = snapshot.imports_share_type_defaults();
    bool projected = imported || !snapshot.projection.profile_indices.empty();
    bool regulated_strain = snapshot.rule_state.tracks({BioFVM::resident_behavior::contractile_strain, 0});
    bool speed_fraction = snapshot.rule_state.tracks({BioFVM::resident_behavior::migration_speed_fraction, 0});
    Custom_Layout layout{custom, snapshot};
    bool concentrations = snapshot.intracellular.configured(fields.size(),
        snapshot.projection.profile_indices.empty() ? snapshot.size() : snapshot.records.cells.size(), snapshot.metabolism.columns);

    bool shared(Sharing policy) const
    {
        if (format != Snapshot_Format::compact) return false;
        switch (policy)
        {
        case Sharing::dense: return false;
        case Sharing::shareable: return true;
        case Sharing::projected: return projected;
        case Sharing::imported: return imported;
        case Sharing::shared_volume: return projected && !snapshot.projection.dense_volume;
        }
        throw std::logic_error("Invalid snapshot sharing policy");
    }
};

struct Snapshot_Row
{
    // Projected shared values index representative records, not physical slots.
    const Snapshot_Schema& schema;
    std::size_t record;
    const Custom_Cell_Data& defaults;
    const Phenotype* phenotype{};
    bool initial{};
    std::span<const BioFVM::resident_type> types{};
    int definition_id{};
    bool representative{};

    BioFVM::axial_extent axial = geometry();

    BioFVM::axial_extent geometry() const
    {
        const auto& frame = schema.snapshot;
        if (!frame.plate.vertical) return {};
        const auto& cell = frame.cell(record);
        return BioFVM::axial_extent::from_plate(frame.plate.rows[record].gap_um, cell.phenotype.total,
            cell.volume.radius, frame.footprints.tracked ? frame.footprints.rows[record].area : BioFVM::real(0));
    }

    double resolve(BioFVM::resident_behavior behavior, unsigned int target, double rate) const
    {
        const auto& snapshot = schema.snapshot;
        return snapshot.rule_state.resolve(record, snapshot.cell(record).type, {behavior, target}, rate);
    }
};

template<class Add> struct Schema_Sink
{
    const Snapshot_Schema& schema;
    Add append;

    template<class Name, class Read>
    void operator()(Name name, const std::string_view units, std::size_t width, Sharing policy, Read) const
    {
        if (width > std::numeric_limits<int>::max()) throw std::length_error("Snapshot label too wide");
        append(name(schema.fields), std::string(units), static_cast<int>(width), schema.shared(policy));
    }
};

template<class Write> struct Row_Sink
{
    Snapshot_Row row;
    Write write;

    template<class Name, class Read>
    void operator()(Name, std::string_view, std::size_t width, Sharing, Read read) const
    {
        for (std::size_t component = 0; component < width; ++component)
            write(read(row, component));
    }
};
}
