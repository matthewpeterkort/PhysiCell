#pragma once

#include "io/checkpoint/archive.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace PhysiCell::checkpoint
{
// A single bounded staging buffer serves both mapped and device columns.
// All kernels have joined the primary stream before the first transfer.
template<class Transfer> class ColumnStream
{
  protected:
    Archive& archive;
    static constexpr std::size_t batch_bytes = 4u * 1024 * 1024;
    std::vector<std::byte> staging_bytes{batch_bytes};

  public:
    explicit ColumnStream(Archive& file) : archive(file) {}

    template <class T> void range(const T* source, T* destination, std::size_t count)
    {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("Checkpoint column size overflows size_t");
        if (count && !(archive.loading() ? destination : source))
            throw std::logic_error("Missing active checkpoint column");
        const auto bytes = count * sizeof(T);
        archive.expect<std::uint64_t>(bytes, "column size");
        for (std::size_t offset = 0; offset < bytes;)
        {
            const auto size = std::min(bytes - offset, staging_bytes.size());
            auto batch = std::span(staging_bytes).first(size);
            if (!archive.loading())
            {
                Transfer::download(batch.data(), reinterpret_cast<const std::byte*>(source) + offset, size);
                Transfer::template normalize<T>(batch, offset);
            }
            archive.transfer(batch);
            if (archive.loading())
                Transfer::upload(reinterpret_cast<std::byte*>(destination) + offset, batch.data(), size);
            offset += size;
        }
    }

    template <class T> void column(T* pointer, std::size_t rows)
    {
        range(pointer, pointer, pointer ? rows : 0);
    }

    template<class T>
    void tagged_column(std::uint32_t tag, const char* description, T* state, std::size_t rows)
    {
        archive.expect(tag, description);
        column(state, rows);
    }
};
}
