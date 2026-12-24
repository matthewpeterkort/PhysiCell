#pragma once

#include "archive.h"

#include <optional>
#include <vector>

namespace PhysiCell::checkpoint
{
// Record timestamps before the loaders read their inputs. Only checkpoint
// users pay to hash input bytes.
class Inputs
{
    struct Source
    {
        std::filesystem::path path;
        std::filesystem::file_time_type modified;
        std::string record;
    };
    std::vector<Source> files;
    std::optional<std::uint64_t> signature;

  public:
    void add(const std::filesystem::path& path, std::string_view record = {})
    {
        std::error_code error;
        const auto modified = std::filesystem::last_write_time(path, error);
        files.push_back({path, modified, std::string(record)});
    }

    std::uint64_t fingerprint()
    {
        if (!signature)
        {
            Digest digest;
            for (const auto& input : files)
            {
                digest.include(input.path);
                if (!input.record.empty())
                    digest.update(std::as_bytes(std::span(input.record)));
                if (std::filesystem::last_write_time(input.path) != input.modified)
                    throw std::runtime_error("Model input changed during this run: " + input.path.string());
            }
            signature = digest.value();
        }
        return *signature;
    }
};
} // namespace PhysiCell::checkpoint
