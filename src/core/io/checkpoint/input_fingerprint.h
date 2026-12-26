#pragma once

#include "archive.h"

#include <optional>
#include <vector>

namespace PhysiCell::checkpoint
{
// Hash the borrowed model immediately. Record file timestamps before loading
// and defer reading external files for the digest until a checkpoint needs it.
class Inputs
{
    struct Source
    {
        std::filesystem::path path;
        std::filesystem::file_time_type modified;
        std::string record;
    };
    Digest model;
    std::vector<Source> files;
    std::optional<std::uint64_t> signature;

  public:
    void add_model(std::span<const std::uint8_t> bytes)
    {
        model.update(std::as_bytes(bytes));
    }

    void add(const std::filesystem::path& path, std::string_view record = {})
    {
        std::error_code error;
        const auto modified = std::filesystem::last_write_time(path, error);
        files.push_back({path, modified, std::string(record)});
    }

    void transfer(Archive& archive)
    {
        archive.expect(fingerprint(), "model inputs. Restore the original inputs and paths. "
                                      "Python checkpoints require identical FlatBuffer bytes. "
                                      "Resume with the original package versions or start a new run.");
    }

    std::uint64_t fingerprint()
    {
        if (!signature)
        {
            auto digest = model;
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
