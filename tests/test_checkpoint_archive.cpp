#include "checkpoint/archive.h"
#include "checkpoint/input_fingerprint.h"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include <unistd.h>

namespace
{
using namespace PhysiCell::checkpoint;
namespace fs = std::filesystem;

struct Directory
{
    fs::path path;

    Directory()
    {
        auto pattern = (fs::temp_directory_path() / "physicell-check-XXXXXX").string();
        if (!::mkdtemp(pattern.data()))
            throw std::runtime_error("Cannot create temporary checkpoint directory");
        path = pattern;
    }

    ~Directory()
    {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void reject(auto operation)
{
    try
    {
        operation();
    }
    catch (const std::runtime_error&)
    {
        return;
    }
    throw std::runtime_error("Invalid checkpoint accepted");
}

void save(const fs::path& file, std::uint64_t id, bool complete = true)
{
    Archive archive(file, Archive::Mode::write);
    archive.expect(1u, "schema");
    archive.value(id);
    std::array<std::byte, 17> unaligned{};
    archive.transfer(unaligned);
    if (complete)
        archive.finish();
}

std::uint64_t load(const fs::path& file, unsigned int schema = 1)
{
    Archive archive(file, Archive::Mode::read);
    archive.expect(schema, "schema");
    std::uint64_t id = 0;
    archive.value(id);
    std::array<std::byte, 17> unaligned;
    archive.transfer(unaligned);
    archive.finish();
    return id;
}
} // namespace

int main()
{
    const Directory dir;
    const auto target = dir.path / "state";
    constexpr auto first = (std::uint64_t{1} << 53) + 1;
    save(target, first);
    assert(load(target) == first);
    save(target, 13, false);
    assert(load(target) == first);
    assert(std::distance(fs::directory_iterator(dir.path), fs::directory_iterator{}) == 1);
    save(target, 23);
    assert(load(target) == 23);
    reject([&] { load(target, 2); });
    const auto size = fs::file_size(target);
    std::ofstream(target, std::ios::app | std::ios::binary).put('x');
    reject([&] { load(target); });
    fs::resize_file(target, size);
    std::fstream(target, std::ios::in | std::ios::out | std::ios::binary).seekp(15).put('x');
    reject([&] { load(target); });
    fs::resize_file(target, size - 12);
    reject([&] { load(target); });

    const auto unrelated = dir.path / "model.yaml";
    std::ofstream(unrelated) << "domain: {}\n";
    Digest before, after;
    before.include(unrelated);
    reject([&] { save(unrelated, 19); });
    after.include(unrelated);
    assert(before.value() == after.value());
    Inputs observed;
    observed.add(unrelated);
    const auto read_time = fs::last_write_time(unrelated);
    std::ofstream(unrelated, std::ios::app) << "overall: {}\n";
    fs::last_write_time(unrelated, read_time + std::chrono::seconds(2));
    reject([&] { observed.fingerprint(); });

    std::cout << "Checkpoint replacement and integrity checks passed\n";
}
