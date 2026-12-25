#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace PhysiCell::checkpoint
{

// Detect accidental corruption and changes to the input files.
class Digest
{
    std::uint64_t hash = 14695981039346656037ULL;
    void mix(std::uint64_t word);

  public:
    void update(std::span<const std::byte> data);
    void include(const std::filesystem::path& path);
    [[nodiscard]] std::uint64_t value() const noexcept
    {
        return hash;
    }
};

// A checkpoint has one writer or one reader. Only finish() can replace a
// completed checkpoint. All sections are streamed in a fixed schema order.
class Archive
{
  public:
    enum class Mode
    {
        read,
        write
    };
    Archive(const std::filesystem::path& path, Mode mode);
    Archive(const Archive&) = delete;
    Archive& operator=(const Archive&) = delete;
    ~Archive();
    [[nodiscard]] bool loading() const noexcept
    {
        return mode == Mode::read;
    }

    [[nodiscard]] bool next_is(std::uint32_t tag) const;
    void transfer(std::span<std::byte> data);
    void finish();

    template <class T>
        requires(std::is_arithmetic_v<T> && !std::is_same_v<T, bool>)
    void value(T& item)
    {
        transfer(std::as_writable_bytes(std::span<T>(&item, 1)));
    }

    template <class T> void expect(T expected, std::string_view label)
    {
        auto actual = expected;
        value(actual);
        if (actual != expected)
            throw std::runtime_error("Checkpoint mismatch in " + std::string(label));
    }

  private:
    struct Close
    {
        void operator()(std::FILE* stream) const noexcept
        {
            std::fclose(stream);
        }
    };
    std::filesystem::path target;
    Mode mode;
    std::unique_ptr<std::FILE, Close> file;
    std::string temporary;
    Digest digest;
};
} // namespace PhysiCell::checkpoint
