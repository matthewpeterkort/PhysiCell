#include "archive.h"

#include <array>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>

#include <fcntl.h>
#include <unistd.h>

namespace PhysiCell::checkpoint
{
namespace
{
constexpr std::array<char, 8> magic{'P', 'C', 'C', 'U', 'D', 'A', '0', '1'};
static_assert(std::endian::native == std::endian::little);

void require_checkpoint(std::FILE* file)
{
    std::array<char, magic.size()> header{};
    if (std::fread(header.data(), 1, header.size(), file) != header.size() || header != magic)
        throw std::runtime_error("Unrecognized checkpoint format");
}

[[noreturn]] void failure(const std::filesystem::path& file)
{
    throw std::system_error(errno, std::generic_category(), "Checkpoint " + file.string());
}
} // namespace

bool Archive::next_is(std::uint32_t tag) const
{
    if (!file) throw std::logic_error("Closed checkpoint");
    if (!loading()) throw std::logic_error("Cannot inspect the next section while saving");
    std::fpos_t position{};
    if (std::fgetpos(file.get(), &position)) failure(target);
    std::uint32_t next{};
    if (std::fread(&next, sizeof(next), 1, file.get()) != 1)
        throw std::runtime_error("Missing checkpoint section");
    if (std::fsetpos(file.get(), &position)) failure(target);
    return next == tag;
}

void Digest::mix(std::uint64_t word)
{
    hash ^= word;
    hash *= 1099511628211ULL;
}

void Digest::update(std::span<const std::byte> data)
{
    // Include the block length so adjacent columns have distinct boundaries.
    mix(data.size());
    while (data.size() >= sizeof(std::uint64_t))
    {
        std::uint64_t word;
        std::memcpy(&word, data.data(), sizeof(word));
        mix(word);
        data = data.subspan(sizeof(word));
    }
    for (const auto byte : data)
        mix(std::to_integer<unsigned int>(byte));
}

void Digest::include(const std::filesystem::path& path)
{
    std::ifstream source(path, std::ios::binary);
    if (!source)
        throw std::runtime_error("Cannot fingerprint model input " + path.string());
    std::array<char, 65536> block;
    while (source.read(block.data(), block.size()) || source.gcount())
        update(std::as_bytes(std::span(block.data(), static_cast<std::size_t>(source.gcount()))));
    if (!source.eof() || source.bad())
        throw std::runtime_error("Cannot read model input " + path.string());
    mix(0);
}

Archive::Archive(const std::filesystem::path& path, Mode operation) : target(path), mode(operation)
{
    if (loading())
    {
        file.reset(std::fopen(path.c_str(), "rb"));
        if (!file)
            failure(path);
        require_checkpoint(file.get());
        return;
    }
    const auto status = std::filesystem::symlink_status(path);
    if (std::filesystem::exists(status))
    {
        if (!std::filesystem::is_regular_file(status))
            throw std::runtime_error("Checkpoint target must be a regular file");
        file.reset(std::fopen(path.c_str(), "rb"));
        if (!file)
            failure(path);
        require_checkpoint(file.get());
        file.reset();
    }

    temporary = path.string() + ".partial.XXXXXX";
    const int fd = ::mkstemp(temporary.data());
    if (fd < 0)
        failure(path);
    file.reset(::fdopen(fd, "wb"));
    if (!file)
    {
        const int saved = errno;
        ::close(fd);
        std::remove(temporary.c_str());
        errno = saved;
        failure(path);
    }
    if (std::fwrite(magic.data(), 1, magic.size(), file.get()) != magic.size())
    {
        std::remove(temporary.c_str());
        failure(path);
    }
}

Archive::~Archive()
{
    if (!temporary.empty())
        std::remove(temporary.c_str());
}

void Archive::transfer(std::span<std::byte> data)
{
    if (!file)
        throw std::logic_error("Closed checkpoint");
    if (data.empty())
        return;
    if (loading())
    {
        if (std::fread(data.data(), 1, data.size(), file.get()) != data.size())
            throw std::runtime_error("Truncated or unreadable checkpoint");
    }
    else if (std::fwrite(data.data(), 1, data.size(), file.get()) != data.size())
        failure(target);
    digest.update(data);
}

void Archive::finish()
{
    if (!file)
        throw std::logic_error("Closed checkpoint");
    const auto computed = digest.value();
    if (loading())
    {
        std::uint64_t recorded{};
        if (std::fread(&recorded, sizeof(recorded), 1, file.get()) != 1 || recorded != computed ||
            std::fgetc(file.get()) != EOF || std::ferror(file.get()))
            throw std::runtime_error("Checkpoint integrity check failed");
        file.reset();
        return;
    }
    if (std::fwrite(&computed, sizeof(computed), 1, file.get()) != 1 || std::fflush(file.get()) ||
        ::fsync(::fileno(file.get())) || std::fclose(file.release()))
        failure(target);
    std::filesystem::rename(temporary, target);
    temporary.clear();
    // Make the directory entry durable as well as the payload.
    const auto directory = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        failure(directory);
    const int status = ::fsync(fd);
    const auto saved = errno;
    ::close(fd);
    if (status)
    {
        errno = saved;
        failure(directory);
    }
}
} // namespace PhysiCell::checkpoint
