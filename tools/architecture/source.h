#pragma once
#include <algorithm>
#include <iterator>
#include <string_view>
#include <utility>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace audit
{
namespace fs = std::filesystem;
using std::string;
using std::to_string;
using namespace std::string_literals;
using Names = std::set<string>;
using Files = std::map<string, string>;
using Words = std::vector<string>;

inline bool one(const string& word, std::initializer_list<std::string_view> options)
{
    return std::ranges::find(options, word) != options.end();
}
inline bool prefix(const string& word, std::initializer_list<std::string_view> options)
{
    return std::ranges::any_of(options, [&](auto s) { return word.starts_with(s); });
}
inline bool translation_unit(const string& ext)
{
    return one(ext, {".cpp", ".cu", ".cc", ".cxx"});
}
inline bool header(const string& ext)
{
    return one(ext, {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl", ".ipp"});
}
inline string read(const fs::path& path)
{
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Cannot open " + path.string());
    return {std::istreambuf_iterator<char>(input), {}};
}
inline Files sources(const fs::path& dir, const string& base = "", bool schema = false)
{
    Files files;
    for (auto& entry : fs::recursive_directory_iterator(dir))
    {
        auto ext = entry.path().extension().string();
        if (entry.is_regular_file() &&
            (schema ? ext == ".fbs" : header(ext) || translation_unit(ext)))
            files[base + entry.path().lexically_relative(dir).generic_string()] = read(entry.path());
    }
    return files;
}
struct Report
{
    Words errors;
    void add(const string& path, int line, const string& rule, const string& reason, const string& fix)
    {
        errors.push_back(path + ":" + to_string(line) + ": " + rule + " " + reason + "\nFix: " + fix);
    }
};

// Keep source locations and balanced spans even in inactive preprocessor branches
// and incomplete device fragments. A string literal occupies one token.
struct Tokens
{
    Words words;
    std::vector<int> lines, match;
    int size() const
    {
        return static_cast<int>(words.size());
    }
    const string& operator[](int i) const
    {
        static const string empty;
        return i < 0 || i >= size() ? empty : words[i];
    }
    int end(int i) const
    {
        return i < 0 || i >= size() ? i : match[i];
    }
    int line(int i) const
    {
        return i < 0 || i >= size() ? 1 : lines[i];
    }
    bool at(int i, std::initializer_list<string> sequence) const
    {
        for (auto& item : sequence)
            if ((*this)[i++] != item)
                return false;
        return true;
    }
    string join(int from, int to, string sep = "") const
    {
        string result;
        for (int i = from; i < to; ++i)
        {
            if (i != from)
                result += sep;
            result += (*this)[i];
        }
        return result;
    }
    int find(int start, const string& word) const
    {
        while (start < size() && words[start] != word)
            ++start;
        return start;
    }
    explicit Tokens(const string& s)
    {
        int line = 1;
        std::map<char, std::vector<int>> opens;
        for (size_t i = 0; i < s.size();)
        {
            auto start = i;
            auto c = s[i++];
            bool code = true;
            if (std::isspace(static_cast<unsigned char>(c)))
            {
                line += c == '\n';
                continue;
            }
            if (c == '/' && s[i] == '/')
            {
                i = s.find('\n', i);
                code = false;
            }
            else if (c == '/' && s[i] == '*')
            {
                auto pos = s.find("*/", i + 1);
                i = pos == string::npos ? s.size() : pos + 2;
                code = false;
            }
            else if (c == 'R' && s[i] == '"' && s.find('(', i) != string::npos)
            {
                auto open = s.find('(', i);
                auto close = ")" + s.substr(i + 1, open - i - 1) + "\"";
                auto pos = s.find(close, open + 1);
                i = pos == string::npos ? s.size() : pos + close.size();
            }
            else if (c == '"' || c == '\'')
            {
                while (i < s.size())
                {
                    auto ch = s[i++];
                    if (ch == c)
                        break;
                    if (ch == '\\' && i < s.size())
                        ++i;
                }
            }
            else if (std::isalnum(static_cast<unsigned char>(c)) || c == '_')
            {
                while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_' ||
                                        (s[i] == '\'' && std::isdigit(static_cast<unsigned char>(c)))))
                    ++i;
            }
            else if (one(s.substr(start, 2), {"::", "->", "==", "!=", "<=", ">=", "++", "--",
                                              "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^="}))
                ++i;
            i = std::min(i, s.size());
            if (code)
            {
                int k = size();
                match.push_back(k);
                if (c == '(' || c == '[' || c == '{')
                    opens[c].push_back(k);
                if (c == ')' || c == ']' || c == '}')
                {
                    auto& stack = opens[c == ')' ? '(' : c == ']' ? '[' : '{'];
                    if (!stack.empty())
                    {
                        match[k] = stack.back();
                        match[stack.back()] = k;
                        stack.pop_back();
                    }
                }
                words.push_back(s.substr(start, i - start));
                lines.push_back(line);
            }
            line += std::count(s.begin() + start, s.begin() + i, '\n');
        }
    }
};
inline bool access(const string& s)
{
    return s == "." || s == "->";
}
inline bool identifier(const string& s)
{
    return !s.empty() && (std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_');
}
inline bool has(const string& text, const string& part)
{
    return text.find(part) != string::npos;
}
inline void retirement(Report& r, const fs::path& root)
{
    auto reject = [&](const string& path) {
        r.add(path, 1, "PC601", "retired architecture exception file", "Delete " + path + ".");
    };
    const string ledger = "scripts/architecture_legacy.json";
    if (fs::symlink_status(root / ledger).type() != fs::file_type::not_found)
        reject(ledger);
    if (fs::is_directory(root / "tools"))
        for (const auto& entry : fs::recursive_directory_iterator(root / "tools"))
            if (entry.path().filename() == "architecture_legacy.json")
                reject(entry.path().lexically_relative(root).generic_string());
}
} // namespace audit
