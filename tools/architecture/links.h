#pragma once
#include "source.h"
#include <regex>
#include <charconv>
namespace audit
{
inline string decode(const string& raw)
{
    string result;
    for (size_t i = 0; i < raw.size(); ++i)
    {
        if (raw[i] == '%' && i + 2 < raw.size())
        {
            unsigned byte{};
            auto first = raw.data() + i + 1;
            if (std::from_chars(first, first + 2, byte, 16).ptr == first + 2)
            {
                result += static_cast<char>(byte);
                i += 2;
                continue;
            }
        }
        result += raw[i];
    }
    return result;
}
struct Markdown
{
    Names headings;
    std::vector<std::pair<int, string>> links;
    explicit Markdown(const string& source)
    {
        static const std::regex fence(R"(^ {0,3}(`{3,}|~{3,}))"), heading(R"(^ {0,3}#{1,6}\s+(.+))"),
            anchor(R"re(<(?:a|h[1-6])\b[^>]*?(?:id|name)=["']([^"']+)["'])re"), label(R"(\[([^\]]*)\]\([^)]*\))"),
            code(R"((`+).*?\1)"), link(R"(\]\(\s*(?:<([^>]+)>|((?:[^\s()]|\([^()]*\))+)))"),
            closing_hashes(R"(\s+#+\s*$)"), definition(R"(^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+))");
        std::istringstream stream(source);
        string line, marker;
        int number = 0;
        while (std::getline(stream, line))
        {
            ++number;
            std::smatch m;
            if (!marker.empty())
            {
                auto p = line.find_first_not_of(' ');
                if (p <= 3 && line.compare(p, marker.size(), marker) == 0)
                {
                    auto tail = line.find_first_not_of(marker[0], p);
                    if (tail == string::npos || line.find_first_not_of(" \t\r", tail) == string::npos)
                        marker.clear();
                }
                continue;
            }
            if (std::regex_search(line, m, fence))
            {
                marker = m[1];
                continue;
            }
            for (std::sregex_iterator it(line.begin(), line.end(), anchor), end; it != end; ++it)
                headings.insert((*it)[1]);
            if (std::regex_search(line, m, heading))
            {
                auto title = std::regex_replace(m[1].str(), closing_hashes, "");
                title = std::regex_replace(title, label, "$1");
                title.erase(title.find_last_not_of(" \t\r") + 1);
                string stem;
                for (unsigned char c : title)
                    if (c == ' ')
                        stem += '-';
                    else if (std::isalnum(c) || c == '-' || c == '_' || c >= 128)
                        stem += static_cast<char>(std::tolower(c));
                string id = stem;
                for (int n = 1; !headings.insert(id).second; ++n)
                    id = stem + "-" + to_string(n);
            }
            line = std::regex_replace(line, code, "");
            for (std::sregex_iterator it(line.begin(), line.end(), link), end; it != end; ++it)
                links.emplace_back(number, (*it)[1].matched ? (*it)[1] : (*it)[2]);
            if (std::regex_search(line, m, definition))
                links.emplace_back(number, m[1]);
        }
    }
};
inline void links_check(Report& r, const fs::path& root, const Names& tracked)
{
    std::map<string, Markdown> pages;
    Names uncited;
    for (auto& file : tracked)
    {
        if (one(fs::path(file).extension().string(), {".md", ".MD", ".Md", ".mD"}) && fs::is_regular_file(root / file))
            pages.try_emplace(file, read(root / file));
        else if (file.starts_with("docs/benchmarks/"))
            uncited.insert(file);
    }
    static const std::regex external(R"(^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//))");
    for (auto& [page, doc] : pages)
        for (auto& [line, url] : doc.links)
        {
            if (std::regex_search(url, external))
                continue;
            auto fragment = url.find('#');
            auto raw = decode(url.substr(0, url.find_first_of("?#")));
            auto target = raw.empty()            ? root / page
                          : raw.starts_with('/') ? root / raw.substr(1)
                                                 : (root / page).parent_path() / raw;
            auto path = fs::weakly_canonical(target).lexically_relative(root).generic_string();
            auto anchor = fragment == string::npos ? "" : decode(url.substr(fragment + 1));
            auto location = page + ":" + to_string(line);
            if (path.empty() || path == ".." || path.starts_with("../") || !fs::exists(root / path))
                r.errors.push_back(location + " missing target " + url);
            else if (!anchor.empty() && one(fs::path(path).extension().string(), {".md", ".MD", ".Md", ".mD"}))
            {
                if (!pages.contains(path))
                    pages.try_emplace(path, read(root / path));
                if (!pages.at(path).headings.contains(anchor))
                    r.errors.push_back(location + " missing heading " + url);
            }
            else
                uncited.erase(path);
        }
    for (auto& path : uncited)
        r.errors.push_back("Uncited benchmark file " + path);
}
} // namespace audit
