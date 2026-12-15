#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <string>

namespace muxrt::detail {
// Avoid the JSON lexer's byte-at-a-time string growth for large, plain
// attachments. Keep the standard parser for structure, escaping and UTF-8.
inline nlohmann::json parse_command(const std::string& line) {
    using Json = nlohmann::json;
    constexpr size_t threshold = 32768;
    if (line.size() < threshold || line.find('\\') != std::string::npos)
        return Json::parse(line);
    // Without escapes each pair of quotes delimits one complete string.
    // Only replace a value, never a key. The marker must be absent from the
    // rest of the frame so no other field can receive these bytes.
    constexpr auto marker = "__muxrt_plain_string__";
    size_t at = 0;
    while ((at = line.find('"', at)) != std::string::npos) {
        const auto start = at+1, end = line.find('"', start);
        if (end == std::string::npos) break;
        if (at && line[at-1] == ':' && end-start >= threshold) {
            auto compact = line.substr(0,start);
            compact.append(marker);
            compact.append(line,end);
            if (compact.find(marker) != start || compact.find(marker,start+1) != std::string::npos)
                break;
            if (!std::all_of(line.begin()+start,line.begin()+end,
                             [](unsigned char c){return c >= 32 && c < 127;}))
                break;
            return Json::parse(compact, [&](int, Json::parse_event_t event, Json& value) {
                if (event == Json::parse_event_t::value && value == marker)
                    value = line.substr(start,end-start);
                return true;
            });
        }
        at = end+1;
    }
    return Json::parse(line);
}
}
