// Metadata only. Checkpoint adapters own naming, shape contracts and upload.
#pragma once

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace muxrt {
struct SafeTensorFile {
    using Json = nlohmann::json;
    struct Entry {
        std::string dtype;
        Json shape;
        size_t begin, bytes;
    };
    std::map<std::string, Entry> entries;
    size_t offset = 0, bytes = 0;

    SafeTensorFile() = default;
    SafeTensorFile(const std::filesystem::path& path, size_t header_limit, size_t alignment = 1) {
        auto length = std::filesystem::file_size(path);
        std::ifstream file(path, std::ios::binary);
        uint64_t n = 0;
        if (!file.read(reinterpret_cast<char*>(&n), 8) || !n || n > header_limit ||
            !alignment || n % alignment || n > length - 8)
            throw std::runtime_error("invalid SafeTensors header");
        offset = 8 + n;
        bytes = length - offset;
        std::string raw(n, ' ');
        if (!file.read(raw.data(), n)) throw std::runtime_error("truncated SafeTensors header");
        // A duplicate name must not silently replace a previously checked range.
        std::vector<std::set<std::string>> keys;
        auto header = Json::parse(raw, [&](int, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::object_start) keys.emplace_back();
            if (event == Json::parse_event_t::object_end) keys.pop_back();
            if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
                throw std::runtime_error("duplicate SafeTensors key");
            return true;
        });
        if (!header.is_object()) throw std::runtime_error("expected SafeTensors object");
        std::vector<std::pair<size_t, size_t>> spans;
        for (const auto& [name, item] : header.items()) {
            if (name == "__metadata__") continue;
            const auto& r = item.at("data_offsets");
            const auto& shape = item.at("shape");
            const auto dtype = item.at("dtype").get<std::string>();
            if (!r.is_array() || r.size() != 2 || !r[0].is_number_unsigned() ||
                !r[1].is_number_unsigned() || r[0] >= r[1] || r[1] > bytes || !shape.is_array())
                throw std::runtime_error("invalid tensor range " + name);
            size_t begin = r[0], end = r[1], size = element_bytes(dtype);
            for (const auto& dim : shape) {
                if (!dim.is_number_unsigned() || !dim.get<uint64_t>() || dim.get<uint64_t>() > (end-begin)/size)
                    throw std::runtime_error("invalid tensor shape " + name);
                size *= dim.get<uint64_t>();
            }
            if (size != end-begin) throw std::runtime_error("invalid tensor size " + name);
            spans.emplace_back(begin, end);
            entries.emplace(name, Entry{dtype, shape, begin, size});
        }
        std::sort(spans.begin(), spans.end());
        size_t cursor = 0;
        for (const auto& [begin, end] : spans) {
            if (begin != cursor) throw std::runtime_error("overlapping or incomplete tensor data");
            cursor = end;
        }
        if (cursor != bytes) throw std::runtime_error("unexpected trailing tensor data");
    }

    const Entry& expect(const std::string& name, const char* dtype, const Json& shape,
                        size_t alignment) const {
        const auto& entry = entries.at(name);
        if (entry.dtype != dtype || entry.shape != shape || !alignment || entry.begin % alignment)
            throw std::runtime_error("unexpected tensor layout " + name);
        return entry;
    }

private:
    static size_t element_bytes(const std::string& type) {
        if (type == "F16" || type == "BF16" || type == "I16" || type == "U16") return 2;
        if (type == "F32" || type == "I32" || type == "U32") return 4;
        if (type == "F64" || type == "I64" || type == "U64") return 8;
        if (type == "U8" || type == "I8" || type == "BOOL" || type == "F8_E4M3" ||
            type == "F8_E5M2" || type == "F8_E8M0") return 1;
        throw std::runtime_error("unsupported SafeTensors dtype " + type);
    }
};
} // namespace muxrt
