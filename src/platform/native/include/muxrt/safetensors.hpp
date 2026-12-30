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
        HeaderKeys keys;
        if (!Json::sax_parse(raw, &keys)) throw std::runtime_error("invalid SafeTensors JSON");
        auto header = Json::parse(raw);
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
    // Some JSON callback parsers revisit all siblings on every object
    // close. Check decoded keys in a streaming pass instead. No duplicate
    // may silently replace a tensor or one of its nested fields.
    struct HeaderKeys final : Json::json_sax_t {
        std::vector<std::set<std::string>> objects;
        bool start_object(size_t) override { objects.emplace_back(); return true; }
        bool key(std::string& name) override {
            if (!objects.back().insert(name).second)
                throw std::runtime_error("duplicate SafeTensors key");
            return true;
        }
        bool end_object() override { objects.pop_back(); return true; }
        bool start_array(size_t) override { return true; }
        bool end_array() override { return true; }
        bool null() override { return true; }
        bool boolean(bool) override { return true; }
        bool number_integer(number_integer_t) override { return true; }
        bool number_unsigned(number_unsigned_t) override { return true; }
        bool number_float(number_float_t, const std::string&) override { return true; }
        bool string(std::string&) override { return true; }
        bool binary(binary_t&) override { return true; }
        bool parse_error(size_t, const std::string&, const Json::exception&) override { return false; }
    };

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
