#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <type_traits>

namespace muxrt::cuda {
// Linux worker-local timing hints. A checksum detects accidental damage.
// Always compare the entire provenance string, even when file names collide.
// The caller supplies the expected record length and validates values.
// No size or address from a file controls a destination allocation.
class TimingRecord {
    std::filesystem::path path;
    std::string key;
    uint64_t original=0;
    bool hit=false;

    static uint64_t checksum(const std::string& bytes) {
        uint64_t h=14695981039346656037ull;
        for (unsigned char c:bytes) h=(h^c)*1099511628211ull;
        return h;
    }

public:
    static std::string filename(const std::string& identity) {
        return std::to_string(checksum(identity))+".bin";
    }
    void bind(const std::filesystem::path& root,const std::string& identity) noexcept {
        path.clear();
        hit=false;
        if (root.empty() || identity.empty()) return;
        try {
            key=identity;
            path=root/"kernel-timings"/filename(key);
        } catch (...) { path.clear(); }
    }
    template<class T>
    bool read(std::vector<T>& rows) noexcept try {
        static_assert(std::is_trivially_copyable_v<T>);
        if (path.empty() || rows.empty() || rows.size()>(SIZE_MAX-key.size())/sizeof(T)) return false;
        const size_t size=rows.size()*sizeof(T);
        std::string bytes(key.size()+size,0);
        uint64_t digest=0;
        int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        if (fd<0) return false;
        struct stat st{};
        bool complete=fstat(fd,&st)==0 && S_ISREG(st.st_mode) &&
            size_t(st.st_size)==sizeof(digest)+bytes.size() &&
            ::read(fd,&digest,sizeof(digest))==sizeof(digest) &&
            ::read(fd,bytes.data(),bytes.size())==ssize_t(bytes.size());
        close(fd);
        if (!complete || bytes.compare(0,key.size(),key)!=0 || checksum(bytes)!=digest) return false;
        std::memcpy(rows.data(),bytes.data()+key.size(),size);
        original=digest;
        hit=true;
        return true;
    } catch (...) { return false; }

    template<class T>
    void publish(const std::vector<T>& rows) const noexcept try {
        static_assert(std::is_trivially_copyable_v<T>);
        if (path.empty() || rows.empty()) return;
        std::string bytes=key;
        bytes.append(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(T));
        const auto digest=checksum(bytes);
        if (hit && digest==original) return;
        std::filesystem::create_directories(path.parent_path());
        std::string tmp=path.string()+".XXXXXX";
        int fd=mkstemp(tmp.data());
        if (fd<0) return;
        bool complete=write(fd,&digest,sizeof(digest))==sizeof(digest) &&
                      write(fd,bytes.data(),bytes.size())==ssize_t(bytes.size());
        if (close(fd)!=0 || !complete || rename(tmp.c_str(),path.c_str())!=0)
            unlink(tmp.c_str());
    } catch (...) {} // Timing storage is optional.
};

template<class Table>
class KernelTimingFile {
    using Timing=typename Table::Timing;
    static_assert(sizeof(Timing)==4*(Table::variant_count+2));
    static constexpr size_t count=size_t(Table::bucket_count)*Table::site_count;
    Table* table=nullptr;
    TimingRecord file;
    bool hit=false;

public:
    KernelTimingFile()=default;
    KernelTimingFile(const KernelTimingFile&)=delete;
    KernelTimingFile& operator=(const KernelTimingFile&)=delete;
    // The table must outlive this object. No disk I/O in a request.
    ~KernelTimingFile() {
        try { if (table) file.publish(table->snapshot()); } catch (...) {} // best effort on worker exit
    }
    bool restored() const { return hit; }
    void attach(Table& target,const std::filesystem::path& root,const std::string& identity) noexcept {
        if (table || root.empty() || identity.empty()) return;
        try {
            auto key="muxrt-kernel-v1/"+std::to_string(Table::bucket_count)+"/"+
                std::to_string(Table::site_count)+"/"+std::to_string(Table::variant_count)+"/"+identity;
            file.bind(root,key);
            table=&target;
            std::vector<Timing> rows(count);
            hit=file.read(rows) && table->restore(rows);
        } catch (...) { table=nullptr; }
    }
};
} // namespace muxrt::cuda
