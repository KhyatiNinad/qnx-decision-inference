/*
 * shm_tensor.h - POSIX / QNX shm_open zero-copy tensor region helper.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__unix__) || defined(__QNXNTO__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace detinfer {

class ShmTensorRegion {
public:
    ShmTensorRegion() = default;
    ~ShmTensorRegion() { close(); }

    ShmTensorRegion(const ShmTensorRegion&) = delete;
    ShmTensorRegion& operator=(const ShmTensorRegion&) = delete;

    bool create(const std::string& name, std::size_t float_capacity) {
        close();
        if (name.empty() || name[0] != '/' || float_capacity == 0) {
            return false;
        }
#if defined(__unix__) || defined(__QNXNTO__)
        const std::size_t bytes = float_capacity * sizeof(float);
        const int fd = ::shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0) return false;
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
            ::close(fd);
            (void)::shm_unlink(name.c_str());
            return false;
        }
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            (void)::shm_unlink(name.c_str());
            return false;
        }
        name_ = name;
        owner_ = true;
        capacity_ = float_capacity;
        bytes_ = bytes;
        ptr_ = static_cast<float*>(p);
        return true;
#else
        (void)name;
        (void)float_capacity;
        return false;
#endif
    }

    bool attach_readonly(const std::string& name, std::size_t float_capacity) {
        close();
        if (name.empty() || name[0] != '/' || float_capacity == 0) {
            return false;
        }
#if defined(__unix__) || defined(__QNXNTO__)
        const std::size_t bytes = float_capacity * sizeof(float);
        const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
        if (fd < 0) return false;
        void* p = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            return false;
        }
        name_ = name;
        owner_ = false;
        capacity_ = float_capacity;
        bytes_ = bytes;
        ptr_ = static_cast<float*>(p);
        return true;
#else
        (void)name;
        (void)float_capacity;
        return false;
#endif
    }

    void close() noexcept {
#if defined(__unix__) || defined(__QNXNTO__)
        if (ptr_ != nullptr && bytes_ > 0) {
            (void)::munmap(ptr_, bytes_);
        }
        if (owner_ && !name_.empty()) {
            (void)::shm_unlink(name_.c_str());
        }
#endif
        ptr_ = nullptr;
        bytes_ = 0;
        capacity_ = 0;
        owner_ = false;
        name_.clear();
    }

    float* data() noexcept { return ptr_; }
    const float* data() const noexcept { return ptr_; }
    std::size_t capacity() const noexcept { return capacity_; }
    const std::string& name() const noexcept { return name_; }
    bool is_open() const noexcept { return ptr_ != nullptr; }

private:
    std::string name_;
    float* ptr_{nullptr};
    std::size_t capacity_{0};
    std::size_t bytes_{0};
    bool owner_{false};
};

} // namespace detinfer
