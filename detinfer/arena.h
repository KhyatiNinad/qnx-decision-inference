/*
 * arena.h - Pre-allocated fixed-size arena allocator for deterministic inference.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace detinfer {

class ArenaAllocator {
public:
    explicit ArenaAllocator(std::size_t capacity_bytes);
    ~ArenaAllocator() = default;

    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    // Allocate `size` bytes aligned to `alignment` (must be power of 2).
    // Returns nullptr if capacity would be exceeded. Never calls malloc/new.
    void* allocate(std::size_t size, std::size_t alignment = alignof(std::max_align_t));

    // Typed array convenience helper.
    template <typename T>
    T* allocate_array(std::size_t count) {
        if (count > SIZE_MAX / sizeof(T)) {
            return nullptr;
        }
        return static_cast<T*>(allocate(count * sizeof(T), alignof(T)));
    }

    // Reset offset to zero without freeing backing memory.
    void reset() noexcept;

    std::size_t capacity() const noexcept { return buffer_.size(); }
    std::size_t used() const noexcept { return offset_; }
    std::size_t remaining() const noexcept { return buffer_.size() - offset_; }
    std::size_t alloc_count() const noexcept { return alloc_count_; }
    std::size_t peak_used() const noexcept { return peak_used_; }

private:
    std::vector<std::uint8_t> buffer_;
    std::size_t offset_ = 0;
    std::size_t alloc_count_ = 0;
    std::size_t peak_used_ = 0;
};

} // namespace detinfer
