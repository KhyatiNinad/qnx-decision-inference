/*
 * arena.cpp - Pre-allocated fixed-size arena allocator implementation.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "arena.h"

namespace detinfer {

ArenaAllocator::ArenaAllocator(std::size_t capacity_bytes)
    : buffer_(capacity_bytes, 0) {}

void* ArenaAllocator::allocate(std::size_t size, std::size_t alignment) {
    if (buffer_.empty()) {
        return nullptr;
    }
    if (size == 0) {
        size = 1;
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return nullptr;
    }

    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(buffer_.data());
    const std::uintptr_t current = base + offset_;
    const std::uintptr_t mask = static_cast<std::uintptr_t>(alignment - 1);
    const std::uintptr_t aligned = (current + mask) & ~mask;
    const std::size_t padding = static_cast<std::size_t>(aligned - current);

    if (padding > buffer_.size() - offset_) {
        return nullptr;
    }
    const std::size_t new_offset = offset_ + padding;
    if (size > buffer_.size() - new_offset) {
        return nullptr;
    }

    offset_ = new_offset + size;
    ++alloc_count_;
    if (offset_ > peak_used_) {
        peak_used_ = offset_;
    }
    return reinterpret_cast<void*>(aligned);
}

void ArenaAllocator::reset() noexcept {
    offset_ = 0;
    alloc_count_ = 0;
}

} // namespace detinfer
