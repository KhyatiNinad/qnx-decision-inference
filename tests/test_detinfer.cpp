/*
 * test_detinfer.cpp - Unit tests for ArenaAllocator and ChannelServer.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */

#include "../detinfer/arena.h"
#include "../detinfer/channel_server.h"
#include "../detinfer/shm_tensor.h"

#include <cstdint>
#include <iostream>
#include <unistd.h>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond "\n";    \
            return false;                                                                \
        }                                                                                \
    } while (0)

static bool test_arena_basic_and_alignment() {
    detinfer::ArenaAllocator arena(256);
    CHECK(arena.capacity() == 256);
    CHECK(arena.used() == 0);
    CHECK(arena.remaining() == 256);

    void* p1 = arena.allocate(1, 1);
    CHECK(p1 != nullptr);
    CHECK(arena.alloc_count() == 1);

    void* p2 = arena.allocate(16, 16);
    CHECK(p2 != nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(p2) % 16 == 0);
    CHECK(arena.alloc_count() == 2);

    float* arr = arena.allocate_array<float>(8);
    CHECK(arr != nullptr);
    for (int i = 0; i < 8; ++i) {
        arr[i] = static_cast<float>(i) * 0.5f;
    }
    CHECK(arr[4] == 2.0f);

    arena.reset();
    CHECK(arena.used() == 0);
    CHECK(arena.alloc_count() == 0);
    CHECK(arena.peak_used() > 0);
    return true;
}

static bool test_arena_overflow_and_zero_capacity() {
    detinfer::ArenaAllocator zero_arena(0);
    CHECK(zero_arena.capacity() == 0);
    CHECK(zero_arena.allocate(4, 4) == nullptr);

    detinfer::ArenaAllocator arena(64);
    void* ok = arena.allocate(64, 1);
    CHECK(ok != nullptr);
    void* oom = arena.allocate(1, 1);
    CHECK(oom == nullptr);

    // Invalid non-power-of-two alignment must also fail cleanly
    arena.reset();
    CHECK(arena.allocate(8, 3) == nullptr);
    return true;
}

static bool test_channel_server_roundtrip_and_errors() {
    detinfer::ArenaAllocator arena(4096);
    detinfer::ChannelServer server("test_detinfer_ch");

    const bool started = server.start([&arena](const detinfer::InferRequest& req) {
        arena.reset();
        detinfer::InferResponse resp;
        resp.request_id = req.request_id;
        if (req.inputs.empty()) {
            resp.ok = false;
            resp.status = 0;
            return resp;
        }
        float* buf = arena.allocate_array<float>(req.inputs.size());
        if (!buf) {
            resp.ok = false;
            return resp;
        }
        float sum = 0.0f;
        for (std::size_t i = 0; i < req.inputs.size(); ++i) {
            buf[i] = req.inputs[i] * 2.0f;
            sum += buf[i];
        }
        resp.outputs = {sum};
        resp.ok = true;
        resp.status = 1;
        return resp;
    });
    CHECK(started);
    CHECK(server.is_running());

    detinfer::InferRequest req1{42, 0, {1.0f, 2.5f, 3.5f}};
    auto resp1 = server.submit(req1);
    CHECK(resp1.ok);
    CHECK(resp1.status == 1);
    CHECK(resp1.request_id == 42);
    CHECK(resp1.outputs.size() == 1);
    CHECK(resp1.outputs[0] == 14.0f);
    CHECK(resp1.latency_us >= 0.0);

    // Determinism: identical request yields identical output
    auto resp2 = server.submit(req1);
    CHECK(resp2.ok);
    CHECK(resp2.outputs[0] == resp1.outputs[0]);

    // Handler failure propagates ok=false accurately
    detinfer::InferRequest empty_req{99, 0, {}};
    auto empty_resp = server.submit(empty_req);
    CHECK(!empty_resp.ok);

    // Oversized payload is rejected without silent truncation
    detinfer::InferRequest big_req{100, 0, std::vector<float>(detinfer::ChannelServer::kMaxPayload + 1, 1.0f)};
    auto big_resp = server.submit(big_req);
    CHECK(!big_resp.ok);
    CHECK(big_resp.status == 3);

    CHECK(server.processed_count() == 2);

    server.stop();
    CHECK(!server.is_running());
    CHECK(!server.submit(req1).ok);
    return true;
}

static bool test_shm_tensor_region() {
#if defined(__unix__) || defined(__QNXNTO__)
    const std::string shm_name = "/detinfer_unit_" + std::to_string(static_cast<long>(::getpid()));
    detinfer::ShmTensorRegion writer;
    CHECK(writer.create(shm_name, 16));
    CHECK(writer.is_open());
    for (std::size_t i = 0; i < 8; ++i) {
        writer.data()[i] = static_cast<float>(i) * 1.25f;
    }

    detinfer::ShmTensorRegion reader;
    CHECK(reader.attach_readonly(shm_name, 16));
    CHECK(reader.is_open());
    for (std::size_t i = 0; i < 8; ++i) {
        CHECK(reader.data()[i] == static_cast<float>(i) * 1.25f);
    }
    reader.close();
    writer.close();
#endif
    return true;
}

int main() {
    if (!test_arena_basic_and_alignment()) return 1;
    if (!test_arena_overflow_and_zero_capacity()) return 1;
    if (!test_channel_server_roundtrip_and_errors()) return 1;
    if (!test_shm_tensor_region()) return 1;
    std::cout << "[test_detinfer] ALL PASSED (4/4)\n";
    return 0;
}
