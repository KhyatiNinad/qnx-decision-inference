/*
 * ipc_v2.h - QNX Neutrino v1 + v2 IPC message envelopes for ladecided.
 * v1 (LayaIpcMsg): fixed 64-float feature risk scoring (100% ABI preserved).
 * v2 (LayaIpcMsgV2): typed JSON / >4 KiB shm_open multi-question /v1/systemone IPC.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstdint>

namespace laya {

constexpr std::uint32_t kLayaIpcV2Magic = 0x4C415932u; // "LAY2"
constexpr std::uint32_t kLayaIpcV2Version = 2u;
constexpr std::size_t kLayaIpcInlineMax = 4096u;

struct LayaIpcMsg {
    std::uint32_t version;
    std::uint32_t count;
    float features[64];
};

struct LayaIpcReply {
    std::uint32_t version;
    std::uint8_t allowed;
    std::uint8_t reserved[3];
    float raw_logit;
    float risk_score;
    char reason[64];
};

struct LayaIpcMsgV2 {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint8_t use_shm;
    std::uint8_t reserved[3];
    std::uint32_t payload_bytes;
    char shm_name[64];
    char inline_json[4096];
};

struct LayaIpcReplyV2 {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint8_t ok;
    std::uint8_t abstained;
    std::uint8_t reserved[2];
    std::uint32_t payload_bytes;
    char json_out[4096];
};

} // namespace laya
