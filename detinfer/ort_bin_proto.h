/*
 * ort_bin_proto.h - Fixed-layout binary IPC protocol v1 + v2 between C++ runtimes
 * (detinfer / libladecide) and pure-C ort_c_worker.
 *
 * v1 (ORT_BIN_VERSION = 1): legacy scalar/float, Laya 5-tensor, and float SHM.
 * v2 (ORT_BIN_VERSION_2 = 2): generalized N-tensor & batched [B, ...] envelope.
 *
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#ifndef QNX_ORT_BIN_PROTO_H
#define QNX_ORT_BIN_PROTO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ORT_BIN_MAGIC     0x4F525431u /* "ORT1" */
#define ORT_BIN_VERSION   1u
#define ORT_BIN_VERSION_2 2u

#define ORT_BIN_CMD_INFER_FLOAT     1u
#define ORT_BIN_CMD_INFER_LAYA      2u
#define ORT_BIN_CMD_INFER_SHM       3u
#define ORT_BIN_CMD_INFER_TENSORS   4u
#define ORT_BIN_CMD_INFER_BATCH_IDS 5u
#define ORT_BIN_CMD_INFER_SHM_V2    6u
#define ORT_BIN_CMD_QUIT            9u

#define ORT_SHM_MAX_FLOATS      16384u
#define ORT_SHM_V2_MAX_BYTES    (1024u * 1024u)

#define ORT_BIN_MAX_V2_TENSORS  8u
#define ORT_BIN_MAX_V2_BYTES    (4u * 1024u * 1024u)

#define ORT_BIN_DTYPE_FLOAT32   1u
#define ORT_BIN_DTYPE_FLOAT16   2u
#define ORT_BIN_DTYPE_INT64     3u
#define ORT_BIN_DTYPE_INT32     4u
#define ORT_BIN_DTYPE_UINT8     5u
#define ORT_BIN_DTYPE_BOOL      6u

#define ORT_BIN_STATUS_OK          0u
#define ORT_BIN_STATUS_BAD_REQ     1u
#define ORT_BIN_STATUS_INFER_FAIL  2u

/* Common 8-byte prefix shared by v1 and v2 headers */
typedef struct OrtBinPreamble {
    uint32_t magic;
    uint16_t version;
    uint16_t cmd;
} OrtBinPreamble;

/* v1 request/response headers (preserved 100% ABI-compatible) */
typedef struct OrtBinReqHdr {
    uint32_t magic;
    uint16_t version;
    uint16_t cmd;
    uint32_t qtype;
    uint32_t k;
    uint32_t count;
} OrtBinReqHdr;

typedef struct OrtBinRespHdr {
    uint32_t magic;
    uint16_t version;
    uint16_t status;
    uint32_t count;
} OrtBinRespHdr;

/* v2 dynamic multi-tensor descriptor + headers */
typedef struct OrtTensorDesc {
    char name[48];
    uint32_t dtype;
    uint32_t rank;
    int64_t dims[4];
    uint64_t byte_len;
} OrtTensorDesc;

typedef struct OrtBinV2ReqHdr {
    uint32_t magic;
    uint16_t version;
    uint16_t cmd;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t flags;
} OrtBinV2ReqHdr;

typedef struct OrtBinV2RespHdr {
    uint32_t magic;
    uint16_t version;
    uint16_t status;
    uint32_t num_outputs;
    uint32_t total_floats;
} OrtBinV2RespHdr;

/* v2 POSIX shm_open envelope for zero-copy multi-tensor / >4 KiB decision payloads */
typedef struct OrtShmArenaV2Hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t seq;
    uint32_t payload_bytes;
} OrtShmArenaV2Hdr;

#ifdef __cplusplus
}
#endif

#endif /* QNX_ORT_BIN_PROTO_H */
