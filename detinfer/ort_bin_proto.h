/*
 * ort_bin_proto.h - Fixed-layout binary IPC protocol between C++ runtimes
 * (detinfer / libladecide) and pure-C ort_c_worker.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#ifndef QNX_ORT_BIN_PROTO_H
#define QNX_ORT_BIN_PROTO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ORT_BIN_MAGIC   0x4F525431u /* "ORT1" */
#define ORT_BIN_VERSION 1u

#define ORT_BIN_CMD_INFER_FLOAT 1u
#define ORT_BIN_CMD_INFER_LAYA  2u
#define ORT_BIN_CMD_INFER_SHM   3u
#define ORT_BIN_CMD_QUIT        9u

#define ORT_SHM_MAX_FLOATS      16384u

#define ORT_BIN_STATUS_OK          0u
#define ORT_BIN_STATUS_BAD_REQ     1u
#define ORT_BIN_STATUS_INFER_FAIL  2u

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

#ifdef __cplusplus
}
#endif

#endif /* QNX_ORT_BIN_PROTO_H */
