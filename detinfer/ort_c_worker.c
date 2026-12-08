/*
 * ort_c_worker.c - Pure-C ONNX Runtime 1.24.4 inference worker for QNX 8.0.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 *
 * Compiled with `qcc` (no C++ stdlib) to avoid libc++.so.1 vs libstdc++/libc++.so.2
 * ABI collisions with C++17 services (detinfer, ladecided, tollgated).
 *
 * Supports:
 *   - Default stdin text mode (`ort_c_worker <model.onnx>`)
 *   - Laya stdin text mode (`ort_c_worker --laya <model_fp16.onnx>`)
 *   - Binary pipe mode v1 (`ORT_BIN_CMD_INFER_FLOAT`, `INFER_LAYA`, `INFER_SHM`)
 *   - Binary pipe mode v2 (`ORT_BIN_CMD_INFER_TENSORS`, `INFER_BATCH_IDS`) for
 *     arbitrary multi-tensor / batched graphs (SeqCls, PointerHead, Laya batch)
 */

#include <onnxruntime_c_api.h>
#include "ort_bin_proto.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define MAX_FEATURES 64
#define MAX_SEQ_LEN  512
#define MAX_MARKERS  32

static int read_complete_line(char* buf, size_t cap) {
    if (fgets(buf, (int)cap, stdin) == NULL) return 0;
    const size_t len = strlen(buf);
    if (len == cap - 1 && buf[len - 1] != '\n') {
        int ch;
        while ((ch = fgetc(stdin)) != '\n' && ch != EOF) {}
        return -1;
    }
    return 1;
}

static const char* skip_ws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    return p;
}

static float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)(h & 0x7C00u) >> 10;
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t f_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f_bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    memcpy(&out, &f_bits, sizeof(out));
    return out;
}

static int parse_floats(const char* line, float* out, size_t max_n, size_t* count_out) {
    size_t n = 0;
    const char* p = line;
    for (;;) {
        p = skip_ws(p);
        if (!*p) break;
        if (n >= max_n) return -2;
        char* end = NULL;
        errno = 0;
        float val = strtof(p, &end);
        if (end == p || errno == ERANGE || !isfinite(val)) return -1;
        out[n++] = val;
        p = end;
    }
    *count_out = n;
    return (n > 0) ? 0 : -1;
}

static int extract_tensor_floats(const OrtApi* api,
                                 OrtValue* val,
                                 size_t min_elem,
                                 float* out_vals,
                                 size_t max_elem,
                                 size_t* out_count) {
    if (!val) return -1;
    OrtTensorTypeAndShapeInfo* info = NULL;
    if (api->GetTensorTypeAndShape(val, &info) != NULL || !info) return -1;

    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (api->GetTensorElementType(info, &dtype) != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(info);
        return -1;
    }

    size_t n_elem = 0;
    if (api->GetTensorShapeElementCount(info, &n_elem) != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(info);
        return -1;
    }
    api->ReleaseTensorTypeAndShapeInfo(info);

    if (n_elem < min_elem || n_elem > max_elem) return -1;

    void* raw = NULL;
    if (api->GetTensorMutableData(val, &raw) != NULL || !raw) return -1;

    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const float* fp = (const float*)raw;
        for (size_t i = 0; i < n_elem; ++i) {
            if (!isfinite(fp[i])) return -1;
            out_vals[i] = fp[i];
        }
    } else if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const uint16_t* hp = (const uint16_t*)raw;
        for (size_t i = 0; i < n_elem; ++i) {
            const float v = half_to_float(hp[i]);
            if (!isfinite(v)) return -1;
            out_vals[i] = v;
        }
    } else {
        return -1;
    }

    *out_count = n_elem;
    return 0;
}

static int bin_read_exact(int fd, void* dst, size_t n) {
    uint8_t* p = (uint8_t*)dst;
    size_t off = 0;
    while (off < n) {
        const ssize_t r = read(fd, p + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return (off == 0) ? 0 : -1;
        off += (size_t)r;
    }
    return 1;
}

static int bin_write_exact(int fd, const void* src, size_t n) {
    const uint8_t* p = (const uint8_t*)src;
    size_t off = 0;
    while (off < n) {
        const ssize_t w = write(fd, p + off, n - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static void bin_drain(int fd, size_t n) {
    uint8_t scratch[256];
    while (n > 0) {
        size_t chunk = n < sizeof(scratch) ? n : sizeof(scratch);
        if (bin_read_exact(fd, scratch, chunk) <= 0) break;
        n -= chunk;
    }
}

static ONNXTensorElementDataType map_ort_dtype(uint32_t d, size_t* elem_size_out) {
    switch (d) {
        case ORT_BIN_DTYPE_FLOAT32: *elem_size_out = sizeof(float);    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        case ORT_BIN_DTYPE_FLOAT16: *elem_size_out = sizeof(uint16_t); return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        case ORT_BIN_DTYPE_INT64:   *elem_size_out = sizeof(int64_t);  return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        case ORT_BIN_DTYPE_INT32:   *elem_size_out = sizeof(int32_t);  return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        case ORT_BIN_DTYPE_UINT8:   *elem_size_out = sizeof(uint8_t);  return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        case ORT_BIN_DTYPE_BOOL:    *elem_size_out = sizeof(uint8_t);  return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
        default:                    *elem_size_out = 0;                return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
}

static int exec_float_infer(const OrtApi* api,
                            OrtSession* sess,
                            OrtMemoryInfo* mem,
                            const char* in_name,
                            const char* out_name,
                            float* in_buf,
                            size_t n,
                            float* out_vals,
                            size_t* out_n,
                            char* err_buf,
                            size_t err_cap) {
    int64_t in_shape[2] = {1, (int64_t)n};
    const char* in_names[1] = {in_name};
    const char* out_names[1] = {out_name};
    OrtValue* in_t = NULL;
    OrtValue* out_t = NULL;

    OrtStatus* st1 = api->CreateTensorWithDataAsOrtValue(
        mem, in_buf, n * sizeof(float), in_shape, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t);
    if (st1) {
        snprintf(err_buf, err_cap, "tensor_create");
        api->ReleaseStatus(st1);
        if (in_t) api->ReleaseValue(in_t);
        return -1;
    }

    OrtStatus* st_run = api->Run(sess, NULL, in_names, (const OrtValue* const*)&in_t, 1, out_names, 1, &out_t);
    api->ReleaseValue(in_t);
    if (st_run) {
        snprintf(err_buf, err_cap, "%s", api->GetErrorMessage(st_run));
        api->ReleaseStatus(st_run);
        return -1;
    }

    const int ext = extract_tensor_floats(api, out_t, 1, out_vals, MAX_FEATURES, out_n);
    api->ReleaseValue(out_t);
    if (ext != 0) {
        snprintf(err_buf, err_cap, "output_tensor_invalid");
        return -1;
    }
    return 0;
}

static int exec_laya_infer(const OrtApi* api,
                           OrtSession* sess,
                           OrtMemoryInfo* mem,
                           int64_t qtype_val,
                           size_t k,
                           int64_t* mpos,
                           size_t seq_len,
                           int64_t* ids,
                           float* logits,
                           char* err_buf,
                           size_t err_cap) {
    int64_t mask[MAX_SEQ_LEN];
    uint8_t mmask[MAX_MARKERS];
    for (size_t i = 0; i < seq_len; ++i) {
        mask[i] = (ids[i] != 0 && ids[i] != 50283) ? 1 : 0;
    }
    for (size_t i = 0; i < k; ++i) {
        if (mpos[i] < 0 || (size_t)mpos[i] >= seq_len) {
            snprintf(err_buf, err_cap, "marker_oob");
            return -1;
        }
        mmask[i] = 1;
    }

    const char* in_names[5] = {"input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"};
    const char* out_names[1] = {"logits"};
    int64_t s1l[2] = {1, (int64_t)seq_len};
    int64_t s1k[2] = {1, (int64_t)k};
    int64_t s1[1] = {1};
    OrtValue* vals[5] = {NULL, NULL, NULL, NULL, NULL};

    if (api->CreateTensorWithDataAsOrtValue(mem, ids, seq_len * sizeof(int64_t), s1l, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[0]) ||
        api->CreateTensorWithDataAsOrtValue(mem, mask, seq_len * sizeof(int64_t), s1l, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[1]) ||
        api->CreateTensorWithDataAsOrtValue(mem, mpos, k * sizeof(int64_t), s1k, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[2]) ||
        api->CreateTensorWithDataAsOrtValue(mem, mmask, k * sizeof(uint8_t), s1k, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &vals[3]) ||
        api->CreateTensorWithDataAsOrtValue(mem, &qtype_val, sizeof(int64_t), s1, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[4])) {
        for (int i = 0; i < 5; ++i) {
            if (vals[i]) api->ReleaseValue(vals[i]);
        }
        snprintf(err_buf, err_cap, "tensor_create");
        return -1;
    }

    OrtValue* out_val = NULL;
    OrtStatus* st_run = api->Run(sess, NULL, in_names, (const OrtValue* const*)vals, 5, out_names, 1, &out_val);
    for (int i = 0; i < 5; ++i) api->ReleaseValue(vals[i]);

    if (st_run) {
        snprintf(err_buf, err_cap, "%s", api->GetErrorMessage(st_run));
        api->ReleaseStatus(st_run);
        return -1;
    }

    size_t out_n = 0;
    const int ext = extract_tensor_floats(api, out_val, k, logits, k, &out_n);
    api->ReleaseValue(out_val);
    if (ext != 0) {
        snprintf(err_buf, err_cap, "output_tensor_invalid");
        return -1;
    }
    return 0;
}

static int exec_v2_tensors(const OrtApi* api,
                           OrtSession* sess,
                           OrtMemoryInfo* mem,
                           const char* default_out_name,
                           uint32_t num_inputs,
                           const OrtTensorDesc* descs,
                           uint8_t** bufs,
                           float* out_vals,
                           size_t max_out_floats,
                           size_t* out_count) {
    const char* in_names[ORT_BIN_MAX_V2_TENSORS];
    OrtValue* vals[ORT_BIN_MAX_V2_TENSORS];
    memset(vals, 0, sizeof(vals));

    for (uint32_t i = 0; i < num_inputs; ++i) {
        in_names[i] = descs[i].name;
        if (descs[i].rank == 0 || descs[i].rank > 4) return -1;
        size_t elem_sz = 0;
        const ONNXTensorElementDataType ort_dt = map_ort_dtype(descs[i].dtype, &elem_sz);
        if (ort_dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED || elem_sz == 0) return -1;

        uint64_t expected_elems = 1;
        for (uint32_t d = 0; d < descs[i].rank; ++d) {
            if (descs[i].dims[d] <= 0) return -1;
            expected_elems *= (uint64_t)descs[i].dims[d];
        }
        if (expected_elems * (uint64_t)elem_sz != descs[i].byte_len) return -1;

        OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem, bufs[i], (size_t)descs[i].byte_len,
            descs[i].dims, (size_t)descs[i].rank, ort_dt, &vals[i]);
        if (st) {
            api->ReleaseStatus(st);
            for (uint32_t k = 0; k <= i; ++k) {
                if (vals[k]) api->ReleaseValue(vals[k]);
            }
            return -1;
        }
    }

    const char* out_names[1] = {default_out_name ? default_out_name : "logits"};
    OrtValue* out_val = NULL;
    OrtStatus* st_run = api->Run(sess, NULL, in_names, (const OrtValue* const*)vals,
                                 (size_t)num_inputs, out_names, 1, &out_val);
    for (uint32_t i = 0; i < num_inputs; ++i) {
        if (vals[i]) api->ReleaseValue(vals[i]);
    }
    if (st_run) {
        api->ReleaseStatus(st_run);
        return -1;
    }

    const int ext = extract_tensor_floats(api, out_val, 1, out_vals, max_out_floats, out_count);
    api->ReleaseValue(out_val);
    return ext;
}

static int run_binary_loop(const OrtApi* api,
                           OrtSession* sess,
                           OrtMemoryInfo* mem,
                           int laya_mode,
                           const char* dyn_in_name,
                           const char* dyn_out_name,
                           const float* shm_ptr,
                           size_t shm_cap) {
    float in_buf[MAX_FEATURES];
    float out_vals[4096];
    int64_t ids[MAX_SEQ_LEN];
    int64_t mpos[MAX_MARKERS];
    float logits[MAX_MARKERS];
    char err_buf[256];

    for (;;) {
        OrtBinPreamble pre;
        const int rr = bin_read_exact(STDIN_FILENO, &pre, sizeof(pre));
        if (rr == 0) return 0;
        if (rr < 0) return 1;

        if (pre.magic != ORT_BIN_MAGIC) {
            OrtBinRespHdr err_resp = {ORT_BIN_MAGIC, ORT_BIN_VERSION, ORT_BIN_STATUS_BAD_REQ, 0};
            (void)bin_write_exact(STDOUT_FILENO, &err_resp, sizeof(err_resp));
            return 1;
        }

        if (pre.version == ORT_BIN_VERSION_2) {
            OrtBinV2ReqHdr req2;
            memcpy(&req2, &pre, sizeof(pre));
            if (bin_read_exact(STDIN_FILENO, ((uint8_t*)&req2) + sizeof(pre),
                               sizeof(req2) - sizeof(pre)) <= 0) {
                return 1;
            }
            OrtBinV2RespHdr resp2;
            resp2.magic = ORT_BIN_MAGIC;
            resp2.version = ORT_BIN_VERSION_2;
            resp2.status = ORT_BIN_STATUS_BAD_REQ;
            resp2.num_outputs = 0;
            resp2.total_floats = 0;

            if (req2.cmd == ORT_BIN_CMD_QUIT) {
                resp2.status = ORT_BIN_STATUS_OK;
                (void)bin_write_exact(STDOUT_FILENO, &resp2, sizeof(resp2));
                return 0;
            }
            if ((req2.cmd != ORT_BIN_CMD_INFER_TENSORS && req2.cmd != ORT_BIN_CMD_INFER_BATCH_IDS) ||
                req2.num_inputs == 0 || req2.num_inputs > ORT_BIN_MAX_V2_TENSORS) {
                (void)bin_write_exact(STDOUT_FILENO, &resp2, sizeof(resp2));
                return 1;
            }

            OrtTensorDesc descs[ORT_BIN_MAX_V2_TENSORS];
            if (bin_read_exact(STDIN_FILENO, descs, req2.num_inputs * sizeof(OrtTensorDesc)) <= 0) {
                return 1;
            }

            uint8_t* bufs[ORT_BIN_MAX_V2_TENSORS];
            memset(bufs, 0, sizeof(bufs));
            uint64_t total_bytes = 0;
            int alloc_fail = 0;
            for (uint32_t i = 0; i < req2.num_inputs; ++i) {
                descs[i].name[sizeof(descs[i].name) - 1] = '\0';
                total_bytes += descs[i].byte_len;
                if (descs[i].byte_len == 0 || total_bytes > ORT_BIN_MAX_V2_BYTES) {
                    alloc_fail = 1;
                    break;
                }
                bufs[i] = (uint8_t*)malloc((size_t)descs[i].byte_len);
                if (!bufs[i] || bin_read_exact(STDIN_FILENO, bufs[i], (size_t)descs[i].byte_len) <= 0) {
                    alloc_fail = 1;
                    break;
                }
            }

            if (alloc_fail) {
                for (uint32_t i = 0; i < req2.num_inputs; ++i) free(bufs[i]);
                (void)bin_write_exact(STDOUT_FILENO, &resp2, sizeof(resp2));
                return 1;
            }

            size_t out_n = 0;
            const int rc_v2 = exec_v2_tensors(api, sess, mem, dyn_out_name, req2.num_inputs,
                                              descs, bufs, out_vals, 4096, &out_n);
            for (uint32_t i = 0; i < req2.num_inputs; ++i) free(bufs[i]);

            if (rc_v2 != 0) {
                resp2.status = ORT_BIN_STATUS_INFER_FAIL;
                (void)bin_write_exact(STDOUT_FILENO, &resp2, sizeof(resp2));
                continue;
            }

            resp2.status = ORT_BIN_STATUS_OK;
            resp2.num_outputs = 1;
            resp2.total_floats = (uint32_t)out_n;
            if (bin_write_exact(STDOUT_FILENO, &resp2, sizeof(resp2)) != 0) return 1;
            if (out_n > 0 && bin_write_exact(STDOUT_FILENO, out_vals, out_n * sizeof(float)) != 0) return 1;
            continue;
        }

        if (pre.version != ORT_BIN_VERSION) {
            OrtBinRespHdr err_resp = {ORT_BIN_MAGIC, ORT_BIN_VERSION, ORT_BIN_STATUS_BAD_REQ, 0};
            (void)bin_write_exact(STDOUT_FILENO, &err_resp, sizeof(err_resp));
            return 1;
        }

        OrtBinReqHdr req;
        memcpy(&req, &pre, sizeof(pre));
        if (bin_read_exact(STDIN_FILENO, ((uint8_t*)&req) + sizeof(pre),
                           sizeof(req) - sizeof(pre)) <= 0) {
            return 1;
        }

        OrtBinRespHdr resp;
        resp.magic = ORT_BIN_MAGIC;
        resp.version = ORT_BIN_VERSION;
        resp.status = ORT_BIN_STATUS_BAD_REQ;
        resp.count = 0;

        if (req.cmd == ORT_BIN_CMD_QUIT) {
            resp.status = ORT_BIN_STATUS_OK;
            (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
            return 0;
        }

        if (!laya_mode && req.cmd == ORT_BIN_CMD_INFER_SHM) {
            if (!shm_ptr || req.count == 0 || req.count > MAX_FEATURES || req.count > shm_cap) {
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            int finite_ok = 1;
            for (uint32_t i = 0; i < req.count; ++i) {
                if (!isfinite(shm_ptr[i])) { finite_ok = 0; break; }
                in_buf[i] = shm_ptr[i];
            }
            if (!finite_ok) {
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            size_t out_n = 0;
            if (exec_float_infer(api, sess, mem, dyn_in_name, dyn_out_name,
                                 in_buf, req.count, out_vals, &out_n,
                                 err_buf, sizeof(err_buf)) != 0) {
                resp.status = ORT_BIN_STATUS_INFER_FAIL;
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            resp.status = ORT_BIN_STATUS_OK;
            resp.count = (uint32_t)out_n;
            if (bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp)) != 0) return 1;
            if (out_n > 0 && bin_write_exact(STDOUT_FILENO, out_vals, out_n * sizeof(float)) != 0) return 1;
            continue;
        }

        if (!laya_mode && req.cmd == ORT_BIN_CMD_INFER_FLOAT) {
            if (req.count == 0 || req.count > MAX_FEATURES) {
                if (req.count > 0 && req.count <= 4096) bin_drain(STDIN_FILENO, req.count * sizeof(float));
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            if (bin_read_exact(STDIN_FILENO, in_buf, req.count * sizeof(float)) <= 0) return 1;
            int finite_ok = 1;
            for (uint32_t i = 0; i < req.count; ++i) {
                if (!isfinite(in_buf[i])) { finite_ok = 0; break; }
            }
            if (!finite_ok) {
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            size_t out_n = 0;
            if (exec_float_infer(api, sess, mem, dyn_in_name, dyn_out_name,
                                 in_buf, req.count, out_vals, &out_n,
                                 err_buf, sizeof(err_buf)) != 0) {
                resp.status = ORT_BIN_STATUS_INFER_FAIL;
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            resp.status = ORT_BIN_STATUS_OK;
            resp.count = (uint32_t)out_n;
            if (bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp)) != 0) return 1;
            if (out_n > 0 && bin_write_exact(STDOUT_FILENO, out_vals, out_n * sizeof(float)) != 0) return 1;
            continue;
        }

        if (laya_mode && req.cmd == ORT_BIN_CMD_INFER_LAYA) {
            if (req.k == 0 || req.k > MAX_MARKERS || req.count == 0 || req.count > MAX_SEQ_LEN) {
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                return 1;
            }
            if (bin_read_exact(STDIN_FILENO, mpos, req.k * sizeof(int64_t)) <= 0) return 1;
            if (bin_read_exact(STDIN_FILENO, ids, req.count * sizeof(int64_t)) <= 0) return 1;
            if (exec_laya_infer(api, sess, mem, (int64_t)req.qtype, req.k, mpos,
                                req.count, ids, logits, err_buf, sizeof(err_buf)) != 0) {
                resp.status = ORT_BIN_STATUS_INFER_FAIL;
                (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                continue;
            }
            resp.status = ORT_BIN_STATUS_OK;
            resp.count = req.k;
            if (bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp)) != 0) return 1;
            if (bin_write_exact(STDOUT_FILENO, logits, req.k * sizeof(float)) != 0) return 1;
            continue;
        }

        (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
    }
}

static int run_laya_loop(const OrtApi* api, OrtSession* sess, OrtMemoryInfo* mem) {
    int64_t ids[MAX_SEQ_LEN];
    int64_t mask[MAX_SEQ_LEN];
    int64_t mpos[MAX_MARKERS];
    uint8_t mmask[MAX_MARKERS];
    float logits[MAX_MARKERS];
    char line[16384];

    const char* in_names[5] = {"input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"};
    const char* out_names[1] = {"logits"};

    for (;;) {
        const int lr = read_complete_line(line, sizeof(line));
        if (lr == 0) break;
        if (lr < 0) {
            printf("ERR line_too_long\n");
            fflush(stdout);
            continue;
        }

        const char* p = line;
        char* end = NULL;
        errno = 0;
        long long qtype_ll = strtoll(p, &end, 10);
        if (end == p || errno == ERANGE) {
            printf("ERR bad_qtype\n");
            fflush(stdout);
            continue;
        }
        int64_t qtype_val = (int64_t)qtype_ll;
        p = end;

        errno = 0;
        long k_long = strtol(p, &end, 10);
        if (end == p || errno == ERANGE || k_long <= 0 || k_long > MAX_MARKERS) {
            printf("ERR bad_K\n");
            fflush(stdout);
            continue;
        }
        size_t k = (size_t)k_long;
        p = end;

        p = skip_ws(p);
        int bad_mpos = 0;
        for (size_t i = 0; i < k; ++i) {
            errno = 0;
            long long mp = strtoll(p, &end, 10);
            if (end == p || errno == ERANGE || mp < 0) { bad_mpos = 1; break; }
            mpos[i] = (int64_t)mp;
            mmask[i] = 1;
            if (i + 1 < k) {
                if (*end != ',') { bad_mpos = 1; break; }
                p = end + 1;
            } else {
                p = end;
            }
        }
        if (bad_mpos) { printf("ERR bad_mpos\n"); fflush(stdout); continue; }

        size_t seq_len = 0;
        int bad_ids = 0;
        for (;;) {
            p = skip_ws(p);
            if (!*p) break;
            if (seq_len >= MAX_SEQ_LEN) { bad_ids = 1; break; }
            errno = 0;
            long long tok_id = strtoll(p, &end, 10);
            if (end == p || errno == ERANGE || tok_id < 0) { bad_ids = 1; break; }
            ids[seq_len] = (int64_t)tok_id;
            mask[seq_len] = (ids[seq_len] != 0) ? 1 : 0;
            ++seq_len;
            p = end;
        }
        if (bad_ids || seq_len == 0) { printf("ERR bad_ids\n"); fflush(stdout); continue; }

        int mpos_oob = 0;
        for (size_t i = 0; i < k; ++i) {
            if ((size_t)mpos[i] >= seq_len) { mpos_oob = 1; break; }
        }
        if (mpos_oob) { printf("ERR marker_oob\n"); fflush(stdout); continue; }

        int64_t s1l[2] = {1, (int64_t)seq_len};
        int64_t s1k[2] = {1, (int64_t)k};
        int64_t s1[1] = {1};
        OrtValue* vals[5] = {NULL, NULL, NULL, NULL, NULL};

        if (api->CreateTensorWithDataAsOrtValue(mem, ids, seq_len * sizeof(int64_t), s1l, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[0]) ||
            api->CreateTensorWithDataAsOrtValue(mem, mask, seq_len * sizeof(int64_t), s1l, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[1]) ||
            api->CreateTensorWithDataAsOrtValue(mem, mpos, k * sizeof(int64_t), s1k, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[2]) ||
            api->CreateTensorWithDataAsOrtValue(mem, mmask, k * sizeof(uint8_t), s1k, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &vals[3]) ||
            api->CreateTensorWithDataAsOrtValue(mem, &qtype_val, sizeof(int64_t), s1, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &vals[4])) {
            for (int i = 0; i < 5; ++i) if (vals[i]) api->ReleaseValue(vals[i]);
            printf("ERR tensor_create\n");
            fflush(stdout);
            continue;
        }

        OrtValue* out_val = NULL;
        OrtStatus* st_run = api->Run(sess, NULL, in_names, (const OrtValue* const*)vals, 5, out_names, 1, &out_val);
        for (int i = 0; i < 5; ++i) api->ReleaseValue(vals[i]);

        if (st_run) {
            printf("ERR %s\n", api->GetErrorMessage(st_run));
            api->ReleaseStatus(st_run);
        } else {
            size_t out_n = 0;
            if (extract_tensor_floats(api, out_val, k, logits, k, &out_n) != 0) {
                printf("ERR output_tensor_invalid\n");
            } else {
                printf("OK");
                for (size_t i = 0; i < k; ++i) printf(" %.9g", logits[i]);
                printf("\n");
            }
            api->ReleaseValue(out_val);
        }
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char* argv[]) {
    int laya_mode = 0;
    int binary_mode = 0;
    const char* shm_name = NULL;
    const char* model_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--laya") == 0) {
            laya_mode = 1;
        } else if (strcmp(argv[i], "--binary") == 0) {
            binary_mode = 1;
        } else if (strcmp(argv[i], "--shm") == 0 && i + 1 < argc) {
            shm_name = argv[++i];
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Usage: %s [--laya] [--binary] [--shm <name>] <model.onnx>\n", argv[0]);
            return 2;
        } else if (!model_path) {
            model_path = argv[i];
        } else {
            fprintf(stderr, "Usage: %s [--laya] [--binary] [--shm <name>] <model.onnx>\n", argv[0]);
            return 2;
        }
    }
    if (!model_path) {
        fprintf(stderr, "Usage: %s [--laya] [--binary] [--shm <name>] <model.onnx>\n", argv[0]);
        return 2;
    }

    const float* shm_ptr = NULL;
    const size_t shm_bytes = (size_t)ORT_SHM_MAX_FLOATS * sizeof(float);
    if (shm_name && shm_name[0] == '/') {
        const int sfd = shm_open(shm_name, O_RDONLY, 0);
        if (sfd >= 0) {
            void* p = mmap(NULL, shm_bytes, PROT_READ, MAP_SHARED, sfd, 0);
            close(sfd);
            if (p != MAP_FAILED) shm_ptr = (const float*)p;
        }
    }

    int saved_stderr = -1;
    if (getenv("ORT_WORKER_VERBOSE") == NULL) {
        const int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            saved_stderr = dup(STDERR_FILENO);
            if (saved_stderr >= 0) {
                (void)dup2(devnull, STDERR_FILENO);
            }
            close(devnull);
        }
    }

    const OrtApiBase* api_base = OrtGetApiBase();
    const OrtApi* api = api_base ? api_base->GetApi(ORT_API_VERSION) : NULL;
    if (!api) {
        if (saved_stderr >= 0) { (void)dup2(saved_stderr, STDERR_FILENO); close(saved_stderr); saved_stderr = -1; }
        fprintf(stderr, "ERR OrtGetApiBase failed\n");
        return 1;
    }

    int rc = 1;
    OrtEnv* env = NULL;
    OrtSessionOptions* opts = NULL;
    OrtSession* sess = NULL;
    OrtMemoryInfo* mem = NULL;
    OrtAllocator* alloc = NULL;
    char* dyn_in_name = NULL;
    char* dyn_out_name = NULL;

    OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "ort_c_worker", &env);
    if (st) {
        if (saved_stderr >= 0) { (void)dup2(saved_stderr, STDERR_FILENO); close(saved_stderr); saved_stderr = -1; }
        fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        goto cleanup;
    }

    st = api->CreateSessionOptions(&opts);
    if (st) {
        if (saved_stderr >= 0) { (void)dup2(saved_stderr, STDERR_FILENO); close(saved_stderr); saved_stderr = -1; }
        fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        goto cleanup;
    }

    st = api->SetIntraOpNumThreads(opts, 1);
    if (st) {
        if (saved_stderr >= 0) { (void)dup2(saved_stderr, STDERR_FILENO); close(saved_stderr); saved_stderr = -1; }
        fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        goto cleanup;
    }

    st = api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
    if (st) {
        if (saved_stderr >= 0) { (void)dup2(saved_stderr, STDERR_FILENO); close(saved_stderr); saved_stderr = -1; }
        fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        goto cleanup;
    }

    st = api->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0");
    if (st) { api->ReleaseStatus(st); }

    st = api->CreateSession(env, model_path, opts, &sess);
    if (saved_stderr >= 0) {
        (void)dup2(saved_stderr, STDERR_FILENO);
        close(saved_stderr);
        saved_stderr = -1;
    }
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->GetAllocatorWithDefaultOptions(&alloc);
    if (!st && alloc) {
        size_t in_cnt = 0, out_cnt = 0;
        (void)api->SessionGetInputCount(sess, &in_cnt);
        (void)api->SessionGetOutputCount(sess, &out_cnt);
        if (in_cnt > 0) {
            OrtStatus* st_in = api->SessionGetInputName(sess, 0, alloc, &dyn_in_name);
            if (st_in) { api->ReleaseStatus(st_in); dyn_in_name = NULL; }
        }
        if (out_cnt > 0) {
            OrtStatus* st_out = api->SessionGetOutputName(sess, 0, alloc, &dyn_out_name);
            if (st_out) { api->ReleaseStatus(st_out); dyn_out_name = NULL; }
        }
    } else if (st) {
        api->ReleaseStatus(st);
    }

    printf("READY\n");
    fflush(stdout);

    if (binary_mode) {
        rc = run_binary_loop(api, sess, mem, laya_mode, dyn_in_name, dyn_out_name,
                             shm_ptr, shm_ptr ? (size_t)ORT_SHM_MAX_FLOATS : 0u);
    } else if (laya_mode) {
        rc = run_laya_loop(api, sess, mem);
    } else {
        float in_buf[MAX_FEATURES];
        float out_vals[MAX_FEATURES];
        char line[4096];
        const char* in_names[1] = {dyn_in_name ? dyn_in_name : "input"};
        const char* out_names[1] = {dyn_out_name ? dyn_out_name : "output"};

        for (;;) {
            const int lr = read_complete_line(line, sizeof(line));
            if (lr == 0) break;
            if (lr < 0) { printf("ERR line_too_long\n"); fflush(stdout); continue; }

            size_t n = 0;
            const int pf = parse_floats(line, in_buf, MAX_FEATURES, &n);
            if (pf == -2) { printf("ERR too_many_features\n"); fflush(stdout); continue; }
            if (pf != 0) { printf("ERR invalid_input\n"); fflush(stdout); continue; }

            int64_t in_shape[2] = {1, (int64_t)n};
            OrtValue* in_t = NULL;
            OrtValue* out_t = NULL;

            OrtStatus* st1 = api->CreateTensorWithDataAsOrtValue(
                mem, in_buf, n * sizeof(float), in_shape, 2,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t);
            if (st1) {
                api->ReleaseStatus(st1);
                if (in_t) api->ReleaseValue(in_t);
                printf("ERR tensor_create\n");
                fflush(stdout);
                continue;
            }

            OrtStatus* st_run = api->Run(sess, NULL, in_names, (const OrtValue* const*)&in_t, 1, out_names, 1, &out_t);
            api->ReleaseValue(in_t);

            if (st_run) {
                printf("ERR %s\n", api->GetErrorMessage(st_run));
                api->ReleaseStatus(st_run);
            } else {
                size_t out_n = 0;
                if (extract_tensor_floats(api, out_t, 1, out_vals, MAX_FEATURES, &out_n) != 0) {
                    printf("ERR output_tensor_invalid\n");
                } else {
                    printf("OK");
                    for (size_t i = 0; i < out_n; ++i) printf(" %.9g", out_vals[i]);
                    printf("\n");
                }
                api->ReleaseValue(out_t);
            }
            fflush(stdout);
        }
        rc = 0;
    }

cleanup:
    if (shm_ptr) (void)munmap((void*)shm_ptr, shm_bytes);
    if (alloc && dyn_in_name) (void)alloc->Free(alloc, dyn_in_name);
    if (alloc && dyn_out_name) (void)alloc->Free(alloc, dyn_out_name);
    if (mem) api->ReleaseMemoryInfo(mem);
    if (sess) api->ReleaseSession(sess);
    if (opts) api->ReleaseSessionOptions(opts);
    if (env) api->ReleaseEnv(env);
    return rc;
}
