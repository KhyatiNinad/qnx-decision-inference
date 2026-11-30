/*
 * ort_c_worker.c - Pure-C ONNX Runtime 1.24.4 inference worker for QNX 8.0.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 *
 * Compiled with `qcc` (no C++ stdlib) to avoid libc++.so.1 vs libstdc++/libc++.so.2
 * ABI collisions with C++17 services (detinfer, ladecided, tollgated).
 *
 * Protocol (line-based stdin/stdout):
 *   Default mode (`ort_c_worker <model.onnx>`):
 *     stdin:  space-separated float32 features per line (up to 64 floats)
 *     stdout: "OK <val_0> [val_1 ...]\n" or "ERR <message>\n"
 *   Laya mode (`ort_c_worker --laya <model_fp16.onnx>`):
 *     stdin:  "<qtype> <K> <mpos_0,mpos_1,...> <id_0> <id_1> ... <id_L>\n"
 *     stdout: "OK <logit_0> <logit_1> ...\n" or "ERR <message>\n"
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
    if (fgets(buf, (int)cap, stdin) == NULL) {
        return 0; /* EOF or read error */
    }
    const size_t len = strlen(buf);
    if (len == cap - 1 && buf[len - 1] != '\n') {
        int ch;
        while ((ch = fgetc(stdin)) != '\n' && ch != EOF) {
        }
        return -1; /* line_too_long */
    }
    return 1;
}

static const char* skip_ws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
        ++p;
    }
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
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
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
        if (!*p) {
            break;
        }
        if (n >= max_n) {
            return -2; /* too_many_features */
        }
        char* end = NULL;
        errno = 0;
        float val = strtof(p, &end);
        if (end == p || errno == ERANGE || !isfinite(val)) {
            return -1;
        }
        out[n++] = val;
        p = end;
    }
    *count_out = n;
    return n > 0 ? 0 : -1;
}

static int extract_tensor_floats(const OrtApi* api,
                                 OrtValue* val,
                                 size_t expected_min,
                                 float* out_floats,
                                 size_t max_out,
                                 size_t* out_count) {
    OrtTensorTypeAndShapeInfo* info = NULL;
    OrtStatus* st = api->GetTensorTypeAndShape(val, &info);
    if (st) {
        api->ReleaseStatus(st);
        return -1;
    }

    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    st = api->GetTensorElementType(info, &elem_type);
    if (st) {
        api->ReleaseStatus(st);
        api->ReleaseTensorTypeAndShapeInfo(info);
        return -1;
    }

    size_t elem_count = 0;
    st = api->GetTensorShapeElementCount(info, &elem_count);
    api->ReleaseTensorTypeAndShapeInfo(info);
    if (st || elem_count < expected_min || elem_count == 0) {
        if (st) api->ReleaseStatus(st);
        return -1;
    }

    void* raw_data = NULL;
    st = api->GetTensorMutableData(val, &raw_data);
    if (st || !raw_data) {
        if (st) api->ReleaseStatus(st);
        return -1;
    }

    const size_t n = (elem_count < max_out) ? elem_count : max_out;
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const float* fp = (const float*)raw_data;
        for (size_t i = 0; i < n; ++i) {
            if (!isfinite(fp[i])) return -1;
            out_floats[i] = fp[i];
        }
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const uint16_t* hp = (const uint16_t*)raw_data;
        for (size_t i = 0; i < n; ++i) {
            const float f = half_to_float(hp[i]);
            if (!isfinite(f)) return -1;
            out_floats[i] = f;
        }
    } else {
        return -1;
    }

    *out_count = n;
    return 0;
}

static int bin_read_exact(int fd, void* dst, size_t n) {
    uint8_t* p = (uint8_t*)dst;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return (got == 0) ? 0 : -1;
        got += (size_t)r;
    }
    return 1;
}

static int bin_write_exact(int fd, const void* src, size_t n) {
    const uint8_t* p = (const uint8_t*)src;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, p + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        sent += (size_t)w;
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

static int run_binary_loop(const OrtApi* api,
                           OrtSession* sess,
                           OrtMemoryInfo* mem,
                           int laya_mode,
                           const char* dyn_in_name,
                           const char* dyn_out_name,
                           const float* shm_ptr,
                           size_t shm_cap) {
    float in_buf[MAX_FEATURES];
    float out_vals[MAX_FEATURES];
    int64_t ids[MAX_SEQ_LEN];
    int64_t mpos[MAX_MARKERS];
    float logits[MAX_MARKERS];
    char err_buf[256];

    for (;;) {
        OrtBinReqHdr req;
        const int rr = bin_read_exact(STDIN_FILENO, &req, sizeof(req));
        if (rr == 0) return 0;
        if (rr < 0) return 1;

        OrtBinRespHdr resp;
        resp.magic = ORT_BIN_MAGIC;
        resp.version = ORT_BIN_VERSION;
        resp.status = ORT_BIN_STATUS_BAD_REQ;
        resp.count = 0;

        if (req.magic != ORT_BIN_MAGIC || req.version != ORT_BIN_VERSION) {
            (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
            return 1;
        }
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
            for (uint32_t i = 0; i < req.count; ++i) {
                if (!isfinite(shm_ptr[i])) {
                    (void)bin_write_exact(STDOUT_FILENO, &resp, sizeof(resp));
                    goto next_req;
                }
                in_buf[i] = shm_ptr[i];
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
        next_req:;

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
            if (end == p || errno == ERANGE || mp < 0) {
                bad_mpos = 1;
                break;
            }
            mpos[i] = (int64_t)mp;
            mmask[i] = 1;
            if (i + 1 < k) {
                if (*end != ',') {
                    bad_mpos = 1;
                    break;
                }
                p = end + 1;
            } else {
                p = end;
            }
        }
        if (bad_mpos) {
            printf("ERR bad_mpos\n");
            fflush(stdout);
            continue;
        }

        size_t seq_len = 0;
        int bad_ids = 0;
        for (;;) {
            p = skip_ws(p);
            if (!*p) break;
            if (seq_len >= MAX_SEQ_LEN) {
                bad_ids = 1;
                break;
            }
            errno = 0;
            long long tok_id = strtoll(p, &end, 10);
            if (end == p || errno == ERANGE || tok_id < 0) {
                bad_ids = 1;
                break;
            }
            ids[seq_len] = (int64_t)tok_id;
            mask[seq_len] = (ids[seq_len] != 0) ? 1 : 0;
            ++seq_len;
            p = end;
        }
        if (bad_ids || seq_len == 0) {
            printf("ERR bad_ids\n");
            fflush(stdout);
            continue;
        }

        int mpos_oob = 0;
        for (size_t i = 0; i < k; ++i) {
            if ((size_t)mpos[i] >= seq_len) {
                mpos_oob = 1;
                break;
            }
        }
        if (mpos_oob) {
            printf("ERR marker_oob\n");
            fflush(stdout);
            continue;
        }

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
            printf("ERR tensor_create\n");
            fflush(stdout);
            continue;
        }

        OrtValue* out_val = NULL;
        OrtStatus* st_run = api->Run(sess, NULL, in_names, (const OrtValue* const*)vals, 5, out_names, 1, &out_val);
        for (int i = 0; i < 5; ++i) {
            api->ReleaseValue(vals[i]);
        }

        if (st_run) {
            printf("ERR %s\n", api->GetErrorMessage(st_run));
            api->ReleaseStatus(st_run);
        } else {
            size_t out_n = 0;
            if (extract_tensor_floats(api, out_val, k, logits, k, &out_n) != 0) {
                printf("ERR output_tensor_invalid\n");
            } else {
                printf("OK");
                for (size_t i = 0; i < k; ++i) {
                    printf(" %.9g", logits[i]);
                }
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
            if (p != MAP_FAILED) {
                shm_ptr = (const float*)p;
            }
        }
    }

    const OrtApiBase* api_base = OrtGetApiBase();
    const OrtApi* api = api_base ? api_base->GetApi(ORT_API_VERSION) : NULL;
    if (!api) {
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
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->CreateSessionOptions(&opts);
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->SetIntraOpNumThreads(opts, 1);
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0");
    if (st) { api->ReleaseStatus(st); /* optional on older builds */ }

    st = api->CreateSession(env, model_path, opts, &sess);
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
    if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }

    if (!laya_mode) {
        st = api->GetAllocatorWithDefaultOptions(&alloc);
        if (st || !alloc) {
            if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); }
            goto cleanup;
        }
        st = api->SessionGetInputName(sess, 0, alloc, &dyn_in_name);
        if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }
        st = api->SessionGetOutputName(sess, 0, alloc, &dyn_out_name);
        if (st) { fprintf(stderr, "ERR %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); goto cleanup; }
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
        const char* in_names[1] = {dyn_in_name};
        const char* out_names[1] = {dyn_out_name};

        for (;;) {
            const int lr = read_complete_line(line, sizeof(line));
            if (lr == 0) break;
            if (lr < 0) {
                printf("ERR line_too_long\n");
                fflush(stdout);
                continue;
            }

            size_t n = 0;
            const int pf = parse_floats(line, in_buf, MAX_FEATURES, &n);
            if (pf == -2) {
                printf("ERR too_many_features\n");
                fflush(stdout);
                continue;
            }
            if (pf != 0) {
                printf("ERR invalid_input\n");
                fflush(stdout);
                continue;
            }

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

            OrtStatus* st_run = api->Run(
                sess, NULL, in_names, (const OrtValue* const*)&in_t, 1, out_names, 1, &out_t);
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
                    for (size_t i = 0; i < out_n; ++i) {
                        printf(" %.9g", out_vals[i]);
                    }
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
