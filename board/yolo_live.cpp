// SPDX-License-Identifier: Apache-2.0
// Live YOLO11 detection demo for RK3588 (camera -> NPU -> HDMI/Wayland).
// YOLO11 post-processing adapted from airockchip/rknn_model_zoo
// (examples/yolo11/cpp, Apache-2.0).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <csignal>
#include <execinfo.h>
#include <sched.h>
#include <unistd.h>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <gst/gst.h>
#include <gst/app/gstappsrc.h>

#include "rknn_api.h"

static const int kObjNameMax = 64;
static const int kObjNumbMax = 128;

struct Detection {
    int left, top, right, bottom;
    float score;
    int cls;
};

struct DetectResult {
    int count = 0;
    Detection det[kObjNumbMax];
};

struct Options {
    std::string model = "/root/yolo11n_i8.rknn";
    std::string labels = "/root/coco_80_labels_list.txt";
    std::string camera = "/dev/video5";
    std::string image;
    std::string save;
    std::string mask = "0_1_2";
    std::string classes;
    int width = 1280;
    int height = 720;
    int stream_w = 1920;
    int stream_h = 1080;
    int workers = 0;
    bool size_set = false;
    bool view_set = false;
    int display_w = 2560;
    int display_h = 1440;
    int view_x = 0;
    int view_y = 0;
    int view_w = 1280;
    int view_h = 720;
    bool view_full = false;
    int fps = 25;
    float conf = 0.4f;
    float nms = 0.45f;
    bool display = true;
};

static std::atomic<bool> g_stop{false};

static void handle_signal(int) { g_stop.store(true); }

static void crash_handler(int sig)
{
    void *bt[64];
    int n = backtrace(bt, 64);
    fprintf(stderr, "\n*** signal %d, backtrace (%d) ***\n", sig, n);
    backtrace_symbols_fd(bt, n, 2);
    _exit(128 + sig);
}

static void pin_to_fast_cores()
{
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 2) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int picked = 0;
    unsigned long best[64] = {0};
    if (ncpu <= 64) {
        for (int c = 0; c < ncpu; c++) {
            char path[128];
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE *f = fopen(path, "r");
            if (f) {
                if (fscanf(f, "%lu", &best[c]) != 1) best[c] = 0;
                fclose(f);
            }
        }
        unsigned long max = 0;
        for (int c = 0; c < ncpu; c++) if (best[c] > max) max = best[c];
        for (int c = 0; c < ncpu && max > 0; c++)
            if (best[c] >= max * 9 / 10) { CPU_SET(c, &set); picked++; }
    }
    if (!picked && ncpu >= 8) {
        for (int c = 4; c < 8; c++) CPU_SET(c, &set);
        picked = 4;
    }
    if (picked && sched_setaffinity(0, sizeof(set), &set) == 0)
        fprintf(stderr, "cpu affinity: fast cores (%d)\n", picked);
}

static double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static rknn_core_mask parse_mask(const std::string &s)
{
    if (s.empty() || s == "auto") return RKNN_NPU_CORE_AUTO;
    if (s == "0") return RKNN_NPU_CORE_0;
    if (s == "1") return RKNN_NPU_CORE_1;
    if (s == "2") return RKNN_NPU_CORE_2;
    if (s == "0_1") return RKNN_NPU_CORE_0_1;
    if (s == "0_1_2") return RKNN_NPU_CORE_0_1_2;
    fprintf(stderr, "unknown core mask '%s', using auto\n", s.c_str());
    return RKNN_NPU_CORE_AUTO;
}

static const char *fmt_name(rknn_tensor_format f)
{
    switch (f) {
    case RKNN_TENSOR_NCHW: return "NCHW";
    case RKNN_TENSOR_NHWC: return "NHWC";
    default: return "?";
    }
}

static const char *type_name(rknn_tensor_type t)
{
    switch (t) {
    case RKNN_TENSOR_FLOAT32: return "FLOAT32";
    case RKNN_TENSOR_UINT8: return "UINT8";
    case RKNN_TENSOR_INT8: return "INT8";
    case RKNN_TENSOR_INT32: return "INT32";
    default: return "?";
    }
}

static bool read_file(const std::string &path, std::vector<unsigned char> &out)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0);
    out.resize((size_t)sz);
    return (bool)f.read((char *)out.data(), sz);
}

static std::vector<std::string> load_labels(const std::string &path)
{
    std::vector<std::string> labels;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) labels.push_back(line);
    }
    if (labels.empty())
        fprintf(stderr, "warning: labels not loaded from %s, using class ids\n", path.c_str());
    return labels;
}

static std::string trim_str(std::string s)
{
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) a++;
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

static bool parse_class_filter(const std::string &spec,
                               const std::vector<std::string> &labels,
                               std::vector<uint8_t> &allowed)
{
    allowed.assign(256, 1);
    if (spec.empty()) return true;
    allowed.assign(256, 0);
    size_t pos = 0;
    bool any = false;
    while (pos <= spec.size()) {
        size_t end = spec.find(',', pos);
        std::string tok = trim_str(spec.substr(
            pos, end == std::string::npos ? std::string::npos : end - pos));
        if (tok.empty()) {
            if (end != std::string::npos) { pos = end + 1; continue; }
            break;
        }
        bool digits = true;
        for (char c : tok) if (!std::isdigit((unsigned char)c)) { digits = false; break; }
        int id = -1;
        if (digits) {
            id = atoi(tok.c_str());
        } else {
            for (size_t i = 0; i < labels.size(); i++) {
                if (labels[i] == tok) { id = (int)i; break; }
            }
        }
        if (id < 0 || id >= (int)allowed.size()) {
            fprintf(stderr, "unknown class in --classes: '%s'\n", tok.c_str());
            return false;
        }
        allowed[id] = 1;
        any = true;
        if (end == std::string::npos) break;
        pos = end + 1;
    }
    if (!any) {
        fprintf(stderr, "empty --classes filter\n");
        return false;
    }
    return true;
}

static void filter_detections(DetectResult &res, const std::vector<uint8_t> &allowed)
{
    int n = 0;
    for (int i = 0; i < res.count; i++) {
        int c = res.det[i].cls;
        if (c >= 0 && c < (int)allowed.size() && allowed[c])
            res.det[n++] = res.det[i];
    }
    res.count = n;
}

// ---------------------------------------------------------------------------
// YOLO11 post-processing (adapted from rknn_model_zoo examples/yolo11)
// ---------------------------------------------------------------------------

static inline int clamp_int(float v, int lo, int hi)
{
    int iv = (int)v;
    return iv < lo ? lo : (iv > hi ? hi : iv);
}

static inline int8_t qnt_f32_to_affine(float f32, int32_t zp, float scale)
{
    float v = f32 / scale + (float)zp;
    v = v < -128.f ? -128.f : (v > 127.f ? 127.f : v);
    return (int8_t)v;
}

static inline float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale)
{
    return ((float)qnt - (float)zp) * scale;
}

static void compute_dfl(const float *tensor, int dfl_len, float *box)
{
    for (int b = 0; b < 4; b++) {
        float exp_t[32];
        float exp_sum = 0.f, acc_sum = 0.f;
        for (int i = 0; i < dfl_len; i++) {
            exp_t[i] = expf(tensor[i + b * dfl_len]);
            exp_sum += exp_t[i];
        }
        for (int i = 0; i < dfl_len; i++)
            acc_sum += exp_t[i] / exp_sum * i;
        box[b] = acc_sum;
    }
}

static int process_i8(const int8_t *box_tensor, int32_t box_zp, float box_scale,
                      const int8_t *score_tensor, int32_t score_zp, float score_scale,
                      const int8_t *score_sum_tensor, int32_t score_sum_zp, float score_sum_scale,
                      int grid_h, int grid_w, int stride, int dfl_len, int class_num,
                      std::vector<float> &boxes, std::vector<float> &probs,
                      std::vector<int> &class_id, float threshold)
{
    int valid = 0;
    int grid_len = grid_h * grid_w;
    int8_t score_thres_i8 = qnt_f32_to_affine(threshold, score_zp, score_scale);
    int8_t score_sum_thres_i8 = 0;
    if (score_sum_tensor)
        score_sum_thres_i8 = qnt_f32_to_affine(threshold, score_sum_zp, score_sum_scale);

    for (int i = 0; i < grid_h; i++) {
        for (int j = 0; j < grid_w; j++) {
            int base = i * grid_w + j;
            if (score_sum_tensor && score_sum_tensor[base] < score_sum_thres_i8)
                continue;

            int offset = base;
            int max_class_id = -1;
            int8_t max_score = (int8_t)-score_zp;
            for (int c = 0; c < class_num; c++) {
                int8_t s = score_tensor[offset];
                if (s > score_thres_i8 && s > max_score) {
                    max_score = s;
                    max_class_id = c;
                }
                offset += grid_len;
            }
            if (max_score <= score_thres_i8)
                continue;

            offset = base;
            float before_dfl[64 * 4];
            for (int k = 0; k < dfl_len * 4; k++) {
                before_dfl[k] = deqnt_affine_to_f32(box_tensor[offset], box_zp, box_scale);
                offset += grid_len;
            }
            float box[4];
            compute_dfl(before_dfl, dfl_len, box);
            float x1 = (-box[0] + j + 0.5f) * stride;
            float y1 = (-box[1] + i + 0.5f) * stride;
            float x2 = (box[2] + j + 0.5f) * stride;
            float y2 = (box[3] + i + 0.5f) * stride;
            boxes.push_back(x1);
            boxes.push_back(y1);
            boxes.push_back(x2 - x1);
            boxes.push_back(y2 - y1);
            probs.push_back(deqnt_affine_to_f32(max_score, score_zp, score_scale));
            class_id.push_back(max_class_id);
            valid++;
        }
    }
    return valid;
}

static int process_fp32(const float *box_tensor, const float *score_tensor,
                        const float *score_sum_tensor,
                        int grid_h, int grid_w, int stride, int dfl_len, int class_num,
                        std::vector<float> &boxes, std::vector<float> &probs,
                        std::vector<int> &class_id, float threshold)
{
    int valid = 0;
    int grid_len = grid_h * grid_w;

    for (int i = 0; i < grid_h; i++) {
        for (int j = 0; j < grid_w; j++) {
            int base = i * grid_w + j;
            if (score_sum_tensor && score_sum_tensor[base] < threshold)
                continue;

            int offset = base;
            int max_class_id = -1;
            float max_score = 0.f;
            for (int c = 0; c < class_num; c++) {
                float s = score_tensor[offset];
                if (s > threshold && s > max_score) {
                    max_score = s;
                    max_class_id = c;
                }
                offset += grid_len;
            }
            if (max_score <= threshold)
                continue;

            offset = base;
            float before_dfl[64 * 4];
            for (int k = 0; k < dfl_len * 4; k++) {
                before_dfl[k] = box_tensor[offset];
                offset += grid_len;
            }
            float box[4];
            compute_dfl(before_dfl, dfl_len, box);
            float x1 = (-box[0] + j + 0.5f) * stride;
            float y1 = (-box[1] + i + 0.5f) * stride;
            float x2 = (box[2] + j + 0.5f) * stride;
            float y2 = (box[3] + i + 0.5f) * stride;
            boxes.push_back(x1);
            boxes.push_back(y1);
            boxes.push_back(x2 - x1);
            boxes.push_back(y2 - y1);
            probs.push_back(max_score);
            class_id.push_back(max_class_id);
            valid++;
        }
    }
    return valid;
}

static float calc_iou(float x1, float y1, float x2, float y2,
                      float a1, float b1, float a2, float b2)
{
    float w = fmaxf(0.f, fminf(x2, a2) - fmaxf(x1, a1) + 1.f);
    float h = fmaxf(0.f, fminf(y2, b2) - fmaxf(y1, b1) + 1.f);
    float inter = w * h;
    float uni = (x2 - x1 + 1.f) * (y2 - y1 + 1.f) +
                (a2 - a1 + 1.f) * (b2 - b1 + 1.f) - inter;
    return uni <= 0.f ? 0.f : inter / uni;
}

struct SortItem {
    float score;
    int idx;
};

static void post_process(const rknn_tensor_attr *out_attrs, int n_output, bool is_quant,
                         const rknn_output *outputs, int model_w, int model_h,
                         float scale, int x_pad, int y_pad,
                         float conf_thres, float nms_thres, DetectResult *res)
{
    res->count = 0;
    if (n_output < 3 || n_output % 3 != 0) {
        fprintf(stderr, "unexpected output count: %d\n", n_output);
        return;
    }
    int output_per_branch = n_output / 3;
    int dfl_len = out_attrs[0].dims[1] / 4;
    int class_num = out_attrs[1].dims[1];
    if (dfl_len <= 0 || dfl_len > 32 || class_num <= 0) {
        fprintf(stderr, "unexpected output dims: dfl=%d classes=%d\n", dfl_len, class_num);
        return;
    }

    std::vector<float> boxes;
    std::vector<float> probs;
    std::vector<int> class_id;
    boxes.reserve(4 * 256);
    probs.reserve(256);
    class_id.reserve(256);

    for (int b = 0; b < 3; b++) {
        int box_idx = b * output_per_branch;
        int score_idx = box_idx + 1;
        int score_sum_idx = (output_per_branch == 3) ? box_idx + 2 : -1;

        int grid_h = out_attrs[box_idx].dims[2];
        int grid_w = out_attrs[box_idx].dims[3];
        int stride = model_h / grid_h;

        if (is_quant) {
            const int8_t *score_sum = score_sum_idx >= 0
                ? (const int8_t *)outputs[score_sum_idx].buf : nullptr;
            int32_t ss_zp = score_sum_idx >= 0 ? out_attrs[score_sum_idx].zp : 0;
            float ss_scale = score_sum_idx >= 0 ? out_attrs[score_sum_idx].scale : 1.f;
            process_i8((const int8_t *)outputs[box_idx].buf,
                       out_attrs[box_idx].zp, out_attrs[box_idx].scale,
                       (const int8_t *)outputs[score_idx].buf,
                       out_attrs[score_idx].zp, out_attrs[score_idx].scale,
                       score_sum, ss_zp, ss_scale,
                       grid_h, grid_w, stride, dfl_len, class_num,
                       boxes, probs, class_id, conf_thres);
        } else {
            const float *score_sum = score_sum_idx >= 0
                ? (const float *)outputs[score_sum_idx].buf : nullptr;
            process_fp32((const float *)outputs[box_idx].buf,
                         (const float *)outputs[score_idx].buf, score_sum,
                         grid_h, grid_w, stride, dfl_len, class_num,
                         boxes, probs, class_id, conf_thres);
        }
    }

    int valid = (int)probs.size();
    if (valid <= 0) return;

    std::vector<SortItem> items(valid);
    for (int i = 0; i < valid; i++) items[i] = {probs[i], i};
    std::sort(items.begin(), items.end(), [](const SortItem &a, const SortItem &b) {
        return a.score > b.score;
    });

    std::vector<char> keep(valid, 1);
    for (int i = 0; i < valid; i++) {
        if (!keep[i]) continue;
        int ni = items[i].idx;
        float ix1 = boxes[ni * 4 + 0], iy1 = boxes[ni * 4 + 1];
        float ix2 = ix1 + boxes[ni * 4 + 2], iy2 = iy1 + boxes[ni * 4 + 3];
        for (int j = i + 1; j < valid; j++) {
            if (!keep[j]) continue;
            int nj = items[j].idx;
            if (class_id[ni] != class_id[nj]) continue;
            float jx1 = boxes[nj * 4 + 0], jy1 = boxes[nj * 4 + 1];
            float jx2 = jx1 + boxes[nj * 4 + 2], jy2 = jy1 + boxes[nj * 4 + 3];
            if (calc_iou(ix1, iy1, ix2, iy2, jx1, jy1, jx2, jy2) > nms_thres)
                keep[j] = 0;
        }
    }

    int out_n = 0;
    for (int i = 0; i < valid && out_n < kObjNumbMax; i++) {
        if (!keep[i]) continue;
        int n = items[i].idx;
        float x1 = boxes[n * 4 + 0] - x_pad;
        float y1 = boxes[n * 4 + 1] - y_pad;
        float x2 = x1 + boxes[n * 4 + 2];
        float y2 = y1 + boxes[n * 4 + 3];
        Detection &d = res->det[out_n++];
        d.left = clamp_int(x1 / scale, 0, 100000);
        d.top = clamp_int(y1 / scale, 0, 100000);
        d.right = clamp_int(x2 / scale, 0, 100000);
        d.bottom = clamp_int(y2 / scale, 0, 100000);
        d.score = items[i].score;
        d.cls = class_id[n];
    }
    res->count = out_n;
}

// ---------------------------------------------------------------------------
// RKNN model wrapper
// ---------------------------------------------------------------------------

class YoloModel {
public:
    ~YoloModel() { release(); }

    bool load(const std::string &path, rknn_core_mask mask, bool quiet = false)
    {
        std::vector<unsigned char> model;
        if (!read_file(path, model)) {
            fprintf(stderr, "failed to read model: %s\n", path.c_str());
            return false;
        }
        int rc = rknn_init(&ctx_, model.data(), (uint32_t)model.size(), 0, nullptr);
        if (rc != RKNN_SUCC) {
            fprintf(stderr, "rknn_init failed: %d\n", rc);
            return false;
        }
        if (mask != RKNN_NPU_CORE_AUTO) {
            rc = rknn_set_core_mask(ctx_, mask);
            if (rc != RKNN_SUCC)
                fprintf(stderr, "warning: rknn_set_core_mask rc=%d\n", rc);
        }

        rknn_sdk_version sdk{};
        if (!quiet && rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk)) == RKNN_SUCC)
            printf("RKNN api=%s driver=%s\n", sdk.api_version, sdk.drv_version);

        rc = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_, sizeof(io_));
        if (rc != RKNN_SUCC) {
            fprintf(stderr, "query IN_OUT_NUM failed: %d\n", rc);
            return false;
        }
        in_attrs_.resize(io_.n_input);
        out_attrs_.resize(io_.n_output);
        for (uint32_t i = 0; i < io_.n_input; i++) {
            memset(&in_attrs_[i], 0, sizeof(rknn_tensor_attr));
            in_attrs_[i].index = i;
            if (rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in_attrs_[i], sizeof(rknn_tensor_attr)) != RKNN_SUCC) {
                fprintf(stderr, "query INPUT_ATTR[%u] failed\n", i);
                return false;
            }
        }
        for (uint32_t i = 0; i < io_.n_output; i++) {
            memset(&out_attrs_[i], 0, sizeof(rknn_tensor_attr));
            out_attrs_[i].index = i;
            if (rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &out_attrs_[i], sizeof(rknn_tensor_attr)) != RKNN_SUCC) {
                fprintf(stderr, "query OUTPUT_ATTR[%u] failed\n", i);
                return false;
            }
        }

        const rknn_tensor_attr &ia = in_attrs_[0];
        if (ia.fmt == RKNN_TENSOR_NCHW) {
            model_w_ = ia.dims[3];
            model_h_ = ia.dims[2];
            model_c_ = ia.dims[1];
        } else {
            model_h_ = ia.dims[1];
            model_w_ = ia.dims[2];
            model_c_ = ia.dims[3];
        }
        if (model_c_ != 3) {
            fprintf(stderr, "unsupported input channels: %d\n", model_c_);
            return false;
        }
        is_quant_ = out_attrs_[0].type == RKNN_TENSOR_INT8 &&
                    out_attrs_[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC;

        if (!quiet) {
            printf("model: inputs=%u outputs=%u input=%dx%d %s %s\n",
                   io_.n_input, io_.n_output, model_w_, model_h_,
                   type_name(ia.type), fmt_name(ia.fmt));
            for (uint32_t i = 0; i < io_.n_output; i++) {
                const auto &a = out_attrs_[i];
                printf("  out[%u] dims=[%d,%d,%d,%d] %s %s", i,
                       a.dims[0], a.dims[1], a.dims[2], a.dims[3],
                       type_name(a.type), fmt_name(a.fmt));
                if (is_quant_)
                    printf(" zp=%d scale=%.6f", a.zp, a.scale);
                printf("\n");
            }
        }
        frame_buf_.create(model_h_, model_w_, CV_8UC3);
        rgb_buf_.create(model_h_, model_w_, CV_8UC3);
        return true;
    }

    int detect(const cv::Mat &bgr, DetectResult &res, double *ms_total = nullptr)
    {
        double t0 = now_ms();
        res.count = 0;
        if (bgr.empty() || bgr.cols < 2 || bgr.rows < 2) return -1;

        float scale = std::min((float)model_w_ / bgr.cols, (float)model_h_ / bgr.rows);
        int new_w = (int)std::round(bgr.cols * scale);
        int new_h = (int)std::round(bgr.rows * scale);
        if (new_w < 1 || new_h < 1) return -1;
        int x_pad = (model_w_ - new_w) / 2;
        int y_pad = (model_h_ - new_h) / 2;

        frame_buf_.setTo(cv::Scalar(114, 114, 114));
        cv::Mat roi = frame_buf_(cv::Rect(x_pad, y_pad, new_w, new_h));
        if (new_w == bgr.cols && new_h == bgr.rows)
            bgr.copyTo(roi);
        else
            cv::resize(bgr, roi, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(frame_buf_, rgb_buf_, cv::COLOR_BGR2RGB);
        double t_pre_end = now_ms();

        rknn_input input{};
        input.index = 0;
        input.buf = rgb_buf_.data;
        input.size = (uint32_t)(model_w_ * model_h_ * 3);
        input.pass_through = 0;
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        int ret = rknn_inputs_set(ctx_, io_.n_input, &input);
        if (ret < 0) {
            fprintf(stderr, "rknn_inputs_set failed: %d\n", ret);
            return -1;
        }
        double t_in_end = now_ms();
        ret = rknn_run(ctx_, nullptr);
        if (ret < 0) {
            fprintf(stderr, "rknn_run failed: %d\n", ret);
            return -1;
        }
        double t_run_end = now_ms();

        std::vector<rknn_output> outputs(io_.n_output);
        memset(outputs.data(), 0, sizeof(rknn_output) * outputs.size());
        for (uint32_t i = 0; i < io_.n_output; i++) {
            outputs[i].index = i;
            outputs[i].want_float = is_quant_ ? 0 : 1;
        }
        ret = rknn_outputs_get(ctx_, io_.n_output, outputs.data(), nullptr);
        if (ret < 0) {
            fprintf(stderr, "rknn_outputs_get failed: %d\n", ret);
            return -1;
        }
        post_process(out_attrs_.data(), (int)io_.n_output, is_quant_, outputs.data(),
                     model_w_, model_h_, scale, x_pad, y_pad, opts_conf_, opts_nms_, &res);
        rknn_outputs_release(ctx_, io_.n_output, outputs.data());
        double t_end = now_ms();
        t_pre_ = t_pre_end - t0;
        t_set_ = t_in_end - t_pre_end;
        t_run_ = t_run_end - t_in_end;
        t_post_ = t_end - t_run_end;
        if (ms_total) *ms_total = t_end - t0;
        return 0;
    }

    void set_thresholds(float conf, float nms) { opts_conf_ = conf; opts_nms_ = nms; }
    double t_pre_ = 0, t_set_ = 0, t_run_ = 0, t_post_ = 0;
    int model_width() const { return model_w_; }
    int model_height() const { return model_h_; }

    void release()
    {
        if (ctx_) {
            rknn_destroy(ctx_);
            ctx_ = 0;
        }
    }

private:
    rknn_context ctx_ = 0;
    rknn_input_output_num io_{};
    std::vector<rknn_tensor_attr> in_attrs_, out_attrs_;
    cv::Mat frame_buf_, rgb_buf_;
    int model_w_ = 0, model_h_ = 0, model_c_ = 0;
    bool is_quant_ = false;
    float opts_conf_ = 0.25f, opts_nms_ = 0.45f;
};

// ---------------------------------------------------------------------------
// Camera capture thread (keeps only the latest frame)
// ---------------------------------------------------------------------------

class CameraGrabber {
public:
    ~CameraGrabber() { stop(); }

    bool open(const std::string &dev, int width, int height, int fps,
              int stream_w, int stream_h)
    {
        bool v4l2 = dev.rfind("/dev/video", 0) == 0;
        if (!v4l2) {
            nv12_mode_ = true;
            stream_w_ = stream_w;
            stream_h_ = stream_h;
            if (dev == "-") {
                fd_ = STDIN_FILENO;
            } else {
                fd_ = ::open(dev.c_str(), O_RDONLY);
                if (fd_ < 0) {
                    fprintf(stderr, "cannot open NV12 input %s: %s\n",
                            dev.c_str(), strerror(errno));
                    return false;
                }
            }
            width_ = width;
            height_ = height;
            fps_ = fps;
            nv12_size_ = (size_t)stream_w_ * stream_h_ * 3 / 2;
            nv12_buf_.resize(nv12_size_);
            printf("camera: NV12 %s %dx%d -> %dx%d\n",
                   dev == "-" ? "stdin" : dev.c_str(),
                   stream_w_, stream_h_, width_, height_);
            return true;
        }

        cap_.open(dev, cv::CAP_V4L2);
        if (!cap_.isOpened()) {
            fprintf(stderr, "cannot open camera %s\n", dev.c_str());
            return false;
        }
        cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap_.set(cv::CAP_PROP_FRAME_WIDTH, width);
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height);
        cap_.set(cv::CAP_PROP_FPS, fps);
        cap_.set(cv::CAP_PROP_BUFFERSIZE, 2);
        width_ = (int)cap_.get(cv::CAP_PROP_FRAME_WIDTH);
        height_ = (int)cap_.get(cv::CAP_PROP_FRAME_HEIGHT);
        fps_ = (int)cap_.get(cv::CAP_PROP_FPS);
        if (width_ <= 0) width_ = width;
        if (height_ <= 0) height_ = height;
        if (fps_ <= 0) fps_ = fps;
        int fourcc = (int)cap_.get(cv::CAP_PROP_FOURCC);
        char fcc[5] = {(char)fourcc, (char)(fourcc >> 8), (char)(fourcc >> 16), (char)(fourcc >> 24), 0};
        printf("camera: %s %dx%d @%dfps fourcc=%s\n", dev.c_str(), width_, height_, fps_, fcc);
        return true;
    }

    void start()
    {
        running_.store(true);
        thread_ = std::thread([this] { loop(); });
    }

    void stop()
    {
        running_.store(false);
        if (thread_.joinable()) thread_.join();
        if (cap_.isOpened()) cap_.release();
        if (fd_ >= 0 && fd_ != STDIN_FILENO) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool latest(cv::Mat &out, long &seen_seq)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (seq_ == seen_seq || latest_.empty()) return false;
        seen_seq = seq_;
        out = std::move(latest_);
        latest_.release();
        return true;
    }

    int width() const { return width_; }
    int height() const { return height_; }
    int fps() const { return fps_; }
    double dec_ms() const { return t_dec_ms_.load(); }
    double read_ms() const { return t_read_ms_.load(); }

private:
    ssize_t read_full(void *buf, size_t n)
    {
        uint8_t *p = (uint8_t *)buf;
        size_t got = 0;
        while (got < n && !g_stop.load()) {
            ssize_t r = ::read(fd_, p + got, n - got);
            if (r > 0) {
                got += (size_t)r;
            } else if (r == 0) {
                return (ssize_t)got;
            } else if (errno == EINTR) {
                continue;
            } else {
                return -1;
            }
        }
        return (ssize_t)got;
    }

    void loop()
    {
        while (running_.load() && !g_stop.load()) {
            cv::Mat frame;
            if (nv12_mode_) {
                double tr0 = now_ms();
                ssize_t r = read_full(nv12_buf_.data(), nv12_size_);
                double tr1 = now_ms();
                if (r != (ssize_t)nv12_size_) {
                    if (!g_stop.load())
                        fprintf(stderr, "camera: NV12 stream %s\n",
                                r < 0 ? "read error" : "EOF");
                    g_stop.store(true);
                    break;
                }
                cv::Mat nv12(stream_h_ * 3 / 2, stream_w_, CV_8UC1,
                             nv12_buf_.data());
                cv::Mat bgr;
                cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
                if (bgr.cols != width_ || bgr.rows != height_)
                    cv::resize(bgr, frame, cv::Size(width_, height_), 0, 0,
                               cv::INTER_AREA);
                else
                    frame = bgr;
                double tr2 = now_ms();
                t_read_ms_.store(0.8 * t_read_ms_.load() + 0.2 * (tr1 - tr0));
                t_dec_ms_.store(0.8 * t_dec_ms_.load() + 0.2 * (tr2 - tr1));
            } else if (!cap_.read(frame) || frame.empty()) {
                fprintf(stderr, "camera read failed\n");
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }
            if (seq_ == 0)
                fprintf(stderr, "camera: first frame %dx%d\n", frame.cols, frame.rows);
            std::lock_guard<std::mutex> lk(mu_);
            latest_ = frame;
            seq_++;
        }
    }

    cv::VideoCapture cap_;
    std::thread thread_;
    std::mutex mu_;
    cv::Mat latest_;
    long seq_ = 0;
    std::atomic<bool> running_{false};
    int width_ = 0, height_ = 0, fps_ = 25;
    bool nv12_mode_ = false;
    std::atomic<double> t_dec_ms_{0.0}, t_read_ms_{0.0};
    int fd_ = -1;
    int stream_w_ = 1920, stream_h_ = 1080;
    size_t nv12_size_ = 0;
    std::vector<uint8_t> nv12_buf_;
};

// ---------------------------------------------------------------------------
// Parallel RKNN inference workers (one context per NPU core)
// ---------------------------------------------------------------------------

struct InferResult {
    cv::Mat frame;
    DetectResult res;
    double infer_ms = 0;
    long frame_id = 0;
    double pre_ms = 0, set_ms = 0, run_ms = 0, post_ms = 0;
};

class InferWorker {
public:
    ~InferWorker() { stop(); }

    bool start(const std::string &model_path, rknn_core_mask mask,
               float conf, float nms, bool quiet)
    {
        model_ = std::unique_ptr<YoloModel>(new YoloModel());
        model_->set_thresholds(conf, nms);
        if (!model_->load(model_path, mask, quiet)) return false;
        thread_ = std::thread([this] { loop(); });
        return true;
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        if (model_) model_->release();
    }

    bool idle()
    {
        std::lock_guard<std::mutex> lk(mu_);
        return state_ == IDLE;
    }

    bool submit(cv::Mat frame, long frame_id)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ != IDLE) return false;
        job_frame_ = std::move(frame);
        job_id_ = frame_id;
        state_ = RUNNING;
        cv_.notify_one();
        return true;
    }

    bool take_result(InferResult &out)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ != DONE) return false;
        out.frame = std::move(result_frame_);
        out.res = result_;
        out.infer_ms = result_ms_;
        out.frame_id = result_id_;
        out.pre_ms = result_pre_;
        out.set_ms = result_set_;
        out.run_ms = result_run_;
        out.post_ms = result_post_;
        state_ = IDLE;
        return true;
    }

private:
    enum State { IDLE, RUNNING, DONE };

    void loop()
    {
        while (true) {
            cv::Mat frame;
            long id = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || state_ == RUNNING; });
                if (stop_ && state_ != RUNNING) return;
                if (state_ != RUNNING) continue;
                frame = std::move(job_frame_);
                id = job_id_;
            }
            DetectResult res;
            double ms = 0;
            int ret = model_->detect(frame, res, &ms);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (ret == 0) {
                    result_frame_ = std::move(frame);
                    result_ = res;
                    result_ms_ = ms;
                    result_id_ = id;
                    result_pre_ = model_->t_pre_;
                    result_set_ = model_->t_set_;
                    result_run_ = model_->t_run_;
                    result_post_ = model_->t_post_;
                    state_ = DONE;
                } else {
                    state_ = IDLE;
                }
            }
        }
    }

    std::unique_ptr<YoloModel> model_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    State state_ = IDLE;
    bool stop_ = false;
    cv::Mat job_frame_;
    long job_id_ = 0;
    cv::Mat result_frame_;
    DetectResult result_;
    double result_ms_ = 0;
    long result_id_ = 0;
    double result_pre_ = 0, result_set_ = 0, result_run_ = 0, result_post_ = 0;
};

// ---------------------------------------------------------------------------
// Wayland/HDMI output via GStreamer appsrc -> videoconvert -> waylandsink
// ---------------------------------------------------------------------------

class Display {
public:
    ~Display() { close(); }

    bool open(int width, int height, int fps)
    {
        if (!getenv("XDG_RUNTIME_DIR"))
            setenv("XDG_RUNTIME_DIR", "/run/weston", 1);
        if (!getenv("WAYLAND_DISPLAY"))
            setenv("WAYLAND_DISPLAY", "wayland-1", 1);

        fprintf(stderr, "display: gst_init\n");
        gst_init(nullptr, nullptr);
        GError *err = nullptr;
        const char *desc =
            "appsrc name=src is-live=true format=time ! "
            "queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 ! "
            "videoconvert ! waylandsink name=sink sync=false";
        fprintf(stderr, "display: gst_parse_launch (%dx%d)\n", width, height);
        pipeline_ = gst_parse_launch(desc, &err);
        if (!pipeline_ || err) {
            fprintf(stderr, "display pipeline failed: %s\n", err ? err->message : "unknown");
            if (err) g_error_free(err);
            return false;
        }
        fprintf(stderr, "display: get elements\n");
        appsrc_ = gst_bin_get_by_name(GST_BIN(pipeline_), "src");
        sink_ = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
        if (!appsrc_) {
            fprintf(stderr, "appsrc not found\n");
            return false;
        }
        char caps_str[160];
        snprintf(caps_str, sizeof(caps_str),
                 "video/x-raw,format=BGR,width=%d,height=%d,framerate=%d/1",
                 width, height, fps);
        fprintf(stderr, "display: set caps %s\n", caps_str);
        GstCaps *caps = gst_caps_from_string(caps_str);
        gst_app_src_set_caps(GST_APP_SRC(appsrc_), caps);
        gst_caps_unref(caps);
        g_object_set(appsrc_, "max-buffers", 2, "block", FALSE, NULL);

        fprintf(stderr, "display: set PLAYING\n");
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            fprintf(stderr, "cannot start display pipeline\n");
            return false;
        }
        fprintf(stderr, "display: ready\n");
        width_ = width;
        height_ = height;
        size_ = (size_t)width * height * 3;
        start_us_ = g_get_monotonic_time();
        return true;
    }

    void push(const cv::Mat &bgr)
    {
        if (!pipeline_ || !appsrc_) return;
        GstBuffer *buf = gst_buffer_new_allocate(nullptr, size_, nullptr);
        if (!buf) return;
        GstMapInfo map;
        if (!gst_buffer_map(buf, &map, GST_MAP_WRITE)) {
            gst_buffer_unref(buf);
            return;
        }
        if (bgr.isContinuous()) {
            memcpy(map.data, bgr.data, std::min(size_, (size_t)bgr.total() * bgr.elemSize()));
        } else {
            size_t row = (size_t)width_ * 3;
            for (int y = 0; y < height_; y++)
                memcpy(map.data + y * row, bgr.ptr(y), row);
        }
        gst_buffer_unmap(buf, &map);
        gint64 now = g_get_monotonic_time();
        GST_BUFFER_PTS(buf) = (GstClockTime)((now - start_us_) * 1000);
        GST_BUFFER_DURATION(buf) = GST_CLOCK_TIME_NONE;
        GstFlowReturn fr = gst_app_src_push_buffer(GST_APP_SRC(appsrc_), buf);
        if (fr != GST_FLOW_OK && pushed_ < 3) {
            fprintf(stderr, "display: push_buffer -> %d\n", fr);
            pushed_++;
        }
    }

    bool check_error()
    {
        if (!pipeline_) return false;
        GstBus *bus = gst_element_get_bus(pipeline_);
        GstMessage *msg = gst_bus_timed_pop_filtered(bus, 0,
            (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
        gst_object_unref(bus);
        if (!msg) return false;
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
            GError *err = nullptr;
            gchar *dbg = nullptr;
            gst_message_parse_error(msg, &err, &dbg);
            fprintf(stderr, "display error: %s (%s)\n", err ? err->message : "?",
                    dbg ? dbg : "");
            if (err) g_error_free(err);
            g_free(dbg);
        } else {
            fprintf(stderr, "display pipeline EOS\n");
        }
        gst_message_unref(msg);
        return true;
    }

    void close()
    {
        if (pipeline_) {
            gst_element_set_state(pipeline_, GST_STATE_NULL);
            gst_object_unref(pipeline_);
            pipeline_ = nullptr;
        }
        if (appsrc_) {
            gst_object_unref(appsrc_);
            appsrc_ = nullptr;
        }
        if (sink_) {
            gst_object_unref(sink_);
            sink_ = nullptr;
        }
    }

private:
    GstElement *pipeline_ = nullptr;
    GstElement *appsrc_ = nullptr;
    GstElement *sink_ = nullptr;
    int pushed_ = 0;
    int width_ = 0, height_ = 0;
    size_t size_ = 0;
    gint64 start_us_ = 0;
};

// ---------------------------------------------------------------------------
// Drawing / CLI
// ---------------------------------------------------------------------------

static const cv::Scalar kColors[] = {
    {56, 56, 255}, {151, 157, 255}, {31, 112, 255}, {29, 178, 255},
    {49, 210, 207}, {10, 249, 72}, {23, 204, 146}, {134, 219, 61},
    {52, 147, 26}, {187, 212, 0}, {168, 153, 44}, {255, 194, 0},
    {147, 69, 52}, {255, 115, 100}, {236, 24, 0}, {255, 56, 132},
    {133, 0, 82}, {255, 56, 203}, {200, 149, 255}, {199, 55, 255},
};

static void draw_result(cv::Mat &img, const DetectResult &res,
                        const std::vector<std::string> &labels, float fps, float infer_ms)
{
    for (int i = 0; i < res.count; i++) {
        const Detection &d = res.det[i];
        cv::Scalar color = kColors[d.cls % (int)(sizeof(kColors) / sizeof(kColors[0]))];
        cv::rectangle(img, cv::Point(d.left, d.top), cv::Point(d.right, d.bottom), color, 2);
        std::string name = (d.cls >= 0 && d.cls < (int)labels.size())
            ? labels[d.cls] : ("class " + std::to_string(d.cls));
        char txt[160];
        snprintf(txt, sizeof(txt), "%s %.2f", name.c_str(), d.score);
        int base = 0;
        cv::Size ts = cv::getTextSize(txt, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &base);
        int y = std::max(d.top, ts.height + 4);
        cv::rectangle(img, cv::Point(d.left, y - ts.height - 4),
                      cv::Point(d.left + ts.width + 4, y + base - 2), color, cv::FILLED);
        cv::putText(img, txt, cv::Point(d.left + 2, y - 3), cv::FONT_HERSHEY_SIMPLEX,
                    0.55, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
    char hud[128];
    snprintf(hud, sizeof(hud), "YOLO11  %.1f FPS  infer %.1f ms  objs %d", fps, infer_ms, res.count);
    cv::putText(img, hud, cv::Point(10, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
    cv::putText(img, hud, cv::Point(10, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
}

static std::vector<rknn_core_mask> parse_core_list(const std::string &s)
{
    std::vector<rknn_core_mask> cores;
    if (s.empty() || s == "auto") {
        cores = { RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2 };
        return cores;
    }
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t end = s.find('_', pos);
        std::string tok = s.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        if (tok == "0") cores.push_back(RKNN_NPU_CORE_0);
        else if (tok == "1") cores.push_back(RKNN_NPU_CORE_1);
        else if (tok == "2") cores.push_back(RKNN_NPU_CORE_2);
        else { cores.clear(); break; }
        if (end == std::string::npos) break;
        pos = end + 1;
    }
    if (cores.empty()) {
        fprintf(stderr, "unknown core mask '%s', using auto\n", s.c_str());
        cores = { RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2 };
    }
    return cores;
}

static void print_help(const char *prog)
{
    printf("usage: %s [options]\n"
           "  --model  PATH   .rknn model (default /root/yolo11n_i8.rknn)\n"
           "  --labels PATH   class labels (default /root/coco_80_labels_list.txt)\n"
           "  --camera DEV    V4L2 device, NV12 file, or '-' for NV12 on stdin (default /dev/video5)\n"
           "  --stream-size WxH  NV12 stream size for pipe/file input (default 1920x1080)\n"
           "  --size   WxH    capture / processing frame size (default native for NV12, 1280x720 for V4L2)\n"
           "  --display-size WxH  HDMI output resolution (default 2560x1440)\n"
           "  --view X,Y,W,H  video rectangle on display (default native frame at 0,0, aspect preserved)\n"
           "  --fullscreen    scale video to the whole display (aspect preserved)\n"
           "  --workers N     parallel RKNN contexts / NPU cores (default 2 when mask has >=2 cores)\n"
           "  --fps    N      camera fps (default 25)\n"
           "  --conf   F      confidence threshold (default 0.40)\n"
           "  --nms    F      NMS threshold (default 0.45)\n"
           "  --mask   M      NPU cores auto|0|1|2|0_1|0_1_2 (default 0_1_2)\n"
           "  --classes LIST  comma-separated COCO class ids or names to keep (default all)\n"
           "  --no-display    do not open the Wayland window\n"
           "  --image  PATH   run once on an image instead of the camera\n"
           "  --save   PATH   save annotated image (with --image)\n",
           prog);
}

static bool parse_args(int argc, char **argv, Options &o)
{
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_help(argv[0]);
            exit(0);
        } else if (a == "--model") {
            const char *v = next("--model"); if (!v) return false; o.model = v;
        } else if (a == "--labels") {
            const char *v = next("--labels"); if (!v) return false; o.labels = v;
        } else if (a == "--camera") {
            const char *v = next("--camera"); if (!v) return false; o.camera = v;
        } else if (a == "--image") {
            const char *v = next("--image"); if (!v) return false; o.image = v;
        } else if (a == "--save") {
            const char *v = next("--save"); if (!v) return false; o.save = v;
        } else if (a == "--mask") {
            const char *v = next("--mask"); if (!v) return false; o.mask = v;
        } else if (a == "--classes") {
            const char *v = next("--classes"); if (!v) return false; o.classes = v;
        } else if (a == "--size") {
            const char *v = next("--size"); if (!v) return false;
            if (sscanf(v, "%dx%d", &o.width, &o.height) != 2) {
                fprintf(stderr, "bad --size (need WxH)\n");
                return false;
            }
            o.size_set = true;
        } else if (a == "--stream-size") {
            const char *v = next("--stream-size"); if (!v) return false;
            if (sscanf(v, "%dx%d", &o.stream_w, &o.stream_h) != 2) {
                fprintf(stderr, "bad --stream-size (need WxH)\n");
                return false;
            }
        } else if (a == "--display-size") {
            const char *v = next("--display-size"); if (!v) return false;
            if (sscanf(v, "%dx%d", &o.display_w, &o.display_h) != 2) {
                fprintf(stderr, "bad --display-size (need WxH)\n");
                return false;
            }
        } else if (a == "--view") {
            const char *v = next("--view"); if (!v) return false;
            if (sscanf(v, "%d,%d,%d,%d", &o.view_x, &o.view_y, &o.view_w, &o.view_h) != 4) {
                fprintf(stderr, "bad --view (need X,Y,W,H)\n");
                return false;
            }
            o.view_set = true;
        } else if (a == "--workers") {
            const char *v = next("--workers"); if (!v) return false;
            o.workers = atoi(v);
        } else if (a == "--fullscreen") {
            o.view_full = true;
        } else if (a == "--fps") {
            const char *v = next("--fps"); if (!v) return false; o.fps = atoi(v);
        } else if (a == "--conf") {
            const char *v = next("--conf"); if (!v) return false; o.conf = (float)atof(v);
        } else if (a == "--nms") {
            const char *v = next("--nms"); if (!v) return false; o.nms = (float)atof(v);
        } else if (a == "--no-display") {
            o.display = false;
        } else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

static int run_image(const Options &o, YoloModel &model,
                     const std::vector<std::string> &labels,
                     const std::vector<uint8_t> &allowed)
{
    cv::Mat img = cv::imread(o.image, cv::IMREAD_COLOR);
    if (img.empty()) {
        fprintf(stderr, "cannot read image: %s\n", o.image.c_str());
        return 1;
    }
    DetectResult res;
    double ms = 0;
    if (model.detect(img, res, &ms) != 0) return 1;
    filter_detections(res, allowed);
    printf("image %s: %d detections in %.1f ms\n", o.image.c_str(), res.count, ms);
    for (int i = 0; i < res.count; i++) {
        const Detection &d = res.det[i];
        const char *name = (d.cls >= 0 && d.cls < (int)labels.size())
            ? labels[d.cls].c_str() : "?";
        printf("  %-16s %.3f  [%d,%d,%d,%d]\n", name, d.score,
               d.left, d.top, d.right, d.bottom);
    }
    if (!o.save.empty()) {
        draw_result(img, res, labels, 1000.0f / (float)(ms > 0 ? ms : 1), (float)ms);
        if (!cv::imwrite(o.save, img)) {
            fprintf(stderr, "cannot write %s\n", o.save.c_str());
            return 1;
        }
        printf("saved: %s\n", o.save.c_str());
    }
    return 0;
}

int main(int argc, char **argv)
{
    Options o;
    if (!parse_args(argc, argv, o)) {
        print_help(argv[0]);
        return 2;
    }
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGSEGV, crash_handler);
    signal(SIGABRT, crash_handler);
    if (!getenv("YOLO_NO_PIN"))
        pin_to_fast_cores();

    std::vector<std::string> labels = load_labels(o.labels);
    std::vector<uint8_t> allowed_classes;
    if (!parse_class_filter(o.classes, labels, allowed_classes)) return 2;
    if (!o.classes.empty())
        fprintf(stderr, "class filter: %s\n", o.classes.c_str());

    if (!o.image.empty()) {
        YoloModel model;
        model.set_thresholds(o.conf, o.nms);
        if (!model.load(o.model, parse_mask(o.mask))) return 1;
        return run_image(o, model, labels, allowed_classes);
    }

    bool v4l2_src = o.camera.rfind("/dev/video", 0) == 0;
    if (!v4l2_src && !o.size_set) {
        o.width = o.stream_w;
        o.height = o.stream_h;
    }

    CameraGrabber cam;
    if (!cam.open(o.camera, o.width, o.height, o.fps, o.stream_w, o.stream_h)) return 1;

    if (o.view_full) {
        o.view_x = 0; o.view_y = 0;
        o.view_w = o.display_w; o.view_h = o.display_h;
    } else if (!o.view_set) {
        double s = std::min({1.0, (double)o.display_w / cam.width(),
                            (double)o.display_h / cam.height()});
        o.view_x = 0; o.view_y = 0;
        o.view_w = std::max(1, (int)std::lround(cam.width() * s));
        o.view_h = std::max(1, (int)std::lround(cam.height() * s));
    }
    if (o.view_x < 0 || o.view_y < 0 || o.view_w <= 0 || o.view_h <= 0 ||
        o.view_x + o.view_w > o.display_w || o.view_y + o.view_h > o.display_h) {
        fprintf(stderr, "bad --view: %d,%d,%d,%d does not fit %dx%d\n",
                o.view_x, o.view_y, o.view_w, o.view_h, o.display_w, o.display_h);
        return 2;
    }

    int fit_w, fit_h, fit_x, fit_y;
    {
        double s = std::min((double)o.view_w / cam.width(),
                            (double)o.view_h / cam.height());
        fit_w = std::max(1, (int)std::lround(cam.width() * s));
        fit_h = std::max(1, (int)std::lround(cam.height() * s));
        fit_x = o.view_x + (o.view_w - fit_w) / 2;
        fit_y = o.view_y + (o.view_h - fit_h) / 2;
    }

    std::vector<rknn_core_mask> cores = parse_core_list(o.mask);
    int nworkers = o.workers > 0 ? o.workers : (cores.size() >= 2 ? 2 : 1);
    if (nworkers > (int)cores.size()) nworkers = (int)cores.size();
    if (nworkers < 1) nworkers = 1;

    std::vector<std::unique_ptr<InferWorker>> workers;
    for (int i = 0; i < nworkers; i++) {
        workers.emplace_back(new InferWorker());
        if (!workers.back()->start(o.model, cores[i], o.conf, o.nms, i != 0))
            return 1;
    }
    printf("inference: %d worker(s), NPU core mask %s\n", nworkers, o.mask.c_str());

    Display display;
    if (o.display) {
        fprintf(stderr, "opening display...\n");
        if (!display.open(o.display_w, o.display_h, cam.fps())) {
            fprintf(stderr, "display init failed (use --no-display to run headless)\n");
            return 1;
        }
        fprintf(stderr,
                "display: frame %dx%d -> canvas %dx%d, view %d,%d %dx%d, draw %d,%d %dx%d (fit %.3f)\n",
                cam.width(), cam.height(), o.display_w, o.display_h,
                o.view_x, o.view_y, o.view_w, o.view_h,
                fit_x, fit_y, fit_w, fit_h, (double)fit_w / cam.width());
    }

    fprintf(stderr, "starting camera thread...\n");
    cam.start();
    printf("running: camera %s -> NPU x%d -> %s (Ctrl-C to stop)\n",
           o.camera.c_str(), nworkers, o.display ? "HDMI" : "headless");
    fflush(stdout);

    cv::Mat frame, canvas;
    if (o.display) {
        canvas.create(o.display_h, o.display_w, CV_8UC3);
        canvas.setTo(cv::Scalar(0, 0, 0));
    }
    long seen_seq = 0;
    long next_frame_id = 0;
    double fps_ema = 0.0;
    double infer_ema = 0.0;
    double t_stat = now_ms();
    int stat_frames = 0;
    bool profile = getenv("YOLO_PROFILE") != nullptr;
    double prof_disp = 0;

    while (!g_stop.load()) {
        if (o.display && display.check_error()) break;
        bool did_work = false;

        for (auto &wp : workers) {
            InferResult r;
            if (!wp->take_result(r)) continue;
            did_work = true;
            filter_detections(r.res, allowed_classes);
            double now = now_ms();
            infer_ema = infer_ema > 0 ? infer_ema * 0.85 + r.infer_ms * 0.15 : r.infer_ms;

            double tdisp0 = now_ms();
            if (o.display) {
                draw_result(r.frame, r.res, labels, (float)fps_ema, (float)r.infer_ms);
                cv::Mat roi = canvas(cv::Rect(fit_x, fit_y, fit_w, fit_h));
                if (fit_w == r.frame.cols && fit_h == r.frame.rows) {
                    r.frame.copyTo(roi);
                } else {
                    cv::Mat scaled;
                    cv::resize(r.frame, scaled, cv::Size(fit_w, fit_h), 0, 0,
                               cv::INTER_LINEAR);
                    scaled.copyTo(roi);
                }
                display.push(canvas);
            }
            double tdisp1 = now_ms();
            prof_disp = 0.85 * prof_disp + 0.15 * (tdisp1 - tdisp0);

            stat_frames++;
            if (now - t_stat >= 1000.0) {
                double elapsed = now - t_stat;
                fps_ema = stat_frames * 1000.0 / elapsed;
                if (profile)
                    printf("fps=%.1f infer=%.1fms objs=%d | det pre=%.1f set=%.1f run=%.1f post=%.1f | cam dec=%.1f read=%.1f | draw+push=%.1f\n",
                           fps_ema, infer_ema, r.res.count,
                           r.pre_ms, r.set_ms, r.run_ms, r.post_ms,
                           cam.dec_ms(), cam.read_ms(), prof_disp);
                else
                    printf("fps=%.1f infer=%.1fms objs=%d\n", fps_ema, infer_ema, r.res.count);
                fflush(stdout);
                t_stat = now;
                stat_frames = 0;
            }

            cv::Mat nf;
            if (cam.latest(nf, seen_seq))
                wp->submit(std::move(nf), next_frame_id++);
        }

        for (auto &wp : workers) {
            if (!wp->idle()) continue;
            cv::Mat nf;
            if (cam.latest(nf, seen_seq)) {
                wp->submit(std::move(nf), next_frame_id++);
                did_work = true;
            }
        }

        if (!did_work)
            std::this_thread::sleep_for(std::chrono::microseconds(500));
    }

    cam.stop();
    for (auto &wp : workers) wp->stop();
    display.close();
    printf("stopped\n");
    return 0;
}
