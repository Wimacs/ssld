#include "raylib.h"
#include "raymath.h"
#include "stable-diffusion.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct AppConfig {
    std::string model_path;
    std::string taesd_path;
    std::string vae_path;
    std::string prompt          = "paint-over of the input 3D game frame, keep exact camera perspective and overall scene layout, preserve major object placement and motion, transform complex scifi materials, holographic panels, neon cyan and magenta accents, emissive trims, volumetric light beams, atmospheric haze, cinematic but coherent, crisp details";
    std::string negative_prompt = "changed viewpoint, altered geometry, different layout, extra buildings, extra characters, warped perspective, melted shapes, blurry, noisy, low detail, text, watermark";
    int width                   = 512;
    int height                  = 512;
    int steps                   = 2;
    float strength              = 0.14f;
    float cfg_scale             = 1.0f;
    int64_t seed                = 424242;
    int threads                 = 0;
    int process_interval_ms     = 120;
    int target_fps              = 60;
    bool flash_attn             = true;
    bool offload_to_cpu         = false;
    bool enable_mmap            = false;
    bool reset_ctx_per_frame    = false;
};

struct FramePacket {
    int width = 0;
    int height = 0;
    uint64_t frame_id = 0;
    std::vector<uint8_t> rgb;
};

struct OutputPacket {
    int width = 0;
    int height = 0;
    uint64_t frame_id = 0;
    double infer_ms = 0.0;
    std::vector<uint8_t> rgba;
};

static std::mutex& sd_log_mutex() {
    static std::mutex mutex;
    return mutex;
}

static void sd_log_callback(enum sd_log_level_t level, const char* text, void* data) {
    (void)data;
    const char* level_name = "INFO";
    if (level == SD_LOG_DEBUG) {
        level_name = "DEBUG";
    } else if (level == SD_LOG_WARN) {
        level_name = "WARN";
    } else if (level == SD_LOG_ERROR) {
        level_name = "ERROR";
    }

    std::lock_guard<std::mutex> lock(sd_log_mutex());
    std::cerr << "[sd][" << level_name << "] " << (text != nullptr ? text : "") << '\n';
}

static void print_usage(const char* exe_name) {
    std::cout << "Usage:\n"
              << "  " << exe_name << " --model <path> [options]\n\n"
              << "Required:\n"
              << "  --model, -m <path>            Path to sd_turbo.safetensors\n\n"
              << "Options:\n"
              << "  --taesd, --tae <path>         Path to taesd diffusion_pytorch_model.safetensors\n"
              << "  --vae <path>                  Optional VAE model path (when not using TAESD)\n"
              << "  --prompt, -p <text>           Positive prompt\n"
              << "  --negative-prompt, -n <text>  Negative prompt\n"
              << "  --width, -W <int>             Render/generation width (multiple of 64, default 512)\n"
              << "  --height, -H <int>            Render/generation height (multiple of 64, default 512)\n"
              << "  --steps <int>                 Sample steps (default 2 for SD-Turbo)\n"
              << "  --strength <float>            img2img strength, range (0,1] (default 0.14)\n"
              << "  --cfg-scale <float>           CFG scale (default 1.0 for SD-Turbo)\n"
              << "  --seed <int64>                Seed (default 424242, set -1 for random)\n"
              << "  --threads <int>               Number of CPU threads for sd.cpp\n"
              << "  --process-interval-ms <int>   Interval between frame submits (default 120)\n"
              << "  --fps <int>                   Window target FPS (default 60)\n"
              << "  --offload-to-cpu              Offload model params to CPU memory\n"
              << "  --mmap                        Enable mmap for model loading\n"
              << "  --reset-ctx-per-frame         Recreate SD context for each frame (slower, workaround for some CUDA crashes)\n"
              << "  --no-flash-attn               Disable flash attention\n"
              << "  --help, -h                    Show this help\n\n"
              << "Runtime controls:\n"
              << "  SPACE                         Toggle SD-Turbo on/off\n";
}

static bool parse_int(const std::string& text, int& out_value) {
    try {
        size_t consumed = 0;
        const int value = std::stoi(text, &consumed, 10);
        if (consumed != text.size()) {
            return false;
        }
        out_value = value;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_int64(const std::string& text, int64_t& out_value) {
    try {
        size_t consumed = 0;
        const int64_t value = std::stoll(text, &consumed, 10);
        if (consumed != text.size()) {
            return false;
        }
        out_value = value;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_float(const std::string& text, float& out_value) {
    try {
        size_t consumed = 0;
        const float value = std::stof(text, &consumed);
        if (consumed != text.size()) {
            return false;
        }
        out_value = value;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_args(int argc, char** argv, AppConfig& config, bool& show_help) {
    show_help = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next_value        = [&](const std::string& option) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("Missing value for option: " + option);
                }
                ++i;
                return argv[i];
            };

            if (arg == "--help" || arg == "-h") {
                show_help = true;
                return true;
            }

            if (arg == "--model" || arg == "-m") {
                config.model_path = next_value(arg);
                continue;
            }
            if (arg == "--taesd" || arg == "--tae") {
                config.taesd_path = next_value(arg);
                continue;
            }
            if (arg == "--vae") {
                config.vae_path = next_value(arg);
                continue;
            }
            if (arg == "--prompt" || arg == "-p") {
                config.prompt = next_value(arg);
                continue;
            }
            if (arg == "--negative-prompt" || arg == "-n") {
                config.negative_prompt = next_value(arg);
                continue;
            }
            if (arg == "--width" || arg == "-W") {
                if (!parse_int(next_value(arg), config.width)) {
                    throw std::runtime_error("Invalid integer for --width");
                }
                continue;
            }
            if (arg == "--height" || arg == "-H") {
                if (!parse_int(next_value(arg), config.height)) {
                    throw std::runtime_error("Invalid integer for --height");
                }
                continue;
            }
            if (arg == "--steps") {
                if (!parse_int(next_value(arg), config.steps)) {
                    throw std::runtime_error("Invalid integer for --steps");
                }
                continue;
            }
            if (arg == "--strength") {
                if (!parse_float(next_value(arg), config.strength)) {
                    throw std::runtime_error("Invalid float for --strength");
                }
                continue;
            }
            if (arg == "--cfg-scale") {
                if (!parse_float(next_value(arg), config.cfg_scale)) {
                    throw std::runtime_error("Invalid float for --cfg-scale");
                }
                continue;
            }
            if (arg == "--seed") {
                if (!parse_int64(next_value(arg), config.seed)) {
                    throw std::runtime_error("Invalid int64 for --seed");
                }
                continue;
            }
            if (arg == "--threads") {
                if (!parse_int(next_value(arg), config.threads)) {
                    throw std::runtime_error("Invalid integer for --threads");
                }
                continue;
            }
            if (arg == "--process-interval-ms") {
                if (!parse_int(next_value(arg), config.process_interval_ms)) {
                    throw std::runtime_error("Invalid integer for --process-interval-ms");
                }
                continue;
            }
            if (arg == "--fps") {
                if (!parse_int(next_value(arg), config.target_fps)) {
                    throw std::runtime_error("Invalid integer for --fps");
                }
                continue;
            }
            if (arg == "--offload-to-cpu") {
                config.offload_to_cpu = true;
                continue;
            }
            if (arg == "--mmap") {
                config.enable_mmap = true;
                continue;
            }
            if (arg == "--reset-ctx-per-frame") {
                config.reset_ctx_per_frame = true;
                continue;
            }
            if (arg == "--no-flash-attn") {
                config.flash_attn = false;
                continue;
            }

            throw std::runtime_error("Unknown option: " + arg);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Argument parse error: " << ex.what() << '\n';
        return false;
    }

    if (config.model_path.empty()) {
        std::cerr << "Missing required option: --model\n";
        return false;
    }
    if (!std::filesystem::exists(config.model_path)) {
        std::cerr << "Model file not found: " << config.model_path << '\n';
        return false;
    }
    if (!config.taesd_path.empty() && !std::filesystem::exists(config.taesd_path)) {
        std::cerr << "TAESD file not found: " << config.taesd_path << '\n';
        return false;
    }
    if (!config.vae_path.empty() && !std::filesystem::exists(config.vae_path)) {
        std::cerr << "VAE file not found: " << config.vae_path << '\n';
        return false;
    }
    if (config.width <= 0 || config.height <= 0) {
        std::cerr << "Width/height must be > 0\n";
        return false;
    }
    if ((config.width % 64) != 0 || (config.height % 64) != 0) {
        std::cerr << "Width and height must be multiples of 64\n";
        return false;
    }
    if (config.steps <= 0) {
        std::cerr << "Steps must be > 0\n";
        return false;
    }
    if (!(config.strength > 0.0f && config.strength <= 1.0f)) {
        std::cerr << "Strength must be in range (0, 1]\n";
        return false;
    }
    if (config.cfg_scale < 0.0f) {
        std::cerr << "CFG scale must be >= 0\n";
        return false;
    }
    if (config.process_interval_ms < 10) {
        std::cerr << "process-interval-ms must be >= 10\n";
        return false;
    }
    if (config.target_fps <= 0) {
        std::cerr << "fps must be > 0\n";
        return false;
    }

    return true;
}

class SdTurboProcessor {
public:
    explicit SdTurboProcessor(AppConfig config)
        : config_(std::move(config)) {
        sd_set_log_callback(sd_log_callback, nullptr);
        worker_        = std::thread(&SdTurboProcessor::worker_loop, this);

        std::unique_lock<std::mutex> lock(mutex_);
        cv_init_.wait(lock, [&]() { return init_done_; });
        if (!init_ok_) {
            throw std::runtime_error(last_error_.empty() ? "SD worker init failed" : last_error_);
        }
    }

    SdTurboProcessor(const SdTurboProcessor&) = delete;
    SdTurboProcessor& operator=(const SdTurboProcessor&) = delete;

    ~SdTurboProcessor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    bool submit_frame(FramePacket frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
            return false;
        }
        pending_frame_ = std::move(frame);
        cv_.notify_one();
        return true;
    }

    bool wants_input() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return !stop_ && init_ok_ && !pending_frame_.has_value();
    }

    bool is_busy() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return busy_;
    }

    bool try_consume_output(OutputPacket& out_packet) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!latest_output_.has_value()) {
            return false;
        }
        out_packet = std::move(*latest_output_);
        latest_output_.reset();
        return true;
    }

    std::string last_error() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_error_;
    }

private:
    bool init_ctx_on_worker_thread() {
        sd_ctx_params_t ctx_params;
        sd_ctx_params_init(&ctx_params);
        ctx_params.model_path            = config_.model_path.c_str();
        ctx_params.taesd_path            = config_.taesd_path.empty() ? nullptr : config_.taesd_path.c_str();
        ctx_params.vae_path              = config_.vae_path.empty() ? nullptr : config_.vae_path.c_str();
        // Realtime pipeline is img2img, so VAE encode path is required.
        ctx_params.vae_decode_only       = false;
        // For realtime context reuse, keep model parameter buffers alive across frames.
        ctx_params.free_params_immediately = false;
        ctx_params.offload_params_to_cpu = config_.offload_to_cpu;
        ctx_params.flash_attn            = config_.flash_attn;
        ctx_params.enable_mmap           = config_.enable_mmap;
        if (config_.threads > 0) {
            ctx_params.n_threads = config_.threads;
        }

        ctx_ = new_sd_ctx(&ctx_params);
        if (ctx_ == nullptr) {
            return false;
        }
        sample_method_ = sd_get_default_sample_method(ctx_);
        scheduler_     = sd_get_default_scheduler(ctx_, sample_method_);
        return true;
    }

    bool process_frame(const FramePacket& input, OutputPacket& output) {
        sd_img_gen_params_t gen_params;
        sd_img_gen_params_init(&gen_params);
        gen_params.prompt                               = config_.prompt.c_str();
        gen_params.negative_prompt                      = config_.negative_prompt.c_str();
        gen_params.width                                = input.width;
        gen_params.height                               = input.height;
        gen_params.sample_params.sample_steps           = config_.steps;
        gen_params.sample_params.sample_method          = sample_method_;
        gen_params.sample_params.scheduler              = scheduler_;
        gen_params.sample_params.guidance.txt_cfg       = config_.cfg_scale;
        gen_params.sample_params.guidance.img_cfg       = config_.cfg_scale;
        // Keep img2img strength exactly as requested so low values can preserve input layout/perspective.
        gen_params.strength                             = std::max(0.01f, config_.strength);
        if (config_.seed < 0) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            gen_params.seed  = static_cast<int64_t>(ticks ^ (static_cast<long long>(input.frame_id) * 0x9E3779B97F4A7C15LL));
        } else {
            gen_params.seed = config_.seed;
        }
        gen_params.batch_count                          = 1;
        gen_params.init_image.width                     = static_cast<uint32_t>(input.width);
        gen_params.init_image.height                    = static_cast<uint32_t>(input.height);
        gen_params.init_image.channel                   = 3;
        staging_rgb_                                    = input.rgb;
        gen_params.init_image.data                      = staging_rgb_.data();

        // stable-diffusion.cpp img2img path always reads mask_image; provide a full-white mask by default.
        staging_mask_.assign(static_cast<size_t>(input.width) * static_cast<size_t>(input.height), 255);
        gen_params.mask_image.width   = static_cast<uint32_t>(input.width);
        gen_params.mask_image.height  = static_cast<uint32_t>(input.height);
        gen_params.mask_image.channel = 1;
        gen_params.mask_image.data    = staging_mask_.data();

        sd_image_t* results = generate_image(ctx_, &gen_params);
        if (results == nullptr) {
            return false;
        }
        if (results[0].data == nullptr) {
            free(results);
            return false;
        }

        const size_t pixel_count = static_cast<size_t>(input.width) * static_cast<size_t>(input.height);
        output.rgba.resize(pixel_count * 4);
        for (size_t i = 0; i < pixel_count; ++i) {
            output.rgba[i * 4 + 0] = results[0].data[i * 3 + 0];
            output.rgba[i * 4 + 1] = results[0].data[i * 3 + 1];
            output.rgba[i * 4 + 2] = results[0].data[i * 3 + 2];
            output.rgba[i * 4 + 3] = 255;
        }

        free(results[0].data);
        free(results);
        return true;
    }

    void worker_loop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            init_ok_ = init_ctx_on_worker_thread();
            init_done_ = true;
            if (!init_ok_) {
                last_error_ = "new_sd_ctx() failed on worker thread. Check model/TAESD/backend options.";
            }
        }
        cv_init_.notify_one();
        if (!init_ok_) {
            return;
        }

        while (true) {
            FramePacket current_frame;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&]() { return stop_ || pending_frame_.has_value(); });
                if (stop_) {
                    break;
                }
                current_frame = std::move(*pending_frame_);
                pending_frame_.reset();
                busy_ = true;
            }

            OutputPacket output;
            output.width    = current_frame.width;
            output.height   = current_frame.height;
            output.frame_id = current_frame.frame_id;

            const auto begin = std::chrono::steady_clock::now();
            const bool ok    = process_frame(current_frame, output);
            const auto end   = std::chrono::steady_clock::now();
            output.infer_ms  = std::chrono::duration<double, std::milli>(end - begin).count();

            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_ = false;
                if (ok) {
                    latest_output_ = std::move(output);
                    last_error_.clear();
                } else {
                    last_error_ = "SD img2img generation failed";
                }
            }

            if (config_.reset_ctx_per_frame) {
                if (ctx_ != nullptr) {
                    free_sd_ctx(ctx_);
                    ctx_ = nullptr;
                }
                const bool reinit_ok = init_ctx_on_worker_thread();
                if (!reinit_ok) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    last_error_ = "Failed to recreate SD context";
                    stop_ = true;
                }
            }
        }

        if (ctx_ != nullptr) {
            free_sd_ctx(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    AppConfig config_;
    sd_ctx_t* ctx_ = nullptr;
    enum sample_method_t sample_method_ = EULER_A_SAMPLE_METHOD;
    enum scheduler_t scheduler_ = DISCRETE_SCHEDULER;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable cv_init_;
    bool stop_ = false;
    bool init_done_ = false;
    bool init_ok_ = false;
    bool busy_ = false;
    std::optional<FramePacket> pending_frame_;
    std::optional<OutputPacket> latest_output_;
    std::string last_error_;
    std::thread worker_;
    std::vector<uint8_t> staging_rgb_;
    std::vector<uint8_t> staging_mask_;
};

static void rgba_buffer_to_rgb(const std::vector<uint8_t>& rgba, std::vector<uint8_t>& rgb_out) {
    const size_t pixel_count = rgba.size() / 4;
    rgb_out.resize(pixel_count * 3);
    for (size_t i = 0; i < pixel_count; ++i) {
        rgb_out[i * 3 + 0] = rgba[i * 4 + 0];
        rgb_out[i * 3 + 1] = rgba[i * 4 + 1];
        rgb_out[i * 3 + 2] = rgba[i * 4 + 2];
    }
}

static std::vector<uint8_t> rgba_image_to_rgb(const Image& image) {
    const size_t pixel_count = static_cast<size_t>(image.width) * static_cast<size_t>(image.height);
    std::vector<uint8_t> rgb(pixel_count * 3);

    const auto* rgba = static_cast<const uint8_t*>(image.data);
    for (size_t i = 0; i < pixel_count; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return rgb;
}

static Rectangle fit_rect(float src_w, float src_h, float dst_w, float dst_h) {
    const float scale  = std::min(dst_w / src_w, dst_h / src_h);
    const float draw_w = src_w * scale;
    const float draw_h = src_h * scale;
    Rectangle rect;
    rect.width  = draw_w;
    rect.height = draw_h;
    rect.x      = (dst_w - draw_w) * 0.5f;
    rect.y      = (dst_h - draw_h) * 0.5f;
    return rect;
}

struct SoftwareFrameBuffer {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;
    std::vector<float> depth;

    void resize(int w, int h) {
        if (w == width && h == height && !rgba.empty() && !depth.empty()) {
            return;
        }
        width = w;
        height = h;
        rgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
        depth.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    }
};

struct SoftVertex {
    float x = 0.0f;
    float y = 0.0f;
    float z = 1.0f;
};

static Color scale_color(Color c, float s) {
    const auto clamp255 = [](float v) -> unsigned char {
        return static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, v)));
    };
    c.r = clamp255(c.r * s);
    c.g = clamp255(c.g * s);
    c.b = clamp255(c.b * s);
    return c;
}

static void clear_software_buffer(SoftwareFrameBuffer& frame, Color sky_top, Color sky_bottom) {
    const float inv_h = frame.height > 1 ? 1.0f / static_cast<float>(frame.height - 1) : 0.0f;
    for (int y = 0; y < frame.height; ++y) {
        const float t = static_cast<float>(y) * inv_h;
        const Color row_color = {
            static_cast<unsigned char>(sky_top.r + (sky_bottom.r - sky_top.r) * t),
            static_cast<unsigned char>(sky_top.g + (sky_bottom.g - sky_top.g) * t),
            static_cast<unsigned char>(sky_top.b + (sky_bottom.b - sky_top.b) * t),
            255
        };
        for (int x = 0; x < frame.width; ++x) {
            const size_t pix = static_cast<size_t>(y) * static_cast<size_t>(frame.width) + static_cast<size_t>(x);
            const size_t idx = pix * 4;
            frame.rgba[idx + 0] = row_color.r;
            frame.rgba[idx + 1] = row_color.g;
            frame.rgba[idx + 2] = row_color.b;
            frame.rgba[idx + 3] = 255;
            frame.depth[pix] = std::numeric_limits<float>::infinity();
        }
    }
}

static Vector4 transform_point4(const Matrix& m, const Vector3& p) {
    Vector4 out = {};
    out.x = m.m0 * p.x + m.m4 * p.y + m.m8 * p.z + m.m12;
    out.y = m.m1 * p.x + m.m5 * p.y + m.m9 * p.z + m.m13;
    out.z = m.m2 * p.x + m.m6 * p.y + m.m10 * p.z + m.m14;
    out.w = m.m3 * p.x + m.m7 * p.y + m.m11 * p.z + m.m15;
    return out;
}

static bool project_world_point(const Matrix& view,
                                const Matrix& proj,
                                const Vector3& world,
                                int width,
                                int height,
                                SoftVertex& out) {
    const Vector4 v = transform_point4(view, world);
    Vector4 clip    = {};
    clip.x = proj.m0 * v.x + proj.m4 * v.y + proj.m8 * v.z + proj.m12 * v.w;
    clip.y = proj.m1 * v.x + proj.m5 * v.y + proj.m9 * v.z + proj.m13 * v.w;
    clip.z = proj.m2 * v.x + proj.m6 * v.y + proj.m10 * v.z + proj.m14 * v.w;
    clip.w = proj.m3 * v.x + proj.m7 * v.y + proj.m11 * v.z + proj.m15 * v.w;
    if (clip.w <= 0.01f) {
        return false;
    }

    const float inv_w = 1.0f / clip.w;
    const float ndc_x = clip.x * inv_w;
    const float ndc_y = clip.y * inv_w;
    const float ndc_z = clip.z * inv_w;

    if (ndc_z < -1.2f || ndc_z > 1.2f) {
        return false;
    }

    out.x = (ndc_x * 0.5f + 0.5f) * static_cast<float>(width - 1);
    out.y = (1.0f - (ndc_y * 0.5f + 0.5f)) * static_cast<float>(height - 1);
    out.z = ndc_z * 0.5f + 0.5f;
    return true;
}

static float edge_function(const SoftVertex& a, const SoftVertex& b, float px, float py) {
    return (px - a.x) * (b.y - a.y) - (py - a.y) * (b.x - a.x);
}

static void raster_triangle(SoftwareFrameBuffer& frame,
                            const SoftVertex& v0,
                            const SoftVertex& v1,
                            const SoftVertex& v2,
                            Color color) {
    const float area = edge_function(v0, v1, v2.x, v2.y);
    if (std::abs(area) < 1e-6f) {
        return;
    }

    const float min_x_f = std::floor(std::min(v0.x, std::min(v1.x, v2.x)));
    const float max_x_f = std::ceil(std::max(v0.x, std::max(v1.x, v2.x)));
    const float min_y_f = std::floor(std::min(v0.y, std::min(v1.y, v2.y)));
    const float max_y_f = std::ceil(std::max(v0.y, std::max(v1.y, v2.y)));

    const int min_x = std::max(0, static_cast<int>(min_x_f));
    const int max_x = std::min(frame.width - 1, static_cast<int>(max_x_f));
    const int min_y = std::max(0, static_cast<int>(min_y_f));
    const int max_y = std::min(frame.height - 1, static_cast<int>(max_y_f));
    if (min_x > max_x || min_y > max_y) {
        return;
    }

    const float inv_area = 1.0f / area;
    for (int y = min_y; y <= max_y; ++y) {
        const float py = static_cast<float>(y) + 0.5f;
        for (int x = min_x; x <= max_x; ++x) {
            const float px = static_cast<float>(x) + 0.5f;
            const float w0 = edge_function(v1, v2, px, py);
            const float w1 = edge_function(v2, v0, px, py);
            const float w2 = edge_function(v0, v1, px, py);

            const bool inside = ((w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) ||
                                 (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f));
            if (!inside) {
                continue;
            }

            const float b0 = w0 * inv_area;
            const float b1 = w1 * inv_area;
            const float b2 = w2 * inv_area;
            const float depth = b0 * v0.z + b1 * v1.z + b2 * v2.z;
            if (depth < 0.0f || depth > 1.0f) {
                continue;
            }

            const size_t pix = static_cast<size_t>(y) * static_cast<size_t>(frame.width) + static_cast<size_t>(x);
            if (depth >= frame.depth[pix]) {
                continue;
            }
            frame.depth[pix] = depth;
            const size_t idx = pix * 4;
            frame.rgba[idx + 0] = color.r;
            frame.rgba[idx + 1] = color.g;
            frame.rgba[idx + 2] = color.b;
            frame.rgba[idx + 3] = 255;
        }
    }
}

static void draw_software_cube(SoftwareFrameBuffer& frame,
                               const Matrix& view,
                               const Matrix& proj,
                               const Vector3& center,
                               const Vector3& size,
                               Color color) {
    const float hx = size.x * 0.5f;
    const float hy = size.y * 0.5f;
    const float hz = size.z * 0.5f;

    std::array<Vector3, 8> corners = {
        Vector3{center.x - hx, center.y - hy, center.z - hz},
        Vector3{center.x + hx, center.y - hy, center.z - hz},
        Vector3{center.x + hx, center.y + hy, center.z - hz},
        Vector3{center.x - hx, center.y + hy, center.z - hz},
        Vector3{center.x - hx, center.y - hy, center.z + hz},
        Vector3{center.x + hx, center.y - hy, center.z + hz},
        Vector3{center.x + hx, center.y + hy, center.z + hz},
        Vector3{center.x - hx, center.y + hy, center.z + hz}
    };

    std::array<SoftVertex, 8> projected = {};
    for (size_t i = 0; i < corners.size(); ++i) {
        if (!project_world_point(view, proj, corners[i], frame.width, frame.height, projected[i])) {
            return;
        }
    }

    struct TriShade {
        int a, b, c;
        float shade;
    };
    static const std::array<TriShade, 12> tris = {{
        {4, 5, 6, 1.00f}, {4, 6, 7, 1.00f},
        {1, 0, 3, 0.70f}, {1, 3, 2, 0.70f},
        {0, 4, 7, 0.83f}, {0, 7, 3, 0.83f},
        {5, 1, 2, 0.92f}, {5, 2, 6, 0.92f},
        {3, 7, 6, 1.10f}, {3, 6, 2, 1.10f},
        {0, 1, 5, 0.55f}, {0, 5, 4, 0.55f}
    }};

    for (const auto& tri : tris) {
        raster_triangle(frame,
                        projected[static_cast<size_t>(tri.a)],
                        projected[static_cast<size_t>(tri.b)],
                        projected[static_cast<size_t>(tri.c)],
                        scale_color(color, tri.shade));
    }
}

static void draw_crosshair_software(SoftwareFrameBuffer& frame) {
    const int cx = frame.width / 2;
    const int cy = frame.height / 2;
    const Color c = Color{250, 250, 250, 220};
    for (int dx = -8; dx <= 8; ++dx) {
        const int x = cx + dx;
        if (x < 0 || x >= frame.width || cy < 0 || cy >= frame.height) {
            continue;
        }
        const size_t idx = (static_cast<size_t>(cy) * static_cast<size_t>(frame.width) + static_cast<size_t>(x)) * 4;
        frame.rgba[idx + 0] = c.r;
        frame.rgba[idx + 1] = c.g;
        frame.rgba[idx + 2] = c.b;
        frame.rgba[idx + 3] = 255;
    }
    for (int dy = -8; dy <= 8; ++dy) {
        const int y = cy + dy;
        if (y < 0 || y >= frame.height || cx < 0 || cx >= frame.width) {
            continue;
        }
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(frame.width) + static_cast<size_t>(cx)) * 4;
        frame.rgba[idx + 0] = c.r;
        frame.rgba[idx + 1] = c.g;
        frame.rgba[idx + 2] = c.b;
        frame.rgba[idx + 3] = 255;
    }
}

struct CityBuilding {
    Vector3 position = {0.0f, 0.0f, 0.0f};
    Vector3 size     = {1.0f, 1.0f, 1.0f};
    Color color      = GRAY;
};

struct CityCar {
    bool along_x      = true;
    bool flying       = false;
    float lane_coord  = 0.0f;
    float base_offset = 0.0f;
    float speed       = 0.0f;
    float y           = 0.0f;
    float length      = 1.8f;
    float width       = 0.9f;
    float height      = 0.7f;
    Color color       = RED;
};

struct CityScene {
    float world_half_extent = 84.0f;
    float road_spacing      = 14.0f;
    float road_width        = 4.0f;
    std::vector<float> roads;
    std::vector<CityBuilding> buildings;
    std::vector<CityCar> ground_cars;
    std::vector<CityCar> flying_cars;
};

static float wrap_repeat(float value, float min_v, float max_v) {
    const float range = max_v - min_v;
    if (range <= 0.0f) {
        return min_v;
    }
    float wrapped = std::fmod(value - min_v, range);
    if (wrapped < 0.0f) {
        wrapped += range;
    }
    return min_v + wrapped;
}

template <size_t N>
static Color random_palette_color(std::mt19937& rng, const std::array<Color, N>& palette) {
    std::uniform_int_distribution<int> pick(0, static_cast<int>(palette.size()) - 1);
    return palette[static_cast<size_t>(pick(rng))];
}

static CityScene build_pcg_city_scene(uint32_t seed) {
    CityScene city;
    std::mt19937 rng(seed);

    for (float pos = -city.world_half_extent; pos <= city.world_half_extent + 0.1f; pos += city.road_spacing) {
        city.roads.push_back(pos);
    }

    std::uniform_real_distribution<float> height_dist(7.0f, 46.0f);
    std::uniform_real_distribution<float> footprint_scale(0.45f, 0.85f);
    std::uniform_real_distribution<float> jitter_dist(-0.7f, 0.7f);
    std::uniform_real_distribution<float> neon_boost(0.85f, 1.15f);
    std::uniform_real_distribution<float> extra_building_chance(0.0f, 1.0f);

    const std::array<Color, 8> building_palette = {
        Color{58, 78, 110, 255},
        Color{66, 88, 128, 255},
        Color{70, 98, 134, 255},
        Color{86, 92, 108, 255},
        Color{94, 104, 128, 255},
        Color{84, 74, 112, 255},
        Color{68, 110, 118, 255},
        Color{82, 84, 96, 255}
    };

    for (size_t ix = 0; ix + 1 < city.roads.size(); ++ix) {
        for (size_t iz = 0; iz + 1 < city.roads.size(); ++iz) {
            const float x0 = city.roads[ix] + city.road_width * 0.5f;
            const float x1 = city.roads[ix + 1] - city.road_width * 0.5f;
            const float z0 = city.roads[iz] + city.road_width * 0.5f;
            const float z1 = city.roads[iz + 1] - city.road_width * 0.5f;

            const float lot_w = x1 - x0;
            const float lot_d = z1 - z0;
            if (lot_w < 2.5f || lot_d < 2.5f) {
                continue;
            }

            const float center_x = (x0 + x1) * 0.5f;
            const float center_z = (z0 + z1) * 0.5f;

            const float base_w = lot_w * footprint_scale(rng);
            const float base_d = lot_d * footprint_scale(rng);
            const float h      = height_dist(rng);

            Color c = random_palette_color(rng, building_palette);
            const float boost = neon_boost(rng);
            c.r = static_cast<unsigned char>(std::min(255.0f, c.r * boost));
            c.g = static_cast<unsigned char>(std::min(255.0f, c.g * boost));
            c.b = static_cast<unsigned char>(std::min(255.0f, c.b * boost));

            city.buildings.push_back(CityBuilding{
                Vector3{center_x + jitter_dist(rng), h * 0.5f, center_z + jitter_dist(rng)},
                Vector3{base_w, h, base_d},
                c});

            if (extra_building_chance(rng) < 0.22f) {
                const float h2 = height_dist(rng) * 0.55f;
                city.buildings.push_back(CityBuilding{
                    Vector3{center_x + jitter_dist(rng) * 1.8f, h2 * 0.5f, center_z + jitter_dist(rng) * 1.8f},
                    Vector3{base_w * 0.45f, h2, base_d * 0.45f},
                    Color{static_cast<unsigned char>(std::min(255, c.r + 20)),
                          static_cast<unsigned char>(std::min(255, c.g + 20)),
                          static_cast<unsigned char>(std::min(255, c.b + 20)),
                          255}});
            }
        }
    }

    std::uniform_real_distribution<float> offset_dist(-city.world_half_extent, city.world_half_extent);
    std::uniform_real_distribution<float> speed_ground(5.0f, 11.0f);
    std::uniform_real_distribution<float> speed_air(10.0f, 19.0f);
    std::uniform_real_distribution<float> random_sign(0.0f, 1.0f);
    std::uniform_real_distribution<float> flight_height(7.0f, 14.0f);

    const std::array<Color, 7> car_palette = {
        Color{230, 82, 65, 255},
        Color{68, 165, 242, 255},
        Color{255, 190, 73, 255},
        Color{128, 230, 170, 255},
        Color{196, 126, 255, 255},
        Color{242, 117, 184, 255},
        Color{90, 220, 230, 255}
    };

    for (size_t i = 0; i < city.roads.size(); ++i) {
        const float road = city.roads[i];
        const float lane_a = road - city.road_width * 0.22f;
        const float lane_b = road + city.road_width * 0.22f;

        for (int k = 0; k < 3; ++k) {
            CityCar car_x;
            car_x.along_x      = true;
            car_x.flying       = false;
            car_x.lane_coord   = (k % 2 == 0) ? lane_a : lane_b;
            car_x.base_offset  = offset_dist(rng);
            car_x.speed        = speed_ground(rng) * (random_sign(rng) > 0.5f ? 1.0f : -1.0f);
            car_x.y            = 0.45f;
            car_x.length       = 1.7f;
            car_x.width        = 0.85f;
            car_x.height       = 0.65f;
            car_x.color        = random_palette_color(rng, car_palette);
            city.ground_cars.push_back(car_x);

            CityCar car_z = car_x;
            car_z.along_x = false;
            car_z.lane_coord = (k % 2 == 0) ? lane_b : lane_a;
            city.ground_cars.push_back(car_z);
        }

        if (i % 2 == 0) {
            for (int k = 0; k < 2; ++k) {
                CityCar fly;
                fly.along_x      = (k % 2 == 0);
                fly.flying       = true;
                fly.lane_coord   = (k % 2 == 0) ? lane_a : lane_b;
                fly.base_offset  = offset_dist(rng);
                fly.speed        = speed_air(rng) * (random_sign(rng) > 0.5f ? 1.0f : -1.0f);
                fly.y            = flight_height(rng);
                fly.length       = 2.1f;
                fly.width        = 1.0f;
                fly.height       = 0.8f;
                fly.color        = Color{140, 245, 255, 255};
                city.flying_cars.push_back(fly);
            }
        }
    }

    return city;
}

static void draw_city_vehicle_soft(SoftwareFrameBuffer& frame,
                                   const Matrix& view,
                                   const Matrix& proj,
                                   const CityCar& car,
                                   float time_sec,
                                   float extent) {
    const float min_track = -extent - 6.0f;
    const float max_track = extent + 6.0f;
    const float travel    = wrap_repeat(car.base_offset + car.speed * time_sec, min_track, max_track);

    Vector3 pos = {};
    Vector3 size = {};

    if (car.along_x) {
        pos  = Vector3{travel, car.y, car.lane_coord};
        size = Vector3{car.length, car.height, car.width};
    } else {
        pos  = Vector3{car.lane_coord, car.y, travel};
        size = Vector3{car.width, car.height, car.length};
    }

    if (car.flying) {
        pos.y += 0.30f * std::sin(time_sec * 2.3f + car.base_offset * 0.07f);
        const float beam_h = std::max(0.2f, pos.y - 0.15f);
        draw_software_cube(frame, view, proj, Vector3{pos.x, beam_h * 0.5f, pos.z}, Vector3{0.08f, beam_h, 0.08f}, Color{90, 210, 255, 255});
    }

    draw_software_cube(frame, view, proj, pos, size, car.color);
}

static void draw_city_vehicle_raylib(const CityCar& car, float time_sec, float extent) {
    const float min_track = -extent - 6.0f;
    const float max_track = extent + 6.0f;
    const float travel    = wrap_repeat(car.base_offset + car.speed * time_sec, min_track, max_track);

    Vector3 pos = {};
    Vector3 size = {};

    if (car.along_x) {
        pos  = Vector3{travel, car.y, car.lane_coord};
        size = Vector3{car.length, car.height, car.width};
    } else {
        pos  = Vector3{car.lane_coord, car.y, travel};
        size = Vector3{car.width, car.height, car.length};
    }

    if (car.flying) {
        pos.y += 0.30f * std::sin(time_sec * 2.3f + car.base_offset * 0.07f);
        const float beam_h = std::max(0.2f, pos.y - 0.15f);
        DrawCube(Vector3{pos.x, beam_h * 0.5f, pos.z}, 0.08f, beam_h, 0.08f, Color{90, 210, 255, 180});
    }

    DrawCube(pos, size.x, size.y, size.z, car.color);
}

static void draw_demo_scene_raylib(const Camera3D& camera,
                                   const CityScene& city,
                                   float time_sec,
                                   bool mouse_look_enabled) {
    (void)mouse_look_enabled;
    BeginMode3D(camera);

    DrawCube(Vector3{0.0f, -0.06f, 0.0f},
             city.world_half_extent * 2.8f,
             0.12f,
             city.world_half_extent * 2.8f,
             Color{33, 40, 46, 255});

    for (float road_z : city.roads) {
        DrawCube(Vector3{0.0f, 0.03f, road_z},
                 city.world_half_extent * 2.4f,
                 0.05f,
                 city.road_width,
                 Color{58, 63, 70, 255});
    }

    for (float road_x : city.roads) {
        DrawCube(Vector3{road_x, 0.03f, 0.0f},
                 city.road_width,
                 0.05f,
                 city.world_half_extent * 2.4f,
                 Color{58, 63, 70, 255});
    }

    const float max_obj_dist_sq = (city.world_half_extent * 1.8f) * (city.world_half_extent * 1.8f);
    for (const CityBuilding& b : city.buildings) {
        const float dx = b.position.x - camera.position.x;
        const float dz = b.position.z - camera.position.z;
        if ((dx * dx + dz * dz) > max_obj_dist_sq) {
            continue;
        }
        DrawCube(b.position, b.size.x, b.size.y, b.size.z, b.color);
    }

    for (const CityCar& car : city.ground_cars) {
        draw_city_vehicle_raylib(car, time_sec, city.world_half_extent * 1.15f);
    }
    for (const CityCar& car : city.flying_cars) {
        draw_city_vehicle_raylib(car, time_sec, city.world_half_extent * 1.2f);
    }

    EndMode3D();
}

struct BasicSceneLighting {
    Shader shader = {};
    int loc_light_dir = -1;
    int loc_light_color = -1;
    int loc_ambient_color = -1;
    int loc_view_pos = -1;
    bool valid = false;
};

static BasicSceneLighting load_basic_scene_lighting() {
    static const char* lighting_vs = R"(
#version 330
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec3 vertexNormal;
in vec4 vertexColor;

uniform mat4 mvp;
uniform mat4 matModel;
uniform mat4 matNormal;

out vec3 fragPos;
out vec3 fragNormal;
out vec4 fragColor;

void main() {
    vec4 worldPos = matModel * vec4(vertexPosition, 1.0);
    fragPos = worldPos.xyz;
    fragNormal = normalize((matNormal * vec4(vertexNormal, 0.0)).xyz);
    fragColor = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)";

    static const char* lighting_fs = R"(
#version 330
in vec3 fragPos;
in vec3 fragNormal;
in vec4 fragColor;

uniform vec3 lightDir;
uniform vec3 lightColor;
uniform vec4 ambientColor;
uniform vec3 viewPos;

out vec4 finalColor;

void main() {
    vec3 N = normalize(fragNormal);
    vec3 L = normalize(-lightDir);
    float diff = max(dot(N, L), 0.0);

    vec3 V = normalize(viewPos - fragPos);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 24.0) * 0.18;

    vec3 base = fragColor.rgb;
    vec3 ambient = ambientColor.rgb * ambientColor.a * base;
    vec3 diffuse = diff * lightColor * base;
    vec3 specular = spec * lightColor;

    finalColor = vec4(ambient + diffuse + specular, fragColor.a);
}
)";

    BasicSceneLighting lighting = {};
    lighting.shader = LoadShaderFromMemory(lighting_vs, lighting_fs);
    if (lighting.shader.id == 0) {
        return lighting;
    }

    lighting.loc_light_dir = GetShaderLocation(lighting.shader, "lightDir");
    lighting.loc_light_color = GetShaderLocation(lighting.shader, "lightColor");
    lighting.loc_ambient_color = GetShaderLocation(lighting.shader, "ambientColor");
    lighting.loc_view_pos = GetShaderLocation(lighting.shader, "viewPos");

    const float light_dir[3] = {0.36f, -1.0f, 0.28f};
    const float light_color[3] = {1.0f, 0.96f, 0.88f};
    const float ambient_color[4] = {0.20f, 0.24f, 0.30f, 0.85f};
    if (lighting.loc_light_dir >= 0) {
        SetShaderValue(lighting.shader, lighting.loc_light_dir, light_dir, SHADER_UNIFORM_VEC3);
    }
    if (lighting.loc_light_color >= 0) {
        SetShaderValue(lighting.shader, lighting.loc_light_color, light_color, SHADER_UNIFORM_VEC3);
    }
    if (lighting.loc_ambient_color >= 0) {
        SetShaderValue(lighting.shader, lighting.loc_ambient_color, ambient_color, SHADER_UNIFORM_VEC4);
    }

    lighting.valid = true;
    return lighting;
}

static void draw_crosshair_overlay() {
    const int cx = GetScreenWidth() / 2;
    const int cy = GetScreenHeight() / 2;
    DrawLine(cx - 8, cy, cx + 8, cy, Fade(RAYWHITE, 0.85f));
    DrawLine(cx, cy - 8, cx, cy + 8, Fade(RAYWHITE, 0.85f));
}

static void draw_demo_scene(SoftwareFrameBuffer& frame,
                            const Camera3D& camera,
                            const CityScene& city,
                            float time_sec,
                            bool mouse_look_enabled) {
    clear_software_buffer(frame, Color{140, 176, 214, 255}, Color{84, 108, 138, 255});

    const Matrix view = MatrixLookAt(camera.position, camera.target, camera.up);
    const Matrix proj = MatrixPerspective(camera.fovy * DEG2RAD,
                                          static_cast<float>(frame.width) / static_cast<float>(frame.height),
                                          0.05f,
                                          380.0f);

    draw_software_cube(frame,
                       view,
                       proj,
                       Vector3{0.0f, -0.06f, 0.0f},
                       Vector3{city.world_half_extent * 2.8f, 0.12f, city.world_half_extent * 2.8f},
                       Color{33, 40, 46, 255});

    for (float road_z : city.roads) {
        draw_software_cube(frame,
                           view,
                           proj,
                           Vector3{0.0f, 0.03f, road_z},
                           Vector3{city.world_half_extent * 2.4f, 0.05f, city.road_width},
                           Color{58, 63, 70, 255});
    }

    for (float road_x : city.roads) {
        draw_software_cube(frame,
                           view,
                           proj,
                           Vector3{road_x, 0.03f, 0.0f},
                           Vector3{city.road_width, 0.05f, city.world_half_extent * 2.4f},
                           Color{58, 63, 70, 255});
    }

    const float max_obj_dist_sq = (city.world_half_extent * 1.8f) * (city.world_half_extent * 1.8f);
    for (const CityBuilding& b : city.buildings) {
        const float dx = b.position.x - camera.position.x;
        const float dz = b.position.z - camera.position.z;
        if ((dx * dx + dz * dz) > max_obj_dist_sq) {
            continue;
        }
        draw_software_cube(frame, view, proj, b.position, b.size, b.color);
    }

    for (const CityCar& car : city.ground_cars) {
        draw_city_vehicle_soft(frame, view, proj, car, time_sec, city.world_half_extent * 1.15f);
    }
    for (const CityCar& car : city.flying_cars) {
        draw_city_vehicle_soft(frame, view, proj, car, time_sec, city.world_half_extent * 1.2f);
    }

    if (mouse_look_enabled) {
        draw_crosshair_software(frame);
    }
}

static const char* raylib_graphics_backend_label() {
#if defined(GRAPHICS_API_OPENGL_SOFTWARE)
    return "raylib software renderer";
#elif defined(GRAPHICS_API_OPENGL_43)
    return "OpenGL 4.3";
#elif defined(GRAPHICS_API_OPENGL_33)
    return "OpenGL 3.3";
#elif defined(GRAPHICS_API_OPENGL_21)
    return "OpenGL 2.1";
#elif defined(GRAPHICS_API_OPENGL_11)
    return "OpenGL 1.1";
#elif defined(GRAPHICS_API_OPENGL_ES2)
    return "OpenGL ES 2.0";
#elif defined(GRAPHICS_API_OPENGL_ES3)
    return "OpenGL ES 3.0";
#else
    return "unknown graphics backend";
#endif
}

int main(int argc, char** argv) {
    AppConfig config;
    bool show_help = false;
    if (!parse_args(argc, argv, config, show_help)) {
        print_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    std::unique_ptr<SdTurboProcessor> sd_processor;
    try {
        sd_processor = std::make_unique<SdTurboProcessor>(config);
    } catch (const std::exception& ex) {
        std::cerr << "Failed to initialize SD pipeline: " << ex.what() << '\n';
        return 1;
    }

    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT);
    InitWindow(1280, 720, "raylib + stable-diffusion.cpp (SD-Turbo realtime img2img)");
    SetTargetFPS(config.target_fps);

    RenderTexture2D scene_target = LoadRenderTexture(config.width, config.height);
    SetTextureFilter(scene_target.texture, TEXTURE_FILTER_BILINEAR);

    Image empty_img             = GenImageColor(config.width, config.height, BLACK);
    Texture2D processed_texture = LoadTextureFromImage(empty_img);
    SetTextureFilter(processed_texture, TEXTURE_FILTER_BILINEAR);
    UnloadImage(empty_img);

    const std::string model_name = std::filesystem::path(config.model_path).filename().string();
    const CityScene city_scene   = build_pcg_city_scene(1337);
    Camera3D camera              = {};
    camera.position              = Vector3{0.0f, 1.8f, -20.0f};
    camera.target                = Vector3{0.0f, 1.8f, -10.0f};
    camera.up                    = Vector3{0.0f, 1.0f, 0.0f};
    camera.fovy                  = 65.0f;
    camera.projection            = CAMERA_PERSPECTIVE;
    bool mouse_look_enabled      = true;
    DisableCursor();
    BasicSceneLighting scene_lighting = load_basic_scene_lighting();
    if (!scene_lighting.valid) {
        std::cerr << "Warning: scene lighting shader failed to load, fallback to unlit rendering.\n";
    }

    bool sd_enabled        = true;
    bool has_processed     = false;
    uint64_t frame_index   = 0;
    uint64_t shown_frame   = 0;
    double last_infer_ms   = 0.0;
    double last_submit_ms  = -1e9;

    std::cout << "raylib graphics backend: " << raylib_graphics_backend_label() << '\n';

    while (!WindowShouldClose()) {
        if (IsKeyPressed(KEY_SPACE)) {
            sd_enabled = !sd_enabled;
        }
        if (IsKeyPressed(KEY_TAB)) {
            mouse_look_enabled = !mouse_look_enabled;
            if (mouse_look_enabled) {
                DisableCursor();
            } else {
                EnableCursor();
            }
        }
        if (mouse_look_enabled) {
            UpdateCamera(&camera, CAMERA_FIRST_PERSON);
        }
        if (camera.position.y < 0.9f) {
            const float delta_y = 0.9f - camera.position.y;
            camera.position.y += delta_y;
            camera.target.y += delta_y;
        }

        const float time_sec = static_cast<float>(GetTime());
        BeginTextureMode(scene_target);
        ClearBackground(Color{16, 20, 28, 255});
        if (scene_lighting.valid) {
            const float view_pos[3] = {camera.position.x, camera.position.y, camera.position.z};
            if (scene_lighting.loc_view_pos >= 0) {
                SetShaderValue(scene_lighting.shader, scene_lighting.loc_view_pos, view_pos, SHADER_UNIFORM_VEC3);
            }
            BeginShaderMode(scene_lighting.shader);
            draw_demo_scene_raylib(camera, city_scene, time_sec, mouse_look_enabled);
            EndShaderMode();
        } else {
            draw_demo_scene_raylib(camera, city_scene, time_sec, mouse_look_enabled);
        }
        EndTextureMode();

        const double now_ms = GetTime() * 1000.0;
        if (sd_enabled && (now_ms - last_submit_ms) >= config.process_interval_ms && sd_processor->wants_input()) {
            Image capture = LoadImageFromTexture(scene_target.texture);
            ImageFlipVertical(&capture);
            ImageFormat(&capture, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
            FramePacket packet;
            packet.width    = config.width;
            packet.height   = config.height;
            packet.frame_id = frame_index;
            packet.rgb      = rgba_image_to_rgb(capture);
            sd_processor->submit_frame(std::move(packet));
            UnloadImage(capture);
            last_submit_ms = now_ms;
        }

        OutputPacket output;
        if (sd_processor->try_consume_output(output)) {
            if (!output.rgba.empty() &&
                output.width == config.width &&
                output.height == config.height) {
                UpdateTexture(processed_texture, output.rgba.data());
                has_processed = true;
                shown_frame = output.frame_id;
                last_infer_ms = output.infer_ms;
            }
        }

        const Rectangle out_src   = {0.0f, 0.0f, static_cast<float>(config.width), static_cast<float>(config.height)};
        const Rectangle scene_src = {0.0f, 0.0f, static_cast<float>(scene_target.texture.width), -static_cast<float>(scene_target.texture.height)};
        const Rectangle dst_rect  = fit_rect(static_cast<float>(config.width),
                                             static_cast<float>(config.height),
                                             static_cast<float>(GetScreenWidth()),
                                             static_cast<float>(GetScreenHeight()));

        BeginDrawing();
        ClearBackground(BLACK);

        if (sd_enabled && has_processed) {
            DrawTexturePro(processed_texture, out_src, dst_rect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        } else {
            DrawTexturePro(scene_target.texture, scene_src, dst_rect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        }

        if (sd_enabled && has_processed) {
            const float pip_w = std::min(420.0f, static_cast<float>(GetScreenWidth()) * 0.36f);
            const float pip_h = pip_w * static_cast<float>(config.height) / static_cast<float>(config.width);
            const Rectangle pip = {static_cast<float>(GetScreenWidth()) - pip_w - 20.0f, 20.0f, pip_w, pip_h};
            DrawRectangle(static_cast<int>(pip.x - 2.0f), static_cast<int>(pip.y - 2.0f), static_cast<int>(pip.width + 4.0f), static_cast<int>(pip.height + 4.0f), Fade(BLACK, 0.5f));
            DrawTexturePro(scene_target.texture, scene_src, pip, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
            DrawRectangleLinesEx(pip, 2.0f, SKYBLUE);
            DrawText("raw frame (PiP)", static_cast<int>(pip.x + 8.0f), static_cast<int>(pip.y + 8.0f), 18, SKYBLUE);
        }

        const int diag_size = 30;
        const int pulse = static_cast<int>((std::sin(time_sec * 2.0f) * 0.5f + 0.5f) * 255.0f);
        DrawRectangle(20, 20, diag_size, diag_size, Color{static_cast<unsigned char>(pulse), 220, 80, 255});
        DrawRectangleLines(20, 20, diag_size, diag_size, WHITE);
        DrawFPS(60, 18);

        const int hud_y = GetScreenHeight() - 164;
        DrawRectangle(14, hud_y, 940, 148, Fade(BLACK, 0.58f));
        DrawText(TextFormat("SPACE: SD-Turbo %s", sd_enabled ? "ON" : "OFF"),
                 26,
                 hud_y + 10,
                 24,
                 sd_enabled ? LIME : ORANGE);
        DrawText(TextFormat("steps=%d  strength=%.2f  cfg=%.2f  inference=%.0f ms  worker=%s  frame=%llu",
                            config.steps,
                            config.strength,
                            config.cfg_scale,
                            last_infer_ms,
                            sd_processor->is_busy() ? "busy" : "idle",
                            static_cast<unsigned long long>(shown_frame)),
                 26,
                 hud_y + 44,
                 20,
                 RAYWHITE);
        DrawText(TextFormat("model=%s", model_name.c_str()),
                 26,
                 hud_y + 70,
                 18,
                 LIGHTGRAY);
        DrawText(TextFormat("render=%s", raylib_graphics_backend_label()),
                 26,
                 hud_y + 90,
                 18,
                 LIGHTGRAY);
        DrawText("PCG city with cube buildings, cube cars, and flying cube cars",
                 26,
                 hud_y + 110,
                 18,
                 SKYBLUE);
        DrawText("WASD move | mouse look | TAB lock/unlock cursor | output updates every few frames",
                 26,
                 hud_y + 130,
                 16,
                 LIGHTGRAY);
        if (mouse_look_enabled) {
            draw_crosshair_overlay();
        }

        if (sd_enabled && !has_processed) {
            DrawText("Waiting for first SD-Turbo frame...", 26, 88, 24, YELLOW);
        }

        const std::string error = sd_processor->last_error();
        if (!error.empty()) {
            DrawRectangle(14, 14, 640, 40, Fade(BLACK, 0.68f));
            DrawText(TextFormat("SD Error: %s", error.c_str()), 24, 24, 18, RED);
        }

        EndDrawing();
        ++frame_index;
    }

    UnloadRenderTexture(scene_target);
    UnloadTexture(processed_texture);
    if (scene_lighting.valid) {
        UnloadShader(scene_lighting.shader);
    }
    EnableCursor();
    CloseWindow();
    return 0;
}
