#include "stable-diffusion.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct ReproConfig {
    std::string model_path;
    std::string taesd_path;
    std::string vae_path;
    std::string prompt          = "test prompt";
    std::string negative_prompt = "blurry, low quality";
    int width                   = 512;
    int height                  = 512;
    int steps                   = 2;
    float strength              = 0.6f;
    float cfg_scale             = 1.0f;
    int iterations              = 3;
    int threads                 = 0;
    bool flash_attn             = true;
    bool offload_to_cpu         = false;
    bool enable_mmap            = false;
    bool use_img2img            = true;
};

static void print_usage(const char* exe_name) {
    std::cout
        << "Usage:\n"
        << "  " << exe_name << " --model <path> [options]\n\n"
        << "Options:\n"
        << "  --model <path>           Path to model file\n"
        << "  --taesd <path>           Path to TAESD model file\n"
        << "  --vae <path>             Path to VAE model file\n"
        << "  --width <int>            Width (default 512)\n"
        << "  --height <int>           Height (default 512)\n"
        << "  --steps <int>            Steps (default 2)\n"
        << "  --strength <float>       Img2img strength (default 0.6)\n"
        << "  --cfg-scale <float>      CFG scale (default 1.0)\n"
        << "  --iterations <int>       Number of repeated calls (default 3)\n"
        << "  --threads <int>          Number of CPU threads\n"
        << "  --offload-to-cpu         Offload params to CPU\n"
        << "  --mmap                   Enable mmap\n"
        << "  --no-flash-attn          Disable flash attention\n"
        << "  --txt2img                Run txt2img instead of img2img\n"
        << "  --help                   Show help\n";
}

static bool parse_int(const std::string& text, int& value) {
    try {
        size_t consumed = 0;
        int parsed      = std::stoi(text, &consumed, 10);
        if (consumed != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_float(const std::string& text, float& value) {
    try {
        size_t consumed = 0;
        float parsed    = std::stof(text, &consumed);
        if (consumed != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_args(int argc, char** argv, ReproConfig& config, bool& show_help) {
    show_help = false;

    auto next_value = [&](int& i, const std::string& option) -> std::string {
        if (i + 1 >= argc) {
            throw std::runtime_error("Missing value for option: " + option);
        }
        ++i;
        return argv[i];
    };

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];

            if (arg == "--help" || arg == "-h") {
                show_help = true;
                return true;
            }
            if (arg == "--model") {
                config.model_path = next_value(i, arg);
                continue;
            }
            if (arg == "--taesd" || arg == "--tae") {
                config.taesd_path = next_value(i, arg);
                continue;
            }
            if (arg == "--vae") {
                config.vae_path = next_value(i, arg);
                continue;
            }
            if (arg == "--width") {
                if (!parse_int(next_value(i, arg), config.width)) {
                    throw std::runtime_error("Invalid --width");
                }
                continue;
            }
            if (arg == "--height") {
                if (!parse_int(next_value(i, arg), config.height)) {
                    throw std::runtime_error("Invalid --height");
                }
                continue;
            }
            if (arg == "--steps") {
                if (!parse_int(next_value(i, arg), config.steps)) {
                    throw std::runtime_error("Invalid --steps");
                }
                continue;
            }
            if (arg == "--strength") {
                if (!parse_float(next_value(i, arg), config.strength)) {
                    throw std::runtime_error("Invalid --strength");
                }
                continue;
            }
            if (arg == "--cfg-scale") {
                if (!parse_float(next_value(i, arg), config.cfg_scale)) {
                    throw std::runtime_error("Invalid --cfg-scale");
                }
                continue;
            }
            if (arg == "--iterations") {
                if (!parse_int(next_value(i, arg), config.iterations)) {
                    throw std::runtime_error("Invalid --iterations");
                }
                continue;
            }
            if (arg == "--threads") {
                if (!parse_int(next_value(i, arg), config.threads)) {
                    throw std::runtime_error("Invalid --threads");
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
            if (arg == "--no-flash-attn") {
                config.flash_attn = false;
                continue;
            }
            if (arg == "--txt2img") {
                config.use_img2img = false;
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
        std::cerr << "Model not found: " << config.model_path << '\n';
        return false;
    }
    if (!config.taesd_path.empty() && !std::filesystem::exists(config.taesd_path)) {
        std::cerr << "TAESD not found: " << config.taesd_path << '\n';
        return false;
    }
    if (!config.vae_path.empty() && !std::filesystem::exists(config.vae_path)) {
        std::cerr << "VAE not found: " << config.vae_path << '\n';
        return false;
    }
    if (config.width <= 0 || config.height <= 0 || config.steps <= 0 || config.iterations <= 0) {
        std::cerr << "width/height/steps/iterations must be > 0\n";
        return false;
    }
    if ((config.width % 64) != 0 || (config.height % 64) != 0) {
        std::cerr << "width and height must be multiples of 64\n";
        return false;
    }
    if (!(config.strength > 0.0f && config.strength <= 1.0f)) {
        std::cerr << "strength must be in (0, 1]\n";
        return false;
    }
    return true;
}

static std::vector<uint8_t> make_test_rgb(int width, int height) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3;
            rgb[idx + 0]     = static_cast<uint8_t>((x * 255) / std::max(1, width - 1));
            rgb[idx + 1]     = static_cast<uint8_t>((y * 255) / std::max(1, height - 1));
            rgb[idx + 2]     = static_cast<uint8_t>(((x + y) * 255) / std::max(1, width + height - 2));
        }
    }
    return rgb;
}

int main(int argc, char** argv) {
    ReproConfig config;
    bool show_help = false;
    if (!parse_args(argc, argv, config, show_help)) {
        print_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    sd_ctx_params_t ctx_params;
    sd_ctx_params_init(&ctx_params);
    ctx_params.model_path            = config.model_path.c_str();
    ctx_params.taesd_path            = config.taesd_path.empty() ? nullptr : config.taesd_path.c_str();
    ctx_params.vae_path              = config.vae_path.empty() ? nullptr : config.vae_path.c_str();
    ctx_params.vae_decode_only       = false;
    ctx_params.free_params_immediately = false;
    ctx_params.offload_params_to_cpu = config.offload_to_cpu;
    ctx_params.flash_attn            = config.flash_attn;
    ctx_params.enable_mmap           = config.enable_mmap;
    if (config.threads > 0) {
        ctx_params.n_threads = config.threads;
    }

    sd_ctx_t* sd_ctx = new_sd_ctx(&ctx_params);
    if (sd_ctx == nullptr) {
        std::cerr << "new_sd_ctx() failed\n";
        return 1;
    }

    const auto sample_method = sd_get_default_sample_method(sd_ctx);
    const auto scheduler     = sd_get_default_scheduler(sd_ctx, sample_method);

    std::vector<uint8_t> init_rgb;
    std::vector<uint8_t> mask;
    if (config.use_img2img) {
        init_rgb = make_test_rgb(config.width, config.height);
        mask.assign(static_cast<size_t>(config.width) * static_cast<size_t>(config.height), 255);
    }

    sd_img_gen_params_t gen_params;
    sd_img_gen_params_init(&gen_params);
    gen_params.prompt                          = config.prompt.c_str();
    gen_params.negative_prompt                 = config.negative_prompt.c_str();
    gen_params.width                           = config.width;
    gen_params.height                          = config.height;
    gen_params.sample_params.sample_steps      = config.steps;
    gen_params.sample_params.sample_method     = sample_method;
    gen_params.sample_params.scheduler         = scheduler;
    gen_params.sample_params.guidance.txt_cfg  = config.cfg_scale;
    gen_params.sample_params.guidance.img_cfg  = config.cfg_scale;
    gen_params.strength                        = config.strength;
    gen_params.seed                            = 42;
    gen_params.batch_count                     = 1;

    if (config.use_img2img) {
        gen_params.init_image.width   = static_cast<uint32_t>(config.width);
        gen_params.init_image.height  = static_cast<uint32_t>(config.height);
        gen_params.init_image.channel = 3;
        gen_params.init_image.data    = init_rgb.data();

        gen_params.mask_image.width   = static_cast<uint32_t>(config.width);
        gen_params.mask_image.height  = static_cast<uint32_t>(config.height);
        gen_params.mask_image.channel = 1;
        gen_params.mask_image.data    = mask.data();
    }

    bool all_ok = true;
    for (int i = 0; i < config.iterations; ++i) {
        const auto start = std::chrono::high_resolution_clock::now();
        gen_params.seed  = 42 + i;
        std::cout << "[repro] iteration " << (i + 1) << "/" << config.iterations
                  << " (mode=" << (config.use_img2img ? "img2img" : "txt2img") << ")\n";

        sd_image_t* out = generate_image(sd_ctx, &gen_params);
        const auto end  = std::chrono::high_resolution_clock::now();
        const auto ms   = std::chrono::duration<double, std::milli>(end - start).count();

        if (out == nullptr) {
            std::cerr << "[repro] generate_image returned nullptr at iteration " << (i + 1) << '\n';
            all_ok = false;
            break;
        }
        if (out[0].data == nullptr) {
            std::cerr << "[repro] output image data is nullptr at iteration " << (i + 1) << '\n';
            free(out);
            all_ok = false;
            break;
        }

        std::cout << "[repro] success, elapsed " << ms << " ms\n";
        free(out[0].data);
        free(out);
    }

    free_sd_ctx(sd_ctx);
    return all_ok ? 0 : 2;
}
