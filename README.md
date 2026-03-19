# raylib + stable-diffusion.cpp (SD-Turbo 实时 img2img)

这个项目把 `raylib` 画面实时送进 `stable-diffusion.cpp` 的 `img2img` 管线，并把结果回渲到窗口里。  
支持 `SPACE` 一键开关是否启用 SD-Turbo。

## 已集成仓库

- `stable-diffusion.cpp`: https://github.com/leejet/stable-diffusion.cpp
- `raylib`: https://github.com/raysan5/raylib

## 模型准备

推荐先运行下载脚本（会下载 `sd_turbo.safetensors` 和 `taesd`）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download_models.ps1
```

下载后默认在 `.\models\` 目录。

## 构建

### CPU 版本

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

### CUDA 版本（可选）

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSSLD_SD_CUDA=ON
cmake --build build --config Release -j
```

### Vulkan 版本（可选）

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSSLD_SD_VULKAN=ON
cmake --build build --config Release -j
```

## 运行

```powershell
.\build\sd_turbo_raylib.exe `
  --model .\models\sd_turbo.safetensors `
  --taesd .\models\taesd_diffusion_pytorch_model.safetensors `
  --width 512 --height 512 `
  --steps 2 --cfg-scale 1.0 --strength 0.45 `
  --process-interval-ms 120
```

## 运行时操作

- `SPACE`: 开关 SD-Turbo（ON/OFF）

## 常用参数

- `--steps`：采样步数，SD-Turbo 推荐 `1~4`。
- `--cfg-scale`：SD-Turbo 推荐接近 `1.0`。
- `--strength`：img2img 强度，越大改动越明显。
- `--process-interval-ms`：提交新帧的间隔；越小越实时，但压力越大。
- `--offload-to-cpu`：显存紧张时可尝试。
- `--mmap`：模型加载可选 mmap。

完整参数可查看：

```powershell
.\build\sd_turbo_raylib.exe --help
```

## 说明

- 推理在后台线程执行，UI 线程保持流畅。
- 实时效果强依赖硬件，尤其是后端（CUDA/Vulkan/Metal）和分辨率。
- 使用 `taesd` 后解码更快，但画质会比完整 VAE 略低。
