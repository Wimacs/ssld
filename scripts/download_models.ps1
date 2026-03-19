param(
    [string]$OutDir = "models"
)

$ErrorActionPreference = "Stop"

$ProgressPreference = "Continue"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$downloads = @(
    @{
        Name = "SD-Turbo checkpoint"
        Url  = "https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors?download=true"
        Out  = "sd_turbo.safetensors"
    },
    @{
        Name = "TAESD decoder"
        Url  = "https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors?download=true"
        Out  = "taesd_diffusion_pytorch_model.safetensors"
    }
)

foreach ($item in $downloads) {
    $target = Join-Path $OutDir $item.Out
    if (Test-Path $target) {
        Write-Host "[skip] $($item.Name): $target already exists"
        continue
    }

    Write-Host "[download] $($item.Name) -> $target"
    Invoke-WebRequest -Uri $item.Url -OutFile $target
}

Write-Host ""
Write-Host "Done. Model files are in: $((Resolve-Path $OutDir).Path)"
