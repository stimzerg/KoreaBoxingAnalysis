#Requires -Version 5.1
<#
.SYNOPSIS
    Builds the single portable Windows executable for KoreaBoxingAnalysis.

.DESCRIPTION
    1. Installs locked web dependencies and builds web/dist/ with pnpm.
    2. Builds boxing-app in release mode with dynamic ONNX Runtime, CUDA, and DirectML features enabled.
    3. Copies the output executable to dist/KoreaBoxingAnalysis.exe.
    4. Asserts the binary size is <= 40 MB (41,943,040 bytes).
    5. Prints SHA-256 checksum and runtime asset placement instructions under data/.
#>
param(
    [string]$Target = "x86_64-pc-windows-msvc",
    [string]$OutDir = "dist",
    [switch]$Sign,
    [ValidateSet("auto", "pfx", "thumbprint", "skip")]
    [string]$SignMode = "auto",
    [string]$CertPath = "",
    [string]$Thumbprint = "",
    [switch]$RequireSigned
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$MaxBytes = 41943040 # 40 MB
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    foreach ($tool in @("pnpm", "cargo")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "Required tool '$tool' was not found on PATH."
        }
    }

    Write-Host "[1/4] Building web UI (web/dist/)..."
    pnpm --dir web install --frozen-lockfile
    if ($LASTEXITCODE -ne 0) {
        throw "pnpm install failed with exit code $LASTEXITCODE"
    }
    pnpm --dir web build
    if ($LASTEXITCODE -ne 0) {
        throw "pnpm build failed with exit code $LASTEXITCODE"
    }

    $IndexPath = Join-Path $RepoRoot "web/dist/index.html"
    if (-not (Test-Path $IndexPath)) {
        throw "Expected web/dist/index.html after web build, but it was not found."
    }

    Write-Host "[2/4] Building boxing-app release binary ($Target)..."
    cargo build --release --target $Target -p boxing-app --features "onnx-dynamic,cuda,directml"
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    $SourceExe = Join-Path $RepoRoot "target/$Target/release/boxing-app.exe"
    if (-not (Test-Path $SourceExe)) {
        throw "Expected built binary at $SourceExe, but it was not found."
    }

    Write-Host "[3/4] Copying portable binary and checking size budget (<= 40 MB)..."
    $ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
    New-Item -ItemType Directory -Force -Path $ResolvedOutDir | Out-Null
    $DestExe = Join-Path $ResolvedOutDir "KoreaBoxingAnalysis.exe"
    Copy-Item -Force -Path $SourceExe -Destination $DestExe

    if ($Sign) {
        Write-Host "Running Windows code signing (mode: $SignMode)..."
        $SignScript = Join-Path $PSScriptRoot "sign-windows-binary.ps1"
        $StatusPath = Join-Path $ResolvedOutDir "signing-status.txt"
        $signParams = @{
            BinaryPath = $DestExe
            Mode = $SignMode
            StatusOutPath = $StatusPath
        }
        if (-not [string]::IsNullOrWhiteSpace($CertPath)) {
            $signParams.CertPath = $CertPath
        }
        if (-not [string]::IsNullOrWhiteSpace($Thumbprint)) {
            $signParams.Thumbprint = $Thumbprint
        }
        if ($RequireSigned) {
            $signParams.RequireSigned = $true
        }
        & $SignScript @signParams
        if ($LASTEXITCODE -ne 0) {
            throw "sign-windows-binary.ps1 failed with exit code $LASTEXITCODE"
        }
    }

    $Item = Get-Item $DestExe
    $SizeBytes = [int64]$Item.Length
    $SizeMB = [math]::Round($SizeBytes / 1MB, 2)
    Write-Host "Binary size: $SizeBytes bytes ($SizeMB MB) [limit: $MaxBytes bytes / 40 MB]"

    if ($SizeBytes -gt $MaxBytes) {
        throw "Portable executable exceeds 40 MB budget: $SizeBytes bytes > $MaxBytes bytes"
    }

    $Hash = (Get-FileHash -Algorithm SHA256 -Path $DestExe).Hash.ToLowerInvariant()
    Write-Host "[4/4] Packaging complete!"
    Write-Host "Output : $DestExe"
    Write-Host "SHA-256: $Hash"
    Write-Host ""
    Write-Host "Portable runtime layout (place alongside KoreaBoxingAnalysis.exe and run with --portable):"
    Write-Host "  data/runtime/ffmpeg/ffmpeg.exe & ffprobe.exe        (external LGPL/GPL binaries, or install on PATH)"
    Write-Host "  data/runtime/onnxruntime/onnxruntime*.dll           (ONNX Runtime CPU / DirectML / optional CUDA DLLs)"
    Write-Host "  data/models/pose/<model>.onnx                       (yolo26n-pose.onnx, or Apache-2.0 rtmpose-m.onnx + rtmdet-m-person.onnx)"
    Write-Host "  data/runtime/llama/llama-server-*.exe               (optional managed sidecar when Ollama is absent)"
    Write-Host "  data/models/llm/<model>.gguf & mmproj.gguf          (optional Gemma 4 E4B/12B local weights)"
    Write-Host ""
    Write-Host "Run:"
    Write-Host "  .\KoreaBoxingAnalysis.exe --mode local --portable"
}
finally {
    Pop-Location
}
