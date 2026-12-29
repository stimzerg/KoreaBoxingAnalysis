#Requires -Version 5.1
<#
.SYNOPSIS
    Prepares a local portable Windows folder for KoreaBoxingAnalysis testing.

.DESCRIPTION
    1. Creates portable runtime folders under <InstallDir>\data\.
    2. Downloads KoreaBoxingAnalysis.exe and .sha256 from GitHub Releases (unless already present or -SkipExeDownload).
    3. Verifies SHA-256 checksum of KoreaBoxingAnalysis.exe.
    4. Checks ffmpeg/ffprobe (optionally installs via winget when -InstallFfmpeg is passed).
    5. Downloads official Microsoft ONNX Runtime DLLs (DirectML or CPU, MIT license, API 20 / 1.20.1).
    6. Checks pose ONNX models and Ollama status and prints a clear readiness checklist.
    7. Optionally launches KoreaBoxingAnalysis.exe --mode local --portable when -Launch is passed.
#>
param(
    [string]$InstallDir = ".",
    [string]$Repo = "stimzerg/KoreaBoxingAnalysis",
    [string]$ReleaseTag = "latest",
    [ValidateSet("directml", "cpu", "skip")]
    [string]$OrtProvider = "directml",
    [string]$OrtVersion = "1.20.1",
    [switch]$SkipExeDownload,
    [switch]$InstallFfmpeg,
    [switch]$Launch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.IO.Compression.FileSystem

$ResolvedDir = [System.IO.Path]::GetFullPath($InstallDir)
New-Item -ItemType Directory -Force -Path $ResolvedDir | Out-Null

$DataDir = Join-Path $ResolvedDir "data"
$FfmpegDir = Join-Path $DataDir "runtime\ffmpeg"
$OrtDir = Join-Path $DataDir "runtime\onnxruntime"
$PoseDir = Join-Path $DataDir "models\pose"
$LlmDir = Join-Path $DataDir "models\llm"

foreach ($d in @($FfmpegDir, $OrtDir, $PoseDir, $LlmDir)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

Write-Host "=== KoreaBoxingAnalysis Windows Local Setup ==="
Write-Host "Install directory: $ResolvedDir"
Write-Host ""

# 1. Executable + SHA-256 verification
$ExePath = Join-Path $ResolvedDir "KoreaBoxingAnalysis.exe"
$ShaPath = Join-Path $ResolvedDir "KoreaBoxingAnalysis.exe.sha256"
$ExeOk = $false

if (Test-Path -LiteralPath $ExePath -PathType Leaf) {
    Write-Host "[OK] Found existing KoreaBoxingAnalysis.exe"
    $ExeOk = $true
}
elseif (-not $SkipExeDownload) {
    $baseUrl = if ($ReleaseTag -eq "latest") {
        "https://github.com/$Repo/releases/latest/download"
    }
    else {
        "https://github.com/$Repo/releases/download/$ReleaseTag"
    }
    Write-Host "Downloading KoreaBoxingAnalysis.exe from $baseUrl ..."
    Invoke-WebRequest -Uri "$baseUrl/KoreaBoxingAnalysis.exe" -OutFile $ExePath -UseBasicParsing
    Invoke-WebRequest -Uri "$baseUrl/KoreaBoxingAnalysis.exe.sha256" -OutFile $ShaPath -UseBasicParsing

    $shaLine = (Get-Content -LiteralPath $ShaPath -Raw).Trim()
    $expectedHash = ($shaLine -split "\s+")[0].ToLowerInvariant()
    $actualHash = (Get-FileHash -Algorithm SHA256 -Path $ExePath).Hash.ToLowerInvariant()
    if ([string]::IsNullOrWhiteSpace($expectedHash) -or $actualHash -ne $expectedHash) {
        Remove-Item -LiteralPath $ExePath -Force -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for KoreaBoxingAnalysis.exe! Expected '$expectedHash', got '$actualHash'."
    }
    Write-Host "[OK] Verified KoreaBoxingAnalysis.exe (SHA-256: $actualHash)"
    $ExeOk = $true
}
else {
    Write-Host "[TODO] KoreaBoxingAnalysis.exe not present (-SkipExeDownload set)."
}

# 2. Check ffmpeg & ffprobe
function Find-MediaTool {
    param([string]$ToolName)
    $localCandidate = Join-Path $FfmpegDir "$ToolName.exe"
    if (Test-Path -LiteralPath $localCandidate -PathType Leaf) {
        return $localCandidate
    }
    $cmd = Get-Command "$ToolName.exe" -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
        return $cmd.Source
    }
    return $null
}

$FfmpegPath = Find-MediaTool -ToolName "ffmpeg"
$FfprobePath = Find-MediaTool -ToolName "ffprobe"
$FfmpegOk = ($null -ne $FfmpegPath) -and ($null -ne $FfprobePath)

if (-not $FfmpegOk -and $InstallFfmpeg) {
    $wingetCmd = Get-Command winget -ErrorAction SilentlyContinue
    if ($null -ne $wingetCmd) {
        Write-Host "Installing Gyan.FFmpeg via winget..."
        & $wingetCmd.Source install --id Gyan.FFmpeg -e --source winget
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "winget install exited with code $LASTEXITCODE; please install ffmpeg manually."
        }
        else {
            # Refresh check (note: current shell PATH may require reopening terminal)
            $FfmpegPath = Find-MediaTool -ToolName "ffmpeg"
            $FfprobePath = Find-MediaTool -ToolName "ffprobe"
            $FfmpegOk = ($null -ne $FfmpegPath) -and ($null -ne $FfprobePath)
        }
    }
    else {
        Write-Warning "winget not found. Install ffmpeg/ffprobe manually or place them in $FfmpegDir."
    }
}

if ($FfmpegOk) {
    Write-Host "[OK] ffmpeg/ffprobe ready ($FfmpegPath)"
}
else {
    Write-Host "[TODO] MISSING: ffmpeg/ffprobe. Run 'winget install Gyan.FFmpeg' or copy ffmpeg.exe & ffprobe.exe into '$FfmpegDir'."
}

# 3. ONNX Runtime dynamic DLL (MIT, matching ort api-20)
$OrtDllPath = Join-Path $OrtDir "onnxruntime.dll"
$OrtOk = Test-Path -LiteralPath $OrtDllPath -PathType Leaf

if (-not $OrtOk -and $OrtProvider -ne "skip") {
    $pkgName = if ($OrtProvider -eq "directml") {
        "microsoft.ml.onnxruntime.directml"
    }
    else {
        "microsoft.ml.onnxruntime"
    }
    $nupkgUrl = "https://api.nuget.org/v3-flatcontainer/$pkgName/$OrtVersion/$pkgName.$OrtVersion.nupkg"
    $tempPkg = [System.IO.Path]::GetTempFileName()
    $tempZip = "$tempPkg.zip"
    try {
        Write-Host "Downloading ONNX Runtime ($OrtProvider v$OrtVersion) from NuGet..."
        Invoke-WebRequest -Uri $nupkgUrl -OutFile $tempZip -UseBasicParsing
        $archive = [System.IO.Compression.ZipFile]::OpenRead($tempZip)
        try {
            foreach ($entryName in @("runtimes/win-x64/native/onnxruntime.dll", "runtimes/win-x64/native/onnxruntime_providers_shared.dll")) {
                $entry = $archive.Entries | Where-Object { $_.FullName -ieq $entryName } | Select-Object -First 1
                if ($null -ne $entry) {
                    $fileName = [System.IO.Path]::GetFileName($entry.FullName)
                    $destFile = Join-Path $OrtDir $fileName
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destFile, $true)
                    Write-Host "  Extracted: $destFile"
                }
            }
        }
        finally {
            $archive.Dispose()
        }
        $OrtOk = Test-Path -LiteralPath $OrtDllPath -PathType Leaf
    }
    finally {
        Remove-Item -LiteralPath $tempPkg -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
    }
}

if ($OrtOk) {
    Write-Host "[OK] ONNX Runtime DLL ready ($OrtDllPath)"
}
elseif ($OrtProvider -eq "skip") {
    Write-Host "[SKIP] ONNX Runtime download skipped (-OrtProvider skip)."
}
else {
    Write-Host "[TODO] ONNX Runtime DLL missing at $OrtDllPath"
}

# 4. Pose ONNX models check
$HasYolo = Test-Path -LiteralPath (Join-Path $PoseDir "yolo26n-pose.onnx") -PathType Leaf
$HasRtmPose = Test-Path -LiteralPath (Join-Path $PoseDir "rtmpose-m.onnx") -PathType Leaf
$HasRtmDet = Test-Path -LiteralPath (Join-Path $PoseDir "rtmdet-m-person.onnx") -PathType Leaf
$PoseOk = $HasYolo -or ($HasRtmPose -and $HasRtmDet)

if ($PoseOk) {
    if ($HasRtmPose -and $HasRtmDet) {
        Write-Host "[OK] Apache-2.0 RTMPose-M + RTMDet-M pose models ready"
    }
    else {
        Write-Host "[OK] Personal evaluation yolo26n-pose.onnx ready"
    }
}
else {
    Write-Host "[TODO] Pose ONNX model not found in '$PoseDir'."
    Write-Host "       Option A (personal eval): python tools/export_onnx.py --model yolo26n-pose --output-dir `"$PoseDir`""
    Write-Host "       Option B (Apache-2.0)   : place rtmpose-m.onnx + rtmdet-m-person.onnx in `"$PoseDir`" (see: python tools/export_onnx.py --model rtmpose-m)"
}

# 5. Ollama check (optional)
$OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
$OllamaOk = $null -ne $OllamaCmd
if ($OllamaOk) {
    Write-Host "[OK] Ollama detected on PATH. Pull local vision model with: ollama pull gemma4:e4b"
}
else {
    Write-Host "[INFO] Ollama not detected (optional). Built-in offline rule coach works with zero setup."
    Write-Host "       For free local AI vision coaching: install Ollama and run 'ollama pull gemma4:e4b'."
}

Write-Host ""
Write-Host "=== Summary Checklist ==="
Write-Host ("  [{0}] Portable executable (KoreaBoxingAnalysis.exe)" -f ($(if ($ExeOk) { "OK" } else { "TODO" })))
Write-Host ("  [{0}] ffmpeg & ffprobe" -f ($(if ($FfmpegOk) { "OK" } else { "TODO" })))
Write-Host ("  [{0}] ONNX Runtime ($OrtProvider v$OrtVersion)" -f ($(if ($OrtOk) { "OK" } else { "TODO" })))
Write-Host ("  [{0}] Pose ONNX weights (data/models/pose)" -f ($(if ($PoseOk) { "OK" } else { "TODO" })))
Write-Host ("  [{0}] Ollama local LLM (optional)" -f ($(if ($OllamaOk) { "OK" } else { "OPTIONAL" })))
Write-Host ""
Write-Host "Run command:"
Write-Host "  .\KoreaBoxingAnalysis.exe --mode local --portable"

if ($Launch) {
    if (-not $ExeOk) {
        throw "Cannot launch: KoreaBoxingAnalysis.exe is missing."
    }
    Write-Host ""
    Write-Host "Launching KoreaBoxingAnalysis..."
    Start-Process -FilePath $ExePath -ArgumentList "--mode", "local", "--portable"
}
