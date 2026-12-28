#Requires -Version 5.1
<#
.SYNOPSIS
    Signs and verifies a Windows PE executable using signtool.exe and Authenticode.

.DESCRIPTION
    Supports:
      - PFX certificate via -CertPath or base64-encoded environment variable (default: WINDOWS_SIGN_CERT_BASE64)
      - Certificate store thumbprint via -Thumbprint
      - Graceful unsigned fallback when -Mode auto has no credentials (unless -RequireSigned is set)
      - Verification-only mode (-VerifyOnly) using signtool verify /pa and Get-AuthenticodeSignature
      - Explicit skip mode (-Mode skip) for dry runs
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$BinaryPath,

    [ValidateSet("auto", "pfx", "thumbprint", "skip")]
    [string]$Mode = "auto",

    [string]$CertPath = "",

    [string]$CertBase64EnvVar = "WINDOWS_SIGN_CERT_BASE64",

    [string]$CertPasswordEnvVar = "WINDOWS_SIGN_CERT_PASSWORD",

    [string]$Thumbprint = "",

    [string]$TimestampUrl = "http://timestamp.digicert.com",

    [string]$FallbackTimestampUrl = "http://timestamp.sectigo.com",

    [string]$Description = "KoreaBoxingAnalysis",

    [string]$DescriptionUrl = "https://github.com/stimzerg/KoreaBoxingAnalysis",

    [string]$StatusOutPath = "",

    [switch]$RequireSigned,

    [switch]$VerifyOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-SigningStatus {
    param(
        [string]$Status,
        [string]$Detail = "",
        [string]$Signer = "",
        [string]$CertThumbprint = ""
    )
    if ([string]::IsNullOrWhiteSpace($StatusOutPath)) {
        return
    }
    $parent = Split-Path -Parent $StatusOutPath
    if (-not [string]::IsNullOrWhiteSpace($parent) -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $lines = @(
        "status=$Status"
        "timestamp_utc=$([DateTime]::UtcNow.ToString('o'))"
    )
    if (-not [string]::IsNullOrWhiteSpace($Signer)) {
        $lines += "signer=$Signer"
    }
    if (-not [string]::IsNullOrWhiteSpace($CertThumbprint)) {
        $lines += "thumbprint=$CertThumbprint"
    }
    if (-not [string]::IsNullOrWhiteSpace($Detail)) {
        $lines += "detail=$Detail"
    }
    Set-Content -LiteralPath $StatusOutPath -Value ($lines -join "`n") -Encoding utf8
}

function Find-SignTool {
    $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
        return $cmd.Source
    }
    $programFilesX86 = [Environment]::GetEnvironmentVariable("ProgramFiles(x86)")
    if (-not [string]::IsNullOrWhiteSpace($programFilesX86)) {
        $kitsBin = Join-Path $programFilesX86 "Windows Kits\10\bin"
        if (Test-Path -LiteralPath $kitsBin) {
            $candidates = Get-ChildItem -LiteralPath $kitsBin -Directory -ErrorAction SilentlyContinue |
                Sort-Object -Property Name -Descending
            foreach ($dir in $candidates) {
                $exe = Join-Path $dir.FullName "x64\signtool.exe"
                if (Test-Path -LiteralPath $exe) {
                    return $exe
                }
            }
        }
    }
    return $null
}

function Invoke-VerifySignature {
    param(
        [string]$SignToolPath,
        [string]$TargetPath
    )
    if (-not [string]::IsNullOrWhiteSpace($SignToolPath)) {
        & $SignToolPath verify /pa /v $TargetPath
        if ($LASTEXITCODE -ne 0) {
            throw "signtool verify failed with exit code $LASTEXITCODE for '$TargetPath'"
        }
    }
    $sig = Get-AuthenticodeSignature -FilePath $TargetPath
    if ($sig.Status -ne "Valid") {
        throw "Authenticode signature verification failed for '$TargetPath': Status=$($sig.Status) ($($sig.StatusMessage))"
    }
    $signerSubject = if ($null -ne $sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { "" }
    $signerThumb = if ($null -ne $sig.SignerCertificate) { $sig.SignerCertificate.Thumbprint } else { "" }
    Write-Host "Signature verified: $TargetPath"
    Write-Host "Signer           : $signerSubject"
    Write-Host "Thumbprint       : $signerThumb"
    return @{
        Signer = $signerSubject
        Thumbprint = $signerThumb
    }
}

function Invoke-SignWithTimestampFallback {
    param(
        [string]$SignToolPath,
        [string[]]$BaseArgs,
        [string]$TargetPath
    )
    $urls = @($TimestampUrl)
    if (-not [string]::IsNullOrWhiteSpace($FallbackTimestampUrl) -and $FallbackTimestampUrl -ne $TimestampUrl) {
        $urls += $FallbackTimestampUrl
    }

    $lastCode = 1
    foreach ($tsUrl in $urls) {
        $argsList = @("sign", "/fd", "SHA256", "/tr", $tsUrl, "/td", "SHA256", "/d", $Description, "/du", $DescriptionUrl) + $BaseArgs + @($TargetPath)
        & $SignToolPath @argsList
        $lastCode = $LASTEXITCODE
        if ($lastCode -eq 0) {
            return
        }
        Write-Warning "signtool signing attempt with timestamp '$tsUrl' failed (exit code $lastCode); trying next timestamp server if available."
    }
    throw "signtool sign failed with exit code $lastCode for '$TargetPath'"
}

$resolvedBinary = (Resolve-Path -LiteralPath $BinaryPath).Path
if (-not (Test-Path -LiteralPath $resolvedBinary -PathType Leaf)) {
    throw "Binary file not found: $BinaryPath"
}

if ($VerifyOnly) {
    $signTool = Find-SignTool
    $info = Invoke-VerifySignature -SignToolPath $signTool -TargetPath $resolvedBinary
    Write-SigningStatus -Status "signed" -Signer $info.Signer -CertThumbprint $info.Thumbprint -Detail "verified_only"
    exit 0
}

if ($Mode -eq "skip") {
    if ($RequireSigned) {
        throw "Code signing is required (-RequireSigned), so -Mode skip is disallowed."
    }
    Write-Host "UNSIGNED: signing skipped (-Mode skip)."
    Write-SigningStatus -Status "unsigned" -Detail "skipped"
    exit 0
}

$certBase64 = [Environment]::GetEnvironmentVariable($CertBase64EnvVar)
$certPassword = [Environment]::GetEnvironmentVariable($CertPasswordEnvVar)

$effectiveMode = $Mode
if ($effectiveMode -eq "auto") {
    if (-not [string]::IsNullOrWhiteSpace($CertPath) -or -not [string]::IsNullOrWhiteSpace($certBase64)) {
        $effectiveMode = "pfx"
    }
    elseif (-not [string]::IsNullOrWhiteSpace($Thumbprint)) {
        $effectiveMode = "thumbprint"
    }
    else {
        if ($RequireSigned) {
            throw "UNSIGNED: code signing is required (-RequireSigned), but no credentials were found. Set $CertBase64EnvVar / $CertPasswordEnvVar, pass -CertPath, or pass -Thumbprint."
        }
        Write-Host "UNSIGNED: no signing credentials configured."
        Write-SigningStatus -Status "unsigned" -Detail "no_credentials_configured"
        exit 0
    }
}

$signTool = Find-SignTool
if ([string]::IsNullOrWhiteSpace($signTool)) {
    throw "signtool.exe was not found on PATH or under Windows Kits\10\bin."
}

$tempPfxPath = $null
try {
    if ($effectiveMode -eq "pfx") {
        $resolvedPfx = ""
        if (-not [string]::IsNullOrWhiteSpace($CertPath)) {
            $resolvedPfx = (Resolve-Path -LiteralPath $CertPath).Path
        }
        elseif (-not [string]::IsNullOrWhiteSpace($certBase64)) {
            $cleanB64 = ($certBase64 -replace "\s+", "")
            $bytes = [Convert]::FromBase64String($cleanB64)
            $tempPfxPath = [System.IO.Path]::GetTempFileName()
            [System.IO.File]::WriteAllBytes($tempPfxPath, $bytes)
            $resolvedPfx = $tempPfxPath
        }
        else {
            throw "PFX signing mode requires -CertPath or non-empty env var '$CertBase64EnvVar'."
        }

        $authArgs = @("/f", $resolvedPfx)
        if (-not [string]::IsNullOrEmpty($certPassword)) {
            $authArgs += @("/p", $certPassword)
        }
        Invoke-SignWithTimestampFallback -SignToolPath $signTool -BaseArgs $authArgs -TargetPath $resolvedBinary
        $info = Invoke-VerifySignature -SignToolPath $signTool -TargetPath $resolvedBinary
        Write-SigningStatus -Status "signed" -Signer $info.Signer -CertThumbprint $info.Thumbprint -Detail "pfx"
    }
    elseif ($effectiveMode -eq "thumbprint") {
        if ([string]::IsNullOrWhiteSpace($Thumbprint)) {
            throw "Thumbprint signing mode requires a non-empty -Thumbprint value."
        }
        $normalizedThumb = ($Thumbprint -replace "\s+", "")
        $authArgs = @("/sha1", $normalizedThumb, "/s", "My")
        Invoke-SignWithTimestampFallback -SignToolPath $signTool -BaseArgs $authArgs -TargetPath $resolvedBinary
        $info = Invoke-VerifySignature -SignToolPath $signTool -TargetPath $resolvedBinary
        Write-SigningStatus -Status "signed" -Signer $info.Signer -CertThumbprint $info.Thumbprint -Detail "thumbprint"
    }
}
finally {
    if (-not [string]::IsNullOrWhiteSpace($tempPfxPath) -and (Test-Path -LiteralPath $tempPfxPath)) {
        Remove-Item -LiteralPath $tempPfxPath -Force -ErrorAction SilentlyContinue
    }
}
