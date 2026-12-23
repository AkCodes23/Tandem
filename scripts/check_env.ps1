# TANDEM Inference Engine environment prerequisite check (PowerShell 5.1 compatible).
# Exits 0 if all required toolchain, SDK, CUDA and disk checks pass; exits 1 otherwise.

$ErrorActionPreference = "Stop"

$script:Failures = 0
$RepoRoot = Split-Path -Parent $PSScriptRoot
$MinFreeGiB = 5.0

function Report-Pass {
    param([string]$Label, [string]$Detail)
    Write-Host ("[PASS] {0}: {1}" -f $Label, $Detail) -ForegroundColor Green
}

function Report-Fail {
    param([string]$Label, [string]$Detail)
    $script:Failures++
    Write-Host ("[FAIL] {0}: {1}" -f $Label, $Detail) -ForegroundColor Red
}

function Report-Optional {
    param([string]$Label, [string]$Detail)
    Write-Host ("[SKIP] {0}: {1}" -f $Label, $Detail) -ForegroundColor Yellow
}

function Find-CudaDll {
    param([string]$DllName)
    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:CUDA_PATH)) {
        $candidates.Add((Join-Path $env:CUDA_PATH ("bin\x64\" + $DllName)))
    }
    $candidates.Add(("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\" + $DllName))
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    $whereCmd = Get-Command $DllName -ErrorAction SilentlyContinue
    if ($null -ne $whereCmd) {
        return $whereCmd.Source
    }
    return $null
}

Write-Host "=== TANDEM Environment Prerequisite Check ==="

# 1. Windows SDK 10.0.26100.0
$kernel32Lib = "C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\um\x64\kernel32.lib"
if (Test-Path -LiteralPath $kernel32Lib) {
    Report-Pass "Windows SDK kernel32.lib" $kernel32Lib
} else {
    Report-Fail "Windows SDK kernel32.lib" ("Missing " + $kernel32Lib)
}

$corecrtH = "C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\ucrt\corecrt.h"
if (Test-Path -LiteralPath $corecrtH) {
    Report-Pass "Windows SDK corecrt.h" $corecrtH
} else {
    Report-Fail "Windows SDK corecrt.h" ("Missing " + $corecrtH)
}

# 2. Rust toolchain
$rustcCmd = Get-Command rustc -ErrorAction SilentlyContinue
if ($null -ne $rustcCmd) {
    $rustcVer = (& rustc --version 2>&1) -join " "
    Report-Pass "rustc" ($rustcVer + " (" + $rustcCmd.Source + ")")
} else {
    Report-Fail "rustc" "rustc not found on PATH"
}

$cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
if ($null -ne $cargoCmd) {
    $cargoVer = (& cargo --version 2>&1) -join " "
    Report-Pass "cargo" ($cargoVer + " (" + $cargoCmd.Source + ")")
} else {
    Report-Fail "cargo" "cargo not found on PATH"
}

# 3. NVIDIA Driver and CUDA 13.0 DLLs
$nvcudaPath = "C:\Windows\System32\nvcuda.dll"
if (Test-Path -LiteralPath $nvcudaPath) {
    Report-Pass "nvcuda.dll" $nvcudaPath
} else {
    Report-Fail "nvcuda.dll" ("Missing " + $nvcudaPath)
}

$nvrtcPath = Find-CudaDll -DllName "nvrtc64_130_0.dll"
if ($null -ne $nvrtcPath) {
    Report-Pass "nvrtc64_130_0.dll" $nvrtcPath
} else {
    Report-Fail "nvrtc64_130_0.dll" "Not found in CUDA_PATH\bin\x64, CUDA v13.0 default path, or PATH"
}

# 4. Optional CUDA verification and profiling tools
$sanitizerCmd = Get-Command compute-sanitizer -ErrorAction SilentlyContinue
if ($null -ne $sanitizerCmd) {
    Report-Pass "compute-sanitizer" $sanitizerCmd.Source
} else {
    $defaultSanitizer = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\compute-sanitizer.bat"
    if (Test-Path -LiteralPath $defaultSanitizer) {
        Report-Pass "compute-sanitizer" $defaultSanitizer
    } else {
        Report-Optional "compute-sanitizer" "not found, only needed to check kernels for memory errors"
    }
}

$ncuCmd = Get-Command ncu -ErrorAction SilentlyContinue
if ($null -ne $ncuCmd) {
    Report-Pass "ncu" $ncuCmd.Source
} else {
    Report-Optional "ncu" "Nsight Compute not found, only needed to profile kernels"
}

# 5. Disk free space where the repository lives
$drive = (Get-Item -LiteralPath $RepoRoot).PSDrive
$freeGiB = [math]::Round(($drive.Free / 1GB), 2)
if ($freeGiB -ge $MinFreeGiB) {
    Report-Pass ("Disk " + $drive.Name + ":") ("{0} GiB free (minimum {1} GiB)" -f $freeGiB, $MinFreeGiB)
} else {
    Report-Fail ("Disk " + $drive.Name + ":") ("{0} GiB free (below minimum {1} GiB)" -f $freeGiB, $MinFreeGiB)
}

Write-Host ""
if ($script:Failures -gt 0) {
    Write-Host ("Environment check FAILED ({0} issue(s))." -f $script:Failures) -ForegroundColor Red
    exit 1
}

Write-Host "Environment check PASSED." -ForegroundColor Green
exit 0
