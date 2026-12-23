# TANDEM Inference Engine hardware roofline and llama.cpp baseline runner (PowerShell 5.1 compatible).
# Runs `tandem bench-hw`, captures GPU thermal/power telemetry via nvidia-smi, detects both
# CUDA `.cache\llama-cuda\llama-bench.exe` and system Vulkan llama.cpp binaries, and executes
# apples-to-apples model benchmarks when -ModelPath is provided.

param(
    [int]$Runs = 7,
    [int]$Device = 0,
    [switch]$SkipNvme,
    [string]$ModelPath = "",
    [int]$PromptTokens = 512,
    [int]$GenTokens = 128,
    [int]$Repetitions = 5,
    [int]$Threads = 8,
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$TandemExe = Join-Path $RepoRoot "target\release\tandem.exe"
$CudaLlamaDir = Join-Path $RepoRoot ".cache\llama-cuda"
$CudaLlamaBench = Join-Path $CudaLlamaDir "llama-bench.exe"
$CudaLlamaCli = Join-Path $CudaLlamaDir "llama-cli.exe"

function Invoke-NativeCapture {
    param(
        [string]$ExePath,
        [string[]]$Arguments
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $raw = & $ExePath @Arguments 2>&1
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $lines = @()
    foreach ($item in $raw) {
        $lines += $item.ToString()
    }
    return [pscustomobject]@{
        ExitCode = $code
        Output = ($lines -join "`n").Trim()
    }
}

function Get-GpuTelemetry {
    param([int]$GpuIndex)
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -eq $smi) {
        return "nvidia-smi not found on PATH"
    }
    $query = "name,temperature.gpu,power.draw,enforced.power.limit,clocks.current.graphics,clocks.current.sm,clocks.current.memory,pstate,memory.used,memory.free,memory.total"
    $res = Invoke-NativeCapture -ExePath $smi.Source -Arguments @("-i", $GpuIndex.ToString(), ("--query-gpu=" + $query), "--format=csv,noheader")
    if ($res.ExitCode -ne 0) {
        return ("nvidia-smi failed (exit {0}): {1}" -f $res.ExitCode, $res.Output)
    }
    return $res.Output
}

function Write-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host ("=== {0} ===" -f $Title) -ForegroundColor Cyan
}

if ($Runs -lt 1) {
    Write-Error "-Runs must be >= 1"
    exit 2
}

if (-not (Test-Path -LiteralPath $TandemExe)) {
    Write-Error ("Release binary not found at {0}. Run 'cargo build --release' first." -f $TandemExe)
    exit 1
}

if (-not [string]::IsNullOrWhiteSpace($OutputDir)) {
    if (-not (Test-Path -LiteralPath $OutputDir)) {
        New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    }
}

Write-Section "Pre-Run GPU Telemetry (nvidia-smi)"
$preTelemetry = Get-GpuTelemetry -GpuIndex $Device
Write-Host $preTelemetry

Write-Section ("TANDEM Native Hardware Roofline Probe (runs={0}, device={1})" -f $Runs, $Device)
$benchArgs = @("bench-hw", "--runs", $Runs.ToString(), "--device", $Device.ToString())
if ($SkipNvme) {
    $benchArgs += "--skip-nvme"
}

& $TandemExe @benchArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error ("tandem bench-hw failed with exit code {0}" -f $LASTEXITCODE)
    exit $LASTEXITCODE
}

if (-not [string]::IsNullOrWhiteSpace($OutputDir)) {
    $jsonArgs = $benchArgs + @("--json")
    $jsonOut = & $TandemExe @jsonArgs
    if ($LASTEXITCODE -eq 0) {
        $jsonPath = Join-Path $OutputDir "bench_hw.json"
        Set-Content -LiteralPath $jsonPath -Value $jsonOut -Encoding UTF8
        Write-Host ("Saved JSON report to {0}" -f $jsonPath)
    }
}

Write-Section "Post-Run Warm GPU Telemetry (nvidia-smi)"
$postTelemetry = Get-GpuTelemetry -GpuIndex $Device
Write-Host $postTelemetry

Write-Section "Comparator Binary Detection (CUDA vs System Vulkan)"
$hasCudaBench = Test-Path -LiteralPath $CudaLlamaBench
if ($hasCudaBench) {
    Write-Host ("[FOUND] CUDA llama-bench : {0}" -f $CudaLlamaBench) -ForegroundColor Green
    $cudaDevRes = Invoke-NativeCapture -ExePath $CudaLlamaBench -Arguments @("--list-devices")
    if ($cudaDevRes.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($cudaDevRes.Output)) {
        Write-Host $cudaDevRes.Output
    }
} else {
    Write-Host ("[MISSING] CUDA llama-bench: expected at {0}" -f $CudaLlamaBench) -ForegroundColor Yellow
}

if (Test-Path -LiteralPath $CudaLlamaCli) {
    Write-Host ("[FOUND] CUDA llama-cli   : {0}" -f $CudaLlamaCli) -ForegroundColor Green
}

$sysLlamaBenchCmd = Get-Command llama-bench -ErrorAction SilentlyContinue
$sysLlamaCliCmd = Get-Command llama-cli -ErrorAction SilentlyContinue
$hasSysBench = $null -ne $sysLlamaBenchCmd
if ($hasSysBench) {
    Write-Host ("[FOUND] System llama-bench (Vulkan/default): {0}" -f $sysLlamaBenchCmd.Source) -ForegroundColor Cyan
    $sysDevRes = Invoke-NativeCapture -ExePath $sysLlamaBenchCmd.Source -Arguments @("--list-devices")
    if ($sysDevRes.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($sysDevRes.Output)) {
        Write-Host $sysDevRes.Output
    }
} else {
    Write-Host "[MISSING] System llama-bench not found on PATH" -ForegroundColor Yellow
}

if ($null -ne $sysLlamaCliCmd) {
    Write-Host ("[FOUND] System llama-cli   (Vulkan/default): {0}" -f $sysLlamaCliCmd.Source) -ForegroundColor Cyan
}

if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    if (-not (Test-Path -LiteralPath $ModelPath)) {
        Write-Error ("ModelPath does not exist: {0}" -f $ModelPath)
        exit 2
    }

    $commonBenchArgs = @(
        "-m", $ModelPath,
        "-p", $PromptTokens.ToString(),
        "-n", $GenTokens.ToString(),
        "-r", $Repetitions.ToString(),
        "-t", $Threads.ToString(),
        "-ngl", "99",
        "-fa", "1"
    )

    if ($hasCudaBench) {
        Write-Section "CUDA llama-bench Baseline"
        Write-Host ("Pre-bench GPU: {0}" -f (Get-GpuTelemetry -GpuIndex $Device))
        $cudaRun = Invoke-NativeCapture -ExePath $CudaLlamaBench -Arguments $commonBenchArgs
        Write-Host $cudaRun.Output
        if ($cudaRun.ExitCode -ne 0) {
            Write-Error ("CUDA llama-bench failed with exit code {0}" -f $cudaRun.ExitCode)
            exit $cudaRun.ExitCode
        }
        Write-Host ("Post-bench GPU: {0}" -f (Get-GpuTelemetry -GpuIndex $Device))
    } else {
        Write-Host ""
        Write-Host "[WARN] CUDA llama-bench unavailable; Vulkan results below are reported separately and do not replace it." -ForegroundColor Yellow
    }

    if ($hasSysBench) {
        Write-Section "System llama-bench Baseline (Separate Vulkan Column)"
        Write-Host ("Pre-bench GPU: {0}" -f (Get-GpuTelemetry -GpuIndex $Device))
        $sysRun = Invoke-NativeCapture -ExePath $sysLlamaBenchCmd.Source -Arguments $commonBenchArgs
        Write-Host $sysRun.Output
        if ($sysRun.ExitCode -ne 0) {
            Write-Error ("System llama-bench failed with exit code {0}" -f $sysRun.ExitCode)
            exit $sysRun.ExitCode
        }
        Write-Host ("Post-bench GPU: {0}" -f (Get-GpuTelemetry -GpuIndex $Device))
    }
}

Write-Host ""
Write-Host "Baseline run complete." -ForegroundColor Green
exit 0
