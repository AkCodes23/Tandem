#Requires -Version 5.1
param(
    [int]$Trials = 5,
    [int]$MaxTokens = 64,
    [int]$Ctx = 512,
    [string]$OutJson = "out/bench_vs_llamacpp.json"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$TandemExe = ".\target\release\tandem.exe"
$LlamaCudaExe = ".\.cache\llama-cuda\llama-completion.exe"
$RooflineGBs = 340.84

if (-not (Test-Path $TandemExe)) {
    throw "Missing $TandemExe. Run 'cargo build --release' first."
}
if (-not (Test-Path $LlamaCudaExe)) {
    throw "Missing $LlamaCudaExe."
}

# Detect optional system Vulkan llama-cli / llama-completion (never substitute for CUDA).
$VulkanExe = $null
foreach ($name in @("llama-completion", "llama-cli")) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $VulkanExe = $cmd.Source
        break
    }
}

$Prompts = @(
    "Explain why virtual memory page tables use multi-level hierarchies instead of a flat array:",
    "Write a concise summary of how a GPU warp scheduler hides global memory latency:",
    "Compare B-trees and LSM-trees for write-heavy local storage workloads:",
    "Describe the difference between TCP flow control and congestion control:",
    "List three trade-offs when quantizing neural network weights from FP16 to 4-bit integers:"
)

$Models = @(
    @{ Name = "qwen2.5-0.5b-instruct-q4_k_m"; Path = "models\qwen2.5-0.5b-instruct-q4_k_m.gguf" },
    @{ Name = "qwen2.5-3b-instruct-q4_k_m";   Path = "models\qwen2.5-3b-instruct-q4_k_m.gguf" }
)

function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    $n = $sorted.Count
    if ($n -eq 0) { return 0.0 }
    # [int] rounds halves to even, so [int](7/2) is 4, not 3. Floor gives the middle index.
    $mid = [int][math]::Floor($n / 2)
    if ($n % 2 -eq 1) { return [double]$sorted[$mid] }
    return ([double]$sorted[$mid - 1] + [double]$sorted[$mid]) / 2.0
}

function Invoke-Tandem([string]$ModelPath, [string]$Prompt, [string]$KvDtype, [int]$L2Mib) {
    # Under "Stop", 2>&1 turns any ordinary stderr line into a terminating error, so a warning
    # from the engine would abort the whole run. Collect the output under "Continue" instead.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $raw = & $TandemExe run --model $ModelPath --prompt $Prompt --max-tokens $MaxTokens --ctx $Ctx --kv-dtype $KvDtype --l2-window-mib $L2Mib --temp 0 --repeat-penalty 1.0 --no-draft --json 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) {
        return @{ Ok = $false; Error = "exit=$code output=$($raw -join ' ')" }
    }
    $jsonLine = @($raw | Where-Object { $_ -is [string] -and $_.TrimStart().StartsWith("{") }) | Select-Object -Last 1
    if ($null -eq $jsonLine) {
        return @{ Ok = $false; Error = "no json output" }
    }
    $obj = $jsonLine | ConvertFrom-Json
    if ([string]::IsNullOrEmpty($obj.text)) {
        return @{ Ok = $false; Error = "empty text" }
    }
    return @{
        Ok = $true
        DecodeTps = [double]$obj.metrics.decode_tps
        TtftMs = [double]$obj.metrics.ttft_ms
        TpotMs = [double]$obj.metrics.tpot_ms
        ArenaVramMib = [double]$obj.metrics.arena_vram_mib
        DeviceUsedVramMib = [double]$obj.metrics.device_used_vram_mib
        FreeOsRamMib = [double]$obj.metrics.free_os_ram_mib
        GraphCaptures = [int]$obj.metrics.graph_captures
        GraphReplays = [int]$obj.metrics.graph_replays
        GenTokens = [int]$obj.metrics.generated_tokens
        Text = [string]$obj.text
    }
}

function Invoke-LlamaCuda([string]$ExePath, [string]$ModelPath, [string]$Prompt, [string]$FaMode) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $raw = & $ExePath -m $ModelPath -p $Prompt -n $MaxTokens -c $Ctx -ngl 99 -fa $FaMode --temp 0 --repeat-penalty 1.0 --no-conversation 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    $textAll = ($raw | ForEach-Object { "$_" }) -join "`n"
    $evalMatch = [regex]::Match($textAll, "eval time =\s+([\d.]+)\s+ms /\s+(\d+)\s+runs\s+\(\s*([\d.]+)\s+ms per token,\s*([\d.]+)\s+tokens per second\)")
    $promptMatch = [regex]::Match($textAll, "prompt eval time =\s+([\d.]+)\s+ms /\s+(\d+)\s+tokens")
    if (-not $evalMatch.Success) {
        return @{ Ok = $false; Error = "exit=$code missing eval time" }
    }
    return @{
        Ok = $true
        DecodeTps = [double]$evalMatch.Groups[4].Value
        TpotMs = [double]$evalMatch.Groups[3].Value
        TtftMs = $(if ($promptMatch.Success) { [double]$promptMatch.Groups[1].Value } else { 0.0 })
        GenTokens = [int]$evalMatch.Groups[2].Value
    }
}

$AllResults = @()

foreach ($m in $Models) {
    if (-not (Test-Path $m.Path)) {
        Write-Host "SKIP missing model: $($m.Path)"
        continue
    }
    $sizeBytes = (Get-Item $m.Path).Length
    $sizeGB = $sizeBytes / 1e9
    $rooflineTps = $RooflineGBs / $sizeGB

    Write-Host ""
    Write-Host "=========================================================="
    Write-Host "Model: $($m.Name) ($([math]::Round($sizeGB, 3)) GB, roofline $([math]::Round($rooflineTps, 2)) tok/s)"
    Write-Host "=========================================================="

    # Unreported thermal/clock warmup.
    $null = Invoke-Tandem $m.Path $Prompts[0] "fp16" 0
    $null = Invoke-LlamaCuda $LlamaCudaExe $m.Path $Prompts[0] "on"

    # Alternating trials (A, B, C, D, E) per round so drift/thermals affect all configs equally.
    $Series = [ordered]@{
        tandem_fp16_l2_0  = @{ Samples = @(); Errors = 0; LastError = ''; Arena = @(); DevVram = @(); FreeRam = @(); Ttft = @() }
        tandem_fp16_l2_24 = @{ Samples = @(); Errors = 0; LastError = ''; Arena = @(); DevVram = @(); FreeRam = @(); Ttft = @() }
        tandem_q8_0_l2_0  = @{ Samples = @(); Errors = 0; LastError = ''; Arena = @(); DevVram = @(); FreeRam = @(); Ttft = @() }
        llama_cuda_fa_on  = @{ Samples = @(); Errors = 0; LastError = ''; Arena = @(); DevVram = @(); FreeRam = @(); Ttft = @() }
        llama_cuda_fa_off = @{ Samples = @(); Errors = 0; LastError = ''; Arena = @(); DevVram = @(); FreeRam = @(); Ttft = @() }
    }
    if ($null -ne $VulkanExe) {
        $Series["llama_vulkan"] = @{ Samples = @(); Errors = 0; LastError = ''; Arena = @(); DevVram = @(); FreeRam = @(); Ttft = @() }
    }

    for ($i = 0; $i -lt $Trials; $i++) {
        $prompt = $Prompts[$i % $Prompts.Count]
        Write-Host "--- Trial $($i + 1)/$Trials ---"

        $rA = Invoke-Tandem $m.Path $prompt "fp16" 0
        if ($rA.Ok) {
            $Series.tandem_fp16_l2_0.Samples += $rA.DecodeTps
            $Series.tandem_fp16_l2_0.Arena += $rA.ArenaVramMib
            $Series.tandem_fp16_l2_0.DevVram += $rA.DeviceUsedVramMib
            $Series.tandem_fp16_l2_0.FreeRam += $rA.FreeOsRamMib
            $Series.tandem_fp16_l2_0.Ttft += $rA.TtftMs
            Write-Host ("  tandem_fp16_l2_0  : {0,7:F2} tok/s (ttft={1:F2}ms arena={2:F1}MiB dev={3:F1}MiB)" -f $rA.DecodeTps, $rA.TtftMs, $rA.ArenaVramMib, $rA.DeviceUsedVramMib)
        } else {
            $Series.tandem_fp16_l2_0.Errors++
            $Series.tandem_fp16_l2_0.LastError = "$($rA.Error)"
            Write-Host "  tandem_fp16_l2_0  : ERROR $($rA.Error)"
        }

        $rB = Invoke-LlamaCuda $LlamaCudaExe $m.Path $prompt "on"
        if ($rB.Ok) {
            $Series.llama_cuda_fa_on.Samples += $rB.DecodeTps
            $Series.llama_cuda_fa_on.Ttft += $rB.TtftMs
            Write-Host ("  llama_cuda_fa_on  : {0,7:F2} tok/s (ttft={1:F2}ms)" -f $rB.DecodeTps, $rB.TtftMs)
        } else {
            $Series.llama_cuda_fa_on.Errors++
            $Series.llama_cuda_fa_on.LastError = "$($rB.Error)"
            Write-Host "  llama_cuda_fa_on  : ERROR $($rB.Error)"
        }

        $rC = Invoke-Tandem $m.Path $prompt "fp16" 24
        if ($rC.Ok) {
            $Series.tandem_fp16_l2_24.Samples += $rC.DecodeTps
            $Series.tandem_fp16_l2_24.Arena += $rC.ArenaVramMib
            $Series.tandem_fp16_l2_24.DevVram += $rC.DeviceUsedVramMib
            $Series.tandem_fp16_l2_24.FreeRam += $rC.FreeOsRamMib
            $Series.tandem_fp16_l2_24.Ttft += $rC.TtftMs
            Write-Host ("  tandem_fp16_l2_24 : {0,7:F2} tok/s (ttft={1:F2}ms)" -f $rC.DecodeTps, $rC.TtftMs)
        } else {
            $Series.tandem_fp16_l2_24.Errors++
            $Series.tandem_fp16_l2_24.LastError = "$($rC.Error)"
            Write-Host "  tandem_fp16_l2_24 : ERROR $($rC.Error)"
        }

        $rD = Invoke-LlamaCuda $LlamaCudaExe $m.Path $prompt "off"
        if ($rD.Ok) {
            $Series.llama_cuda_fa_off.Samples += $rD.DecodeTps
            $Series.llama_cuda_fa_off.Ttft += $rD.TtftMs
            Write-Host ("  llama_cuda_fa_off : {0,7:F2} tok/s (ttft={1:F2}ms)" -f $rD.DecodeTps, $rD.TtftMs)
        } else {
            $Series.llama_cuda_fa_off.Errors++
            $Series.llama_cuda_fa_off.LastError = "$($rD.Error)"
            Write-Host "  llama_cuda_fa_off : ERROR $($rD.Error)"
        }

        $rE = Invoke-Tandem $m.Path $prompt "q8_0" 0
        if ($rE.Ok) {
            $Series.tandem_q8_0_l2_0.Samples += $rE.DecodeTps
            $Series.tandem_q8_0_l2_0.Arena += $rE.ArenaVramMib
            $Series.tandem_q8_0_l2_0.DevVram += $rE.DeviceUsedVramMib
            $Series.tandem_q8_0_l2_0.FreeRam += $rE.FreeOsRamMib
            $Series.tandem_q8_0_l2_0.Ttft += $rE.TtftMs
            Write-Host ("  tandem_q8_0_l2_0  : {0,7:F2} tok/s (ttft={1:F2}ms arena={2:F1}MiB)" -f $rE.DecodeTps, $rE.TtftMs, $rE.ArenaVramMib)
        } else {
            $Series.tandem_q8_0_l2_0.Errors++
            $Series.tandem_q8_0_l2_0.LastError = "$($rE.Error)"
            Write-Host "  tandem_q8_0_l2_0  : ERROR $($rE.Error)"
        }

        if ($null -ne $VulkanExe) {
            $rV = Invoke-LlamaCuda $VulkanExe $m.Path $prompt "on"
            if ($rV.Ok) {
                $Series.llama_vulkan.Samples += $rV.DecodeTps
                $Series.llama_vulkan.Ttft += $rV.TtftMs
                Write-Host ("  llama_vulkan      : {0,7:F2} tok/s" -f $rV.DecodeTps)
            } else {
                $Series.llama_vulkan.Errors++
            $Series.llama_vulkan.LastError = "$($rV.Error)"
            }
        }
    }

    $faOnMed = Get-Median ([double[]]$Series.llama_cuda_fa_on.Samples)
    $faOffMed = Get-Median ([double[]]$Series.llama_cuda_fa_off.Samples)

    $summaryRows = @()
    Write-Host ""
    Write-Host "Summary for $($m.Name) (median of $Trials alternating trials):"
    foreach ($k in $Series.Keys) {
        $s = $Series[$k]
        $vals = [double[]]$s.Samples
        if ($vals.Count -eq 0) {
            # Every trial of this configuration failed. Say so rather than omitting the row.
            Write-Host ("  {0,-18} NO SUCCESSFUL TRIAL | errs={1} | last={2}" -f $k, $s.Errors, $s.LastError)
            $summaryRows += [ordered]@{
                config = $k
                failed = $true
                errors = $s.Errors
                last_error = "$($s.LastError)"
            }
            continue
        }
        $med = Get-Median $vals
        $min = ($vals | Measure-Object -Minimum).Minimum
        $max = ($vals | Measure-Object -Maximum).Maximum
        $pctFaOn = $(if ($faOnMed -gt 0) { 100.0 * $med / $faOnMed } else { 0.0 })
        $pctFaOff = $(if ($faOffMed -gt 0) { 100.0 * $med / $faOffMed } else { 0.0 })
        $pctRoof = 100.0 * $med / $rooflineTps
        $arenaMed = $(if ($s.Arena.Count -gt 0) { Get-Median ([double[]]$s.Arena) } else { 0.0 })
        $devMed = $(if ($s.DevVram.Count -gt 0) { Get-Median ([double[]]$s.DevVram) } else { 0.0 })
        $ramMin = $(if ($s.FreeRam.Count -gt 0) { ($s.FreeRam | Measure-Object -Minimum).Minimum } else { 0.0 })
        $ttftMed = $(if ($s.Ttft.Count -gt 0) { Get-Median ([double[]]$s.Ttft) } else { 0.0 })
        Write-Host ("  {0,-18} med={1,6:F2} [{2:F2}..{3:F2}] tok/s | fa_on={4,5:F1}% fa_off={5,5:F1}% roof={6,5:F1}% | errs={7}" -f $k, $med, $min, $max, $pctFaOn, $pctFaOff, $pctRoof, $s.Errors)
        $summaryRows += [ordered]@{
            config = $k
            median_tps = [math]::Round($med, 2)
            min_tps = [math]::Round($min, 2)
            max_tps = [math]::Round($max, 2)
            median_ttft_ms = [math]::Round($ttftMed, 2)
            pct_cuda_fa_on = [math]::Round($pctFaOn, 1)
            pct_cuda_fa_off = [math]::Round($pctFaOff, 1)
            pct_roofline = [math]::Round($pctRoof, 1)
            arena_vram_mib = [math]::Round($arenaMed, 2)
            device_used_vram_mib = [math]::Round($devMed, 2)
            min_free_os_ram_mib = [math]::Round($ramMin, 2)
            errors = $s.Errors
            raw_tps = $vals
        }
    }

    $AllResults += [ordered]@{
        model = $m.Name
        file_bytes = $sizeBytes
        roofline_tps = [math]::Round($rooflineTps, 2)
        trials = $Trials
        max_tokens = $MaxTokens
        ctx = $Ctx
        vulkan_exe = $VulkanExe
        rows = $summaryRows
    }
}

$OutDir = Split-Path -Parent $OutJson
if ($OutDir -and -not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}
$AllResults | ConvertTo-Json -Depth 6 | Set-Content -Path $OutJson -Encoding UTF8
Write-Host ""
Write-Host "Saved raw benchmark JSON to $OutJson"
