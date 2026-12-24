# TANDEM Inference Engine release packager (PowerShell 5.1 compatible).
# Builds release binary, enforces a size limit of 8 MiB, stages bundle under
# dist\tandem-v0.2.0-win-x64\, writes SHA256SUMS.txt, and creates the .zip archive.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BundleName = "tandem-v0.2.0-win-x64"
$DistRoot = Join-Path $RepoRoot "dist"
$StageDir = Join-Path $DistRoot $BundleName
$ZipPath = Join-Path $DistRoot ($BundleName + ".zip")
$MaxBinaryBytes = 8 * 1024 * 1024

Write-Host "=== TANDEM Release Packaging ($BundleName) ==="

Push-Location $RepoRoot
try {
    # 1. Build release binary
    Write-Host "[1/5] Running cargo build --release..."
    & cargo build --release
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release failed with exit code $LASTEXITCODE"
    }

    # 2. Verify binary exists and meets the size limit
    $BinaryPath = Join-Path $RepoRoot "target\release\tandem.exe"
    if (-not (Test-Path -LiteralPath $BinaryPath)) {
        throw "Release binary not found at $BinaryPath"
    }
    $BinarySize = (Get-Item -LiteralPath $BinaryPath).Length
    if ($BinarySize -gt $MaxBinaryBytes) {
        throw ("Release binary exceeds the size limit: {0} bytes (max {1} bytes)" -f $BinarySize, $MaxBinaryBytes)
    }
    Write-Host ("[2/5] Verified tandem.exe size: {0} bytes ({1:N2} KiB, at most 8 MiB)" -f $BinarySize, ($BinarySize / 1024.0))

    # 3. Stage clean release directory
    Write-Host "[3/5] Staging bundle at $StageDir..."
    if (Test-Path -LiteralPath $StageDir) {
        Remove-Item -LiteralPath $StageDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $StageDir -Force | Out-Null
    Copy-Item -LiteralPath $BinaryPath -Destination (Join-Path $StageDir "tandem.exe") -Force

    $Tracked = & git -c core.quotepath=off ls-files -- "*.md" "LICENSE" "NOTICE" "docs/images" "scripts/check_env.ps1"
    if ($LASTEXITCODE -ne 0 -or -not $Tracked) {
        throw "git ls-files found no documents to package"
    }
    foreach ($RelativePath in $Tracked) {
        $Target = Join-Path $StageDir $RelativePath
        New-Item -ItemType Directory -Path (Split-Path -Parent $Target) -Force | Out-Null
        Copy-Item -LiteralPath (Join-Path $RepoRoot $RelativePath) -Destination $Target -Force
    }

    # 4. Generate SHA256SUMS.txt manifest (sorted by relative forward-slash path)
    Write-Host "[4/5] Generating SHA256SUMS.txt..."
    $ManifestPath = Join-Path $StageDir "SHA256SUMS.txt"
    $StagePrefixLen = $StageDir.TrimEnd('\', '/').Length + 1
    $BundleFiles = Get-ChildItem -Path $StageDir -Recurse -File | Sort-Object FullName
    $ManifestLines = New-Object System.Collections.Generic.List[string]
    foreach ($File in $BundleFiles) {
        $Hash = (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $RelPath = $File.FullName.Substring($StagePrefixLen).Replace('\', '/')
        $ManifestLines.Add(("{0}  {1}" -f $Hash, $RelPath))
    }
    [System.IO.File]::WriteAllLines($ManifestPath, $ManifestLines.ToArray(), (New-Object System.Text.UTF8Encoding($false)))

    # 5. Create zip archive
    Write-Host "[5/5] Creating archive $ZipPath..."
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal -Force

    $ZipSize = (Get-Item -LiteralPath $ZipPath).Length
    Write-Host ("Release package ready: {0} ({1} bytes, {2} file(s) hashed)" -f $ZipPath, $ZipSize, $ManifestLines.Count) -ForegroundColor Green
}
finally {
    Pop-Location
}
