# TANDEM Inference Engine release packager (PowerShell 5.1 compatible).
# Parses version from Cargo.toml, verifies docs match and git tree is clean
# (unless -AllowDirty is passed), builds release binary, enforces a size limit
# of 8 MiB, stages bundle under dist\tandem-v<version>-win-x64\, writes
# SHA256SUMS.txt, and creates the .zip archive.

param(
    [switch]$AllowDirty
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$CargoTomlPath = Join-Path $RepoRoot "Cargo.toml"
if (-not (Test-Path -LiteralPath $CargoTomlPath)) {
    throw "Cargo.toml not found at $CargoTomlPath"
}
$CargoToml = Get-Content -LiteralPath $CargoTomlPath -Raw
if ($CargoToml -notmatch '(?m)^version\s*=\s*"([^"]+)"') {
    throw "Could not parse package version from $CargoTomlPath"
}
$Version = $Matches[1]

# Fail if key docs do not reference the Cargo.toml version.
foreach ($DocRel in @("README.md", "docs/README.md", "CHANGELOG.md")) {
    $DocPath = Join-Path $RepoRoot $DocRel
    if (-not (Test-Path -LiteralPath $DocPath)) {
        throw "Required doc missing: $DocPath"
    }
    $DocText = Get-Content -LiteralPath $DocPath -Raw
    if (-not $DocText.Contains($Version)) {
        throw "Version mismatch: $DocRel does not contain '$Version' from Cargo.toml"
    }
}

$BundleName = "tandem-v$Version-win-x64"
$DistRoot = Join-Path $RepoRoot "dist"
$StageDir = Join-Path $DistRoot $BundleName
$ZipPath = Join-Path $DistRoot ($BundleName + ".zip")
$MaxBinaryBytes = 8 * 1024 * 1024

Write-Host "=== TANDEM Release Packaging ($BundleName) ==="

Push-Location $RepoRoot
try {
    if (-not $AllowDirty) {
        $Dirty = & git status --porcelain
        if ($LASTEXITCODE -ne 0) {
            throw "git status failed with exit code $LASTEXITCODE"
        }
        if ($Dirty) {
            throw "Working tree is dirty. Commit or stash changes, or pass -AllowDirty to override."
        }
    }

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
