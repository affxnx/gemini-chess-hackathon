param(
    [string]$DownloadDir = "C:\Users\Affan\Downloads",
    [string]$Repo = "C:\Users\Affan\Documents\Hackathon"
)
$ErrorActionPreference = "Continue"
$dest = Join-Path $Repo "weights"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach ($f in @("nnue_fast.bin", "nnue_big_deep.bin")) {
    $src = Join-Path $DownloadDir $f
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $dest $f) -Force
        $len = (Get-Item (Join-Path $dest $f)).Length
        Write-Host "copied $f ($len bytes)"
    } else {
        Write-Host "MISSING in Downloads: $f"
    }
}
$fast = Join-Path $dest "nnue_fast.bin"
$deep = Join-Path $dest "nnue_big_deep.bin"
if ((Test-Path $fast) -or (Test-Path $deep)) {
    $args = @()
    if (Test-Path $fast) { $args += $fast }
    if (Test-Path $deep) { $args += $deep }
    python (Join-Path $Repo "trainer\verify_weights.py") @args
}
