param(
    [string]$Tag = "v03c_pgo",
    [string]$DataDir = "C:\Users\Affan\Documents\Hackathon\bench_logs\pgo_data"
)
$ErrorActionPreference = "Continue"
$Repo = "C:\Users\Affan\Documents\Hackathon"
$ProfData = "C:\Program Files\LLVM\bin\llvm-profdata.exe"
$Bench = Join-Path $Repo "bench_logs"

Remove-Item -Recurse -Force $DataDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

Write-Host "=== 1. instrumented build ==="
$env:RUSTFLAGS = "-C target-cpu=skylake -C profile-generate=$DataDir"
Push-Location $Repo
cargo build --release --target x86_64-pc-windows-msvc -p uci 2>&1 | Select-Object -Last 2
Pop-Location
Copy-Item (Join-Path $Repo "target\x86_64-pc-windows-msvc\release\uci.exe") (Join-Path $Bench "uci_pgogen.exe") -Force

Write-Host "=== 2. profile workload (Deep4L NNUE loaded) ==="
$eng = Join-Path $Bench "uci_pgogen.exe"
$evalPath = Join-Path $Repo "weights\nnue_big_deep.bin"
$workload = @(
    @{ fen = "startpos"; ms = 2500 },
    @{ fen = "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"; ms = 2500 },
    @{ fen = "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"; ms = 2000 },
    @{ fen = "fen 8/2p2pk1/1p2p1p1/3pP2p/3P3P/2P2KP1/8/8 w - - 0 40"; ms = 1500 }
)
$runIdx = 0
foreach ($w in $workload) {
    $runIdx++
    $env:LLVM_PROFILE_FILE = (Join-Path $DataDir "run${runIdx}_%p.profraw")
    $input = "uci`nsetoption name Hash value 64`nsetoption name Threads value 1`nsetoption name EvalFile value $evalPath`nisready`nucinewgame`nposition $($w.fen)`ngo infinite`n"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $eng
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $p.StandardInput.Write($input)
    $p.StandardInput.Flush()
    Start-Sleep -Milliseconds $w.ms
    $p.StandardInput.WriteLine("stop")
    $p.StandardInput.Flush()
    Start-Sleep -Milliseconds 400
    $p.StandardInput.WriteLine("quit")
    $p.StandardInput.Flush()
    $p.WaitForExit(3000) | Out-Null
    if (-not $p.HasExited) { $p.Kill() }
    $p.Dispose()
}
# also a depth run (exercises aspiration / PV / TT paths)
$env:LLVM_PROFILE_FILE = (Join-Path $DataDir "run_depth_%p.profraw")
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $eng
$psi.UseShellExecute = $false
$psi.RedirectStandardInput = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true
$p = [System.Diagnostics.Process]::Start($psi)
$p.StandardInput.Write("uci`nsetoption name Hash value 64`nsetoption name Threads value 1`nsetoption name EvalFile value $evalPath`nsetoption name MultiPV value 3`nisready`nucinewgame`nposition startpos`ngo depth 14`n")
$p.StandardInput.Flush()
while ($true) { $l = $p.StandardOutput.ReadLine(); if ($null -eq $l -or $l -like "bestmove*") { break } }
$p.StandardInput.WriteLine("quit"); $p.StandardInput.Flush()
$p.WaitForExit(3000) | Out-Null
if (-not $p.HasExited) { $p.Kill() }
$p.Dispose()

$raws = Get-ChildItem -Path $DataDir -Filter *.profraw
Write-Host "profraw files: $($raws.Count)"
& $ProfData merge -o (Join-Path $DataDir "merged.profdata") $DataDir 2>&1 | Select-Object -Last 2

Write-Host "=== 3. profile-use build ==="
$env:RUSTFLAGS = "-C target-cpu=skylake -C profile-use=$DataDir\merged.profdata"
Push-Location $Repo
cargo build --release --target x86_64-pc-windows-msvc -p uci 2>&1 | Select-Object -Last 3
Pop-Location
Copy-Item (Join-Path $Repo "target\x86_64-pc-windows-msvc\release\uci.exe") (Join-Path $Bench "${Tag}.exe") -Force
Write-Host "=== 4. cleanup ==="
Remove-Item -Recurse -Force $DataDir
$env:RUSTFLAGS = ""
Get-Item (Join-Path $Bench "${Tag}.exe") | Select-Object Name, Length
