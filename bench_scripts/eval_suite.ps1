param(
    [ValidateSet("infinite", "equal_nodes", "blitz", "ltc", "stc")]
    [string]$Mode = "infinite",
    [string]$EngineA = "c:\Users\Affan\Documents\Hackathon\bench_logs\uci_v03b.exe",
    [string]$EngineB = "c:\Users\Affan\Documents\Hackathon\bench_logs\v02e.exe",
    [string]$NameA = "v03b",
    [string]$NameB = "v02e",
    [int]$Games = 0,
    [int]$Threads = 1,
    [int]$HashMB = 64,
    [string]$EvalFileA = "",
    [string]$FastEvalFileA = "",
    [int]$DualThresholdA = 0,
    [string]$SyzygyPath = "C:\Users\Affan\Apps\Syzygy345",
    [string]$Tag = ""
)

$ErrorActionPreference = "Stop"
$BenchDir = "c:\Users\Affan\Documents\Hackathon\bench_logs"
$FastChess = "C:\Users\Affan\Documents\Chess-And-System\ChessBench\fastchess.exe"
$Openings = "C:\Users\Affan\Documents\Chess-And-System\ChessBench\openings.epd"

New-Item -ItemType Directory -Force -Path $BenchDir | Out-Null

function Run-UciCommands {
    param(
        [string]$ExePath,
        [string[]]$Cmds,
        [int]$WaitAfterGoMs = 5000,
        [switch]$StopAtEnd
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ExePath
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    try {
        foreach ($c in $Cmds) {
            $p.StandardInput.WriteLine($c)
            $p.StandardInput.Flush()
            if ($c -eq "uci") {
                while ($true) {
                    $line = $p.StandardOutput.ReadLine()
                    if ($null -eq $line -or $line -eq "uciok") { break }
                    if ($line -like "info string*") { Write-Host "  $line" }
                }
            } elseif ($c -eq "isready") {
                while ($true) {
                    $line = $p.StandardOutput.ReadLine()
                    if ($null -eq $line -or $line -eq "readyok") { break }
                    if ($line -like "info string*") { Write-Host "  $line" }
                }
            }
        }
        if ($StopAtEnd) {
            Start-Sleep -Milliseconds $WaitAfterGoMs
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $p.StandardInput.WriteLine("stop")
            $p.StandardInput.Flush()
            $lines = @()
            while ($true) {
                $line = $p.StandardOutput.ReadLine()
                if ($null -eq $line) { break }
                $lines += $line
                if ($line -like "bestmove*") { break }
            }
            $sw.Stop()
            return [pscustomobject]@{ Lines = $lines; StopMs = $sw.Elapsed.TotalMilliseconds }
        } else {
            $lines = @()
            while ($true) {
                $line = $p.StandardOutput.ReadLine()
                if ($null -eq $line) { break }
                $lines += $line
                if ($line -like "bestmove*") { break }
            }
            return [pscustomobject]@{ Lines = $lines; StopMs = 0.0 }
        }
    } finally {
        try {
            $p.StandardInput.WriteLine("quit")
            $p.StandardInput.Flush()
            $p.WaitForExit(1500) | Out-Null
        } catch {}
        if (-not $p.HasExited) { $p.Kill() }
        $p.Dispose()
    }
}

if ($Mode -eq "infinite") {
    Write-Host "=== INFINITE-MODE & SYZYGY SUITE ($EngineA, Threads=$Threads, Hash=$HashMB MB) ==="
    $baseOpts = @(
        "uci",
        "setoption name Hash value $HashMB",
        "setoption name Threads value $Threads"
    )
    if ($EvalFileA -ne "" -and (Test-Path $EvalFileA)) { $baseOpts += "setoption name EvalFile value $EvalFileA" }
    if ($FastEvalFileA -ne "" -and (Test-Path $FastEvalFileA)) { $baseOpts += "setoption name FastEvalFile value $FastEvalFileA" }
    if ($DualThresholdA -gt 0) { $baseOpts += "setoption name DualNetThreshold value $DualThresholdA" }
    if ($SyzygyPath -ne "" -and (Test-Path $SyzygyPath)) { $baseOpts += "setoption name SyzygyPath value $SyzygyPath" }
    $baseOpts += "isready"

    $positions = @(
        @{ Name = "Startpos 5s"; Fen = "startpos"; Ms = 5000; MultiPV = 1 },
        @{ Name = "Kiwipete 5s"; Fen = "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"; Ms = 5000; MultiPV = 1 },
        @{ Name = "Middlegame 5s"; Fen = "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"; Ms = 5000; MultiPV = 1 },
        @{ Name = "Legals Mate M2"; Fen = "fen r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1"; Ms = 1500; MultiPV = 1 },
        @{ Name = "Syzygy KQvKR 4pc"; Fen = "fen 8/8/8/8/8/4k3/1r6/4K2Q w - - 0 1"; Ms = 1500; MultiPV = 1 }
    )
    foreach ($pos in $positions) {
        Write-Host "--- $($pos.Name) ---"
        $cmds = $baseOpts + @("ucinewgame", "setoption name MultiPV value $($pos.MultiPV)", "position $($pos.Fen)", "go infinite")
        $res = Run-UciCommands -ExePath $EngineA -Cmds $cmds -WaitAfterGoMs $pos.Ms -StopAtEnd
        $infos = @($res.Lines | Where-Object { $_ -like "info depth*" })
        $lastInfo = if ($infos.Count -gt 0) { $infos[-1] } else { "(none)" }
        $bms = @($res.Lines | Where-Object { $_ -like "bestmove*" })
        $bm = if ($bms.Count -gt 0) { $bms[-1] } else { "(none)" }
        Write-Host "  LAST: $lastInfo"
        Write-Host "  $bm  (stop=$($res.StopMs.ToString('F2')) ms)"
    }

    Write-Host "--- MultiPV=5 Overhead Check ---"
    foreach ($mpvCase in @(
        @{ Name = "Startpos D18"; Fen = "startpos"; Depth = 18 },
        @{ Name = "Kiwipete D16"; Fen = "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"; Depth = 16 }
    )) {
        $c1 = $baseOpts + @("ucinewgame", "setoption name MultiPV value 1", "position $($mpvCase.Fen)", "go depth $($mpvCase.Depth)")
        $r1 = Run-UciCommands -ExePath $EngineA -Cmds $c1
        $i1s = @($r1.Lines | Where-Object { $_ -like "info depth $($mpvCase.Depth) *" })
        $i1 = if ($i1s.Count -gt 0) { $i1s[-1] } else { "(none)" }

        $c5 = $baseOpts + @("ucinewgame", "setoption name MultiPV value 5", "position $($mpvCase.Fen)", "go depth $($mpvCase.Depth)")
        $r5 = Run-UciCommands -ExePath $EngineA -Cmds $c5
        $i5s = @($r5.Lines | Where-Object { $_ -like "info depth $($mpvCase.Depth) * multipv 1 *" })
        $i5 = if ($i5s.Count -gt 0) { $i5s[-1] } else { "(none)" }
        Write-Host "  $($mpvCase.Name) MPV1: $i1"
        Write-Host "  $($mpvCase.Name) MPV5: $i5"
    }
    exit 0
}

# Match modes via fastchess (run strictly inside bench_logs/ so recovery files stay out of root).
$tcArgs = @()
$defaultGames = 40
switch ($Mode) {
    "equal_nodes" { $tcArgs = @("-each", "nodes=50000", "tc=inf"); $defaultGames = 60 }
    "stc"         { $tcArgs = @("-each", "tc=5+0.05"); $defaultGames = 80 }
    "blitz"       { $tcArgs = @("-each", "tc=15+0.15"); $defaultGames = 40 }
    "ltc"         { $tcArgs = @("-each", "tc=60+0.6"); $defaultGames = 24 }
}
if ($Games -le 0) { $Games = $defaultGames }
$rounds = [Math]::Max(1, [int]($Games / 2))
$pgnName = if ($Tag -ne "") { "${Tag}_${Mode}.pgn" } else { "${NameA}_vs_${NameB}_${Mode}.pgn" }
$pgnOut = Join-Path $BenchDir $pgnName

$engAArgs = @("-engine", "cmd=$EngineA", "name=$NameA", "option.Threads=$Threads", "option.Hash=$HashMB")
if ($EvalFileA -ne "" -and (Test-Path $EvalFileA)) { $engAArgs += "option.EvalFile=$EvalFileA" }
if ($FastEvalFileA -ne "" -and (Test-Path $FastEvalFileA)) { $engAArgs += "option.FastEvalFile=$FastEvalFileA" }
if ($DualThresholdA -gt 0) { $engAArgs += "option.DualNetThreshold=$DualThresholdA" }
if ($SyzygyPath -ne "" -and (Test-Path $SyzygyPath)) { $engAArgs += "option.SyzygyPath=$SyzygyPath" }

$engBArgs = @("-engine", "cmd=$EngineB", "name=$NameB", "option.Threads=$Threads", "option.Hash=$HashMB")
if ($SyzygyPath -ne "" -and (Test-Path $SyzygyPath) -and ($NameB -like "*sf*" -or $NameB -like "*stockfish*")) {
    $engBArgs += "option.SyzygyPath=$SyzygyPath"
}

$fcArgs = $engAArgs + $engBArgs + $tcArgs + @(
    "-openings", "file=$Openings", "format=epd", "order=random",
    "-rounds", "$rounds", "-repeat", "-concurrency", "1",
    "-pgnout", "file=$pgnOut",
    "-recover"
)

Write-Host "=== FASTCHESS $Mode ($NameA vs $NameB, games=$Games, T=$Threads, Hash=$HashMB MB) ==="
Push-Location $BenchDir
try {
    & $FastChess @fcArgs
    if ($LASTEXITCODE -ne 0) { throw "fastchess failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
