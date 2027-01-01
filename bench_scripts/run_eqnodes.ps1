param(
    [string]$Tag = "eq",
    [int]$Games = 60,
    [int]$Nodes = 50000,
    [string]$EngineA = "C:\Users\Affan\Documents\Hackathon\bench_logs\uci_v03c.exe",
    [string]$NameA = "v03c",
    [string]$EngineB = "C:\Users\Affan\Documents\Hackathon\bench_logs\v02e.exe",
    [string]$NameB = "v02e",
    [int]$Threads = 1,
    [int]$HashMB = 64,
    [int]$Concurrency = 2
)
$ErrorActionPreference = "Stop"
$BenchDir = "C:\Users\Affan\Documents\Hackathon\bench_logs"
$FastChess = "C:\Users\Affan\Documents\Chess-And-System\ChessBench\fastchess.exe"
$Openings = "C:\Users\Affan\Documents\Chess-And-System\ChessBench\openings.epd"
$rounds = [Math]::Max(1, [int]($Games / 2))
$pgnOut = Join-Path $BenchDir "${Tag}.pgn"

$args = @(
    "-engine", "cmd=$EngineA", "name=$NameA", "option.Threads=$Threads", "option.Hash=$HashMB",
    "-engine", "cmd=$EngineB", "name=$NameB", "option.Threads=$Threads", "option.Hash=$HashMB",
    "-each", "nodes=$Nodes", "tc=inf",
    "-openings", "file=$Openings", "format=epd", "order=random",
    "-rounds", "$rounds", "-repeat", "-concurrency", "$Concurrency",
    "-pgnout", "file=$pgnOut", "-recover"
)
Push-Location $BenchDir
try {
    & $FastChess @args 2>&1 | Out-File -FilePath (Join-Path $BenchDir "${Tag}.log") -Encoding utf8
    "FASTCHESS_EXIT=$LASTEXITCODE"
} finally {
    Pop-Location
}
