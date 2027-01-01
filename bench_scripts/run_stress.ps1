param(
    [string]$Tag = "stress_v03c",
    [int]$Games = 100,
    [string]$TC = "5+0.05",
    [string]$EngineA = "C:\Users\Affan\Documents\Hackathon\bench_logs\uci_v03c.exe",
    [string]$NameA = "v03c_a",
    [string]$EngineB = "C:\Users\Affan\Documents\Hackathon\bench_logs\uci_v03c.exe",
    [string]$NameB = "v03c_b",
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
$logOut = Join-Path $BenchDir "${Tag}.enginelog.txt"

$args = @(
    "-engine", "cmd=$EngineA", "name=$NameA", "option.Threads=$Threads", "option.Hash=$HashMB",
    "-engine", "cmd=$EngineB", "name=$NameB", "option.Threads=$Threads", "option.Hash=$HashMB",
    "-each", "tc=$TC",
    "-openings", "file=$Openings", "format=epd", "order=random",
    "-rounds", "$rounds", "-repeat", "-concurrency", "$Concurrency",
    "-pgnout", "file=$pgnOut",
    "-log", "file=$logOut", "level=warn", "engine=true", "append=false",
    "-recover"
)
Push-Location $BenchDir
try {
    & $FastChess @args 2>&1 | Out-File -FilePath (Join-Path $BenchDir "${Tag}.log") -Encoding utf8
    "FASTCHESS_EXIT=$LASTEXITCODE"
} finally {
    Pop-Location
}
