param(
    [string]$Tag = "deep_vs_fast",
    [int]$Games = 60,
    [string]$TC = "5+0.05",
    [string]$Engine = "C:\Users\Affan\Documents\Hackathon\bench_logs\uci_v03f.exe",
    [string]$NameA = "deep",
    [string]$OptA = "EvalFile=C:\Users\Affan\Documents\Hackathon\weights\nnue_big_deep.bin",
    [string]$NameB = "fast",
    [string]$OptB = "FastEvalFile=C:\Users\Affan\Documents\Hackathon\weights\nnue_fast.bin",
    [int]$Threads = 1,
    [int]$HashMB = 64,
    [int]$Concurrency = 1
)
$ErrorActionPreference = "Continue"
$BenchDir = "C:\Users\Affan\Documents\Hackathon\bench_logs"
$FastChess = "C:\Users\Affan\Documents\Chess-And-System\ChessBench\fastchess.exe"
$Openings = "C:\Users\Affan\Documents\Chess-And-System\ChessBench\openings.epd"
$rounds = [Math]::Max(1, [int]($Games / 2))
$pgnOut = Join-Path $BenchDir "${Tag}.pgn"

$ea = @("-engine", "cmd=$Engine", "name=$NameA", "option.Threads=$Threads", "option.Hash=$HashMB")
foreach ($kv in ($OptA -split ';')) { if ($kv -ne "") { $ea += "option.$kv" } }
$eb = @("-engine", "cmd=$Engine", "name=$NameB", "option.Threads=$Threads", "option.Hash=$HashMB")
foreach ($kv in ($OptB -split ';')) { if ($kv -ne "") { $eb += "option.$kv" } }

$args = $ea + $eb + @(
    "-each", "tc=$TC",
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
