param(
    [string]$RunId = "",
    [switch]$SkipGitPull,
    [switch]$CompactQwen,
    [bool]$LoadIn4Bit = $true,
    [string]$BaseModel = "Qwen/Qwen3.5-2B",
    [string]$InputLog = "",
    [string]$Format = "csv",
    [double]$MaxShardMB = 40.0
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CacheRoot = Join-Path $RepoRoot ".cache"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:MODELSCOPE_CACHE = Join-Path $CacheRoot "modelscope"
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding
foreach ($Directory in @($env:TEMP, $env:HF_HOME, $env:TORCH_HOME, $env:MODELSCOPE_CACHE, $env:PIP_CACHE_DIR)) {
    New-Item -ItemType Directory -Force -Path $Directory | Out-Null
}

# Resolve a caller-relative log before switching to the repository directory.
if ($InputLog) {
    $InputLog = (Resolve-Path -LiteralPath $InputLog).Path
}

function Invoke-CheckedCli {
    param([string[]]$CliArguments)
    & $script:Cli @CliArguments
    if ($LASTEXITCODE -ne 0) {
        throw "can-llm-ids $($CliArguments[0]) failed (exit $LASTEXITCODE)."
    }
}

Push-Location $RepoRoot
try {
    if (-not $SkipGitPull) {
        $Remotes = @(& git remote)
        if ($LASTEXITCODE -ne 0) { throw "Unable to list Git remotes." }
        if ($Remotes -contains "origin") {
            & git pull --ff-only
            if ($LASTEXITCODE -ne 0) { throw "git pull --ff-only failed." }
        } else {
            Write-Host "No origin remote; verifying local artifacts."
        }
    }

    $ExportRoot = Join-Path $RepoRoot "artifacts\exported_adapters"
    if (-not $RunId) {
        $Newest = $null
        if (Test-Path -LiteralPath $ExportRoot -PathType Container) {
            $Newest = Get-ChildItem -LiteralPath $ExportRoot -Directory |
                Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
        }
        if ($null -eq $Newest) {
            throw "No exported checkpoint found in $ExportRoot. Train/export or pull a run first."
        }
        $RunId = $Newest.Name
    }
    if ($RunId -in @(".", "..") -or $RunId -match '[\\/:*?"<>|]' -or [string]::IsNullOrWhiteSpace($RunId)) {
        throw "RunId must be a single directory name."
    }
    $Checkpoint = Join-Path $ExportRoot $RunId
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Container)) {
        throw "Exported checkpoint does not exist: $Checkpoint"
    }
    if ($MaxShardMB -le 0 -or [double]::IsNaN($MaxShardMB) -or [double]::IsInfinity($MaxShardMB)) {
        throw "MaxShardMB must be finite and positive."
    }
    $script:Cli = Join-Path $RepoRoot ".venv\Scripts\can-llm-ids.exe"
    if (-not (Test-Path -LiteralPath $script:Cli -PathType Leaf)) {
        throw "Missing $script:Cli. Install the project with .\.venv\Scripts\python.exe -m pip install -e ."
    }
    $ModelArguments = @("--checkpoint-dir", $Checkpoint)
    if ($CompactQwen) {
        $ModelArguments += "--compact-qwen"
    } else {
        $ModelArguments += @("--base-model", $BaseModel)
        if ($LoadIn4Bit) { $ModelArguments += "--load-in-4bit" }
    }
    Write-Host "Verifying run: $RunId"
    $ShardLimit = $MaxShardMB.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    Invoke-CheckedCli -CliArguments (@("verify-export") + $ModelArguments + @("--max-shard-mb", $ShardLimit))

    $ReportRoot = Join-Path $RepoRoot "artifacts\reports\$RunId"
    if (Test-Path -LiteralPath $ReportRoot -PathType Container) {
        Get-ChildItem -LiteralPath $ReportRoot -File -Recurse |
            Where-Object { $_.Extension -in @(".json", ".md") } |
            Sort-Object FullName | ForEach-Object {
                Write-Host "--- $($_.Name) ---"
                Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | Write-Host
            }
    }
    if ($InputLog) {
        Write-Host "Inference: input log"
        Invoke-CheckedCli -CliArguments (@("infer") + $ModelArguments + @("--input", $InputLog, "--format", $Format))
    } else {
        Write-Host "Inference: normal synthetic window"
        Invoke-CheckedCli -CliArguments (@("infer") + $ModelArguments + @("--synthetic-demo"))
        Write-Host "Inference: A5 stealth masquerade"
        Invoke-CheckedCli -CliArguments (@("infer") + $ModelArguments + @("--synthetic-demo", "--attack", "A5"))
    }
    Write-Host "Local verification completed: $RunId"
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    Pop-Location
}
exit 0
