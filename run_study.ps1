# Resume the complete study locally. All environment/download/output paths stay here.
[CmdletBinding()]
param(
    [ValidateSet('all', 'train', 'select', 'evaluate', 'report')]
    [string]$Stage = 'all',
    [int]$Threads = 0
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP = Join-Path $PSScriptRoot '.tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.tmp\matplotlib'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.downloads\pip-cache'
New-Item -ItemType Directory -Path $env:TEMP, $env:MPLCONFIGDIR, 'logs' -Force | Out-Null
$studyPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $studyPython)) {
    throw 'Create .venv and install requirements.txt before running the study.'
}
if ($Threads -eq 0) {
    if (Test-Path -LiteralPath 'experiments\benchmark.json') {
        $Threads = (Get-Content -Raw 'experiments\benchmark.json' | ConvertFrom-Json).threads
    } else {
        $Threads = 4
    }
}
& $studyPython -u src/ablation.py $Stage --threads $Threads
exit $LASTEXITCODE
