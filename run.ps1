param([int]$Port = 8501)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw 'Environnement absent. Executez : powershell -ExecutionPolicy Bypass -File scripts\setup.ps1'
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'models\best.pt'))) {
    throw 'Checkpoint requis : models\best.pt. Aucun modele de remplacement ne sera utilise.'
}
# Multipart uploads can spill to disk before app.py handles them. Keep the
# child's temporary files on the project volume, independent of a full C: TEMP.
$safevisionTempDirectory = Join-Path $PSScriptRoot '.cache\tmp'
New-Item -ItemType Directory -Path $safevisionTempDirectory -Force | Out-Null
$safevisionPreviousTemp = $env:TEMP
$safevisionPreviousTmp = $env:TMP
try {
    $env:TEMP = $safevisionTempDirectory
    $env:TMP = $safevisionTempDirectory
    & $venvPython -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port
    $safevisionExitCode = $LASTEXITCODE
} finally {
    $env:TEMP = $safevisionPreviousTemp
    $env:TMP = $safevisionPreviousTmp
}
exit $safevisionExitCode
