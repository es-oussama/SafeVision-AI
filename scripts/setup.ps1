$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$safevisionInstallPaths = @{
    TEMP = '.cache\tmp'
    TMP = '.cache\tmp'
    TMPDIR = '.cache\tmp'
    PIP_CACHE_DIR = '.cache\pip'
    TORCH_HOME = '.cache\torch'
    YOLO_CONFIG_DIR = '.cache\ultralytics'
    MPLCONFIGDIR = '.cache\matplotlib'
}
$safevisionPreviousInstallEnvironment = @{}
foreach ($name in $safevisionInstallPaths.Keys) {
    $safevisionPreviousInstallEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    $directory = Join-Path $projectRoot $safevisionInstallPaths[$name]
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    [Environment]::SetEnvironmentVariable($name, $directory, 'Process')
}
try {
    $venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython)) {
        & py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 et venv sont requis.' }
    }
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'Echec de mise a jour de pip.' }
    & $venvPython -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Echec installation PyTorch CPU.' }
    $lockFile = Join-Path $projectRoot 'requirements-lock.txt'
    if (Test-Path -LiteralPath $lockFile) {
        & $venvPython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r $lockFile
    } else {
        & $venvPython -m pip install -r requirements.txt
    }
    if ($LASTEXITCODE -ne 0) { throw 'Echec installation dependances.' }
    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependances incompatibles.' }
    & $venvPython scripts\verify_model.py
    if ($LASTEXITCODE -ne 0) { throw 'Le checkpoint ne peut pas etre valide.' }
    Write-Host 'Installation terminee. Lancez : powershell -ExecutionPolicy Bypass -File run.ps1'
} finally {
    foreach ($name in $safevisionPreviousInstallEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $safevisionPreviousInstallEnvironment[$name], 'Process')
    }
}
