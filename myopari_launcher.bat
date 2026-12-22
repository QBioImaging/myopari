@echo off
rem ===========================================================================
rem  myopari launcher (Windows): install from source and start napari + myopari
rem
rem  Single-file Windows counterpart of myopari_launcher.sh: this .bat starts
rem  PowerShell, which runs the code below the marker line at the bottom of this file.
rem  Double-click it, or run it from an empty folder or from a myopari checkout:
rem    1. gets the myopari source (uses the checkout it is in, else downloads it),
rem    2. creates a Python 3.13 virtual environment (.venv) with uv,
rem    3. installs napari[pyside6,optional], llama-cpp-python (CPU or CUDA wheel
rem       chosen from the NVIDIA driver) and myopari from the source folder
rem       (which brings onnxruntime-gpu[cuda,cudnn], scikit-image, ...),
rem    4. downloads the ONNX model weights into src\myopari\Resources\onnx (once),
rem    5. launches napari with the myopari widget docked.
rem  Later runs skip the installation and launch straight away.
rem
rem  Usage:  myopari_launcher.bat [--reinstall] [napari arguments...]
rem            --reinstall  rebuild the environment from scratch
rem  Env:    MYOPARI_REF=main     branch or tag to download (default: main)
rem          MYOPARI_PYTHON=3.13  Python version of the environment
rem ===========================================================================
setlocal
set "MYOPARI_SCRIPT_DIR=%~dp0"
set "MYOPARI_ARGS=%*"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText('%~f0'); $i=$t.IndexOf('#'+'#POWERSHELL#'+'#'); & ([scriptblock]::Create($t.Substring($i)))"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo myopari launcher failed. See the message above.
    pause
)
exit /b %RC%
##POWERSHELL##
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # much faster Invoke-WebRequest
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$NapariSpec    = 'napari[pyside6,optional]'
$LlamaSpec     = 'llama-cpp-python==0.3.36'
$LlamaIndex    = 'https://abetlen.github.io/llama-cpp-python/whl'
$PythonVersion = if ($env:MYOPARI_PYTHON) { $env:MYOPARI_PYTHON } else { '3.13' }
$Ref           = if ($env:MYOPARI_REF) { $env:MYOPARI_REF } else { 'main' }
$ArchiveUrl    = "https://github.com/QBioImaging/myopari/archive/$Ref.zip"
$ScriptDir     = "$env:MYOPARI_SCRIPT_DIR".TrimEnd('\')

# Split our own flag from the arguments that go on to napari.
$Reinstall = $false
$NapariArgs = @()
foreach ($a in ("$env:MYOPARI_ARGS" -split '\s+' | Where-Object { $_ })) {
    if ($a -in '--reinstall', '-reinstall') { $Reinstall = $true }
    else { $NapariArgs += $a }
}

function Test-MyopariDir([string]$Path) {
    $Path -and (Test-Path (Join-Path $Path 'pyproject.toml')) -and
    (Test-Path (Join-Path $Path 'src\myopari') -PathType Container)
}

# Run a native command and fail the script if it exits non-zero.
function Invoke-Native {
    & $args[0] $args[1..($args.Count - 1)]
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $($args -join ' ')" }
}

# True when the command exits with 0; its output is discarded.
function Test-Native {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $args[0] $args[1..($args.Count - 1)] *> $null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
    finally { $ErrorActionPreference = $old }
}

# Python code that downloads the ONNX weights (NATA-Net) into the myopari
# source tree, once. The package finds them there on its own.
$FetchWeightsPy = @'
import os, tempfile
from myopari import _weights as w

target = w.BUNDLED_DIR
os.makedirs(target, exist_ok=True)
if any(f.lower().endswith('.onnx') for f in os.listdir(target)):
    print('[OK] ONNX model weights already in', target)
else:
    print('Downloading ONNX model weights to', target, '...')
    fd, zip_path = tempfile.mkstemp(suffix='.zip', dir=target)
    os.close(fd)
    try:
        w._download(w.WEIGHTS_URL, zip_path, print)
        names = w._extract_onnx(zip_path, target)
        print('[OK] Model weights ready:', ', '.join(names))
    finally:
        os.remove(zip_path)
'@

try {
    # -----------------------------------------------------------------------
    # 1. Locate or download the myopari source
    # -----------------------------------------------------------------------
    $here = (Get-Location).Path
    if (Test-MyopariDir $ScriptDir)  { $ProjectDir = $ScriptDir }
    elseif (Test-MyopariDir $here)   { $ProjectDir = $here }
    else                             { $ProjectDir = Join-Path $here 'myopari' }

    if (-not (Test-Path $ProjectDir)) {
        $tmp = Join-Path $here ".myopari-download-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            Write-Host "Downloading myopari ($Ref)..."
            Invoke-WebRequest -Uri $ArchiveUrl -OutFile (Join-Path $tmp 'myopari.zip') -UseBasicParsing
            Expand-Archive -Path (Join-Path $tmp 'myopari.zip') -DestinationPath $tmp
            $extracted = Get-ChildItem $tmp -Directory | Where-Object Name -like 'myopari-*' | Select-Object -First 1
            Move-Item $extracted.FullName $ProjectDir
        } finally {
            Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    if (-not (Test-MyopariDir $ProjectDir)) {
        throw "$ProjectDir is not a myopari source folder."
    }

    Set-Location $ProjectDir
    $VenvDir   = Join-Path $ProjectDir '.venv'
    $PythonExe = Join-Path $VenvDir 'Scripts\python.exe'
    $Marker    = Join-Path $VenvDir '.myopari_installed'

    # A failure is not fatal: myopari downloads the weights on first use.
    function Get-Weights {
        $py = Join-Path $env:TEMP 'myopari_fetch_weights.py'
        try {
            Set-Content -Path $py -Value $FetchWeightsPy -Encoding ASCII
            Invoke-Native $PythonExe $py
        } catch {
            Write-Warning 'Could not download the model weights now; myopari will retry on first use.'
        } finally {
            Remove-Item $py -ErrorAction SilentlyContinue
        }
    }

    function Start-Myopari {
        Get-Weights
        Write-Host 'Launching napari with myopari...'
        # Also available from the napari menu: Plugins -> myopari -> myopari.
        & $PythonExe -m napari -w myopari @NapariArgs
        exit $LASTEXITCODE
    }

    # -----------------------------------------------------------------------
    # 2. Already installed? Launch straight away
    # -----------------------------------------------------------------------
    if (-not $Reinstall -and (Test-Path $Marker) -and (Test-Path $PythonExe) -and
        (Test-Native $PythonExe -c 'import napari, myopari')) {
        Start-Myopari
    }

    Write-Host "Setting up myopari with Python $PythonVersion in $VenvDir ..."

    # -----------------------------------------------------------------------
    # 3. uv and the virtual environment
    # -----------------------------------------------------------------------
    # uv's default install directory, including on subsequent script runs.
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw 'uv was installed but is not on PATH; open a new terminal and run this script again.'
        }
    }

    if ($Reinstall -and (Test-Path $VenvDir)) { Remove-Item $VenvDir -Recurse -Force }
    Remove-Item $Marker -ErrorAction SilentlyContinue
    Invoke-Native uv venv --python $PythonVersion --allow-existing $VenvDir

    # -----------------------------------------------------------------------
    # 4. Detect the CUDA version supported by the NVIDIA driver (if any)
    # -----------------------------------------------------------------------
    $CudaTag = ''
    $smi = ''
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try { $smi = (& nvidia-smi 2>$null) -join "`n" } catch { $smi = '' }
    }
    # Recent drivers label this "CUDA UMD Version"; older ones "CUDA Version".
    if ($smi -match 'CUDA( UMD)? Version:\s*(\d+)\.(\d+)') {
        $CudaVersion = "$($Matches[2]).$($Matches[3])"
        $CudaCode = [int]$Matches[2] * 100 + [int]$Matches[3]
        Write-Host "[OK] NVIDIA driver supports CUDA $CudaVersion"
        # Newest llama-cpp-python wheel that the installed driver can run.
        if ($CudaCode -ge 1108) { $CudaTag = 'cu118' }
        if ($CudaCode -ge 1201) { $CudaTag = 'cu121' }
        if ($CudaCode -ge 1202) { $CudaTag = 'cu122' }
        if ($CudaCode -ge 1203) { $CudaTag = 'cu123' }
        if ($CudaCode -ge 1204) { $CudaTag = 'cu124' }
        if ($CudaCode -ge 1205) { $CudaTag = 'cu125' }
        if ($CudaCode -ge 1300) { $CudaTag = 'cu130' }
        if ($CudaCode -ge 1302) { $CudaTag = 'cu132' }
    } else {
        Write-Host '[INFO] No NVIDIA GPU / CUDA detected; using the CPU wheel.'
    }

    # -----------------------------------------------------------------------
    # 5. Dependencies and myopari (from source)
    # -----------------------------------------------------------------------
    Write-Host 'Installing napari (PySide6 + optional extras)...'
    Invoke-Native uv pip install --python $PythonExe $NapariSpec

    function Install-Llama([string]$Tag) {
        Invoke-Native uv pip install --python $PythonExe $LlamaSpec `
            --only-binary llama-cpp-python `
            --extra-index-url "$LlamaIndex/$Tag" --reinstall-package llama-cpp-python
    }

    Write-Host 'Installing llama-cpp-python...'
    if ($CudaTag) {
        Write-Host "[INFO] Using the $CudaTag wheel"
        $ok = $true
        try { Install-Llama $CudaTag } catch { $ok = $false }
        if (-not $ok -or -not (Test-Native $PythonExe -c 'import llama_cpp')) {
            Write-Warning "CUDA wheel $CudaTag is not usable here; falling back to the CPU wheel."
            Install-Llama 'cpu'
        }
    } else {
        Install-Llama 'cpu'
    }

    Write-Host 'Installing myopari from source...'
    Invoke-Native uv pip install --python $PythonExe -e $ProjectDir

    New-Item -ItemType File -Path $Marker -Force | Out-Null
    Write-Host 'Installation complete.'
    Start-Myopari
} catch {
    Write-Host ''
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
