@echo off
rem ===========================================================================
rem  myopari launcher (Windows 10/11 x64): install and start napari with myopari
rem
rem  Works on a new machine: double-click it (no terminal knowledge needed). This
rem  .bat starts PowerShell, which runs the code below the marker line at the
rem  bottom of this file. It:
rem    1. gets the myopari source (the checkout it is in, else downloads it),
rem    2. installs the Visual C++ runtime if it is missing (asks for admin),
rem    3. creates a Python 3.13 environment (.venv) with uv,
rem    4. installs napari, llama-cpp-python (CPU or CUDA) and myopari,
rem    5. installs the Rust package myopari-core: a ready-made wheel from a
rem       "wheels" folder next to this file or in the source if there is one,
rem       else the wheel of the GitHub release core-v<version>; without one, it
rem       installs the Visual Studio C++ Build Tools (several GB, asks for
rem       admin) and Rust, and builds it from the source,
rem    6. downloads the model weights and launches napari with myopari.
rem  Later runs launch straight away. If the Rust package cannot be installed,
rem  myopari still starts, with the slower Python code (same results).
rem
rem  No uv cache is left behind: uv works in <myopari folder>\.uv-cache, which is
rem  deleted after the installation. A uv cache that was already on the machine is
rem  not touched. Rust and cargo keep their files, so a later build is faster.
rem
rem  Outside a checkout, the source goes into %USERPROFILE%\myopari. To
rem  start again from nothing, delete that folder.
rem
rem  Usage:  myopari_launcher.bat [--reinstall] [napari arguments...]
rem            --reinstall  rebuild the environment (also after a source update)
rem  Env:    MYOPARI_REPO, MYOPARI_REF          GitHub repository and branch to
rem                                              download instead of the default
rem          MYOPARI_PYTHON=3.13               Python version of the environment
rem          MYOPARI_SETUP_ONLY=1              install, but do not start napari
rem
rem  A GPU needs the NVIDIA driver; this script does not install it.
rem  myopari-core is never installed by name from PyPI, only from these places.
rem ===========================================================================
setlocal
set "MYOPARI_SCRIPT_DIR=%~dp0"
set "MYOPARI_SCRIPT=%~f0"
set "MYOPARI_ARGS=%*"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText($env:MYOPARI_SCRIPT); $i=$t.IndexOf('#'+'#POWERSHELL#'+'#'); & ([scriptblock]::Create($t.Substring($i)))"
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
# "repository:branch" to download
if ($env:MYOPARI_REPO -or $env:MYOPARI_REF) {
    $Repo = if ($env:MYOPARI_REPO) { $env:MYOPARI_REPO } else { 'minhnhattrinh312/myopari' }
    $Ref  = if ($env:MYOPARI_REF) { $env:MYOPARI_REF } else { 'main' }
    $Sources = @("${Repo}:$Ref")
} else {
    $Sources = @('minhnhattrinh312/myopari:main')
}
# GitHub releases with the ready-made wheels of myopari-core (tag core-v<version>)
$WheelRepo     = if ($env:MYOPARI_REPO) { $env:MYOPARI_REPO } else { 'minhnhattrinh312/myopari' }
$CoreReleases  = "https://github.com/$WheelRepo/releases/download"
# oldest Rust that builds myopari-core (rust-version in its Cargo.toml)
$MinRustMinor  = 85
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

# Delete the install cache; $CacheDir is set only while installing.
function Remove-InstallCache {
    if (-not $CacheDir -or -not (Test-Path $CacheDir)) { return }
    # rd copes with the long paths that Remove-Item of Windows PowerShell cannot
    cmd /c "rd /s /q `"$CacheDir`""
    if (Test-Path $CacheDir) { Write-Warning "Could not delete $CacheDir; it is safe to delete by hand." }
}

# Download a Microsoft or rustup installer and run it.
function Invoke-Installer([string]$Url, [string]$Name, [string[]]$Arguments, [switch]$Admin) {
    $file = Join-Path $env:TEMP $Name
    Invoke-WebRequest -Uri $Url -OutFile $file -UseBasicParsing
    $options = @{ FilePath = $file; ArgumentList = $Arguments; Wait = $true; PassThru = $true }
    if ($Admin) { $options.Verb = 'RunAs' }
    $process = Start-Process @options
    Remove-Item $file -ErrorAction SilentlyContinue
    # 3010: done, restart needed later; 1638: a newer version is already there
    if ($process.ExitCode -notin 0, 3010, 1638) { throw "$Name failed (exit code $($process.ExitCode))." }
}

# onnxruntime, ITK and the Rust package need the Visual C++ runtime.
function Install-VcRuntime {
    $system = Join-Path $env:SystemRoot 'System32'
    if ((Test-Path (Join-Path $system 'msvcp140.dll')) -and (Test-Path (Join-Path $system 'vcruntime140_1.dll'))) {
        return
    }
    Write-Host 'Installing the Visual C++ runtime (Windows asks for permission)...'
    Invoke-Installer 'https://aka.ms/vs/17/release/vc_redist.x64.exe' 'vc_redist.x64.exe' `
        @('/install', '/quiet', '/norestart') -Admin
}

# The linker and Windows SDK that Rust needs.
function Install-BuildTools {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $found = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($found) { return }
    }
    Write-Host 'Installing the Visual Studio C++ Build Tools: several GB, this takes a while.'
    Write-Host 'Windows asks for permission. Installing them accepts the Microsoft license terms.'
    Invoke-Installer 'https://aka.ms/vs/17/release/vs_BuildTools.exe' 'vs_BuildTools.exe' `
        @('--quiet', '--wait', '--norestart', '--nocache',
          '--add', 'Microsoft.VisualStudio.Workload.VCTools', '--includeRecommended') -Admin
}

function Test-RecentRust {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { return $false }
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { $version = "$(& cargo --version 2>$null)" }
    catch { $version = '' }
    finally { $ErrorActionPreference = $old }
    return ($version -match '^cargo 1\.(\d+)\.') -and ([int]$Matches[1] -ge $MinRustMinor)
}

function Install-Rust {
    $env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
    if (Test-RecentRust) { return }
    if (Get-Command rustup -ErrorAction SilentlyContinue) {
        Invoke-Native rustup toolchain install stable --profile minimal
    } else {
        Write-Host 'Installing Rust (rustup)...'
        Invoke-Installer 'https://win.rustup.rs/x86_64' 'rustup-init.exe' `
            @('-y', '--profile', 'minimal', '--no-modify-path')
    }
    $env:RUSTUP_TOOLCHAIN = 'stable'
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

$CacheDir = $null
try {
    # -----------------------------------------------------------------------
    # 1. Locate or download the myopari source
    # -----------------------------------------------------------------------
    $here = (Get-Location).Path
    if (Test-MyopariDir $ScriptDir)  { $ProjectDir = $ScriptDir }
    elseif (Test-MyopariDir $here)   { $ProjectDir = $here }
    else                             { $ProjectDir = Join-Path $env:USERPROFILE 'myopari' }

    if (-not (Test-Path $ProjectDir)) {
        $tmp = Join-Path (Split-Path $ProjectDir) ".myopari-download-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            foreach ($source in $Sources) {
                $repo, $ref = $source -split ':', 2
                $part = Join-Path $tmp ([guid]::NewGuid().ToString('N').Substring(0, 8))
                New-Item -ItemType Directory -Path $part | Out-Null
                $zip = Join-Path $part 'myopari.zip'
                Write-Host "Downloading myopari ($repo, $ref)..."
                try { Invoke-WebRequest -Uri "https://github.com/$repo/archive/$ref.zip" -OutFile $zip -UseBasicParsing }
                catch { continue }
                Expand-Archive -Path $zip -DestinationPath $part
                $extracted = Get-ChildItem $part -Directory | Where-Object Name -like 'myopari-*' | Select-Object -First 1
                if ($extracted -and (Test-Path (Join-Path $extracted.FullName 'rust\myopari-core\Cargo.toml'))) {
                    Move-Item $extracted.FullName $ProjectDir
                    break
                }
            }
        } finally {
            Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
        }
        if (-not (Test-Path $ProjectDir)) {
            throw 'Could not download the myopari source with the Rust code. Check the internet connection, then try again.'
        }
    }
    if (-not (Test-MyopariDir $ProjectDir)) {
        throw "$ProjectDir is not a myopari source folder."
    }

    $CoreDir = Join-Path $ProjectDir 'rust\myopari-core'
    if (-not (Test-Path (Join-Path $CoreDir 'Cargo.toml'))) {
        throw "$ProjectDir has no rust\myopari-core folder, so it has no Rust code. Delete or rename that folder, then start again."
    }

    Set-Location $ProjectDir
    $VenvDir   = Join-Path $ProjectDir '.venv'
    $PythonExe = Join-Path $VenvDir 'Scripts\python.exe'
    $Marker    = Join-Path $VenvDir '.myopari_installed'

    # the newest kernel: an older myopari-core does not count as installed
    function Test-RustReady { Test-Native $PythonExe -c 'import myopari_core; myopari_core.aha17_labels' }

    function Install-CoreWheel {
        foreach ($folder in (Join-Path $ScriptDir 'wheels'), (Join-Path $ProjectDir 'wheels')) {
            if (-not (Test-Path (Join-Path $folder 'myopari_core-*.whl'))) { continue }
            Write-Host "Installing myopari-core from $folder ..."
            try {
                # --no-index: only the files in this folder; uv picks the right platform
                Invoke-Native uv pip install --python $PythonExe --no-index --no-deps --find-links $folder `
                    --reinstall-package myopari-core myopari-core
                if (Test-RustReady) { return $true }
            } catch { }
            Write-Warning "No usable wheel for this machine in $folder."
        }
        return $false
    }

    # The published wheel of this version of the Rust code: no compiler needed.
    function Install-CoreRelease {
        # a git checkout may have local changes to the Rust code: build those
        if (Test-Path (Join-Path $ProjectDir '.git')) { return $false }
        $line = Select-String -Path (Join-Path $CoreDir 'Cargo.toml') -Pattern '^version = "([^"]+)"' |
            Select-Object -First 1
        if (-not $line) { return $false }
        $version = $line.Matches[0].Groups[1].Value
        Write-Host "Downloading myopari-core $version..."
        try {
            Invoke-Native uv pip install --python $PythonExe --no-index --no-deps `
                --find-links "$CoreReleases/core-v$version/index.html" `
                --reinstall-package myopari-core --refresh-package myopari-core "myopari-core==$version"
            return (Test-RustReady)
        } catch {
            Write-Warning 'No ready-made wheel could be installed; building from the source instead.'
            return $false
        }
    }

    function Install-CoreFromSource {
        try {
            Install-BuildTools
            Install-Rust
            Write-Host 'Building myopari-core (a few minutes)...'
            Invoke-Native uv pip install --python $PythonExe --reinstall-package myopari-core `
                --refresh-package myopari-core $CoreDir
            return $true
        } catch {
            Write-Warning $_.Exception.Message
            return $false
        }
    }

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
        if ($env:MYOPARI_SETUP_ONLY -eq '1') {
            Write-Host 'Setup finished (MYOPARI_SETUP_ONLY=1).'
            exit 0
        }
        Write-Host 'Launching napari with myopari... (keep this window open)'
        # Also available from the napari menu: Plugins -> myopari -> myopari.
        & $PythonExe -m napari -w myopari @NapariArgs
        exit $LASTEXITCODE
    }

    # -----------------------------------------------------------------------
    # 2. Already installed? Launch straight away
    # -----------------------------------------------------------------------
    if (-not $Reinstall -and (Test-Path $Marker) -and (Test-Path $PythonExe) -and
        (Test-Native $PythonExe -c 'import napari, myopari') -and (Test-RustReady)) {
        Start-Myopari
    }

    Install-VcRuntime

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
    # A cache of our own, deleted afterwards. Same disk as the environment, so the
    # files are hard-linked, not copied, and stay when the cache is removed.
    $CacheDir = Join-Path $ProjectDir '.uv-cache'
    $env:UV_CACHE_DIR = $CacheDir
    $env:UV_LINK_MODE = 'hardlink'   # a symlink would break with the cache deleted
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

    # -----------------------------------------------------------------------
    # 6. The Rust package: a ready-made wheel, else build it
    # -----------------------------------------------------------------------
    # [-1]: the function's result, not the output of the commands it ran
    $rust = @(Install-CoreWheel)[-1]
    if (-not $rust) { $rust = @(Install-CoreRelease)[-1] }
    if (-not $rust) { $rust = @(Install-CoreFromSource)[-1] -and (Test-RustReady) }
    if ($rust) {
        Write-Host '[OK] Rust kernels installed.'
        New-Item -ItemType File -Path $Marker -Force | Out-Null
    } else {
        Write-Warning 'The Rust package could not be installed. myopari starts with the slower Python code (same results); the next start tries again.'
    }
    Remove-InstallCache
    Write-Host 'Installation complete.'
    Start-Myopari
} catch {
    Write-Host ''
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Remove-InstallCache   # a failed or interrupted installation
}
