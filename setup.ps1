<#
.SYNOPSIS
    Checks, fixes, and installs everything needed for GaussianSplat Local on Windows.
.DESCRIPTION
    Verifies Python 3.10 (64-bit), .venv, NVIDIA GPU driver, PyTorch 2.4.1+cu124,
    prebuilt gsplat Windows wheel (pt24cu124), requirements.txt packages, and
    upstream trainer + offline gsplat.js viewer files.
.PARAMETER CheckOnly
    Inspect and report status without modifying or installing anything.
.PARAMETER ForceRecreateVenv
    Delete and recreate .venv from scratch using Python 3.10.
.PARAMETER SkipUpstream
    Skip running scripts/fetch_upstream.py.
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$ForceRecreateVenv,
    [switch]$SkipUpstream
)

$ErrorActionPreference = "Stop"
$RootDir = $PSScriptRoot
Set-Location $RootDir

function Write-Header($Text) {
    Write-Host ""
    Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Write-Ok($Text) {
    Write-Host "[OK]   $Text" -ForegroundColor Green
}

function Write-Warn($Text) {
    Write-Host "[WARN] $Text" -ForegroundColor Yellow
}

function Write-Fix($Text) {
    Write-Host "[FIX]  $Text" -ForegroundColor Magenta
}

function Write-Err($Text) {
    Write-Host "[FAIL] $Text" -ForegroundColor Red
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [string[]]$Arguments = @()
    )
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit code $LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}

function Invoke-PythonJson {
    param(
        [Parameter(Mandatory = $true)][string]$PythonExe,
        [Parameter(Mandatory = $true)][string]$Code
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = $Code | & $PythonExe - 2>$null
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    if ($exitCode -ne 0 -or -not $out) { return $null }
    $jsonLine = ($out | Select-Object -Last 1).Trim()
    if (-not $jsonLine) { return $null }
    return ($jsonLine | ConvertFrom-Json)
}

function Get-PythonInfo {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs = @()
    )
    try {
        $probe = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{64 if sys.maxsize > 2**32 else 32}|{sys.executable}')"
        $out = & $Exe @PrefixArgs -c $probe 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        $line = ($out | Select-Object -Last 1).Trim()
        $parts = $line.Split("|")
        if ($parts.Count -lt 3) { return $null }
        return [PSCustomObject]@{
            Version = $parts[0]
            Bits    = [int]$parts[1]
            Path    = $parts[2]
        }
    } catch {
        return $null
    }
}

function Find-Python310 {
    # 1. Try py launcher
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $info = Get-PythonInfo -Exe "py" -PrefixArgs @("-3.10")
        if ($info -and $info.Version.StartsWith("3.10.") -and $info.Bits -eq 64) {
            return $info
        }
    }

    # 2. Try standard Windows install locations
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        "C:\Python310\python.exe",
        (Join-Path $env:ProgramFiles "Python310\python.exe")
    )
    foreach ($cand in $candidates) {
        if ($cand -and (Test-Path $cand)) {
            $info = Get-PythonInfo -Exe $cand
            if ($info -and $info.Version.StartsWith("3.10.") -and $info.Bits -eq 64) {
                return $info
            }
        }
    }

    # 3. Try default python on PATH
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $info = Get-PythonInfo -Exe "python"
        if ($info -and $info.Version.StartsWith("3.10.") -and $info.Bits -eq 64) {
            return $info
        }
    }

    return $null
}

$issues = New-Object System.Collections.Generic.List[string]

Write-Host "GaussianSplat Local - Windows Setup & Environment Check" -ForegroundColor White
Write-Host "Workspace: $RootDir" -ForegroundColor DarkGray
if ($CheckOnly) {
    Write-Host "Mode: CheckOnly (no changes will be made)" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# 1. System tools: NVIDIA GPU & Git
# ---------------------------------------------------------------------------
Write-Header "1. System Prerequisites"

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpuLine = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($gpuLine) {
        Write-Ok "NVIDIA GPU detected: $($gpuLine.Trim())"
    } else {
        Write-Warn "nvidia-smi found, but no NVIDIA GPU responded. You can still test with .\start.bat --mock-gpu."
    }
} else {
    Write-Warn "nvidia-smi not found. Install an NVIDIA CUDA 12.x driver for GPU training (or use .\start.bat --mock-gpu)."
}

$hasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
if ($hasGit) {
    $gitVer = (& git --version 2>$null)
    Write-Ok "Git found: $gitVer"
} else {
    Write-Warn "Git not found on PATH (needed by scripts/fetch_upstream.py)."
    $issues.Add("Git not installed")
    if (-not $CheckOnly) {
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Fix "Installing Git via winget..."
            Invoke-Checked -Exe "winget" -Arguments @("install", "-e", "--id", "Git.Git", "--accept-source-agreements", "--accept-package-agreements")
            $gitBin = Join-Path $env:ProgramFiles "Git\cmd"
            if (Test-Path $gitBin) {
                $env:PATH = "$gitBin;$env:PATH"
                $hasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
            }
        } else {
            Write-Err "winget not available. Please install Git from https://git-scm.com/download/win"
        }
    }
}

# ---------------------------------------------------------------------------
# 2. Python 3.10 (64-bit)
# ---------------------------------------------------------------------------
Write-Header "2. Python 3.10 (64-bit)"

$py310 = Find-Python310
if ($py310) {
    Write-Ok "Python $($py310.Version) ($($py310.Bits)-bit) found at $($py310.Path)"
} else {
    Write-Warn "Python 3.10 (64-bit) not found (required for prebuilt gsplat cp310 Windows wheels)."
    $issues.Add("Python 3.10 (64-bit) missing")
    if (-not $CheckOnly) {
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Fix "Installing Python 3.10 via winget..."
            Invoke-Checked -Exe "winget" -Arguments @("install", "-e", "--id", "Python.Python.3.10", "--accept-source-agreements", "--accept-package-agreements")
            $py310 = Find-Python310
            if (-not $py310) {
                Write-Err "Python 3.10 was installed, but could not be located yet. Open a new PowerShell window and re-run .\setup.ps1."
                exit 1
            }
            Write-Ok "Python $($py310.Version) ($($py310.Bits)-bit) ready at $($py310.Path)"
        } else {
            Write-Err "winget not available. Install Python 3.10 (64-bit) from https://www.python.org/downloads/release/python-31011/ and re-run .\setup.ps1."
            exit 1
        }
    }
}

# ---------------------------------------------------------------------------
# 3. Virtual Environment (.venv)
# ---------------------------------------------------------------------------
Write-Header "3. Virtual Environment (.venv)"

$venvDir = Join-Path $RootDir ".venv"
$venvPy = Join-Path $venvDir "Scripts\python.exe"
$venvValid = $false

if (-not $ForceRecreateVenv -and (Test-Path $venvPy)) {
    $venvInfo = Get-PythonInfo -Exe $venvPy
    if ($venvInfo -and $venvInfo.Version.StartsWith("3.10.") -and $venvInfo.Bits -eq 64) {
        Write-Ok ".venv is using Python $($venvInfo.Version) ($($venvInfo.Bits)-bit)"
        $venvValid = $true
    } elseif ($venvInfo) {
        Write-Warn ".venv is using Python $($venvInfo.Version) ($($venvInfo.Bits)-bit), but Python 3.10 (64-bit) is required."
        $issues.Add(".venv has wrong Python version ($($venvInfo.Version))")
    } else {
        Write-Warn ".venv exists but python.exe could not be executed."
        $issues.Add(".venv is broken")
    }
} elseif ($ForceRecreateVenv) {
    Write-Warn "-ForceRecreateVenv specified; .venv will be rebuilt."
    $issues.Add(".venv rebuild requested")
} else {
    Write-Warn ".venv does not exist yet."
    $issues.Add(".venv missing")
}

if (-not $venvValid) {
    if ($CheckOnly) {
        Write-Warn "Skipping .venv creation (-CheckOnly)."
    } else {
        if (-not $py310) {
            Write-Err "Cannot create .venv without Python 3.10."
            exit 1
        }
        if (Test-Path $venvDir) {
            Write-Fix "Removing existing .venv..."
            Remove-Item -Recurse -Force $venvDir
        }
        Write-Fix "Creating .venv with $($py310.Path)..."
        Invoke-Checked -Exe $py310.Path -Arguments @("-m", "venv", $venvDir)
        $venvInfo = Get-PythonInfo -Exe $venvPy
        Write-Ok "Created .venv with Python $($venvInfo.Version) ($($venvInfo.Bits)-bit)"
        $venvValid = $true
    }
}

if (-not (Test-Path $venvPy)) {
    Write-Header "Summary"
    Write-Err "Setup incomplete (CheckOnly mode). Run .\setup.ps1 to fix automatically."
    exit 1
}

# ---------------------------------------------------------------------------
# 4. PyTorch 2.4.1 + CUDA 12.4
# ---------------------------------------------------------------------------
Write-Header "4. PyTorch (2.4.1+cu124) & Torchvision (0.19.1)"

$torchCheckCode = @'
import json
res = {"installed": False, "torch": "", "cuda": "", "cuda_available": False, "torchvision": ""}
try:
    import torch
    res["installed"] = True
    res["torch"] = getattr(torch, "__version__", "")
    res["cuda"] = getattr(torch.version, "cuda", None) or ""
    res["cuda_available"] = bool(torch.cuda.is_available())
except Exception:
    pass
try:
    import torchvision
    res["torchvision"] = getattr(torchvision, "__version__", "")
except Exception:
    pass
print(json.dumps(res))
'@

$torchState = Invoke-PythonJson -PythonExe $venvPy -Code $torchCheckCode
$torchOk = (
    $torchState -and
    $torchState.installed -and
    $torchState.torch.StartsWith("2.4.1") -and
    $torchState.cuda -eq "12.4" -and
    $torchState.torchvision.StartsWith("0.19.1")
)

if ($torchOk) {
    Write-Ok "torch==$($torchState.torch) (CUDA $($torchState.cuda), available=$($torchState.cuda_available)), torchvision==$($torchState.torchvision)"
} else {
    $desc = if ($torchState -and $torchState.installed) {
        "torch=$($torchState.torch), cuda=$($torchState.cuda), torchvision=$($torchState.torchvision)"
    } else {
        "not installed"
    }
    Write-Warn "PyTorch mismatch ($desc). Expected torch==2.4.1+cu124 & torchvision==0.19.1."
    $issues.Add("PyTorch 2.4.1+cu124 missing or mismatched")
    if (-not $CheckOnly) {
        Write-Fix "Installing torch==2.4.1 torchvision==0.19.1 (cu124)..."
        Invoke-Checked -Exe $venvPy -Arguments @(
            "-m", "pip", "install",
            "torch==2.4.1", "torchvision==0.19.1",
            "--index-url", "https://download.pytorch.org/whl/cu124"
        )
        Write-Ok "Installed PyTorch 2.4.1+cu124 and torchvision 0.19.1"
    }
}

# ---------------------------------------------------------------------------
# 5. gsplat & Helper Packages
# ---------------------------------------------------------------------------
Write-Header "5. gsplat (Prebuilt pt24cu124 Wheel)"

$gsplatCheckCode = @'
import importlib.util, json
mods = ["ninja", "numpy", "jaxtyping", "rich", "gsplat"]
out = {m: (importlib.util.find_spec(m) is not None) for m in mods}
if out["numpy"]:
    import numpy as np
    out["numpy_version"] = np.__version__
else:
    out["numpy_version"] = ""
print(json.dumps(out))
'@

$gsplatState = Invoke-PythonJson -PythonExe $venvPy -Code $gsplatCheckCode
$missingHelpers = @()
foreach ($m in @("ninja", "numpy", "jaxtyping", "rich")) {
    if (-not $gsplatState.$m) { $missingHelpers += $m }
}
$numpyMajorOk = $gsplatState.numpy -and (-not $gsplatState.numpy_version.StartsWith("2."))

if ($missingHelpers.Count -eq 0 -and $numpyMajorOk) {
    Write-Ok "gsplat helpers installed (ninja, numpy $($gsplatState.numpy_version), jaxtyping, rich)"
} else {
    Write-Warn "Missing/incompatible gsplat helpers (missing: $($missingHelpers -join ', '); numpy=$($gsplatState.numpy_version))."
    $issues.Add("gsplat helper packages missing")
    if (-not $CheckOnly) {
        Write-Fix "Installing ninja, numpy<2, jaxtyping, rich..."
        Invoke-Checked -Exe $venvPy -Arguments @(
            "-m", "pip", "install",
            "ninja", "numpy>=1.26.0,<2.0", "jaxtyping", "rich"
        )
        Write-Ok "Installed gsplat helper packages"
    }
}

if ($gsplatState.gsplat) {
    Write-Ok "gsplat is installed"
} else {
    Write-Warn "gsplat is not installed."
    $issues.Add("gsplat missing")
    if (-not $CheckOnly) {
        Write-Fix "Installing prebuilt gsplat wheel from https://docs.gsplat.studio/whl/pt24cu124..."
        Invoke-Checked -Exe $venvPy -Arguments @(
            "-m", "pip", "install",
            "gsplat",
            "--index-url", "https://docs.gsplat.studio/whl/pt24cu124"
        )
        Write-Ok "Installed gsplat"
    }
}

# ---------------------------------------------------------------------------
# 6. App & Pipeline Dependencies (requirements.txt)
# ---------------------------------------------------------------------------
Write-Header "6. App & Pipeline Dependencies (requirements.txt)"

$reqCheckCode = @'
import importlib.util, json
mods = [
    "fastapi", "uvicorn", "multipart", "aiofiles", "pydantic",
    "cv2", "pycolmap", "plyfile", "PIL", "tyro",
    "imageio", "tensorboard", "scipy", "tqdm"
]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
print(json.dumps(missing))
'@

$reqResult = Invoke-PythonJson -PythonExe $venvPy -Code $reqCheckCode
$missingReqs = if ($null -eq $reqResult) { @() } else { @($reqResult) }
if ($missingReqs.Count -eq 0) {
    Write-Ok "All requirements.txt packages are installed"
} else {
    Write-Warn "Missing packages: $($missingReqs -join ', ')"
    $issues.Add("requirements.txt packages missing: $($missingReqs -join ', ')")
    if (-not $CheckOnly) {
        Write-Fix "Installing requirements.txt..."
        Invoke-Checked -Exe $venvPy -Arguments @("-m", "pip", "install", "-r", (Join-Path $RootDir "requirements.txt"))
        Write-Ok "Installed requirements.txt packages"
    }
}

# ---------------------------------------------------------------------------
# 7. Upstream Trainer & Offline Viewer (scripts/fetch_upstream.py)
# ---------------------------------------------------------------------------
Write-Header "7. Upstream Trainer & Offline gsplat.js Viewer"

$trainerScript = Join-Path $RootDir "vendor\gsplat_trainer\simple_trainer.py"
$colmapAdapter = Join-Path $RootDir "vendor\gsplat_trainer\datasets\colmap_reader.py"
$viewerBundle  = Join-Path $RootDir "web\vendor\gsplat.min.js"

$hasTrainer = (Test-Path $trainerScript) -and (Test-Path $colmapAdapter)
$hasViewer  = (Test-Path $viewerBundle) -and ((Get-Item $viewerBundle).Length -gt 1024)

if ($hasTrainer) {
    Write-Ok "Upstream gsplat trainer present (vendor/gsplat_trainer/simple_trainer.py)"
} else {
    Write-Warn "Upstream gsplat trainer missing."
    $issues.Add("Upstream trainer missing")
}

if ($hasViewer) {
    $kb = [math]::Round((Get-Item $viewerBundle).Length / 1KB, 1)
    Write-Ok "Offline gsplat.js viewer present (web/vendor/gsplat.min.js, ${kb} KB)"
} else {
    Write-Warn "Offline gsplat.js viewer bundle missing (web/vendor/gsplat.min.js)."
    $issues.Add("Offline viewer bundle missing")
}

if ((-not $hasTrainer -or -not $hasViewer) -and -not $SkipUpstream) {
    if ($CheckOnly) {
        Write-Warn "Skipping scripts/fetch_upstream.py (-CheckOnly)."
    } else {
        $fetchArgs = @((Join-Path $RootDir "scripts\fetch_upstream.py"))
        if ($hasTrainer -and -not $hasViewer) {
            $fetchArgs += "--skip-trainer"
        } elseif (-not $hasTrainer -and $hasViewer) {
            $fetchArgs += "--skip-viewer"
        }
        Write-Fix "Running python $($fetchArgs -join ' ')..."
        Invoke-Checked -Exe $venvPy -Arguments $fetchArgs
        Write-Ok "Upstream assets ready"
    }
}

# ---------------------------------------------------------------------------
# 8. Final Readiness Probe (app.api.system.probe_system)
# ---------------------------------------------------------------------------
Write-Header "8. Final Readiness Check"

$finalProbeCode = @'
import json
from app.api.system import probe_system
info = probe_system(mock_gpu=False)
print(json.dumps(info.model_dump()))
'@

try {
    $sysInfo = Invoke-PythonJson -PythonExe $venvPy -Code $finalProbeCode
    if ($sysInfo) {
        Write-Host "  Python:   $($sysInfo.python_version)"
        Write-Host "  GPU:      $($sysInfo.gpu_name) ($($sysInfo.vram_total_mb) MB VRAM)"
        Write-Host "  PyTorch:  $($sysInfo.packages.torch_version) (CUDA $($sysInfo.packages.cuda_version), available=$($sysInfo.packages.cuda_available))"
        Write-Host "  Packages: gsplat=$($sysInfo.packages.gsplat), pycolmap=$($sysInfo.packages.pycolmap), opencv=$($sysInfo.packages.opencv), plyfile=$($sysInfo.packages.plyfile)"
        Write-Host "  Assets:   trainer=$($sysInfo.packages.trainer_present), viewer=$($sysInfo.packages.viewer_present)"

        foreach ($w in $sysInfo.warnings) {
            Write-Warn $w
        }

        if ($sysInfo.ready -and $sysInfo.packages.viewer_present) {
            Write-Host ""
            Write-Ok "Everything is installed and ready! Launch the app with: .\start.bat"
            exit 0
        } elseif ($sysInfo.ready) {
            Write-Host ""
            Write-Ok "Core GPU pipeline is ready (viewer fallback active). Launch with: .\start.bat"
            exit 0
        } else {
            Write-Host ""
            Write-Warn "Environment is not fully ready yet. See warnings above."
            if ($CheckOnly) {
                Write-Host "Run .\setup.ps1 (without -CheckOnly) to fix automatically." -ForegroundColor Cyan
            }
            exit 1
        }
    }
} catch {
    Write-Warn "Could not run final app probe: $_"
}

if ($CheckOnly -and $issues.Count -gt 0) {
    Write-Warn "Detected $($issues.Count) issue(s). Run .\setup.ps1 to fix."
    exit 1
}
