<#
Checks the setup, installs anything missing, then starts the detection API and
the dashboard in this window. Press Ctrl+C or close the window to stop both.

  Right-click this file > Run with PowerShell, or from this folder:
    .\start.ps1               check, install, start, open the browser
    .\start.ps1 -CheckOnly    check and install only
    .\start.ps1 -NoBrowser    start without opening the browser
#>
param(
    [switch]$CheckOnly,
    [switch]$NoBrowser
)

# Keep this file ASCII and free of PowerShell 7 syntax: "Run with PowerShell"
# uses Windows PowerShell 5.1.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root = $PSScriptRoot
$Legacy = Join-Path $Root 'old\telemetry-guard'
$VenvDir = Join-Path $Legacy 'venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$ApiPort = 8000
$WebPort = 3000
$ApiUrl = "http://127.0.0.1:$ApiPort"
$WebUrl = "http://localhost:$WebPort"

function Write-Step($Text) { Write-Host "`n== $Text" -ForegroundColor Cyan }
function Write-Ok($Text) { Write-Host "   ok  $Text" -ForegroundColor Green }
function Write-Note($Text) { Write-Host "   --  $Text" -ForegroundColor Yellow }

function Wait-BeforeClose {
    # Keeps the window readable when the script was opened from Explorer.
    if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
        Read-Host "`nPress Enter to close" | Out-Null
    }
}

function Test-Node {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
        throw 'Node.js was not found. Install Node.js 20.9 or newer from https://nodejs.org and run this again.'
    }
    $version = & node -p 'process.versions.node'
    if ([version]$version -lt [version]'20.9.0') {
        throw "Node.js $version is too old. Install 20.9 or newer from https://nodejs.org."
    }
    Write-Ok "Node.js $version"
}

function Install-NodePackages {
    $next = Join-Path $Root 'node_modules\next\dist\bin\next'
    $installed = Join-Path $Root 'node_modules\.package-lock.json'
    $lock = Join-Path $Root 'package-lock.json'
    $current = (Test-Path $next) -and (Test-Path $installed) -and
        ((Get-Item $installed).LastWriteTime -ge (Get-Item $lock).LastWriteTime)
    if ($current) {
        Write-Ok 'Node packages installed'
        return
    }
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
        throw 'npm was not found. Reinstall Node.js with npm included.'
    }
    Write-Note 'Installing Node packages (npm install)...'
    & npm.cmd install
    if ($LASTEXITCODE -ne 0) { throw 'npm install failed. See the messages above.' }
    Write-Ok 'Node packages installed'
}

function New-PythonVenv {
    foreach ($candidate in @(@('py', '-3'), @('python'))) {
        $exe = $candidate[0]
        $pre = @($candidate | Select-Object -Skip 1)
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        & $exe @pre -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
        if ($LASTEXITCODE -ne 0) { continue }
        Write-Note "Creating the Python environment in $VenvDir ..."
        & $exe @pre -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
        return
    }
    throw 'Python 3.10 or newer was not found. Install it from https://www.python.org and run this again.'
}

function Test-Python {
    if (-not (Test-Path (Join-Path $Legacy 'src\serve.py'))) {
        throw "Detection code not found in $Legacy. That folder has to stay where it is."
    }
    if (-not (Test-Path $VenvPython)) { New-PythonVenv }

    & $VenvPython -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
    if ($LASTEXITCODE -ne 0) {
        throw "The Python environment is broken or too old. Delete the folder $VenvDir and run this again."
    }
    Write-Ok "$(& $VenvPython -B --version) (project environment)"
}

function Get-MissingModules {
    $code = "import importlib.util as u; print(' '.join(m for m in " +
        "('numpy','pandas','sklearn','matplotlib','joblib','fastapi','uvicorn','pydantic','torch') " +
        "if u.find_spec(m) is None))"
    $out = & $VenvPython -B -c $code
    if ($LASTEXITCODE -ne 0) { throw 'Could not check the Python packages.' }
    return "$out".Trim()
}

function Install-PythonPackages {
    $missing = Get-MissingModules
    if ($missing) {
        Write-Note "Missing: $missing"
        Write-Note 'Installing Python packages (this can take several minutes)...'
        & $VenvPython -m pip install -r (Join-Path $Legacy 'requirements.txt')
        if ($LASTEXITCODE -ne 0) { throw 'pip install failed. See the messages above.' }
        $missing = Get-MissingModules
        if ($missing) { throw "Python packages are still missing: $missing" }
    }
    Write-Ok 'Python packages installed'
}

function Test-Models {
    $files = 'meta.json', 'scaler.json', 'statistical_detector.joblib',
        'sequence_model.joblib', 'fusion_classifier.joblib'
    # The same folder the API loads: api\model unless TG_ARTIFACTS_DIR says otherwise.
    $models = if ($env:TG_ARTIFACTS_DIR) { $env:TG_ARTIFACTS_DIR } else { Join-Path $Root 'api\model' }
    $missing = @($files | Where-Object { -not (Test-Path (Join-Path $models $_)) })
    if ($missing.Count -gt 0) {
        throw ("Trained model files are missing from $models`: $($missing -join ', ').`n" +
            "Restore that folder, or use the detector's own model by setting`n" +
            "`$env:TG_ARTIFACTS_DIR = `"$(Join-Path $Legacy 'artifacts')`"")
    }
    Write-Ok "Trained models present in $models"
}

function Get-PortOwner($Port) {
    $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $listener) { return $null }
    $process = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
    return "$($process.ProcessName) (PID $($listener.OwningProcess))"
}

function Get-ApiHealth {
    try { return Invoke-RestMethod "$ApiUrl/health" -TimeoutSec 5 } catch { return $null }
}

function Test-OurApi {
    try {
        $spec = Invoke-RestMethod "$ApiUrl/openapi.json" -TimeoutSec 10
        return $null -ne $spec.paths.'/sim/request'
    } catch { return $false }
}

function Test-OurDashboard($TimeoutSec) {
    try {
        $page = Invoke-WebRequest $WebUrl -UseBasicParsing -TimeoutSec $TimeoutSec
        return $page.Content -match 'telemetry-guard'
    } catch { return $false }
}

function Wait-Until($Name, $Process, $Seconds, [scriptblock]$Ready) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { throw "The $Name stopped while starting. See the messages above." }
        if (& $Ready) { return }
        Start-Sleep -Seconds 1
    }
    throw "The $Name did not become ready within $Seconds seconds."
}

$started = @()
$failed = $false
$savedKey = $env:TG_API_KEY
Push-Location $Root
try {
    Write-Host 'telemetry-guard' -ForegroundColor White

    Write-Step 'Checking setup'
    Test-Node
    Install-NodePackages
    Test-Python
    Install-PythonPackages
    Test-Models
    if ($env:TG_API_KEY) {
        Write-Note 'TG_API_KEY is set. The dashboard sends no key, so it is cleared for this run.'
        Remove-Item Env:\TG_API_KEY
    }

    if ($CheckOnly) {
        Write-Host "`nSetup is complete." -ForegroundColor Green
    }
    else {
        Write-Step "Starting the detection API on port $ApiPort"
        $owner = Get-PortOwner $ApiPort
        if ($owner) {
            if (-not (Test-OurApi)) {
                throw "Port $ApiPort is used by another program: $owner. Close it and run this again."
            }
            Write-Note "Already running: $owner. Using it."
        }
        else {
            $api = Start-Process -FilePath $VenvPython -NoNewWindow -PassThru -WorkingDirectory $Root `
                -ArgumentList '-m', 'uvicorn', 'api.main:app', '--port', "$ApiPort"
            $started += $api
            Wait-Until 'API' $api 120 { $null -ne (Get-ApiHealth) }
        }
        $health = Get-ApiHealth
        if (-not $health -or -not $health.model_loaded) {
            throw "The API is up but the models did not load. $($health.detail)"
        }
        Write-Ok "API ready at $ApiUrl (model $($health.model_version))"

        Write-Step "Starting the dashboard on port $WebPort"
        $owner = Get-PortOwner $WebPort
        if ($owner) {
            if (-not (Test-OurDashboard 60)) {
                throw "Port $WebPort is used by another program: $owner. Close it and run this again."
            }
            Write-Note "Already running: $owner. Using it."
        }
        else {
            # node is started directly: npm would ask "Terminate batch job?" on Ctrl+C.
            $web = Start-Process -FilePath (Get-Command node).Source -NoNewWindow -PassThru -WorkingDirectory $Root `
                -ArgumentList 'node_modules\next\dist\bin\next', 'dev', '-p', "$WebPort"
            $started += $web
            Wait-Until 'dashboard' $web 180 { Test-OurDashboard 120 }
        }
        Write-Ok "Dashboard ready at $WebUrl"

        if (-not $NoBrowser) { Start-Process $WebUrl }

        if ($started.Count -gt 0) {
            Write-Host "`nRunning. Open $WebUrl. Press Ctrl+C or close this window to stop." -ForegroundColor Green
            while (-not ($started | Where-Object { $_.HasExited })) { Start-Sleep -Seconds 1 }
            throw 'A server stopped. See the messages above.'
        }
        Write-Host "`nBoth servers were already running, so there is nothing to start." -ForegroundColor Green
    }
}
catch {
    $failed = $true
    Write-Host "`nERROR: $($_.Exception.Message)" -ForegroundColor Red
}
finally {
    foreach ($process in $started) {
        if (-not $process.HasExited) {
            # /T also stops the worker processes the server started.
            & taskkill.exe /PID $process.Id /T /F | Out-Null
        }
    }
    # Run from an open terminal, the change above would otherwise outlive the script.
    if ($savedKey) { $env:TG_API_KEY = $savedKey }
    Pop-Location
}

Wait-BeforeClose
if ($failed) { exit 1 }
