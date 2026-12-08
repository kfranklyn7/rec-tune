# Launch Rec-Tune locally (Warm Python Feature Sidecar + Go Vector Backend serving React UI)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path "$Root\frontend\dist\index.html")) {
    Write-Host "Building React frontend..." -ForegroundColor Cyan
    Push-Location "$Root\frontend"
    npm run build
    Pop-Location
}

if (-not (Test-Path "$Root\backend\server.exe")) {
    Write-Host "Compiling Go backend..." -ForegroundColor Cyan
    Push-Location "$Root\backend"
    go build -o server.exe ./cmd/server
    Pop-Location
}

$sidecar = $null
$sidecarRunning = $false
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8001/health" -TimeoutSec 2 -ErrorAction Stop
    if ($resp.status -eq "ok") { $sidecarRunning = $true }
} catch {}

if ($sidecarRunning) {
    Write-Host "Warm Python Audio Feature Sidecar already running on http://127.0.0.1:8001" -ForegroundColor Green
} else {
    Write-Host "Starting Warm Python Audio Feature Sidecar on http://127.0.0.1:8001 ..." -ForegroundColor Green
    $sidecar = Start-Process -FilePath "$Root\.venv\Scripts\python.exe" -ArgumentList "-m", "pipeline.sidecar" -WorkingDirectory $Root -PassThru -NoNewWindow
    Start-Sleep -Seconds 2
}

try {
    Write-Host "Starting Go Vector Search & Web Server on http://localhost:8090 ..." -ForegroundColor Green
    & "$Root\backend\server.exe"
} finally {
    if ($sidecar -and -not $sidecar.HasExited) {
        Stop-Process -Id $sidecar.Id -Force
    }
}
