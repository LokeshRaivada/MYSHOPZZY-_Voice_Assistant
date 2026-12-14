<#
.SYNOPSIS
    Starts the HEITS AI Voice Assistant runtime services:
    1. PostgreSQL 18 (port 5432)
    2. Qdrant check (port 6333 if Docker Qdrant is running, or local disk Qdrant storage)
    3. FastAPI Backend + WebSocket Server (port 8000)
    4. React + Vite Frontend (port 5173)
#>

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PgCtl = "C:\Users\raiva\postgresql\pgsql\bin\pg_ctl.exe"
$PgData = "C:\Users\raiva\postgresql\data"

Write-Host "=== Starting HEITS AI Stack ===" -ForegroundColor Cyan

# 1. PostgreSQL 18
if (Get-NetTCPConnection -LocalPort 5432 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "[OK] PostgreSQL already listening on :5432" -ForegroundColor Green
} elseif (Test-Path $PgCtl) {
    Write-Host "[..] Starting PostgreSQL 18 on :5432..." -ForegroundColor Yellow
    & $PgCtl -D $PgData -l (Join-Path $PgData "logfile") start | Out-Null
} else {
    Write-Host "[WARN] pg_ctl.exe not found at $PgCtl" -ForegroundColor Red
}

# 2. Qdrant check (optional Docker container or local disk storage)
if (Get-NetTCPConnection -LocalPort 6333 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "[OK] Qdrant server listening on :6333" -ForegroundColor Green
} else {
    Write-Host "[INFO] Qdrant HTTP :6333 not detected; backend uses persistent QDRANT_LOCAL_PATH." -ForegroundColor Gray
}

# 3. FastAPI Backend
$backendAlive = $false
try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
    if ($resp.StatusCode -eq 200) { $backendAlive = $true }
} catch {
    $backendAlive = $false
}

if ($backendAlive) {
    Write-Host "[OK] FastAPI backend responding on :8000" -ForegroundColor Green
} else {
    $stale = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    if ($stale) {
        Write-Host "[WARN] Clearing unresponsive listener on :8000..." -ForegroundColor Yellow
        $stale | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 1
    }
    Write-Host "[..] Launching FastAPI (uvicorn) on :8000..." -ForegroundColor Yellow
    Start-Process -FilePath "powershell.exe" -WorkingDirectory (Join-Path $ProjectRoot "backend") -ArgumentList "-NoExit", "-Command", "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
}

# 4. React + Vite Frontend
if (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "[OK] Vite frontend already listening on :5173" -ForegroundColor Green
} else {
    Write-Host "[..] Launching React + Vite frontend on :5173..." -ForegroundColor Yellow
    Start-Process -FilePath "powershell.exe" -WorkingDirectory $ProjectRoot -ArgumentList "-NoExit", "-Command", "npm run dev:vite"
}

Write-Host ""
Write-Host "Frontend URL : http://localhost:5173" -ForegroundColor Cyan
Write-Host "Backend API  : http://127.0.0.1:8000/docs" -ForegroundColor Cyan
