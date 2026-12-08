<#
.SYNOPSIS
    Starts all local HEITS AI Voice Assistant runtime services in the right order:
    1. PostgreSQL 18 (port 5432)
    2. Ollama LLM + Embedding Server (port 11434)
    3. FastAPI Backend + WebSocket Server (port 8000)
    4. React + Vite Frontend (port 5173)
#>

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PgCtl = "C:\Users\raiva\postgresql\pgsql\bin\pg_ctl.exe"
$PgData = "C:\Users\raiva\postgresql\data"
$OllamaExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"

Write-Host "=== Starting HEITS AI Local Stack ===" -ForegroundColor Cyan

# 1. PostgreSQL 18
if (Get-NetTCPConnection -LocalPort 5432 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "[OK] PostgreSQL already listening on :5432" -ForegroundColor Green
} elseif (Test-Path $PgCtl) {
    Write-Host "[..] Starting PostgreSQL 18 on :5432..." -ForegroundColor Yellow
    & $PgCtl -D $PgData -l (Join-Path $PgData "logfile") start | Out-Null
} else {
    Write-Host "[WARN] pg_ctl.exe not found at $PgCtl" -ForegroundColor Red
}

# 2. Ollama
if (Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "[OK] Ollama already listening on :11434" -ForegroundColor Green
} elseif (Test-Path $OllamaExe) {
    Write-Host "[..] Starting Ollama server on :11434..." -ForegroundColor Yellow
    Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 2
} else {
    Write-Host "[WARN] ollama.exe not found at $OllamaExe" -ForegroundColor Red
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
    Start-Process -FilePath "powershell.exe" -WorkingDirectory $ProjectRoot -ArgumentList "-NoExit", "-Command", "npm run dev"
}

Write-Host ""
Write-Host "Frontend URL : http://localhost:5173" -ForegroundColor Cyan
Write-Host "Backend API  : http://127.0.0.1:8000/docs" -ForegroundColor Cyan
