import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const BACKEND_DIR = path.join(PROJECT_ROOT, 'backend');

function checkTcp(host, port, timeoutMs = 1000) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host, port });
    let done = false;
    const finish = (ok) => {
      if (done) return;
      done = true;
      socket.destroy();
      resolve(ok);
    };
    socket.setTimeout(timeoutMs);
    socket.once('connect', () => finish(true));
    socket.once('timeout', () => finish(false));
    socket.once('error', () => finish(false));
  });
}

function checkHttpOk(url, timeoutMs = 1800) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 500);
    });
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
    req.on('error', () => resolve(false));
  });
}

async function waitForHttp(url, maxWaitMs = 15000) {
  const deadline = Date.now() + maxWaitMs;
  while (Date.now() < deadline) {
    if (await checkHttpOk(url, 1200)) return true;
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}

function ensurePostgres() {
  const pgCtl = 'C:\\Users\\raiva\\postgresql\\pgsql\\bin\\pg_ctl.exe';
  const pgData = 'C:\\Users\\raiva\\postgresql\\data';
  if (!fs.existsSync(pgCtl) || !fs.existsSync(pgData)) {
    console.warn('[pg] pg_ctl.exe not found; assuming PostgreSQL is managed externally.');
    return;
  }
  console.log('[pg] Starting PostgreSQL 18...');
  spawnSync(pgCtl, ['-D', pgData, '-l', path.join(pgData, 'logfile'), 'start'], {
    stdio: 'ignore',
    windowsHide: true,
  });
}

function resolveOllamaCommand() {
  const localAppData = process.env.LOCALAPPDATA || '';
  const candidate = localAppData
    ? path.join(localAppData, 'Programs', 'Ollama', 'ollama.exe')
    : '';
  if (candidate && fs.existsSync(candidate)) return candidate;
  return 'ollama';
}

async function ensureOllama() {
  if (await checkHttpOk('http://127.0.0.1:11434/api/tags', 1200)) {
    console.log('[ollama] Already running on http://127.0.0.1:11434');
    return;
  }
  const cmd = resolveOllamaCommand();
  console.log('[ollama] Starting local Ollama server...');
  const proc = spawn(cmd, ['serve'], {
    detached: true,
    stdio: 'ignore',
    windowsHide: true,
  });
  proc.unref();
  const ready = await waitForHttp('http://127.0.0.1:11434/api/tags', 6000);
  if (ready) {
    console.log('[ollama] Ready on http://127.0.0.1:11434');
  } else {
    console.warn('[ollama] Did not respond within 6s (AI replies will wait until Ollama is ready).');
  }
}

function killWindowsPid(pid) {
  if (!pid) return;
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], {
      stdio: 'ignore',
      windowsHide: true,
    });
  } else {
    try {
      process.kill(pid, 'SIGTERM');
    } catch {
      // Ignore
    }
  }
}

function clearHungPort8000IfNeeded() {
  if (process.platform !== 'win32') return;
  console.log('[backend] Clearing unresponsive listener on port 8000...');
  spawnSync(
    'powershell.exe',
    [
      '-NoProfile',
      '-Command',
      'Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }',
    ],
    { stdio: 'ignore', windowsHide: true }
  );
}

async function main() {
  const pgUp =
    (await checkTcp('127.0.0.1', 5432, 800)) ||
    (await checkTcp('::1', 5432, 800));
  if (pgUp) {
    console.log('[pg] Already listening on port 5432');
  } else {
    ensurePostgres();
  }

  await ensureOllama();

  let backendProc = null;
  if (await checkHttpOk('http://127.0.0.1:8000/', 1500)) {
    console.log('[backend] Already responding on http://127.0.0.1:8000');
  } else {
    if (await checkTcp('127.0.0.1', 8000, 400)) {
      clearHungPort8000IfNeeded();
      await new Promise((r) => setTimeout(r, 400));
    }
    console.log('[backend] Starting FastAPI on http://127.0.0.1:8000...');
    const pythonCmd = fs.existsSync(path.join(BACKEND_DIR, '.venv', 'Scripts', 'python.exe'))
      ? path.join(BACKEND_DIR, '.venv', 'Scripts', 'python.exe')
      : 'python';
    backendProc = spawn(
      pythonCmd,
      ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '8000'],
      {
        cwd: BACKEND_DIR,
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
      }
    );
    backendProc.stdout.on('data', (chunk) => {
      for (const line of String(chunk).split(/\r?\n/)) {
        if (line.trim()) console.log(`[backend] ${line}`);
      }
    });
    backendProc.stderr.on('data', (chunk) => {
      for (const line of String(chunk).split(/\r?\n/)) {
        if (line.trim()) console.error(`[backend] ${line}`);
      }
    });

    const healthy = await waitForHttp('http://127.0.0.1:8000/api/v1/health', 15000);
    if (healthy) {
      console.log('[backend] FastAPI + PostgreSQL ready on http://127.0.0.1:8000');
    } else {
      console.warn('[backend] FastAPI is taking longer than expected; frontend will auto-retry.');
    }
  }

  const viteBin = path.join(PROJECT_ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
  const viteProc = spawn(process.execPath, [viteBin], {
    cwd: PROJECT_ROOT,
    stdio: 'inherit',
  });

  const cleanup = () => {
    if (backendProc && !backendProc.killed) {
      killWindowsPid(backendProc.pid);
    }
    if (viteProc && !viteProc.killed) {
      killWindowsPid(viteProc.pid);
    }
  };

  process.on('SIGINT', () => {
    cleanup();
    process.exit(0);
  });
  process.on('SIGTERM', () => {
    cleanup();
    process.exit(0);
  });

  viteProc.on('exit', (code) => {
    cleanup();
    process.exit(code ?? 0);
  });
}

main().catch((err) => {
  console.error('[dev] Failed to launch local stack:', err);
  process.exit(1);
});
