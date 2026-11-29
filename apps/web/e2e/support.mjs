import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:net';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

export const root = fileURLToPath(new URL('../../../', import.meta.url));

export function controllerPython() {
  return execFileSync('uv', ['run', '--locked', 'python', '-c', 'import sys; print(sys.executable)'], {
    cwd: root, encoding: 'utf8',
  }).trim();
}

export async function freePort() {
  const server = createServer();
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const { port } = server.address();
  const closed = once(server, 'close');
  server.close();
  await closed;
  return port;
}

export async function stop(worker) {
  if (!worker || worker.exitCode !== null || worker.signalCode !== null) return;
  const exited = once(worker, 'exit');
  worker.kill();
  await exited;
}

export async function controller(python, data, port, origin) {
  const worker = spawn(python, [
    '-m', 'uvicorn', 'modelforge.api:local_app', '--factory', '--host', '127.0.0.1',
    '--port', String(port), '--log-level', 'warning',
  ], {
    cwd: root,
    env: { ...process.env, MODELFORGE_DATA_DIR: data, MODELFORGE_WEB_DIST: join(root, 'apps/web/dist') },
    stdio: ['ignore', 'ignore', 'pipe'],
  });
  let stderr = '';
  worker.stderr.on('data', chunk => { stderr += chunk; });
  const deadline = Date.now() + 10000;
  while (worker.exitCode === null && Date.now() < deadline) {
    const response = await fetch(`${origin}/api/health`, { signal: AbortSignal.timeout(500) }).catch(() => null);
    if (response?.ok) return worker;
    await delay(75);
  }
  await stop(worker);
  throw new Error(`Controller failed to start\n${stderr}`);
}
