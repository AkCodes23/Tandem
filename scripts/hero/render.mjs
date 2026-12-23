import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const [out = 'hero.png', query = '?w=1600&h=900&spp=800', limit = '900'] = process.argv.slice(2);
const page = new URL('hero.html', import.meta.url).href;
const browser = process.env.BROWSER_EXE ?? 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const profile = mkdtempSync(join(tmpdir(), 'tandem-hero-'));
const port = 9333 + Math.floor(Math.random() * 400);
const edge = spawn(browser, ['--headless=new', '--no-first-run', `--use-angle=${process.env.ANGLE ?? 'd3d11'}`, '--ignore-gpu-blocklist', '--enable-gpu', '--hide-scrollbars', `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`, 'about:blank'], { stdio: 'ignore' });
const pause = ms => new Promise(r => setTimeout(r, ms));
try {
  let target;
  for (let i = 0; i < 60 && !target; i++) { await pause(250); target = await fetch(`http://127.0.0.1:${port}/json`).then(r => r.json()).then(t => t.find(x => x.type === 'page')).catch(() => undefined); }
  const ws = new WebSocket(target.webSocketDebuggerUrl); await new Promise(r => { ws.onopen = r; });
  let id = 0, broken = false; const waiting = new Map();
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) { waiting.get(d.id)(d.result); waiting.delete(d.id); } else if (d.method === 'Runtime.exceptionThrown') { broken = true; console.log('page error', JSON.stringify(d.params.exceptionDetails.exception?.description ?? d.params).slice(0, 900)); } };
  const send = (method, params = {}) => new Promise(r => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const run = async e => (await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true })).result?.value;
  await send('Runtime.enable'); await send('Page.enable');
  await send('Page.navigate', { url: page + query });
  const start = Date.now(); let state;
  while (Date.now() - start < Number(limit) * 1000) { await pause(500); state = await run('window.state'); if (state?.done || state?.error || broken) break; }
  console.log(JSON.stringify(state), ((Date.now() - start) / 1000).toFixed(1) + ' s');
  const url = await run('window.picture ? window.picture() : ""');
  if (url) { writeFileSync(out, Buffer.from(url.split(',')[1], 'base64')); console.log('saved', out); }
  await send('Browser.close');
} finally { await pause(300); edge.kill(); }
