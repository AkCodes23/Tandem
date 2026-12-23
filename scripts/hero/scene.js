const W = 28, D = 25, X0 = -14, Z0 = -8, PX = 146;
const BLUE = '#2f8cff', ORANGE = '#ff7a2a';
let seed = 7;
const rnd = (a = 1, b) => { seed = (seed * 1664525 + 1013904223) >>> 0; const u = seed / 4294967296; return b === undefined ? u * a : a + u * (b - a); };
const pick = a => a[Math.floor(rnd(a.length))];
function sheet() { const c = document.createElement('canvas'); c.width = W * PX; c.height = D * PX; const g = c.getContext('2d'); g.setTransform(PX, 0, 0, -PX, -X0 * PX, (Z0 + D) * PX); return [c, g]; }
const [boardC, board] = sheet(), [metalC, metal] = sheet(), [glowC, glow] = sheet(), [lidC, lid] = sheet(), [etchC, etch] = sheet();
const boxes = [];
const hex = h => [1, 3, 5].map(i => Math.pow(parseInt(h.slice(i, i + 2), 16) / 255, 2.2));
function box(x, z, w, d, y0, y1, color, { rough = .5, metal = 0, bevel = .02, kind = 0, coat = 1 } = {}) { boxes.push({ lo: [x - w / 2, y0, z - d / 2], hi: [x + w / 2, y1, z + d / 2], color: hex(color), rough, metal, bevel, kind, coat }); }
function line(g, points, width, style) { g.strokeStyle = style; g.lineWidth = width; g.lineJoin = 'round'; g.lineCap = 'round'; g.beginPath(); points.forEach(([x, z], i) => i ? g.lineTo(x, z) : g.moveTo(x, z)); g.stroke(); }
function words(g, text, x, z, size, style, weight = 600, align = 'center', family = 'Segoe UI') { g.save(); g.translate(x, z); g.scale(size / 100, -size / 100); g.font = `${weight} 100px "${family}"`; g.textAlign = align; g.textBaseline = 'middle'; g.fillStyle = style; g.fillText(text, 0, 0); g.restore(); }
function via(x, z, r = .055) { board.fillStyle = '#c79a4a'; metal.fillStyle = '#fff'; for (const g of [board, metal]) { g.beginPath(); g.arc(x, z, r, 0, 7); g.fill(); } board.fillStyle = '#07090b'; metal.fillStyle = '#000'; for (const g of [board, metal]) { g.beginPath(); g.arc(x, z, r * .5, 0, 7); g.fill(); } }
function bus(x, z, dir, n, len, gap = .085) {
  const color = pick(['#17242c', '#1a2a33', '#15212a']);
  const bend = rnd(.25, .7) * len, side = rnd() < .5 ? 1 : -1, slant = rnd(.6, 2.2);
  for (let i = 0; i < n; i++) {
    const o = (i - n / 2) * gap, k = o * side * .41;
    const p = [[0, o], [bend - k, o], [bend - k + slant, o + side * slant], [len, o + side * slant]].map(([u, v]) => dir ? [x + v, z + u] : [x + u, z + v]);
    line(board, p, .036, color); if (rnd() < .8) via(...p[3], .045); if (rnd() < .4) via(...p[0], .045);
  }
}
board.fillStyle = '#0a1116'; board.fillRect(X0, Z0, W, D); metal.fillStyle = '#000'; metal.fillRect(X0, Z0, W, D); glow.fillStyle = '#000'; glow.fillRect(X0, Z0, W, D);
lid.fillStyle = '#000'; lid.clearRect(X0, Z0, W, D); etch.fillStyle = '#000'; etch.fillRect(X0, Z0, W, D);
for (let i = 0; i < 150; i++) bus(rnd(X0, X0 + W), rnd(Z0, Z0 + D), rnd() < .5, Math.floor(rnd(3, 14)), rnd(2, 6));
for (let i = 0; i < 900; i++) via(rnd(X0, X0 + W), rnd(Z0, Z0 + D), rnd(.03, .055));

const GPU = [-5.0, .9], CPU = [5.9, 1.2];
const chipPads = (x, z, w, d) => { board.strokeStyle = '#6f7f88'; board.lineWidth = .03; board.strokeRect(x - w / 2, z - d / 2, w, d); };
function capRow(x, z, n, along, gap = .3, big = 1) { for (let i = 0; i < n; i++) { const [cx, cz] = along ? [x, z + i * gap] : [x + i * gap, z]; mlcc(cx, cz, along, big); } }
function mlcc(x, z, turn, big = 1) {
  const l = .2 * big, w = .11 * big, h = .1 * big, y = height(x, z); const body = pick(['#8a6a4a', '#94714f', '#7d6147']);
  const [a, b] = turn ? [w, l] : [l, w]; box(x, z, a * (turn ? 1 : .56), b * (turn ? .56 : 1), y, y + h, body, { rough: .45, bevel: .012 });
  for (const s of [-1, 1]) box(x + (turn ? 0 : s * l * .4), z + (turn ? s * l * .4 : 0), turn ? w : l * .22, turn ? l * .22 : w, y, y + h * 1.03, '#d8d8d4', { rough: .22, metal: 1, bevel: .015 });
}
const raised = [];
const height = (x, z) => { for (const r of raised) if (Math.abs(x - r[0]) < r[2] / 2 && Math.abs(z - r[1]) < r[3] / 2) return r[4]; return 0; };
function memoryChip(x, z, w, d, label) {
  chipPads(x, z, w + .2, d + .2); box(x, z, w, d, .05, .26, '#101214', { rough: .42, bevel: .03, kind: 1 });
  lid.fillStyle = '#101214'; lid.fillRect(x - w / 2, z - d / 2, w, d);
  words(lid, label[0], x - w / 2 + .18, z + d * .2, .26, '#b9c0c6', 700, 'left'); words(lid, label[1], x - w / 2 + .18, z - d * .1, .17, '#8b939a', 400, 'left', 'Consolas');
  lid.fillStyle = '#8b939a'; lid.beginPath(); lid.arc(x + w / 2 - .2, z - d / 2 + .2, .05, 0, 7); lid.fill();
}
function choke(x, z, s = .95) { chipPads(x, z, s + .16, s + .16); box(x, z, s, s, .03, .62 * s, '#3c4146', { rough: .5, metal: .35, bevel: .07, kind: 1 }); lid.fillStyle = '#3c4146'; lid.fillRect(x - s / 2, z - s / 2, s, s); words(lid, pick(['R22', 'R15', 'R47']), x, z, .34 * s, '#c9ced2', 700); }
function can(x, z) { box(x, z, .55, .75, .02, .36, '#2a2d31', { rough: .35, bevel: .04 }); box(x - .2, z, .12, .75, .02, .365, '#8a8f94', { rough: .4, bevel: .03 }); }
function fet(x, z) { box(x, z, .62, .55, .03, .16, '#131517', { rough: .4, bevel: .02 }); for (let i = 0; i < 4; i++) { box(x - .22 + i * .145, z - .3, .07, .12, .01, .05, '#cfcfca', { rough: .25, metal: 1, bevel: .01 }); } }

raised.push([...GPU, 5.4, 5.4, .2]); chipPads(...GPU, 5.7, 5.7);
box(...GPU, 5.4, 5.4, .04, .2, '#0d2a22', { rough: .3, bevel: .025, kind: 1 });
lid.fillStyle = '#0d2a22'; lid.fillRect(GPU[0] - 2.7, GPU[1] - 2.7, 5.4, 5.4);
for (let i = 0; i < 260; i++) { const a = rnd(6.283), r0 = rnd(1.5, 1.9), r1 = rnd(2.1, 2.6); lid.strokeStyle = '#123a30'; lid.lineWidth = .025; lid.beginPath(); lid.moveTo(GPU[0] + Math.cos(a) * r0, GPU[1] + Math.sin(a) * r0); lid.lineTo(GPU[0] + Math.cos(a) * r1, GPU[1] + Math.sin(a) * r1); lid.stroke(); }
box(...GPU, 3.3, 2.9, .2, .36, '#6f7684', { rough: .07, metal: 1, bevel: .018, kind: 2 });
words(etch, 'TANDEM', GPU[0], GPU[1] + .12, .74, '#fff', 800); words(etch, 'GRAPHICS CARD  8 GB', GPU[0], GPU[1] - .6, .25, '#ccc', 600);
capRow(GPU[0] - 1.45, GPU[1] - 2.15, 10, false, .32, 1.25); capRow(GPU[0] - 1.45, GPU[1] + 2.1, 10, false, .32, 1.25); capRow(GPU[0] - 2.25, GPU[1] - 1.3, 9, true, .32, 1.25); capRow(GPU[0] + 2.25, GPU[1] - 1.3, 9, true, .32, 1.25);

raised.push([...CPU, 5.0, 4.4, .2]); chipPads(...CPU, 5.3, 4.7);
box(...CPU, 5.0, 4.4, .04, .2, '#123322', { rough: .3, bevel: .025, kind: 1 });
lid.fillStyle = '#14301f'; lid.fillRect(CPU[0] - 2.5, CPU[1] - 2.2, 5, 4.4);
box(CPU[0] + .75, CPU[1], 1.75, 2.5, .2, .36, '#746f78', { rough: .08, metal: 1, bevel: .018, kind: 2 });
for (const s of [-1, 1]) box(CPU[0] - 1.05, CPU[1] + s * .72, 1.25, 1.05, .2, .36, '#7b7470', { rough: .07, metal: 1, bevel: .018, kind: 2 });
words(etch, '8 CORES', CPU[0] - 1.05, CPU[1] - .72, .23, '#fff', 700); words(etch, '8 CORES', CPU[0] - 1.05, CPU[1] + .72, .23, '#fff', 700); words(etch, 'MEMORY', CPU[0] + .75, CPU[1] + .2, .27, '#fff', 700); words(etch, '16 GB', CPU[0] + .75, CPU[1] - .25, .27, '#fff', 700);
capRow(CPU[0] - 2.2, CPU[1] - 1.75, 15, false, .31, 1.15); capRow(CPU[0] - 2.2, CPU[1] + 1.78, 15, false, .31, 1.15); capRow(CPU[0] + 2.1, CPU[1] - 1.2, 8, true, .33, 1.15);

for (const [x, z] of [[-10.1, -.4], [-10.1, 2.9], [-7.2, 6.4], [-3.6, 6.4]]) memoryChip(x, z, 2.5, 1.9, ['2 GB', 'GDDR7']);
for (let i = 0; i < 5; i++) { choke(-12.6 + i * 1.35, -4.3, 1.05); fet(-12.6 + i * 1.35, -5.5); }
for (let i = 0; i < 4; i++) { choke(10.4, -.9 + i * 1.4); fet(11.6, -.9 + i * 1.4); fet(9.35 + i * 1.3, -3.5); }
for (let i = 0; i < 6; i++) can(-5.1 + i * .8, -3.9); for (let i = 0; i < 5; i++) can(3.7 + i * .8, -2.4);
for (const z of [7.9, 11.2]) { box(6.3, z, 11.2, 2.7, .45, .56, '#0f3a2c', { rough: .35, bevel: .03 }); for (let i = 0; i < 6; i++) if (i !== 3) box(1.9 + i * 1.75, z + .1, 1.35, 1.75, .56, .72, '#121416', { rough: .4, bevel: .03 }); box(6.3, z - 1.55, 11.6, .5, .02, .72, '#191b1e', { rough: .5, bevel: .05 }); }
box(-6.6, 11, 9, 2.4, .3, .4, '#102c3c', { rough: .35, bevel: .03 }); for (let i = 0; i < 4; i++) box(-10 + i * 2.15, 11, 1.7, 1.7, .4, .56, '#121416', { rough: .4, bevel: .03 });
function free(x, z, m = .35) { for (const b of boxes) if (x > b.lo[0] - m && x < b.hi[0] + m && z > b.lo[2] - m && z < b.hi[2] + m) return false; return !(x > -2.8 && x < 3.8 && z > -1.4 && z < 3.8); }
for (let i = 0, n = 0; i < 900 && n < 44; i++) { const x = rnd(-13, 13), z = rnd(-6.5, 9); if (!free(x, z, .3)) continue; const k = Math.floor(rnd(2, 5)), turn = rnd() < .5; if (![...Array(k)].every((_, j) => free(turn ? x : x + j * .3, turn ? z + j * .3 : z, .2))) continue; capRow(x, z, k, turn, .3, rnd(.95, 1.35)); words(board, pick(['C', 'R', 'L']) + Math.floor(rnd(100, 999)), x + .1, z - .3, .17, '#93a1a9', 500, 'left'); n++; }

const LANES = 14, xa = GPU[0] + 2.7, xb = CPU[0] - 2.5;
for (let i = 0; i < LANES; i++) {
  const za = GPU[1] - 1.5 + i * .23, zb = CPU[1] - 1.5 + i * .23, xm = xa + 2.2 + (LANES - i) * .1;
  const p = [[xa, za], [xm, za], [xm + (zb - za), zb], [xb, zb]];
  line(board, p, .07, '#6b5330'); line(metal, p, .06, '#999');
  const grad = glow.createLinearGradient(xa, 0, xb, 0); grad.addColorStop(0, BLUE); grad.addColorStop(.45, '#5a9dff'); grad.addColorStop(.6, '#ffb27a'); grad.addColorStop(1, ORANGE);
  glow.save(); glow.setLineDash([rnd(.5, 1.5), rnd(.25, .9), rnd(.15, .7), rnd(.3, 1)]); glow.lineDashOffset = rnd(5); glow.lineCap = 'round'; line(glow, p, .055, grad); glow.restore();
}

const TILE = { w: 512, h: 176 }, SAY = [['Light', BLUE], ['travels', '#69a8ff'], ['faster', '#e8eef7'], ['than', '#ffb98a'], ['sound', ORANGE]];
const tileC = document.createElement('canvas'); tileC.width = TILE.w; tileC.height = TILE.h * SAY.length; const tg = tileC.getContext('2d'); tg.fillStyle = '#000'; tg.fillRect(0, 0, tileC.width, tileC.height);
SAY.forEach(([word, color], i) => {
  const x = [-2.95, -1.12, .78, 2.5, 4.12][i], y = [2.0, 2.32, 2.5, 2.34, 2.04][i], z = [.1, .4, .5, .4, .1][i], w = [1.5, 1.98, 1.78, 1.46, 1.66][i], h = .66;
  boxes.push({ lo: [x - w / 2, y, z], hi: [x + w / 2, y + h, z + .09], color: hex('#0b1220'), rough: .06, metal: 0, bevel: .03, kind: 10 + i, coat: 1.6 });
  const y0 = i * TILE.h; tg.save(); tg.beginPath(); tg.rect(0, y0, TILE.w, TILE.h); tg.clip(); tg.fillStyle = color; tg.globalAlpha = .1; tg.fillRect(0, y0, TILE.w, TILE.h); tg.globalAlpha = 1; tg.strokeStyle = color; tg.lineWidth = 9; tg.strokeRect(9, y0 + 9, TILE.w - 18, TILE.h - 18);
  tg.translate(TILE.w / 2, y0 + TILE.h / 2 + 2); tg.scale(TILE.w / TILE.h * h / w, 1); tg.font = '600 98px "Segoe UI"'; tg.textAlign = 'center'; tg.textBaseline = 'middle'; tg.fillText(word, 0, 0); tg.restore();
});

const screenC = document.createElement('canvas'); screenC.width = 1024; screenC.height = 512; const sg = screenC.getContext('2d');
{ const g = sg.createLinearGradient(0, 0, 1024, 0); g.addColorStop(0, '#1c4f9c'); g.addColorStop(.42, '#22406e'); g.addColorStop(.6, '#5a3a34'); g.addColorStop(1, '#a8501c'); sg.fillStyle = g; sg.fillRect(0, 0, 1024, 512); sg.filter = 'blur(3px)'; seed = 21;
  for (let r = 0, y = 60; y < 480; r++) { const mine = r % 3 === 1, rows = mine ? 1 : 3, w = mine ? 240 : 430, x = mine ? 690 : 80; sg.fillStyle = mine ? '#a34d1f' : '#1d4c88'; sg.beginPath(); sg.roundRect(x, y, w, rows * 26 + 26, 16); sg.fill(); sg.fillStyle = mine ? '#ffd2b5' : '#b9d6ff'; for (let k = 0; k < rows; k++) sg.fillRect(x + 22, y + 21 + k * 26, (w - 44) * rnd(.55, 1), 8); y += rows * 26 + 48; } }
