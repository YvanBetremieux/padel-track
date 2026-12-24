// Lecteur : version légère, avec les lignes du terrain et les joueurs dessinés par-dessus.
import { api, attempt, clock, COLORS, fill, h, toast } from './base.js';

const CHUNK = 30; // secondes de positions chargées à la fois

export class Player {
  constructor(video) {
    this.video = video;
    this.chunks = new Map();
    this.overlay = true;
    this.media = h('video', { src: `/api/videos/${video.id}/lecture.mp4`, preload: 'auto', playsinline: true });
    this.canvas = h('canvas');
    this.radar = h('canvas', { class: 'radar', width: 340, height: 640, role: 'img', 'aria-label': 'Position des joueurs vue de dessus' });
    this.el = h('div', { class: 'player' }, this.media, this.canvas);
    this.media.addEventListener('click', () => this.toggle());
    this.range = null;
    this.onTime = () => {};
    this.alive = true;
    const tick = () => {
      if (!this.alive) return;
      this.step();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  destroy() { this.alive = false; this.media.pause(); this.media.removeAttribute('src'); this.media.load(); }
  get time() { return this.media.currentTime; }
  seek(t) { this.media.currentTime = Math.min(Math.max(0, t), this.video.info.duration - 0.05); }
  toggle() { this.media.paused ? this.play() : this.media.pause(); }
  play() { this.media.play().catch(() => {}); } // lecture automatique refusée : l'utilisateur appuiera sur Espace

  /** Lit [start, end], en boucle si demandé. Sans argument : lecture libre. */
  show(start, end, loop = false) {
    this.range = start === undefined ? null : { start, end, loop };
    if (this.range) this.seek(start);
  }

  forget() { this.chunks.clear(); }

  step() {
    const { media, range } = this;
    if (range && !media.paused && !media.seeking && (media.currentTime >= range.end || media.ended)) {
      if (range.loop) { media.currentTime = range.start; this.play(); } else media.pause();
    }
    this.onTime(media.currentTime);
    this.draw();
  }

  /** Positions à l'instant t, interpolées entre deux images analysées. */
  at(t) {
    if (!this.video.analysed) return {};
    const key = Math.floor(t / CHUNK);
    for (const k of [key, key + 1]) {
      if (this.chunks.has(k) || k * CHUNK > this.video.info.duration) continue;
      const list = [];
      this.chunks.set(k, list);
      api(`videos/${this.video.id}/joueurs?start=${k * CHUNK - 1}&end=${(k + 1) * CHUNK + 1}`)
        .then((rows) => list.push(...rows)).catch(() => this.chunks.delete(k));
    }
    const list = this.chunks.get(key) ?? [];
    let low = 0, high = list.length;
    while (low < high) { const mid = (low + high) >> 1; if (list[mid].t <= t) low = mid + 1; else high = mid; }
    const a = list[low - 1], b = list[low], out = {};
    const mix = (u, v, r) => u.map((x, i) => x + (v[i] - x) * r);
    for (const n of [1, 2, 3, 4]) {
      const p = a?.players[n], q = b?.players[n];
      if (p && q && b.t - a.t < 0.7) {
        const r = (t - a.t) / (b.t - a.t);
        out[n] = { box: mix(p.box, q.box, r), pos: mix(p.pos, q.pos, r) };
      } else if (p && t - a.t < 0.25) out[n] = p;
      else if (q && b.t - t < 0.25) out[n] = q;
    }
    return out;
  }

  draw() {
    const { canvas, media, video } = this;
    const ratio = devicePixelRatio, w = canvas.clientWidth * ratio, hgt = canvas.clientHeight * ratio;
    if (canvas.width !== Math.round(w) || canvas.height !== Math.round(hgt)) { canvas.width = w; canvas.height = hgt; }
    const c = canvas.getContext('2d');
    c.clearRect(0, 0, canvas.width, canvas.height);
    const players = this.at(media.currentTime);
    this.drawRadar(players);
    if (!this.overlay) return;
    const [x1, y1, x2, y2] = video.content;
    const scale = Math.min(w / (x2 - x1), hgt / (y2 - y1)); // la vidéo est centrée dans son cadre
    const dx = (w - (x2 - x1) * scale) / 2 - x1 * scale, dy = (hgt - (y2 - y1) * scale) / 2 - y1 * scale;
    c.save(); // les lignes s'arrêtent au bord de l'image, pas du cadre
    c.beginPath();
    c.rect(x1 * scale + dx, y1 * scale + dy, (x2 - x1) * scale, (y2 - y1) * scale);
    c.clip();
    c.lineWidth = 1.2 * ratio;
    c.strokeStyle = 'rgba(255,255,255,.55)';
    for (const line of Object.values(video.calibration?.lines ?? {})) {
      c.beginPath();
      line.forEach(([x, y], i) => c[i ? 'lineTo' : 'moveTo'](x * scale + dx, y * scale + dy));
      c.stroke();
    }
    c.restore();
    c.font = `600 ${13 * ratio}px system-ui`;
    c.textBaseline = 'bottom';
    for (const [n, { box }] of Object.entries(players)) {
      const [a, b, e, f] = [box[0] * scale + dx, box[1] * scale + dy, box[2] * scale + dx, box[3] * scale + dy];
      c.strokeStyle = COLORS[n];
      c.lineWidth = 2 * ratio;
      c.strokeRect(a, b, e - a, f - b);
      const name = video.players[n - 1], width = c.measureText(name).width + 8 * ratio;
      c.fillStyle = COLORS[n];
      c.fillRect(a - ratio, b - 18 * ratio, width, 18 * ratio);
      c.fillStyle = '#101418';
      c.fillText(name, a + 3 * ratio, b - ratio);
    }
  }

  drawRadar(players) {
    if (!this.radar.isConnected) return;
    const c = this.radar.getContext('2d'), m = 30, at = (x, y) => [20 + x * m, 20 + (20 - y) * m];
    c.fillStyle = '#1d4f91';
    c.fillRect(0, 0, 340, 640);
    c.strokeStyle = 'rgba(255,255,255,.75)';
    c.lineWidth = 2;
    c.strokeRect(20, 20, 300, 600);
    const line = (x1, y1, x2, y2) => { c.beginPath(); c.moveTo(...at(x1, y1)); c.lineTo(...at(x2, y2)); c.stroke(); };
    line(0, 3.05, 10, 3.05); line(0, 16.95, 10, 16.95); line(5, 3.05, 5, 16.95);
    c.lineWidth = 6;
    line(0, 10, 10, 10);
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.font = '700 20px system-ui';
    for (const [n, { pos }] of Object.entries(players)) {
      const [x, y] = at(...pos);
      c.beginPath();
      c.arc(x, y, 17, 0, 7);
      c.fillStyle = COLORS[n];
      c.fill();
      c.fillStyle = '#101418';
      c.fillText(n, x, y + 1);
    }
  }
}

/** « Le match commence ici » : tout ce qui précède est ignoré. */
export function matchStart(player, { key, hint, at = () => player.time, done }) {
  const { video } = player, row = h('div', { class: 'row start' });
  const save = attempt(async (t) => {
    Object.assign(video, await api(`videos/${video.id}/debut`, { t }));
    toast(t ? `Le match commence à ${clock(video.match_start)}. L’échauffement est ignoré.` : 'Début effacé : toute la vidéo compte.');
    draw();
    await done();
  });
  const here = () => save(+at().toFixed(2));
  function draw() {
    const set = video.match_start > 0;
    fill(row,
      h('button', { onclick: here }, set ? 'Le déplacer ici' : 'Le match commence ici', key && h('kbd', {}, key)),
      set ? h('span', {}, `Début du match : ${clock(video.match_start)}`)
        : h('span', { class: 'muted small' }, hint),
      set && h('button', { onclick: () => { player.range = null; player.seek(video.match_start); } }, 'Y aller'),
      set && h('button', { onclick: () => save(0) }, 'Effacer'));
  }
  draw();
  return { el: row, here };
}

/** Barre de lecture : pause, temps, vitesse, repères. */
export function controls(player, { bar = true } = {}) {
  const { info } = player.video;
  const label = h('span', { class: 'muted' });
  const slider = h('input', { type: 'range', min: 0, max: info.duration, step: 0.1, 'aria-label': 'Position dans la vidéo',
    oninput: () => { player.range = null; player.seek(+slider.value); } });
  const button = h('button', { 'aria-label': 'Lecture ou pause', onclick: () => player.toggle() }, '▶');
  const previous = player.onTime;
  player.onTime = (t) => {
    previous(t);
    const text = `${clock(t)} / ${clock(info.duration)}`;
    if (label.textContent !== text) label.textContent = text;
    const icon = player.media.paused ? '▶' : '❚❚';
    if (button.textContent !== icon) button.textContent = icon;
    if (bar && document.activeElement !== slider) slider.value = t;
  };
  return h('div', { class: 'controls' }, button, label, bar ? slider : h('span', { class: 'grow' }),
    h('select', { 'aria-label': 'Vitesse', onchange: (e) => (player.media.playbackRate = +e.target.value) },
      [0.25, 0.5, 1, 1.5, 2].map((v) => h('option', { value: v, selected: v === 1 }, `${String(v).replace('.', ',')}×`))),
    h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: true, onchange: (e) => (player.overlay = e.target.checked) }), 'Repères'));
}

