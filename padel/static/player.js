// Lecteur : version légère, avec les lignes du terrain et les joueurs dessinés par-dessus.
import { api, attempt, clock, COLORS, fill, h, toast } from './base.js';

const CHUNK = 30; // secondes de positions chargées à la fois
const TAIL = 0.6; // secondes de trajet dessinées derrière la balle
const BALL = '#ff4d4d', GUESSED = '#ffa94d';

/** Rang du premier élément de `list` après l'instant t. */
function after(list, t, time) {
  let low = 0, high = list.length;
  while (low < high) { const mid = (low + high) >> 1; if (time(list[mid]) <= t) low = mid + 1; else high = mid; }
  return low;
}

export class Player {
  constructor(video) {
    this.video = video;
    this.chunks = new Map();
    this.balls = new Map();
    this.overlay = true;
    this.media = h('video', { src: `/api/videos/${video.id}/lecture.mp4`, preload: 'auto', playsinline: true });
    this.setSound(+(localStorage.getItem('son') ?? 100), localStorage.getItem('son-coupe') === 'oui');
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

  /** Règle le son, de 0 à 100, et le retient pour tous les matchs. Au carré : à l'oreille, le bas du curseur baisse vraiment. */
  setSound(level, off) {
    this.level = level;
    this.media.volume = (level / 100) ** 2;
    this.media.muted = off;
    localStorage.setItem('son', level);
    localStorage.setItem('son-coupe', off ? 'oui' : 'non');
    this.onSound?.();
  }
  /** Coupe le son, ou le remet comme il était. */
  mute() { this.setSound(this.level || 30, !this.media.muted && this.level > 0); }

  /** Lit [start, end], en boucle si demandé. Sans argument : lecture libre. */
  show(start, end, loop = false) {
    this.range = start === undefined ? null : { start, end, loop };
    if (this.range) this.seek(start);
  }

  forget() { this.chunks.clear(); this.balls.clear(); }

  step() {
    const { media, range } = this;
    if (range && !media.paused && !media.seeking && (media.currentTime >= range.end || media.ended)) {
      if (range.loop) { media.currentTime = range.start; this.play(); } else media.pause();
    }
    this.onTime(media.currentTime);
    this.draw();
  }

  /** Données autour de l'instant t, chargées par tranches et un peu en avance. */
  load(cache, name, t) {
    const key = Math.floor(t / CHUNK);
    for (const k of [key, key + 1]) {
      if (cache.has(k) || k * CHUNK > this.video.info.duration) continue;
      const list = [];
      cache.set(k, list);
      api(`videos/${this.video.id}/${name}?start=${Math.max(0, k * CHUNK - 1)}&end=${(k + 1) * CHUNK + 1}`)
        .then((rows) => list.push(...rows)).catch(() => cache.delete(k));
    }
    return cache.get(key) ?? [];
  }

  /** Positions à l'instant t, interpolées entre deux images analysées. */
  at(t) {
    if (!this.video.analysed) return {};
    const list = this.load(this.chunks, 'joueurs', t), low = after(list, t, (x) => x.t);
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
    this.drawBall(c, media.currentTime, ([, x, y]) => [x * scale + dx, y * scale + dy], ratio);
  }

  /** La balle sur l'image affichée, et son trajet juste avant. Entre deux images elle va trop vite pour deviner. */
  drawBall(c, t, place, ratio) {
    const list = this.load(this.balls, 'balle', t), end = after(list, t + 0.005, ([at]) => at);
    c.lineCap = 'round';
    for (let i = end - 1; i > 0 && t - list[i - 1][0] < TAIL; i--) {
      if (list[i][0] - list[i - 1][0] > 0.15) continue; // perdue de vue entre les deux
      const fresh = 1 - (t - list[i][0]) / TAIL;
      c.globalAlpha = 0.15 + 0.85 * fresh;
      c.strokeStyle = BALL;
      c.lineWidth = (1.5 + 2 * fresh) * ratio;
      c.beginPath();
      c.moveTo(...place(list[i - 1]));
      c.lineTo(...place(list[i]));
      c.stroke();
    }
    c.globalAlpha = 1;
    const last = list[end - 1];
    if (!last || t - last[0] > 0.06) return;
    c.beginPath();
    c.arc(...place(last), 11 * ratio, 0, 7);
    c.globalCompositeOperation = 'destination-out'; // rien par-dessus la balle elle-même
    c.fill();
    c.globalCompositeOperation = 'source-over';
    c.strokeStyle = last[3] ? BALL : GUESSED;
    c.lineWidth = 2.5 * ratio;
    c.stroke();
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
export function matchStart(player, { key, hint, at = () => player.time, checked = () => 0, done }) {
  const { video } = player, row = h('div', { class: 'row start' });
  const save = attempt(async (t) => {
    Object.assign(video, await api(`videos/${video.id}/debut`, { t }));
    toast(t ? `Le match commence à ${clock(video.match_start)}. L’échauffement est ignoré.` : 'Début effacé : toute la vidéo compte.');
    draw();
    await done();
  });
  // Une touche à côté de « Fin + 1 s » : elle ne doit pas écarter sans rien dire des points déjà vérifiés.
  const here = () => {
    const t = +at().toFixed(2), lost = checked(t);
    if (lost && !confirm(`Commencer le match à ${clock(t)} ? ${lost > 1 ? `Les ${lost} points que tu as validés avant ne compteront plus` : 'Le point que tu as validé avant ne comptera plus'}.`)) return;
    save(t);
  };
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
  return { el: row, here, save };
}

/** Vitesse des joueurs, frappes et balle suivie entre deux instants, sur un dessin de 1000 par 100. */
function traces(from, to, rhythm) {
  const { start = 0, step = 1, pace = [], hits = [], ball = [] } = rhythm ?? {}, x = (t) => ((1000 * (t - from)) / (to - from)).toFixed(1);
  const first = Math.max(0, Math.floor((from - start) / step)), last = Math.min(pace.length - 1, Math.ceil((to - start) / step));
  const lump = Math.max(1, Math.ceil((last - first) / 800)); // de loin, un trait par paquet suffit
  let curve = '';
  for (let i = first; i <= last; i += lump) curve += `L${x(start + i * step)} ${(100 - 32 * Math.min(lump > 1 ? Math.max(...pace.slice(i, i + lump)) : pace[i], 3)).toFixed(1)}`;
  const seen = ball.filter(([a, b]) => b > from && a < to).map(([a, b]) => [Math.max(a, from), Math.min(b, to)]);
  return [
    curve && h('path', { class: 'pace', d: `M${x(start + first * step)} 100${curve}L${x(start + last * step)} 100Z` }),
    to - from < 900 && h('path', { class: 'hits', 'vector-effect': 'non-scaling-stroke', d: hits.filter((t) => t >= from && t <= to).map((t) => `M${x(t)} 0V26`).join('') }),
    h('path', { class: 'ball', d: seen.map(([a, b]) => `M${x(a)} 90H${x(b)}V100H${x(a)}Z`).join('') }),
  ];
}

/** Barre du point ouvert : elle ne couvre que lui, sur toute la largeur. On y glisse pour se placer. */
export function clipBar(player) {
  const shape = h('svg', { viewBox: '0 0 1000 100', preserveAspectRatio: 'none', 'aria-hidden': 'true' }), cursor = h('b');
  const el = h('div', { class: 'clip', role: 'slider', tabindex: 0, 'aria-label': 'Position dans le point', hidden: true,
    title: 'Glisse pour te placer. La courbe est la vitesse des joueurs, les traits sont les frappes, le vert en bas est la balle suivie.' }, shape, cursor);
  let clip = null, wanted = null, dragging = false, resume = false;

  const aim = (e) => {
    const box = el.getBoundingClientRect(), r = Math.min(Math.max(0, (e.clientX - box.left) / box.width), 1);
    wanted = Math.min(clip.start + r * (clip.end - clip.start), clip.end - 0.05);
  };
  const release = () => {
    if (!dragging) return;
    dragging = false;
    if (resume) player.play();
  };
  el.addEventListener('pointerdown', (e) => {
    if (!clip || e.button) return;
    el.setPointerCapture(e.pointerId);
    dragging = true;
    resume = !player.media.paused;
    player.media.pause();
    player.range = { ...clip, loop: true };
    aim(e);
  });
  el.addEventListener('pointermove', (e) => { if (dragging) aim(e); });
  el.addEventListener('pointerup', release);
  el.addEventListener('pointercancel', release);

  const previous = player.onTime;
  player.onTime = (t) => {
    previous(t);
    if (!clip) return;
    const at = wanted ?? t;
    // Une image à la fois : sinon, en glissant vite, le lecteur ne montrerait plus rien.
    if (wanted !== null && !player.media.seeking) { player.seek(wanted); wanted = null; }
    cursor.hidden = at < clip.start - 0.1 || at > clip.end + 0.1;
    cursor.style.left = `${(100 * (at - clip.start)) / (clip.end - clip.start)}%`;
    el.setAttribute('aria-valuenow', at.toFixed(1));
    el.setAttribute('aria-valuetext', clock(at, true));
  };

  function show(point, rhythm) {
    if (point?.start !== clip?.start || point?.end !== clip?.end) { wanted = null; dragging = false; }
    clip = point ? { start: point.start, end: point.end } : null;
    el.hidden = !clip;
    if (!clip) return;
    el.setAttribute('aria-valuemin', clip.start);
    el.setAttribute('aria-valuemax', clip.end);
    fill(shape, traces(clip.start, clip.end, rhythm));
  }
  return { el, show };
}

const CLOSE = 10, NEAR = 120; // secondes montrées : au plus près, et au départ

/**
 * Tout le match, comme dans un logiciel de montage : en bas le match entier, au-dessus la partie qu'on regarde, qu'on élargit ou resserre.
 * `pick` reçoit l'instant cliqué, `free` prévient qu'on glisse hors du point ouvert, `edge` reçoit le nouveau bord du point tiré à la souris.
 */
export function matchLine(player, { pick, free, edge }) {
  const { video } = player, { duration } = video.info, part = (t) => `${(100 * t) / duration}%`;
  let span = Math.min(duration, +(localStorage.getItem('zoom') ?? NEAR)), from = 0, points = [], current = null, rhythm = null, editable = false;
  let known = '', curve = '', hold = null, kept = null, wanted = null, last = 0, width = 0;
  const shape = h('svg', { viewBox: '0 0 1000 100', preserveAspectRatio: 'none', 'aria-hidden': 'true' }), blocks = h('div'), cursor = h('b'), mark = h('b'), frame = h('u');
  const film = h('div', { class: 'film', role: 'group', 'aria-label': 'Le match de près',
    title: 'Clique ou glisse pour te placer. Tire sur un bord du point ouvert pour le rallonger ou le raccourcir. Pince à deux doigts pour zoomer, glisse à deux doigts pour avancer.' }, shape, blocks, cursor);
  const whole = h('div', { class: 'timeline', role: 'group', 'aria-label': 'Points du match', title: 'Le match entier. Clique pour y aller, fais glisser le cadre pour regarder ailleurs.' });
  const wider = h('button', { title: 'Voir plus large', 'aria-label': 'Voir plus large', onclick: () => zoom(2) }, '−'), closer = h('button', { title: 'Zoomer', 'aria-label': 'Zoomer', onclick: () => zoom(0.5) }, '+');
  const el = h('div', { class: 'line' }, film, h('div', { class: 'row' }, whole, h('span', { class: 'muted small' }, 'Zoom'), wider, closer));

  const limit = (t, low, high) => Math.min(Math.max(low, t), high), inView = (t) => t >= from && t <= from + span;
  const at = (e, box = film.getBoundingClientRect()) => limit(from + ((e.clientX - box.left) / box.width) * span, 0, duration - 0.05);
  const along = (e, box = whole.getBoundingClientRect()) => limit(((e.clientX - box.left) / box.width) * duration, 0, duration - 0.05);
  const look = (t) => { from = t; render(); };
  /** Resserre ou élargit, sans bouger ce qui est sous le curseur. */
  function zoom(factor, around = inView(player.time) ? player.time : from + span / 2) {
    const next = limit(span * factor, Math.min(CLOSE, duration), duration);
    from = around - ((around - from) * next) / span;
    span = next;
    localStorage.setItem('zoom', span);
    render();
  }
  /** Amène ce passage à l'écran, s'il n'y est pas déjà en entier. */
  function reveal(start, end = start) {
    if (inView(start) && inView(end)) return;
    look(end - start > 0.9 * span ? start - 0.05 * span : (start + end - span) / 2);
  }

  function render() {
    from = limit(from, 0, duration - span);
    const x = (t) => `${(100 * (t - from)) / span}%`, wide = width || 900, to = from + span;
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600].find((s) => (s / span) * wide > 64) ?? 7200;
    const ticks = Array.from({ length: Math.max(0, Math.floor(to / step) - Math.ceil(from / step) + 1) }, (_, i) => (Math.ceil(from / step) + i) * step);
    const place = (p) => ({ left: x(p.start), width: `${(100 * (p.end - p.start)) / span}%` }), open = current && { ...current, ...(hold?.now ?? kept) };
    fill(blocks, ticks.map((t) => h('span', { style: { left: x(t) } }, clock(t))),
      video.match_start > from && h('i', { class: 'before', style: { left: 0, width: x(Math.min(video.match_start, to)) } }),
      points.map((p, i) => {
        const shown = p === current ? open : p;
        return shown.end > from && shown.start < to && h('i', { class: `${p.status === 'valide' ? 'ok' : ''} ${p === current ? 'on' : ''}`, title: `Point ${i + 1}, de ${clock(p.start)} à ${clock(p.end)}`, style: place(shown) },
          ((shown.end - shown.start) / span) * wide > 24 && i + 1);
      }),
      editable && open && ['start', 'end'].map((side) => inView(open[side]) && h('u', { 'data-side': side, title: side === 'start' ? 'Tire pour changer le début' : 'Tire pour changer la fin', style: { left: x(open[side]) } })));
    Object.assign(frame.style, { left: part(from), width: part(span) });
    wider.disabled = span >= duration;
    closer.disabled = span <= CLOSE;
    const now = `${from} ${span}`;
    if (now !== curve) { curve = now; fill(shape, traces(from, to, rhythm)); }
    cursor.style.left = x(wanted ?? player.time);
  }

  const drag = (box, { start, move, end }) => {
    const done = (e) => { if (!hold || hold.box !== box) return; const was = hold; hold = null; end(e, was); };
    box.addEventListener('pointerdown', (e) => { if (e.button) return; box.setPointerCapture(e.pointerId); hold = { box, x: e.clientX, side: e.target.dataset?.side, resume: !player.media.paused, from }; });
    box.addEventListener('pointermove', (e) => {
      if (!hold || hold.box !== box || (!hold.moved && Math.abs(e.clientX - hold.x) < 4)) return;
      if (!hold.moved) { hold.moved = true; start(hold); }
      move(e, hold);
    });
    box.addEventListener('pointerup', done);
    box.addEventListener('pointercancel', (e) => { const { side, moved } = hold ?? {}; if (moved && !side) return done(e); hold = null; render(); });
  };
  drag(film, {
    start: ({ side }) => { player.media.pause(); if (!side) free?.(); },
    move: (e, h_) => {
      const t = at(e), i = points.indexOf(current), { side } = h_;
      wanted = t;
      if (!side) return;
      // Un point ne mord pas sur ses voisins, et ne disparaît pas.
      wanted = side === 'start' ? limit(t, Math.min(current.start, Math.max(video.match_start, points[i - 1]?.end ?? 0)), current.end - 1) : limit(t, current.start + 1, Math.max(current.end, points[i + 1]?.start ?? duration));
      h_.now = { [side]: wanted };
      render();
    },
    end: (e, { moved, side, now, resume }) => {
      if (!moved) return side ? undefined : pick(at(e));
      if (side) { kept = now; return Promise.resolve(edge(side, +now[side].toFixed(2))).finally(() => { kept = null; render(); }); } // tiré : il y reste, le temps d'être enregistré
      if (resume) player.play();
    },
  });
  drag(whole, {
    start: () => {},
    move: (e, { from: was, x }) => look(was + ((e.clientX - x) / whole.clientWidth) * duration),
    end: (e, { moved }) => { if (moved) return; const t = along(e); reveal(t); pick(t); },
  });
  film.addEventListener('wheel', (e) => {
    const pinch = e.ctrlKey || e.metaKey, sideways = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY);
    if (!pinch && !sideways) return; // la page défile comme d'habitude
    e.preventDefault();
    if (pinch) zoom(Math.exp(limit(e.deltaY, -40, 40) * 0.012), at(e)); else look(from + ((e.deltaX || e.deltaY) * span) / film.clientWidth);
  }, { passive: false });
  let pinched = 0; // Safari a ses propres gestes
  film.addEventListener('gesturestart', (e) => { e.preventDefault(); pinched = span; });
  film.addEventListener('gesturechange', (e) => { e.preventDefault(); zoom(pinched / e.scale / span, at(e)); });
  new ResizeObserver(() => { width = film.clientWidth; render(); }).observe(film);

  const previous = player.onTime;
  player.onTime = (t) => {
    previous(t);
    // Une image à la fois, comme dans la barre du point.
    if (wanted !== null && !player.media.seeking) { player.seek(wanted); if (!hold) wanted = null; }
    const now = wanted ?? t;
    if (!hold && inView(last) && !inView(now)) look(now > last && now - last < 2 ? now - 0.05 * span : now - span / 2); // la lecture sort de l'écran : on la suit
    last = now;
    mark.style.left = part(now);
    cursor.style.left = `${(100 * (now - from)) / span}%`;
  };

  /** `edit` : les bords du point ouvert peuvent être tirés. */
  function draw(all, point, { pace = null, edit = false } = {}) {
    points = all;
    current = point ?? null;
    editable = edit && !!edge;
    if (pace !== rhythm) { rhythm = pace; curve = ''; }
    const now = point ? `${point.id} ${point.start} ${point.end}` : '';
    if (point && now !== known) reveal(point.start, point.end);
    known = now;
    fill(whole, mark, frame, h('i', { class: 'before', title: 'Avant le début du match', style: { left: 0, width: part(video.match_start) } }),
      points.map((p) => h('i', { class: `${p.status === 'valide' ? 'ok' : ''} ${p === current ? 'on' : ''}`, style: { left: part(p.start), width: part(p.end - p.start) } })));
    render();
  }
  return { el, draw, reveal };
}

/** Le son : un bouton pour le couper, un curseur pour le baisser. `key` : la touche V est active dans cette vue. */
export function sound(player, key = true) {
  if (!player.video.info.has_audio) return null;
  const slider = h('input', { type: 'range', min: 0, max: 100, step: 5, 'aria-label': 'Volume', oninput: () => player.setSound(+slider.value, false) });
  const button = h('button', { onclick: () => player.mute() }), el = h('div', { class: 'sound' }, button, slider);
  player.onSound = () => {
    const off = player.media.muted || !player.level, name = off ? 'Remettre le son' : 'Couper le son';
    slider.value = off ? 0 : player.level;
    el.classList.toggle('off', off);
    button.title = name;
    button.setAttribute('aria-label', name);
    fill(button, h('svg', { viewBox: '0 0 20 16', 'aria-hidden': 'true' }, h('path', { class: 'horn', d: 'M1 5.5h3.5L9 1.5v13l-4.5-4H1z' }),
      h('path', { d: off ? 'M12.5 5.5l5 5m0-5l-5 5' : 'M12 5.2a4 4 0 0 1 0 5.6M14.5 2.8a7.4 7.4 0 0 1 0 10.4' })), key && h('kbd', {}, 'V'));
  };
  player.onSound();
  return el;
}

/** Barre de lecture : pause, temps, son, vitesse, repères. */
export function controls(player, { bar = true, extra = [] } = {}) {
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
  const marks = h('input', { type: 'checkbox', checked: true, onchange: (e) => (player.overlay = e.target.checked) });
  player.showMarks = () => { if (!marks.checked) marks.click(); };
  return h('div', { class: 'controls' }, button, label, extra, bar ? slider : h('span', { class: 'grow' }), sound(player, !bar),
    h('select', { 'aria-label': 'Vitesse', onchange: (e) => (player.media.playbackRate = +e.target.value) },
      [0.25, 0.5, 1, 1.5, 2].map((v) => h('option', { value: v, selected: v === 1 }, `${String(v).replace('.', ',')}×`))),
    h('label', { class: 'check' }, marks, 'Repères'));
}

