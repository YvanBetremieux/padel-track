// Étape 1 : placer les repères du terrain, avec contrôle visuel immédiat.
import { api, attempt, fill, h, toast } from './base.js';

export function courtView(root, video, { go }) {
  const [x1, y1, x2, y2] = video.content, W = x2 - x1, H = y2 - y1, R = W / 170;
  const placed = { ...(video.calibration?.points ?? {}) }, skipped = new Set();
  let marks = {}, minimum = 6, target = null, fit = video.calibration, instant = Math.min(20, video.info.duration / 4), wait, turn = 0;

  const image = h('image', { x: 0, y: 0, width: video.info.width, height: video.info.height });
  const lines = h('g', { fill: 'none', stroke: '#d7f24a', 'stroke-width': R / 3, 'pointer-events': 'none' });
  const dots = h('g');
  const svg = h('svg', { viewBox: `${x1} ${y1} ${W} ${H}`, style: { 'aspect-ratio': `${W} / ${H}` } }, image, lines, dots);
  const loupe = h('div', { class: 'loupe' });
  const stage = h('div', { class: 'court' }, svg, loupe);
  const side = h('div', { class: 'panel stack' });
  root.append(h('div', { class: 'split' }, stage, side));

  const pixel = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()); return [p.x, p.y]; };
  const next = () => Object.keys(marks).find((id) => !placed[id] && !skipped.has(id)) ?? null;

  function load(t) {
    instant = t;
    const url = `/api/videos/${video.id}/image.jpg?t=${t}`;
    image.setAttribute('href', url);
    loupe.style.backgroundImage = `url("${url}")`;
  }

  function magnify(e) {
    const [x, y] = pixel(e), box = stage.getBoundingClientRect(), zoom = Math.max(1.5, (3 * box.width) / W), half = 95;
    const left = e.clientX - box.left, top = e.clientY - box.top;
    Object.assign(loupe.style, {
      display: 'block',
      left: `${left + (left > box.width - 230 ? -215 : 25)}px`,
      top: `${Math.min(Math.max(top - 95, 5), box.height - 195)}px`,
      backgroundSize: `${video.info.width * zoom}px ${video.info.height * zoom}px`,
      backgroundPosition: `${half - x * zoom}px ${half - y * zoom}px`,
    });
  }

  let drag = null;
  svg.addEventListener('pointerdown', (e) => {
    svg.setPointerCapture(e.pointerId);
    drag = e.target.dataset.id ?? target;
    if (drag) move(e);
  });
  const move = (e) => { const p = pixel(e); placed[drag] = [Math.min(Math.max(p[0], x1), x2), Math.min(Math.max(p[1], y1), y2)]; draw(); };
  svg.addEventListener('pointermove', (e) => { magnify(e); if (drag) move(e); });
  svg.addEventListener('pointerup', () => { if (!drag) return; skipped.delete(drag); drag = null; target = next(); changed(); });
  svg.addEventListener('pointerleave', () => { if (!drag) loupe.style.display = 'none'; });

  function changed() {
    draw();
    clearTimeout(wait);
    const mine = ++turn;
    wait = setTimeout(async () => {
      let result = null;
      if (Object.keys(placed).length >= minimum) {
        try { result = await api(`videos/${video.id}/terrain`, { points: placed }); } catch (error) { result = { error: error.message }; }
      }
      if (mine === turn) { fit = result; draw(); }
    }, 80);
  }

  function draw() {
    fill(lines, ...Object.values(fit?.lines ?? {}).map((l) => h('polyline', { points: l.map((p) => p.join()).join(' ') })));
    fill(dots, ...Object.entries(placed).map(([id, [x, y]]) => h('g', {},
      h('circle', { cx: x, cy: y, r: R * 1.6, fill: 'transparent', 'data-id': id }),
      h('circle', { cx: x, cy: y, r: R * 0.55, fill: id === worst()?.[0] ? '#ff7b72' : '#fff', stroke: '#101418', 'stroke-width': R / 5, 'pointer-events': 'none' }))));
    panel();
  }

  const worst = () => {
    const list = Object.entries(fit?.errors ?? {}).sort((a, b) => b[1] - a[1]);
    return list[0]?.[1] > W / 110 ? list[0] : null;
  };

  function plan() {
    const at = (x, y) => [x * 16 + 15, (20 - y) * 16 + 15];
    const seg = (a, b, width = 2) => { const [p, q] = [at(...a), at(...b)]; return h('line', { x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: '#ffffffaa', 'stroke-width': width }); };
    return h('svg', { class: 'plan', viewBox: '0 0 190 350', role: 'group', 'aria-label': 'Repères du terrain vus de dessus' },
      h('rect', { x: 15, y: 15, width: 160, height: 320, fill: '#1d4f91', stroke: '#fff', 'stroke-width': 2 }),
      seg([0, 3.05], [10, 3.05]), seg([0, 16.95], [10, 16.95]), seg([5, 3.05], [5, 16.95]), seg([0, 10], [10, 10], 5),
      Object.entries(marks).map(([id, m]) => {
        const [cx, cy] = at(m.x, m.y);
        const choose = () => { target = id; skipped.delete(id); draw(); };
        return h('circle', { cx, cy, r: id === target ? 10 : 7, 'data-id': id, tabindex: 0, role: 'button', 'aria-label': m.name,
          fill: id === target ? '#d7f24a' : placed[id] ? '#fff' : skipped.has(id) ? '#5b6875' : '#1d4f91', stroke: id === target ? '#101418' : '#fff', 'stroke-width': 2,
          onclick: choose, onkeydown: (e) => { if (e.key === 'Enter') choose(); } });
      }));
  }

  function panel() {
    const count = Object.keys(placed).length, mean = fit?.errors && Object.values(fit.errors).reduce((a, b) => a + b, 0) / count;
    const bad = worst();
    fill(side, 
      h('h2', {}, target ? marks[target].name : 'Repères placés'),
      h('p', { class: 'muted' }, target ? 'Clique cet endroit sur l’image, au niveau du sol. Tu peux ensuite faire glisser les points pour les ajuster.'
        : 'Vérifie que les lignes jaunes suivent bien celles du terrain, puis enregistre.'),
      plan(),
      target && h('button', { onclick: () => { skipped.add(target); delete placed[target]; target = next(); changed(); } }, 'Pas visible, passer'),
      count < minimum ? h('p', {}, `${count} repères sur ${minimum} au minimum. Plus il y en a, mieux c’est.`)
        : fit?.error ? h('p', { class: 'bad' }, fit.error)
        : bad ? h('p', { class: 'warn' }, `« ${marks[bad[0]].name} » (point rouge) ne colle pas avec les autres : ${Math.round(bad[1])} pixels d’écart. Vérifie sa position.`)
        : mean !== undefined && mean !== null && h('p', {}, `Écart moyen : ${mean.toFixed(1).replace('.', ',')} pixels.`),
      h('div', { class: 'row' },
        h('button', { class: 'main', disabled: !fit?.court || count < minimum, onclick: attempt(async () => {
          await api(`videos/${video.id}/terrain`, { points: placed, save: true });
          toast(video.analysed ? 'Terrain enregistré. Relance l’analyse pour en tenir compte.' : 'Terrain enregistré.');
          go(video.id, 'analyse');
        }) }, 'Enregistrer le terrain'),
        count > 0 && h('button', { onclick: () => { for (const id in placed) delete placed[id]; skipped.clear(); fit = null; target = next(); changed(); } }, 'Tout effacer')),
      h('button', { onclick: () => load((instant + video.info.duration / 9) % Math.max(1, video.info.duration - 1)) }, 'Une autre image (joueur devant un repère)'),
      reuse && !count && h('button', { onclick: () => { Object.assign(placed, reuse.points); target = null; changed(); } }, `Reprendre les repères de « ${reuse.name} »`));
  }

  let reuse = null;
  load(instant);
  attempt(async () => {
    const [list, previous] = await Promise.all([api('reperes'), api(`videos/${video.id}/terrain/precedent`)]);
    ({ points: marks, minimum } = list);
    reuse = previous;
    target = Object.keys(placed).length ? null : next();
    draw();
  })();
  return {};
}
