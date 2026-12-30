// Découper soi-même, en regardant : une touche au service, une à la fin du point. Ni terrain ni analyse.
import { api, attempt, clock, COLORS, fill, h, LET, listing, nameFields, number, tap, toast } from './base.js';
import { edited, outbox, turns } from './edits.js';
import { matchLine, Player, sound } from './player.js';
import { board, doubts, lines, recap } from './score.js';
import { blamed, forcers, pressed, verdict, verdictKey, winner, winning } from './verdict.js';

const REACTION = 0.4; // secondes entre ce qu'on voit et l'appui, à compter à la vitesse de lecture
const SPEEDS = { pause: ['Entre les points', [1, 1.5, 2, 3, 4], 2], jeu: ['Pendant les points', [0.5, 1, 1.25, 1.5, 2], 1] };
const speed = (key) => +(localStorage.getItem(`vitesse-${key}`) ?? SPEEDS[key][2]);

export function handView(root, video, { refresh, go }) {
  const player = new Player(video), { media } = player;
  player.overlay = false;
  let points = [], score = null, canUndo = false, begun = null, target = null, missed = false, gone = false; // missed : première balle ratée, dans le point en cours

  const match = h('div'), title = h('div', { class: 'row title' }), panel = h('div', { class: 'stack' }), summary = h('div', { class: 'panel stack' }), list = h('div', { class: 'panel list' }), rows = listing(list);
  const line = matchLine(player, { pick: (t) => player.seek(t) });
  const label = h('span', { class: 'muted' }), button = h('button', { 'aria-label': 'Lecture ou pause', onclick: () => player.toggle() }, '▶'), since = h('span', { class: 'muted' });
  const people = h('div', { class: 'panel stack' }, h('h3', {}, 'Joueurs'),
    nameFields(video, () => draw()).map((input, i) => h('div', { class: 'person', style: { '--c': COLORS[i + 1] } }, input)),
    h('p', { class: 'muted small' }, 'Les deux premiers jouent ensemble, les deux autres aussi.'));
  const back = h('div', { class: 'panel stack' });
  root.append(h('div', { class: 'review hand' },
    h('div', { class: 'stack' }, summary, list, people, back),
    h('div', {}, title, player.el, h('div', { class: 'controls' }, button, label, h('span', { class: 'grow' }), sound(player),
      Object.entries(SPEEDS).map(([key, [name, values]]) => h('label', { class: 'row small' }, name,
        h('select', { onchange: (e) => localStorage.setItem(`vitesse-${key}`, e.target.value) },
          values.map((v) => h('option', { value: v, selected: v === speed(key) }, `${String(v).replace('.', ',')}×`)))))),
    line.el, panel)), match);

  const find = (id) => points.find((p) => p.id === id);
  const guess = (p) => p.status === 'propose' && !p.manual; // proposé par le logiciel, vérifié par personne
  const reached = () => Math.max(video.match_start, ...points.filter((p) => !guess(p)).map((p) => p.end));
  const check = doubts(() => video.players, {
    visit: (a) => { if (find(a.id)) return open(find(a.id)); target = null; player.seek(Math.max(0, a.t - 3)); draw(); }, redraw: () => draw(), missing: 'clique sur « Arrêter », puis découpe-le',
    // La découpe à la main ajoute elle-même une seconde de chaque côté.
    act: (what, a) => answered({ add: ['cut', { start: a.span?.[0] + 1, end: a.span?.[1] - 1 }], nothing: ['nothing', { at: a.t }], drop: ['delete', { id: a.id }], first: ['first', { id: a.id }], keep: ['set', { id: a.id, sure: true }], let: ['set', { id: a.id, outcome: LET }], team0: ['set', { id: a.id, winner: 0, sure: true }], team1: ['set', { id: a.id, winner: 1, sure: true }], game0: ['set', { id: a.id, ends: 0 }], game1: ['set', { id: a.id, ends: 1 }] }[what]),
    choice: (a, choose) => find(a.id) && winning(find(a.id), video.players, { choose, now: score.points[a.id] }),
    nth: (id) => points.indexOf(find(id)) + 1,
  });
  const answered = ([action, body]) => push(async () => { accept(await edit(action, body)); check.follow(); });
  const accept = (data) => { if (gone) return; ({ points, score, can_undo: canUndo } = data); points = box.over(points); canUndo ||= box.busy; check.set(score); if (!find(target)) target = null; draw(); };

  // Les appuis se suivent vite, et la vidéo continue. Une réponse se voit à la touche et part derrière ;
  // ce qui change la liste elle-même attend la réponse du logiciel, et ce qu'on tape ensuite attend aussi : rien n'est perdu.
  const { later: push, soon } = turns();
  const box = outbox(video, { arrived: (data) => { accept(data); check.follow(); }, lost: async () => accept(await api(`videos/${video.id}/points`)) });
  const edit = async (action, body = {}) => { await box.sent(); return api(`videos/${video.id}/points/${action}`, body); };
  const quick = (action, body) => {
    const one = { action, id: target, ...body };
    points = edited(points, one);
    canUndo = true;
    box.add(one);
    if (!find(target)) target = null;
    draw();
  };

  const enable = (on) => push(async () => {
    await box.sent();
    Object.assign(video, await api(`videos/${video.id}/main`, { on }));
    if (!on) return go(video.id, 'points');
    accept(await api(`videos/${video.id}/points`));
    player.seek(reached());
    player.play();
    await refresh();
  });

  function begin() {
    check.quit();
    begun = Math.max(0, player.time - REACTION * media.playbackRate);
    missed = false;
    player.play();
    draw();
  }
  function finish(extra = {}) {
    const end = player.time - REACTION * media.playbackRate;
    // Revenu en arrière, ou appuyé deux fois : c'est le service qu'on replace.
    if (end < begun + 0.3) return begin();
    const cut = { start: begun, end, ...(missed && { first_fault: true }), ...extra };
    begun = target = null;
    draw();
    push(async () => {
      const data = await edit('cut', cut);
      target = data.show;
      accept(data);
    });
  }
  const cancel = () => { begun = null; draw(); };
  const choose = (key, value) => (begun !== null ? finish({ [key]: value }) : answer(key, value));
  const answer = soon((key, value) => {
    const p = find(target), same = key === 'winner' ? winner(p) === value : p?.[key] === value;
    if (!p || (key === 'winner' && same && p.player && p.outcome)) return;
    const player = !same && !check.on && blamed(p, score.points[p.id], video.players, key, value);
    quick('set', { ...(player && { player }), [key]: same ? null : value });
  });
  const force = (rank) => begun === null && remember(rank);
  const remember = soon((rank) => { const p = find(target), n = forcers(p)[rank]; if (n) quick('set', { forced_by: p.forced_by === n ? null : n }); });
  /** Pendant le point, note la première balle ratée sans l'arrêter. Après, sur le dernier point. */
  const fault = () => {
    if (begun !== null) { missed = !missed; return draw(); }
    second();
  };
  const second = soon(() => { const p = find(target); if (p && p.outcome !== 'double_faute') quick('set', { first_fault: !p.first_fault }); });
  const remove = soon(() => { if (find(target)) quick('delete'); });
  const change = (action, extra = {}) => () => push(async () => { if (find(target)) { accept(await edit(action, { id: target, ...extra })); check.follow(); } });

  function open(point) {
    if (!point) return;
    begun = null;
    target = point.id;
    player.seek(point.start);
    player.play();
    draw();
  }
  const move = (step) => { check.quit(); const i = points.indexOf(find(target)); open(i < 0 ? points.at(-1) : points[i + step]); };
  const resume = () => { check.quit(); cancel(); target = points.at(-1)?.id ?? null; player.seek(reached()); player.play(); draw(); };

  const ACTIONS = {
    Enter: () => (begun === null ? begin() : finish()),
    ' ': () => player.toggle(),
    ArrowLeft: (e) => player.seek(player.time - (e.shiftKey ? 1 : 5)),
    ArrowRight: (e) => player.seek(player.time + (e.shiftKey ? 1 : 5)),
    ArrowUp: () => move(-1),
    ArrowDown: () => move(1),
    Escape: cancel,
    Backspace: () => (begun === null ? remove() : cancel()),
    v: () => player.mute(),
    z: () => (begun === null ? push(async () => { if (canUndo) { accept(await edit('undo')); check.follow(true); } }) : cancel()),
    l: change('stretch', { edge: 'end', by: 1 }),
    r: change('stretch', { edge: 'end', by: -0.5 }),
  };
  ACTIONS.Delete = ACTIONS.Backspace;
  const keys = (e) => {
    const hit = pressed(e), action = hit && (video.by_hand ? (begun === null && check.key(hit.key)) || (verdictKey(hit, { choose, force, fault }) ?? ACTIONS[hit.key]) : hit.key === 'Enter' && (() => enable(true)));
    if (!action || (e.repeat && !hit.key.startsWith('Arrow'))) return;
    e.preventDefault();
    if (document.activeElement !== document.body) document.activeElement.blur(); // sinon Entrée réactive le dernier bouton cliqué
    action(e);
  };
  addEventListener('keydown', keys);

  const onTime = player.onTime;
  player.onTime = (t) => {
    onTime(t);
    const text = `${clock(t)} / ${clock(video.info.duration)}`, icon = media.paused ? '▶' : '❚❚';
    if (label.textContent !== text) label.textContent = text;
    if (button.textContent !== icon) button.textContent = icon;
    const playing = begun !== null || points.some((p) => t >= p.start && t < p.end), rate = speed(playing ? 'jeu' : 'pause');
    if (media.playbackRate !== rate) media.playbackRate = rate;
    const length = begun === null ? '' : t < begun ? 'Tu es revenu avant le service : appuie sur Entrée pour le replacer.' : `${number(t - begun)} s`;
    if (since.textContent !== length) since.textContent = length;
  };

  const tool = (text, key, action, disabled) => h('button', { disabled, onclick: action }, text, h('kbd', {}, key));

  function draw() {
    const hand = !!video.by_hand, live = begun !== null, point = find(target), names = video.players, todo = points.filter((p) => p.status !== 'valide').length;
    fill(summary, h('h2', {}, `${points.length} point${points.length > 1 ? 's' : ''}`),
      hand && score && board(live || !point ? score.now : score.points[point.id], names),
      hand && score && !live && check.brief(),
      hand && points.length > 0 && [
        h('p', { class: 'muted small' }, `Découpé jusqu’à ${clock(reached())} sur ${clock(video.info.duration)}.`),
        h('div', {}, h('button', { onclick: resume }, 'Reprendre là'))],
      hand && todo > 0 && h('p', { class: 'muted small' }, `${todo} ${todo > 1 ? 'retouchés mais pas validés' : 'retouché mais pas validé'} : à vérifier dans l’onglet Points.`));
    rows(lines(points, point, score, names, (id) => { check.quit(); open(find(id)); }, check.about));
    list.hidden = !points.length;
    list.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
    back.hidden = !(hand && video.analysed);
    fill(back, h('p', { class: 'muted small' }, 'Les points que tu as découpés restent, le logiciel propose les autres.'),
      h('div', {}, h('button', { onclick: () => enable(false) }, 'Revenir à la découpe automatique')));
    line.draw(points, point);
    const correct = (action, body) => push(async () => accept(await edit(action, { id: point.id, ...body })));
    fill(match, hand && score && !live && recap(score, point, points, names, { open: (id) => { check.quit(); open(find(id)); title.scrollIntoView({ block: 'start', behavior: 'smooth' }); }, set: (now) => correct('set', now), place: (opens) => correct('game', { opens }) }));
    player.el.classList.toggle('live', live);

    if (!hand) {
      const guesses = points.filter(guess).length, kept = points.length - guesses;
      fill(title, h('h2', {}, 'Découper moi-même'));
      return fill(panel, h('div', { class: 'panel stack' },
        h('p', {}, 'Tu regardes le match et tu appuies sur ', h('kbd', {}, 'Entrée'), ' au service, puis à la fin du point. Il n’y a ni terrain ni analyse à faire.'),
        guesses > 0 && h('p', { class: 'muted' }, `${guesses > 1 ? `Les ${guesses} points proposés par le logiciel et pas encore vérifiés seront retirés` : 'Le point proposé par le logiciel et pas encore vérifié sera retiré'}. Tu pourras revenir à la découpe automatique.`),
        kept > 0 && h('p', { class: 'muted' }, `${kept > 1 ? `Tes ${kept} points validés ou retouchés restent` : 'Ton point validé ou retouché reste'}, et tu reprends juste après.`),
        h('div', {}, h('button', { class: 'main', onclick: () => enable(true) }, 'Commencer', h('kbd', {}, 'Entrée')))));
    }
    fill(title, h('h2', {}, live ? 'Point en cours' : point ? `Point ${points.indexOf(point) + 1}` : 'Entre deux points'),
      live ? since : point && h('span', { class: 'muted' }, `${clock(point.start, true)} à ${clock(point.end, true)}, ${number(point.end - point.start, 1)} s`));
    if (check.on && !live) {
      fill(panel, check.card());
      return panel.scrollIntoView({ block: 'nearest' });
    }
    fill(panel,
      h('div', { class: 'row' },
        h('button', { class: 'main big', ...tap(ACTIONS.Enter) }, live ? 'Le point est fini' : 'Le point commence', h('kbd', {}, 'Entrée')),
        h('span', { class: 'muted small' }, live ? 'Une touche d’équipe, de joueur ou d’issue finit aussi le point, et le note en même temps. B n’arrête pas le point.' : 'Appuie au moment du service. Je garde 1 seconde avant, et 1 après la fin.')),
      h('div', { class: 'stack', style: { gap: '8px' } }, verdict(live ? { first_fault: missed } : point, names, { off: !live && !point, choose, fault, now: live ? null : score?.points[point?.id] })),
      h('div', { class: 'row tools' },
        live ? tool('Annuler ce début', 'Z', cancel) : tool('Annuler', 'Z', ACTIONS.z, !canUndo),
        tool('Supprimer', '⌫', remove, live || !point),
        tool('Fin − 0,5 s', 'R', ACTIONS.r, live || !point), tool('Fin + 1 s', 'L', ACTIONS.l, live || !point)),
      h('p', { class: 'muted small' }, h('kbd', {}, 'Espace'), ' lecture, ', h('kbd', {}, '←'), ' ', h('kbd', {}, '→'), ' 5 s (avec Maj : 1 s), ', h('kbd', {}, '↑'), ' ', h('kbd', {}, '↓'),
        ' revoir un point. Pour en refaire un, reviens avant son service et recommence : il est remplacé.'));
  }

  const load = attempt(async () => accept(await api(`videos/${video.id}/points`)));
  draw();
  load().then(() => { target = null; player.seek(reached()); draw(); });
  return {
    update: (_, finished) => { if (finished.includes('analyse')) push(load); },
    destroy: () => { gone = true; removeEventListener('keydown', keys); player.destroy(); return push(() => {}).then(box.sent); },
  };
}
