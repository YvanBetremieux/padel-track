// Étape 3 : valider les points au clavier.
import { api, attempt, clock, COLORS, fill, h, nextPoints, number, OUTCOMES, toast } from './base.js';
import { clipBar, controls, matchStart, Player } from './player.js';

const OUTCOME_KEYS = { g: 'gagnant', d: 'directe', p: 'provoquee' };

export function pointsView(root, video, { refresh }) {
  const player = new Player(video);
  let points = [], quality = null, canUndo = false, sensitivity = 0, margins = null, learning = null, rhythm = null, current = null, busy = false;

  const list = h('div', { class: 'panel list' }), line = h('div', { class: 'timeline', role: 'group', 'aria-label': 'Points du match' });
  const cursor = h('b'), panel = h('div', { class: 'stack' }), summary = h('div', { class: 'panel stack' }), title = h('div', { class: 'row' });
  const clip = clipBar(player), where = h('span', {}, 'Couper ici');
  const scissors = h('button', { disabled: true, onclick: () => ACTIONS.c() }, where, h('kbd', {}, 'C'));
  const bar = controls(player, { bar: false, extra: scissors });
  const edge = (name, by, title, key) => h('button', { title, 'aria-label': title, onclick: () => stretch(name, by) }, `${by > 0 ? '+' : '−'} ${number(Math.abs(by), by % 1 ? 1 : 0)} s`, key && h('kbd', {}, key));
  const edges = h('div', { class: 'edges tools' },
    h('div', { class: 'row' }, h('span', { class: 'muted small' }, 'Début'), edge('start', 1, 'Ajoute 1 seconde avant le début du point'), edge('start', -0.5, 'Rogne une demi-seconde au début du point')),
    h('div', { class: 'row' }, h('span', { class: 'muted small' }, 'Fin'), edge('end', -0.5, 'Rogne une demi-seconde à la fin du point', 'R'), edge('end', 1, 'Ajoute 1 seconde après la fin du point', 'L')));
  const begin = matchStart(player, {
    key: 'M',
    hint: 'Ouvre le premier vrai point du match, puis clique : l’échauffement sera ignoré.',
    // Pendant qu'un point défile, c'est tout ce point qui ouvre le match, pas l'instant où l'on appuie.
    at: () => { const p = find(current), t = player.time; return p && t >= p.start - 0.1 && t <= p.end + 0.1 ? p.start : t; },
    done: async () => { player.forget(); await start(false); await refresh(); },
  });
  const slider = h('input', { type: 'range', min: -1, max: 1, step: 0.25, 'aria-label': 'Sensibilité de la découpe', onchange: () => cut({}) });
  const cut = attempt(async (change) => {
    accept(await api(`videos/${video.id}/decoupe`, { sensitivity: +slider.value, ...change }));
    open(points.find((p) => p.status === 'propose') ?? points[0]);
  });
  const around = h('div', { class: 'stack', style: { gap: '8px' } });
  function drawMargins() {
    if (!margins) return;
    const pick = (key, text) => h('label', { class: 'row small', style: { 'justify-content': 'space-between' } }, text,
      h('select', { onchange: (e) => cut({ [key]: +e.target.value }) },
        [...new Set([0, 1, 1.5, 2, 3, 4, 5, 7, 10, margins[key]])].sort((a, b) => a - b).map((n) => h('option', { value: n, selected: n === margins[key] }, `${String(n).replace('.', ',')} s`))));
    fill(around, pick('before', 'Avant l’engagement'), pick('after', 'Après le point'),
      h('p', { class: 'muted small' }, margins.sound ? 'Le son des frappes aide à trouver le début et la fin.' : 'Pas de son exploitable : la fin des points est moins sûre. Augmente la marge si des points sont coupés.'));
  }
  const lessons = h('div', { class: 'panel stack' });
  const following = h('div', { class: 'panel' });
  function drawFollowing() {
    const next = nextPoints(video, { refresh, main: !points.some((p) => p.status === 'propose') });
    following.hidden = !next;
    fill(following, next);
  }
  let waiting = null;
  const compared = (l) => [
    h('p', { class: 'muted small' }, `Corrections à faire sur tes ${l.points} points validés :`),
    h('div', { class: 'figures' }, [[l.before, 'sans apprentissage'], [l.after, 'avec']].map(([count, text]) => h('div', {}, h('b', {}, number(count)), h('span', { class: 'muted small' }, text)))),
  ];
  function drawLearning() {
    const l = learning;
    if (!l) return;
    const left = l.minimum - l.checked, todo = points.some((p) => p.status === 'propose');
    const say = (...text) => h('p', { class: 'muted small' }, ...text);
    fill(lessons, h('h3', {}, 'Apprentissage'),
      left > 0 ? [
        h('div', { class: 'bar', role: 'progressbar', 'aria-label': 'Points vérifiés', 'aria-valuenow': l.checked, 'aria-valuemax': l.minimum }, h('i', { style: { width: `${(100 * l.checked) / l.minimum}%` } })),
        say(`Encore ${left} point${left > 1 ? 's' : ''} à valider, tous matchs confondus, et il apprendra de tes corrections. Vérifie-les à la suite, sans en sauter.`),
      ] : l.busy ? say(`Il apprend de tes ${l.checked} points validés…`)
        : !l.points ? say('Il apprendra de tes corrections au prochain point validé.')
        : l.before === null ? say(`Seulement ${l.points} de tes ${l.checked} points validés peuvent servir : il en faut ${l.minimum}, dans des matchs analysés.`)
        : !l.ready ? [
          h('p', { class: 'small' }, 'Pas encore utilisé : il ne fait pas nettement mieux que la découpe normale.'),
          compared(l),
          say(`Rien ne change pour toi. Continue à valider : il réessaiera dans ${l.next} point${l.next > 1 ? 's' : ''}.`),
        ] : [
          compared(l),
          say('Chaque point est jugé sans avoir servi à apprendre.'),
          h('label', { class: 'check small' }, h('input', { type: 'checkbox', checked: l.on, onchange: (e) => cut({ learned: e.target.checked }) }), 'L’utiliser pour ce match'),
          l.on && l.used !== l.points && todo && h('button', { class: l.used ? '' : 'main', onclick: () => cut({}) }, 'Refaire la suite du match'),
          l.on && l.used > 0 && l.used !== l.points && say(`Découpe actuelle : apprise de ${l.used} points.`),
        ]);
    clearTimeout(waiting);
    if (l.busy) waiting = setTimeout(attempt(async () => { const data = await api(`videos/${video.id}/points`); if (!busy) accept(data); }), 1500);
  }
  root.append(h('div', { class: 'review' },
    h('div', { class: 'stack' }, summary, list, following),
    h('div', {}, title, player.el, clip.el, edges, bar, line, begin.el, panel),
    h('div', { class: 'stack' },
      h('div', { class: 'panel' }, player.radar),
      h('div', { class: 'panel stack' }, h('h3', {}, 'Découpe automatique'),
        h('div', { class: 'row small muted', style: { 'justify-content': 'space-between' } }, h('span', {}, 'Séparer plus'), h('span', {}, 'Garder plus')), slider, around,
        h('p', { class: 'muted small' }, 'Deux points dans un extrait : vers « Séparer ». Points coupés ou manquants : vers « Garder ». Ceux déjà validés ou modifiés ne changent pas.')),
      lessons)));

  const find = (id) => points.find((p) => p.id === id);
  const accept = (data) => { ({ points, quality, can_undo: canUndo, sensitivity, margins, learning } = data); slider.value = sensitivity; drawMargins(); drawLearning(); drawFollowing(); draw(); };

  function open(point, play = true) {
    current = point?.id ?? null;
    if (point) player.show(point.start, point.end, true); else player.show();
    if (play && point) player.play();
    draw();
    list.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
  }

  const send = attempt(async (action, body = {}, follow = true) => {
    if (busy) return;
    busy = true;
    try {
      const at = player.time, before = find(current), count = points.length;
      const data = await api(`videos/${video.id}/points/${action}`, body);
      if (['flip', 'swap', 'undo', 'split', 'merge', 'add'].includes(action)) player.forget();
      accept(data);
      if (!follow) return;
      if (action === 'stretch') return replay(before, find(before?.id), body.edge);
      const shown = find(data.show) ?? (action === 'undo' ? find(before?.id) ?? points.find((p) => p.end > at) : null);
      // Même point, mêmes bornes : ne pas relancer la lecture depuis le début.
      if (shown && shown.id === before?.id && shown.start === before.start && shown.end === before.end) return;
      open(shown);
      if (action === 'set' && points.length > count) toast(`L’extrait contenait un autre point : je l’ai ajouté juste ${'end' in body ? 'après' : 'avant'}.`);
      if (action === 'split') toast('Coupé en deux. Voici le premier, le second suit dans la liste.');
      if (action === 'set' && shown) player.seek('end' in body ? Math.max(shown.start, shown.end - 1.5) : shown.start);
    } finally { busy = false; }
  });

  /** Le point vient de changer de longueur : la boucle le suit, et on revoit l'endroit de la coupe. */
  function replay(before, point, side) {
    if (!point || point.id !== current) return;
    player.range = { start: point.start, end: point.end, loop: true };
    const seam = Math.min(before.end, point.end), t = player.time;
    // Déjà près de la fin : la lecture continue dans ce qui vient d'être ajouté, même après plusieurs appuis.
    if (side === 'start') player.seek(point.start);
    else if (t < seam - 5 || t > point.end - 0.3) player.seek(Math.max(point.start, seam - 1.5));
    player.play();
  }
  // Les appuis rapprochés s'ajoutent, au lieu d'être perdus pendant l'envoi du précédent.
  let turn = Promise.resolve();
  const stretch = (name, by) => { const id = current; if (id) turn = turn.then(() => send('stretch', { id, edge: name, by })); };

  const move = (step) => {
    const index = points.findIndex((p) => p.id === current);
    const target = index >= 0 ? points[index + step] : step > 0 ? points.find((p) => p.start > player.time) : points.findLast((p) => p.end < player.time);
    if (target) open(target);
  };
  const choose = (key, value) => { const p = find(current); if (p) send('set', { id: p.id, [key]: p[key] === value ? null : value }); };
  const validate = async () => {
    await turn;
    const index = points.findIndex((p) => p.id === current);
    if (index < 0) return;
    await send('validate', { id: current }, false);
    const todo = (p) => p.status === 'propose';
    open(points.slice(index + 1).find(todo) ?? points.find(todo) ?? points[index]);
  };
  /** Les deux adversaires de celui qui commet une faute provoquée : l'un d'eux l'a provoquée. */
  const forcers = (p) => (p?.outcome === 'provoquee' && p.player ? (p.player <= 2 ? [3, 4] : [1, 2]) : []);
  const force = (rank) => { const n = forcers(find(current))[rank]; if (n) choose('forced_by', n); };
  const on = (action, extra = {}) => () => current && send(action, { id: current, ...extra });

  const ACTIONS = {
    Enter: validate,
    ' ': () => player.toggle(),
    ArrowLeft: (e) => player.seek(player.time - (e.shiftKey ? 0.1 : 1)),
    ArrowRight: (e) => player.seek(player.time + (e.shiftKey ? 0.1 : 1)),
    ArrowUp: () => move(-1),
    ArrowDown: () => move(1),
    i: () => current && send('set', { id: current, start: +player.time.toFixed(2) }),
    o: () => current && send('set', { id: current, end: +player.time.toFixed(2) }),
    c: () => current && send('split', { id: current, at: +player.time.toFixed(2) }),
    l: () => stretch('end', 1),
    r: () => stretch('end', -0.5),
    f: on('merge'),
    a: () => send('add', { at: +player.time.toFixed(2) }),
    m: () => begin.here(),
    Backspace: on('delete'),
    Delete: on('delete'),
    z: () => canUndo && send('undo'),
    x: on('flip'),
    j: on('swap', { side: 'near' }),
    k: on('swap', { side: 'far' }),
  };
  const keys = (e) => {
    if (e.target.matches('input[type=text], select, textarea') || e.altKey || ((e.metaKey || e.ctrlKey) && e.key !== 'z')) return;
    // Sur un clavier français, les chiffres demandent Maj : on lit la touche physique.
    const digit = e.code.match(/^(?:Digit|Numpad)([1-6])$/)?.[1], key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const action = digit > 4 ? () => force(digit - 5) : digit ? () => choose('player', +digit) : OUTCOME_KEYS[key] ? () => choose('outcome', OUTCOME_KEYS[key]) : ACTIONS[key];
    if (!action || (e.repeat && !key.startsWith('Arrow'))) return;
    e.preventDefault();
    if (document.activeElement !== document.body) document.activeElement.blur(); // sinon Espace réactive le dernier bouton cliqué
    action(e);
  };
  addEventListener('keydown', keys);

  line.addEventListener('click', (e) => {
    const box = line.getBoundingClientRect(), t = ((e.clientX - box.left) / box.width) * video.info.duration;
    const near = points.find((p) => t >= p.start && t <= p.end);
    if (near) return open(near);
    open(null);
    player.seek(t);
    player.play();
  });
  const onTime = player.onTime;
  player.onTime = (t) => { onTime(t); cursor.style.left = `${(100 * t) / video.info.duration}%`;
    const p = find(current), inside = p && t > p.start + 0.5 && t < p.end - 0.5, text = inside ? `Couper à ${clock(t, true)}` : 'Couper ici';
    if (where.textContent !== text) where.textContent = text;
    if (scissors.disabled === !!inside) scissors.disabled = !inside;
  };

  const tool = (label, key, action, disabled) => h('button', { disabled, onclick: action }, label, h('kbd', {}, key));

  /** Ce qu'on sait du point dans la liste : le joueur, et dessous l'issue. Sinon sa durée. */
  function tag(p, names) {
    const issue = p.forced_by ? `Provoquée par ${names[p.forced_by - 1]}` : OUTCOMES[p.outcome];
    return h('span', { class: 'tag', title: issue },
      p.player && h('span', { style: { color: COLORS[p.player] } }, names[p.player - 1]),
      issue && h('span', { class: 'muted small' }, issue),
      !p.player && !issue && h('span', { class: 'muted' }, `${number(p.end - p.start)} s`));
  }

  function draw() {
    const point = find(current), index = points.indexOf(point), names = video.players;
    const valid = points.filter((p) => p.status === 'valide').length;
    fill(summary, 
      h('h2', {}, `${valid} validés sur ${points.length}`),
      quality && h('p', { class: 'muted small' }, `Découpe automatique, mesurée jusqu’à ${clock(quality.jusqua)} : ${quality.trouves} sur ${quality.vrais} trouvés, ${quality.manques} manqué${quality.manques > 1 ? 's' : ''}, ${quality.en_trop} en trop.`));
    fill(list, ...points.map((p, i) => h('button', { 'aria-current': p === point && 'true', onclick: () => open(p) },
      h('span', { class: 'muted' }, i + 1), h('span', {}, clock(p.start)),
      tag(p, names),
      h('i', { class: `dot ${p.status === 'valide' ? 'ok' : ''}`, title: p.status === 'valide' ? 'Validé' : 'À vérifier' }))));
    if (!points.length) fill(list, h('p', { class: 'muted', style: { padding: '16px' } }, video.match_start ? `Aucun point trouvé après le début du match (${clock(video.match_start)}). Si l’analyse s’arrête avant, relance-la dans l’onglet Analyse.` : 'Aucun point trouvé. Pousse la découpe vers « Garder plus », ou ajoute-les avec la touche A.'));
    fill(line, cursor, h('i', { class: 'before', title: 'Avant le début du match', style: { left: 0, width: `${(100 * video.match_start) / video.info.duration}%` } }), ...points.map((p) => h('i', { class: `${p.status === 'valide' ? 'ok' : ''} ${p === point ? 'on' : ''}`,
      style: { left: `${(100 * p.start) / video.info.duration}%`, width: `${(100 * (p.end - p.start)) / video.info.duration}%` } })));
    fill(title, h('h2', {}, point ? `Point ${index + 1}` : 'Lecture libre'),
      h('span', { class: 'muted' }, point ? `${clock(point.start, true)} à ${clock(point.end, true)}, ${number(point.end - point.start, 1)} s` : 'Appuie sur A pour ajouter un point ici.'));
    title.style.marginBottom = '10px';
    clip.show(point, rhythm);
    edges.hidden = !point;

    const none = !point;
    panel.style.marginTop = '10px';
    fill(panel, 
      h('div', { class: 'stack', style: { gap: '8px' } },
        h('span', { class: 'muted small' }, 'Qui joue la dernière balle ? Pour une faute, directe ou provoquée, celui qui la rate.'),
        h('div', { class: 'choices' }, names.map((name, i) => h('button', { disabled: none, style: { '--c': COLORS[i + 1] }, 'aria-pressed': String(point?.player === i + 1), onclick: () => choose('player', i + 1) },
          h('span', { class: 'who' }, name), h('kbd', {}, i + 1)))),
        h('div', { class: 'choices three' }, Object.entries(OUTCOME_KEYS).map(([key, value]) => h('button', { disabled: none, 'aria-pressed': String(point?.outcome === value), onclick: () => choose('outcome', value) },
          h('span', {}, OUTCOMES[value]), h('kbd', {}, key.toUpperCase())))),
        point?.outcome === 'provoquee' && h('span', { class: 'muted small' }, point.player ? 'Provoquée par quel adversaire ? Facultatif.' : 'Choisis d’abord qui rate la balle, puis qui a provoqué la faute.'),
        forcers(point).length > 0 && h('div', { class: 'choices two' }, forcers(point).map((n, rank) => h('button', { style: { '--c': COLORS[n] }, 'aria-pressed': String(point.forced_by === n), onclick: () => choose('forced_by', n) },
          h('span', { class: 'who' }, names[n - 1]), h('kbd', {}, rank + 5)))),
        h('div', { class: 'row' },
          h('button', { class: 'main', disabled: none, onclick: validate }, point?.status === 'valide' ? 'Validé, point suivant' : 'Valider et passer au suivant', h('kbd', {}, 'Entrée')),
          tool('Supprimer', '⌫', on('delete'), none), tool('Annuler', 'Z', () => send('undo'), !canUndo))),
      h('div', { class: 'row tools' },
        tool('Début ici', 'I', ACTIONS.i, none), tool('Fin ici', 'O', ACTIONS.o, none),
        tool('Fusionner avec le suivant', 'F', ACTIONS.f, none || index === points.length - 1), tool('Ajouter un point ici', 'A', ACTIONS.a, false)),
      h('div', { class: 'row tools' },
        h('span', { class: 'muted small' }, 'Mauvais joueurs ?'),
        tool('Changement de côté à partir d’ici', 'X', ACTIONS.x, none), tool('Inverser les 2 proches', 'J', ACTIONS.j, none), tool('Inverser les 2 opposés', 'K', ACTIONS.k, none)),
      h('p', { class: 'muted small' }, h('kbd', {}, 'Espace'), ' lecture, ', h('kbd', {}, '←'), ' ', h('kbd', {}, '→'), ' 1 s (avec Maj : 0,1 s), ', h('kbd', {}, '↑'), ' ', h('kbd', {}, '↓'), ' point précédent ou suivant. Sous la vidéo, la barre du point : la courbe est la vitesse des joueurs, les traits sont les frappes. Deux échanges y sont séparés par un creux.'));
  }

  const start = attempt(async (play = true) => { rhythm = await api(`videos/${video.id}/rythme`); accept(await api(`videos/${video.id}/points`)); open(points.find((p) => p.status === 'propose') ?? points[0], play); });
  // Seulement quand une analyse démarre ou s'arrête : redessiner à chaque seconde fermerait le menu ouvert.
  let before = null;
  const changed = () => { const now = JSON.stringify([video.ahead, video.jobs.map((j) => [j.id, j.status])]), yes = now !== before; before = now; return yes; };
  /** De nouveaux points sont là : ils s'ajoutent à la liste, sans déranger celui qu'on est en train de vérifier. */
  let stale = false;
  const arrive = attempt(async () => {
    if (busy) return;
    const waiting = !points.some((p) => p.status === 'propose'), count = points.length;
    const [data, pace] = await Promise.all([api(`videos/${video.id}/points`), api(`videos/${video.id}/rythme`)]);
    if (busy) return; // une correction est partie entre-temps : sa réponse est plus récente
    stale = false;
    rhythm = pace;
    player.forget();
    accept(data);
    if (current ? !find(current) : !count) open(points.find((p) => p.status === 'propose') ?? points[0], false);
    const fresh = points.length - count;
    if (waiting && fresh > 0) toast(`${fresh} nouveau${fresh > 1 ? 'x' : ''} point${fresh > 1 ? 's' : ''} à valider.`);
  });
  draw();
  start();
  return {
    update: (_, finished) => {
      if (changed()) drawFollowing();
      stale ||= finished.includes('analyse') || video.points.propose + video.points.valide !== points.length;
      if (stale) arrive();
    },
    destroy: () => { clearTimeout(waiting); removeEventListener('keydown', keys); player.destroy(); },
  };
}
