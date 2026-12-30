// Étape 3 : valider les points au clavier.
import { api, attempt, clock, fill, h, LET, listing, nextPoints, number, tap, toast } from './base.js';
import { ballPanel } from './ball.js';
import { edited, outbox, turns } from './edits.js';
import { clipBar, controls, matchLine, matchStart, Player } from './player.js';
import { board, doubts, lines, questions, recap } from './score.js';
import { blamed, forcers, pressed, replayed, verdict, verdictKey, winner, winning } from './verdict.js';

export function pointsView(root, video, { refresh, go }) {
  const player = new Player(video);
  let points = [], quality = null, score = null, canUndo = false, ball = null, winners = null, faults = null, sensitivity = 0, margins = null, learning = null, rhythm = null, aside = null, current = null, gone = false;
  let version = 0; // monte à chaque correction : ce qui a été lu avant n'est plus à jour

  const list = h('div', { class: 'panel list' }), rows = listing(list);
  const panel = h('div', { class: 'stack' }), summary = h('div', { class: 'panel stack' }), title = h('div', { class: 'row' }), match = h('div');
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
    checked: (t) => points.filter((p) => p.status === 'valide' && p.end <= t).length,
    done: async () => { player.forget(); await start(false); await refresh(); },
  });
  const slider = h('input', { type: 'range', min: -1, max: 1, step: 0.25, 'aria-label': 'Sensibilité de la découpe', onchange: () => cut({}) });
  const cut = (change) => later(async () => {
    await box.sent();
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
  const tracking = ballPanel(video, { refresh });
  const lessons = h('div', { class: 'panel stack' });
  const following = h('div', { class: 'panel' });
  function drawFollowing() {
    const next = nextPoints(video, { refresh, main: !points.some((p) => p.status === 'propose') });
    following.hidden = !next;
    fill(following, next);
  }
  let waiting = null;
  /** Ce que l'apprentissage apporte, en mots, d'après des points qui n'ont pas servi à apprendre. */
  const gain = (l) => (l.sorts
    ? `Il écarte les passages qui ressemblent à ceux que tu supprimes. Sur ce que tu as déjà vérifié, il aurait retiré ${l.sorts.removed} des ${l.sorts.extra} passages en trop, ${l.sorts.lost ? `et ${l.sorts.lost} vrai${l.sorts.lost > 1 ? 's' : ''} point${l.sorts.lost > 1 ? 's' : ''} sur ${l.points}` : 'sans perdre un seul vrai point'}.`
    : `Il découpe d’après tes corrections. Sur tes ${l.points} points validés, il t’en aurait laissé ${number(l.after)} à faire au lieu de ${number(l.before)}.`);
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
        : !l.ready ? say('Il n’aide pas encore sur tes matchs, donc la découpe normale reste. Rien à faire de ton côté : il réessaie tout seul pendant que tu valides.')
        : [
          say(gain(l)),
          h('label', { class: 'check small' }, h('input', { type: 'checkbox', checked: l.on, onchange: (e) => cut({ learned: e.target.checked }) }), 'L’utiliser pour ce match'),
          l.on && l.used !== l.points && todo && h('button', { class: l.used ? '' : 'main', onclick: () => cut({}) }, 'Refaire la suite du match'),
          l.on && l.used > 0 && l.used !== l.points && say(`Découpe actuelle : apprise de ${l.used} points.`),
        ],
      l.checked > 0 && h('details', { class: 'small' }, h('summary', {}, 'Aider à améliorer la découpe'),
        say('Enregistre un petit fichier avec la position des joueurs et de la balle, l’instant des frappes et tes corrections, pour tous tes matchs analysés. Il ne contient ni image, ni son, ni nom, et ne part nulle part : c’est toi qui choisis de le donner.'),
        h('a', { class: 'button', href: '/api/mesures.zip' }, 'Enregistrer mes mesures')));
    clearTimeout(waiting);
    if (l.busy) waiting = setTimeout(attempt(async () => { const was = version, data = await api(`videos/${video.id}/points`); if (!gone && was === version) accept(data); }), 1500);
  }
  const find = (id) => points.find((p) => p.id === id);
  let given = null; // le doute dont la réponse est en route
  const check = doubts(() => video.players, {
    visit: (a) => visit(a), redraw: () => draw(), missing: 'place la vidéo à son début et appuie sur A',
    // Le doute suivant dépend de la réponse : il s'affiche quand le score est refait.
    act: (what, a) => {
      if (given === a) return; // appuyer deux fois ne répond qu'une fois
      const change = { add: ['add', { at: a.span?.[0], end: a.span?.[1] }], nothing: ['nothing', { at: a.t }], drop: ['delete', { id: a.id }], first: ['first', { id: a.id }] }[what];
      if (change) { given = a; send(...change, false).then(() => { given = null; }); }
      // Une réponse à un doute confirme, même si c'est ce qui était déjà noté.
      else soon(say)({ id: a.id, ...{ keep: { sure: true }, let: { outcome: LET }, team0: { winner: 0, sure: true }, team1: { winner: 1, sure: true }, game0: { ends: 0 }, game1: { ends: 1 } }[what] });
    },
    longer: () => tooShort(),
    nth: (id) => points.indexOf(find(id)) + 1,
    choice: (a, choose) => find(a.id) && winning(find(a.id), video.players, { choose, now: score.points[a.id] }),
  });
  const accept = (data) => { ({ points, quality, score, can_undo: canUndo, ball, sensitivity, margins, learning, aside, winners, faults } = data); version += 1; points = box.over(points); canUndo ||= box.busy; check.set(score); slider.value = sensitivity; drawMargins(); drawLearning(); drawFollowing(); tracking.draw(ball, points.length, winners, faults); draw(); };

  // Les réponses se voient à la touche et partent derrière. Ce qui change la liste elle-même attend son tour.
  const turn = turns(), { later, soon } = turn;
  const box = outbox(video, {
    arrived: (data) => { if (gone) return; accept(data); if (check.on) check.follow(); },
    lost: async () => { const data = await api(`videos/${video.id}/points`); if (!gone) accept(data); },
  });
  const quick = (action, body) => {
    const edit = { action, ...body };
    points = edited(points, edit);
    canUndo = true;
    version += 1;
    box.add(edit);
  };
  const say = (body) => { quick('set', body); draw(); };

  // Un clip coupé trop tôt ne dit pas qui gagne : on l'allonge, d'un côté ou de l'autre, sans quitter la question.
  const MORE = 3; // secondes ajoutées à chaque fois
  const beside = (p, edge) => points[points.indexOf(p) + (edge === 'end' ? 1 : -1)];
  const room = (p, edge) => (edge === 'end' ? (beside(p, edge)?.start ?? video.info.duration) - p.end : p.start - (beside(p, edge)?.end ?? video.match_start));
  /** Allonge le clip, ou le réunit avec son voisin quand il le touche déjà. */
  const longer = (edge) => {
    const id = current, joined = id && room(find(id), edge) < 0.05; // ce que disait le bouton au moment de l'appui
    later(() => {
      const p = find(id), other = p && beside(p, edge);
      if (!p || current !== id || (joined && !other)) return;
      if (joined) return request('merge', { id: edge === 'end' ? id : other.id }, true, edge);
      if (room(p, edge) >= 0.05) return request('stretch', { id, edge, by: MORE });
    });
  };
  const tooShort = () => {
    const p = find(current);
    const button = (edge, key, more, join) => {
      const touching = room(p, edge) < 0.05;
      return (!touching || beside(p, edge)) && h('button', { onclick: () => longer(edge), title: touching ? 'Les deux clips se touchent' : `Ajoute ${MORE} secondes` }, touching ? join : more, h('kbd', {}, key));
    };
    return p && h('div', { class: 'row small' }, h('span', { class: 'muted' }, 'Clip trop court ?'),
      button('start', 'I', 'Voir avant', 'Réunir avec le précédent'), button('end', 'L', 'Voir la suite', 'Réunir avec le suivant'));
  };

  /** Les questions en cours : points passés, et combien ont eu leur réponse. */
  let asking = null;
  const unanswered = (p) => p && winner(p) === null && ![LET, 'double_faute'].includes(p.outcome); // pas encore répondu, même si la réponse n'est pas encore partie
  const asked = () => [...score.ask.games, ...(asking?.games ? [] : score.ask.points)].filter((id) => !asking?.skipped.has(id) && unanswered(find(id)));
  /** Passe à la question suivante : le point se lit depuis son début. */
  function ask() {
    const point = find(asked()[0]);
    if (!point && box.busy) { // plus rien à demander, sauf si le score, une fois refait, hésite encore
      draw();
      return box.sent().then(() => { if (asking && !gone) ask(); });
    }
    asking.now = point?.id;
    if (!point) {
      const done = asking?.answered;
      asking = null;
      if (done) toast(score.ask.games.length ? 'C’est noté.' : 'C’est noté. Tous les jeux ont leur gagnant.');
      return draw();
    }
    open(point);
  }
  const startAsking = () => { asking = { skipped: new Set(), answered: 0, games: score.ask.games.length > 0 }; ask(); };
  function question(point) {
    const left = asked().length, game = score.games.findIndex((g) => g.clips.at(-1) === point.id);
    return h('div', { class: 'asking stack', style: { gap: '8px' } },
      h('b', {}, asking.games && game >= 0 ? `Qui gagne ce point ? C’est le dernier du jeu ${game + 1}.` : 'Qui gagne ce point ?'),
      winning(point, video.players, { choose, now: score.points[point.id] }),
      tooShort(),
      h('div', { class: 'row small' }, h('span', { class: 'muted grow' }, left ? `Encore ${left} question${left > 1 ? 's' : ''}. Z pour revenir sur une réponse.` : 'C’est noté, je refais le score…'),
        replayed(point, choose),
        h('button', { onclick: () => { asking.skipped.add(current); ask(); } }, 'Je ne sais pas'),
        h('button', { onclick: () => send('first', { id: current }), title: 'Elle est réunie au point qui suit, noté « 2e balle »' }, 'Seulement la première balle'),
        h('button', { onclick: remove }, 'Ce n’est pas un point'),
        h('button', { onclick: () => { asking = null; draw(); } }, 'Arrêter')));
  }

  // Deux partenaires habillés pareil : après un changement de côté, le logiciel demande s'il ne les a pas pris l'un pour l'autre.
  let naming = null;
  const pair = (team) => video.players.slice(2 * team - 2, 2 * team);
  const unsure = () => points.flatMap((p) => [1, 2].filter((team) => p.doubt & team).map((team) => ({ id: p.id, team, at: p.start })))[0];
  const startNaming = () => { naming = unsure(); player.showMarks(); open(find(naming.id)); };
  const named = (right) => {
    const { id, team } = naming;
    return send(right ? 'names' : 'swap', right ? { id, team } : { id, team, onward: true }, false).then(() => {
      naming = null;
      draw();
      toast(right ? 'C’est noté.' : `${pair(team).join(' et ')} échangés à partir d’ici.`);
    });
  };
  const nameCard = () => h('div', { class: 'asking stack', style: { gap: '8px' } },
    h('b', {}, `${pair(naming.team).join(' et ')} : chaque prénom est-il au-dessus de la bonne personne ?`),
    h('span', { class: 'muted small' }, 'Les équipes viennent de changer de côté, et leurs tenues se ressemblent. Ta réponse vaut pour la suite du match.'),
    h('div', { class: 'choices two' },
      h('button', { onclick: () => named(true) }, h('span', {}, 'Oui, c’est bon'), h('kbd', {}, 'O')),
      h('button', { onclick: () => named(false) }, h('span', {}, 'Non, les échanger'), h('kbd', {}, 'N'))),
    h('div', { class: 'row small' }, h('span', { class: 'muted grow' }, 'Tu peux regarder le point entier avant de répondre.'), h('button', { onclick: () => { naming = null; draw(); } }, 'Plus tard')));
  /** Échange deux partenaires, d'ici à la fin ou sur ce point seulement. */
  const scope = h('select', { 'aria-label': 'Où échanger les prénoms' }, h('option', { value: 'on' }, 'à partir d’ici'), h('option', { value: '' }, 'sur ce point'));
  const exchange = (team) => () => {
    const p = find(current), onward = !!scope.value;
    if (p) send('swap', { id: p.id, team, onward }).then(() => toast(`${pair(team).join(' et ')} échangés ${onward ? `à partir de ${clock(p.start)}` : 'sur ce point'}. Z pour annuler.`));
  };

  function open(point, play = true) {
    placing = null;
    if (naming && point?.id !== naming.id) naming = null;
    current = point?.id ?? null;
    if (point) player.show(point.start, point.end, true); else player.show();
    if (play && point) player.play();
    draw();
    list.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
  }

  /** A : un point commence ici. Si cet instant est déjà dans un point, on demande ce qui était voulu. */
  let placing = null;
  const holding = (t) => points.find((p) => t >= p.start && t < p.end);
  const add = () => {
    const t = +player.time.toFixed(2), p = holding(t);
    if (!p) return send('add', { at: t }).then(() => { const made = find(current); if (made) toast(`Point ajouté de ${clock(made.start)} à ${clock(made.end)}. Tire sur son bord, dans la barre du match, pour le rallonger.`); });
    placing = { id: p.id, at: t };
    draw();
  };
  const begins = () => { const { id, at } = placing; placing = null; send('split', { id, at }); };
  /** Va juste après ce point, en lecture libre : de quoi trouver le début du point oublié. */
  const beyond = () => {
    const p = find(placing.id), next = points[points.indexOf(p) + 1], room = (next?.start ?? video.info.duration) - p.end;
    if (room < 1) return toast('Le point suivant commence tout de suite après : il n’y a pas de place entre les deux.', true);
    check.quit();
    open(null, false);
    player.seek(p.end + 0.05);
    line.reveal(p.end, Math.min(next?.start ?? p.end, p.end + 60));
    player.play();
  };
  const placeCard = () => { const p = find(placing.id), n = points.indexOf(p) + 1; return p && h('div', { class: 'asking stack', style: { gap: '8px' } },
    h('b', {}, `${clock(placing.at)} est déjà dans le point ${n}, qui va de ${clock(p.start)} à ${clock(p.end)}.`),
    h('div', { class: 'choices two' },
      h('button', { disabled: !(placing.at > p.start + 0.5 && placing.at < p.end - 0.5), title: 'Le point est coupé en deux à cet instant', ...tap(begins) }, h('span', {}, `Un autre point commence à ${clock(placing.at)}`), h('kbd', {}, 'C')),
      h('button', tap(beyond), h('span', {}, `Le point oublié est après, aller à ${clock(p.end)}`), h('kbd', {}, 'A'))),
    h('div', { class: 'row small' }, h('span', { class: 'muted grow' }, 'Pour viser juste, glisse dans la barre du match sous la vidéo : + et − la resserrent et l’élargissent.'), h('button', { onclick: ACTIONS.Escape }, 'Fermer'))); };

  const send = (...args) => later(() => request(...args));
  async function request(action, body = {}, follow = true, side = body.edge) {
    version += 1;
    try {
      await box.sent();
      const at = player.time, before = find(current), count = points.length;
      const data = await api(`videos/${video.id}/points/${action}`, body);
      if (['flip', 'swap', 'undo', 'split', 'merge', 'first', 'add'].includes(action)) player.forget();
      if (action === 'merge' && data.show !== current) { // réuni avec le précédent : c'est lui qui reste
        if (asking?.now === current) asking.now = data.show;
        current = data.show;
        check.moved(current);
      }
      accept(data);
      if (action === 'add' && body.end) toast('Extrait ajouté à la liste.');
      if (!follow) return;
      if (side) return replay(before, find(current), side); // allongé ou réuni : la lecture montre ce qui vient d'être ajouté
      const shown = find(data.show) ?? (action === 'undo' ? find(before?.id) ?? points.find((p) => p.end > at) : null);
      // Même point, mêmes bornes : ne pas relancer la lecture depuis le début.
      if (shown && shown.id === before?.id && shown.start === before.start && shown.end === before.end) return;
      open(shown);
      if (action === 'set' && points.length > count) toast(`L’extrait contenait un autre point : je l’ai ajouté juste ${'end' in body ? 'après' : 'avant'}.`);
      if (action === 'split') toast('Coupé en deux. Voici le premier, le second suit dans la liste.');
      if (action === 'set' && shown) player.seek('end' in body ? Math.max(shown.start, shown.end - 1.5) : shown.start);
    } finally { if (check.on && !['stretch', 'merge'].includes(action)) check.follow(action === 'undo'); }
  }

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
  const stretch = (name, by) => current && send('stretch', { id: current, edge: name, by });

  const move = (step) => {
    const index = points.findIndex((p) => p.id === current);
    const target = index >= 0 ? points[index + step] : step > 0 ? points.find((p) => p.start > player.time) : points.findLast((p) => p.end < player.time);
    if (target) { check.quit(); open(target); }
  };
  const answer = (key, value) => {
    const p = find(current), now = score?.points[p?.id];
    if (!p) return;
    const waiting = asking && (asking.now === p.id || asked().includes(p.id));
    const answered = () => { asking.answered += 1; ask(); };
    if (waiting && key === 'winner' && winner(p) === value) return answered(); // déjà noté, par exemple dans le clip réuni : c'est confirmé
    const body = { id: p.id, [key]: p[key] === value ? null : value };
    if (body.outcome === 'double_faute' && !p.player && now?.server && now.sure_server) body.player = now.server; // c'est lui qui la commet
    const guess = body.outcome && !waiting && !check.on && blamed(p, now, video.players, key, value);
    if (guess) body.player = guess;
    if (key === 'winner' && winner(p) === value) { if (p.player && p.outcome) return; body.winner = null; }
    quick('set', body);
    if (waiting && !unanswered(find(p.id))) return answered();
    draw();
  };
  const choose = soon(answer);
  /** Va là où le score cloche : dans l'extrait, ou à l'instant où il manque un point. */
  const visit = (a) => { if (a.id && find(a.id)) return open(find(a.id)); open(null); player.seek(Math.max(0, a.t - 3)); player.play(); };
  const validate = soon(() => {
    const index = points.findIndex((p) => p.id === current);
    if (index < 0) return;
    quick('validate', { id: current });
    const todo = (p) => p.status === 'propose';
    open(points.slice(index + 1).find(todo) ?? points.find(todo) ?? points[index]);
  });
  const remove = soon(() => {
    const index = points.findIndex((p) => p.id === current);
    if (index < 0) return;
    if (check.on) return send('delete', { id: current }); // le doute suivant dépend du score refait
    quick('delete', { id: current });
    if (asking) ask(); else open(points[index] ?? points[index - 1]);
  });
  const force = soon((rank) => { const n = forcers(find(current))[rank]; if (n) answer('forced_by', n); });
  const fault = soon(() => { const p = find(current); if (p && p.outcome !== 'double_faute') say({ id: p.id, first_fault: !p.first_fault }); });
  const on = (action, extra = {}) => () => current && send(action, { id: current, ...extra });

  const ACTIONS = {
    Enter: validate,
    ' ': () => player.toggle(),
    ArrowLeft: (e) => player.seek(player.time - (e.shiftKey ? 0.1 : 1)),
    ArrowRight: (e) => player.seek(player.time + (e.shiftKey ? 0.1 : 1)),
    ArrowUp: () => move(-1),
    ArrowDown: () => move(1),
    i: () => current && (edges.hidden ? longer('start') : send('set', { id: current, start: +player.time.toFixed(2) })),
    o: () => current && send('set', { id: current, end: +player.time.toFixed(2) }),
    c: () => (placing ? begins() : current && send('split', { id: current, at: +player.time.toFixed(2) })),
    l: () => (edges.hidden ? longer('end') : stretch('end', 1)),
    r: () => stretch('end', -0.5),
    f: on('merge'),
    a: () => (placing ? beyond() : add()),
    Escape: () => { if (placing) { placing = null; draw(); } },
    m: () => begin.here(),
    Backspace: remove,
    Delete: remove,
    z: () => canUndo && send('undo'),
    x: on('flip'),
    v: () => player.mute(),
    j: exchange(1),
    k: exchange(2),
  };
  const keys = (e) => {
    const hit = pressed(e), key = hit?.key;
    // Pendant une question, les bornes du point sont cachées : leurs touches ne les changent pas en douce.
    const cut = edges.hidden && ['o', 'r'].includes(key);
    const during = naming && ({ o: () => named(true), n: () => named(false) }[key] ?? ([' ', 'v', 'z'].includes(key) || key?.startsWith('Arrow') ? ACTIONS[key] : () => {}));
    const action = hit && (during || (check.key(key) ?? verdictKey(hit, { choose, force, fault }) ?? (cut ? null : ACTIONS[key])));
    if (!action || (e.repeat && !key.startsWith('Arrow'))) return;
    e.preventDefault();
    if (document.activeElement !== document.body) document.activeElement.blur(); // sinon Espace réactive le dernier bouton cliqué
    action(e);
  };
  addEventListener('keydown', keys);

  const line = matchLine(player, {
    pick: (t) => {
      const near = points.find((p) => t >= p.start && t <= p.end);
      check.quit();
      if (near) return open(near);
      open(null, false);
      player.seek(t);
    },
    free: () => { check.quit(); open(null, false); },
    edge: (side, t) => current && send('set', { id: current, [side]: t }),
  });
  root.append(h('div', { class: 'review' },
    h('div', { class: 'stack' }, summary, list, following),
    h('div', {}, title, player.el, clip.el, edges, bar, line.el, begin.el, panel),
    h('div', { class: 'stack' },
      h('div', { class: 'panel' }, player.radar),
      tracking.el,
      video.by_hand ? h('div', { class: 'panel stack' }, h('h3', {}, 'Découpé à la main'),
        h('p', { class: 'muted small' }, 'Le logiciel n’ajoute plus de points à ce match.'),
        h('div', {}, h('button', { onclick: () => go(video.id, 'decoupe') }, 'Continuer à découper')))
      : h('div', { class: 'panel stack' }, h('h3', {}, 'Découpe automatique'),
        h('div', { class: 'row small muted', style: { 'justify-content': 'space-between' } }, h('span', {}, 'Séparer plus'), h('span', {}, 'Garder plus')), slider, around,
        h('p', { class: 'muted small' }, 'Deux points dans un extrait : vers « Séparer ». Points coupés ou manquants : vers « Garder ». Ceux déjà validés ou modifiés ne changent pas.')),
      !video.by_hand && lessons)), match);
  const onTime = player.onTime;
  player.onTime = (t) => { onTime(t);
    const p = find(current), inside = p && t > p.start + 0.5 && t < p.end - 0.5, text = inside ? `Couper à ${clock(t, true)}` : 'Couper ici';
    if (where.textContent !== text) where.textContent = text;
    if (scissors.disabled === !!inside) scissors.disabled = !inside;
  };

  const shownBy = (team) => later(async () => { const data = await api(`videos/${video.id}/tableau`, { team }); if (!gone) { accept(data); draw(); } });
  /** Depuis le tableau du bas : montre ce point, et remonte à la vidéo. */
  const visitGame = (id) => { check.quit(); asking = null; open(find(id)); title.scrollIntoView({ block: 'start', behavior: 'smooth' }); };
  const tool = (label, key, action, disabled) => h('button', { disabled, onclick: action }, label, h('kbd', {}, key));

  function draw() {
    const point = find(current), index = points.indexOf(point), names = video.players;
    const valid = points.filter((p) => p.status === 'valide').length;
    // Points notés un par un : ce qui fausse leur score passe avant les jeux pas encore notés.
    const noted = valid > 0 && !!score?.alerts.some((a) => !a.settled);
    const steps = [score && !asking && !check.on && !naming && questions(score, startAsking, noted), score && !asking && !naming && check.brief(noted)];
    fill(summary,
      h('h2', {}, `${valid} validés sur ${points.length}`),
      aside && h('div', { class: 'stack small', style: { gap: '6px' } },
        h('p', { class: 'warn' }, `${aside.count > 1 ? `${aside.count} points validés ne comptent plus` : '1 point validé ne compte plus'} : le début du match est réglé à ${clock(video.match_start)}.`),
        h('div', {}, h('button', { onclick: () => begin.save(aside.back) }, aside.count > 1 ? 'Les reprendre' : 'Le reprendre'))),
      score && board(point ? score.points[point.id] : score.now, names),
      score?.games.length > 0 && h('div', {}, h('button', { class: 'link small', onclick: () => match.scrollIntoView({ block: 'end', behavior: 'smooth' }) }, 'Voir le score de tout le match')),
      !asking && !check.on && !naming && unsure() && h('div', { class: 'stack small', style: { gap: '6px' } },
        h('p', { class: 'warn' }, `À partir de ${clock(unsure().at)}, j’ai pu confondre ${pair(unsure().team).join(' et ')} : leurs tenues se ressemblent.`),
        h('div', {}, h('button', { onclick: startNaming }, 'Vérifier les prénoms'))),
      ...(noted ? steps.reverse() : steps),
      quality && h('p', { class: 'muted small' }, `Découpe automatique, mesurée jusqu’à ${clock(quality.jusqua)} : ${quality.trouves} sur ${quality.vrais} trouvés, ${quality.manques} manqué${quality.manques > 1 ? 's' : ''}, ${quality.en_trop} en trop.`));
    rows(points.length ? lines(points, point, score, names, (id) => { check.quit(); open(find(id)); }, check.about) : [['vide', String(video.match_start), () => h('p', { class: 'muted', style: { padding: '16px' } }, video.match_start ? `Aucun point trouvé après le début du match (${clock(video.match_start)}). Si l’analyse s’arrête avant, relance-la dans l’onglet Analyse.` : 'Aucun point trouvé. Pousse la découpe vers « Garder plus », ou ajoute-les avec la touche A.')]]);
    line.draw(points, point, { pace: rhythm, edit: !(check.on || naming || (asking && point)) });
    fill(match, score && recap(score, point, points, names, { open: visitGame, set: (change) => send('set', { id: point.id, ...change }), place: (opens) => send('game', { id: point.id, opens }), side: shownBy }));
    fill(title, h('h2', {}, point ? `Point ${index + 1}` : 'Lecture libre'),
      h('span', { class: 'muted' }, point ? `${clock(point.start, true)} à ${clock(point.end, true)}, ${number(point.end - point.start, 1)} s` : 'Place-toi au début d’un point oublié, dans la barre du match, puis appuie sur A.'));
    title.style.marginBottom = '10px';
    clip.show(point, rhythm);
    const answering = check.on || naming || (asking && point);
    edges.hidden = !point || answering;
    begin.el.hidden = !!answering;

    const none = !point;
    panel.style.marginTop = '10px';
    if (answering) {
      fill(panel, placing && placeCard(), check.on ? check.card() : naming ? nameCard() : question(point));
      return panel.scrollIntoView({ block: 'nearest' });
    }
    fill(panel, 
      placing && placeCard(),
      h('div', { class: 'stack', style: { gap: '8px' } },
        verdict(point, names, { choose, fault, now: score?.points[point?.id] }),
        h('div', { class: 'row' },
          h('button', { class: 'main', disabled: none, ...tap(validate) }, point?.status === 'valide' ? 'Validé, point suivant' : 'Valider et passer au suivant', h('kbd', {}, 'Entrée')),
          tool('Supprimer', '⌫', remove, none), tool('Annuler', 'Z', () => send('undo'), !canUndo))),
      h('div', { class: 'row tools' },
        tool('Début ici', 'I', ACTIONS.i, none), tool('Fin ici', 'O', ACTIONS.o, none),
        tool('Fusionner avec le suivant', 'F', ACTIONS.f, none || index === points.length - 1), tool('Ajouter un point ici', 'A', ACTIONS.a, false)),
      h('div', { class: 'row tools' },
        h('span', { class: 'muted small' }, 'Prénoms inversés ?'),
        tool(`${names[0]} ↔ ${names[1]}`, 'J', ACTIONS.j, none), tool(`${names[2]} ↔ ${names[3]}`, 'K', ACTIONS.k, none), scope),
      h('div', { class: 'row tools' },
        h('span', { class: 'muted small' }, 'Équipes inversées ?'), tool('Changement de côté à partir d’ici', 'X', ACTIONS.x, none)),
      h('p', { class: 'muted small' }, h('kbd', {}, 'Espace'), ' lecture, ', h('kbd', {}, '←'), ' ', h('kbd', {}, '→'), ' 1 s (avec Maj : 0,1 s), ', h('kbd', {}, '↑'), ' ', h('kbd', {}, '↓'), ' point précédent ou suivant. Sous la vidéo, la barre du point : la courbe est la vitesse des joueurs, les traits sont les frappes, le vert est la balle suivie. Deux échanges y sont séparés par un creux.'));
  }

  const start = attempt(async (play = true) => { rhythm = await api(`videos/${video.id}/rythme`); accept(await api(`videos/${video.id}/points`)); open(points.find((p) => p.status === 'propose') ?? points[0], play); });
  // Seulement quand une analyse démarre ou s'arrête : redessiner à chaque seconde fermerait le menu ouvert.
  let before = null;
  const changed = () => { const now = JSON.stringify([video.ahead, video.jobs.map((j) => [j.id, j.status])]), yes = now !== before; before = now; return yes; };
  /** De nouveaux points sont là : ils s'ajoutent à la liste, sans déranger celui qu'on est en train de vérifier. */
  let stale = false;
  const arrive = attempt(async () => {
    if (turn.busy || box.busy) return;
    const was = version, waiting = !points.some((p) => p.status === 'propose'), count = points.length;
    const [data, pace] = await Promise.all([api(`videos/${video.id}/points`), api(`videos/${video.id}/rythme`)]);
    if (gone || was !== version) return; // une correction a été faite entre-temps : sa réponse est plus récente
    stale = false;
    rhythm = pace;
    player.forget();
    accept(data);
    if (current ? !find(current) : !count) open(points.find((p) => p.status === 'propose') ?? points[0], false);
    const fresh = points.length - count;
    if (waiting && fresh > 0) toast(`${fresh} nouveau${fresh > 1 ? 'x' : ''} point${fresh > 1 ? 's' : ''} à valider.`);
  });
  /** La balle vient d'être suivie dans un point de plus, ou le score affiché vient d'être lu : la page en profite, sans rien changer d'autre. */
  let shown = null;
  const follow = attempt(async () => {
    const now = ['balle', 'tableau'].map((kind) => video.jobs.find((j) => j.kind === kind)).map((job) => job && `${job.id} ${job.params.points ?? 0} ${job.status}`).join();
    if (now === shown) return;
    if (shown === null) { shown = now; return; }
    if (turn.busy || box.busy) return; // au prochain passage
    const was = version;
    const [data, pace] = await Promise.all([api(`videos/${video.id}/points`), api(`videos/${video.id}/rythme`)]);
    if (gone || was !== version) return;
    shown = now;
    ({ ball, winners, faults, score } = data);
    check.set(score);
    rhythm = pace;
    player.balls.clear();
    tracking.draw(ball, points.length, winners, faults);
    draw();
    clip.show(find(current), rhythm);
  });
  follow();
  draw();
  start();
  return {
    update: (_, finished) => {
      if (changed()) { drawFollowing(); tracking.draw(ball, points.length, winners, faults); }
      follow();
      stale ||= finished.includes('analyse') || video.points.propose + video.points.valide !== points.length;
      if (stale) arrive();
    },
    destroy: () => { gone = true; clearTimeout(waiting); removeEventListener('keydown', keys); player.destroy(); return turn.later(() => {}).then(box.sent); },
  };
}
