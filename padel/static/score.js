// Score : tableau d'affichage, serveur, corrections, et endroits où le compte ne tombe pas juste.
import { attempt, clock, COLORS, h, LET, tap } from './base.js';
import { tag } from './verdict.js';

export const teams = (names) => [`${names[0]} et ${names[1]}`, `${names[2]} et ${names[3]}`];
const s = (n) => (n > 1 ? 's' : '');

/** Le tableau : une ligne par équipe, avec les sets, les jeux et les points. « ? » quand on n'en est pas sûr. */
export function board(now, names) {
  if (!now?.call) return null;
  const side = now.server ? Math.floor((now.server - 1) / 2) : -1, games = now.sure_games ?? now.sure;
  return h('div', { class: 'board', role: 'group', 'aria-label': 'Score' }, [0, 1].map((i) => h('div', {},
    h('span', { class: 'team' }, [2 * i, 2 * i + 1].map((n) => h('span', { class: n + 1 === now.server ? 'serves' : '', style: { '--c': COLORS[n + 1] } }, names[n]))),
    now.sets.map((set) => h('span', { class: 'muted' }, set[i])),
    h('b', {}, games ? now.games[i] : '?'),
    h('b', { class: side === i ? 'call on' : 'call' }, now.sure ? now.call[i] : '?'))));
}

/** Dans la liste : le score avant ce point, avec « ? » quand on n'en est pas sûr. */
function called(score, p) {
  const now = score?.points[p.id];
  return h('span', { class: 'muted small', title: now?.call && !now.sure && 'Le plus probable : avant ce point, il en manque un, il y en a un en trop, mal noté, ou sans gagnant.' }, now?.call ? `${now.call.join('-')}${now.sure ? '' : ' ?'}` : '');
}

/** Dans la liste : un titre au début de chaque jeu. */
function gameTitle(score, points, i, names) {
  const now = score?.points[points[i].id], before = score?.points[points[i - 1]?.id];
  if (!now?.call || (before?.call && before.game === now.game)) return null;
  return h('div', { class: 'game small' }, h('span', { class: 'grow' }, `Jeu ${now.game + 1}`, now.server && [', sert ', h('span', { style: { color: COLORS[now.server] } }, names[now.server - 1])]),
    (now.sure_games ?? now.sure) ? now.games.join('-') : '?');
}

/** Après le dernier point d'un jeu dont les notes ne donnent pas la fin. */
function trouble(score, points, i, explain) {
  const game = score?.points[points[i].id]?.game;
  if (!score?.games[game]?.odd || score.points[points[i + 1]?.id]?.game === game) return null;
  return h('button', { class: 'odd', onclick: () => explain(game) }, h('span', { class: 'warn small' }, `Le jeu ${game + 1} ne tombe pas juste.`), h('span', { class: 'small' }, 'Voir pourquoi'));
}

/**
 * Les lignes de la liste, avec ce qu'on lit dans chacune : une ligne qui n'a pas changé n'est pas refaite.
 * `open(id)` montre un point, `explain(jeu)` dit pourquoi ce jeu ne tombe pas juste.
 */
export const lines = (points, point, score, names, open, explain) => points.flatMap((p, i) => {
  const now = score?.points[p.id], title = gameTitle(score, points, i, names), odd = trouble(score, points, i, explain), valid = p.status === 'valide', here = p === point;
  const text = [i, p.start, p.end, p.player, p.outcome, p.forced_by, p.first_fault, p.winner, valid, here, now?.call, now?.sure, ...names].join('|');
  return [title && [`jeu ${p.id}`, title.textContent, () => title], [p.id, text, () => h('button', { 'aria-current': here && 'true', onclick: () => open(p.id) },
    h('span', { class: 'muted' }, i + 1), h('span', {}, clock(p.start)), tag(p, names), called(score, p),
    h('i', { class: `dot ${valid ? 'ok' : ''}`, title: valid ? 'Validé' : 'À vérifier' }))], odd && [`souci ${p.id}`, odd.textContent, () => odd]].filter(Boolean);
});

/** De quoi corriger le score à ce point. `set` reçoit { server } ou { score }. */
function fixing(point, score, names, set) {
  const now = score.points[point.id], seen = now.server ? `${names[now.server - 1]}${point.server ? '' : score.legible ? ', lu dans la vidéo' : ''}` : 'on ne sait pas';
  const parts = [h('label', { class: 'row small' }, 'Au service', h('select', { onchange: (e) => set({ server: +e.target.value || null }) },
    h('option', { value: '', selected: !point.server }, point.server ? 'Automatique' : seen),
    names.map((name, i) => h('option', { value: i + 1, selected: point.server === i + 1 }, name))))];
  if (now.call) {
    const tie = now.games[0] === 6 && now.games[1] === 6, calls = tie ? [...Array(16).keys()] : ['0', '15', '30', '40', 'Av.'];
    const from = (i) => (tie ? +now.call[i] : calls.indexOf(now.call[i]));
    const pick = (label, values, value) => h('select', { 'aria-label': label }, values.map((v, i) => h('option', { value: i, selected: i === value }, v)));
    const all = teams(names).map((team, i) => [pick(`Jeux de ${team}`, [0, 1, 2, 3, 4, 5, 6], now.games[i]), pick(`Points de ${team}`, calls, from(i))]);
    const value = (k) => all.map((pair) => +pair[k].value);
    parts.push(h('details', { class: 'small' }, h('summary', {}, point.score ? 'Score corrigé ici' : 'Corriger le score'),
      h('p', { class: 'muted' }, 'Le score au début de ce point. La suite est recomptée à partir de là.'),
      teams(names).map((team, i) => h('label', { class: 'row fix' }, h('span', { class: 'grow' }, team), all[i])),
      h('div', { class: 'row' }, h('button', { onclick: () => set({ score: { games: value(0), points: value(1) } }) }, 'Enregistrer'),
        point.score && h('button', { onclick: () => set({ score: null }) }, 'Enlever la correction'))));
  }
  return parts;
}

/** Les jeux de chaque set, puis celui qui se joue encore. */
function sets(score) {
  const out = [], now = score.now;
  for (const [i, g] of score.games.entries()) (out[g.set] ??= []).push({ ...g, rank: i });
  if (now?.clips.length) (out[now.sets.length] ??= []).push({ clips: now.clips, games: now.games, server: now.server, winner: null, sure: now.sure, rank: score.games.length });
  return out.filter(Boolean);
}

/** Le score que certains systèmes affichent dans l'image, une fois lu : ce qu'il apporte, et quelle équipe est sur sa première ligne. */
function shownScore(score, team, side) {
  const { tally } = score, seen = score.games.findLastIndex((g) => g.shown) + 1;
  if (!tally) return null;
  const text = tally.used ? `Le score affiché dans la vidéo est d’accord${seen > 1 ? ` jusqu’au jeu ${seen}` : seen ? ' sur le premier jeu' : ''}.`
    : tally.lost ? 'Un score est affiché dans la vidéo, mais je ne sais pas encore quelle équipe est sur sa première ligne.'
      : tally.team === -1 ? 'Un score est affiché dans la vidéo, mais tu as choisi de ne pas t’en servir.' : 'Le score affiché dans la vidéo ne colle pas avec les points : je ne m’en sers pas.';
  const option = (value, label) => h('option', { value, selected: value === (tally.auto ? '' : tally.team) }, label);
  return h('div', { class: 'row small shown' }, h('span', { class: tally.lost ? 'warn' : 'muted' }, text),
    h('label', { class: 'row' }, 'Sa première ligne (TEAM A)', h('select', { onchange: (e) => side(e.target.value === '' ? null : +e.target.value) },
      option('', tally.auto && tally.used ? `${team[tally.team]} (automatique)` : 'Automatique'), team.map((t, i) => option(i, t)), option(-1, 'Ne pas m’en servir'))));
}

/**
 * Tout le match en bas de page : un tableau par set, une colonne par jeu, et les points du jeu en cours. Un clic y mène.
 * `open(id)` montre un point, `set` corrige celui-ci, `place(vrai ou faux)` dit s'il commence un jeu ; null : au logiciel de voir.
 * `side(équipe)` dit laquelle est sur la première ligne du score affiché dans la vidéo.
 */
export function recap(score, point, points, names, { open, set, place, side }) {
  if (!score?.now?.call || !(score.games.length + score.now.clips.length)) return null;
  const all = sets(score), team = teams(names), here = point && score.points[point.id]?.game, find = (id) => points.find((p) => p.id === id);
  const game = all.flat().find((g) => g.rank === here), first = game?.clips[0] === point?.id;
  const column = (g) => h('button', { class: 'col', 'aria-current': g.rank === here && 'true', disabled: !g.clips.length, onclick: () => open(g.clips[0]),
    'aria-label': `Jeu ${g.rank + 1}, ${g.games.join('-')}`,
    title: [`Jeu ${g.rank + 1}`, g.start != null && `à ${clock(g.start)}`, g.server && `${names[g.server - 1]} sert`, g.winner === null ? 'pas fini' : `gagné par ${team[g.winner]}`, g.shown ? 'confirmé par le score affiché' : !g.sure && 'à confirmer'].filter(Boolean).join(', ') },
    h('span', { class: 'muted' }, g.rank + 1),
    [0, 1].map((i) => h('span', { class: g.winner === i ? 'won' : 'lost' }, g.games[i], g.winner === i && !g.sure && '?')));
  const chip = (id) => {
    const p = find(id), at = score.points[id], text = p?.outcome === LET ? 'À remettre' : !at.counts ? 'Non compté' : `${at.call.join('-')}${at.sure ? '' : ' ?'}`;
    return h('button', { 'aria-current': id === point?.id && 'true', class: at.counts && at.sure ? '' : 'muted', title: p && `Point ${points.indexOf(p) + 1}, à ${clock(p.start)}`, onclick: () => open(id) }, text);
  };
  return h('section', { class: 'panel stack recap' },
    h('div', { class: 'row' }, h('h3', { class: 'grow' }, 'Score du match'), h('span', { class: 'muted small' }, 'Clique sur un jeu pour y aller. « ? » : à confirmer.')),
    shownScore(score, team, side),
    h('div', { class: 'sets' }, all.map((games, i) => h('div', { class: 'set' },
      h('div', { class: 'who' }, h('b', { class: 'small' }, `Set ${i + 1}`), team.map((t) => h('span', { title: t }, t))),
      h('div', { class: 'cols' }, games.map(column))))),
    game && h('div', { class: 'stack one', style: { gap: '10px' } },
      h('div', { class: 'row' }, h('b', {}, `Jeu ${game.rank + 1}`),
        h('span', { class: 'muted small' }, [game.server && `${names[game.server - 1]} sert`, game.winner === null ? 'pas fini' : `gagné par ${team[game.winner]}`].filter(Boolean).join(', '))),
      h('div', { class: 'chips' }, game.clips.map(chip)),
      game.given && h('p', { class: 'muted small' }, `Le score affiché donne ce jeu à ${team[game.winner]}, alors que tes notes ne tombent pas juste : les joueurs ont dû compter autrement. Tes notes ne changent pas.`),
      h('div', { class: 'row small' }, h('span', { class: 'muted' }, 'Point dans le mauvais jeu ?'),
        first ? game.rank > 0 && h('button', { onclick: () => place(false) }, `Il finit le jeu ${game.rank}`) : h('button', { onclick: () => place(true) }, 'Un nouveau jeu commence à ce point'),
        point.opens !== null && h('button', { onclick: () => place(null) }, 'Remettre en automatique')),
      h('div', { class: 'row fixes' }, game.winner !== null && game.clips.length > 0 && h('label', { class: 'row small' }, 'Jeu gagné par', h('select', { onchange: (e) => set({ id: game.clips.at(-1), ends: e.target.value === '' ? null : +e.target.value }) },
        h('option', { value: '', selected: !game.said }, game.said ? 'Automatique' : `${team[game.winner]}${game.sure ? '' : ' ?'}`), team.map((t, i) => h('option', { value: i, selected: game.said && game.winner === i }, t)))),
        fixing(point, score, names, set))));
}

/** Ce qu'il faut encore demander pour connaître le score : d'abord qui gagne chaque jeu. `ask` commence les questions. */
export function questions(score, ask, noted) {
  const { games, points } = score.ask, total = score.games.length, first = games.length > 0 && !noted;
  if (!games.length && !points.length) return null;
  return h('div', { class: 'stack small', style: { gap: '6px' } },
    games.length > 0
      ? h('p', {}, `J’hésite sur le gagnant de ${games.length} jeu${games.length > 1 ? 'x' : ''} sur ${total}. Une question par jeu suffit : qui gagne son dernier point ?${noted ? ' Pas la peine si tu notes tous les points : tes notes y répondent.' : ''}`)
      : h('p', { class: 'muted' }, `${total > 1 ? `Les ${total} jeux ont leur gagnant. ` : total ? 'Le jeu a son gagnant. ' : ''}Dans les jeux, ${points.length} point${s(points.length)} reste${points.length > 1 ? 'nt' : ''} incertain${s(points.length)}.`),
    h('div', {}, h('button', { class: first ? 'main' : '', onclick: ask }, games.length ? `Répondre à ${games.length} question${s(games.length)}` : 'Lever les doutes')));
}

const AGAIN = 'Le même joueur ressert du même côté juste après : première balle ratée, ou point remis.';
const FIRST = 'L’extrait s’arrête juste après le service, et le même joueur ressert du même côté : sans doute une première balle ratée.';
const again = (a) => (a.first ? FIRST : AGAIN);

/**
 * Les endroits où le score doute, un à la fois. `visit` montre l'endroit, `act(quoi, doute)` applique une réponse
 * (add, nothing, drop, keep, let, first, game0 et game1 pour l'équipe qui a gagné le jeu), `names` rend les joueurs, `choice` dessine les deux équipes, `redraw` redessine la page,
 * `nth(id)` numérote un point comme dans la liste, `longer` rend les boutons qui allongent un clip trop court, `missing` dit comment ajouter soi-même un point oublié.
 */
export function doubts(names, { visit, act, choice, redraw, missing, longer, nth }) {
  let score = null, now = null, all = false, passed = [];
  const replays = (a) => a.id && !['deux', 'jeu'].includes(a.kind); // un extrait qui contient deux points se coupe d'abord
  const early = (a) => ['faux', 'double', 'premiere'].includes(a.kind); // peut n'être que la première balle du point suivant
  const id = (a) => `${a.kind} ${a.id ?? a.t}`, by = (a) => (a.winner === null || a.winner === undefined ? '' : `, gagné par ${teams(names())[a.winner]}`);
  // D'abord ce qui se corrige d'une touche, puis les extraits douteux, puis les points oubliés dont on ne voit aucune trace.
  const rank = (a) => (a.kind === 'faux' ? 1 : a.kind === 'oublie' && !a.span ? 2 : 0);
  const open = (every = all) => (score?.alerts ?? []).filter((a) => every || !a.settled).sort((a, b) => rank(a) - rank(b) || a.t - b.t);
  const left = () => open().filter((a) => !passed.includes(id(a)));
  /** Ce que donnent les notes de ce jeu, et ce qui les contredit. */
  const because = (a) => {
    const { odd, clips } = score.games[a.game] ?? {};
    if (!odd) return ''; // la réponse vient d'arriver, la question suivante la remplace
    const next = score.games[a.game + 1]?.server ?? score.now?.server, team = teams(names());
    if (odd.call) return `D’après tes notes, on est à ${odd.call.join('-')} après le point ${nth(odd.at)}. Mais ensuite, ${next ? `${names()[next - 1]} se met à servir` : 'un autre jeu commence'} : ce jeu est donc fini.`;
    const late = clips.slice(clips.indexOf(odd.at) + 1).map(nth), last = late.pop(), server = score.games[a.game].server;
    return `D’après tes notes, ${team[odd.winner]} gagnent ce jeu au point ${nth(odd.at)}${odd.golden ? ', au point en or' : ''}. Mais ${late.length ? `les points ${late.join(', ')} et ${last} sont` : `le point ${last} est`} encore dans ce jeu${server ? ` : ${names()[server - 1]} sert toujours` : ''}.${odd.golden && score.auto ? ' Si vous jouez avec les avantages, règle-le dans « Stats et clips ».' : ''}`;
  };
  const say = {
    jeu: (a) => [`Le jeu ${a.game + 1} ne tombe pas juste. Qui l’a gagné ?`, `${because(a)} Un point est mal noté, en trop ou oublié : si tu le trouves dans la liste, corrige-le. Sinon, dis-moi juste qui a gagné ce jeu, et la suite sera juste.`],
    oublie: (a) => ['Un point a-t-il été oublié ici ?', `Le compte tombe juste avec un point de plus${by(a)}.${a.span ? '' : ` Si tu le vois, ${missing}.`}`, a.span && ['Oui, l’ajouter', 'add'], [a.span ? 'Non, ce n’est pas un point' : 'Il ne manque rien ici', 'nothing']],
    faux: (a) => ['Est-ce un point ?', a.again ? again(a) : a.sure ? 'Je pense que non.' : 'Je ne suis pas sûr.', ['Oui, c’est un point', 'keep'], ['Non, le supprimer', 'drop']],
    double: (a) => ['Cet extrait est-il un nouveau point ?', a.again ? again(a) : 'Il répète peut-être le précédent.', ['Oui, c’est un nouveau point', 'keep'], ['Non, le supprimer', 'drop']],
    premiere: () => ['Est-ce vraiment une double faute ?', 'Le même joueur ressert du même côté juste après : ce n’était peut-être que la première balle.', ['Oui, c’en est une', 'keep'], ['Non, supprimer l’extrait', 'drop']],
    deux: (a) => ['Y a-t-il deux points dans cet extrait ?', `Si oui, place la vidéo entre les deux et coupe avec C, même si le premier a été remis${a.winner === null || a.winner === undefined ? '' : `. Le premier serait${by(a).slice(1)}`}.`],
    issue: (a) => ['Qui gagne ce point ?', a.turn ? `C’est le dernier du jeu. Juste après, ${names()[a.serves - 1]} sert, alors que c’était au tour de ${names()[a.turn - 1]} : le jeu est peut-être à l’autre équipe.` : 'Le jeu ne tombe pas juste avec ce qui est noté.'],
  };
  function show(a) {
    now = a ?? null;
    if (!now) { all = false; passed = []; return redraw(); }
    visit(now);
  }
  const next = () => { passed.push(id(now)); show(left()[0]); };
  const back = () => { const last = passed.pop(); show(open().find((a) => id(a) === last) ?? left()[0]); };
  const answer = (what) => async () => { await act(what, now); };
  const stop = () => { now = null; all = false; passed = []; redraw(); };
  return {
    get on() { return !!now; },
    /** Où en est le score. Un doute levé laisse la place au suivant. */
    set(value) { score = value; if (now) now = open(true).find((a) => id(a) === id(now)) ?? now; },
    follow(undone = false) { if (now && (undone || !open().some((a) => id(a) === id(now)))) show(left()[0]); },
    /** L'extrait en question vient d'être réuni avec un autre. */
    moved(to) { if (now) now = { ...now, id: to }; },
    /** Montre d'abord ce qui cloche dans ce jeu. */
    about(game) { all = false; passed = []; show(open().find((a) => a.game === game) ?? open(true).find((a) => a.game === game)); },
    quit() { if (now) { now = null; all = false; passed = []; } },
    /** Touches : O pour oui, N pour non, Entrée pour le suivant. Sans réponse à donner, O et N ne font rien. */
    key(key) {
      if (!now) return null;
      const [, , yes, no] = say[now.kind](now);
      if (now.kind === 'jeu' && 'ty'.includes(key)) return answer(`game${'ty'.indexOf(key)}`);
      if (now.kind === 'issue' && 'ty'.includes(key)) return answer(`team${'ty'.indexOf(key)}`);
      return key === 'Enter' ? next : key === 'o' && yes ? answer(yes[1]) : key === 'n' && no ? answer(no[1]) : key === 'e' && replays(now) ? answer('let') : key === 'b' && early(now) ? answer('first') : key === 'o' || key === 'n' ? () => {} : null;
    },
    /** Dans le résumé : une phrase et un bouton, quel que soit leur nombre. `noted` : les points sont notés un par un, c'est donc par là qu'on commence. */
    brief(noted = false) {
      const need = open(false).length, rest = open(true).length - need;
      if (now || !(need + rest)) return null;
      const start = (every) => () => { all = every; passed = []; show(left()[0]); };
      return h('div', { class: 'stack small', style: { gap: '6px' } },
        h('p', { class: need ? 'warn' : 'muted' }, need
          ? `${need} endroit${s(need)} ${need > 1 ? 'peuvent' : 'peut'} encore fausser le score.${score.ask.games.length && !noted ? ' Tes réponses en régleront une partie.' : ''}`
          : `${rest} extrait${s(rest)} douteux, sans effet sur le score des jeux.`),
        h('div', {}, h('button', { class: need && noted ? 'main' : '', onclick: start(!need) }, need ? `${need > 1 ? 'Les' : 'Le'} vérifier` : `${rest > 1 ? 'Les' : 'Le'} voir`)));
    },
    /** Sous la vidéo : la question en cours. */
    card() {
      const [ask, why, yes, no] = say[now.kind](now), replay = replays(now), first = early(now), answers = [yes, no, replay, first].filter(Boolean).length, count = left().filter((a) => id(a) !== id(now)).length + 1;
      return h('div', { class: 'asking stack', style: { gap: '8px' } },
        h('b', {}, ask), h('span', { class: 'muted small' }, why),
        now.kind === 'jeu' && h('div', { class: 'choices two' }, teams(names()).map((team, i) => h('button', tap(answer(`game${i}`)), h('span', {}, team), h('kbd', {}, 'TY'[i])))),
        now.kind === 'issue' && choice(now, (_, team) => answer(`team${team}`)()),
        answers > 0 && h('div', { class: answers === 3 ? 'choices three' : 'choices two' },
          first && h('button', { class: now.first || now.kind === 'premiere' ? 'guess' : '', title: 'Elle est réunie au point qui suit, noté « 2e balle »', ...tap(answer('first')) }, h('span', {}, 'Seulement la première balle'), h('kbd', {}, 'B')),
          yes && h('button', tap(answer(yes[1])), h('span', {}, yes[0]), h('kbd', {}, 'O')), no && h('button', tap(answer(no[1])), h('span', {}, no[0]), h('kbd', {}, 'N')),
          replay && h('button', tap(answer('let')), h('span', {}, 'Point à remettre'), h('kbd', {}, 'E'))),
        longer?.(),
        h('div', { class: 'row small' }, h('span', { class: 'muted grow' }, `${count > 1 ? `Encore ${count}` : 'C’est le dernier'}, à ${clock(now.t)}. Z pour annuler une réponse.`),
          passed.length > 0 && h('button', { onclick: back }, 'Précédent'), h('button', { onclick: next }, 'Suivant', h('kbd', {}, 'Entrée')), h('button', { onclick: stop }, 'Arrêter')));
    },
  };
}

/** Pour l'onglet des stats : jeux, règle à égalité, et service de chacun. */
export function games(stats, names, setGolden) {
  const { score } = stats, team = teams(names), served = stats.players.filter((p) => p.services);
  if (!score.games.length && !served.length) return null;
  /** Un gagnant dont on doute n'est pas annoncé comme un fait. */
  const taker = (g) => {
    if (g.likely < 0.6) return '?';
    const lost = g.server && !g.tie && Math.floor((g.server - 1) / 2) !== g.winner;
    return `${g.likely >= 0.95 ? '' : g.likely >= 0.8 ? 'sans doute ' : 'peut-être '}${team[g.winner]}${lost ? ' (break)' : ''}`;
  };
  const percent = (part, all) => (all ? `${Math.round((100 * part) / all)} %` : '');
  const rule = score.golden ? 'point en or' : 'avantages';
  return [
    h('div', { class: 'panel stack' }, h('h2', {}, 'Score'), h('div', {}, board(score.now, names)),
      h('label', { class: 'row small' }, 'À 40 partout', h('select', { onchange: attempt((e) => setGolden({ '': null, or: true, av: false }[e.target.value])) },
        h('option', { value: '', selected: score.auto }, `Automatique : ${rule}`),
        h('option', { value: 'av', selected: !score.auto && !score.golden }, 'Avantages'),
        h('option', { value: 'or', selected: !score.auto && score.golden }, 'Point en or'))),
      h('p', { class: 'muted small' }, `${score.legible ? 'Compté d’après tous les extraits, validés ou non, et contrôlé par les services : l’autre équipe sert dès qu’un jeu est fini.' : 'Compté d’après tous les extraits, validés ou non. Sans lire les services, un point oublié ne peut pas être repéré.'}${score.tally?.used ? ' Les jeux sont aussi vérifiés avec le score affiché dans la vidéo.' : ''}`)),
    score.games.length > 0 && h('div', { class: 'panel scroll' }, h('table', {},
      h('thead', {}, h('tr', {}, ['Au service', 'Jeu gagné par', 'Points joués', 'Jeux'].map((t) => h('th', { scope: 'col' }, t)))),
      h('tbody', {}, score.games.map((g) => h('tr', { style: { '--c': COLORS[g.server ?? 0] || 'transparent' } },
        h('td', {}, g.server ? names[g.server - 1] : ''), h('td', {}, taker(g)),
        h('td', {}, g.points), h('td', {}, g.sure ? g.games.join(' - ') : '?')))))),
    served.length > 0 && h('div', { class: 'panel scroll' }, h('table', {},
      h('thead', {}, h('tr', {}, ['Au service', 'Points joués', 'Points gagnés', stats.premieres_notees && 'Premières balles passées'].filter(Boolean).map((t) => h('th', { scope: 'col' }, t)))),
      h('tbody', {}, served.map((p) => h('tr', { style: { '--c': COLORS[p.player] } }, h('td', {}, p.name), h('td', {}, p.services),
        h('td', {}, `${p.services_gagnes}, soit ${percent(p.services_gagnes, p.services)}`),
        stats.premieres_notees && h('td', {}, percent(p.premieres, p.services))))))),
  ];
}
