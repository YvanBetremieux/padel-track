// Qui joue la dernière balle, et comment le point se finit : boutons, touches et résumé, partagés par les vues.
import { COLORS, h, LET, number, OUTCOMES } from './base.js';
import { teams } from './score.js';

export const OUTCOME_KEYS = { g: 'gagnant', d: 'directe', p: 'provoquee', s: 'double_faute' };

/** La première balle de service a-t-elle été ratée ? Toujours, avant une double faute. */
export const secondBall = (p) => !!p?.first_fault || p?.outcome === 'double_faute';

/** Les deux adversaires de celui qui commet une faute provoquée : l'un d'eux l'a provoquée. */
export const forcers = (p) => (p?.outcome === 'provoquee' && p.player ? (p.player <= 2 ? [3, 4] : [1, 2]) : []);

/** Touche appuyée, sauf dans un champ ou avec une touche du système. `digit` : de 1 à 6. */
export function pressed(e) {
  if (e.target.matches('input[type=text], select, textarea') || e.altKey || ((e.metaKey || e.ctrlKey) && e.key !== 'z')) return null;
  // Sur un clavier français, les chiffres demandent Maj : on lit la touche physique.
  return { digit: +(e.code.match(/^(?:Digit|Numpad)([1-6])$/)?.[1] ?? 0), key: e.key.length === 1 ? e.key.toLowerCase() : e.key };
}

/** Équipe qui gagne ce point, 0 ou 1, quand quelqu'un l'a dit. */
export function winner(p) {
  if (!(p?.player && p.outcome)) return p?.winner ?? null;
  const team = p.player <= 2 ? 0 : 1;
  return p.outcome === 'gagnant' ? team : 1 - team;
}

/** Ce que le logiciel propose : l'équipe, à quel point il y croit, et pourquoi. */
export function proposal(point, now, names) {
  if (!point || !now || winner(point) !== null || ['double_faute', LET].includes(point.outcome)) return null;
  const team = now.chance >= 0.5 ? 0 : 1, trust = Math.max(now.chance, 1 - now.chance), who = teams(names);
  const seen = { sol: (n) => `la balle a rebondi chez ${who[n]} sans revenir`, vitre: (n) => `la balle est sortie sans rebondir, jouée par ${who[n]}`, dehors: (n) => `la balle filait au-delà de la vitre du fond, jouée par ${who[n]}`, vol: (n) => `la balle est partie chez ${who[n]} et je l’ai perdue de vue` };
  const why = now.ball && `${seen[now.ball.how](now.ball.loser)}.`;
  if (trust < 0.6) return { team: null, text: ['Je ne sais pas.', why && ` Je vois seulement que ${why}`] };
  const say = trust >= 0.8 ? 'Je propose' : 'Peut-être';
  // La balle peut dire le contraire du score : dans ce cas, c'est le score qui l'emporte.
  return { team, text: [`${say} ${who[team]} : `, now.ball && now.ball.loser !== team ? why : 'c’est ce qui va le mieux avec le score.'] };
}

/** En cas de faute, celui des deux qui l'a sans doute faite. Il faut d'abord savoir, ou proposer, quelle équipe perd. */
export function culprit(point, now, names) {
  if (!point || !now?.faults || point.player || ['gagnant', 'double_faute', LET].includes(point.outcome)) return null;
  const won = winner(point) ?? proposal(point, now, names)?.team ?? null;
  if (won === null) return null;
  const [player, chance] = now.faults[1 - won], pair = won ? names.slice(0, 2) : names.slice(2);
  const say = chance < 0.6 ? `j’hésite entre ${pair.join(' et ')}` : `${chance >= 0.8 ? 'je propose' : 'peut-être'} ${names[player - 1]}`;
  if (point.outcome) return { player: chance < 0.6 ? null : player, text: `De qui ? ${say[0].toUpperCase()}${say.slice(1)}.` };
  return chance < 0.6 ? { player: null, text: `Si c’est une faute, ${say}.` } : { player, text: `Si c’est une faute, ${say} : D ou P la note avec son nom.` };
}

/** Le joueur proposé, à noter avec l'issue quand on dit que c'est une faute sans dire de qui. */
export const blamed = (point, now, names, key, value) => (key === 'outcome' && ['directe', 'provoquee'].includes(value) && culprit(point, now, names)?.player) || null;

/** Ce que fait cette touche si elle désigne un joueur, une issue ou un provoqueur. */
export function verdictKey({ digit, key }, { choose, force, fault }) {
  if (key === 'b') return fault;
  if (key === 'e') return () => choose('outcome', LET);
  if (key === 't' || key === 'y') return () => choose('winner', key === 't' ? 0 : 1);
  if (digit > 4) return () => force(digit - 5);
  if (digit) return () => choose('player', digit);
  return OUTCOME_KEYS[key] && (() => choose('outcome', OUTCOME_KEYS[key]));
}

/** Les deux équipes, celle que propose le logiciel en pointillés, et pourquoi. */
export function winning(point, names, { off = !point, choose, now = null }) {
  const won = winner(point), guess = proposal(point, now, names);
  return [
    h('div', { class: 'choices two' }, teams(names).map((team, i) => h('button', { disabled: off, class: guess?.team === i ? 'guess' : '', 'aria-pressed': String(won === i), onclick: () => choose('winner', i) },
      h('span', {}, team), h('kbd', {}, i ? 'Y' : 'T')))),
    guess && h('span', { class: 'muted small' }, guess.text),
  ];
}

export function verdict(point, names, { off = !point, choose, fault, now = null }) {
  const guess = culprit(point, now, names);
  return [
    h('span', { class: 'small' }, 'Qui gagne le point ?'),
    winning(point, names, { off, choose, now }),
    h('span', { class: 'muted small', style: { marginTop: '4px' } }, 'Pour les stats, si tu veux : qui joue la dernière balle ? Pour une faute, celui qui la rate ; pour une double faute, le serveur.'),
    h('div', { class: 'choices' }, names.map((name, i) => h('button', { disabled: off, class: guess?.player === i + 1 ? 'guess' : '', style: { '--c': COLORS[i + 1] }, 'aria-pressed': String(point?.player === i + 1), onclick: () => choose('player', i + 1) },
      h('span', { class: 'who' }, name), h('kbd', {}, i + 1)))),
    guess && h('span', { class: 'muted small' }, guess.text),
    h('div', { class: 'choices ends' }, Object.entries(OUTCOME_KEYS).map(([key, value]) => h('button', { disabled: off, 'aria-pressed': String(point?.outcome === value), onclick: () => choose('outcome', value) },
      h('span', {}, OUTCOMES[value]), h('kbd', {}, key.toUpperCase())))),
    point?.outcome === 'provoquee' && h('span', { class: 'muted small' }, point.player ? 'Provoquée par quel adversaire ? Facultatif.' : 'Choisis d’abord qui rate la balle, puis qui a provoqué la faute.'),
    forcers(point).length > 0 && h('div', { class: 'choices two' }, forcers(point).map((n, rank) => h('button', { style: { '--c': COLORS[n] }, 'aria-pressed': String(point.forced_by === n), onclick: () => choose('forced_by', n) },
      h('span', { class: 'who' }, names[n - 1]), h('kbd', {}, rank + 5)))),
    h('div', { class: 'choices ends' }, h('button', { disabled: off || point?.outcome === 'double_faute', title: 'Le point a commencé par un premier service raté. L’extrait montre la seconde balle.', 'aria-pressed': String(secondBall(point)), onclick: fault },
      h('span', {}, '1re balle ratée'), h('kbd', {}, 'B')), replayed(point, choose, off)),
  ];
}

/** Point à remettre : une balle d'un autre terrain, un doute sur une balle. */
export const replayed = (point, choose, off = !point) => h('button', { disabled: off, title: 'Le point est rejoué : il ne compte pour personne, et le même joueur ressert du même côté.', 'aria-pressed': String(point?.outcome === LET), onclick: () => choose('outcome', LET) },
  h('span', {}, 'À remettre'), h('kbd', {}, 'E'));

/** Ce qu'on sait du point dans la liste : le joueur, et dessous l'issue. Sinon sa durée. */
export function tag(p, names) {
  const end = p.forced_by ? `Provoquée par ${names[p.forced_by - 1]}` : p.outcome === LET ? 'À remettre' : OUTCOMES[p.outcome];
  const issue = p.first_fault && p.outcome !== 'double_faute' ? [end, end ? '2e balle' : 'Sur 2e balle'].filter(Boolean).join(', ') : end;
  return h('span', { class: 'tag', title: issue },
    p.player && h('span', { style: { color: COLORS[p.player] } }, names[p.player - 1]),
    issue && h('span', { class: 'muted small' }, issue),
    !p.player && !issue && (winner(p) === null ? h('span', { class: 'muted' }, `${number(p.end - p.start)} s`) : h('span', { class: 'small' }, `Gagné par ${teams(names)[winner(p)]}`)));
}
