// Qui joue la dernière balle, et comment le point se finit : boutons, touches et résumé, partagés par les vues.
import { COLORS, h, number, OUTCOMES } from './base.js';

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

/** Ce que fait cette touche si elle désigne un joueur, une issue ou un provoqueur. */
export function verdictKey({ digit, key }, { choose, force, fault }) {
  if (key === 'b') return fault;
  if (digit > 4) return () => force(digit - 5);
  if (digit) return () => choose('player', digit);
  return OUTCOME_KEYS[key] && (() => choose('outcome', OUTCOME_KEYS[key]));
}

export function verdict(point, names, { off = !point, choose, fault }) {
  return [
    h('span', { class: 'muted small' }, 'Qui joue la dernière balle ? Pour une faute, celui qui la rate ; pour une double faute, le serveur.'),
    h('div', { class: 'choices' }, names.map((name, i) => h('button', { disabled: off, style: { '--c': COLORS[i + 1] }, 'aria-pressed': String(point?.player === i + 1), onclick: () => choose('player', i + 1) },
      h('span', { class: 'who' }, name), h('kbd', {}, i + 1)))),
    h('div', { class: 'choices ends' }, Object.entries(OUTCOME_KEYS).map(([key, value]) => h('button', { disabled: off, 'aria-pressed': String(point?.outcome === value), onclick: () => choose('outcome', value) },
      h('span', {}, OUTCOMES[value]), h('kbd', {}, key.toUpperCase())))),
    point?.outcome === 'provoquee' && h('span', { class: 'muted small' }, point.player ? 'Provoquée par quel adversaire ? Facultatif.' : 'Choisis d’abord qui rate la balle, puis qui a provoqué la faute.'),
    forcers(point).length > 0 && h('div', { class: 'choices two' }, forcers(point).map((n, rank) => h('button', { style: { '--c': COLORS[n] }, 'aria-pressed': String(point.forced_by === n), onclick: () => choose('forced_by', n) },
      h('span', { class: 'who' }, names[n - 1]), h('kbd', {}, rank + 5)))),
    h('div', { class: 'choices ends' }, h('button', { disabled: off || point?.outcome === 'double_faute', title: 'Le point a commencé par un premier service raté. L’extrait montre la seconde balle.', 'aria-pressed': String(secondBall(point)), onclick: fault },
      h('span', {}, '1re balle ratée'), h('kbd', {}, 'B'))),
  ];
}

/** Ce qu'on sait du point dans la liste : le joueur, et dessous l'issue. Sinon sa durée. */
export function tag(p, names) {
  const end = p.forced_by ? `Provoquée par ${names[p.forced_by - 1]}` : OUTCOMES[p.outcome];
  const issue = p.first_fault && p.outcome !== 'double_faute' ? [end, end ? '2e balle' : 'Sur 2e balle'].filter(Boolean).join(', ') : end;
  return h('span', { class: 'tag', title: issue },
    p.player && h('span', { style: { color: COLORS[p.player] } }, names[p.player - 1]),
    issue && h('span', { class: 'muted small' }, issue),
    !p.player && !issue && h('span', { class: 'muted' }, `${number(p.end - p.start)} s`));
}
