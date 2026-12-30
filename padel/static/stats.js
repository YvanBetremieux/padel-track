// Étape 4 : stats par joueur et export des clips.
import { games } from './score.js';
import { activeJob, api, attempt, COLORS, fill, h, long, number, OUTCOMES, toast } from './base.js';

export function statsView(root, video, { refresh }) {
  const table = h('div', { class: 'stack' }), clips = h('div', { class: 'panel stack' });
  root.append(h('div', { class: 'split' }, table, clips));
  const wanted = { players: new Set([1, 2, 3, 4]), outcomes: new Set(Object.keys(OUTCOMES)), valid: false };

  const load = attempt(async () => {
    const s = await api(`videos/${video.id}/stats`);
    if (!s.points) {
      fill(table, h('div', { class: 'panel stack' }, h('h2', {}, 'Pas encore de stats'),
        h('p', { class: 'muted' }, 'Il n’y a encore aucun point dans ce match.')));
      return;
    }
    const moves = s.players.some((p) => p.distance !== undefined);
    const team = (i) => `${video.players[2 * i]} et ${video.players[2 * i + 1]}`;
    fill(table, 
      h('div', { class: 'panel stack' },
        h('div', { class: 'figures' },
          [0, 1].map((i) => h('div', {}, h('b', {}, s.teams[i]), h('span', { class: 'muted small' }, `${s.sans_gagnant ? 'points confirmés pour' : 'points pour'} ${team(i)}`))),
          h('div', {}, h('b', {}, long(s.temps_de_jeu)), h('span', { class: 'muted small' }, 'de jeu effectif')),
          h('div', {}, h('b', {}, `${number(s.duree_moyenne, 1)} s`), h('span', { class: 'muted small' }, 'par point en moyenne'))),
        h('p', { class: 'muted small' }, `${s.points} point${s.points > 1 ? 's' : ''}`, !s.a_valider ? '' : s.a_valider === s.points ? ', pas encore validés' : `, dont ${s.a_valider} pas encore validé${s.a_valider > 1 ? 's' : ''}`, '.',
          s.sans_gagnant ? ` ${s.sans_gagnant} sans gagnant confirmé, non compté${s.sans_gagnant > 1 ? 's' : ''} ci-dessus.` : '',
          s.sans_issue ? ` ${s.sans_issue} sans joueur ou sans issue, non compté${s.sans_issue > 1 ? 's' : ''} ci-dessous.` : '',
          s.remis ? ` ${s.remis} point${s.remis > 1 ? 's' : ''} remis, non compté${s.remis > 1 ? 's' : ''}.` : '',
          s.premieres_ratees ? ` ${s.premieres_ratees} ${s.premieres_ratees > 1 ? 'ont' : 'a'} commencé par une première balle ratée.` : '')),
      games(s, video.players, async (on) => { await api(`videos/${video.id}/point-en-or`, { on }); await load(); }),
      h('div', { class: 'panel scroll' }, h('table', {},
        h('thead', {}, h('tr', {}, ['Joueur', 'Coups gagnants', 'Fautes provoquées chez l’adversaire', 'Fautes directes', 'Doubles fautes', 'Fautes commises sous pression', moves && 'Distance par point *', moves && 'Temps au filet *'].filter(Boolean).map((t) => h('th', { scope: 'col' }, t)))),
        h('tbody', {}, s.players.map((p) => h('tr', { style: { '--c': COLORS[p.player] } },
          h('td', {}, p.name), h('td', {}, p.gagnant), h('td', {}, p.a_provoque), h('td', {}, p.directe), h('td', {}, p.double_faute), h('td', {}, p.provoquee),
          moves && h('td', {}, p.distance === undefined ? '' : `${number(p.distance)} m`), moves && h('td', {}, p.net === undefined ? '' : `${p.net} %`)))))),
      s.sans_provoqueur > 0 && h('p', { class: 'muted small' }, `${s.sans_provoqueur} faute${s.sans_provoqueur > 1 ? 's' : ''} provoquée${s.sans_provoqueur > 1 ? 's' : ''} sans provoqueur indiqué : le point est compté pour l’équipe, mais pour aucun joueur dans la deuxième colonne.`),
      moves && h('p', { class: 'muted small' }, '* Estimé d’après le suivi, à prendre comme un ordre de grandeur. Au filet : à moins de 4 m.'),
      h('div', {}, h('a', { class: 'button', href: `/api/videos/${video.id}/points.csv` }, 'Télécharger les points (CSV)')));
  });

  const toggle = (set, value) => (e) => { e.target.checked ? set.add(value) : set.delete(value); draw(); };
  const box = (text, checked, onchange) => h('label', { class: 'check' }, h('input', { type: 'checkbox', checked, onchange }), text);
  const launch = (body) => attempt(async () => { await api(`videos/${video.id}/export`, body); toast('Export lancé.'); await refresh(); });

  function draw() {
    const busy = ['attente', 'en cours'].includes(activeJob(video, 'export')?.status);
    const last = video.jobs.find((j) => j.kind === 'export' && j.status === 'fini')?.result;
    fill(clips, 
      h('h2', {}, 'Match sans les pauses'),
      h('p', { class: 'muted small' }, 'Tous les points bout à bout, dans un seul fichier.'),
      video.points.valide > 0 && video.points.propose > 0 && box('Seulement les points validés', wanted.valid, (e) => (wanted.valid = e.target.checked)),
      h('button', { class: 'main', disabled: busy, onclick: () => launch({ quoi: 'match', valides: wanted.valid && video.points.valide > 0 })() }, 'Exporter le match'),
      h('h2', { style: { 'margin-top': '10px' } }, 'Clips par joueur'),
      h('p', { class: 'muted small' }, 'Un fichier par point validé, plus un montage par joueur. Une faute va dans les clips de celui qui la commet.'),
      h('div', { class: 'stack', style: { gap: '6px' } }, video.players.map((name, i) => box(name, wanted.players.has(i + 1), toggle(wanted.players, i + 1)))),
      h('div', { class: 'stack', style: { gap: '6px' } }, Object.entries(OUTCOMES).map(([k, name]) => box(name, wanted.outcomes.has(k), toggle(wanted.outcomes, k)))),
      h('button', { disabled: busy || !wanted.players.size || !wanted.outcomes.size || !video.points.valide,
        onclick: () => launch({ quoi: 'joueurs', joueurs: [...wanted.players], issues: [...wanted.outcomes] })() }, 'Exporter les clips'),
      last && h('div', { class: 'stack', style: { gap: '6px' } }, h('h3', {}, 'Dernier export'),
        last.fichiers.map((f) => h('span', { class: 'small' }, f)),
        h('div', {}, h('button', { onclick: attempt(() => api(`videos/${video.id}/ouvrir`, {})) }, 'Ouvrir le dossier'))));
  }

  load();
  draw();
  return { update: (_, finished) => { draw(); if (finished.includes('analyse') || finished.includes('balle') || finished.includes('tableau')) load(); } };
}
