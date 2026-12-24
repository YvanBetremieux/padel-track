// Étape 2 : essai sur 1 minute (vitesse et qualité), puis match entier.
import { activeJob, api, attempt, clock, COLORS, fill, h, long, number, toast } from './base.js';
import { controls, Player } from './player.js';

export function analyseView(root, video, { refresh, go }) {
  let player = null, model = 'nano';
  const left = h('div'), right = h('div', { class: 'stack' }), below = h('div', { style: { 'margin-top': '20px' } });
  root.append(h('div', { class: 'split' }, left, right), below);

  const launch = (body) => attempt(async () => {
    const result = last(), whole = result && result.fin - result.debut >= video.info.duration - 6;
    if (whole && !confirm(`${body.duration ? 'Cet essai d’une minute remplacera l’analyse du match entier' : 'Le match entier est déjà analysé. Recommencer'} ? Seuls les points déjà validés ou modifiés à la main sont conservés.`)) return;
    await api(`videos/${video.id}/analyse`, { model, ...body });
    toast('Analyse lancée.');
    await refresh();
  });

  const last = () => video.jobs.find((j) => j.kind === 'analyse' && j.status === 'fini')?.result;

  function stage() {
    player?.destroy();
    player = null;
    if (!video.ready) {
      fill(left, h('div', { class: 'panel' }, h('p', {}, 'La version légère est en préparation. Tu pourras regarder la vidéo ici dès qu’elle sera prête.')));
      return;
    }
    player = new Player(video);
    const result = last();
    fill(left, player.el, controls(player));
    player.show(result ? result.debut : 0, result ? result.fin : video.info.duration);
    if (!result) player.range = null;
  }

  function side() {
    const busy = ['attente', 'en cours'].includes(activeJob(video, 'analyse')?.status), result = last();
    const partial = result && result.fin - result.debut < video.info.duration - 6;
    const from = () => Math.min(player?.time ?? 0, Math.max(0, video.info.duration - 60));
    fill(right, 
      h('div', { class: 'panel stack' },
        h('h2', {}, 'Rechercher les joueurs'),
        [['nano', 'Nano', 'le plus rapide'], ['small', 'Small', 'plus lent, plus précis']].map(([key, name, note]) =>
          h('label', { class: 'check' }, h('input', { type: 'radio', name: 'model', checked: model === key, onchange: () => (model = key) }),
            h('span', {}, `${name} `, h('span', { class: 'muted small' }, note)))),
        h('button', { class: result ? '' : 'main', disabled: busy || !video.ready, onclick: () => launch({ start: from(), duration: 60 })() }, 'Essayer sur 1 minute'),
        h('p', { class: 'muted small' }, 'L’essai part de l’instant affiché dans le lecteur : choisis un moment de jeu.'),
        h('button', { class: result ? 'main' : '', disabled: busy, onclick: launch({}) }, 'Analyser tout le match'),
        h('p', { class: 'muted small' }, 'Tu peux fermer la page pendant l’analyse. Si le logiciel s’arrête, elle reprend où elle en était.')),
      result && h('div', { class: 'panel stack' },
        h('h3', {}, partial ? `Essai de ${clock(result.debut)} à ${clock(result.fin)}` : 'Match entier'),
        h('div', { class: 'figures' },
          h('div', {}, h('b', {}, `${number(result.les_4)} %`), h('span', { class: 'muted small' }, 'des images avec les 4 joueurs')),
          partial && result.match_entier_s && h('div', {}, h('b', {}, long(result.match_entier_s)), h('span', { class: 'muted small' }, 'pour le match entier'))),
        h('p', { class: 'small' }, `Les 2 proches : ${number(result.proches)} %. Les 2 opposés : ${number(result.opposes)} %.`),
        h('p', { class: 'muted small' }, `${result.modele === 'nano' ? 'Nano' : 'Small'} sur ${{ mps: 'la puce graphique du Mac', cuda: 'la carte graphique', cpu: 'le processeur' }[result.calcul]}`,
          result.vitesse ? `, ${number(result.vitesse, 1)}× le temps réel. Par image : ${Object.entries(result.ms_par_image).map(([k, v]) => `${k} ${number(v)} ms`).join(', ')}.` : '.'),
        result.note && h('p', { class: 'warn small' }, result.note),
        h('button', { onclick: () => go(video.id, 'points') }, 'Voir les points trouvés')));
  }

  function people() {
    if (!video.analysed || !(video.points.propose + video.points.valide)) return fill(below);
    const inputs = video.players.map((name, i) => h('input', { type: 'text', value: name, maxlength: 40, 'aria-label': `Nom du joueur ${i + 1}`, onchange: attempt(async () => {
      video.players = await api(`videos/${video.id}/noms`, { players: inputs.map((x) => x.value) });
      toast('Noms enregistrés.');
    }) }));
    fill(below, h('div', { class: 'panel stack' },
      h('h2', {}, 'Qui est qui ?'),
      h('p', { class: 'muted' }, 'Joueurs 1 et 2 : l’équipe côté caméra au début de l’extrait analysé. Joueurs 3 et 4 : l’équipe d’en face.'),
      h('div', { class: 'people' }, inputs.map((input, i) => h('div', { class: 'person', style: { '--c': COLORS[i + 1] } },
        h('img', { src: `/api/videos/${video.id}/portrait/${i + 1}.jpg?${Date.now()}`, alt: `Joueur ${i + 1}`, onerror: (e) => (e.target.style.visibility = 'hidden') }), input)))));
  }

  stage();
  side();
  people();
  return {
    // Ne recrée le lecteur que s'il a du nouveau à montrer : sinon il perdrait la position choisie.
    update: (_, finished) => {
      if (finished.includes('lecture') || finished.includes('analyse')) stage();
      if (finished.includes('analyse')) people();
      side();
    },
    destroy: () => player?.destroy(),
  };
}
