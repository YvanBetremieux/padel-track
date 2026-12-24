// Étape 2 : essai sur 1 minute (vitesse et qualité), puis match entier.
import { activeJob, analysis, api, attempt, clock, COLORS, fill, h, long, number, toast } from './base.js';
import { controls, matchStart, Player } from './player.js';

export function analyseView(root, video, { refresh, go }) {
  let player = null, model = 'nano', minutes = +(localStorage.getItem('essai') ?? 5);
  const left = h('div'), right = h('div', { class: 'stack' }), below = h('div', { style: { 'margin-top': '20px' } });
  root.append(h('div', { class: 'split' }, left, right), below);

  const launch = (body) => attempt(async () => {
    if (analysis(video)?.full && !confirm(`${body.duration ? 'Cet essai remplacera l’analyse du match entier' : 'Le match entier est déjà analysé. Recommencer'} ? Seuls les points déjà validés ou modifiés à la main sont conservés.`)) return;
    await api(`videos/${video.id}/analyse`, { model, ...body });
    toast('Analyse lancée.');
    await refresh();
  });

  function stage() {
    player?.destroy();
    player = null;
    if (!video.ready) {
      fill(left, h('div', { class: 'panel' }, h('p', {}, 'La version légère est en préparation. Tu pourras regarder la vidéo ici dès qu’elle sera prête.')));
      return;
    }
    player = new Player(video);
    const result = analysis(video)?.result;
    const start = matchStart(player, { hint: 'Place le lecteur au premier service, puis clique : l’échauffement sera ignoré.', done: async () => { await refresh(); people(); } });
    fill(left, player.el, controls(player), start.el);
    player.show(result ? Math.max(result.debut, video.match_start) : video.match_start, result ? result.fin : video.info.duration);
    if (!result) player.range = null;
  }

  function side() {
    const busy = ['attente', 'en cours'].includes(activeJob(video, 'analyse')?.status), done = analysis(video), result = done?.result;
    const partial = result && !done.full, late = result && !partial && result.debut > video.match_start + 1;
    const from = () => Math.min(Math.max(player?.time ?? 0, video.match_start), Math.max(0, video.info.duration - 60 * minutes));
    const cost = result?.vitesse ? ` Environ ${long((60 * minutes) / result.vitesse)} de calcul.` : '';
    fill(right, 
      h('div', { class: 'panel stack' },
        h('h2', {}, 'Rechercher les joueurs'),
        [['nano', 'Nano', 'le plus rapide'], ['small', 'Small', 'plus lent, plus précis']].map(([key, name, note]) =>
          h('label', { class: 'check' }, h('input', { type: 'radio', name: 'model', checked: model === key, onchange: () => (model = key) }),
            h('span', {}, `${name} `, h('span', { class: 'muted small' }, note)))),
        h('label', { class: 'row' }, partial ? 'Durée' : 'Durée de l’essai', h('select', { onchange: (e) => { minutes = +e.target.value; localStorage.setItem('essai', minutes); side(); } },
          [1, 2, 5, 10, 15, 20].map((n) => h('option', { value: n, selected: n === minutes }, `${n} min`)))),
        partial && done.left > 1 && [
          h('button', { class: 'main', disabled: busy, onclick: () => launch({ more: 60 * minutes })() }, 60 * minutes < done.left ? `Continuer sur ${minutes} minute${minutes > 1 ? 's' : ''} de plus` : 'Continuer jusqu’à la fin'),
          h('p', { class: 'muted small' }, `Repart de ${clock(result.fin)}, là où l’essai s’est arrêté, et garde tout ce qui est fait.${cost}`),
        ],
        h('button', { class: result ? '' : 'main', disabled: busy || !video.ready, onclick: () => launch({ start: from(), duration: 60 * minutes })() }, `${partial ? 'Nouvel essai de' : 'Essayer sur'} ${minutes} minute${minutes > 1 ? 's' : ''}`),
        h('p', { class: 'muted small' }, 'L’essai part de l’instant affiché dans le lecteur, jamais avant le début du match. Il se prolonge un peu s’il coupe un point.' + (partial ? ' Il remplace l’essai actuel.' : cost)),
        h('button', { disabled: busy, onclick: launch({}) }, 'Analyser tout le match'),
        h('p', { class: 'muted small' }, 'Ce qui est déjà analysé avec le même modèle n’est pas refait. Tu peux fermer la page pendant l’analyse. Si le logiciel s’arrête, elle reprend où elle en était.')),
      result && h('div', { class: 'panel stack' },
        h('h3', {}, partial ? `Essai de ${clock(result.debut)} à ${clock(result.fin)}` : 'Match entier'),
        h('div', { class: 'figures' },
          h('div', {}, h('b', {}, `${number(result.les_4)} %`), h('span', { class: 'muted small' }, 'des images avec les 4 joueurs')),
          partial && result.match_entier_s && h('div', {}, h('b', {}, long(result.match_entier_s)), h('span', { class: 'muted small' }, 'pour le match entier'))),
        h('p', { class: 'small' }, `Les 2 proches : ${number(result.proches)} %. Les 2 opposés : ${number(result.opposes)} %.`),
        h('p', { class: 'muted small' }, `${result.modele === 'nano' ? 'Nano' : 'Small'} sur ${{ mps: 'la puce graphique du Mac', cuda: 'la carte graphique', cpu: 'le processeur' }[result.calcul]}`,
          result.vitesse ? `, ${number(result.vitesse, 1)}× le temps réel. Par image : ${Object.entries(result.ms_par_image).map(([k, v]) => `${k} ${number(v)} ms`).join(', ')}.` : '.'),
        late && h('p', { class: 'warn small' }, `Cette analyse commence à ${clock(result.debut)}, après le début du match. Relance-la pour avoir les premiers points.`),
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
      h('p', { class: 'muted' }, 'Joueurs 1 et 2 : l’équipe côté caméra au premier point. Joueurs 3 et 4 : l’équipe d’en face.'),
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
