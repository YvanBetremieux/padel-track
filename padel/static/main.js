// Navigation, liste des vidéos et suivi des tâches de fond.
import { $, api, attempt, clock, fill, h, toast } from './base.js';
import { analyseView } from './analyse.js';
import { courtView } from './court.js';
import { handView } from './hand.js';
import { pointsView } from './points.js';
import { statsView } from './stats.js';

const TABS = {
  terrain: { name: 'Terrain', view: courtView, open: () => true },
  analyse: { name: 'Analyse', view: analyseView, open: (v) => v.calibration },
  points: { name: 'Points', view: pointsView, open: (v) => v.ready && (v.analysed || v.points.valide > 0) },
  decoupe: { name: 'Découper moi-même', view: handView, open: (v) => v.ready },
  stats: { name: 'Stats et clips', view: statsView, open: (v) => v.analysed || v.points.valide > 0 },
};
const JOBS = { import: 'Préparation de la vidéo', analyse: 'Analyse', tableau: 'Score affiché', balle: 'Suivi de la balle', export: 'Export' };

let current = null; // { video, tab, view }
let poll;

const route = () => {
  const [, id, tab] = location.hash.match(/^#(\d+)\/(\w+)$/) ?? [];
  return id ? { id: +id, tab } : null;
};
export const go = (id, tab) => { location.hash = id ? `${id}/${tab}` : ''; };

/** À l'ouverture, revient au dernier match : la vidéo n'est à choisir qu'une fois. */
async function begin() {
  if (!route()) {
    const videos = await api('videos').catch(() => []);
    const last = videos.find((v) => v.id === +localStorage.getItem('match')) ?? videos[0];
    if (last) history.replaceState(null, '', `#${last.id}/suite`);
  }
  render();
}

async function render() {
  clearTimeout(poll);
  const left = current?.view?.destroy?.();
  current = null;
  // Les dernières réponses sont enregistrées avant d'ouvrir la suite, par exemple les stats.
  await Promise.race([left, new Promise((done) => setTimeout(done, 3000))]);
  const target = route();
  if (!target) return library();
  let video;
  try { video = await api(`videos/${target.id}`); } catch (error) { toast(error.message, true); return go(); }
  const tab = TABS[target.tab]?.open(video) ? target.tab : video.by_hand && video.ready ? 'decoupe' : video.analysed && video.ready ? 'points' : video.calibration ? 'analyse' : 'terrain';
  localStorage.setItem('match', video.id);
  header(video, tab);
  tasks([video]);
  current = { video, tab, view: null };
  const root = h('div');
  fill($('#view'), root);
  current.view = TABS[tab].view(root, video, { refresh, go }) ?? {};
  schedule();
}

function header(video, tab) {
  const brand = h('button', { class: 'brand', onclick: () => go() }, 'Padel Track');
  fill($('#top'), brand, ...(video ? [
    h('button', { class: 'all', onclick: () => go() }, 'Tous les matchs'),
    h('span', { class: 'name', title: video.path }, video.name),
    h('nav', { 'aria-label': 'Étapes' }, Object.entries(TABS).map(([key, t]) =>
      h('button', { 'aria-current': key === tab && 'page', disabled: !t.open(video), onclick: () => go(video.id, key) }, t.name))),
  ] : []));
}

/** Recharge l'état de la vidéo et dit à la vue ce qui vient de se terminer : « lecture », « analyse », « export ». */
async function refresh() {
  if (!current) return;
  const { video, view, tab } = current;
  const fresh = await api(`videos/${video.id}`);
  if (current?.video !== video) return;
  const before = new Set(video.jobs.filter((j) => j.status === 'fini').map((j) => j.id));
  const finished = fresh.jobs.filter((j) => j.status === 'fini' && !before.has(j.id)).map((j) => j.kind);
  if (fresh.ready && !video.ready) finished.push('lecture');
  Object.assign(video, fresh);
  header(video, tab);
  tasks([video]);
  view?.update?.(video, finished);
}

function schedule() {
  clearTimeout(poll);
  const busy = !current || current.video.jobs.some((j) => ['attente', 'en cours'].includes(j.status));
  poll = setTimeout(async () => {
    try { await (current ? refresh() : library(true)); } catch { /* serveur momentanément injoignable : on réessaie */ }
    schedule();
  }, busy ? 1000 : 4000);
}

function tasks(videos) {
  const rows = videos.flatMap((video) => video.jobs.filter((j) => j.status !== 'fini').map((job) => ({ video, job })));
  const act = (job, action) => attempt(async () => { await api(`taches/${job.id}/${action}`, {}); await (current ? refresh() : library(true)); schedule(); });
  fill($('#tasks'), ...rows.reverse().map(({ video, job }) => {
    const bad = job.status === 'erreur';
    const text = { attente: 'En attente', pause: 'En pause', erreur: job.message, 'en cours': job.message || 'Démarrage' }[job.status];
    return h('div', { class: 'task' },
      h('span', {}, current ? JOBS[job.kind] : `${JOBS[job.kind]}, ${video.name}`),
      h('div', { class: 'bar', role: 'progressbar', 'aria-valuenow': Math.round(job.progress * 100) }, h('i', { style: { width: `${job.progress * 100}%` } })),
      h('span', { class: bad ? 'bad small' : 'muted small' }, `${Math.floor(job.progress * 100)} %  ${text}`),
      h('span', { class: 'row' },
        ['attente', 'en cours'].includes(job.status)
          ? h('button', { onclick: act(job, 'pause') }, 'Pause')
          : [h('button', { onclick: act(job, 'reprendre') }, bad ? 'Réessayer' : 'Reprendre'),
            job.kind !== 'import' && h('button', { onclick: act(job, 'oublier') }, 'Abandonner')]));
  }));
}

async function library(quiet = false) {
  const videos = await api('videos').catch((error) => { if (!quiet) toast(error.message, true); return null; });
  if (!videos || route()) return;
  tasks(videos);
  const state = JSON.stringify(videos.map((v) => [v.id, v.ready, v.analysed, v.points, !!v.calibration, v.by_hand]));
  if (quiet && $('#view').dataset.state === state) return;
  $('#view').dataset.state = state;
  header();

  const add = attempt(async (path) => {
    if (!path) return;
    toast('Lecture de la vidéo…');
    const video = await api('videos', { path });
    toast('Vidéo ajoutée.');
    go(video.id, 'terrain');
  });
  const field = h('input', { type: 'text', class: 'grow', placeholder: '/Users/…/Downloads/video.mp4', 'aria-label': 'Chemin du fichier' });
  const adding = h('div', { class: 'panel stack' },
      h('h2', {}, videos.length ? 'Ajouter un autre match' : 'Ajouter un match'),
      h('p', { class: 'muted' }, 'L’original reste où il est, sans être modifié. Rien n’est envoyé sur internet.'),
      h('div', { class: 'row' }, h('button', { class: videos.length ? '' : 'main', onclick: attempt(async () => add((await api('pick', {})).path)) }, 'Choisir une vidéo…')),
      h('form', { class: 'row', onsubmit: (e) => { e.preventDefault(); add(field.value); } },
        h('span', { class: 'muted small' }, 'ou colle son chemin'), field, h('button', {}, 'Ajouter')));
  fill($('#view'), h('div', { class: 'library stack' },
    videos.length > 0 && h('h2', {}, 'Tes matchs'),
    videos.map((v) => h('div', { class: 'panel video' },
      h('img', { src: `/api/videos/${v.id}/image.jpg?t=${Math.min(60, v.info.duration / 3)}`, alt: '', loading: 'lazy' }),
      h('div', { class: 'grow stack', style: { gap: '4px' } },
        h('button', { class: 'open', onclick: () => go(v.id, 'suite') }, v.name),
        h('span', { class: 'muted small' }, `${clock(v.info.duration)}, ${v.info.width}×${v.info.height}, ${v.info.has_audio ? 'avec son' : 'sans son'}`),
        h('span', { class: 'small' }, v.by_hand ? `${v.points.valide} points découpés à la main` : !v.calibration ? 'Terrain à repérer' : !v.analysed ? 'À analyser'
          : `${v.points.valide} points validés, ${v.points.propose} à vérifier`)),
      h('div', { class: 'stack' }, v.analysed && v.ready && h('button', { title: 'Repart de zéro sur ce match, sans refaire l’analyse. Ce que tu as déjà fait reste ici.', onclick: attempt(async () => {
        const copy = await api(`videos/${v.id}/recommencer`, {});
        toast(`« ${copy.name} » est prêt. Ton travail reste dans « ${v.name} ».`);
        go(copy.id, 'points');
      }) }, 'Recommencer à part'),
      h('button', { onclick: attempt(async () => {
        if (!confirm(`Oublier « ${v.name} » et tous ses résultats ? Le fichier vidéo d'origine n'est pas supprimé.`)) return;
        await api(`videos/${v.id}`, undefined, 'DELETE');
        await library();
      }) }, 'Oublier')))),
    adding));
  if (!quiet) schedule();
}

addEventListener('hashchange', render);
begin();
