// Petits outils partagés par les vues.

/** `keepalive` : l'envoi va au bout même si la page se ferme. */
export async function api(path, body, method = body === undefined ? 'GET' : 'POST', keepalive = false) {
  const options = { method, keepalive };
  if (body !== undefined) Object.assign(options, { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
  let answer;
  try {
    answer = await fetch(`/api/${path}`, options);
  } catch {
    throw Object.assign(new Error('Le logiciel ne répond plus. Relance-le depuis le Terminal.'), { offline: true });
  }
  const data = await answer.json().catch(() => null);
  if (!answer.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `Erreur ${answer.status}`);
  return data;
}

const SVG = new Set(['svg', 'g', 'path', 'circle', 'line', 'rect', 'polyline', 'image', 'text']);

/** Crée un élément. Les textes passent par textContent, jamais par innerHTML. */
export function h(tag, props = {}, ...children) {
  const node = SVG.has(tag) ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'value' || key === 'checked') node[key] = value;
    else if (key === 'style' && typeof value === 'object') for (const [k, v] of Object.entries(value)) node.style.setProperty(k, v);
    else node.setAttribute(key, value === true ? '' : value);
  }
  return fill(node, ...children);
}

/** Remplace le contenu d'un élément, en ignorant les enfants vides (conditions non remplies). */
export function fill(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

/** Une longue liste, redessinée à chaque touche : seules les lignes qui ont changé sont refaites. `lines` : [nom, ce qu'on y lit, de quoi la faire]. */
export function listing(box) {
  let known = new Map();
  return (lines) => {
    const next = new Map();
    for (const [name, text, make] of lines) next.set(name, known.get(name)?.text === text ? known.get(name) : { text, node: make() });
    known = next;
    const nodes = [...next.values()].map((x) => x.node), stay = new Set(nodes);
    nodes.forEach((node, i) => {
      const old = box.childNodes[i];
      if (!old || (old !== node && stay.has(old))) box.insertBefore(node, old ?? null);
      else if (old !== node) old.replaceWith(node);
    });
    while (box.childNodes.length > nodes.length) box.lastChild.remove();
  };
}

/** Un bouton qui répond dès qu'on appuie, sans attendre qu'on relâche. Au clavier, il marche comme les autres. */
export const tap = (action) => ({
  onpointerdown: (e) => { if (e.button === 0 && !e.currentTarget.disabled) action(e); },
  onclick: (e) => { if (e.detail === 0) action(e); },
});

let held = null, release = null;
addEventListener('pointerdown', () => { held ??= new Promise((done) => { release = done; setTimeout(done, 1000); }); }, true);
for (const end of ['pointerup', 'pointercancel']) addEventListener(end, () => setTimeout(() => { release?.(); held = release = null; }), true);
/** Tient quand aucun bouton n'est enfoncé : redessiner la page à ce moment-là ferait perdre le clic. */
export const free = () => held ?? Promise.resolve();

export const $ = (selector) => document.querySelector(selector);

let timer;
export function toast(text, bad = false) {
  const box = $('#toast');
  box.textContent = text;
  box.className = bad ? 'on bad' : 'on';
  clearTimeout(timer);
  timer = setTimeout(() => (box.className = ''), bad ? 7000 : 2500);
}

/** Exécute une action et affiche l'erreur éventuelle. */
export const attempt = (action) => async (...args) => {
  try { return await action(...args); } catch (error) { toast(error.message, true); }
};

export function clock(seconds, tenths = false) {
  const s = Math.max(0, tenths ? seconds : Math.floor(seconds));
  const head = Math.floor(s / 3600), mid = Math.floor((s % 3600) / 60);
  const tail = (s % 60).toFixed(tenths ? 1 : 0).padStart(tenths ? 4 : 2, '0').replace('.', ',');
  return head ? `${head}:${String(mid).padStart(2, '0')}:${tail}` : `${mid}:${tail}`;
}

export function long(seconds) {
  const minutes = Math.round(seconds / 60);
  if (seconds < 60) return `${Math.round(seconds)} s`;
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')}`;
}

const written = [0, 1, 2, 3].map((digits) => new Intl.NumberFormat('fr-FR', { maximumFractionDigits: digits, minimumFractionDigits: digits }));
export const number = (value, digits = 0) => written[digits].format(value);
export const COLORS = ['', '#ffc53d', '#ff7ab6', '#5be3b0', '#cdb4ff'];
export const OUTCOMES = { gagnant: 'Coup gagnant', directe: 'Faute directe', provoquee: 'Faute provoquée', double_faute: 'Double faute' };
export const LET = 'a_remettre'; // point rejoué, qui ne compte pour personne
export const activeJob = (video, kind) => video.jobs.find((j) => j.kind === kind && j.status !== 'fini');

/** Un champ par joueur, enregistré dès qu'on en sort. */
export function nameFields(video, done = () => {}) {
  const inputs = video.players.map((name, i) => h('input', { type: 'text', value: name, maxlength: 40, 'aria-label': `Nom du joueur ${i + 1}`, onchange: attempt(async () => {
    video.players = await api(`videos/${video.id}/noms`, { players: inputs.map((x) => x.value) });
    toast('Noms enregistrés.');
    done();
  }) }));
  return inputs;
}

/** Dernière analyse terminée, et jusqu'où elle va. `left` : secondes de vidéo après elle. */
export function analysis(video) {
  const result = video.jobs.find((j) => j.kind === 'analyse' && j.status === 'fini')?.result;
  if (!result) return null;
  // « entier » manque aux analyses faites avant l'ajout du début de match.
  const full = result.entier ?? result.fin - result.debut >= video.info.duration - 6;
  return { result, full, left: full ? 0 : Math.max(0, video.info.duration - result.fin) };
}

/** « Chercher les x points suivants » : ils arrivent dans la liste un par un. Rien s'il ne reste plus de vidéo. */
export function nextPoints(video, { refresh, main = true }) {
  const ALL = 1000, done = analysis(video), job = activeJob(video, 'analyse'), whole = !!job?.params.entier;
  const running = ['attente', 'en cours'].includes(job?.status);
  if (running && !whole && !job.params.points) return null; // un essai donne tous ses points à la fin
  if (video.by_hand || (!running && (!done || done.left < 1))) return null;
  const result = done?.result, found = video.points.propose + video.points.valide;
  const box = h('div', { class: 'stack', style: { gap: '8px' } });
  const say = (...text) => h('p', { class: 'muted small' }, ...text);
  const draw = () => {
    const count = +(localStorage.getItem('suivants') ?? 10), wish = localStorage.getItem('avance') !== 'non';
    const change = attempt(async (points, on) => {
      localStorage.setItem('suivants', points);
      localStorage.setItem('avance', on ? 'oui' : 'non');
      // Déjà en route : le réglage s'applique tout de suite. Sinon il attend le bouton.
      if (video.ahead || (running && points !== ALL)) { await api(`videos/${video.id}/avance`, { points: on && points !== ALL ? points : 0 }); await refresh(); }
      draw();
    });
    const auto = count !== ALL && h('label', { class: 'check small' }, h('input', { type: 'checkbox', checked: running || video.ahead ? video.ahead > 0 : wish, onchange: (e) => change(count, e.target.checked) }),
      h('span', {}, `Garder ${video.ahead || count} points d’avance pendant que je valide`));
    if (whole && running) {
      return fill(box, h('p', { class: 'small' }, video.points.propose + video.points.valide
        ? 'Le match entier est en cours d’analyse : les points arrivent dans la liste au fur et à mesure. Tu peux valider en même temps.'
        : 'Le match entier est en cours d’analyse. Les premiers points arriveront dans l’onglet Points après environ 5 minutes de match lues, le temps de comprendre qui sert.'));
    }
    if (running) {
      return fill(box, h('p', { class: 'small' }, 'Recherche en cours : chaque point arrive dans la liste dès qu’il est prêt. Tu peux valider en même temps.'), auto);
    }
    const film = found && count !== ALL ? (count * (result.fin - result.debut)) / found : done.left;
    fill(box,
      h('label', { class: 'row' }, 'Points suivants', h('select', { onchange: (e) => change(+e.target.value, wish) },
        [5, 10, 20, 50, ALL].map((x) => h('option', { value: x, selected: x === count }, x === ALL ? 'tous' : x)))),
      h('button', { class: main ? 'main' : '', onclick: attempt(async () => {
        await api(`videos/${video.id}/analyse`, { points: count, ahead: wish && count !== ALL });
        toast('C’est parti : les points arrivent dans la liste dès qu’ils sont prêts.');
        await refresh();
      }) }, count === ALL ? 'Chercher tous les points suivants' : `Chercher les ${count} points suivants`),
      auto,
      say(`Repart de ${clock(result.fin)}, sans rien refaire. `, `Environ ${long(Math.min(film, done.left))} de vidéo${result.vitesse ? `, ${long(Math.min(film, done.left) / result.vitesse)} de calcul` : ''}.`));
  };
  draw();
  return box;
}
