// Petits outils partagés par les vues.

export async function api(path, body, method = body === undefined ? 'GET' : 'POST') {
  const options = { method };
  if (body !== undefined) Object.assign(options, { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
  let answer;
  try {
    answer = await fetch(`/api/${path}`, options);
  } catch {
    throw new Error('Le logiciel ne répond plus. Relance-le depuis le Terminal.');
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

export const number = (value, digits = 0) => value.toLocaleString('fr-FR', { maximumFractionDigits: digits, minimumFractionDigits: digits });
export const COLORS = ['', '#ffc53d', '#ff7ab6', '#5be3b0', '#cdb4ff'];
export const OUTCOMES = { gagnant: 'Coup gagnant', directe: 'Faute directe', provoquee: 'Faute provoquée' };
export const activeJob = (video, kind) => video.jobs.find((j) => j.kind === kind && j.status !== 'fini');

/** Dernière analyse terminée, et jusqu'où elle va. `left` : secondes de vidéo après elle. */
export function analysis(video) {
  const result = video.jobs.find((j) => j.kind === 'analyse' && j.status === 'fini')?.result;
  if (!result) return null;
  // « entier » manque aux analyses faites avant l'ajout du début de match.
  const full = result.entier ?? result.fin - result.debut >= video.info.duration - 6;
  return { result, full, left: full ? 0 : Math.max(0, video.info.duration - result.fin) };
}
