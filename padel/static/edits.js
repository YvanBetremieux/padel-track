// Les réponses se donnent vite : l'écran change à la touche, et l'envoi suit derrière, dans l'ordre, sans en perdre une.
import { api, attempt, free, LET, toast } from './base.js';
import { forcers, winner } from './verdict.js';

/** Ce que le logiciel va faire de cette correction (voir edit dans points.py), sans attendre qu'il réponde. */
export function edited(points, { action, id, ...change }) {
  const index = points.findIndex((p) => p.id === id);
  if (index < 0) return points;
  if (action === 'delete') return points.toSpliced(index, 1);
  const p = { ...points[index], ...change };
  if (action === 'validate') p.status = 'valide';
  else {
    const said = change.winner ?? null, let_ = p.outcome === LET;
    if (let_ && said === null && !change.player) Object.assign(p, { player: null, winner: null });
    else {
      if (let_) p.outcome = null;
      if (said !== null && said !== winner(p)) Object.assign(p, { player: null, outcome: null });
      else p.winner = winner(p);
    }
    if (p.forced_by && !forcers(p).includes(p.forced_by)) p.forced_by = null;
  }
  return points.with(index, p);
}

/**
 * File des corrections déjà visibles. Celles faites pendant un envoi partent ensemble au suivant.
 * `arrived(réponse)` : le logiciel a répondu, `lost()` : il a refusé l'envoi, il faut relire ce qu'il sait.
 */
export function outbox(video, { arrived, lost }) {
  const path = `videos/${video.id}/points/lot`;
  let waiting = [], sending = null;
  const pump = async () => {
    while (waiting.length) {
      const batch = waiting;
      waiting = [];
      try {
        const data = await api(path, { edits: batch }, 'POST', true);
        await free();
        data.refused.forEach((text) => toast(text, true));
        arrived(data);
      } catch (error) {
        toast(error.offline ? `${error.message} Tes réponses partiront dès qu’il sera revenu : garde cette page ouverte.` : error.message, true);
        if (error.offline) {
          waiting = [...batch, ...waiting];
          await new Promise((done) => setTimeout(done, 2000));
        } else await lost().catch(() => {});
      }
    }
    sending = null;
  };
  // Page fermée : ce qui n'est pas encore parti part maintenant.
  addEventListener('pagehide', () => { if (waiting.length) api(path, { edits: waiting }, 'POST', true).catch(() => {}); waiting = []; });
  return {
    add(edit) { waiting.push(edit); sending ??= pump(); },
    /** Les corrections pas encore parties, par-dessus ce que le logiciel vient de répondre. */
    over: (points) => waiting.reduce(edited, points),
    /** Tient quand tout est enregistré. */
    sent: () => sending ?? Promise.resolve(),
    get busy() { return sending !== null; },
  };
}

/**
 * Chacun son tour. `later` : ce qui change la liste elle-même (couper, fusionner, annuler) attend la réponse du logiciel.
 * `soon` : ce qu'on tape à ce moment-là attend aussi, sans se perdre. Le reste du temps, c'est immédiat.
 */
export function turns() {
  let turn = Promise.resolve(), working = 0;
  const later = (task) => { working += 1; return (turn = turn.then(attempt(task)).finally(() => { working -= 1; })); };
  return { later, soon: (action) => (...args) => { if (working) later(() => { action(...args); }); else action(...args); }, get busy() { return working > 0; } };
}
