// Suivi de la balle : un essai d'1 minute pour voir la vitesse, puis tous les points.
import { activeJob, api, attempt, fill, h, long, toast } from './base.js';

const CHIP = { mps: 'la puce graphique du Mac', cuda: 'la carte graphique', cpu: 'le processeur' };

const film = (s) => (s < 120 ? `${Math.round(s)} s` : long(s)); // un essai se compte en secondes

/** Panneau « Balle ». `from` donne l'instant où l'essai commence. */
export function ballPanel(video, { from, refresh }) {
  const el = h('div', { class: 'panel stack' });
  const say = (...text) => h('p', { class: 'muted small' }, ...text);
  const launch = (trial, between = false) => attempt(async () => {
    await api(`videos/${video.id}/balle`, { trial, between, start: +from().toFixed(2) });
    toast('C’est parti. Tu peux continuer à valider pendant ce temps.');
    await refresh();
  });

  /** `ball` : ce qui reste à suivre ; `total` : nombre de points. */
  function draw(ball, total) {
    el.hidden = !ball || !total;
    if (el.hidden) return;
    const job = activeJob(video, 'balle'), result = video.jobs.find((j) => j.kind === 'balle' && j.status === 'fini')?.result;
    const done = total - ball.left, points = (n) => `${n} point${n > 1 ? 's' : ''}`;
    const cost = result?.vitesse ? `environ ${long(ball.seconds / result.vitesse)} de calcul` : `${long(ball.seconds)} de vidéo`;
    const measured = result?.vitesse && say(`Mesuré : ${film(result.secondes)} de vidéo en ${film(result.secondes / result.vitesse)}, sur ${CHIP[result.calcul] ?? result.calcul}.`);
    const waits = job?.status === 'attente' && activeJob(video, 'analyse')?.status === 'en cours';
    fill(el, h('h3', {}, 'Balle'),
      done > 0 && h('p', { class: 'small' }, ball.left ? `Suivie dans ${done} de tes ${points(total)}.` : `Suivie dans ${total > 1 ? `tes ${points(total)}` : 'ton point'}.`),
      ['attente', 'en cours'].includes(job?.status) ? say(waits ? 'Elle sera suivie dès que l’analyse en cours sera finie.' : 'Suivi en cours. Tu peux continuer à valider.')
        : job ? say('Le suivi est arrêté. Tu peux le reprendre en haut de la page.')
        : [
          !done && [
            say('Il cherche la balle dans tes points et dessine son trajet sur la vidéo. Commence par un essai : le point ouvert et les suivants.'),
            h('button', { onclick: launch(true) }, 'Essayer sur 1 minute'),
          ],
          done > 0 && measured,
          done > 0 && ball.left > 0 && h('button', { onclick: launch(false) }, `Suivre dans ${ball.left > 1 ? `les ${ball.left} autres points` : 'le dernier point'}`),
          done > 0 && ball.left > 0 && say(`${cost[0].toUpperCase()}${cost.slice(1)}.`),
          !ball.left && ball.between > 5 && [
            h('button', { onclick: launch(false, true) }, 'Suivre aussi entre les points'),
            say(`Encore ${result?.vitesse ? `environ ${long(ball.between / result.vitesse)} de calcul` : `${long(ball.between)} de vidéo`}. Cela servira à reconnaître les pauses. À faire avant d’enregistrer tes mesures.`),
          ],
          !ball.left && ball.between <= 5 && say('Les pauses sont faites aussi.'),
        ],
      done > 0 && say('Rouge : la balle et son trajet. Orange : devinée entre deux images. Sous la vidéo, le vert montre quand elle est suivie. Elle ne change encore rien à la découpe.'),
      result?.note && h('p', { class: 'warn small' }, result.note));
  }
  return { el, draw };
}
