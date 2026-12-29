// Suivi de la balle : il part tout seul après chaque analyse, et laisse passer les autres tâches.
import { activeJob, api, attempt, fill, h, long, toast } from './base.js';

const CHIP = { mps: 'la puce graphique du Mac', cuda: 'la carte graphique', cpu: 'le processeur' };

const film = (s) => (s < 120 ? `${Math.round(s)} s` : long(s));

/** Panneau « Balle ». */
export function ballPanel(video, { refresh }) {
  const el = h('div', { class: 'panel stack' });
  const say = (...text) => h('p', { class: 'muted small' }, ...text);
  const launch = attempt(async () => {
    await api(`videos/${video.id}/balle`, {});
    toast('C’est parti. Tu peux continuer à valider pendant ce temps.');
    await refresh();
  });

  /** `ball` : points et secondes de vidéo où elle reste à suivre, `again` si c'est pour remplacer un ancien suivi ; `total` : nombre de points ; `winners` : fois où elle disait juste, et faux ; `faults` : pareil pour le joueur qui fait la faute. */
  function draw(ball, total, winners, faults) {
    el.hidden = !ball || !total;
    if (el.hidden) return;
    const job = activeJob(video, 'balle'), result = video.jobs.find((j) => j.kind === 'balle' && j.status === 'fini')?.result;
    const done = total - ball.left, points = `${total} point${total > 1 ? 's' : ''}`, waits = job?.status === 'attente';
    fill(el, h('h3', {}, 'Balle'),
      ball.again && ball.left > 0 && h('p', { class: 'small' }, 'Cette version voit mieux la balle : elle la suit de nouveau dans ce match. Ce que tu as noté ne change pas, seules les propositions peuvent changer.'),
      done > 0 && h('p', { class: 'small' }, ball.left ? `Suivie dans ${done} de tes ${points}.` : `Suivie dans ${total > 1 ? `tes ${points}` : 'ton point'}.`),
      waits ? say('Elle sera suivie dès que le reste sera fini.')
        : job?.status === 'en cours' ? say('Suivi en cours. Tu peux continuer à valider.')
        : job ? say('Le suivi est arrêté. Tu peux le reprendre en haut de la page.')
        : ball.left || ball.seconds > 5 ? [
          h('button', { onclick: launch }, done ? 'Suivre dans le reste' : ball.again ? 'La suivre de nouveau' : 'Suivre la balle'),
          say(result?.vitesse ? `Environ ${long(ball.seconds / result.vitesse)} de calcul. ` : `${film(ball.seconds)} de vidéo à regarder. `, 'Ensuite, cela se fera tout seul après chaque analyse.'),
        ]
        : result?.vitesse && say(`${film(result.secondes)} de vidéo en ${film(result.secondes / result.vitesse)}, sur ${CHIP[result.calcul] ?? result.calcul}.`),
      done > 0 && say('Rouge : la balle et son trajet. Orange : devinée entre deux images. Sous la vidéo, le vert montre quand elle est suivie.'),
      winners?.[0] + winners?.[1] >= 10 && say(`Elle aide à trouver qui gagne : dans tes points notés, elle seule disait juste ${winners[0]} fois sur ${winners[0] + winners[1]}.`),
      faults?.[0] + faults?.[1] >= 10 && say(`Pour une faute, elle aide à dire de qui. Dans celles que tu as notées, il aurait trouvé le bon joueur ${faults[0]} fois sur ${faults[0] + faults[1]}.`),
      result?.note && h('p', { class: 'warn small' }, result.note));
  }
  return { el, draw };
}
