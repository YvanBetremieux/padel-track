# Padel Track

Repère les points dans la vidéo d'un match de padel, retire les pauses, et sort des stats et des clips par joueur.

Le logiciel tourne entièrement sur ta machine, avec une page web locale comme interface. L'original reste où il est, et rien n'est envoyé. Internet sert seulement à l'installation, au téléchargement du modèle (une fois) et aux mises à jour.

## Installer (Mac)

Dans le Terminal :

```bash
git clone https://github.com/YvanBetremieux/padel-track.git ~/padel-track
```

Puis ouvre le dossier `padel-track` et double-clique sur **Padel Track.command**. Il installe ce qui manque, se met à jour, et ouvre la page. Laisse sa fenêtre ouverte tant que tu utilises le logiciel.

Sans le double-clic : `uv run --no-dev python -m padel`.

## Utiliser

Deux façons de découper un match : laisser le logiciel proposer les points (étapes 1 à 3), ou le faire toi-même.

**Découper moi-même** : dès que la vidéo est prête, sans terrain ni analyse. Regarde le match et appuie sur `Entrée` au service, puis à la fin du point. À la place du second `Entrée`, une touche de joueur (`1` à `4`) ou d'issue (`G` `D` `P` `S`) finit le point et le note en même temps. La lecture accélère entre les points et ralentit pendant, aux vitesses de ton choix. Chaque point est enregistré aussitôt, et déjà validé. Les flèches avancent ici de 5 s (1 s avec Maj). Sans analyse, les stats n'ont ni distance ni temps au filet.

1. **Terrain** : clique les repères du terrain (6 au minimum). Les lignes calculées se dessinent sur l'image. Passe ceux que tu ne vois pas, sans les deviner.
2. **Analyse** : essaie d'abord sur quelques minutes (durée au choix) pour voir la qualité et la vitesse, puis demande les 10 points suivants (ou 5, 20, 50, tous), ou lance le match entier : ce qui est déjà analysé n'est pas refait. Dans les deux cas, les points arrivent dans la liste au fur et à mesure, donc tu valides pendant que la recherche continue. Pour un match entier lancé de zéro, les premiers arrivent après 5 minutes de match lues, le temps de comprendre qui sert. La recherche des points suivants peut toujours garder quelques points d'avance. L'analyse reprend où elle en était après une pause ou un arrêt. « Le match commence ici », sous le lecteur, fait ignorer l'échauffement ; si des points déjà validés se retrouvent avant, un bouton permet de les reprendre.
3. **Points** : chaque point tourne en boucle, valide-le au clavier. Tape à ton rythme, par exemple `2` `D` `Entrée` : chaque touche se voit aussitôt et s'enregistre derrière, dans l'ordre. Le score se met à jour juste après. Sous la vidéo, une barre ne couvre que ce point : glisse dessus pour te placer, et coupe s'il contient deux échanges. Un curseur règle la découpe automatique, et deux marges fixent ce qui est gardé avant l'engagement et après le point.
   Après 20 points validés, le logiciel apprend de tes corrections, sur ta machine et tous matchs confondus : surtout à écarter les passages qui ressemblent à ceux que tu supprimes. Il se contrôle sur des points mis de côté, et ne change rien tant qu'il n'aide pas nettement ; il réessaie tous les 5 points validés. Une case permet de s'en passer pour un match.
   **Balle** : elle est suivie toute seule après chaque analyse, dans les points puis entre eux, et laisse passer tout ce que tu lances. Elle est entourée sur la vidéo, avec son trajet, et une ligne verte sous la vidéo montre quand elle est suivie. « Pause » puis « Abandonner » l'arrête pour ce match. Après une mise à jour qui voit mieux la balle, elle est suivie de nouveau, toute seule : ce que tu as noté ne change pas, seules les propositions peuvent changer.
   « Enregistrer mes mesures » crée un petit fichier (positions des joueurs et de la balle, instants des frappes, points corrigés) pour régler la découpe sur de vrais matchs. Il ne contient ni image, ni son, ni nom, et n'est envoyé nulle part.
   Pour repartir de zéro sans perdre ton travail : « Tous les matchs », puis « Recommencer à part ». L'analyse déjà faite est reprise, et l'original n'est pas touché.
4. **Stats et clips** : match sans les pauses (sans rien valider si tu veux), clips et montage par joueur, score jeu par jeu, points gagnés au service, points en CSV. Les points non validés y sont aussi, marqués comme tels.

**Ajouter un point oublié** : sous la vidéo, la barre du match se zoome comme dans un logiciel de montage (`+` et `−`, ou pince à deux doigts ; deux doigts sur le côté pour avancer). On y voit les points numérotés, les trous entre eux, la vitesse des joueurs et les frappes. Clique ou glisse jusqu'au début du point oublié, puis `A`. Tire ensuite sur ses bords blancs pour l'ajuster. La barre fine, en dessous, montre le match entier : son cadre se fait glisser. Un extrait très long cache souvent deux points : place-toi au début du second et coupe avec `C`.

**Score** : il se compte tout seul sur tous les extraits, même ceux que tu n'as pas validés, et les services lus dans la vidéo le contrôlent. L'autre équipe sert dès qu'un jeu est fini, et le serveur change de côté à chaque point : si les deux ne collent pas, **Points** te montre les endroits à vérifier un par un, sous la vidéo (point oublié, extrait qui n'est peut-être pas un point, deux points dans un extrait, extrait en double, gagnant douteux, par exemple si l'ordre des serveurs casse au milieu d'un set). Pour un point oublié, un bouton crée l'extrait autour du service, un autre dit que ce n'était pas un point. Si l'extrait ne montre qu'une première balle ratée, « Seulement la première balle » (`B`) le réunit au point qui suit, sans toucher à ce que tu y as noté. Rien n'est corrigé sans toi. Ce que tu as noté compte toujours : « ? » ne reste que là où un gagnant manque, ou après la fin du jeu. Si tes notes ne donnent pas la fin d'un jeu alors que l'autre équipe se met à servir, une ligne le dit sous ce jeu, explique pourquoi, et te demande juste qui l'a gagné (`T` ou `Y`) : la suite est recomptée à partir de là. En bas de **Points**, le tableau du match montre tous les jeux : un clic sur un jeu y mène, et ses points s'affichent dessous. Un point rangé dans le mauvais jeu se déplace là d'un clic. Tu peux aussi y changer le serveur ou le score à n'importe quel point, par exemple si la vidéo commence en plein set : la suite est recomptée à partir de là. Avantages ou point en or se règle dans **Stats et clips**.

**Score affiché dans l'image** : certains clubs incrustent dans la vidéo un tableau (TEAM A, TEAM B, sets et jeux) que les joueurs remplissent. S'il y en a un, il est lu tout seul, en quelques secondes, et il dit qui a gagné chaque jeu, même quand les joueurs ont mal compté leurs points. Tes notes ne changent pas. Personne ne l'a rempli, ou il parle d'un autre match : il est ignoré. Le logiciel cherche seul quelle équipe est sur la première ligne ; si tes notes ne suffisent pas encore à le dire, règle-le en bas de **Points**, où tu peux aussi choisir de ne pas t'en servir.

**Qui gagne** : le logiciel propose l'équipe qui gagne chaque point, d'après le dernier trajet de la balle et le score, et dit pourquoi. Tu confirmes d'une touche. Le plus rapide : dès que l'analyse et le suivi de la balle sont finis, clique sur « Répondre », sans rien valider avant. Il ne demande que le dernier point des jeux où il hésite, car celui qui gagne ce point gagne le jeu. Il propose, il ne tranche pas : un gagnant que tu n'as pas confirmé n'entre pas dans les stats. Le joueur et l'issue restent à noter si tu veux les stats par joueur.

**Qui est qui** : dans chaque équipe, les deux joueurs sont reconnus à leur place, gauche ou droite, et à la couleur du haut. Quand les équipes changent de côté, deux partenaires ont pu échanger leurs places : c'est alors l'écart de couleur entre eux qui décide. S'il est trop faible pour être sûr, **Points** te demande une fois si les prénoms sont les bons, et ta réponse vaut pour la suite.

**De qui est la faute** : dès que l'équipe qui perd est connue ou proposée, le logiciel propose lequel des deux joueurs a fait la faute, d'après la balle et les frappes. `D` ou `P` note la faute et ce joueur d'un coup ; `1` à `4` le corrige. Il ne sait pas dire si c'était un coup gagnant ou une faute, ni si elle était provoquée : c'est à toi de le voir. À partir de 40 fautes notées, ce sont les tiennes qui règlent ces indices.

| Touche | Action |
| --- | --- |
| `T` `Y` | l'équipe qui gagne le point : la première, la seconde |
| `1` à `4` | joueur qui joue la dernière balle (pour une faute, celui qui la rate) |
| `G` `D` `P` `S` | coup gagnant, faute directe, faute provoquée, double faute au service (`D` et `P` notent aussi le joueur proposé) |
| `5` `6` | après une faute provoquée : l'adversaire qui l'a provoquée (facultatif) |
| `B` | première balle de service ratée ; pendant la vérification du score : « cet extrait n'est que la première balle » |
| `Entrée` | valider et passer au suivant |
| `O` `N` | pendant la vérification du score : oui, non (`Entrée` passe au suivant) |
| `⌫` `Z` | supprimer, annuler |
| `E` | point à remettre (balle d'un autre terrain, doute sur une balle) : il ne compte pour personne |
| `L` `R` | allonger la fin d'1 s (pendant une question : `I` et `L` ajoutent 3 s au début et à la fin, si le clip est trop court pour voir qui gagne), la rogner d'une demi-seconde (le début se règle à la souris) |
| `I` `O` | début ici, fin ici ; si le reste de l'extrait contient un autre point, il est ajouté à la liste |
| `C` `F` | couper, fusionner avec le suivant |
| `A` | un point commence ici. Si cet instant est déjà dans un point, on te demande s'il faut le couper là, ou aller voir juste après |
| `M` | le match commence à ce point, ce qui précède est ignoré |
| `X` | changement de côté à partir d'ici |
| `J` `K` | prénoms inversés : échanger les joueurs 1 et 2, les joueurs 3 et 4, à partir d'ici ou sur ce point seulement (au choix à côté) |
| `V` | couper le son, le remettre ; le curseur à côté le baisse. Le réglage est gardé d'une fois sur l'autre |
| `Espace` `←` `→` `↑` `↓` | lecture, 1 s avant ou après, point précédent ou suivant |

Tes matchs et tout ce que le logiciel produit sont dans `~/Library/Application Support/Padel Track`, en dehors du dossier du logiciel : tu les retrouves après une mise à jour ou une réinstallation. Supprimer ce dossier remet tout à zéro.

## Comment ça marche

- `video.py` : lecture par timestamps réels, bandes noires, encodage avec ffmpeg (VideoToolbox sur Mac)
- `court.py` : homographie et distorsion à partir des repères
- `detect.py` : RF-DETR (Apache 2.0), 6 images par seconde, en deux vues : tout le terrain, et un zoom sur le fond
- `ball.py` : suivi de la balle. Un petit réseau (373 000 paramètres, `ball.npz`, 0,7 Mo) la cherche dans l'image entière, d'après trois instants et le fond, puis ce qu'il a vu est relié en trajectoires. Ce qui ne bouge pas (balle au sol, lumière) est écarté. Il a appris sur 16 échanges d'un seul match, vus d'une caméra fixe. Dans des échanges de ce match qu'il n'avait pas vus, il suit 9 balles visibles sur 10 ; une raquette de la couleur de la balle le trompe encore. Sur un terrain ou un éclairage très différent, il peut se tromper davantage. Quand une version arrive avec un nouveau réseau, les matchs déjà suivis sont refaits tout seuls
- `flight.py` : trajets de la balle en 3D, avec une seule caméra. Sa place est retrouvée d'après la taille des joueurs, puis chaque vol d'après la pesanteur. Quand le dernier rebond se voit, le perdant est le bon 3 fois sur 4 (un seul match vérifié) ; quand la balle est perdue de vue avant, c'est pile ou face
- `blame.py` : lequel des deux joueurs fait la faute, d'après l'endroit où passe et arrive la balle, et la dernière frappe. Le bon joueur 53 fois sur 70 sur un seul match, le gagnant étant connu (au hasard : 35)
- `tracks.py` : suivi des 4 joueurs, agitation et frappes, identité et changements de côté
- `serves.py` : découpe en points d'après les services (placement, montée au filet, changement de côté à chaque point, rotation des serveurs) ; si on ne les lit pas bien, la découpe se contente des courses et des frappes. Règles vérifiées sur les deux finales annotées de [PadelTracker100](https://doi.org/10.5281/zenodo.17020011) (CC BY 4.0)
- `learn.py` : tri des passages en trop et découpe appris des corrections (régressions logistiques), avec contrôle sur des points mis de côté
- `measures.py` : positions, frappes et corrections des matchs analysés, dans un petit fichier à donner si on le souhaite
- `audio.py` : frappes dans le son, s'il y en a
- `tally.py` : lecture du tableau de score incrusté dans l'image, en comparant ses chiffres à des dessins faits avec huit polices libres (`digits.npz`, 63 Ko). Sur 15 extraits d'un vrai match, 443 images lues sur 443 (chiffres 0 à 4 ; les autres sur des tableaux redessinés). Sur les 10 jeux de son premier set, sans aucune note, le score passe de 1 jeu juste à 10. Un seul modèle de tableau est connu
- `score.py` : score et serveur, en cherchant la suite de points qui respecte le mieux à la fois tes notes, les services lus, la balle et les règles
- `worker.py`, `app.py`, `points.py`, `store.py` : tâches de fond, serveur local, corrections, base SQLite

```bash
uv run pytest
```

Les tests utilisent un match simulé (`tests/simulate.py`), à la vérité connue. Ils vérifient la chaîne, pas la qualité sur une vraie vidéo : celle-ci se mesure dans l'onglet Points, à mesure que tu valides.
