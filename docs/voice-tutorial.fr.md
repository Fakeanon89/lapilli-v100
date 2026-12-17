# La voix, pas à pas

Parlez à votre modèle, et écoutez-le répondre. Cette page vous mène de rien à une conversation, puis à votre téléphone, en une dizaine de
minutes, dont la plus grande part pour le téléchargement. *[In English](voice-tutorial.md)*

1. [Comment ça marche](#comment-ça-marche)
2. [Avant de commencer](#avant-de-commencer)
3. [Étape 1 : l'allumer](#étape-1--lallumer)
4. [Étape 2 : parler](#étape-2--parler)
5. [Étape 3 : une télé allumée, d'autres personnes](#étape-3--une-télé-allumée-dautres-personnes)
6. [Étape 4 : depuis un téléphone ou une tablette](#étape-4--depuis-un-téléphone-ou-une-tablette)
7. [La régler à votre goût](#la-régler-à-votre-goût)
8. [Si quelque chose ne va pas](#si-quelque-chose-ne-va-pas)
9. [L'éteindre, ou l'enlever](#léteindre-ou-lenlever)

Chaque option, et comment chaque partie a été mesurée, sont dans [la page de la voix](voice.md) (en anglais).

## Comment ça marche

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="img/voice/how-fr-dark.png"><img src="img/voice/how-fr-light.png" alt="La boucle d'une conversation à voix haute. Dans votre navigateur : le micro et le haut-parleur. Sur la machine qui fait tourner Lapilli : 1, à qui est la voix ; 2, avez-vous fini ; 3, l'oreille écrit vos mots ; 4, votre modèle répond ; 5, la voix dit chaque phrase. 0,7 s de votre dernier mot à son premier son ; parlez par-dessus, elle s'arrête." width="860"></picture></p>

1. **À qui est la voix ?** Un petit réseau isole une voix dans le son de la pièce : la vôtre. Ce que dit la télé s'arrête là.
2. **Avez-vous fini ?** À chaque pause, il regarde comment sonnait votre voix et ce que disent vos mots. *« Je voudrais, euh… »* n'est pas une
   phrase finie : il attend.
3. **L'oreille** écrit ce que vous avez dit.
4. **Votre modèle** répond. C'est celui de la discussion, inchangé : vos mots lui arrivent comme un message tapé au clavier, et toute la
   conversation est écrite dans la discussion.
5. **La voix** dit chaque phrase dès que le modèle l'a écrite.

De votre dernier mot au premier son de la réponse, il se passe environ 0,7 s (Qwen3.6-35B-A3B sur une V100, l'oreille sur une autre). Parlez
par-dessus la voix : elle s'arrête pour vous écouter.

**Rien de ce que vous dites ne sort de votre machine.** Internet sert une fois, pour télécharger les fichiers. Et la voix ne prend rien à la
vitesse d'un modèle qui tourne sur ses seules cartes, et 1 à 3 % à celle du Flash-Next, qui calcule aussi sur le processeur
([les chiffres](voice.md#on-which-card-or-on-the-processor)).

## Avant de commencer

- **Lapilli 0.14 ou plus récent, avec un modèle qui répond quand vous tapez un message.** Si vous n'en êtes pas là, commencez par le
  [démarrage rapide](../README.fr.md#démarrage-rapide-windows).
- **Sur la machine qui fait tourner Lapilli** : 1 Go sur le disque pour une langue, et 4 Go de mémoire libre, dont la voix prend moins de 2
  pendant que vous parlez. Rien d'autre à installer : elle apporte ses propres programmes. Il ne faut pas de deuxième carte : tout peut tourner
  sur le processeur. Si le modèle laisse une de vos V100 libre, une meilleure oreille et d'autres voix peuvent s'y mettre
  ([La régler à votre goût](#la-régler-à-votre-goût)).
- **Sur l'appareil devant lequel vous parlez** : un navigateur récent, un micro, et un haut-parleur ou un casque. C'est le micro de *cet*
  appareil-là, celui qui montre la page : votre PC, votre téléphone, et pas le serveur dans la pièce d'à côté.

Essayé dans Chromium, Firefox et WebKit (le moteur de Safari, sur un ordinateur : nous n'avons pas d'iPhone), avec le serveur sous Windows et sous
Linux. Sous Linux, ce que la page télécharge tourne sur le processeur ; pour une oreille ou une voix sur une V100,
[compilez speech.cpp](voice.md#speechcpp-on-a-v100) une fois, ou prenez l'[image Docker](platforms.md#container-image), qui le contient. L'archive
Windows l'a déjà.

## Étape 1 : l'allumer

Ouvrez la page (`http://127.0.0.1:8080/` sur la machine elle-même). Elle s'ouvre en anglais ; pour l'avoir en français, comme dans les images qui
suivent : **About** (le bouton ⓘ au bout des onglets), puis **Page settings** > **Page language** > **Français**.

Ouvrez **À propos**, puis sa rubrique **Voix**.

<p align="center"><img src="img/voice/install-fr.png" alt="La rubrique Voix qu'on vient d'allumer : 1, l'interrupteur Mode vocal ; 2, les licences à accepter ; 3, le bouton Télécharger ; dessous, la langue parlée" width="760"></p>

1. Allumez **Mode vocal**. La rubrique dit ce qu'elle doit télécharger. Cette liste suit **Langue que tu parles**, juste dessous : si ce n'est pas la
   bonne, choisissez d'abord la vôtre.
2. Lisez les licences (chaque nom ouvre son texte), puis cochez **J'accepte ces licences**.
3. Cliquez sur **Télécharger**.

| Dans la liste | Taille | À quoi ça sert |
|---|---|---|
| Écoute | 79 Mo | entend que quelqu'un parle, et quand il a fini |
| Le filtre des autres voix | 101 Mo | trouve votre voix parmi les autres |
| Cohere Transcribe 2.0 nano, l'oreille | 477 Mo | écrit ce que vous avez dit |
| Voix en français | 375 Mo | les voix qui vous répondent : il y en a 27 |

<p align="center"><img src="img/voice/downloading-fr.png" alt="Le téléchargement en cours : ce qui est arrivé, la vitesse, le temps qui reste, et le bouton qui l'arrête" width="760"></p>

Chaque fichier vient de la page de ses auteurs et se contrôle à l'arrivée. Si la connexion est coupée, ou si vous arrêtez le téléchargement, il
reprend de là la fois suivante. Quand tout est là, la rubrique montre **Parler maintenant**.

<p align="center"><img src="img/voice/ready-fr.png" alt="La rubrique Voix quand tout est téléchargé : le micro est dans la discussion, à côté du bouton d'envoi, et un bouton Parler maintenant" width="760"></p>

## Étape 2 : parler

Allez dans **Discussion**. Il y a maintenant un micro (1) à côté du bouton d'envoi : cliquez dessus (**Parler maintenant**, dans la rubrique Voix, fait la
même chose).

<p align="center"><img src="img/voice/mic-fr.png" alt="La zone de saisie de la discussion, avec le micro à côté du bouton d'envoi" width="760"></p>

Le navigateur demande une fois si la page peut se servir du micro : **autorisez-la**. Puis dites quelque chose, par exemple *« Bonjour !
Explique-moi en deux phrases ce qu'est un trou noir. »*, et taisez-vous. Il n'y a rien d'autre à cliquer.

L'orbe dit où vous en êtes :

<p align="center"><img src="img/voice/orb-fr.png" alt="L'orbe dans ses quatre états : Je t'écoute ; Je t'entends ; Je réfléchis ; Touche l'orbe pour m'interrompre" width="720"></p>

- **Je t'écoute** : à vous.
- **Je t'entends** : vous parlez.
- **Je réfléchis…** : le modèle a vos mots.
- **Touche l'orbe pour m'interrompre** : il répond.

Et à tout moment :

- **Interrompez-le.** Parlez, simplement, comme à quelqu'un : *« attends »*, ou votre question suivante. Avec une télé allumée, un mot très court
  peut lui échapper : dites-en un peu plus. Toucher l'orbe marche toujours.
- **Prenez votre temps.** Hésitez, cherchez vos mots : quand votre phrase semble inachevée, il attend la suite. Si vous continuez alors qu'il
  commence à répondre, il s'arrête, et ce que vous ajoutez rejoint le même message.
- **Coupez le micro** avec le bouton de gauche.
- **Revenez au clavier** avec le bouton de droite, ou Échap. Tout ce qui a été dit est écrit dans la discussion : continuez en tapant, ou cliquez de
  nouveau sur le micro.

## Étape 3 : une télé allumée, d'autres personnes

Un micro entend toute la pièce. **Qui il écoute**, dans la rubrique Voix, dit quoi en faire :

| | Il écoute | À choisir quand |
|---|---|---|
| **Une voix** (au départ) | la voix qui commence la conversation | il n'y a que vous, ou presque |
| **Ma voix** | les voix enregistrées ici, et aucune autre | une télé ou une radio est allumée, des gens parlent près de vous |
| **Tout le monde** | toute la pièce | vous êtes plusieurs à lui parler ensemble |

**Ma voix** demande une seule chose, une seule fois : lire quelques phrases à voix haute.

<p align="center"><img src="img/voice/record-fr.png" alt="Enregistrer sa voix : 1, Ma voix est choisie ; un court texte à lire, un nom ; 2, le bouton Commencer la lecture" width="760"></p>

1. Choisissez **Ma voix**.
2. Écrivez un nom, cliquez sur **Commencer la lecture**, et lisez le texte avec votre voix de tous les jours, dans le micro dont vous vous servirez.
   Un moment calme vaut mieux, sans être obligatoire.

<p align="center"><img src="img/voice/reading-fr.png" alt="La lecture en cours : la barre est presque pleine, et 3, le bouton J'ai fini peut être pressé" width="760"></p>

3. Allez jusqu'au bout du texte, puis cliquez sur **J'ai fini**.

<p align="center"><img src="img/voice/recorded-fr.png" alt="La voix enregistrée dans la liste, avec les boutons pour l'écouter et pour l'effacer, et Ajouter une voix" width="760"></p>

À partir de là, il ne répond qu'aux personnes de cette liste. Elles peuvent être huit (**Ajouter une voix**). Ce que vous avez lu reste, en un
court son, dans le dossier de la voix de cette machine : la flèche le fait entendre, la corbeille l'efface.

Pendant une conversation, quand quelqu'un d'autre parle aussi près que vous et qu'il est ignoré, la page dit **Une autre voix, ignorée**. Si c'était
vous, cliquez sur **C'était moi**.

## Étape 4 : depuis un téléphone ou une tablette

Les navigateurs ne donnent le micro qu'aux pages sûres : celles en `https`, et le `localhost` de la machine elle-même. Le serveur doit donc répondre
en `https`, et c'est l'affaire d'un interrupteur.

1. **Ouvrez le serveur aux autres appareils.** Il ne répond qu'à sa propre machine, sauf s'il est démarré avec `--host 0.0.0.0` : ajoutez-le à la
   commande qui le démarre, et redémarrez-le. Sur un réseau partagé avec d'autres, ajoutez aussi `--api-key CLÉ`, et tapez cette clé une fois sur
   chaque appareil, dans **À propos** > **Réglages de la page**. Si Windows interroge à propos du pare-feu, autorisez les réseaux privés.
2. **Sur la machine du serveur**, dans la rubrique Voix, allumez **Micro des autres appareils** (1). La rubrique montre l'adresse de
   votre serveur (2).

<p align="center"><img src="img/voice/phone-switch-fr.png" alt="Micro des autres appareils allumé (1), et l'adresse en https à ouvrir sur le téléphone (2)" width="760"></p>

3. **Sur le téléphone**, relié au même Wi-Fi, ouvrez cette adresse en `https`.
4. **Le navigateur avertit, une fois.** Le serveur a fait son certificat lui-même, aucune autorité ne s'en porte garante. Sur votre réseau, avec votre
   machine, c'est normal :

   | Navigateur | Où appuyer |
   |---|---|
   | Chrome | **Paramètres avancés**, puis **Continuer vers le site …** |
   | Edge | **Avancé**, puis **Continuer vers …** |
   | Firefox | **Avancé…**, puis **Accepter le risque et poursuivre** |
   | Safari | **Afficher les détails**, puis le lien **visiter ce site web** |

5. Touchez le micro, autorisez-le, et parlez.

<p align="center"><img src="img/voice/phone-fr.png" alt="Une conversation à voix haute sur un téléphone : les questions, les réponses, et l'orbe pendant qu'il parle" width="280"></p>

Si vous avez ouvert la page en `http://` sur le téléphone, rien n'est perdu : le micro propose **Ouvrir en https**, et il suffit d'y toucher. Avec un
certificat à vous, il n'y a plus d'avertissement : voir [From a phone or another PC](voice.md#from-a-phone-or-another-pc).

Si le Wi-Fi se fige au milieu d'une phrase, la page dit **Je me reconnecte…**, puis reprend où elle en était.

## La régler à votre goût

<p align="center"><img src="img/voice/voices-fr.png" alt="Les voix à écouter et à choisir, Mains libres ou Appuyer pour parler, et le curseur Patience" width="760"></p>

- **Voix** : toucher une voix la fait entendre, et la choisit.
- **Langue que tu parles** : français, anglais, ou **Les deux**. Avec ce dernier choix, vous pouvez passer de l'un à l'autre dans la même
  conversation, et chaque réponse est lue par une voix de sa langue.
- **Pour parler** : **Mains libres**, ou **Appuyer pour parler** : gardez l'orbe appuyé, ou la barre d'espace, pendant que vous parlez. Dans un
  endroit bruyant, c'est le plus sûr.
- **Patience** : combien de temps il attend quand votre phrase semble inachevée, 2 secondes au départ. Plus s'il vous coupe, moins s'il vous fait
  attendre.
- **Réfléchir avant de répondre à voix haute** : éteint, il répond tout de suite. Allumé, le modèle réfléchit d'abord, en silence.

**Plus de réglages** montre quelle oreille et quelle voix sont en service, où elles tournent, et pourquoi :

<p align="center"><img src="img/voice/more-fr.png" alt="Plus de réglages sur une machine à deux V100 : la grande oreille et Qwen3-TTS 1,7B sur la carte 1, dont le modèle ne se sert pas ; l'oreille, le modèle de voix, où chacun tourne, et la façon de parler" width="760"></p>

- **L'oreille** : la grande fait deux fois moins de fautes sur les phrases très courtes. Si le modèle laisse une de vos V100 libre, téléchargez-la
  (2,1 Go, dans **Fichiers sur ce serveur**, tout en bas) : elle s'y met d'elle-même.
- **Modèle de voix** : **Pocket** est léger, et tourne sur le processeur. **Qwen3 0,6B** et **1,7B** (1,1 et 2,1 Go à télécharger)
  demandent une V100 dont le modèle ne se sert pas ; au 1,7B, vous pouvez dire **Sa façon de parler** : *Calmement, avec chaleur*.
- **Consigne donnée au modèle** : la phrase qui lui demande des réponses courtes, faites pour être entendues. Changez-la comme vous voulez.

## Si quelque chose ne va pas

| Ce que vous voyez | Que faire |
|---|---|
| Pas de micro à côté du bouton d'envoi | Le mode vocal est éteint : allumez-le dans **À propos** > **Voix**. |
| *Il manque des fichiers pour la voix* | **À propos** > **Voix**, puis **Télécharger**. |
| *Cette machine manque de mémoire pour la voix* | Fermez un programme sur le serveur : la voix laisse toujours 2 Go aux autres. |
| *Le micro demande une page sécurisée* | Cette page a été ouverte en `http` depuis un autre appareil : cliquez sur **Ouvrir en https** ([étape 4](#étape-4--depuis-un-téléphone-ou-une-tablette)). |
| *Le navigateur a refusé le micro* | Cliquez sur l'icône à côté de l'adresse de la page, autorisez le micro, puis rechargez la page. |
| *Aucun micro n'a été trouvé*, *Un autre programme se sert du micro* | Branchez-en un, ou fermez l'autre programme ; puis regardez quel micro votre système utilise. |
| Il écrit ce que dit la télé | Elle a parlé avant vous, et c'est elle qu'il suit. Choisissez **Ma voix**, et enregistrez la vôtre ([étape 3](#étape-3--une-télé-allumée-dautres-personnes)). |
| *Une autre voix, ignorée*, et c'était vous | Cliquez sur **C'était moi**. Si cela arrive souvent, enregistrez de nouveau votre voix, avec ce micro. |
| Il répond avant que vous ayez fini | Montez **Patience**. |
| Il vous fait attendre | Baissez **Patience**. Si quelqu'un d'autre parle dans la pièce, choisissez **Ma voix**. |
| Il ne s'arrête pas quand vous parlez | Dites deux ou trois mots de plus, ou touchez l'orbe. |
| *Le micro entend la voix* | Le haut-parleur est fort, et ce navigateur laisse passer son écho : un casque, ou un volume plus bas. |
| *Il entend tout le monde maintenant* | Ce processeur ne tient pas le filtre, ou le filtre s'est arrêté : **Appuyer pour parler**, là où d'autres parlent. |
| *Cette réponse n'est pas dite à voix haute* | La voix s'est arrêtée ; la réponse est écrite quand même. **Moniteur** (l'onglet au tracé de pouls) > **Journal** dit pourquoi. |
| *La connexion avec le serveur a été perdue* | Le serveur n'a pas répondu pendant trente secondes. Vérifiez-le, et le Wi-Fi, puis cliquez de nouveau sur le micro. |
| La première conversation de la journée démarre lentement | Les programmes de la voix démarrent avec elle, en quelques secondes, et s'arrêtent dix minutes après la dernière. |

**Moniteur** > **Journal** garde ce que dit chaque partie. Si vous [signalez un problème](https://github.com/chris83-dev/lapilli-v100/issues), joignez
ses dernières lignes (relisez-les d'abord : elles peuvent nommer vos dossiers), votre navigateur, et ce que **Plus de réglages** dit être en service.

## L'éteindre, ou l'enlever

Éteignez **Mode vocal**, et plus rien n'en tourne. Ses fichiers restent, pour la prochaine fois. Pour libérer le disque, ouvrez **Plus de réglages**,
puis **Fichiers sur ce serveur** : chaque corbeille enlève une partie.

<p align="center"><img src="img/voice/files-fr.png" alt="Les fichiers de la voix sur ce serveur, chacun avec sa taille, un bouton pour l'effacer ou pour le télécharger" width="760"></p>

## Pour aller plus loin

- [La voix](voice.md) (en anglais) : ce qu'est chaque partie, comment elle a été mesurée, toutes les options de la ligne de commande.
- [Avec l'API d'OpenAI](voice.md#with-openais-api) : la même oreille et les mêmes voix pour vos propres programmes.

Retour au [README](../README.fr.md).
