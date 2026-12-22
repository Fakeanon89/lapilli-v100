<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/lapilli-banner-dark.png">
    <img src="docs/img/lapilli-banner-light.png" alt="Lapilli : Basalt sur cartes NVIDIA V100. Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, Gemma 4 26B A4B, DaisyRose-27B, Tinfield-1, images et vidéo, voix" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/chris83-dev/lapilli-v100/releases"><img src="https://img.shields.io/github/v/release/chris83-dev/lapilli-v100?label=version&color=c2410c" alt="Dernière version"></a>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20V100%20%C2%B7%20sm__70-76b900" alt="GPU : NVIDIA V100, sm_70">
  <img src="https://img.shields.io/badge/CUDA-12.6%20%C3%A0%2012.9-0b6bcb" alt="CUDA 12.6 à 12.9">
  <img src="https://img.shields.io/badge/syst%C3%A8me-Windows%20%7C%20Linux-57534e" alt="Systèmes : Windows et Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-57534e" alt="Licence : MIT"></a>
</p>

<p align="center">
  <b>Votre V100 n'a pas dit son dernier mot.</b><br>
  Un portage de <a href="https://github.com/jesdga95/basalt">Basalt</a> pour Volta (compute capability 7.0), avec une page de
  discussion, une voix, des images et des vidéos, et un moniteur en direct.
</p>

<p align="center">
  <a href="#les-modèles">Modèles</a> ·
  <a href="#images-et-vidéo">Images et vidéo</a> ·
  <a href="#la-voix">Voix</a> ·
  <a href="docs/voice-tutorial.fr.md">Guide de la voix</a> ·
  <a href="#modèles-recommandés">Téléchargements</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#nouveautés-de-la-v017">Nouveautés</a> ·
  <a href="#essayé-par-la-communauté">Communauté</a> ·
  <a href="#démarrage-rapide-windows">Démarrage rapide</a> ·
  <a href="#compiler">Compiler</a> ·
  <a href="README.md">English</a>
</p>

Basalt ne vise que Blackwell (sm_120). Lapilli est pour les cartes V100 seulement (sm_70) : pour une carte Blackwell, prenez
Basalt. Un seul `basalt.exe` fait tourner sept des onze familles de modèles de Basalt sur des cartes V100, et leurs versions
réentraînées passées par le convertisseur de Basalt ; le serveur garde les API OpenAI et Anthropic de Basalt et sert la page
de Lapilli à `/` (le tableau de bord de Basalt passe à `/dashboard`). L'onglet **Images** (au paysage encadré) de la page
dessine, retouche et filme, avec le son, par le `sd-server` de [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), sur les
mêmes cartes. Et vous pouvez parler au modèle et l'entendre répondre ([La voix](#la-voix)).

*Les lapilli sont les petits fragments que projette un volcan : de petits morceaux de basalte.*

<p align="center"><img src="docs/img/lapilli-chat.png" alt="La page de discussion de Lapilli : une question, la réflexion repliée et la réponse mise en forme, avec son tableau" width="860"></p>
<p align="center"><img src="docs/img/lapilli-images.png" alt="L'onglet Images : une image faite par Qwen Image 2.1 Turbo d'après une description" width="390">&nbsp;&nbsp;<img src="docs/img/lapilli-video.png" alt="L'onglet Images avec LTX-2.3 Video : une vidéo avec son son, prête à jouer" width="462"></p>
<p align="center"><img src="docs/img/lapilli-monitor.png" alt="Le Moniteur pendant l'écriture : l'état du modèle, la vitesse d'écriture, les deux V100 et le processeur" width="600">&nbsp;&nbsp;<img src="docs/img/lapilli-phone.png" alt="La page de discussion sur un téléphone" width="178"></p>
<p align="center"><img src="docs/img/lapilli-about-fr.png" alt="La fenêtre À propos : les réglages de la page, « Garder les conversations et les images sur le serveur » allumé, et ce que garde le serveur" width="860"></p>
<p align="center"><img src="docs/img/lapilli-settings.png" alt="La rubrique Réglages du moteur du Flash-Next : la longueur du contexte, la lecture des images, les brouillons et le même texte à chaque fois, gardés pour chaque modèle" width="600"></p>
<p align="center"><img src="docs/img/lapilli-experts.png" alt="L'onglet Experts : les 24 576 experts du Flash-Next, selon l'endroit où ils sont gardés et la fréquence de leurs lectures" width="860"></p>
<p align="center"><sub>La page de discussion et la même page sur un téléphone, avec le Qwen3.8-Flash-Next sur deux V100 ; une image faite par
Qwen Image 2.1 Turbo et une vidéo avec son son faite par LTX-2.3, dans l'onglet Images ; le Moniteur (l'onglet au tracé de pouls) et
l'onglet Experts (aux trois hexagones), les 24 576 experts du Flash-Next, pendant l'écriture d'un code ; la fenêtre À propos (le
bouton ⓘ au bout des onglets), avec les conversations et les images gardées par le serveur ; la rubrique Réglages du moteur du
Flash-Next. Captures de cette version. La page s'ouvre en anglais, et passe en français dans About, <b>Page settings</b>.</sub></p>

> Fondé sur Basalt 0.10.0 (`a4cfc94f`, 19 décembre 2026). Fourni tel quel, sans assistance (voir [Assistance](#assistance)).

## Les modèles

| | Cartes | Paquet | Vitesse d'écriture | Lecture du message | Justesse contre le BF16 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B**<br><sub>mélange d'experts, 35B dont 3B actifs</sub> | **1 × V100** | 45,4 Go, le paquet officiel, ou sa version GPTQ (voir plus bas) | **147** jetons/s avec son brouillon sur une conversation, 186 sur une sortie structurée | 5 165 jetons/s à 4K, 5 077 à 16K, 4 963 à 32K | KLD 0,08923, même 1er choix 92,85 % (sa suite de conversations) ; GPTQ : 0,07022, 93,68 % |
| **Qwen3.6-35B-A3B**<br><sub>mélange d'experts, 35B dont 3B actifs</sub> | **1 × V100** | 22,6 Go, le paquet officiel | **303** jetons/s avec son brouillon sur une conversation, 496 sur une sortie structurée | 7 059 jetons/s à 4K, 6 113 à 16K, 5 063 à 32K | KLD 0,01218, même 1er choix 96,79 % (sa suite de conversations) |
| **Qwen3.8-27B**<br><sub>dense, NVFP4</sub> | **1 × V100** | 21 Go, le paquet officiel | **93** jetons/s avec ses brouillons sur une conversation, 234 sur une sortie structurée | 1 351 jetons/s à 4K, 1 232 à 16K, 1 102 à 32K | KLD 0,02286, même 1er choix 93,45 % |
| **Inkling 2 Mini**<br><sub>mélange d'experts, 26B</sub> | **1 × V100** | 19,7 Go, le paquet officiel `DQ8` | **137** jetons/s avec son brouillon DSpark sur une conversation, 262 sur une sortie structurée ; **149** et 259 avec DFlash 2 | 3 038 jetons/s à 4K, 2 707 à 16K, 2 448 à 32K | KLD 0,00290, même 1er choix 97,82 % |
| **DaisyRose-27B**<br><sub>le 27B réentraîné</sub> | **1 × V100** | 23,7 Go, converti (voir plus bas) | **73** jetons/s avec son brouillon sur une conversation, 204 sur une sortie structurée | 1 360 jetons/s à 4K, 1 236 à 16K, 1 101 à 32K | KLD 0,02474, même 1er choix 92,24 % |
| **Gemma 4 26B A4B**<br><sub>mélange d'experts, entrée d'images</sub> | **1 × V100** | 18,4 Go, le paquet officiel | **221** jetons/s avec son brouillon sur une conversation, 351 sur une sortie structurée | 4 596 jetons/s à 4K, 3 880 à 16K, 3 202 à 32K | KLD 0,03057, même 1er choix 96,17 % (sa suite de conversations) |
| **DeepSeek-V4.1-Flash Coder**<br><sub>192 experts, IQ2_XXS</sub> | 2 × V100 | 192 Go, converti (voir plus bas) | **96** jetons/s sur du code, 64 sur du texte, avec son brouillon DSpark | 532 jetons/s à 4K | pas de référence BF16 pour ce paquet ([voir plus bas](#le-détail-des-mesures)) |
| **Qwen3.8-Flash-Next**<br><sub>mélange d'experts</sub> | 2 × V100 | 115 Go, `UD-Q4_K_XL` | **145** jetons/s sur une longue réponse avec réflexion, 103 sur une courte | 2 980 jetons/s à 4K, 3 524 à 16K, 3 432 à 32K | KLD 0,04945, même 1er choix 92,75 % |
| **Tinfield-1**<br><sub>le Flash-Next réentraîné</sub> | 2 × V100 | 115 Go, converti (voir plus bas) | **147** jetons/s sur une longue réponse avec réflexion, 103 sur une courte | 2 993 jetons/s à 4K, 3 529 à 16K, 3 437 à 32K | contre le BF16 du Flash-Next : KLD 0,04867, même 1er choix 92,82 % |
| **Hy4-flash**<br><sub>220B, dont 12B actifs</sub> | 2 × V100 | 159 Go, le paquet officiel | **81** jetons/s sur une longue réponse avec réflexion, 90 sur du code | 502 jetons/s à 4K, 844 à 16K | KLD 0,21097, même 1er choix 86,20 % |

Mesuré sur une seule machine : 2 × V100-SXM2 32 Go à leur limite de puissance d'origine, 300 W (sur des liens PCIe 3.0 x16
et x4, pair à pair coupé : voir plus bas), Intel Core i9-14900K, 96 Go de mémoire, Windows 10, CUDA 12.6, pilote NVIDIA
561.17, les paquets sur un SSD NVMe. Mesuré du 19 au 21 décembre 2026, avec la version de ce dépôt, un modèle après l'autre, en deux séances où la v0.14 tournait à côté, en alternance (l'ordre retourné pour la
seconde) : chaque chiffre est la moyenne des deux séances, et les chiffres de la v0.14 des mêmes nuits sont sur la [page des bancs](docs/benchmarks.md#against-v014) (en anglais).
Les vitesses mesurées par le serveur sont la médiane de trois
passages ; celles de `basalt-bench` sont sa moyenne de trois passages. La justesse est la porte de Basalt (`basalt-bench
--kld 100` : 100 morceaux par le chemin de décodage, contre la référence BF16 ; pour Qwen4-35B-A3B, Qwen3.6-35B-A3B et Gemma
4, `--quality` sur la suite de 417 conversations de l'amont). Tinfield-1 n'a pas de référence BF16 à lui : contre celle du
Flash-Next, son chiffre mesure son écart au Flash-Next en BF16, réentraînement compris.

## Benchmarks

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/qwen4-dark.svg"><img src="docs/assets/bench/qwen4-light.svg" alt="Qwen4-35B-A3B sur une V100 : écriture et lecture, son paquet officiel et sa version GPTQ" width="860"></picture></p>
<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/a3b-writing-dark.svg"><img src="docs/assets/bench/a3b-writing-light.svg" alt="Qwen3.6-35B-A3B sur une V100 : la vitesse d'écriture sur huit consignes, Lapilli v0.11 contre llama.cpp à 250 W et contre les chiffres publiés par NInfer à 200 W" width="860"></picture></p>

Les barres pleines ont été mesurées ici, sur la même carte, avec le même client et les mêmes consignes ; les barres
hachurées sont les chiffres publiés par un autre projet. La comparaison avec les autres moteurs a été mesurée avec la v0.11 ;
la v0.16 contre la v0.14, modèle par modèle : [contre la v0.14](docs/benchmarks.md#against-v014) (en anglais).
**[Tous les graphiques, leurs tableaux, leurs données et leurs conditions](docs/benchmarks.md)** (en anglais), y compris les consignes
où un autre moteur est devant · **[How Lapilli runs on a V100](docs/v100.md)** (en anglais) : ce qui remplace ce qu'a Blackwell, ce que chaque partie a apporté et ce qui n'a
pas aidé.

## Images et vidéo

L'onglet **Images** de la page dessine une image d'après une description, retouche vos propres images, et fait des vidéos
jusqu'à cinq secondes, avec leur son pour LTX-2.3. Il fait tourner le `sd-server` de stable-diffusion.cpp sur une carte, comme
un second moteur : les cartes ne portent qu'un moteur à la fois, donc une image décharge le modèle de discussion et démarre
`sd-server`, et le message de discussion suivant l'arrête et recharge le modèle de discussion. Pendant le dessin, la page
montre un aperçu grossier et le temps restant. Une vidéo revient en MP4, faite par `ffmpeg`, prête à jouer dans la page.

| Dans la page | Ce qu'il fait | Sur une V100 | Licence du modèle |
|---|---|---|---|
| **Qwen Image 2.1 Turbo** | des images en 8 étapes, et des retouches d'après des images de référence | 11,4 s en 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image 2.1** | plus lent et plus fin, avec le guidage et une description négative | 101 s en 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image Edit 2511 Lightning** | retouche vos images en 8 étapes | 55 s en 1024 × 1024 | Apache 2.0 |
| **Qwen Image Edit 2511** | retouche vos images en gardant les visages, les objets et le texte tels quels | 229 s en 1024 × 1024 | Apache 2.0 |
| **Wan 2.2 Video** | une vidéo d'après une description, ou d'après une image de départ | 276 s pour 5 s en 832 × 480 | Apache 2.0 |
| **LTX-2.3 Video** | une vidéo **avec son son**, d'après une description ou une image de départ | 59 s pour 5 s en 768 × 512 | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |

Temps du clic au fichier fini dans la page, le modèle déjà chargé (le second travail d'affilée). Le premier travail après
un message de discussion, ou après un changement de modèle, démarre `sd-server` et lit d'abord les fichiers du modèle :
12 s de plus pour la Turbo, ses fichiers sur un SSD NVMe.

**L'onglet installe ses modèles lui-même.** L'archive Windows contient `sd-server`, compilé pour sm_70, et aucun modèle
d'image : choisissez un modèle dans l'onglet, acceptez ses licences, cliquez sur **Installer**. Le serveur télécharge ses
fichiers depuis Hugging Face, aux révisions mesurées ici, vérifie chacun par son SHA-256 et le met en place ; un
téléchargement coupé reprend là où il s'est arrêté. Chaque modèle a sa propre licence, comme les encodeurs de texte que
certains utilisent : lisez-les avant d'utiliser ce qu'ils produisent. Tailles, licences, l'installation à la main (Linux, vos
propres fichiers) et les options du serveur : [docs/images.md](docs/images.md) (en anglais).

## La voix

Cliquez sur le micro dans la discussion, et parlez. Elle entend quand vous avez fini, répond à voix haute, et se tait quand
vous l'interrompez. Ce qui est dit s'écrit dans la discussion comme une conversation au clavier, et vous pouvez continuer à y
écrire.

**[La voix, pas à pas](docs/voice-tutorial.fr.md)** : de rien à une conversation, puis à votre téléphone, en dix minutes.

<p align="center"><img src="docs/img/lapilli-voice-fr.png" alt="Une conversation à voix haute dans la discussion : trois questions entendues et leurs réponses, et l'orbe de la voix pendant qu'elle parle" width="860"></p>

Tout tourne sur votre machine, à côté du modèle, qui ne change pas : ce que vous dites lui arrive comme un message tapé.
Éteinte, ce qu'elle est au départ, la voix ne lance rien.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/voice/how-fr-dark.png"><img src="docs/img/voice/how-fr-light.png" alt="Comment marche la voix : dans le navigateur, le micro et le haut-parleur ; sur la machine qui fait tourner Lapilli, à qui est la voix, si vous avez fini, l'oreille, votre modèle, la voix ; 0,7 s de votre dernier mot à son premier son" width="860"></picture></p>

| Partie | Ce que c'est | Où elle tourne |
|---|---|---|
| L'oreille | Cohere Transcribe 2.0 (Apache 2.0) | la grande sur une V100 dont le modèle ne se sert pas, sinon la petite sur le processeur |
| La voix | 27 voix de Pocket TTS (MIT ; chaque voix a sa licence) | le processeur |
| | ou 9 voix de Qwen3-TTS (Apache 2.0) | une V100 dont le modèle ne se sert pas |
| La fin d'une phrase | Silero VAD et Smart Turn pour le ton de la voix, les mots eux-mêmes pour le reste | le processeur |
| Qui elle écoute | VoxLock et CAM++ (Apache 2.0) : une voix, séparée des autres | le processeur |

- **Elle commence à répondre 0,7 s après votre dernier mot**, avec Qwen3.6-35B-A3B sur une V100, l'oreille sur l'autre et la
  voix sur le processeur : six questions, de la fin de la phrase au premier son de la réponse, 0,70 à 0,78 s, et 1,4 s pour
  une qui semblait inachevée.
- **Le modèle garde sa vitesse** : il écrit une conversation à 277 jetons/s sans la voix, et à 277 avec une oreille, une voix et
  le filtre ci-dessous, tous les trois au travail sans pause sur le processeur. Le Flash-Next, qui calcule lui aussi des experts
  sur le processeur, passe de 97 à 95 à côté du filtre seul, et à 94 à côté des trois. Sur la carte du modèle, une oreille et
  une voix lui prendraient la moitié de sa vitesse : le serveur ne les y met jamais de lui-même.
- **Elle vous écoute, vous, et pas la télé.** Un micro entend toute la pièce : avec une télé française, 12 dB plus faible que la
  personne, 116 de ses mots étaient écrits chaque minute, et la réponse attendait 8 s qu'elle se taise. Le mode vocal suit la voix
  qui commence la conversation, ou la vôtre une fois enregistrée dans la page (quelques phrases, gardées sur votre machine). Avec
  une voix enregistrée, les 60 phrases de 12 personnes ont toutes été entendues par-dessus cette télé, 12 % de leurs mots faux
  (2 % sans elle), et aucun message n'est venu de la télé. Dans une pièce calme, l'oreille reçoit votre micro tel quel.
- **Elle vous laisse réfléchir.** « Je voudrais, euh… » n'est pas une fin de phrase : elle attend. Sur 846 demandes de vraies
  personnes à une banque, elle n'a jamais pris une phrase finie pour une phrase en suspens.
- **Un éternuement n'est pas un message.** Sur 2 000 bruits de tous les jours, 27 ont fini en mots ; sur 944 phrases courtes (80
  de vraies personnes, les autres par des voix de synthèse), une perdue.
- **Elle ne se répond pas à elle-même.** Par un haut-parleur, sa voix lui revient dans le micro : elle la distingue de la vôtre,
  et vous pouvez l'interrompre sans casque. Essayé dans Chrome et Firefox, dans une pièce simulée.
- **Un Wi-Fi qui se fige ne l'arrête pas.** La page s'en aperçoit en dix secondes, ouvre d'elle-même une autre connexion, continue
  d'écouter la même voix, et la réponse reprend à la phrase qui a été coupée.
- **Français et anglais**, ou les deux : chaque réponse est lue par la voix de sa langue.
- **Depuis un téléphone** : les navigateurs ne donnent le micro qu'aux pages en https ; le serveur répond donc aussi en https, à
  la même adresse, par un interrupteur. Sur un iPhone, Safari refuse le WebSocket d'une page dont le serveur a fait le
  certificat : la conversation passe alors seule par de simples requêtes.
- **Pour vos programmes** : `/v1/audio/transcriptions` et `/v1/audio/speech` d'OpenAI.

<p align="center"><img src="docs/img/voice/install-fr.png" alt="La rubrique Voix de la fenêtre À propos, la page en français : 1, son interrupteur ; 2, les licences à accepter ; 3, le téléchargement ; dessous, la langue parlée" width="600">&nbsp;&nbsp;<img src="docs/img/voice/phone-fr.png" alt="Une conversation à voix haute sur un téléphone" width="160"></p>

À propos, **Voix**, l'allume et télécharge ce qu'il lui faut : 1,0 Go pour une langue, et 2,1 Go de plus pour la grande oreille.
Tout le reste, et les mesures de chaque partie : [docs/voice.md](docs/voice.md) (en anglais).

## Modèles recommandés

Les paquets avec lesquels tous les chiffres ci-dessus ont été mesurés, et où les télécharger. Chaque paquet a sa propre
licence, sur sa page Hugging Face.

La longueur du contexte, la lecture des images et les réglages que seuls certains modèles ont se règlent dans la page
(À propos, **Réglages du moteur**) et se gardent pour chaque fichier de modèle : sans choix, 65 536 jetons, et les images allumées
quand le paquet porte un encodeur d'images. Les commandes ci-dessous les laissent à la page ; `--max-context N` ou
`--vision` sur la ligne de commande passent devant elle. Plusieurs paquets peuvent partager un serveur : on les liste dans
un fichier de configuration et on passe de l'un à l'autre dans la page (À propos, **Modèles**), comme dans
[docs/configuration/models.md](docs/configuration/models.md#on-two-v100s). À propos, **Modèles**, télécharge aussi les paquets
ci-dessous que le serveur n'a pas, fabrique ceux qui n'ont pas de paquet tout fait, et les ajoute à sa liste sans redémarrer :
voir [Downloading models from the page](docs/configuration/models.md#downloading-models-from-the-page) (en anglais).

<p align="center"><img src="docs/img/lapilli-downloads-fr.png" alt="La rubrique Modèles de la fenêtre À propos, la page en français : le modèle que ce serveur a déjà, et ceux qu'il peut télécharger, chacun avec sa taille et les V100 sur lesquelles il a été mesuré" width="600"></p>

### Qwen4-35B-A3B, sur une seule V100

Le mélange d'experts de Qwen, 35 milliards de paramètres dont 3 milliards actifs : 40 couches (30 Gated DeltaNet, 10 couches
d'attention avec un indexeur), 256 experts dont 8 choisis pour chaque jeton et un partagé à côté, la réflexion et les
outils, les images en entrée, et le brouillon MTP du modèle dans le paquet. Sa table n-gram reste sur le disque et se lit à
chaque jeton : gardez le paquet sur un disque NVMe.

Deux paquets du même modèle, à la même vitesse. Choisissez-en un :

- **Qwen4-35B-A3B** : le paquet tel que Basalt l'a publié. Rien à construire.
- **Qwen4-35B-A3B, GPTQ** : le même paquet avec les experts du nouveau paquet de Basalt, calibrés par GPTQ. Ses réponses
  sont plus proches de celles du modèle en pleine précision : sur 417 conversations, un écart (KLD) de 0,0703 contre 0,0894,
  et le même premier jeton que le modèle complet 93,7 % du temps contre 92,8 %. Il écrit et lit à la vitesse du premier.
  À propos, **Modèles**, le construit à partir du premier paquet et d'environ 18 Go du nouveau.

À propos, **Modèles**, construit aussi **Qwen4-35B-A3B, DFlash 2**, le même paquet avec le brouillon en blocs DFlash 2 de RadixArk, et le démarre avec ce
brouillon : le JSON s'écrit bien plus vite, la prose un peu moins vite ([Nouveautés de la v0.16](#nouveautés-de-la-v016)).

Les paquets plus récents de Basalt pour ce modèle (révision `1b307022` et suivantes, format `0.7.0+` avec `dense_i8`,
`head_i8`, `hc_fp8` et `dflash2` en `Q8_0`) sont pris en charge par ce fork : au chargement, `dense_i8` et `head_i8` sont
convertis en `Q8_0`, `hc_fp8` en copies `hc8` 8 bits (avec les matrices `*_inject` BF16 quantifiées sur le GPU), et
`dflash2` en `Q8_0` tourne nativement sur V100 (`Q8Cols`). La révision `48ac2749` ci-dessous reste également prise en charge.

- **Paquet** : `Qwen4-35B-A3B-NVFP4.basalt`, 45,4 Go : le paquet officiel de Basalt, révision `48ac2749`. Ses chiffres ici ont été
  mesurés avec son premier envoi (`c0bba5d2`) : les mêmes poids ; seul le texte de licence intégré à ses métadonnées diffère.
- **Téléchargement** : [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (révision
  `48ac2749`) · [lien
  direct](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/48ac27498ea36dbcc56db55fe96eba6b4b05626a/Qwen4-35B-A3B-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go, le paquet sur un disque NVMe

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 48ac27498ea36dbcc56db55fe96eba6b4b05626a --local-dir models
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4.basalt --gpu 0 --port 8080
```

**Le paquet GPTQ à la main** : le convertisseur de Basalt prend toutes les sections du premier paquet et la section
`experts` du nouveau (même taille, même disposition), et note dans les métadonnées du paquet d'où viennent ses experts. La
page ne télécharge que les trois morceaux utiles (18,1 Go : l'en-tête, les experts et les métadonnées) ; à la main, le
nouveau paquet entier (34,4 Go) donne le même fichier :

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 1b3070221a6b6d8fd40a591049c0db298378ed5f --local-dir checkpoints\qwen4-gptq
.venv\Scripts\python tools\convert\convert.py --sections-from models\Qwen4-35B-A3B-NVFP4.basalt --experts-from checkpoints\qwen4-gptq\Qwen4-35B-A3B-NVFP4.basalt --out models\Qwen4-35B-A3B-NVFP4-GPTQ.basalt
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4-GPTQ.basalt --gpu 0 --port 8080
```

Le paquet fini fait 45 373 384 990 octets (SHA-256 `d3709314…`), celui que construit À propos, **Modèles**.

**Si près du modèle complet** : deux références en pleine précision (vLLM et transformers, BF16) s'accordent entre elles à
un KLD de 0,023 près. Pour séparer le moteur du paquet, la référence a aussi tourné avec les poids lus dans le paquet :
l'arrondi des poids seul coûte 0,072, et le moteur n'y ajoute rien de mesurable (+0,0001 ± 0,0009). À poids égaux, le moteur
sur V100 est à 0,016 du calcul complet, plus près que vLLM. De meilleures réponses demandent de meilleurs poids : d'où le
paquet GPTQ.

### Qwen3.6-35B-A3B, sur une seule V100

Un mélange d'experts de 35 milliards de paramètres, dont 3 milliards actifs : 40 couches (30 Gated DeltaNet, 10 d'attention
à porte), 256 experts dont 8 choisis pour chaque jeton et un expert partagé à côté, réflexion et outils, entrée d'images, un
contexte jusqu'à 262 144 jetons, et le brouillon MTP du modèle lui-même dans le paquet.

- **Paquet** : `Qwen3.6-35B-A3B-NVFP4.basalt`, 22,6 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Qwen3.6-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (révision
  `6db0622a`) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/resolve/6db0622af0e2027f6537c9e5d48ee537d429d63c/Qwen3.6-35B-A3B-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --revision 6db0622af0e2027f6537c9e5d48ee537d429d63c --local-dir models
bin\basalt.exe serve models\Qwen3.6-35B-A3B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Conversations reprises** : un tour repris de son cache lit la réponse d'avant et son nouveau message. Le gabarit du modèle
lui-même laisse la réflexion des réponses passées hors de l'historique : ces jetons-là ne sont jamais gardés.

### Qwen3.8-27B, sur une seule V100

Un modèle dense de 27 milliards de paramètres : 64 couches (48 Gated DeltaNet, 16 d'attention à porte), réflexion et outils,
un contexte jusqu'à 262 144 jetons, et deux brouillons dans le paquet, qui écrivent plusieurs jetons à la fois : le
brouillon par blocs DFlash 2 et la couche MTP du modèle lui-même. Le moteur prend celui qui garde le plus de jetons sur le
texte en cours.

- **Paquet** : `Qwen3.8-27B-QUASAR-NVFP4.basalt`, 21,1 Go : le paquet officiel de Basalt (poids NVFP4, depuis le checkpoint
  de QUASAR)
- **Téléchargement** : [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-27B-QUASAR-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Conversations reprises** : un tour repris de son cache ne lit que ses nouveaux jetons (1,6 s pour un tour après
9 038 jetons, mesuré avec la v0.9 ; 2,7 s en v0.8) ; sa réponse peut différer dans les derniers bits de la même conversation lue
depuis le début. Avec `--exact-resume`, le serveur garde le point de reprise de chaque tour là où une lecture depuis le
début coupe un morceau (tous les 4 096 jetons, sur une carte) : la même réponse, au bit près (mesuré), pour jusqu'à
4 095 jetons relus (1,2 s de plus dans le cas mesuré).

### Inkling 2 Mini, sur une seule V100

Le mélange d'experts de Thinking Machines Lab : 26,2 milliards de paramètres, dont 3,4 milliards actifs (128 experts, 8
choisis pour chaque jeton), ses 12 couches du milieu jouées trois fois pour chaque jeton, la lecture d'images, un contexte
jusqu'à 1 048 576 jetons, et un brouillon DSpark dans le paquet. Le brouillon de Basalt pour ce modèle est écrit pour
Blackwell ; Lapilli lui donne un chemin V100, allumé par défaut, avec le même texte que sans lui.

- **Paquet** : `Inkling-2-Mini-NVFP4-DQ8.basalt`, 19,7 Go, le paquet officiel à la révision `3d27b47c` : les experts routés de
  ses quatre dernières couches, en MXFP8 dans la version publiée, y gardent les mêmes valeurs en Q8_0, qu'une V100 fait tourner
  sur son chemin dp4a. Le paquet plus récent `MX8` les garde en MXFP8 ; il n'est pas essayé sur V100.
- **Téléchargement** :
  [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/3d27b47c40f290ecfbf3ae70265bddb65c2635c1)
  · [lien
  direct](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/3d27b47c40f290ecfbf3ae70265bddb65c2635c1/Inkling-2-Mini-NVFP4-DQ8.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-DQ8.basalt --revision 3d27b47c40f290ecfbf3ae70265bddb65c2635c1 --local-dir models
bin\basalt.exe serve models\Inkling-2-Mini-NVFP4-DQ8.basalt --gpu 0 --vram-reserve-mib 700 --port 8080
```

**Le brouillon DFlash 2** : le [brouillon par blocs d'incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) pour
Inkling, ajouté au paquet ci-dessus en quelques secondes, dans la page (À propos, **Modèles**, *Inkling 2 Mini, DFlash 2*) ou à
la main ([comment](docs/configuration/models.md#downloading-models-from-the-page)). Le même texte : 149 / 259 / 139 jetons/s
(conversation / structurée / texte) contre 137 / 264 / 118 avec DSpark.

**Conversations reprises** : un tour repris de son cache ne lit que ses nouveaux jetons ; sa réponse peut continuer
autrement que la même conversation lue depuis le début (dès le 31e jeton dans le cas mesuré avec la v0.9). Avec
`--exact-resume` (sur une carte), Inkling lit un message en morceaux fixes de 4 096 jetons comptés depuis son début et le
serveur garde le point de reprise de chaque tour sur eux : la même réponse, au bit près (mesuré), pour environ 0,5 s de plus
par tour, et un message de 10 000 jetons lu 1,2 % moins vite.

### DaisyRose-27B, le 27B réentraîné, sur une seule V100

[DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B), de RadixArk, est le Qwen3.8-27B réentraîné par renforcement
(Apache 2.0), meilleur que sa base sur les tâches d'agent selon ses auteurs. Il a l'architecture et le tokenizer du 27B : le
convertisseur de Basalt fabrique donc son paquet depuis le checkpoint NVFP4 de RadixArk, avec le brouillon DFlash 2 du 27B, en
deux minutes environ. Une V100 n'a pas de FP8 : ses poids d'attention et de Gated DeltaNet en FP8 deviennent du Q8_0 au
chargement ; il prend donc 2,8 Gio de plus sur la carte que le 27B et lit 17 % d'octets de plus pour chaque jeton.

- **Checkpoint** : [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) (révision `d7a48599`,
  6 fichiers)
- **Brouillon** : [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (révision `50307d4c`)
- **Il faut** : une V100 de 32 Go

```bat
hf download RadixArk/DaisyRose-27B-NVFP4 --revision d7a485994f1cc0c756efb9f157a9842b2df703fc --local-dir checkpoints\daisyrose-nvfp4
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir checkpoints\dflash2
.venv\Scripts\python tools\convert\convert.py --checkpoint checkpoints\daisyrose-nvfp4 --drafter checkpoints\dflash2 --name "DaisyRose-27B NVFP4" --out models\DaisyRose-27B-NVFP4.basalt
bin\basalt.exe serve models\DaisyRose-27B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

Le paquet fini fait 23 749 973 433 octets. Basalt ne publie pas de référence BF16 pour lui : celle qui a servi à mesurer sa
justesse a été faite comme celles de Basalt, depuis le GGUF BF16
([bartowski](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF)), par `llama-perplexity` de llama.cpp.

**Conversations reprises** : comme pour le 27B : 1,6 s pour un tour repris de son cache, mesuré avec la v0.9 (2,8 s en
v0.8) ; la même réponse, au bit près, avec `--exact-resume` (mesuré ; 1,2 s de plus dans le cas mesuré).

### Gemma 4 26B A4B, sur une seule V100

Le mélange d'experts de Google : 26 milliards de paramètres, dont 4 milliards actifs, 30 couches (25 lisent une fenêtre
glissante de 1 024 jetons), entrée d'images, jusqu'à 262 144 jetons de contexte, et un brouillon dans le paquet. Une V100
n'a pas le FP8 : au chargement, ses matrices FP8 deviennent des blocs Q8_0. Depuis la v0.11, son attention, les experts de
ses messages et ses matrices 8 bits passent par des noyaux propres à la V100 au lieu de produits BF16 émulés, et son
brouillon choisit dans un index de tout le vocabulaire qui connaît les jetons de la conversation.

- **Paquet** : `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`, 18,4 Go, le paquet officiel à la révision `aec7c37c`.
- **Téléchargement** :
  [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/aec7c37c4ed2c0066d56d8597aa064f0114c81e6) ·
  [lien
  direct](https://huggingface.co/jesdga/Gemma-4-Basalt/resolve/aec7c37c4ed2c0066d56d8597aa064f0114c81e6/Gemma-4-26B-A4B-it-NVFP4-F8.basalt)
- **Il faut** : une V100 de 32 Go
- **Adaptateurs LoRA** : GGUF ou PEFT, avec les options et le champ de requête de llama.cpp, un second nom pour le modèle
  avec son adaptateur : [docs/lora.md](docs/lora.md) (en anglais)

```bat
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --revision aec7c37c4ed2c0066d56d8597aa064f0114c81e6 --local-dir models
bin\basalt.exe serve models\Gemma-4-26B-A4B-it-NVFP4-F8.basalt --gpu 0 --port 8080
```

**Conversations reprises** : sur une V100, un message lu coupé à un autre endroit donne à certaines de ses lignes d'autres
bits. Par défaut, un tour repris de son cache ne lit que ses nouveaux jetons (1,9 s pour un tour après 9 290 jetons, mesuré
avec la v0.9 ; 3,2 s en v0.8), et sa réponse peut continuer autrement que la même conversation lue depuis le début (dès le
44e jeton dans le cas mesuré). Avec `--exact-resume`, le serveur garde le point de reprise de chaque tour là où une lecture
depuis le début coupe un morceau (tous les 2 048 jetons) : le tour suivant lit à partir de là, dans les mêmes morceaux, et
donne la même réponse, au bit près (mesuré), pour jusqu'à 2 047 jetons relus (1,3 s de plus dans le cas mesuré).

### DeepSeek-V4.1-Flash Coder, sur deux V100

DeepSeek-V4.1-Flash est un mélange d'experts : 40 couches de 384 experts, 6 choisis pour chaque jeton plus un expert partagé.
Le Coder GSQ-RCO d'ISTA-DASLab est une version pour le code qui garde 192 des 384 experts de chaque couche, en IQ2_XXS ; le
brouillon DSpark d'Unsloth écrit plusieurs jetons à la fois. Il n'existe pas de paquet Basalt tout fait : on le fabrique à
partir des fichiers GGUF (environ 184 Go à télécharger, 192 Go une fois fabriqué).

- **Modèle** :
  [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
  (révision `54229d38`) : les cinq morceaux de `IQ2_XXS/` (72,1 Go), la table Engram
  `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110,6 Go) et `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (1,0 Go)
- **Brouillon** : [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
  (révision `dfcee0ec`) : `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (8,0 Go)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire dont 20 Go gardés libres (son étage en mémoire est verrouillé), un SSD
  NVMe rapide

1. Mettre les cinq morceaux `IQ2_XXS`, le fichier `mmproj` et la table Engram dans un même dossier, la table Engram renommée
   en sixième morceau : `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf`.
2. Convertir, puis ajouter le brouillon (le convertisseur lit les GGUF projetés en mémoire : une dizaine de minutes depuis un
   SSD NVMe), puis lancer le serveur :

```bat
.venv\Scripts\python tools\convert\convert.py --gguf <dossier>\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf --mmproj <dossier>\mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf --out models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt
.venv\Scripts\python tools\convert\convert.py --dspark dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --into models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --undo-dir models\dspark-undo
bin\basalt.exe serve models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 20480 --port 8080
```

Le paquet fini fait 192 059 655 012 octets, en 14 sections. Son classement des experts pour 192 experts, tiré de celui du
modèle de base par `tools/profiles/derive_pruned_profile.py`, est dans `data/profiles/`. Une V100 n'a pas de FP8 : le contexte
est en fp16.

### Qwen3.8-Flash-Next, sur deux V100

Un mélange d'experts : 48 couches (36 Gated DeltaNet, 12 d'attention QSA) de 512 experts, 10 choisis pour chaque jeton, un
brouillon MTP dans le paquet, et la lecture d'images. Les experts qui ne tiennent pas dans les cartes sont lus depuis la
mémoire, et sa table de jetons par couche est lue dans le paquet à chaque jeton : gardez le paquet sur un SSD NVMe.

- **Paquet** : `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 115 Go (K-quants : les paquets NVFP4 de ce modèle demandent du matériel FP4)
- **Téléchargement** : [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-Q4_K_XL.basalt)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide
- **Plus petit** : `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87,6 Go, même page), lancé par un utilisateur sur une seule V100 de 16 Go :
  voir [son rapport](docs/community/v100-16gb-linux.md)

```bat
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

### Tinfield-1, le Flash-Next réentraîné, sur deux V100

[Tinfield-1](https://huggingface.co/badtheorylabs/Tinfield-1), de badtheorylabs, est le Flash-Next réentraîné pour le travail
au terminal et les longues tâches de programmation (Qwen Community License 1.0). Seuls ses poids d'attention, de Gated
DeltaNet et d'hyper-connexions ont changé : ses experts, ses routeurs, sa tête, ses plongements, son encodeur d'images et sa
couche MTP sont ceux du Flash-Next. Son paquet est donc son propre GGUF, avec le brouillon et les sections d'images du paquet
du Flash-Next, et il tourne à la vitesse du Flash-Next.

- **Modèle** : [badtheorylabs/Tinfield-1-Q4_K_XL-GGUF](https://huggingface.co/badtheorylabs/Tinfield-1-Q4_K_XL-GGUF)
  (révision `ea53c4c6`, six morceaux, 111 Go)
- **Paquet de base** : le paquet du Flash-Next ci-dessus (son brouillon et ses sections d'images sont recopiés dans le
  nouveau paquet)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide

```bat
hf download badtheorylabs/Tinfield-1-Q4_K_XL-GGUF --revision ea53c4c66cff9efdd08c96423838d9a221cca53e --local-dir checkpoints\tinfield
.venv\Scripts\python tools\convert\convert.py --gguf checkpoints\tinfield\tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from models\Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out models\Tinfield-1-Q4_K_XL.basalt
bin\basalt.exe serve models\Tinfield-1-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

`--compat-bf16` met en BF16, la forme que lit le moteur, les petites matrices que ce GGUF range en Q8_0. Le paquet fini fait
115 250 943 691 octets ; `convert.py --verify` le relit contre le GGUF : chaque tenseur est le même, octet pour octet, sauf
les 483 passés en BF16. `--dry-run` liste les sections qu'il écrirait, et n'écrit rien.

### Hy4-flash, sur deux V100

Le mélange d'experts de Tencent : 220 milliards de paramètres, dont 12 milliards actifs, une table Engram lue dans le paquet au
fil de l'écriture, la lecture d'images, et un contexte jusqu'à 1 048 576 jetons (Tencent Hy License 1.0).

- **Paquet** : `Hy4-flash-NVFP4.basalt`, 159 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Hy4-flash-Basalt/resolve/main/Hy4-flash-NVFP4.basalt)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide. Chaque expert doit tenir sur une carte ou en
  mémoire : avec 96 Go, gardez la réserve à 10 Go comme ci-dessous.

```bat
hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Hy4-flash-NVFP4.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 856 --ram-reserve-mib 10240 --port 8080
```

Choisissez le contexte dont vous avez besoin : sans la gestion de mémoire virtuelle de CUDA (les V100 de la machine d'essai,
sous Windows, ne l'ont pas), le moteur réserve tout le contexte au départ. Là, 262 144 jetons prennent 3,6 Gio de la première
carte ; 1 048 576 en prennent 14,3, ce qui laisse moins d'experts sur la carte et ralentit l'écriture d'un tiers environ.

## Le détail des mesures

Les chiffres ci-dessous sont ceux de la v0.16, mesurés du 19 au 21 décembre 2026 (les conditions sont sous [Les modèles](#les-modèles)) ;
« v0.14 » est la v0.14 mesurée les mêmes nuits, en alternance. D'autres consignes, d'autres longueurs, d'autres limites de
puissance et d'autres moteurs : [Benchmarks](docs/benchmarks.md) (en anglais). La v0.17 contre la v0.16, mesurées les
mêmes nuits : [Nouveautés de la v0.17](#nouveautés-de-la-v017).

Une vitesse d'écriture dépend du texte écrit : un brouillon devine certains textes mieux que d'autres. Sur une carte, une
version écrit le même texte d'un passage à l'autre, mais la v0.16 et la v0.14 n'écrivent pas toujours le même : pour Qwen3.8-27B
et DaisyRose-27B en conversation et en prose, pour Qwen3.6-35B-A3B en prose et peut-être en conversation. Là, l'écart entre
leurs deux lignes, jusqu'à 15 % dans un sens ou dans l'autre, vient avec un changement de texte, et ces passages ne disent pas
ce que le moteur y ajoute. Sur deux cartes, le texte change d'un passage à l'autre (voir le Flash-Next et Tinfield-1).

<details>
<summary><b>Qwen4-35B-A3B sur une seule V100</b></summary>

Tout le modèle est sur une carte, ses experts NVFP4 décodés à mesure qu'ils sont lus et sa table n-gram lue dans le paquet à
chaque jeton. Son brouillon est la couche MTP du modèle, qui choisit son jeton dans un index de toute la tête. Deux paquets, le
même moteur : l'officiel et sa version GPTQ.

| Contre le BF16 (la suite de 417 conversations de l'amont) | KLD moyenne | Même 1er choix |
|---|---|---|
| Le paquet officiel | 0,08923 | 92,85 % |
| Sa version GPTQ | 0,07022 | 93,68 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| Le paquet officiel, son brouillon MTP (par défaut) | 147 | 186 | 135 |
| Le paquet officiel, v0.14, les mêmes nuits | 142 | 180 | 131 |
| Sa version GPTQ | 145 | 187 | 136 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| Le paquet officiel | 5 165 | 5 077 | 4 963 |
| Le paquet officiel, v0.14, les mêmes nuits | 2 945 | 3 197 | 3 165 |
| Sa version GPTQ | 5 170 | 5 079 | 4 979 |
| Le paquet officiel sur deux cartes (`--gpu 0,1`, que la v0.14 refuse) | 4 741 | 5 079 | 4 917 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,13 s | 0,18 s | 0,40 s | 2,66 s |
| v0.14, les mêmes nuits | 0,29 s | 0,39 s | 0,78 s | 4,13 s |

Le paquet officiel avec le brouillon DFlash 2 de RadixArk, le même moteur :

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| Son brouillon MTP (par défaut sur une V100) | 147 | 186 | 135 |
| `--drafter dflash2` | 151 | 298 | 128 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| Son brouillon MTP | 5 170 | 5 086 | 4 976 |
| `--drafter dflash2` | 4 815 | 5 023 | 4 960 |

</details>

<details>
<summary><b>Qwen3.6-35B-A3B sur une seule V100</b></summary>

Tout le modèle est sur une carte (19,3 Gio), ses experts NVFP4 et ses matrices Q8 décodés à mesure qu'ils sont lus ; les
experts d'une fenêtre sont lus une fois pour toutes les lignes qui s'en servent, ceux d'un message passent sur les cœurs
tensoriels de Volta. Son brouillon est la couche MTP du modèle : chaque jeton proposé est un pas d'une chaîne, qui continue
tant qu'un de plus vaut son coût, et choisit son jeton dans un index de toute la tête.

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 |
|---|---|---|
| KLD moyenne (la suite de 417 conversations de l'amont) | 0,01218 | 0,0119 |
| Même 1er choix | 96,79 % | 96,82 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, son brouillon MTP (par défaut) | 303 | 496 | 256 |
| v0.14, les mêmes nuits | 278 | 497 | 259 |
| Sans brouillon (`--spec 0`) | 143 | 139 | 143 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 7 059 | 6 113 | 5 063 |
| v0.14, les mêmes nuits | 6 468 | 5 626 | 4 705 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,10 s | 0,11 s | 0,25 s | 1,79 s |
| v0.14, les mêmes nuits | 0,13 s | 0,15 s | 0,28 s | 1,91 s |

</details>

<details>
<summary><b>Qwen3.8-27B sur une seule V100</b></summary>

Une V100 n'a de cœurs tensoriels ni FP4 ni FP8. Au chargement, les plans NVFP4 du paquet deviennent sur place les blocs
NVFP4 de ggml et la tête FP8 devient du Q8_0 ; les produits passent par le chemin dp4a et, pour les longs messages, par les
cœurs tensoriels de Volta. Les produits d'un message lisent les blocs NVFP4 là où ils sont et les changent en FP16 sur le
chemin des cœurs tensoriels, jusqu'à un millier de jetons à la fois environ ; au-delà, les poids sont d'abord décodés en FP16
par tranches (exactement), avec un seul algorithme fixe. Les deux donnent à une ligne les mêmes bits, quelle que soit la
taille du morceau (`BASALT_DENSE_DIRECT=0` éteint la première, `BASALT_DENSE_HGEMM=0` la seconde). Les fenêtres de cinq lignes et plus passent aussi par les cœurs tensoriels, avec les bits du chemin dp4a. Sur le
chemin dp4a, les activations restent en 8 bits, là où Blackwell les arrondit à 4.

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 (contexte int8) |
|---|---|---|
| Perplexité (BF16 : 6,7411) | 6,8294 | 6,826 |
| KLD moyenne | 0,02286 | 0,0259 |
| Même 1er choix | 93,45 % | 92,89 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, ses deux brouillons (par défaut) | 93 | 234 | 72 |
| v0.14, les mêmes nuits | 81 | 234 | 74 |
| Sans brouillon (`--spec 0`) | 39 | 39 | 39 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 1 351 | 1 232 | 1 102 |
| v0.14, les mêmes nuits | 1 281 | 1 182 | 1 073 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,27 s | 0,40 s | 1,13 s | 9,24 s |
| v0.14, les mêmes nuits | 0,37 s | 0,51 s | 1,18 s | 9,54 s |

</details>

<details>
<summary><b>Inkling 2 Mini sur une seule V100</b></summary>

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 |
|---|---|---|
| Perplexité (BF16 : 7,0633) | 7,0727 | 7,0695 |
| KLD moyenne | 0,00290 | 0,00305 |
| Même 1er choix | 97,82 % | 97,76 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, le brouillon DSpark du paquet (par défaut) | 137 | 262 | 118 |
| v0.16, le brouillon DFlash 2 | 149 | 259 | 138 |
| v0.14, les mêmes nuits (DSpark) | 138 | 265 | 118 |
| v0.14, les mêmes nuits (DFlash 2) | 150 | 260 | 138 |
| Sans brouillon (`--spec 0`) | 106 | 102 | 106 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 3 038 | 2 707 | 2 448 |
| v0.14, les mêmes nuits | 3 005 | 2 693 | 2 439 |

L'attention d'un message, ses experts et ses projections 8 bits passent sur les cœurs tensoriels de Volta, ses contrôleurs de boucle en FP32. Sur V100, la lecture
à l'avance des experts dans le cache L2, faite pour le grand L2 de Blackwell, est coupée.

</details>

<details>
<summary><b>DaisyRose-27B sur une seule V100</b></summary>

| | DaisyRose-27B | Qwen3.8-27B, mêmes passages |
|---|---|---|
| Perplexité (son propre BF16 : 6,7646) | 6,8338 | 6,8294 |
| KLD moyenne | 0,02474 | 0,02286 |
| Même 1er choix | 92,24 % | 93,45 % |
| Écriture avec le brouillon, conversation / structurée / texte | 73 / 204 / 60 | 93 / 234 / 72 |
| De même, la v0.14, les mêmes nuits | 82 / 204 / 59 | 81 / 234 / 74 |
| Lecture du message à 4K / 16K / 32K | 1 360 / 1 236 / 1 101 | 1 351 / 1 232 / 1 102 |
| De même, la v0.14, les mêmes nuits | 1 282 / 1 183 / 1 066 | 1 281 / 1 182 / 1 073 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,27 s | 0,40 s | 1,13 s | 9,18 s |
| v0.14, les mêmes nuits | 0,37 s | 0,51 s | 1,19 s | 9,55 s |

</details>

<details>
<summary><b>Gemma 4 26B A4B sur une seule V100</b></summary>

Au chargement, les matrices FP8 du paquet deviennent des blocs Q8_0 (229 matrices, 2,79 Gio). Les produits d'une fenêtre les
lisent avec `dp4a`, ses experts NVFP4 lisent chaque matrice une fois pour toutes les lignes qui s'en servent ; l'attention,
les experts et les produits 8 bits d'un message passent sur les cœurs tensoriels de Volta. Mesuré sur une seule carte, avec
son cache fp16 (par défaut).

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, avec son brouillon (par défaut) | 221 | 351 | 174 |
| v0.14, les mêmes nuits | 221 | 352 | 174 |
| Sans brouillon (`--spec 0`) | 114 | 109 | 115 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 4 596 | 3 880 | 3 202 |
| v0.14, les mêmes nuits | 4 592 | 3 874 | 3 192 |


Contre son BF16 sur la suite de conversations de l'amont (417 conversations, `--quality`) : KLD 0,03057 ± 0,0015, même 1er
choix 96,17 % (la v0.14 : 0,03057, 96,17 % ; Basalt sur une RTX 5090 : 0,0293, 96,25 %). Ses produits de fenêtre sont
vérifiés sur une V100 contre la double précision (`q8_blocks_window_test`), chaque ligne d'une fenêtre de 16 donnant les
mêmes bits que seule.

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash Coder sur deux V100</b></summary>

Écriture gloutonne, par le serveur (la médiane de trois passages après une chauffe) : 96 jetons/s sur du code (une classe
Python complète, 512 jetons), 64 sur du texte (256 jetons), avec le brouillon DSpark, les deux à peu près comme la v0.14, les mêmes
nuits. Ses experts se déplacent avec la conversation, et son texte et sa vitesse avec eux, d'un passage à l'autre. Sur douze textes écrits un par un contre la v0.14 : +10,2 %.

| Lecture du message par le serveur | 330 jetons | 1 500 | 5 700 |
|---|---|---|---|
| v0.16 | 2,3 s | 4,8 s | 9,4 s |
| v0.14, les mêmes nuits | 2,4 s | 6,1 s | 12,3 s |

Il n'existe pas de référence BF16 pour ce paquet. Contre celle du DeepSeek-V4.1-Flash complet (384 experts,
`dsv41-bf16-base.kld` de Basalt, perplexité de base 2,7314), il obtient une perplexité de 5,4274, une KLD de 0,85421 et le
même 1er choix dans 70,37 % des cas sur les 100 morceaux de wikitext-2 (la v0.12 : 5,4213, 0,85408 et 70,29 %). Ces chiffres
mesurent ce que coûtent ensemble la moitié des experts retirés et l'IQ2_XXS sur un texte en prose, pas l'erreur propre du
paquet : il est fait pour le code.

Ce modèle garde une disposition plus rapide de ses produits Q5_K, propre à la V100, allumée par défaut pour lui seul : avec
elle, les bits d'une ligne dépendent de la largeur de sa fenêtre, mais son texte dépend déjà de l'endroit où vivent ses
experts (sur une carte ou en mémoire), d'un passage à l'autre. `BASALT_MULTI_V70=0` l'éteint.

</details>

<details>
<summary><b>Qwen3.8-Flash-Next et Tinfield-1 sur deux V100</b></summary>

| | Flash-Next | Tinfield-1 | Chiffres publiés par Basalt pour le paquet du Flash-Next (RTX 5090) |
|---|---|---|---|
| Perplexité (BF16 du Flash-Next : 3,2733) | 3,3234 | 3,2170 | 3,321 |
| KLD moyenne, contre le BF16 du Flash-Next | 0,04945 | 0,04867 | 0,0496 |
| Même 1er choix | 92,75 % | 92,82 % | 92,63 % |

La v0.14, repassée la même nuit avec la même commande : KLD 0,04963 et 0,04923, même 1er choix 92,68 % et 92,68 %.

| Jetons/s | Flash-Next, v0.16 | v0.14, les mêmes nuits | Tinfield-1, v0.16 | v0.14, les mêmes nuits |
|---|---|---|---|---|
| Écriture, réponse courte (256 jetons, température 0) | 103 | 102 | 103 | 97 |
| Écriture, longue réponse avec réflexion (1 500 jetons) | 145 | 135 | 147 | 138 |
| Écriture, conversation / structurée / texte (`basalt-bench`) | 102 / 200 / 95 | 95 / 185 / 91 | 102 / 199 / 93 | 95 / 186 / 90 |
| Lecture du message à 4K / 16K / 32K | 2 980 / 3 524 / 3 432 | 1 262 / 1 548 / 1 575 | 2 993 / 3 529 / 3 437 | 1 258 / 1 547 / 1 571 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,22 s | 0,32 s | 0,69 s | 3,57 s |
| v0.14, les mêmes nuits | 0,48 s | 0,70 s | 1,40 s | 7,75 s |

Une seule consigne dit peu sur deux cartes : là, le texte lui-même change d'un passage à l'autre, même à température 0, avec la
place des experts, et la vitesse avec lui. Entre deux passages d'une même version, la même nuit : jusqu'à 7 % sur les réponses
courte et longue, 10 % en conversation, 6 % sur le texte ; la sortie structurée garde sa longueur, et sa vitesse à 2 % près. Sur douze textes écrits un
par un contre la v0.14 : Tinfield-1 +17,4 %, le Flash-Next +19,2 %.

</details>

<details>
<summary><b>Hy4-flash sur deux V100</b></summary>

| | Lapilli, 2 × V100 | Chiffres de Basalt (RTX 5090 et RTX 5060 Ti) |
|---|---|---|
| KLD moyenne | 0,21097 | 0,201 |
| Même 1er choix | 86,20 % | 86,09 % |

La v0.14, repassée la même nuit avec la même commande et la même réserve : KLD 0,20848, même 1er choix 86,20 %.

Le NVFP4 coûte plus à ce modèle qu'aux autres, sur Blackwell comme ici. Écriture : 81 jetons/s sur une longue réponse avec
réflexion (1 500 jetons), 90 sur du code (une classe Python complète, 512 jetons), à peu près comme la v0.14, les mêmes nuits (son texte
change d'un passage à l'autre, et sa vitesse avec lui) ; lecture du message 502 jetons/s à 4K, 844 à 16K (502 et
800 avec la v0.14). Sur douze textes écrits un par un : à peu près la vitesse de la v0.14. Sa première carte garde 141 des 512 experts de chaque couche : sa réserve est de 856 Mio. Son attention de lecture (MLA) passe sur les cœurs tensoriels de Volta
(WMMA) ; les lignes d'experts de la seconde carte sont additionnées pour chaque jeton, en FP16, avant de passer le bus.

</details>

Sur une V100, 184 des 229 essais de parité GPU passent et 45 sont sautés : ils essaient des chemins que la V100 ne prend
pas, et le disent (des noyaux de Blackwell et de Hopper : FP8, FP4, TMA, cœurs tenseurs à échelles par blocs ; des groupes
de blocs ; les cœurs tenseurs int8 ; une lecture fusionnée que la V100 ne fait pas ; les caches qu'elle refuse), ou veulent
un paquet de modèle ou une 2e carte que la séance ne leur donnait pas, ou la mémoire virtuelle du pilote. 0 échouent (10 en
v0.14). Ces dix-là étaient des empreintes relevées sur Blackwell, dont les bits s'additionnent dans un autre ordre sur Volta
(celles de la V100 sont maintenant gardées à côté), des tolérances de l'amont plus serrées que les chemins de la V100, et un
essai du partage du mélangeur GDN entre deux cartes qui écrivait la couche entière et ses moitiés dans le même tampon (le
partage lui-même était juste). L'essai de l'amont qui vérifie que les produits d'un message donnent les mêmes bits à toute largeur de
morceau (`prefill_width_test`), qu'une V100 manquait sur une forme sur quatre, passe avec le réglage qu'il demande,
`--exp prefill_narrow=2`. Par défaut, pour la vitesse, les formes pour lesquelles cuBLAS n'a pas d'algorithme de ce genre (640 × 2560
et plus petites) ne gardent ces bits que jusqu'à 1 024 lignes par morceau. Pour les
modèles d'une carte, chaque ligne d'un produit donne les mêmes bits quelle que soit la largeur de sa fenêtre : un brouillon
change la vitesse, jamais la réponse. À deux cartes, les experts ne se placent pas pareil avec et sans brouillon : la réponse
peut donc changer, sur la v0.16 comme sur la v0.17 (mesuré sur le Flash-Next et Tinfield-1). Quand les experts restent aux mêmes
places sur les deux cartes, dès le départ et sans mouvement, le brouillon ne change pas la réponse : le même texte et les mêmes
probabilités, jeton par jeton (mesuré sur la v0.16 et la v0.17 avec `--spec 2`). Par défaut, les experts bougent aussi pendant
l'écriture ; `--adapt-fixed` rend ces mouvements identiques d'un passage à l'autre, pour les mêmes demandes dans le même ordre.
De même sur une carte quand ses experts n'y tiennent pas tous, comme le Qwen4 à 1M de contexte (les trois quarts en RAM) : une
réponse peut alors changer d'un passage à l'autre, même avec la même graine, sauf si la ligne du modèle dans le fichier de
config porte `"adapt-fixed": true`.

**Conversations reprises** (mesurées avec les v0.8 et v0.9). Par défaut, une conversation reprise de son cache ne lit que
ses nouveaux jetons, le plus rapide : sa réponse peut différer dans les derniers bits de la même conversation lue depuis son
début (un message coupé autrement en morceaux arrondit autrement), et chaque façon redonne la même réponse quand on la
rejoue. Mesuré au deuxième tour d'une conversation de 8 000 à 9 300 jetons : elle diffère dès le 5e jeton pour le DeepSeek
Coder, le 23e pour le Flash-Next, le 25e pour Tinfield-1, le 31e pour Inkling 2 Mini, le 33e pour le 27B et le 44e pour
Gemma 4 ; Hy4-flash et DaisyRose-27B ont écrit les mêmes mots avec d'autres bits. Avec `--exact-resume`, Gemma 4, le 27B,
DaisyRose-27B et Inkling 2 Mini (sur une carte) coupent un message en morceaux de taille fixe comptés depuis son début, et
le serveur garde le point de reprise de chaque tour sur cette grille : une conversation reprise donne alors la même réponse,
au bit près, que la même conversation lue depuis le début (mesuré), avec un prix : chaque tour relit jusqu'à un morceau
(mesuré après environ 9 000 jetons : 1,3 s pour Gemma 4, 1,2 s pour le 27B et DaisyRose-27B, 0,5 s pour Inkling), et Inkling
lit un message de 10 000 jetons 1,2 % moins vite. L'option ne change rien pour le DeepSeek Coder, Hy4-flash, le Flash-Next
et Tinfield-1, et le serveur le dit au démarrage : ils gardent leurs experts les plus utilisés sur les cartes et calculent
les autres sur le processeur ou la deuxième carte, et ce placement suit la conversation ; le processeur n'arrondit pas comme
les cartes. Figé, ce placement leur coûterait de 13 à 43 % de leur vitesse d'écriture selon le modèle et la tâche (mesuré :
le Flash-Next -27 % sur une longue réponse, Tinfield-1 -28 %, le DeepSeek Coder et Hy4-flash -43 % sur une sortie
structurée) : ils le gardent.

Depuis la v0.11, le point de reprise d'un tour se pose avant le début de la réponse quand le gabarit du modèle écrit ce
début autrement une fois la réponse finie (Qwen3.6-35B-A3B laisse la réflexion des réponses passées hors de l'historique,
Gemma 4 le canal de réflexion vide) : avant, ces deux-là relisaient toute la conversation à chaque tour
([mesuré](docs/benchmarks.md#long-conversations)). Dans la boucle d'un agent, les points de reprise de ses étapes quittent
le cache avant celui du tour de l'utilisateur.

## Nouveautés de la v0.17

La v0.17 tourne sur Basalt 0.10.0 (`a4cfc94f`, 19 décembre 2026) ; la v0.16 tournait sur Basalt 0.7.3 et 57 de ses commits
suivants. Chaque vitesse ci-dessous compare la v0.17 à la v0.16, mesurées les mêmes nuits sur la même machine, dans les deux
ordres, sauf quand la phrase dit autre chose.

- **Les mêmes réponses, à la même vitesse.** Une réponse à la fois, en jetons par seconde, et le contrôle de qualité de Basalt
  lui-même (`basalt-bench --kld 100`, 100 blocs contre la référence BF16 ; pour Qwen4-35B-A3B, Qwen3.6-35B-A3B et Gemma 4, la
  suite de 417 conversations). « Identique à la v0.16 » : le même KLD, au dernier chiffre.

  | Écriture, jetons/s | KLD | conversation, v0.16 | v0.17 | structurée, v0.16 | v0.17 | prose, v0.16 | v0.17 |
  |---|---|---|---|---|---|---|---|
  | Qwen4-35B-A3B | identique à la v0.16 (0,089229) | 147 (147 / 147) | 146 (146 / 146) | 186 (186 / 186) | 186 (186 / 186) | 135 (135 / 135) | 134 (134 / 134) |
  | Qwen4-35B-A3B, GPTQ | identique à la v0.16 (0,070215) | 145 (145 / 145) | 144 (144 / 144) | 187 (187 / 187) | 186 (186 / 186) | 137 (137 / 137) | 136 (136 / 136) |
  | Qwen4-35B-A3B, DFlash 2 | comme le paquet officiel | 151 (151 / 151) | 153 (153 / 153) | 298 (298 / 298) | 301 (301 / 301) | 128 (128 / 128) | 130 (130 / 130) |
  | Qwen4-35B-A3B, deux cartes | pas mesuré | 147 (147 / 147) | 149 (149 / 149) | 187 (187 / 187) | 188 (188 / 188) | 135 (135 / 135) | 137 (137 / 137) |
  | Qwen4-35B-A3B, deux cartes en file | pas mesuré | 143 (143 / 143) | 144 (144 / 145) | 188 (188 / 188) | 186 (186 / 186) | 133 (133 / 133) | 134 (134 / 134) |
  | Qwen4-35B-A3B, GGUF Q8_0 | identique à la v0.16 (0,034409) | 134 (134 / 134) | 136 (136 / 136) | 166 (166 / 166) | 168 (168 / 168) | 122 (123 / 122) | 125 (125 / 125) |
  | Qwen3.6-35B-A3B | identique à la v0.16 (0,012176) | 304 (303 / 304) | 303 (304 / 303) | 496 (495 / 497) | 496 (496 / 496) | 256 (256 / 256) | 256 (256 / 256) |
  | Qwen3.8-27B | identique à la v0.16 (0,02286) | 94 (95 / 93) | 93 (93 / 93) | 237 (237 / 238) | 237 (237 / 237) | 74 (74 / 73) | 73 (73 / 73) |
  | DaisyRose-27B | identique à la v0.16 (0,02474) | 73 (73 / 72) | 73 (74 / 72) | 206 (207 / 206) | 207 (206 / 207) | 61 (61 / 60) | 61 (60 / 62) |
  | Gemma 4 26B A4B | identique à la v0.16 (0,030569) | 220 (220 / 221) | 221 (221 / 221) | 351 (351 / 351) | 350 (350 / 350) | 174 (174 / 173) | 173 (173 / 173) |
  | Inkling 2 Mini | identique à la v0.16 (0,0029) | 138 (138 / 138) | 138 (138 / 138) | 263 (263 / 264) | 264 (264 / 264) | 119 (119 / 119) | 119 (119 / 119) |
  | Inkling 2 Mini, K/V en INT8 | pas mesuré | 137 (137 / 137) | 139 (139 / 139) | 243 (242 / 243) | 243 (243 / 243) | 119 (119 / 119) | 120 (120 / 120) |
  | Inkling 2 Mini, DFlash 2 | comme le paquet officiel | 149 (149 / 149) | 150 (150 / 150) | 259 (259 / 259) | 259 (259 / 260) | 138 (138 / 138) | 139 (139 / 139) |
  | Qwen3.8-Flash-Next | identique à la v0.16 (0,04929) | 100 (100 / 99) | 100 (99 / 102) | 200 (201 / 198) | 200 (200 / 201) | 92 (93 / 92) | 92 (92 / 92) |
  | Qwen3.8-Flash-Next, `--adapt-fixed` (témoin) | identique à la v0.16 (0,04929) | 98 (98 / 98) | 102 (102 / 102) | 201 (201 / 201) | 201 (201 / 201) | 96 (96 / 96) | 95 (95 / 95) |
  | Tinfield-1 | 0,04918 | 99 (99 / 100) | 96 (96 / 97) | 201 (199 / 203) | 199 (200 / 199) | 93 (91 / 94) | 92 (92 / 91) |
  | Tinfield-1, `--adapt-fixed` (témoin) | 0,04918 | 105 (105 / 105) | 105 (105 / 104) | 201 (201 / 201) | 202 (203 / 202) | 95 (95 / 95) | 94 (95 / 94) |
  | Hy4-flash | identique à la v0.16 (0,20921) | 68 (68 / 68) | 67 (67 / 66) | 124 (124 / 125) | 124 (123 / 124) | 57 (57 / 57) | 56 (56 / 56) |
  | DeepSeek-V4.1-Flash Coder | identique à la v0.16 (0,85496) | 69 (67 / 71) | 70 (69 / 71) | 123 (122 / 123) | 123 (123 / 123) | 63 (62 / 63) | 63 (63 / 64) |
  | DeepSeek-V4.1-Flash Coder, en file | pas mesuré | 57 (58 / 56) | 57 (57 / 57) | 111 (111 / 112) | 112 (112 / 112) | 52 (51 / 52) | 53 (53 / 53) |

  | Lecture du message, jetons/s | 4K, v0.16 | v0.17 | 16K, v0.16 | v0.17 | 32K, v0.16 | v0.17 |
  |---|---|---|---|---|---|---|
  | Qwen4-35B-A3B | 5 174 (5 173 / 5 176) | 5 171 (5 171 / 5 171) | 5 083 (5 083 / 5 083) | 5 083 (5 083 / 5 083) | 4 980 (4 980 / 4 981) | 4 977 (4 978 / 4 976) |
  | Qwen4-35B-A3B, GPTQ | 5 182 (5 182 / 5 182) | 5 176 (5 177 / 5 176) | 5 089 (5 087 / 5 091) | 5 092 (5 094 / 5 089) | 4 990 (4 990 / 4 990) | 4 986 (4 986 / 4 986) |
  | Qwen4-35B-A3B, DFlash 2 | 5 012 (5 013 / 5 011) | 5 012 (5 011 / 5 014) | 5 037 (5 041 / 5 034) | 5 037 (5 036 / 5 038) | 4 969 (4 969 / 4 969) | 4 969 (4 968 / 4 970) |
  | Qwen4-35B-A3B, deux cartes | 4 745 (4 747 / 4 743) | 4 736 (4 736 / 4 736) | 5 091 (5 092 / 5 091) | 5 081 (5 082 / 5 081) | 4 925 (4 925 / 4 925) | 4 922 (4 923 / 4 922) |
  | Qwen4-35B-A3B, deux cartes en file | 5 617 (5 618 / 5 615) | 5 617 (5 616 / 5 618) | 6 837 (6 838 / 6 836) | 6 838 (6 837 / 6 840) | 7 207 (7 209 / 7 206) | 7 207 (7 205 / 7 209) |
  | Qwen4-35B-A3B, GGUF Q8_0 | 4 561 (4 562 / 4 561) | 4 553 (4 550 / 4 556) | 5 393 (5 388 / 5 398) | 5 378 (5 375 / 5 382) | 5 640 (5 633 / 5 646) | 5 634 (5 631 / 5 637) |
  | Qwen3.6-35B-A3B | 7 071 (7 064 / 7 079) | 7 074 (7 083 / 7 065) | 6 143 (6 113 / 6 173) | 6 124 (6 135 / 6 112) | 5 079 (5 029 / 5 128) | 5 066 (5 115 / 5 016) |
  | Qwen3.8-27B | 1 374 (1 376 / 1 372) | 1 367 (1 372 / 1 363) | 1 241 (1 240 / 1 242) | 1 242 (1 244 / 1 241) | 1 114 (1 113 / 1 115) | 1 113 (1 115 / 1 112) |
  | DaisyRose-27B | 1 380 (1 378 / 1 382) | 1 378 (1 376 / 1 380) | 1 242 (1 238 / 1 246) | 1 248 (1 249 / 1 247) | 1 113 (1 113 / 1 113) | 1 113 (1 112 / 1 115) |
  | Gemma 4 26B A4B | 4 563 (4 511 / 4 616) | 4 594 (4 594 / 4 595) | 3 905 (3 904 / 3 907) | 3 879 (3 881 / 3 877) | 3 232 (3 230 / 3 234) | 3 213 (3 218 / 3 208) |
  | Inkling 2 Mini | 3 088 (3 119 / 3 057) | 3 028 (3 008 / 3 048) | 2 726 (2 725 / 2 727) | 2 722 (2 719 / 2 726) | 2 464 (2 463 / 2 466) | 2 469 (2 465 / 2 472) |
  | Inkling 2 Mini, K/V en INT8 | 3 081 (3 067 / 3 096) | 3 060 (3 041 / 3 080) | 2 786 (2 789 / 2 784) | 2 787 (2 786 / 2 788) | 2 558 (2 557 / 2 560) | 2 564 (2 563 / 2 565) |
  | Inkling 2 Mini, DFlash 2 | 3 097 (3 113 / 3 080) | 3 114 (3 108 / 3 121) | 2 763 (2 776 / 2 750) | 2 768 (2 760 / 2 776) | 2 485 (2 493 / 2 477) | 2 481 (2 477 / 2 485) |
  | Qwen3.8-Flash-Next | 3 045 (3 020 / 3 069) | 3 043 (3 067 / 3 020) | 3 589 (3 551 / 3 626) | 3 610 (3 649 / 3 571) | 3 487 (3 473 / 3 500) | 3 481 (3 516 / 3 446) |
  | Tinfield-1 | 3 033 (3 009 / 3 057) | 3 002 (2 992 / 3 013) | 3 557 (3 546 / 3 568) | 3 583 (3 579 / 3 587) | 3 464 (3 439 / 3 489) | 3 475 (3 472 / 3 478) |
  | Hy4-flash | 500 (501 / 500) | 504 (504 / 504) | 838 (840 / 837) | 838 (840 / 836) | pas lu | pas lu |
  | DeepSeek-V4.1-Flash Coder | 535 (535 / 535) | 541 (540 / 543) | pas lu | pas lu | pas lu | pas lu |
  | DeepSeek-V4.1-Flash Coder, en file | 344 (344 / 344) | 371 (373 / 369) | pas lu | pas lu | pas lu | pas lu |

  `basalt-bench -t conv,struct,prose -p 4096,16384,32768`, graine 7, les passages chauds, en jetons/s. v0.17 et v0.16 : la moyenne des deux ordres, puis chaque ordre (direct / inverse), les mêmes nuits. Les écarts du texte sont calculés sur les mesures exactes : refaits sur les nombres arrondis des tableaux, ils peuvent différer de quelques dixièmes de point. KLD contre BF16 : « identique à la v0.16 » quand c'est la même valeur, au dernier chiffre. « pas lu » : l'essai de ce modèle ne lit pas un message aussi long ; « pas mesuré » : aucun passage de cette campagne ne l'a mesuré.

  Le plus grand écart est de 3,0 %, Tinfield-1 en conversation à la graine 7, un texte dont les brouillons sont moins souvent
  gardés ; sur cinq graines, il écrit 1,3 % plus vite que la v0.16. Trois autres lignes sont 1,2 à 1,5 % plus lentes dans les
  deux ordres, chacune avec une plus petite part de ses brouillons gardée : Hy4-flash en conversation (0,3 % plus lent une
  autre nuit) et en prose, et le témoin `--adapt-fixed` du Flash-Next en prose. Le KLD du Flash-Next est celui de son passage
  avec `--adapt-fixed` : sans cette option, il bouge d'un passage à l'autre, comme en v0.16 (0,0486 à 0,0495), parce qu'une
  carte calcule un expert avec d'autres arrondis que le processeur. Tinfield-1 n'a pas de mesure du KLD avec `--adapt-fixed` :
  son KLD bouge de la même façon (0,04893 et 0,04918 en deux passages de la v0.17). Hy4-flash et le DeepSeek Coder gardent une
  partie de leurs experts en RAM, et lesquels une carte calcule à la place du processeur se décide en marche : leur KLD bouge
  un peu lui aussi (sur les dernières versions et les étapes de cette fusion, Hy4-flash : 0,2064 à 0,2110 ; le DeepSeek Coder :
  0,8530 à 0,8550). Avec ce choix figé, Hy4-flash donne 0,20921 et le
  DeepSeek Coder 0,85496, comme la v0.16 au dernier chiffre. La suite des noyaux de la V100 (`ctest -L gpu`) : 194 essais passent, 50 sont sautés, des noyaux écrits pour des cartes plus récentes qu'une V100 ne fait pas
  tourner.
- **Plusieurs demandes à la fois sur Qwen4-35B-A3B gardent la vitesse de la v0.16, à 1 % près.** Un réglage de Basalt 0.9.0
  pour les cartes récentes reste éteint sur une V100, et une limite sur le lancement des noyaux des experts s'est éteinte avec
  lui : sans cette limite, la fenêtre qui vérifie les brouillons de plusieurs demandes coûtait environ 1,3 % de plus par ligne,
  et Qwen4-35B-A3B écrivait 1,1 % (trois à la fois) et 1,4 % (quatre à la fois) moins vite que la v0.16. La v0.17 garde la
  limite sur une V100, comme la v0.16 : les mêmes résultats, au bit près, deux et trois à la fois à la vitesse de la v0.16
  (+0,2 % et -0,1 %), quatre à la fois 1,0 % moins vite (0,8 % et 1,2 % selon l'ordre). Toutes les réponses ensemble, en jetons
  par seconde, sur une V100 :

  | Réponses à la fois | Qwen4-35B-A3B, v0.16 | v0.17 | Qwen3.6-35B-A3B, v0.16 | v0.17 |
  |---|---|---|---|---|
  | 2 | 178 (178 / 179) | 179 (179 / 179) | 358 (357 / 358) | 357 (355 / 358) |
  | 3 | 206 (207 / 206) | 206 (206 / 206) | 434 (435 / 434) | 437 (437 / 437) |
  | 4 | 221 (221 / 220) | 218 (219 / 218) | 487 (488 / 487) | 485 (485 / 485) |
  | 8 | | | 586 (587 / 586) | 587 (588 / 587) |

- **Plusieurs réponses à la fois sur Gemma 4 26B-A4B gardent la vitesse de la v0.16 sous Windows.** Basalt 0.8.0 élargit les
  fenêtres qui vérifient les brouillons de plusieurs demandes sur un paquet à experts, de 16 lignes à 64 au plus : chacune de
  huit demandes reçoit alors trois brouillons par tour au lieu d'un, et une plus petite part en est gardée. Sur une V100 sous
  Windows, Gemma 4 26B-A4B écrivait quatre réponses à la fois 4,5 % moins vite avec elles, et huit 11,5 % moins vite
  (353 jetons/s contre 399, toutes les réponses ensemble, sur une V100). La v0.17 garde les fenêtres de la v0.16 sur une carte
  sans la mémoire virtuelle du pilote : les mêmes réponses, au bit près, à la vitesse de la v0.16.
  `BASALT_GEMMA4_WIDE_WINDOWS=1` y rallume les fenêtres larges, et `=0` garde les fenêtres de 16 lignes sur toute carte.

- **Inkling 2 Mini écrit le JSON à la vitesse de la v0.16 : 264 jetons/s contre 263, les mêmes nuits.** La v0.16 l'avait mesuré
  environ 1 % sous la v0.14 (262 contre 265), et la v0.17 laisse ce chemin tel quel. La perte est dans les fenêtres de la cible
  qui vérifient les brouillons, et seulement avec le cache fp16, celui par défaut : mesurées fenêtre par fenêtre sur les mêmes
  textes, celles de la v0.16 durent environ 0,5 % de plus que celles de la v0.14 en fp16, avec le brouillon DSpark comme avec
  DFlash 2, et environ 0,2 % de moins avec `--kv int8`. Les noyaux que seul le cache fp16 utilise à cet endroit ont les mêmes
  sources qu'en v0.14, et en v0.16 le même code machine. La cause n'est pas encore trouvée.
- **Les textes de Lapilli disent maintenant ce que fait une V100.** Plusieurs venaient de Basalt et décrivaient des cartes plus
  récentes :
  - `basalt --help`, la page du JSON de `basalt doctor` et la description de l'API nomment ce que le docteur vérifie : un pilote
    NVIDIA pour CUDA 12 ou plus récent et une V100, là où ils nommaient CUDA 13 et une carte Blackwell ;
  - la page des GPU (`docs/configuration/gpus.md`) : chaque carte est une V100 ; un modèle dont les autres cartes tiennent les
    experts tourne en `peer` sans `--gpu-mode` (Qwen4-35B-A3B aussi) ; sa ligne de départ est celle de deux V100 ;
  - `--kv` : aucun modèle ne prend `k8v5` sur une V100, et le Flash-Next, Qwen4-35B-A3B et Inkling 2 Mini n'y prennent pas non
    plus `nvfp4` (le Flash-Next et Qwen4-35B-A3B y prennent `fp16`, `int8` et `k8v4`) ; des formats que nomme `--kv-resident`,
    seul `int8` y tourne ;
  - `--kv-pool` : sous Windows, une V100 n'a pas de gestion de mémoire virtuelle, donc chaque place garde son contexte entier dès
    le départ ;
  - le brouillon par défaut : sur une V100, le MTP reste le brouillon par défaut à côté d'un brouillon par blocs DFlash 2, et
    aucun brouillon par blocs ne tourne sur une coupe en couches ;
  - le guide de Qwen4-35B-A3B : une V100, le téléchargement de la révision `48ac2749` (celle que donne ce README), et pourquoi la
    révision la plus récente de Basalt est refusée ;
  - les mesures de Basalt sur des cartes Blackwell sont dites comme telles ;
  - une seconde carte qui n'est pas une V100 est refusée par « Lapilli runs on V100 cards only », là où le message conseillait
    une option de compilation que la compilation refuse.
- **Un paquet DeepSeek en MXFP8 est refusé au départ sur une V100, par une phrase.** Basalt construit maintenant des paquets
  natifs de DeepSeek-V4.1 depuis le checkpoint publié par DeepSeek, avec des matrices en MXFP8, qu'une V100 ne calcule pas :
  sans ce contrôle, le moteur s'arrêtait au milieu d'une réponse. Le paquet du DeepSeek Coder d'À propos > Modèles, en types
  GGUF, tourne comme avant.
- **Python 3.12, d'après `uv.lock`, comme dans Basalt.** `pyproject.toml` et `uv.lock` remplacent `requirements.txt` : `uv sync`
  à la racine de l'archive fait le `.venv` du serveur avec les versions que fixe `uv.lock`, et installe un Python 3.12 à 3.14
  quand la machine n'en a pas. Une compilation le fait aussi (`-DBASALT_PYTHON_ENV=OFF` vous le laisse). Voir
  [Mettre à jour depuis la v0.16](#mettre-à-jour-depuis-la-v016).
- **`basalt doctor`, avant que le serveur démarre.** `basalt serve` vérifie d'abord ce qu'il faut pour servir, une ligne chacun :
  le pilote NVIDIA (CUDA 12 ou plus récent), une V100, cuBLAS, les paquets Python aux versions que fixe `uv.lock`, les fichiers
  des modèles et le port du serveur ; un problème arrête le départ, avec sa solution. `bin\basalt doctor` fait les mêmes
  vérifications seul (`--json` pour un script), et `basalt config check FICHIER` nomme chaque réglage d'un fichier de réglages
  que le serveur refuserait, sans le démarrer.
- **« Demandes servies à la fois » dit ce que fait une V100 sous Windows.** Le pilote n'y donne pas de mémoire virtuelle à une
  V100, donc chaque demande servie à la fois garde un contexte entier sur la carte dès le départ. Sur une telle carte, À propos,
  **Réglages du moteur**, **Demandes servies à la fois** se termine maintenant par : « Chaque demande de plus garde un contexte
  entier sur la carte dès le démarrage : plus le contexte est long, moins la carte en tient. » Le moteur le dit au départ ;
  `/metrics` le donne en `engine.vmm`.
- **Sur deux cartes, le Flash-Next garde en RAM les experts qu'emprunte la lecture d'un message, comme la v0.16.**
  Basalt 0.8.0 ne les garde plus quand les experts tournent sur deux cartes : chaque lecture les reprenait alors dans le
  fichier du paquet avant le premier mot, et le Flash-Next et Tinfield-1 lisaient un message d'environ 4 200 jetons 10 %
  moins vite par le serveur. Lapilli les garde, et les deux lisent de nouveau ce message à la vitesse de la v0.16 (le
  Flash-Next 0,7 % plus vite, Tinfield-1 0,7 % moins vite). Basalt 0.9.0 en laisse aussi une partie sans copie en RAM,
  pour que les échanges adaptatifs aient toujours des experts à sortir (son quota de victimes) : avec lui,
  `basalt-bench` mesurait encore le Flash-Next 25,5 % moins vite sur un message de 4K (mesuré une fois). Lapilli ne le
  fait tourner qu'avec `BASALT_VICTIM_QUOTA=1`. Ils prennent environ 5 Gio de plus de RAM verrouillée, 25,7 Gio en tout
  pour le Flash-Next sur deux V100 de 32 Go. Sous Windows, ils doivent tenir sous 45 % de la RAM, à côté des autres
  experts gardés en RAM : avec 96 Go, ils tiennent ; avec moins, le moteur dit au départ combien tiennent.
- **Une conversation reprend sans attendre que la mémoire libérée retourne au système, comme la v0.16.** Basalt 0.9.0 rend au
  système la mémoire que libèrent ses conversations rangées en RAM chaque fois qu'il en range ou en reprend une, et une
  reprise l'attend avant de lire le message : avec ce rendu, le Flash-Next reprenait une conversation 13 ms plus tard à
  chaque fois par le serveur, et chaque demande de titre ou d'étiquettes entre deux tours fait du tour suivant une reprise.
  Lapilli ne le fait qu'avec `BASALT_PARK_HEAP_RELEASE=1`. Sans cette variable, comme la v0.16, un serveur au repos garde
  cette mémoire pour ses conversations suivantes, au plus quatre blocs de points de reprise en réserve et les pages libres du
  tas, jusqu'à ce qu'un pool de segments se vide ou que la garde de RAM en ait besoin.
- **Basalt 0.8.0, 0.9.0 et 0.10.0 dessous.** Ce qu'ils apportent avec les dix modèles sur une V100 :
  - une seule table déclare toutes les options (`data/flags.toml`) : `basalt --help`, `--list-flags`, les options du serveur,
    le schéma du fichier de réglages et la référence des réglages en sont tirés ; un nombre que le moteur ne sait pas lire arrête
    le départ avec la raison, là où `--max-context 8k` était lu 8 ;
  - `--kv-pool full|N` garde un plancher de contexte dès le départ ([Mettre à jour depuis la v0.16](#mettre-à-jour-depuis-la-v016)) ;
    `--max-loaded-models N` garde jusqu'à N modèles chargés, jamais deux sur la même carte : avec deux V100, deux modèles réglés
    chacun sur une carte, et un modèle sur les deux cartes arrête l'autre quand il se charge (pas encore essayé sur nos V100) ; en
    v0.17, l'onglet Images travaille avec un seul modèle chargé à la fois : quand N en laisse charger deux ou plus en même temps, il
    refuse les créations en disant pourquoi, et la valeur par défaut, 1, le garde en service ; `--max-queue` et `--queue-timeout`
    répondent 429 et 503 quand trop de demandes attendent ;
  - `--gpu-plan` ajoute une section `memory`, un départ à blanc : ce qu'il mettrait sur chaque carte et en RAM, s'il démarre,
    et pour chaque format de KV le plus grand contexte qui démarre. Il lit l'en-tête du paquet, ses métadonnées et ses petites
    sections (les index, le tokenizer), jamais un poids. Basalt l'a comparé à de vrais départs sur ses propres cartes ; nous
    ne l'avons pas encore fait sur nos V100, où le KV se dimensionne sans mémoire virtuelle ;
  - les clients agents : une longue conversation renvoyée en d'autres morceaux que ceux du découpeur est retrouvée à toute
    longueur ; après des appels d'outils, le tour suivant de l'utilisateur reprend sur sa place ; une conversation qui finit par
    le texte de l'assistant lui-même est continuée sur toutes les API de discussion (le préremplissage de llama.cpp, le tour
    final de l'assistant chez Anthropic), et `/apply-template` montre cette suite ;
  - l'API Responses envoie la réflexion sur un seul canal (voir [Mettre à jour depuis la v0.16](#mettre-à-jour-depuis-la-v016)) ;
    deux images sans texte entre elles sont lues ; un dépassement du contexte sur `/v1/messages` est dit avec les mots
    qu'attendent les clients d'Anthropic, pour qu'ils compactent ; le base64 d'un document peut être coupé en lignes, comme
    celui d'une image ;
  - `--conversation-idle-seconds S` sort de la VRAM une conversation inactive depuis S secondes (coupé par défaut) ; les
    serveurs d'un même modèle peuvent partager leur dossier de conversations, et une conversation rangée par l'un reprend sur un
    autre ; une conversation en cours d'écriture sur le disque garde ses points de reprise ;
  - `--peer-reserve-mib` prend une valeur par carte pair ; `GET /openapi.json`, avec `/docs` et `/redoc` ;
    `POST /v1/cache/clear` ; dans `/metrics`, le temps d'attente des demandes, les demandes refusées faute de place pour le
    contexte et les places en service ;
  - le serveur écarte plus tôt les entrées hostiles : la ligne de demande et les en-têtes doivent arriver en 30 secondes, une
    grammaire GBNF imbriquée sur plus de 100 niveaux est refusée, une vidéo ne s'ouvre que comme un seul fichier local autonome,
    et les routes Kobold, de modèle de discussion et de comptage de jetons refusent une page étrangère ;
  - les experts en RAM tournent sur les noyaux du processeur les plus récents de Basalt : une voie AVX-VNNI pour les formats
    K-quant sur les processeurs qui l'ont, des lignes i-quant (IQ1 compris) et Q2_0 jusqu'à 8 jetons à la fois, un
    quantificateur Q8_K vectorisé. Le Flash-Next, Tinfield-1 et le DeepSeek Coder des tableaux plus haut y calculent les
    experts que leurs cartes ne tiennent pas ; nous n'avons pas chronométré ces noyaux seuls ;
  - la bibliothèque d'exécution de CUDA et, sous Windows, celle du C sont liées dans les programmes du moteur ; cuBLAS 12 se charge à son
    premier usage, donc un programme démarre sans lui et dit ce qui manque.

  Là où Basalt a changé un chemin que prend une V100, la v0.17 garde celui de la V100 quand celui de Basalt n'est pas fait pour
  cette carte : la limite sur le lancement des experts, plus haut ; la lecture des messages du Qwen4 (avec les corrections de
  Basalt : une lecture qui échoue ne fait plus échouer la suivante, un bloc d'expert manquant est refusé, une lecture arrêtée
  tôt attend ses copies, l'envoi qui échoue est nommé) ; le partage d'un message avec une carte pair, avec ses trois jeux de
  tampons ; la façon de choisir les brouillons ; la priorité haute du flux principal du Qwen4 ; la part du processeur dans la
  lecture d'un message, choisie selon le coût. Sur une coupe en couches, c'est le MTP qui fait les brouillons (Basalt y prend
  DFlash 2, depuis un chemin de lecture que Lapilli n'utilise pas), et sur une seule V100 le MTP reste le brouillon par défaut
  d'un paquet qui a les deux. Les appels de Basalt qui demandent CUDA 12.8 ou 13 prennent leur équivalent de CUDA 12.6, avec
  les mêmes octets. L'accès direct entre cartes reste coupé sur une V100, à chaque nouvel endroit où Basalt l'allume. Mistral 5
  Nano et Muse Glimmer 1.5, nouveaux dans Basalt 0.9.0 et 0.10.0, restent hors de la construction pour V100 : leurs noyaux sont
  écrits pour des cartes plus récentes.
- **Lapilli 0.17.0** dans À propos et `/metrics`.

### Mettre à jour depuis la v0.16

- **Python 3.12 à 3.14, et `uv sync` au lieu de `requirements.txt`.** `requirements.txt` a disparu, comme dans Basalt 0.8.0 :
  `pyproject.toml` et `uv.lock` décrivent l'environnement du serveur. À la racine de l'archive, `uv sync` fait le `.venv` (il
  installe un Python 3.12 à 3.14 si la machine n'en a pas), puis `bin\basalt doctor` le vérifie. Un `.venv` fait pour la v0.16
  (Python 3.10 ou 3.11, `pip install -r requirements.txt`) ne passe pas : `basalt serve` s'arrête sur la version de son Python et
  sur celles de ses paquets. Supprimez-le, ou dépliez la v0.17 dans un dossier neuf, et lancez `uv sync`.
  `basalt serve --python PY` nomme toujours un autre interpréteur, que les mêmes vérifications jugent.
- **`--no-kv-pool` et `--kv-pool off` ont disparu** (`"kv-pool": false` dans un fichier de réglages) : `--kv-pool full` garde le
  contexte entier de chaque place dès le départ, comme eux. Sous Windows, une V100 n'a pas de gestion de mémoire virtuelle, donc
  chaque place garde de toute façon son contexte entier : `full` ou un nombre n'y ajoute rien, et le DeepSeek Coder, Hy4-flash
  et ERNIE-5.5-Flash les refusent au départ. Un fichier de réglages qui a encore l'une des anciennes écritures s'arrête au
  départ ; `basalt config check FICHIER` les nomme.
- **`--gpu-mode` n'est toujours pas nécessaire avec deux V100 pour un modèle dont la seconde carte tient les experts** : il
  tourne en `peer`, comme en v0.16 (le Flash-Next, Tinfield-1, Hy4-flash, le DeepSeek Coder, Qwen4-35B-A3B). Basalt le demande
  dès deux cartes ; Lapilli ne le demande que pour les autres modèles.
- **Le DeepSeek Coder sur une coupe en couches** (`--gpu-mode split`) garde deux tampons pour les experts qu'un message lit en
  RAM, comme Basalt 0.8.0 et 0.9.0, là où la v0.16 en prenait jusqu'à trois ; l'anneau plus profond de Basalt 0.10.0 n'est pas
  pris sur une V100, où il n'est pas mesuré et où ses tampons prendraient la mémoire de la seconde carte. Les mêmes nuits, il
  a écrit aussi vite que la v0.16 (+0,5 % en conversation et en JSON, +2,5 % en prose) et lu un message de 4K 7,9 % plus vite.
  Sur deux V100, il tourne en `peer` par défaut, ce qui ne change pas.
- **`--kv q4_0` a disparu** (Basalt 0.8.0) : sur une V100, le Flash-Next et Qwen4-35B-A3B prennent `fp16`, `int8` et `k8v4` ;
  `nvfp4` et `k8v5` y sont toujours refusés, par une phrase.
- **`--pool-affinity pcores`** s'écrit `p-cores`.
- **Un paquet DeepSeek en MXFP8 est refusé sur une V100**, au départ et par une phrase : les paquets natifs de DeepSeek-V4.1 de
  Basalt, faits depuis le checkpoint publié par DeepSeek, gardent des matrices en MXFP8, qu'une V100 ne calcule pas. Le paquet du
  DeepSeek Coder de ce README, en types GGUF, tourne comme avant.
- **Garder la révision `48ac2749` du paquet officiel de Qwen4-35B-A3B.** La révision la plus récente de Basalt garde des lignes
  denses en int8, une tête en int8 et des hyper-connexions en FP8, qu'une V100 refuse au départ, comme la v0.16 ; le README et le
  guide du modèle téléchargent `48ac2749`.
- **Les paquets de la v0.16 tournent tels quels, et ceux d'À propos > Modèles ne changent pas.** Le convertisseur de
  Basalt 0.10.0 écrit le brouillon DFlash 2 de Qwen4-35B-A3B en NVFP4, que le brouillon refuse sur une V100 ; celui de
  Lapilli le garde en Q8_0, comme celui de la v0.16, et refait les paquets d'À propos > Modèles octet pour octet.
- **Un GGUF qui porte les métadonnées d'un autre modèle est refusé** (Basalt 0.10.0) : des clés au nom d'une autre
  architecture (`deepseek41.` dans un fichier du Qwen4, par exemple) arrêtent la conversion. Les autres métadonnées que le
  convertisseur ne lit pas passent toujours, avec un avertissement là où la v0.16 écrivait une note.
- **L'API Responses envoie la réflexion sur un seul canal** (Basalt 0.10.0) : une demande qui veut un résumé
  (`reasoning.summary` `auto`, `concise` ou `detailed`, comme l'envoie Codex) la reçoit sur le canal du résumé seulement, toute
  autre demande seulement en `reasoning_text` ; un `reasoning.summary` inconnu est refusé. Un client qui montrait les deux canaux
  la montrait deux fois.
- **`/v1/models` nomme les niveaux d'effort comme le fait le modèle de discussion de chaque modèle** (Basalt 0.10.0) : `xhigh` ou
  `high` en haut, là où il disait `max` ; une demande qui nomme `max` tourne comme avant.
- **Plusieurs longs prompts à la fois** (Basalt 0.9.0) : une lecture de prompt qui s'est effacée devant une autre demande finit
  maintenant avant qu'une autre longue lecture commence ; une demande de moins de la moitié de sa longueur, ou d'une priorité
  plus haute, passe toujours devant. Les réponses sont les mêmes ; seul l'ordre change.
- **Un nombre que le moteur ne sait pas lire arrête le départ** : `--max-context 8k`, lu 8 avant, se termine maintenant par
  `needs an integer within range`. Un départ refusé pour ses réglages sort avec le code 78 et n'est pas relancé.
- **`basalt-probe` a disparu**, comme annoncé avec la v0.16. `bin\` a `basalt-device` à la place, que `basalt-bench` lance pour
  relever le lien des cartes.
- **La ligne de départ du serveur dit `verify-window=`** là où elle disait `spec=`, pour les scripts qui la lisent.
- **Des options neuves utiles sur une V100** : `--max-loaded-models N`, `--max-queue N`, `--queue-timeout S` ;
  `--conversation-idle-seconds S` ; `--peer-reserve-mib` avec une valeur par carte pair ; `--gpu-plan` et sa partie mémoire ;
  `basalt doctor` et `basalt config check FICHIER` ; `POST /v1/cache/clear`. Le `--help` de chacune dit ce qu'elle fait.
- Le serveur tourne maintenant sur Python 3.12 à 3.14 (la v0.16 tournait sur 3.10 ou plus récent).

## Nouveautés de la v0.16

La v0.15 n'a pas été publiée : ce qu'elle a fait est ici aussi. La v0.16 tourne sur Basalt 0.7.3 et 57 de ses commits
suivants (la v0.14 tournait sur Basalt 0.6.2 et son `main` du 5 décembre). Chaque chiffre ci-dessous compare la v0.16 à la v0.14, mesurées les mêmes nuits sur la même machine.

- **Le Flash-Next et Tinfield-1 lisent les messages 2,0 à 2,3 fois plus vite sur deux V100.** Les mêmes textes, la même nuit, Flash-Next, le premier mot :

  | Jetons neufs | v0.14 | v0.16 |
  |---|---|---|
  | 352 | 0,59 s | 0,28 s |
  | 1 322 | 1,23 s | 0,61 s |
  | 6 258 | 4,27 s | 1,96 s |
  | 11 827 | 7,75 s | 3,57 s |
  | 21 131 | 11,99 s | 5,69 s |

  Le tour d'un agent (600 ou 2 500 jetons neufs au bout d'une conversation de 6 000 à 92 000) se lit 1,9 à 2,1 fois plus vite, et,
  avec une réponse à la fois (le réglage par défaut), les experts que la lecture avait écartés reviennent
  à côté des premiers mots, là où la v0.14 les rendait pendant la lecture. La qualité est la même : KLD 0,0495 contre 0,0496 pour le Flash-Next ; 0,0892 contre 0,0894 sur les 417
  conversations de la suite du Qwen4. Ce qui a changé, pas à pas : [How Lapilli runs on a V100](docs/v100.md#what-v016-changed-on-a-v100) (en anglais).
- **Les cartes en file lisent les longs messages 1,8 à 2,1 fois plus vite** (`--gpu-mode split`) : le message est découpé pour qu'aucune carte n'attende les autres. Qwen4-35B-A3B sur deux V100 avec le contexte
  en INT8 : 807 jetons en 244 ms au lieu de 509, 25 635 en 3,69 s au lieu de 6,19 ; avec `basalt-bench`, un message de 4 096 / 16 384 / 32 768 jetons se lit à 5 618 / 6 836 / 7 206 jetons/s
  au lieu de 2 968 / 3 913 / 4 352. La question venait de BumBee-dev, avec trois V100 (n° 13).
- **Sur une seule V100, Qwen4-35B-A3B lit 1,6 à 2,3 fois plus vite** : 360 jetons en 148 ms au lieu de 342, 2 802 en 0,66 s au lieu de 1,14, 15 212 en 2,9 s au lieu de 4,7.
- **Les autres modèles à une carte lisent 2 à 45 % plus vite, surtout les messages courts.** Qwen3.8-27B et DaisyRose-27B lisent un message de 200 jetons 44 à 45 % plus vite (le 27B : 215 ms au lieu de
  310), un de 400 21 %, un long texte 2 à 4 % ; Qwen3.6-35B-A3B lit 6 à 17 % plus vite à toutes les longueurs.
- **Plusieurs réponses à la fois s'écrivent jusqu'à 3,4 fois plus vite.** Avec plusieurs places, Qwen3.6-35B-A3B perdait ses brouillons dès que deux réponses s'écrivaient ensemble, et les fenêtres
  partagées du 27B et de DaisyRose dépassaient les 16 lignes que prennent les noyaux d'une V100. Les deux sont réparés. Jetons par seconde, toutes les réponses ensemble, sur une V100, chaque réponse avec
  exactement le texte qu'elle écrit seule :

  | Réponses à la fois | Qwen3.6-35B-A3B, v0.14 | v0.16 | Qwen3.8-27B, v0.14 | v0.16 |
  |---|---|---|---|---|
  | 2 | 193 | 357 | 114 | 127 |
  | 4 | 192 | 486 | 84 | 157 |
  | 8 | 172 | 586 | 64 | 189 |

  Plusieurs réponses à la fois se demandent maintenant, dans À propos, **Réglages du moteur**, **Demandes servies à la fois**, ou avec `--max-running` : une seule est le
  réglage par défaut, sous Linux aussi ([Mettre à jour depuis la v0.14](#mettre-à-jour-depuis-la-v014)).
  Avec plusieurs places, ce que le brouillon MTP du Qwen4 retient d'un message de plus de 64 jetons neufs va maintenant dans la place de ce message (un correctif de
  Basalt). Mesuré à part, avec et sans lui, sur une V100 à deux places (`--max-running 2`) et des messages d'environ 465 mots : les mêmes textes, au caractère près ;
  66,6 % des brouillons gardés au lieu de 65,6 % pour une réponse seule, qui s'écrit de 1,0 à 2,4 % plus vite (136,8 à 138,5 jetons/s au lieu de 135,3 à 135,5) ; 67,1 % au lieu
  de 66,1 % pour la première de deux réponses à la fois, 0,2 point de plus pour la seconde. Un message de 64 jetons neufs ou moins passe par les fenêtres du
  décodage (`--short-read 64`) : rien ne change pour lui. Avec une réponse à la fois, le réglage par défaut, la vitesse ne change pas.
  Sur une V100, le Qwen4, le Flash-Next et Tinfield-1 ne donnent plus à chacune de plusieurs réponses que les brouillons qui valent leur
  temps, et non plus toute sa fenêtre : le moteur chronomètre ses fenêtres et répartit les brouillons dans l'ordre de leur chance d'être
  gardés, tant que chacun rapporte plus de jetons par seconde (`BASALT_EXP_DRAFT_COST=0` éteint ce partage ; une réponse à la fois et
  `--reproducible` restent comme avant). Avec et sans ce partage, le Qwen4 écrit les mêmes textes, au caractère près. Toutes les réponses
  ensemble, contre la v0.14 : sur une V100, Qwen4-35B-A3B écrit deux réponses 18 % plus vite (quatre : 220 jetons/s, 218 avec la v0.14) ;
  sur deux V100, le Flash-Next en écrit deux 31 % plus vite (quatre : 133 jetons/s, 116 avec la v0.14), Tinfield-1 deux 25 % plus vite.
- **À plusieurs places, une conversation garde son état à elle.** Sur ces trois modèles, les derniers jetons d'une réponse pouvaient être remplacés, dans ce que le modèle retient de sa conversation, par
  ceux de la réponse écrite à côté, quand la première venait de finir. Dans Lapilli depuis la v0.12 (sous Linux par défaut, sous Windows seulement avec `--max-running` à 2 ou plus) :
  avec une voisine qui écrit entre ses deux tours, 12 conversations sur 12 recevaient un autre deuxième tour, aucune sur 12 maintenant. Réparé, et signalé à Basalt.
- **Un serveur dont la mémoire des conversations est presque pleine ne s'arrête plus** (plusieurs places) : une longue lecture qui laissait passer des réponses en cours gardait sa place, elles l'attendaient, et elle les
  attendait, pour toujours. Dans les mêmes conditions, une courte demande qui avait la place était refusée, et une réponse pouvait finir au milieu. Trouvé en jouant des clients au hasard sur le vrai serveur, avec
  un faux modèle : 65 séries sur 80 passaient avec la v0.14, toutes depuis.
- **Un titre demandé entre deux messages ne coûte plus toute la conversation.** Les pages de discussion demandent au modèle un titre, des étiquettes ou des idées après chaque réponse. Avec une réponse à la fois
  (le réglage par défaut), cette demande prenait la place de la conversation, et le message suivant la relisait en entier. La conversation attend maintenant en RAM (une seule, tant que 2,5 Go restent
  libres) ; des messages qui ne reviennent jamais cessent d'être copiés après trois (`--conversation-cache-min-tokens` avec un très grand nombre l'éteint). Cinq
  messages sur un texte de 3 000 jetons, un titre et des étiquettes après chacun ; le premier mot, à partir du deuxième message :

  | | v0.14 | v0.16 |
  |---|---|---|
  | Qwen3.8-Flash-Next, deux V100 | 2,43 s | 0,41 s |
  | Qwen3.8-27B | 2,68 s | 0,72 s |
  | Qwen3.6-35B-A3B | 0,54 s | 0,19 s |

  Correctifs de Basalt : avec plusieurs places, une session nommée dont le programme ne renvoie pas la réflexion n'est plus relue en entier à chaque message ; une réponse que le modèle a écrite avec d'autres jetons que le découpage ordinaire est
  reconnue ; les conversations rangées d'Inkling 2 sont reprises au lieu d'être relues depuis le début ; un tour après une longue pause garde sa place en mémoire.
- **Un client qui attend son tour a des nouvelles du serveur.** Une demande qui attend (la fin d'une autre réponse, la lecture d'une image, le chargement d'un modèle) reçoit un signe de vie toutes les
  10 secondes, dans les quatre API, et le client ne renonce plus. Claude Code renonce encore après 10 minutes sans texte : `docs/running.md` dit comment lui laisser plus de temps (en anglais).
- **Les appels d'outils.** Un appel que Qwen4 écrit dans sa réflexion part au lieu de s'afficher ; avec Qwen4, une réponse qui montre seulement la forme d'un appel n'en lance plus un ; une valeur qui contient la balise de fin
  d'un paramètre ne fait plus perdre l'appel ; `tool_choice: required` avec plusieurs outils laisse le modèle écrire leurs noms comme il les a appris ; les outils aux renvois incomplets, aux listes de 2 000 éléments ou aux choix
  fixes sont acceptés. Gemma 4 ne perd plus un appel dont un paramètre contient une liste ou un objet. Un paramètre qui accepte un nombre ou du texte donne un nombre comme un nombre, et garde une date, ou `3.10`,
  telle qu'elle est écrite. Une apostrophe dans une réponse (« s'appelle 'strata' ») n'affiche plus `<|im_end|>`.
- **Codex, Claude Code et les autres clients** : une session de Codex qui n'offre pas d'outils à elle reçoit ceux que déclare son entrée ; une session de Codex reprise, un historique compacté par un autre service et
  `allowed_tools` sont acceptés ; la réflexion part aussi sous la forme des résumés que Codex affiche ; un appel coupé en route est annoncé incomplet, et un appel coupé par la limite de jetons ne sort plus comme du
  texte ; `/v1/chat/completions` compte les jetons de la réflexion. Une recherche d'outils répond avec les outils qu'elle a chargés. Un arrêt envoyé entre deux demandes n'est plus perdu. Une moitié d'emoji seule,
  venue d'un client ou coupée par un titre, est lue comme `�` au lieu d'une demande refusée.
- **Les images et les vidéos** d'un dossier dont le nom a une espace sont lues. Un modèle réglé avec `idle-unload` n'est plus déchargé dès qu'il a fini de se charger. Un modèle construit depuis la page montre
  son avancée et ne laisse pas de fichier inachevé derrière lui.
- **À propos s'ouvre dans une fenêtre** bien dimensionnée, par-dessus la vue en cours. À gauche : qui répond, une recherche dans tous les
  réglages, en français comme en anglais (**Chercher un réglage**, ou la touche `/`), et les rubriques : **Modèles**, **Modèle et moteur**,
  **Réglages du moteur**, **Réponses par défaut**, **Voix**, **Matériel**, **Connecter tes outils**, **Réglages de la page**, **Crédits**.
  À droite, une rubrique à la fois. Au téléphone, d'abord la liste des rubriques, puis la rubrique. Sa croix, Échap ou un clic sur la page
  grisée la ferme ; au téléphone, sa flèche ramène à la liste.
- **Les cartes en haut de la page** : à côté de l'état du modèle, chaque carte où il tourne montre sa VRAM utilisée (une puce, le
  pourcentage et une barre), sa consommation en watts et sa charge, d'après les relevés que la page prend déjà ; le numéro de la carte
  quand le modèle en a plusieurs. Quand l'en-tête a moins de place, les watts et la charge s'effacent d'abord, puis la puce, puis le
  pourcentage, puis la barre ; un téléphone n'en montre aucune. Les onglets montrent leur icône, l'onglet ouvert son nom aussi ;
  À propos, son bouton ⓘ seul. Chaque nom reste dans l'infobulle et pour les lecteurs d'écran.
- **La page en français dit en français les raisons du serveur** qu'un geste fait paraître : un refus dans **Réglages du moteur** ou
  **Réponses par défaut**, le résultat d'une relance, **Charger**, **Utiliser**, **Décharger** ou un téléchargement refusés dans
  **Modèles**, une image ou une installation qui échouent dans Images, l'interrupteur https et les fichiers de la rubrique **Voix**, une
  demande refusée dans la **Discussion** (les lignes du moteur lui-même restent en anglais). Une phrase qui commence par un nom de
  modèle, de fichier ou de dossier garde ses majuscules, en anglais aussi.
- **Le fil suit une compaction.** Pendant que la page écrit le résumé d'une longue conversation (**Compaction de la conversation**), le fil le suit comme
  il suit une réponse : le résumé et le message qui l'attend ne glissent plus sous le bas.
- **La rubrique Réglages du moteur dit le changement en cours** juste après **Appliquer et relancer** : **En attente de la fin de la réponse en cours…**
  seulement pendant qu'une réponse s'écrit, **Relance du moteur…** sinon ; le résultat du changement d'avant ne se remontre plus un instant.
- **Un GGUF Q8_0 de Qwen4-35B-A3B se convertit** (ceux d'Unsloth et de bartowski, demandé par Factual6672, n° 19). Leur 41e bloc est une couche de brouillon, pas une couche du modèle : il est laissé de côté, et le brouillon et la
  vision viennent du paquet officiel. Sur deux V100 en file (`--gpu 0,1 --gpu-mode split`) : 134 jetons/s en conversation, 166 en JSON, KLD 0,0344. Un GGUF sans
  découpage de texte est refusé par une phrase. Voir [From a GGUF](docs/models/qwen4-35b-a3b.md#from-a-gguf) (en anglais).
- **Le brouillon du Qwen4 avec `--kv int8`** fait son attention sur les cœurs tensoriels de la V100 : la contribution n° 15 d'Andrew Leech, ses commits ; les mêmes réponses (`BASALT_DRAFT_V70=0` l'éteint).
  Le brouillon du Qwen4 choisit maintenant son jeton dans un index de toute la tête.
- **Le brouillon DFlash 2 du Qwen4 sur une V100.** Un paquet de Qwen4-35B-A3B prend le brouillon en blocs DFlash 2 de RadixArk (`convert.py --drafter … --into …` :
  [Drafting](docs/models/qwen4-35b-a3b.md#drafting), en anglais). À propos, **Modèles**, propose **Qwen4-35B-A3B, DFlash 2** : le paquet du Qwen4 avec ce brouillon,
  démarré avec lui (`--drafter dflash2`), puisque sur une V100 le MTP reste le brouillon par défaut d'un paquet qui a les deux. Qwen4-35B-A3B reste le conseillé.
  Une V100, en jetons/s, le MTP puis DFlash 2 : 147 et 151 en conversation,
  186 et 298 en JSON, 135 et 128 en prose ; un message de 16 384 jetons lu à 5 086 et 5 023.
  En glouton, les réponses gardent les mêmes mots avec l'un ou l'autre brouillon et sans brouillon (8 réponses comparées).
- **La part du processeur** : les experts en RAM tournent de nouveau sur des noyaux qui prennent huit jetons à la fois (formats GGUF de 2 à 4 bits), et sur l'AVX-VNNI quand le processeur l'a. DeepSeek-V4.1-Flash Coder
  lit un texte de 1 400 à 7 000 jetons 27 à 30 % plus vite.
- **Basalt 0.7.3 en dessous, et 57 de ses commits suivants.** Ce qu'ils apportent avec les dix modèles sur une V100 :
  - avec plusieurs réponses à la fois sur une carte, Qwen4-35B-A3B lit un long message par morceaux de 8 192 jetons, et les autres écrivent entre eux ; il peut partir du point de reprise d'une autre place, même
    pendant qu'elle écrit ;
  - les conversations rangées en RAM y restent, leur mémoire verrouillée pendant qu'elles attendent ; l'étage du disque écrit une conversation pendant que les autres réponses continuent, et la relit un morceau à
    la fois (`--conversation-cache-disk-queue-mib`, `--conversation-cache-disk-min-tokens`) ; `--conversation-cache-eviction value` lâche d'abord la conversation qui épargne le moins de lecture ;
  - dans une demande, `thinking_temperature` règle la température de la réflexion seule, et `/v1/responses` accepte un `tool_choice` de type `allowed_tools` ; `/v1/models` donne la `context_length` de chaque
    modèle et ses niveaux de réflexion ; `--script-filter auto` garde une réponse dans les écritures de son message (pas de chinois ni de cyrillique qui se glisse dans une réponse en anglais) ;
    `--thinking-max-codeblocks N` arrête une réflexion qui réécrit son code encore et encore ;
  - un fichier de réglages accepte les commentaires `//` ; `--health-loading 503` pour un relais placé devant qui prend tout 200 pour « prêt » ; `--reproducible` fait les choix du moteur sur des coûts fixes,
    pour qu'une demande gloutonne rejouée seule redonne le même texte ;
  - l'onglet Experts d'un modèle dont tous les experts tiennent sur sa carte les compte maintenant : il restait à zéro.

  Basalt 0.7 a réécrit des noyaux et des copies que lance une V100 : la tête et le routeur de la famille du Flash-Next, les copies entre deux cartes, le relais des
  lignes du brouillon entre cartes en file, les projections de Hy4-flash. Là où sa version est plus lente sur une V100, la v0.16 garde celle de la V100 ou la refait
  pour elle. Sur deux V100, le Flash-Next écrit 200 jetons/s en JSON (185 avec la v0.14) et n'est pas plus lent en
  conversation ni en prose (102 et 95, où son texte change d'un passage à l'autre), et Hy4-flash 124 en JSON, à peu près comme la v0.14 : voir [What v0.16 changed on a V100](docs/v100.md#what-v016-changed-on-a-v100) (en anglais). Un noyau écrit
  pour une carte plus récente, qu'une V100 ne sait pas faire tourner, s'arrête sur une erreur de la carte s'il est un jour lancé, au lieu de calculer faux.
  L'écriture et la lecture, modèle par modèle, contre la v0.14 : [Le détail des mesures](#le-détail-des-mesures).
- **Les adaptateurs LoRA, sur Gemma 4 26B A4B** (demandés par nebod99, n° 31). Un adaptateur au format GGUF de llama.cpp ou au format PEFT de Hugging Face change les
  réponses de Gemma 4 sans changer son paquet : sur toutes les matrices d'une couche (q, k, v, la sortie de l'attention, gate, up, down), pas sur ses experts routés. Avec les
  options et le champ de requête de llama.cpp, et un nom de modèle à lui :

  ```sh
  bin/basalt serve models/Gemma-4-26B-A4B-it-NVFP4-F8.basalt --alias gemma4 --lora style=lora/style.gguf --lora-init-without-apply --lora-alias gemma4-style=style:1.0
  ```

  `gemma4` répond comme le modèle seul et `gemma4-style` avec l'adaptateur, depuis une seule copie des poids ; les deux sont dans `/v1/models`. Une demande peut aussi donner son
  propre mélange dans le champ `lora` de llama.cpp (`[{"id": 0, "scale": 0.5}]`). Jusqu'à 8 adaptateurs chargés à la fois et 4 mélangés dans une réponse ; des réponses aux
  mélanges différents s'écrivent ensemble, et une réponse sans adaptateur fait tourner les mêmes noyaux que le modèle seul. Chaque mélange garde ses conversations à lui. Les
  routes de vLLM chargent et retirent un adaptateur pendant que le serveur tourne, depuis le seul dossier `lora` à côté du modèle ; le serveur compte la VRAM que les adaptateurs
  demandent et la garde au départ. L'écriture avec un adaptateur à l'échelle 1 : 200 jetons/s en conversation (sans : 220), où l'adaptateur change aussi le texte, que le brouillon devine moins bien ; la lecture d'un message de 16K, 3 866 jetons/s (sans : 3 907) ; à l'échelle 0, la vitesse du modèle seul (220 en conversation). Contre llama.cpp avec le
  même adaptateur, KLD 0,0343 (le modèle seul contre le même llama.cpp : 0,0303).
  La page fait de même sans ligne de commande (À propos, **Réglages du moteur**, **Adaptateurs LoRA**) : **Ajouter un adaptateur** prend un fichier du dossier
  `lora` à côté du modèle, avec son **Échelle**, et la carte règle aussi **Requêtes qui n'en choisissent aucun** et **Autres noms du modèle** ; **Appliquer et
  relancer** les applique, et le serveur les garde pour le modèle. Ce qui est refusé, et pourquoi : [docs/lora.md](docs/lora.md) (en anglais).

  <p align="center"><img src="docs/img/lapilli-lora-fr.png" alt="Le bloc Adaptateurs LoRA des Réglages du moteur, la page en français : l'adaptateur style et son fichier, le bouton « Ajouter un adaptateur » et « Le modèle seul » choisi pour les requêtes qui n'en choisissent aucun, puis « Autres noms du modèle » avec un nom qui répond avec style, et ce qui sert maintenant" width="600"></p>
- **Lapilli 0.16.0** dans À propos et `/metrics`.

### Mettre à jour depuis la v0.14

- **Une réponse à la fois par défaut, sous Linux aussi.** Sous Linux, la v0.14 écrivait autant de réponses à la fois que la carte en tenait ; sous Windows, une seule. Maintenant une seule partout.
  Pour en servir plusieurs : À propos, **Réglages du moteur**, **Demandes servies à la fois** (les nombres mesurés pour chaque modèle, jusqu'à 8), ou lancer avec
  `--max-running N` (dans un fichier de réglages, `"max-running": N` dans l'entrée du modèle) : les fenêtres sont taillées pour N au départ, donc plus coûte plus
  de mémoire.
- **Les paquets de la v0.14 tournent tels quels, et ce fork prend aussi en charge les paquets Basalt 0.7 (`dense_i8`, `head_i8`, `hc_fp8`).** Sur V100, `dense_i8` et `head_i8` sont convertis au chargement en `Q8_0`, `hc_fp8` en copies `hc8` 8 bits, et `dflash2` en `Q8_0` tourne nativement (`Q8Cols`).
- **L'option `--nvfp4-scales` du convertisseur a disparu.** Les experts routés d'un modèle Qwen4 sont maintenant toujours arrondis en NVFP4 par les moindres carrés, comme le fait Basalt
  (le `--nvfp4-scales least-squares` de la v0.14 ; son réglage par défaut était la règle de Model Optimizer). Les paquets d'À propos > Modèles ne changent pas : ses six
  paquets construits ont été reconstruits avec ce convertisseur, et les cinq que construit la v0.14 sortent identiques, octet pour octet.
- **Un fichier de réglages** peut porter des commentaires `//`. Un fichier de l'ancienne forme (un seul modèle, sans liste `"models"`) est toujours refusé au départ, avec la commande qui le
  convertit : `python3 tools/migrations/config_v1_to_v2.py ANCIEN.json -o NOUVEAU.json`.
- **Des options neuves utiles sur une V100** : `--conversation-cache-eviction value`, `--conversation-cache-disk-queue-mib N`, `--conversation-cache-disk-min-tokens N` et
  `--conversation-cache-prefault-mib N` pour les conversations gardées en RAM et sur le disque ; `--script-filter auto` ; `--thinking-max-codeblocks N` ; `--health-loading 503` ;
  `--reproducible` ; `--vision-exe CHEMIN` et `--media-cache` pour les images. Le `--help` de chacune dit ce qu'elle fait.
- **Les conversations rangées en RAM y sont verrouillées** (`--conversation-cache-mib`) : le système reprend d'abord de la mémoire ailleurs, donc la lecture d'un message à froid peut attendre un peu
  plus le disque.
- **`basalt-probe` part à la prochaine version.** Ce qu'il proposait, le moteur le choisit maintenant lui-même (ses fils du processeur, le cache d'experts, la taille des échanges), ou
  `basalt-bench` le mesure.
- Le serveur tourne toujours sur Python 3.10 ou plus récent.

## Nouveautés de la v0.14

- **Vous pouvez parler au modèle et l'entendre répondre**, en français et en anglais, tout sur votre machine : [La
  voix](#la-voix). Elle est éteinte tant que vous ne l'allumez pas, dans À propos. Ce qui écoute et ce qui parle sont des
  programmes à côté du moteur, jamais d'eux-mêmes sur la carte du modèle. Une télé dans la pièce est laissée de côté : elle
  écoute une seule voix, la vôtre une fois enregistrée. [La voix, pas à pas](docs/voice-tutorial.fr.md), en français et
  [en anglais](docs/voice-tutorial.md).
- **https à la même adresse et au même port** (`--https`, ou l'interrupteur d'À propos, **Voix**). Les navigateurs ne donnent le
  micro qu'aux pages en https : un téléphone en a besoin. Le serveur fait son propre certificat, ou prend le vôtre
  (`--https-cert`, `--https-key`) ; `http://` répond toujours comme avant. Voir
  [docs/running.md](docs/running.md#https-on-the-same-address---https) (en anglais).
- **Les routes audio d'OpenAI** quand la voix est allumée, pour tout programme qui parle cette API : `/v1/audio/transcriptions`
  (texte, JSON, SRT ou VTT) et `/v1/audio/speech` (WAV, PCM, et avec ffmpeg MP3, Opus, AAC ou FLAC).
- **Une réponse écrite à côté d'autres est celle qu'elle aurait été seule.** Avec plusieurs créneaux (le défaut sous Linux,
  `--max-running` sous Windows), une réponse dont les voisines avaient fini repassait sur le chemin « seul », plus rapide, mais
  y était relue depuis le début, message compris : le temps d'une lecture entière, et d'autres arrondis que les fenêtres qui
  l'avaient écrite. Sur une V100, sur 80 réponses de Qwen3.6-35B-A3B à température 0 qui finissaient seules, 48 n'étaient pas
  celles des mêmes demandes jouées seules. Elle continue maintenant où elle en était : aucune sur 80, aucune sur 48 tirées
  avec une graine, aucune sur 24 avec le 27B.
- **Les demandes qui attendent gardent leur rang.** Un moteur à un seul créneau (le défaut sous Windows) traite une demande à la
  fois, et celle qui attendait plus de dix secondes repartait en queue : sept demandes passaient dans l'ordre 4 5 6 7 1 2 3.
- **Sous Windows, un refus arrive.** Une mauvaise clé d'API ou une requête trop grosse reçoivent leur réponse avant que la
  requête soit lue en entier, et Windows perdait alors la réponse avec la connexion : le client voyait « connexion
  réinitialisée » 6 à 18 fois sur cent, et 98 fois sur cent pour une requête de 4 Mo. La réponse arrive maintenant à chaque
  fois.
- **Une demande peut porter une `priority`** (le champ de vLLM : la plus petite passe d'abord, 0 par défaut), grâce à la pull
  request n° 17 de b89703001. Derrière trois messages de 33 000 jetons sur le Qwen4, une petite question attendait 30,8 s, et
  9,8 s avec elle. Sans elle : l'ordre d'arrivée, les mêmes réponses et les mêmes vitesses. Voir
  [docs/running.md](docs/running.md#concurrent-requests) (en anglais).
- **Trois réglages de plus dans la page** (À propos, **Réglages du moteur**), chacun pour les modèles qui l'ont : la mémoire du
  contexte d'Inkling 2 en 16 ou 8 bits (en 8 bits, un contexte de 524 288 jetons tient sur une V100 de 32 Go, contre
  262 144 ; messages lus aussi vite, écriture jusqu'à 8 % plus lente, KLD moyenne 0,0034 contre 0,0029) ; le même texte à chaque
  fois pour le Flash-Next, Tinfield-1 et le Qwen4 (`--adapt-fixed`, 2 à 3 % plus lent) ; sous Linux, la table du modèle en
  RAM (`--ple-io ram`), pour un disque lent. Et dans **Modèle et moteur**, un interrupteur pour la recherche quotidienne
  d'une version plus récente.
- **speech.cpp pour la V100** est dans l'archive Windows (`bin\speech.exe`), et l'image Docker le construit dans une étape à
  part (`--build-arg SPEECH_CPP=` s'en passe). Deux choix de ggml l'arrêtent sur une V100 : le serveur corrige le premier en
  le lançant, et le second est une option de compilation, dans [docs/voice.md](docs/voice.md#speechcpp-on-a-v100) (en
  anglais).
- **Le code du moteur est celui de la v0.13, ligne pour ligne** : les changements sont dans le serveur et sa page.
- **Lapilli 0.14.0** dans À propos et `/metrics`.

<p align="center"><img src="docs/img/lapilli-settings-inkling-fr.png" alt="La carte Réglages du moteur d'Inkling 2 Mini, la page en français, avec sa mémoire du contexte en 16 ou 8 bits" width="600"></p>

## Nouveautés de la v0.13

- **Sous Linux, les noyaux V100 lisent les cases de la réserve de KV là où elles sont.** Quand la carte a la gestion de
  mémoire virtuelle du pilote, un modèle qui a une réserve de KV y prend les cases de chaque créneau au fil de sa
  conversation (`--kv-pool`, allumée par défaut). Une V100 l'a sous Linux, pas sous Windows, où la réserve reste éteinte.
  Les noyaux d'attention propres à la V100 de la v0.12 lisaient les cases de la réserve comme si chaque cache était seul :
  sous Linux, le 27B n'écrivait que des « ! » (signalé sur Reddit par nebod99, avec le journal complet du moteur). Les mêmes
  noyaux servent DaisyRose-27B et Qwen3.6-35B-A3B, et ceux de Gemma 4 avaient le même défaut. Les noyaux de la v0.13 lisent
  chaque case là où la réserve la range. Deux nouveaux essais de parité, `gqa_pool_parity` et `gemma4_pool_parity`, rangent
  les cases comme la réserve, sur n'importe quelle carte : ils échouent avec les noyaux de la v0.12 et passent avec ceux de
  la v0.13. Sans la réserve, comme sous Windows, les noyaux sont ceux de la v0.12, octet pour octet (compilés avec CUDA 12.6
  pour sm_70 et comparés) : rien n'y change. Nous n'avons pas de V100 sous Linux : la réserve elle-même n'a pas tourné ici.
- **Compilé avec CUDA 12.9, le moteur tourne sur une V100.** Avec CUDA 12.8 et 12.9, la v0.12 compilait pour Blackwell
  seul les cibles qui portent les instructions FP4 et FP8 de Blackwell, or elles portent aussi des noyaux V100
  (`window_gemm_v70.cu` et les chemins sm_70 de `q8_gemm`, `fp8_gemm`, `moe_fp4` et `fp4_dense`) : une V100 s'arrêtait
  alors sur « no kernel image » (signalé sur Reddit par FortunaVelutLuna, quatre V100 sous Linux avec CUDA 12.9). Elles
  se compilent maintenant pour sm_70 avec toutes les versions, leurs instructions Blackwell derrière des gardes
  `__CUDA_ARCH__` ; avec CUDA 12.6 et 12.7, comme pour l'archive Windows, la compilation ne change pas. Une compilation
  avec CUDA 12.9 a ensuite tourné sur nos deux V100, sous Windows, avec les bibliothèques de la 12.9 sur notre pilote
  prévu pour la 12.6 : les essais sur carte donnent les mêmes résultats qu'une compilation 12.6, les portes de justesse
  de huit modèles donnent les chiffres de la v0.12 (le DeepSeek dans sa dispersion habituelle), et les réponses sont les
  mêmes avec et sans brouillon. CUDA 12.8 n'a pas été essayé ici.
- **Une réponse entre guillemets s'arrête à son guillemet fermant**, un correctif de l'amont (`149d900ed`, de TrigrD3).
  Quand un modèle mettait une réponse de plusieurs lignes entre guillemets droits, le serveur prenait le guillemet fermant
  pour un ouvrant : la marque de fin de tour qui le suit (`<|im_end|>` chez les modèles Qwen) entrait dans la réponse comme
  du texte, et la réponse continuait, parfois jusque dans un nouveau tour de l'utilisateur (signalé sur Reddit par
  nebod99, avec le 27B). Les essais de l'amont pour cette règle passent ici et échouent sur l'ancienne. Seul change
  l'endroit où un tour finit.
- **Sous Linux, la vitesse du disque se voit à la lecture des messages** pour les modèles qui lisent une table dans le
  paquet à chaque jeton (le Qwen4, le Flash-Next, Tinfield-1, le DeepSeek Coder et Hy4-flash) : le moteur la lit directement
  sur le disque, sans passer par le cache des fichiers (`--ple-io direct`, le défaut), là où Windows passe par le cache. Un
  utilisateur lisait un message de 24K avec le Qwen4 à 1 392 jetons/s depuis un disque NVMe et à 2 862 depuis un plus
  rapide, et à 2 666 avec `--ple-io ram`, qui garde toute la table en mémoire dès le départ ([issue
  n° 14](https://github.com/chris83-dev/lapilli-v100/issues/14), en anglais). `basalt-bench` ne le montre pas : il bâtit son
  message de lecture à partir d'un seul texte de remplissage, coupé ou répété à chaque profondeur, dont les quelques paires
  et triplets de jetons distincts restent dans le cache de lignes du moteur (`--ple-row-cache`) ; ses chiffres de lecture
  sont donc la vitesse avec ces lignes sous la main, pas sur un texte neuf. Voir [Prérequis](#prérequis).
- **Inkling 2 lit les messages près de trois fois plus vite avec un cache INT8** (`--kv int8`), grâce à la pull request
  n° 11 d'Andrew Leech : l'attention du message tourne maintenant sur les cœurs tensoriels de la V100, par le noyau que le
  cache fp16 utilisait déjà, chaque tuile INT8 remise en fp16 au passage. Sur une V100, contre la v0.12, en deux séances :
  1 079 → 2 998 jetons/s à 16K et 789 → 2 726 à 32K, aussi vite qu'en fp16 (2 918 et 2 603). L'écriture garde la vitesse de
  la v0.12, avec et sans brouillon. La porte de justesse donne KLD 0,00336, même 1er choix 97,45 %, contre 0,00342 et
  97,60 % pour la v0.12, et les réponses sont les mêmes avec et sans brouillon. Avec un cache INT8, les jetons changent un
  peu par rapport à la v0.12, car les sommes se font dans un autre ordre ; en fp16, les noyaux sont ceux de la v0.12, octet
  pour octet. `BASALT_INK_PROMPT_INT8_V70=0` revient au noyau de la v0.12.
- **Deux correctifs d'Andrew Leech pour des montages qu'on ne peut pas faire tourner ici.** Sous Linux, une mise en veille,
  un réveil ou une fermeture qui laisse incertain le verrou du pilote de la carte arrête maintenant le moteur, au lieu de le
  laisser verrouillé ou de le croire réveillé (pull request n° 6) ; la sauvegarde par le pilote n'existe que sous Linux,
  donc ce chemin ne tourne jamais sur nos cartes. Avec `--gpu-mode peer`, le moteur charge tous ses noyaux au départ :
  chargé à la demande, un noyau pouvait faire s'attendre l'une l'autre les tâches des deux cartes et bloquer un long message
  (pull request n° 8). Tous deux sont vérifiés ici pour ne rien changer d'autre : les essais du serveur donnent les mêmes
  résultats, et la vitesse est la même.
- **Un arrêt ne termine que la requête qu'il nomme**, grâce à la pull request n° 10 d'Andrew Leech. Chaque requête d'un
  créneau porte maintenant un numéro, et un arrêt le nomme : un arrêt arrivé en retard ne peut plus terminer la requête
  qui a pris le créneau ensuite, et un arrêt pour un créneau vide ne retient plus les autres créneaux pendant que l'un
  lit son message. Le serveur envoie ses arrêts dans un ordre qui écartait déjà le premier cas : c'est une garde. Les
  lignes `BGEN` et `BSTOP` du moteur changent avec elle : un programme qui pilote lui-même le moteur doit envoyer le
  numéro, comme le font le serveur et `basalt-bench`. Vérifié sur nos deux V100 : les essais des créneaux et des arrêts
  donnent les mêmes jetons à 2 et 4 créneaux, avec et sans brouillon, les essais du serveur donnent les mêmes résultats,
  et la vitesse est la même.
- **Sur un processeur sans AVX2, l'encodeur d'images ne s'arrête plus à la première image.** Avec `--vision cpu`, les
  images passent par l'encodeur du processeur, dont les produits de matrices sont compilés pour l'AVX2 avec FMA et
  F16C : sur un processeur qui ne les a pas, il s'arrêtait sur une instruction illégale (signalé par Igorxp5, en
  essayant la v0.12 sur un Xeon E5-2660 v2, où l'étage processeur des experts venu de sa pull request tourne avec l'AVX
  seul). Il refuse maintenant de démarrer et dit pourquoi ; `--vision dynamic`, le défaut, ou un numéro de carte lit les
  images sur une carte. Nos processeurs ont l'AVX2 : le refus n'a pas tourné ici.
- **La page** :
  - **Le code en couleurs** : un bloc de code se colore quand le modèle nomme un langage que highlight.js connaît, une fois
    le bloc fermé ; **Copier le code** copie toujours le texte brut. highlight.js 11.11.1 est livré avec la page : rien ne se
    charge depuis internet.
  - **Une annonce quand une nouvelle version de Lapilli sort.** Une minute après son départ, puis une fois par jour, le
    serveur demande à GitHub la dernière version publiée de ce projet : une petite requête, sans compte, sans jeton, avec
    un nom de client générique, rien sur votre machine. La page montre alors une annonce avec un bouton vers les notes de
    version ; fermée, elle ne revient que pour une version plus récente encore. À propos, **Mises à jour**, dit ce que le serveur a
    trouvé. Rien ne se télécharge ni ne s'installe : la mise à jour reste votre geste. `--no-update-check`, ou
    `"update-check": false` dans la section `server` du fichier de config, l'éteint.
  - **Réponses par défaut** (À propos) : l'échantillonnage (température, top-p, top-k, min-p, pénalités de présence, de fréquence
    et de répétition) et la réflexion (effort et budget) des requêtes qui n'en donnent pas, pour toutes les applis qui
    utilisent le serveur, gardés pour chaque modèle et appliqués sans redémarrage. Chaque valeur dit d'où elle vient : le
    fichier du modèle, cette carte, ou la ligne de commande ou le fichier de config du serveur, qui l'emportent toujours. La
    valeur d'une requête l'emporte aussi.
  - **Les brouillons allumés ou éteints** (À propos, **Réglages du moteur**, **Brouillons**) : éteints, le modèle écrit un jeton à la
    fois, les mêmes réponses, plus lentement.
  - **Ce avec quoi le moteur tourne** (À propos, **Réglages du moteur**) : chaque réglage du moteur
    en marche, sa valeur et d'où il vient (le fichier de config, la ligne de commande, la page, le défaut, le choix des
    cartes par le moteur ou le serveur lui-même).
- **Les mêmes réponses et la même vitesse que la v0.12 sous Windows**, Inkling 2 avec un cache INT8 mis à part (ci-dessus) :
  le moteur ne change que par les noyaux d'attention ci-dessus, au départ du mode peer, par le numéro des requêtes des
  créneaux et par la vérification de l'encodeur d'images du processeur. Les portes de justesse des dix modèles (le Qwen4
  avec ses deux paquets) redonnent les chiffres de la v0.12 jusqu'à la dernière décimale, le DeepSeek Coder dans sa
  dispersion connue. Six modèles redonnent, octet pour octet, les réponses de la v0.12 aux huit consignes du banc, avec et
  sans brouillon : le 27B, DaisyRose-27B, Qwen3.6-35B-A3B, Gemma 4, Inkling 2 Mini et le Qwen4 avec ses deux paquets
  (112 réponses). Les vitesses d'écriture du 27B, de Qwen3.6-35B-A3B (avec et sans son brouillon),
  d'Inkling 2 Mini et de Gemma 4, et la lecture des messages de Gemma 4, ont été mesurées contre la v0.12 le même jour, en
  deux séances, l'ordre inversé pour la deuxième : aucune n'est plus lente de plus de 0,7 % dans l'une ou l'autre séance,
  quand la v0.12 elle-même bouge jusqu'à 1,4 % d'une séance à l'autre. Qwen3.6-35B-A3B sans son brouillon, le seul plus
  lent dans les deux séances (de 0,4 à 0,6 %), a été mesuré dans quatre séances de plus : sur six chargements de chaque
  moteur, leurs moyennes diffèrent de 0,06 % au plus, et chaque moteur bouge jusqu'à 2 % d'un chargement à l'autre.
- **Merci à Andrew Leech et à nebod99.** Andrew Leech, notre testeur le plus acharné, a envoyé quatre des changements de
  cette version (pull requests n° 6, 8, 10 et 11) et fait plus que quiconque pour améliorer le moteur ; les rapports de
  nebod99 sous Linux ont mené à deux de ses correctifs (les cases de la réserve de KV et une réponse entre guillemets).
- **Lapilli 0.13.0** dans À propos et `/metrics`.

## Nouveautés de la v0.12

- **Qwen4-35B-A3B sur une V100**, le dixième modèle : 142 jetons/s en conversation avec son brouillon MTP, 180 en sortie
  structurée, 3 201 en lecture à 16K. Deux paquets au choix ([plus bas](#qwen4-35b-a3b-sur-une-seule-v100)) : l'officiel, et
  sa version GPTQ, plus proche du modèle complet (KLD 0,0703 contre 0,0894 sur 417 conversations) à la même vitesse, que
  À propos, **Modèles**, fabrique à partir du premier et de 18 Go du nouveau paquet de Basalt.
- **Basalt jusqu'à `84cc024c`** (le 5 décembre 2026) : les 701 commits de l'amont après la base de la v0.11, dont les noyaux
  de la famille du Qwen4, son encodeur d'images et ses brouillons, chaque conflit lu et noté. Ce que l'amont ne fait tourner
  que sur Blackwell reste dans les sources et n'est pas pris sur une V100.
- **Chaque modèle à la vitesse de la v0.11 ou plus vite** : les neuf modèles de la v0.11 ont été mesurés contre elle les
  mêmes nuits, en alternance, en deux séances ([les tableaux](https://github.com/chris83-dev/lapilli-v100/blob/v0.12.0-v100.1/docs/benchmarks.md#against-v011), en anglais). Sur deux
  cartes, où une seule consigne peut donner à chaque version un autre texte (les experts bougent pendant l'écriture), sur de
  nombreuses consignes : Tinfield-1 +2,2 % et le Flash-Next +1,3 % (24 réponses, six tours), Hy4-flash +3,4 % (douze
  consignes, deux séances), le DeepSeek Coder -0,3 % (douze consignes, six tours : dans le bruit). En route, un changement
  de l'amont faisait lire les longs messages de Hy4-flash 19 à 31 % moins vite sur une V100 (de petites listes de lancement
  attendaient derrière les copies d'experts) : un noyau les lit de nouveau dans la mémoire de l'hôte projetée sur la carte,
  comme en v0.11. Ce que le code plus récent de Basalt coûtait d'autre sur une V100, et comment il a été rendu sans changer
  un bit des réponses : [What v0.12 changed on a V100](docs/v100.md#what-v012-changed-on-a-v100) (en anglais).
- **Les réponses ne changent pas** : sur les huit consignes du banc, le texte avec brouillon est le texte sans brouillon,
  lettre pour lettre, pour les six modèles d'une carte (Inkling avec chacun de ses deux brouillons, le Qwen4 avec chaque
  paquet), et le 27B et le Qwen4 répondent pareil en lot et seuls ; contre le BF16, les cinq modèles d'une carte qu'avait la
  v0.11 redonnent ses chiffres jusqu'à la dernière décimale ; sur deux cartes, la v0.12 calcule le Flash-Next, Tinfield-1 et
  Hy4-flash un peu autrement, et leurs portes restent à moins de deux écarts-types de celles de la v0.11, repassées la même
  nuit ([les tableaux](docs/benchmarks.md#the-answers-dont-change), en anglais).
- **`--adapt-fixed`, une nouvelle option du serveur, éteinte par défaut.** À deux cartes, l'étage adaptatif déplace des
  experts entre les cartes et la mémoire pendant que le modèle écrit. La v0.11 appliquait chaque déplacement à un point
  fixe ; Basalt l'applique désormais dès que sa copie est finie. C'est plus rapide, mais une réponse gloutonne peut alors
  varier un peu d'un passage à l'autre (un expert calculé par le processeur ou par une carte n'arrondit pas pareil), sans
  perte de justesse, comme le DeepSeek Coder l'a toujours fait. `--adapt-fixed` rend les points fixes de la v0.11 : le même
  texte à chaque passage (Tinfield-1 et le Flash-Next : 24 réponses sur 24 sur 6 passages ; 1 sur 24 sans elle), pour 2,0 %
  à 3,4 % de vitesse d'écriture (Tinfield-1 -2,0 %, encore +0,2 % contre la v0.11 ; le Flash-Next -3,4 %, soit 2,2 % sous la
  v0.11). À allumer pour comparer des passages ou pour tester ; à laisser éteinte pour la vitesse.
- **Un correctif de l'amont** (`a8c99e072`, de Jesús Gulfo) : à deux cartes, une longue séance pouvait s'arrêter sur « an
  evicted expert has no RAM place ». Vérifié sur nos deux V100 : avec lui, 0 arrêt sur 24 passages (Tinfield-1 et le
  Flash-Next, avec et sans `--adapt-fixed`) ; sans lui, le Flash-Next s'est arrêté à 6 passages sur 6 avec `--adapt-fixed`
  (après 18 réponses), et à 1 sur 6 sans. Il ne coûte aucune vitesse.
- **Le brouillon d'Inkling 2 comme en v0.11** : la nouvelle règle de l'amont donne à une fenêtre de brouillon pas encore
  chronométrée un prix qui dépend de la part d'experts hors des cartes. Sur une V100, Inkling 2 perdait environ 1 % en
  prose ; il demande de nouveau le prix de la v0.11 (la forme « débordée sur le processeur » de Basalt). Les mêmes réponses,
  au bit près.
- **Hy4-flash garde 141 experts par couche sur sa première carte**, comme en v0.11 : sa réserve dans le catalogue passe de
  700 à 856 Mio. L'amont occupe désormais 0,15 Gio de moins ailleurs, ce qui laissait la place d'un 142e expert : environ
  1 % plus vite en écriture, mais 12 à 18 ms de plus à recopier par long message. La v0.12 garde les 141 de la v0.11.
- **Corrections** : la réponse d'une requête pouvait dépendre de la requête d'avant (corrigé ici et signalé à l'amont, qui
  l'a corrigé le jour même) ; une 2e fuite du même genre à deux cartes ; les points de reprise à deux cartes ; Inkling 2 en
  `--gpu-mode peer` rangeait les experts de la seconde carte au mauvais pas au-delà de 64 jetons de message (le correctif
  d'Andrew Leech, de la pull request n° 4 ; une V100 sous Windows ne pouvait pas prendre ce chemin, et le correctif est
  vérifié au bit près).
- **De la communauté** : un rapport sur quatre V100 de 16 Go reliées par NVLink (pull request n° 5, [plus
  bas](#essayé-par-la-communauté)) et une note dans l'outil qui compare les réponses en lot (pull request n° 9), leurs
  auteurs cités.
- **Lapilli 0.12.0** dans À propos et `/metrics`.

Les versions précédentes, [v0.11.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.11.0-v100.1),
[v0.9.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.9.0-v100.1),
[v0.8.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.8.0-v100.1),
[v0.7.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.7.0-v100.1),
[v0.6.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.6.0-v100.1),
[v0.5.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.5.0-v100.1) et
[v0.4.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.4.0-v100.1), restent disponibles.

## Nouveautés de la v0.11

- **Qwen3.6-35B-A3B sur une V100**, le neuvième modèle : 278 jetons/s en conversation, 496 en sortie structurée, 5 373 en
  lecture à 16K, avec la justesse de Blackwell (KLD 0,01220 contre 0,0119, même 1er choix 96,77 % contre 96,82 %). Sur la
  même carte à 250 W, il écrit 1,8 fois plus vite que llama.cpp avec sa tête MTP (moyenne géométrique de huit consignes) et
  lit un message de 16K 3,3 fois plus vite ; à 200 W, il est devant les chiffres publiés par NInfer pour une V100 sur chaque
  consigne et chaque longueur qu'ils donnent. Chaque chiffre, chaque condition : [Benchmarks](docs/benchmarks.md) (en
  anglais).
- **Gemma 4 26B A4B, deux à trois fois plus rapide** : 221 jetons/s en conversation (v0.10 : 107), 350 en sortie structurée
  (109), 173 en prose (96), et ses messages lus cinq fois plus vite (3 855 jetons/s à 16K, 700 en v0.10). Il tournait sur
  des noyaux qu'une V100 devait émuler ; il a les siens.
- **Le 27B écrit 16 % plus vite** sur trente-deux consignes ([les bancs de la
  v0.11](https://github.com/chris83-dev/lapilli-v100/blob/v0.11.0-v100.1/docs/benchmarks.md#against-v010)) : il a deux
  brouillons, son brouillon par blocs et la couche MTP du modèle, meilleure en prose et dans les langues que le premier
  connaît peu ; le moteur prend celui qui garde le plus de jetons sur le texte en cours.
- **Le tour suivant d'une conversation ne lit que ce qui est nouveau, sur tous les modèles** : Qwen3.6-35B-A3B et Gemma 4
  écrivent autrement, dans l'historique, le début d'une réponse finie ; le point de reprise du tour d'avant n'était donc
  plus le début du message suivant, et toute la conversation était relue à chaque tour. Le point de reprise se pose
  maintenant avant ces jetons : un tour court après 16 700 jetons prend 61 ms sur l'A3B au lieu de 2,9 s, après
  133 000 jetons, 97 ms au lieu de 57,5 s ; sur Gemma 4, après 16 700 jetons, 112 ms au lieu de 23,9 s en v0.10.
- **Inkling 2 Mini avec le brouillon DFlash 2** : celui d'incoai, ajouté au paquet officiel en quelques secondes (À propos,
  **Modèles**, *Inkling 2 Mini, DFlash 2*), 149 jetons/s en conversation, 259 en sortie structurée, 139 en prose. Plusieurs
  demandes à la fois (`--parallel 2`) marchent avec lui comme avec DSpark : les versions d'avant échouaient.
- **Les messages sont lus plus vite** : 1 201 jetons/s à 16K pour le 27B (996), 1 207 pour DaisyRose-27B (834), 2 892 pour
  Inkling 2 Mini (1 566), et un tour court sur un long contexte répond plus tôt : 70 jetons neufs après 133 000 sur le 27B,
  251 ms au lieu de 672 ms.
- **Le brouillon du Flash-Next peut proposer tous les jetons** : il choisissait dans une liste où manque un dixième des
  jetons d'un texte français ; il choisit maintenant dans un index de tout le vocabulaire (français +7,9 %, code +4,7 %).
- **Les réponses ne changent pas** : sur les huit consignes du banc, le texte avec brouillon est le texte sans brouillon,
  lettre pour lettre, pour les cinq modèles d'une carte (Inkling avec ses deux brouillons) ; la justesse contre le BF16 est
  celle de la v0.10, au bruit de chaque porte près ([les tableaux](docs/benchmarks.md#the-answers-dont-change)).
- **Comment ça marche**, ce que chaque partie a apporté et ce qui n'a pas aidé : [How Lapilli runs on a V100](docs/v100.md)
  (en anglais).
- **Lapilli 0.11.0** dans À propos et `/metrics`.

## Nouveautés de la v0.10

La v0.10 n'a pas eu de release à elle : ces changements arrivent avec la v0.11.

- **Basalt du 30 novembre** (`main` à `c4556f21`) : les 409 commits de l'amont depuis la base de la v0.9, dont des
  corrections pour les modèles partagés entre deux cartes (Hy4-flash et le Flash-Next : bornes, fuites, courses), le
  pré-découpage de Hy4-flash et la grammaire de ses appels d'outils ; dans le serveur, une réflexion qui atteint son budget se
  conclut, un appel d'outil écrit dans la réflexion y met fin, et des commandes de veille et de réveil ; et le brouillon par
  recopie pour le DeepSeek Coder, qui reprend des passages déjà présents dans la conversation (`--suffix-draft`).
- **Lapilli est pour les cartes V100 seulement** : la compilation vise la compute capability 7.0 et refuse toute autre en
  renvoyant vers Basalt, qui tourne sur Blackwell ; le serveur vérifie la carte avant de lancer le serveur d'images.
- **Les mêmes vitesses** : contre la v0.9 sur la même machine, en passages alternés (neuf de chaque côté quand c'était serré),
  le 27B, DaisyRose-27B, Gemma 4, Inkling 2 Mini, le Flash-Next, Tinfield-1 et le DeepSeek Coder écrivent et lisent aussi vite
  (à 1 % près, ou plus vite), et Hy4-flash écrit ses longues réponses 4 % plus vite. Deux nouveaux défauts de Basalt coûtent
  sur la V100 et restent éteints :
  - Basalt lit un long message par morceaux de 65 536 jetons au plus : pour le Flash-Next et Tinfield-1, le plus grand
    morceau garde environ 7 Go de mémoire verrouillée en plus, pour une lecture plus rapide de 1,4 % seulement au-delà de
    32 768 jetons. Lapilli garde 32 768 ; `--prefill auto:65536` demande le plus grand morceau.
  - Hy4-flash garde le brouillon de la v0.9 : sans le brouillon par recopie de Basalt, il écrit le code 2,9 % et les longues
    réponses 3,9 % plus vite ; `--suffix-draft 3` l'allume. Le DeepSeek Coder le garde : il ne le ralentit pas.
- **Les mêmes réponses** : la porte de justesse de Basalt (100 morceaux contre la référence BF16) redonne les chiffres de la
  v0.9 au dernier chiffre près pour le 27B, DaisyRose-27B, Gemma 4, Inkling 2 Mini, le Flash-Next et Tinfield-1 ; Hy4-flash
  une KLD moyenne de 0,20753 au lieu de 0,21130 (même 1er choix 86,01 % au lieu de 86,40 %) ; le DeepSeek Coder reste dans
  son écart d'un passage à l'autre.
- **Les caches que la V100 n'a pas reçus sont refusés** au démarrage : le nouveau `--kv k8v5` de Basalt (le 27B et
  DaisyRose-27B, le Flash-Next et Tinfield-1) et le nouveau `--kv nvfp4` du Flash-Next. Ni la page ni le serveur ne les
  proposent.

## Nouveautés de la v0.9

- **Vos conversations et vos images sur tous vos appareils.** À propos, **Réglages de la page**, **Garder les conversations et les images sur
  le serveur** : éteint par défaut (chaque navigateur garde les siennes, comme avant) ; allumé, le serveur garde les
  conversations de la page et la galerie de l'onglet Images, et le PC, le téléphone, tout appareil qui ouvre la page voit les
  mêmes en une seconde : il peut continuer n'importe quelle conversation, ouvrir, enregistrer ou supprimer n'importe quelle
  image ou vidéo (le serveur garde chacune de celles faites depuis la page dès la fin de son travail, avec une vignette qu'il
  fait). Celles de chaque navigateur rejoignent le serveur quand on l'allume ; éteint, chaque navigateur retrouve les siennes
  et le serveur garde ses fichiers
  ([docs/running.md](docs/running.md#the-pages-conversations-and-images-in-each-browser-or-kept-by-the-server)).
- **Une conversation reprise redevient rapide par défaut** : un tour repris de son cache ne lit que ses nouveaux jetons, 1,2 à
  1,4 s plus vite qu'en v0.8 après environ 9 000 jetons (Gemma 4 1,9 s au lieu de 3,2, le 27B 1,6 s au lieu de 2,7,
  DaisyRose-27B 1,6 s au lieu de 2,8) ; sa réponse peut alors différer dans les derniers bits de la même conversation lue depuis
  le début. La reprise au bit près de la v0.8 devient une option, `--exact-resume`, maintenant aussi pour Inkling 2 Mini (voir
  [Le détail des mesures](#le-détail-des-mesures)).
- **Retirer un modèle depuis la page** : À propos, **Modèles**, **Supprimer** efface un paquet du dossier des modèles après avoir
  demandé, une fois que le serveur l'a lâché
  ([docs/configuration/models.md](docs/configuration/models.md#downloading-models-from-the-page)).
- **Les mêmes vitesses** : contre la v0.8 le même jour, en passages alternés, Gemma 4, le 27B, DaisyRose-27B, Hy4-flash et le
  DeepSeek Coder écrivent leur premier tour aussi vite, Inkling 2 Mini 3,5 % plus vite (la copie du point de reprise d'un tour
  vers la RAM attend maintenant la fin de la réponse), et tous lisent un message complet aussi vite ; le Flash-Next et
  Tinfield-1 gardent le chemin de la v0.8.
- **À propos ne dit que ce que le serveur a dit** : la lecture des images affichait « non » une seconde au démarrage de la page ;
  elle affiche « lecture… » jusqu'à la réponse du serveur.
- **Lapilli 0.9.0** dans À propos et `/metrics`.

## Nouveautés de la v0.8

- **Gemma 4 26B A4B sur une V100**, le huitième modèle : le mélange d'experts de Google avec entrée d'images, tout son contexte
  de 262 144 jetons sur une carte de 32 Go. **106** jetons/s avec son brouillon sur une conversation, 109 sur une sortie
  structurée ; 699 jetons/s en lecture à 16K. Ses matrices FP8 tournent en blocs Q8_0 (une V100 n'a pas le FP8), son attention
  à fenêtre et son prompt par des chemins pour Volta. Voir [Gemma 4 26B A4B](#gemma-4-26b-a4b-sur-une-seule-v100).
- **Une conversation reprise de son cache donne la même réponse que lue depuis le début**, au bit près, pour Gemma 4, le 27B
  et DaisyRose-27B : le serveur garde le point de reprise de chaque tour là où une lecture depuis le début coupe un morceau ;
  un tour relit donc jusqu'à un morceau (2 048 ou 4 096 jetons ; environ 1,2 s de plus dans le cas mesuré). Les cinq autres
  peuvent encore continuer autrement : voir [Le détail des mesures](#le-détail-des-mesures).
- **Télécharger les modèles depuis la page.** À propos, **Modèles**, liste les huit paquets mesurés par ce fork. **Télécharger** en
  récupère un, le construit quand il se fait ici (DaisyRose-27B, Tinfield-1, le DeepSeek Coder), le vérifie octet pour octet
  contre le paquet mesuré, et l'ajoute à la liste sans redémarrer ; chaque étape dit sa vitesse et le temps restant. Voir
  [Télécharger les modèles depuis la page](docs/configuration/models.md#downloading-models-from-the-page).
- **L'adresse de l'API des images** dans À propos, à côté de celle de la conversation.
- **Les processeurs sans AVX2** : l'étage processeur des experts tourne sur un processeur qui n'a que l'AVX, grâce à la
  demande de fusion d'Igorxp5. Pas essayé ici (cette machine a l'AVX2) ; ses essais vérifient chaque point d'entrée sur un tel
  processeur.
- **Basalt 0.6.0 et la suite** (`main` à `148bc449`, 437 commits de l'amont depuis la base de la v0.7) : le fork suit de nouveau
  l'amont, chaque chemin Volta gardé, avec les choix de la v0.7 sur deux V100 (plus besoin de `--gpu-mode` ; le prompt du
  Flash-Next partage ses experts avec la deuxième carte comme en v0.7).
- **Inkling 2 Mini** refuse `--kv nvfp4` au démarrage sur une V100 : ses fenêtres de deux lignes ou plus y sortaient non finies.
- **Les mêmes résultats** : le 27B, DaisyRose-27B, le Flash-Next et Tinfield-1 donnent les chiffres de justesse de la v0.6
  au dernier chiffre ; Inkling 2 Mini, Hy4-flash et le DeepSeek Coder bougent de quelques millièmes avec les changements de
  l'amont. Contre la v0.7 le même jour, trois passages chacun, les vitesses sont les mêmes à ±2 % ; Inkling 2 Mini écrit 1 à
  2 % moins vite.
- **Les essais de parité qu'une V100 ne peut pas faire le disent** : dix essais GPU de l'amont y sont sautés avec leur raison au
  lieu d'échouer, et un nouvel essai vérifie les produits de fenêtre de Gemma 4 sur une V100 (voir
  [Le détail des mesures](#le-détail-des-mesures)).
- **Lapilli 0.8.0** dans À propos et `/metrics`.

## Nouveautés de la v0.7

<p align="center"><img src="docs/img/lapilli-models.png" alt="La carte Modèles d'À propos : les sept paquets recommandés sur un même serveur, le Flash-Next chargé, « Utiliser » à côté de chacun des autres" width="600"></p>

- **Changer de modèle depuis la page.** Un serveur lancé avec un fichier de configuration qui liste plusieurs paquets
  ([docs/configuration/models.md](docs/configuration/models.md#on-two-v100s)) les montre dans À propos, dans la nouvelle carte
  **Modèles**, une ligne chacun : son état, son contexte et ce qu'il lit. **Utiliser** passe à un modèle : le serveur décharge celui
  qui tourne, puis charge l'autre, et les demandes attendent pendant ce temps. **Décharger** libère la mémoire du modèle sur les
  cartes ; **Charger** le recharge. Charger et Décharger sont une idée du fork d'Igorxp5, adaptée ici.
- **La page en anglais ou en français.** En anglais par défaut ; **Français**, dans About, **Page settings**, la passe en
  français, et le navigateur garde le choix. Environ 900 textes dans les deux langues ; ce qu'écrit le modèle n'est pas traduit.
- **Une longue conversation garde son texte.** Le réglage **Place gardée pour la prochaine réponse** de la page vaut maintenant
  **Réponse la plus longue, texte seul** par défaut : la réflexion s'adapte à la place qui reste, et la conversation n'est résumée
  que quand son texte ne tient plus.
- **Une image de conteneur pour la V100**, de wzcl1 : le `Dockerfile` compile sur CUDA 12.6.3 pour sm_70 (CUDA 13 ne compile
  plus pour Volta).
- **Le même moteur que la v0.6** : les programmes de l'archive sont ceux de la v0.6.0-v100.1, ses chiffres de justesse et de
  vitesse restent valables. À propos et `/metrics` donnent Lapilli 0.7.0.

## Nouveautés de la v0.6

- **Deux nouvelles familles de modèles sur Volta.** **Hy4-flash** sur deux V100 : son attention de lecture (MLA) sur les cœurs
  tensoriels, les lignes d'experts de la seconde carte additionnées en FP16 avant de passer le bus, la lecture à l'avance des
  experts dans le cache L2 coupée sur une carte au petit L2. **Inkling 2 Mini** sur une seule V100 : son brouillon DSpark sur
  V100, son attention de lecture sur les cœurs tensoriels, la même justesse que Basalt sur une RTX 5090.
- **Des modèles réentraînés, convertis en quelques minutes** par le convertisseur de Basalt : DaisyRose-27B depuis son
  checkpoint NVFP4, Tinfield-1 depuis son GGUF avec le brouillon et les images du paquet du Flash-Next.
- **Le 27B lit les longs messages plus vite** : +43 % à 16K, par des produits FP16 sur les cœurs tensoriels (une idée
  de [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast), Apache 2.0). Au bout de son contexte, il arrête
  maintenant d'écrire au lieu d'échouer.
- **Images et vidéo** : l'onglet Images, avec `sd-server` comme second moteur sur les mêmes cartes, et ses modèles installés
  depuis l'onglet en un clic (voir [Images et vidéo](#images-et-vidéo)).
- **Les réglages du moteur dans la page** (À propos) : la longueur du contexte et la lecture des images, gardées pour chaque
  fichier de modèle et appliquées en relançant le moteur.
- **Une longue conversation continue** : près du bout du contexte, la page laisse de côté la réflexion des tours passés, ou
  remplace les plus anciens tours par un résumé ; une réponse coupée par le contexte continue dans sa bulle (**Reprendre**),
  comme dans la page de llama.cpp. Le serveur continue une conversation qui finit par un message de l'assistant
  (`--prefill-assistant`, allumé par défaut).
- **« Cette page a été mise à jour »** : la page prévient quand les fichiers du serveur sont plus récents que ceux qu'elle fait
  tourner.
- **Basalt 0.5.6** : le fork suit de nouveau `main` (515 commits de Basalt depuis la base de la v0.5), avec tous les chemins
  Volta gardés.
- **De la communauté** : les deux correctifs de koldfrontier, un essai de vision qui compile avec CUDA 12.8 et gcc 14.3,
  et le passage à blanc du convertisseur qui ne s'arrête plus à la section `hc8`.
- **Le numéro de Lapilli** : l'onglet À propos et `/metrics` donnent celui de Lapilli (0.6.0) à côté de celui de Basalt (0.5.6).

## Essayé par la communauté

Des utilisateurs ont essayé Lapilli sur leurs propres machines et ont tout partagé. Leurs chiffres, tels qu'ils les ont
donnés :

| | Machine | Ce qu'ils ont fait tourner | Leurs résultats |
|---|---|---|---|
| **[nebod99](docs/community/one-v100-pcie-linux.md)** | 1 × V100 PCIe 32 Go, Linux (CUDA 12.6.3 sous Docker), i9-10940X, 96 Go | v0.4, Qwen3.8-Flash-Next `IQ3_S`, un message de 7 242 jetons, réflexion allumée | **100,9 jetons/s** à 128K de contexte (Strata : 55,6), premier jeton en **8,7 s** (22,6) ; sur plus de 2 500 questions, la même justesse que Strata |
| **[ildargiv](docs/community/v100-16gb-linux.md)** | 1 × V100-SXM2 **16 Go**, Ubuntu 22.04, Ryzen 5 5600G, 96 Go | v0.4, Qwen3.8-Flash-Next `IQ3_XXS`, la première carte de 16 Go | **67,8 / 76,0 / 70,4 jetons/s** en écriture après des messages de 1K / 8K / 32K ; lecture 497 / 1 033 / 1 174 jetons/s ; un réglage stable pour 16 Go |
| **[Csavoldi](docs/community/inkling2-mini.md)** | 2 × V100 PCIe 32 Go, une en service | **Inkling 2 Mini** porté sur Lapilli : Basalt v0.5.5 fusionné avec les chemins Volta | **69 jetons/s** en écriture (60,5 à 42K, 44,4 à 165K) ; lecture 850 jetons/s ; contexte de 512K ; 5 sur 5 au premier choix contre llama.cpp |
| **[koldfrontier](docs/community/two-v100-pcie-linux.md)** | 2 × V100 32 Go, les deux en service, Ubuntu 26.04, 2 × Xeon Gold 6138, 192 Go | v0.4 et v0.5, des versions réentraînées du Qwen3.8-Flash-Next en Q5_K, deux créneaux de 262K | v0.4 : deux demandes à la fois à **69,8 jetons/s chacune** (Strata : 52,0), plus long arrêt à côté d'un message de 109K **0,19 s** (7,0) ; une seule demande 76 (Strata : 86) ; la v0.5 à la même vitesse que la v0.4 ; accès pair à pair exact à l'octet sur cette carte mère |
| **[nkhaooat](docs/community/three-engines-two-v100-pcie.md)** | 2 × V100 PCIe 32 Go (Gen3 x8, pair à pair allumé), Ryzen 9 7945HX3D, 96 Go, Linux | v0.5, Qwen3.8-Flash-Next `UD-Q4_K_XL`, contexte de 262K, deux créneaux, contre Strata et sFNX sur 966 essais notés | la même justesse que les deux autres (860 réussis ; Strata 864, sFNX 858) ; **146,2 jetons/s** sur des retouches et **117,6** sur du code (sFNX 107,7 / 101,3, Strata 59,5 / 77,1) ; lecture 1 453 jetons/s à 35,8K (sFNX 2 060) |
| **[igorxp5](docs/community/one-v100-avx-only-v0.12.md)** | 1 × V100 PCIe 32 Go, 2 × Xeon E5-2660 v2 (**sans AVX2**, sans FMA), 112 Go sur 2 nœuds NUMA (48 + 64 Go, 3 canaux sur 4 sur l'un), Linux | v0.12, les noyaux d'experts AVX1 du processeur dans le moteur, Qwen3.8-Flash-Next `UD-IQ3_XXS`, contexte int8, 66K de contexte | l'étage des experts sur le processeur tourne sur un processeur sans AVX2, désormais dans le moteur : **132,6 jetons/s** en écriture (conv 90,8 / struct 158,7 / prose 81,4), lecture 1 050 / 1 081 jetons/s à 16K / 64K, une carte à 250 W (v0.7 : 135,7) |
| **[themactep](docs/community/v100-16gb-avx-only-v0.11.md)** | 4 × V100-SXM2 **16 Go** (paires NVLink), Xeon E5-2697 v2 (sans AVX2), 121 Gio, Linux | la v0.11 avec la disposition 16 Go de leur fork, Qwen3.8-Flash-Next `UD-IQ3_XXS`, sur une à quatre cartes | le pair à pair exact à l'octet sur chaque paire par NVLink ; écriture **39,0 jetons/s** sur deux cartes et **57,2** sur trois (20,4 sur une) ; lecture 833 et 882 jetons/s à 8K |
| **[rolsch](docs/community/one-v100-qwen4-debian.md)** | 1 × V100 PCIe 32 Go à 250 W, Debian 13 (CUDA 12.9), 2 × Xeon E5-2673 v4, 512 Go | v0.14 (`5e0c7193e`), **Qwen4-35B-A3B** NVFP4-GPTQ, tous les experts sur la carte, le serveur d'images à côté | **de 110,5 à 175,5 jetons/s** en écriture, sur huit sortes de demandes (JSON structuré 175,5, code 140,7, conversation 127,8, prose 118,4, récit 110,5) ; lecture **2 725 / 2 975 / 2 950 / 2 795 jetons/s** à 4K / 16K / 32K / 64K |

Merci à nebod99, ildargiv, Csavoldi, koldfrontier, nkhaooat, igorxp5, themactep et rolsch. Lapilli n'avait jamais tourné
que sur une seule machine ; vous l'avez emmené sous Linux, sur une seule carte, sur une V100 de 16 Go, vers un nouveau
modèle, sur des paires PCIe avec le pair à pair allumé, sur un processeur sans AVX2 et sur quatre cartes reliées par NVLink,
en le mesurant avec soin contre d'autres moteurs et en écrivant ce qu'il faut pour refaire la même chose. Chaque
propriétaire de V100 profite de votre travail.

## Démarrage rapide (Windows)

1. Télécharger `lapilli-v100-v0.17.0-v100.1-windows-x64.zip` depuis les
[versions](https://github.com/chris83-dev/lapilli-v100/releases) et le décompresser. Il contient `bin\` (`basalt`,
`basalt-bench`, `basalt-device`, `basalt-vision`, `sd-server` et `sd-cli` pour l'onglet Images, `speech` pour la voix), le
serveur, la page, `data\`, `docs\`, `pyproject.toml` et `uv.lock`, et les licences, compilés pour les sept familles de modèles ; comme les archives de
Basalt, ni bibliothèques CUDA ni environnement Python. 2. Installer un pilote NVIDIA qui prend en charge CUDA 12.6 (essayé :
561.17), cuBLAS 12 dans le `PATH` (`cublas64_12.dll`, `cublasLt64_12.dll` : le CUDA Toolkit 12.6 à 12.9 l'installe ; la
bibliothèque d'exécution de CUDA est dans les programmes) et le Microsoft Visual C++ 2015-2022 Redistributable (x64) pour l'onglet Images et la voix. 3. Créer
l'environnement Python à la racine de l'archive avec [uv](https://docs.astral.sh/uv/getting-started/installation/) : `uv sync`
(il installe un Python 3.12 à 3.14 quand la machine n'en a pas), puis `bin\basalt doctor` vérifie le pilote, les cartes, cuBLAS et
les paquets Python. 4. Télécharger un paquet et lancer le serveur avec sa commande (voir [Modèles
recommandés](#modèles-recommandés)), puis ouvrir `http://127.0.0.1:8080/`. L'onglet Images est là dès le départ :
installez-y un modèle. La voix s'allume dans À propos ([pas à pas](docs/voice-tutorial.fr.md)).

## Prérequis

- Une ou plusieurs cartes NVIDIA V100 : une carte de 32 Go pour Qwen4-35B-A3B, Qwen3.6-35B-A3B, le 27B, DaisyRose-27B,
  Inkling 2 Mini et Gemma 4 26B A4B ; deux pour le DeepSeek Coder, le Flash-Next, Tinfield-1 et Hy4-flash tels que mesurés.
  Essayé par des utilisateurs : des V100 PCIe 32 Go, seules et par paires, une V100-SXM2 16 Go et quatre reliées par NVLink,
  avec le Flash-Next, et une V100 PCIe 32 Go avec Qwen4-35B-A3B (voir [Essayé par la
  communauté](#essayé-par-la-communauté)).
- Windows 10 ou 11 x64, ou Linux (lancé par des utilisateurs avec CUDA 12.6.3 sous Docker, sous Ubuntu 22.04, sous Ubuntu
  26.04 avec CUDA 12.8 et sous Debian 13 avec CUDA 12.9 ; les étapes de compilation ci-dessous sont pour Windows).
- CUDA Toolkit 12.6 à 12.9 (CUDA 13 a abandonné Volta), Visual Studio 2022 Build Tools (C++), CMake 3.24+, et
  [uv](https://docs.astral.sh/uv/getting-started/installation/) pour l'environnement Python du serveur (il installe Python 3.12 à 3.14).
- De la mémoire vive et un SSD rapide pour les experts qui ne tiennent pas dans les cartes. Essayé avec 96 Go de mémoire.
  Le Qwen4, le Flash-Next, Tinfield-1, le DeepSeek Coder et Hy4-flash lisent aussi une table dans le paquet à chaque jeton
  (la table n-gram du Qwen4, la table de jetons par couche du Flash-Next, les tables engram du DeepSeek et de Hy4-flash).
  Sous Linux, le moteur la lit directement sur le disque, sans passer par le cache des fichiers (`--ple-io direct`, le
  défaut) : la vitesse du disque se voit à la lecture des messages ; `--ple-io ram` garde toute la table en mémoire dès le
  départ, si la mémoire peut la tenir. Sous Windows, les lectures passent par le cache des fichiers
  ([docs/platforms.md](docs/platforms.md#windows-limitations), en anglais).
- Pour l'onglet Images : de la place sur le disque pour ses modèles (13 à 40 Go chacun) ; l'archive Windows contient
  `sd-server`, et l'onglet installe `ffmpeg` pour les vidéos (sous Linux : compiler `sd-server` et installer `ffmpeg`, voir
  [docs/images.md](docs/images.md)).
- Pour la voix : 1 Go sur le disque pour une langue et 4 Go de mémoire libre, et un micro sur l'appareil dont le navigateur
  montre la page. Pas besoin d'une deuxième carte ([avant de commencer](docs/voice-tutorial.fr.md#avant-de-commencer)).

## Compiler

Depuis une *x64 Native Tools Command Prompt for VS 2022* :

```bat
git clone https://github.com/chris83-dev/lapilli-v100 lapilli && cd lapilli
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 ^
  "-DBASALT_MODELS=qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4"
cmake --build build70
```

Les exécutables arrivent dans `bin\`, compilés pour les sept familles des dix modèles de [Les modèles](#les-modèles)
(DaisyRose-27B et Tinfield-1 sont le 27B et le Flash-Next réentraînés). `-DBASALT_MODELS` est obligatoire depuis Basalt
0.6.0 : une liste plus courte comme `qwen4exp;qwen35` en compile moins, et `all` essaie en plus ERNIE-5.5-Flash et
GLM-5.3-Flash, pas essayés sur V100 : sur une V100, ERNIE-5.5-Flash ne compile pas (un défaut de Basalt, voir le
[fil 47](https://github.com/chris83-dev/lapilli-v100/issues/47)), donc nommez les sept familles.
`all` laisse de côté Mistral 5 Nano et Muse Glimmer 1.5 : leurs noyaux utilisent des
instructions qu'une V100 n'a pas. Leurs pages restent dans `docs\`, avec celles d'ERNIE-5.5-Flash et de GLM-5.3-Flash, comme
dans les archives de Basalt. Une compilation complète des sept familles de modèles, essais compris, a pris 18 min
sur un i9-14900K de 24 cœurs avec 8 travaux en parallèle. La compilation fait aussi l'environnement Python du serveur
(`.venv`) avec uv, pris dans le `PATH` ou téléchargé à la configuration ; `-DBASALT_PYTHON_ENV=OFF` vous le laisse (`uv sync`). `-DBUILD_TESTING=ON` ajoute les essais de parité (`ctest --test-dir build70 -L
gpu`). Sous Linux, des utilisateurs l'ont compilé avec les mêmes options CMake (voir leurs rapports).

## Ce qui change par rapport à Basalt

- **Compilation** : la compute capability 7.0 seulement, par défaut (toute autre est refusée, avec un renvoi vers
  Basalt), avec CUDA 12.6 à 12.9 (CUDA 13 a laissé tomber la V100).
- **Une couche de compatibilité** (`include/basalt/kernels/volta_compat.cuh`) : les instructions PTX récentes utilisées par le
  moteur (`cp.async`, `ldmatrix`, les formes `mma` de Turing et d'Ampere, conversions tf32 et bf16, réductions de warp d'Ampere)
  ont un équivalent juste en
  sm_70, et `griddepcontrol` et la lecture à l'avance dans le L2 ne font rien, donc les noyaux compilent et tournent juste sur
  une V100. Les noyaux qui ont besoin de groupes de blocs ont des versions V100 sans eux. Un noyau écrit pour une carte plus
  récente, qu'une V100 ne sait pas faire tourner, s'arrête sur une erreur de la carte s'il y est un jour lancé, au lieu de
  calculer faux.
- **Des chemins V100 pour les noyaux chauds** : le chemin dp4a de llama.cpp pour les produits quantifiés des messages, et sa
  version NVFP4 sur les cœurs tensoriels de Volta avec les mêmes bits ; des produits FP16 sur les cœurs tensoriels pour les
  longs messages du 27B ; l'attention int8 de lecture sur les cœurs tensoriels de la V100 (`mma.m8n8k4`, de Strata) ;
  l'attention de lecture du 27B, d'Inkling 2 Mini et de Hy4-flash sur WMMA ; les experts d'un message, ses produits courts et ses
  matrices de peu de lignes sur des noyaux à eux ; la lecture des hyper-connexions, le routeur,
  les experts du décodage et la récurrence GDN réécrits pour Volta ; les deux brouillons d'Inkling sur V100 ; l'indexeur du
  DeepSeek sans groupes de blocs ; l'échange d'experts entre deux cartes réglé pour la V100. Ce qui remplace quoi, pourquoi
  et ce que chaque partie a apporté : [How Lapilli runs on a V100](docs/v100.md) (en anglais).
- **Les cartes** : toutes sont des V100, la carte principale comme les autres. Un modèle dont les autres cartes tiennent
  les experts (le Flash-Next, Qwen4-35B-A3B, Hy4-flash et le DeepSeek Coder) tourne en `peer` sur une liste `gpu` sans
  `gpu-mode`, comme la v0.7 de Lapilli ([docs/configuration/gpus.md](docs/configuration/gpus.md), en anglais).
- **Ce qu'une V100 ne sait pas faire est refusé au départ**, avec une phrase qui le dit : les paquets de
  Qwen4-35B-A3B de Basalt qui ont des lignes denses en int8, des hyper-connexions en FP8 ou une tête en int8 (sa révision la
  plus récente, et son paquet MXFP8 de 8 bits, à cause de sa tête en int8), le paquet natif de DeepSeek V4.1 Flash de Basalt
  (ses projections en MXFP8), le KV `nvfp4` du Flash-Next, du Qwen4 et d'Inkling 2 Mini, et `k8v5`.
- **Les brouillons** : le MTP de Qwen4-35B-A3B reste le brouillon par défaut à côté de son brouillon DFlash 2, comme en
  v0.16, et le brouillon DFlash 2 ne tourne pas sur une coupe en couches (la lecture du message de Lapilli ne garde pas les
  prises qu'il y lit).
- **Le convertisseur garde le brouillon DFlash 2 en Q8_0**, comme l'écrivait la v0.16 : Basalt 0.10.0 range ses
  projections en NVFP4, que le brouillon refuse sur une V100.
- **Sans la mémoire virtuelle du pilote** (une V100 sous Windows) : chaque place tient tout son contexte dès le départ,
  une demande à la fois sauf si `--max-running` en demande plus, et Inkling 2 Mini y tourne, là où Basalt refuse de le charger.
- **Gemma 4 26B-A4B garde les fenêtres de lot de la v0.16 sans la mémoire virtuelle du pilote** : Basalt 0.8.0 élargit les
  fenêtres qui vérifient les brouillons de plusieurs demandes sur un paquet à experts, de 16 lignes à 64 au plus, et Gemma 4
  26B-A4B écrivait alors huit réponses à la fois 11,5 % moins vite sur une V100 sous Windows (353 jetons/s contre 399,
  toutes les réponses ensemble). Lapilli garde les fenêtres de 16 lignes sur une carte sans la mémoire virtuelle du pilote :
  les mêmes réponses à la vitesse de la v0.16. `BASALT_GEMMA4_WIDE_WINDOWS=1` y rallume les plus larges, et `=0` garde
  celles de 16 lignes sur toute carte.
- **Un départ sur deux cartes garde la zone de prêt du message**, comme la v0.16 : Basalt 0.8.0 retire cette copie en RAM
  des experts qu'emprunte la lecture d'un message quand les experts tournent sur plus d'une carte, et chaque lecture les
  reprenait alors dans le fichier du paquet avant le premier mot (le Flash-Next et Tinfield-1 lisaient un message
  d'environ 4 200 jetons 10 % moins vite par le serveur). La zone rendue, ils le lisent à la vitesse de la v0.16 (le
  Flash-Next 0,7 % plus vite, Tinfield-1 0,7 % moins vite). Basalt 0.9.0 laisse aussi une partie de la zone sans copie en
  RAM, pour que les échanges adaptatifs aient toujours des experts à sortir (son quota de victimes) : ceux-là revenaient
  aussi du fichier, et `basalt-bench` mesurait encore le Flash-Next 25,5 % moins vite sur un message de 4K. Lapilli ne
  fait tourner ce quota qu'avec `BASALT_VICTIM_QUOTA=1`. Sous Windows, la zone reste sous le même plafond de 45 % de la
  RAM : une machine qui n'a pas la place pour toute la zone en garde ce qui tient, et le moteur le dit au départ.
- **Une conversation qui reprend n'attend pas que la mémoire libérée retourne au système**, comme la v0.16 : Basalt 0.9.0
  rend au système la mémoire que libèrent ses conversations rangées en RAM chaque fois qu'il en range ou en reprend une, et
  une reprise l'attend avant de lire le message (avec ce rendu, le Flash-Next reprenait une conversation 13 ms plus tard à
  chaque fois par le serveur). Lapilli ne le fait qu'avec `BASALT_PARK_HEAP_RELEASE=1`. Sans cette variable, comme la v0.16,
  un serveur au repos garde cette mémoire pour ses conversations suivantes, jusqu'à ce qu'un pool de segments se vide ou que
  la garde de RAM en ait besoin.
- **L'accès pair à pair est coupé par défaut sur Volta** : sur la machine d'essai, les copies directes entre les deux V100
  rendaient des données fausses. Les copies passent par l'hôte. `BASALT_PEER_NO_P2P=0` rallume l'accès pair à pair, à vos
  risques. Deux utilisateurs l'allument sur des paires PCIe, après un essai exact à l'octet réussi sur leurs cartes mères (voir
  les rapports de koldfrontier et de nkhaooat) : faites un tel essai avant de l'allumer. Pour un modèle réparti sur deux
  cartes, la branche d'Andrew Leech passe les activations d'une carte à l'autre directement, sans passer par l'hôte, à
  l'écriture et à la lecture du message, sur demande et avec l'accès pair à pair allumé (pull requests n° 29 et 30) :
  [sa branche](https://github.com/andrewleech/lapilli-v100/tree/anl/pr-peer-prefill-handoff), pas essayée ici.
- **Serveur** : la reprise exacte d'un tour suivant (`--exact-resume`) ; les déplacements de l'étage adaptatif des experts à
  des points fixes, comme jusqu'à la v0.11 (`--adapt-fixed`, éteinte par défaut) ; les conversations de la page et sa
  galerie gardées par le serveur quand on le demande (`/api/conversations/`, `/api/galerie/`) ; la carte des experts et les
  chiffres des créneaux sur `/metrics` et `/slots` ; `fit_max_tokens: true` dans une requête ramène son `max_tokens` à la
  place que laisse le contexte ; une conversation qui finit par un message de l'assistant le continue ; les réglages du
  moteur de la page (`/api/engine-settings`), avec les réponses par défaut des requêtes qui n'en donnent pas,
  l'interrupteur des brouillons, les demandes servies à la fois et les adaptateurs LoRA ; les adaptateurs LoRA sur Gemma 4,
  avec les options et le champ de requête de llama.cpp et les routes de vLLM ([docs/lora.md](docs/lora.md), en anglais) ; une fois par jour, la recherche d'une nouvelle version de Lapilli (`--no-update-check`
  l'éteint) ; images et vidéos par `sd-server` (`/api/images`, et `POST /v1/images/generations`) ; la voix (`/api/voice`, et
  `/v1/audio/transcriptions` et `/v1/audio/speech` d'OpenAI), et https à la même adresse (`--https`).
- **La page de Lapilli** à `/`, avec son onglet Images ; le tableau de bord de Basalt à `/dashboard`.

Les variables d'environnement `BASALT_*` ajoutées par le portage sont les interrupteurs A/B de ses mesures ; leurs valeurs par
défaut sont les meilleures mesurées sur V100, et ce ne sont pas des réglages. Quelques-unes peuvent aider : `BASALT_MMQ_HMMA=0`
et `BASALT_ATTN_PROMPT=i8` remettent les produits et l'attention de la lecture sur leurs voies de la v0.4 si une nouvelle voie
se comporte mal sur votre carte ; `BASALT_DENSE_HGEMM=0` remet les longs messages du 27B sur la voie de la v0.5, `BASALT_DENSE_DIRECT=0` les courts sur celle de la v0.14 ;
`BASALT_MULTI_V70=0` éteint la disposition Q5_K plus rapide du DeepSeek (et `auto` l'allume pour les autres modèles).

## Pas essayé

NVLink avec l'accès pair à pair allumé (un utilisateur l'a fait tourner sur quatre cartes de 16 Go : voir son rapport) ;
les modèles autres que le Flash-Next, et l'onglet Images, sous Linux ; la voix sur une V100 sous Linux, et sur un iPhone ; d'autres paquets que ceux ci-dessus (et `IQ3_S`,
`IQ3_XXS` et des versions réentraînées du Flash-Next, lancés par des utilisateurs) ; le paquet `MX8` d'Inkling 2 Mini ;
ERNIE-5.5-Flash et les autres modèles de l'amont absents ci-dessus ; les paquets NVFP4 de la famille du Flash-Next ; le
partage du mélangeur GDN entre deux cartes qui ne sont pas pareilles ; un processeur sans AVX2 (le chemin AVX1, celui
d'Igorxp5, lancé par lui sur la v0.12) ; une compilation avec CUDA 12.8.

## Assistance

Ce fork est partagé tel quel, dans l'espoir qu'il aide d'autres propriétaires de V100. Il n'y a aucune promesse d'assistance
ni de mise à jour. Les tickets peuvent être lus, mais peuvent rester sans réponse.

## Remerciements et licence

MIT, comme Basalt ([LICENSE](LICENSE)). Lapilli repose sur le travail d'autres personnes :

- [Basalt](https://github.com/jesdga95/basalt) de Jesús Gulfo (MIT) : le moteur, ses familles de modèles et la console de la
  carte des experts, et le correctif de l'étage des experts à deux cartes de la v0.12 (`a8c99e072`) ; le correctif de
  l'amont de TrigrD3 pour une réponse entre guillemets, dans la v0.13 (`149d900ed`) ; dans la v0.16, ses versions 0.7.0 à
  0.7.3, avec le travail des contributeurs que leurs notes nomment, et 57 de ses commits suivants
  (jusqu'à `aaec0942`), avec le travail de leurs auteurs ; dans la v0.17, ses versions 0.8.0 à 0.10.0, avec le travail des
  contributeurs que leurs notes nomment.
- Andrew Leech : les experts d'Inkling 2 sur la seconde carte, espacés d'un nombre entier de blocs de poids (pull
  request n° 4), la note de `batch_identity` sur la place des experts (pull request n° 9), la lecture des messages INT8
  sur les cœurs tensoriels de la V100 (pull request n° 11), l'arrêt d'un moteur dont le verrou du pilote est incertain
  (pull request n° 6), tous les noyaux chargés au départ en mode peer (pull request n° 8), le numéro de la requête
  d'un créneau (pull request n° 10) et l'attention du brouillon du Qwen4 sur les cœurs tensoriels (pull request n° 15) ;
  Paul Philippov : le rapport sur quatre V100 de 16 Go reliées par NVLink (pull
  request n° 5). b89703001 : la priorité d'une demande (pull request n° 17).
- [Strata](https://github.com/Niko1221/Strata) de Niko1221 et des contributeurs de Strata (MIT) : l'origine de Basalt, et le
  noyau d'attention de lecture pour V100 utilisé ici.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT) : les produits dp4a des messages ; le résumé de conversation
  et le **Continue** de sa page, que la page de Lapilli suit.
- [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) de ddominet (Apache 2.0, d'après ninfer-v100 de geoffwatts
  et ninfer de Neroued) : l'idée des produits FP16 des longs messages du 27B.
- [NInfer](https://github.com/ashalliants/ninfer-3090) d'ashalliants (Apache 2.0, d'après ninfer de Neroued) : que la liste
  du brouillon du Flash-Next laisse de côté des jetons des langues européennes, et que le brouillon DFlash 2 rapporte sur
  Inkling ; sa page de chiffres pour la V100, que [Benchmarks](docs/benchmarks.md) cite.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) de leejet (MIT) : le `sd-server` de l'onglet Images.
- La voix : [speech.cpp](https://github.com/nyosegawa/speech.cpp) de nyosegawa (MIT), qui fait tourner les oreilles et
  Qwen3-TTS ; [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) de Kyutai (MIT) et les personnes qui ont prêté leur
  voix ; [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) de Cohere Labs et
  [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) de l'équipe Qwen (Apache 2.0) ;
  [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) et
  [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) de Pipecat (BSD 2-Clause) ;
  [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) d'Arbaz Siddiqui et
  [CAM++](https://github.com/modelscope/3D-Speaker) de 3D-Speaker (Apache 2.0), qui reconnaissent votre voix parmi les
  autres. Mesurée sur MInDS-14 (PolyAI), FLEURS (Google), MLS (Vineel Pratap et d'autres) et MediaSpeech (Rostislav
  Kolobov et d'autres), tous CC BY 4.0, et ESC-50 (Karol J. Piczak, CC BY-NC 3.0) : aucun n'est dans la version publiée.
- Les auteurs des modèles (Qwen, Google, DeepSeek, Tencent, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI,
  Lightricks), et les paquets et fichiers : [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (le Coder à 192 experts),
  [Unsloth](https://huggingface.co/unsloth) (le brouillon DSpark, LTX-2.3 et d'autres fichiers en GGUF),
  [z-lab](https://huggingface.co/z-lab) (DFlash 2), [incoai](https://huggingface.co/incoai) (le DFlash 2 d'Inkling),
  lightx2v (le LoRA Lightning), leejet, QuantStack, city96 et mradermacher (des fichiers GGUF), jesdga (les paquets de
  Basalt).
- [marked](https://github.com/markedjs/marked) (MIT) : la mise en forme du texte de la page ;
  [highlight.js](https://github.com/highlightjs/highlight.js) (BSD 3-Clause) : les couleurs de ses blocs de code. Police
  Geist (SIL Open Font License).

Toutes les mentions sont dans [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Le README de Basalt, avec ses modèles et sa
documentation, est sur [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt) ; le dossier `docs/` de ce dépôt est
la documentation de Basalt, écrite pour Blackwell, avec les pages propres à Lapilli (les bancs, comment il tourne sur une
V100, l'onglet Images, la voix, les adaptateurs LoRA, les rapports de la communauté).

English: [README.md](README.md).
