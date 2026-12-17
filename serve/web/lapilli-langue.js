/* (Lapilli, V100) The page in English or in French.
 *
 * The language is the one chosen in About → Page settings, kept in this browser; without a choice, English, whatever
 * the browser's language (v0.7: Lapilli is used around the world, French is a choice). It is set once, before the other scripts run (this file is
 * loaded first): they write their texts through tr(english, french), and the HTML's French texts sit beside the English ones
 * in data-fr attributes, put in place here. Changing the language reloads the page (every text is written again).
 * Only the page's own texts change: what the model writes, what you type, and the server's own messages stay as they are.
 */
"use strict";

/* (v0.14) This same page by https, opened from its http address for the microphone (lapilli-voix.js): for the browser it is another
 * site, which has kept nothing yet; the language and the theme come with the link. */
(() => {
  const m = /^#sure\/(en|fr)\/(light|dark)$/.exec(location.hash);
  if (!m) return;
  try {
    if (!localStorage.getItem("lapilli-langue")) localStorage.setItem("lapilli-langue", m[1]);
    if (!localStorage.getItem("lapilli.theme")) { localStorage.setItem("lapilli.theme", m[2]); document.documentElement.dataset.theme = m[2]; }
  } catch (_) { /* private browsing: for this visit, the defaults */ }
  history.replaceState(null, "", location.pathname + location.search);
})();

const LANGUE = (() => {
  try {
    const l = localStorage.getItem("lapilli-langue");
    if (l === "fr" || l === "en") return l;
  } catch (_) { /* private browsing: English */ }
  return "en";
})();
const LOCALE = LANGUE === "fr" ? "fr-FR" : "en-US";

/** The text in the page's language: the English one, or the French one beside it. */
function tr(en, fr) {
  return LANGUE === "fr" && fr != null ? fr : en;
}

/** Plural helper: tr(n === 1 ? one : many) for both languages at once. French counts 0 and 1 as singular. */
function trN(n, enUn, enPlus, frUn, frPlus) {
  if (LANGUE === "fr") return Math.abs(n) < 2 ? frUn : frPlus;
  return n === 1 ? enUn : enPlus;
}

/** The HTML's French texts, put in place once, before the other scripts read the page. */
function traduirePage(racine = document) {
  if (LANGUE !== "fr") return;
  document.documentElement.lang = "fr";
  // (v0.16) in the About window, the English words stay beside the French ones (data-en): its search finds a setting in both languages
  const garder = (el, t) => { if (t && el.closest("#apropos") && !("en" in el.dataset)) el.dataset.en = t.trim(); };
  for (const el of racine.querySelectorAll("[data-fr]")) { garder(el, el.textContent); el.textContent = el.dataset.fr; }
  // an element with icons or fields beside its words: only its own words change (its children stay the same elements)
  for (const el of racine.querySelectorAll("[data-fr-texte]")) {
    const n = [...el.childNodes].find(x => x.nodeType === 3 && x.textContent.trim());
    if (n) { garder(el, n.textContent); n.textContent = n.textContent.replace(n.textContent.trim(), el.dataset.frTexte); }
  }
  for (const el of racine.querySelectorAll("[data-fr-html]")) el.innerHTML = el.dataset.frHtml;
  // the welcome suggestions: the message a click sends, in the page's language
  for (const el of racine.querySelectorAll("[data-fr-q]")) el.dataset.q = el.dataset.frQ;
  for (const a of ["title", "placeholder", "aria-label", "alt"]) {
    for (const el of racine.querySelectorAll(`[data-fr-${a}]`)) el.setAttribute(a, el.getAttribute(`data-fr-${a}`));
  }
}

/** Texts the SERVER writes in English (its images catalog, its install checks, its errors), said in the page's language
 *  where they are shown: each known form (its numbers kept), anything else as it is. */
const SERVEUR_FR = [
  [/^Fast\. Makes images, and edits them from reference images\.$/, () => "Rapide. Crée des images, et les modifie à partir d'images de référence."],
  [/^Slower and finer, with guidance and a negative prompt\.$/, () => "Plus lent et plus fin, avec le guidage et ce qu'il faut éviter."],
  [/^Edits your images in (\d+) steps, about four times faster\.$/, (n) => `Modifie tes images en ${n}\u00a0étapes, environ quatre fois plus vite.`],
  [/^Edits your images and keeps faces, objects and text as they are\.$/, () => "Modifie tes images en gardant tels quels les visages, les objets et le texte."],
  [/^Makes videos of up to (\d+) seconds from a prompt, or brings a start image to life\.$/,
   (n) => `Crée des vidéos de ${n}\u00a0secondes au plus à partir d'une description, ou anime une image de départ.`],
  [/^Makes videos with their sound, up to (\d+) seconds, from a prompt or a start image\.$/,
   (n) => `Crée des vidéos avec leur son, de ${n}\u00a0secondes au plus, à partir d'une description ou d'une image de départ.`],
  [/^FFmpeg, GPL \(for the videos\)$/, () => "FFmpeg, GPL (pour les vidéos)"],
  [/^the image server stopped during the job$/, () => "le serveur d'images s'est arrêté pendant la création"],
  [/^It needs ([\d.]+) GB free on this disk; ([\d.]+) GB are free\.$/,
   (a, b) => `Il faut ${a.replace(".", ",")}\u00a0Go de libre sur ce disque\u00a0; il y en a ${b.replace(".", ",")}\u00a0Go.`],
  // (v0.8) About > Models: the catalog's descriptions, the machine's fit, the download's refusals and errors
  [/^A dense model of 27 billion parameters, with thinking and tools; its drafter writes several tokens at a time\.$/,
   () => "Un modèle dense de 27\u00a0milliards de paramètres, avec réflexion et outils\u00a0; son brouillon écrit plusieurs jetons à la fois."],
  [/^A mixture of experts: 35 billion parameters, 3 billion active, with thinking and tools, image input; its drafter writes several tokens at a time\.$/,
   () => "Un mélange d'experts\u00a0: 35\u00a0milliards de paramètres, 3\u00a0milliards actifs, avec réflexion et outils, lecture des images\u00a0; son brouillon écrit plusieurs jetons à la fois."],
  [/^Qwen's mixture of experts: 35 billion parameters, 3 billion active, with thinking and tools, image input; its drafter writes several tokens at a time\. The pack as Basalt publishes it\.$/,
   () => "Le mélange d'experts de Qwen\u00a0: 35\u00a0milliards de paramètres, 3\u00a0milliards actifs, avec réflexion et outils, lecture des images\u00a0; son brouillon écrit plusieurs jetons à la fois. Le paquet tel que Basalt le publie."],
  [/^The same model with its experts calibrated by GPTQ: answers closer to the full-precision model's \(21% less divergence, measured here\), at the same speed\. Built here from the Qwen4-35B-A3B pack and about 18 GB of Basalt's newer pack\.$/,
   () => "Le même modèle avec ses experts calibrés par GPTQ\u00a0: des réponses plus proches de celles du modèle en pleine précision (21\u00a0% d'écart en moins, mesuré ici), à la même vitesse. Construit ici à partir du paquet de Qwen4-35B-A3B et d'environ 18\u00a0Go du paquet plus récent de Basalt."],
  [/^The same model with RadixArk's block drafter, which it starts with: JSON is written much faster than with its own drafter, prose a little slower \(measured on a V100\)\. Made here from the Qwen4-35B-A3B pack, which stays the one advised\.$/,
   () => "Le même modèle avec le brouillon par blocs de RadixArk, avec lequel il démarre\u00a0: le JSON s'écrit bien plus vite qu'avec son propre brouillon, la prose un peu moins vite (mesuré sur une V100). Construit ici à partir du paquet de Qwen4-35B-A3B, qui reste le conseillé."],
  [/^Thinking Machines Lab's mixture of experts: 26\.2 billion parameters, 3\.4 billion active, image input\.$/,
   () => "Le mélange d'experts de Thinking Machines Lab\u00a0: 26,2\u00a0milliards de paramètres, 3,4\u00a0milliards actifs, lecture des images."],
  [/^The same model with incoai's block drafter, which writes faster than its own on most texts; made here from the Inkling 2 Mini pack\.$/,
   () => "Le même modèle avec le brouillon par blocs d'incoai, qui écrit plus vite que le sien sur la plupart des textes\u00a0; construit ici à partir du paquet d'Inkling 2 Mini."],
  [/^Google's mixture of experts: 26 billion parameters, 4 billion active, image input\.$/,
   () => "Le mélange d'experts de Google\u00a0: 26\u00a0milliards de paramètres, 4\u00a0milliards actifs, lecture des images."],
  [/^RadixArk's fine-tune of the 27B for agent tasks, built here from its NVFP4 checkpoint with the 27B's drafter\.$/,
   () => "Le 27B affiné par RadixArk pour les tâches d'agent, construit ici à partir de son point de contrôle NVFP4 avec le brouillon du 27B."],
  [/^ISTA-DASLab's version of DeepSeek-V4\.1-Flash for code \(192 of its 384 experts in each layer\), built here from its GGUF files with Unsloth's drafter\.$/,
   () => "La version pour le code de DeepSeek-V4.1-Flash par ISTA-DASLab (192 de ses 384\u00a0experts par couche), construite ici à partir de ses fichiers GGUF avec le brouillon d'Unsloth."],
  [/^A mixture of experts: 512 experts in each of its 48 layers, image input; the experts that do not fit on the cards are read from RAM\.$/,
   () => "Un mélange d'experts\u00a0: 512\u00a0experts dans chacune de ses 48\u00a0couches, lecture des images\u00a0; les experts qui ne tiennent pas sur les cartes sont lus dans la RAM."],
  [/^badtheorylabs' fine-tune of the Flash-Next for terminal work, built here from its GGUF files and the Flash-Next pack\.$/,
   () => "Le Flash-Next affiné par badtheorylabs pour le travail au terminal, construit ici à partir de ses fichiers GGUF et du paquet du Flash-Next."],
  [/^Tencent's mixture of experts: 220 billion parameters, 12 billion active, image input\.$/,
   () => "Le mélange d'experts de Tencent\u00a0: 220\u00a0milliards de paramètres, 12\u00a0milliards actifs, lecture des images."],
  [/^It was measured on (one|two) 32 GB V100s?; this server sees (no|one|two|\d+) such cards?\.$/,
   (a, b) => `Il a été mesuré sur ${a === "two" ? "deux V100" : "une V100"} 32\u00a0Go\u00a0; ce serveur ${b === "no" ? "n'en voit aucune" : `en voit ${{one: "une", two: "deux"}[b] || b}`}.`],
  [/^it was measured on (one|two|\d+) cards?; this server sees (none|one|two|\d+)$/,
   (a, b) => `il a été mesuré sur ${{one: "une carte", two: "deux cartes"}[a] || `${a}\u00a0cartes`}\u00a0; ce serveur ${b === "none" ? "n'en voit aucune" : `en voit ${{one: "une", two: "deux"}[b] || b}`}`],
  [/^It needs 96 GB of RAM; this machine has (\d+) GB\.$/, (n) => `Il lui faut 96\u00a0Go de RAM\u00a0; cette machine en a ${n}.`],
  [/^Another file named (.+) is in the model folder: move or rename it first\.$/,
   (n) => `Un autre fichier nommé ${n} est dans le dossier des modèles\u00a0: déplace-le ou renomme-le d'abord.`],
  [/^This copy of Lapilli has no converter \(tools\/convert\): build the pack by hand as the README says\.$/,
   () => "Cette copie de Lapilli n'a pas de convertisseur (tools/convert)\u00a0: construis le paquet à la main, comme le dit le README."],
  [/^Another download is running: wait for it, or stop it\.$/, () => "Un autre téléchargement est en cours\u00a0: attends-le, ou arrête-le."],
  [/^Accept the licenses first\.$/, () => "Accepte d'abord les licences."],
  [/^(.+) is already in the model folder\.?$/s, (n) => `Le modèle ${n} est déjà dans le dossier des modèles.`],
  [/^(.+) is already on this server\.?$/s, (n) => `Le modèle ${n} est déjà sur ce serveur.`],
  [/^The converter stopped \(exit code (-?\d+)\): (.*)$/, (c, t) => `Le convertisseur s'est arrêté (code de sortie ${c})\u00a0: ${t}`],
  [/^The pack built here is not the one measured \(another converter\?\): it was removed; see (.+)\.$/,
   (f) => `Le paquet construit ici n'est pas celui qui a été mesuré (un autre convertisseur\u00a0?)\u00a0: il a été supprimé\u00a0; voir ${f}.`],
  [/^The machine ran short of memory \(([\d.]+) GB available\): the build was stopped\.$/,
   (n) => `La machine manquait de mémoire (${n.replace(".", ",")}\u00a0Go disponibles)\u00a0: la construction a été arrêtée.`],
  [/^(.+) arrived damaged \(its checksum differs\): it was removed; the next download fetches it again\.?$/s,
   (n) => `Le fichier ${n} est arrivé abîmé (son empreinte diffère)\u00a0: il a été supprimé\u00a0; le prochain téléchargement le reprend.`],
  [/^(.+): the download failed \((.*)\); ([\d.]+) GB kept: the next download goes on from there\.?$/s,
   (n, e, g) => `Le téléchargement de ${n} a échoué (${e})\u00a0; ${g.replace(".", ",")}\u00a0Go gardés\u00a0: le prochain téléchargement continue à partir de là.`],
  [/^(.+): the server refused it \(HTTP (\d+)\)\.?$/s, (n, c) => `Le serveur a refusé ${n} (HTTP ${c}).`],
  [/^(.+): the server sent the whole file, not the part asked for\.?$/s,
   (n) => `Le serveur a envoyé tout le fichier ${n}, pas le morceau demandé.`],
  [/^a model of this server is already named (.+)$/, (n) => `un modèle de ce serveur s'appelle déjà ${n}`],
  [/^its settings were refused(?:: (.*))?$/, (e) => (e ? `ses réglages ont été refusés\u00a0: ${e}` : "ses réglages ont été refusés")],
  // (v0.9) About > Models' Remove: why not (the page reads them as sentences, Catalogue.raison)
  [/^[Aa] download is running: wait for it to end\.?$/, () => "Un téléchargement est en cours\u00a0: attends sa fin."],
  [/^[Ii]t is not in the model folder\.?$/, () => "Il n'est pas dans le dossier des modèles."],
  [/^[Ii]ts file is a link out of the model folder: the page leaves it\.?$/,
   () => "Son fichier est un lien hors du dossier des modèles\u00a0: la page n'y touche pas."],
  [/^[Tt]he server's config names it: remove it there\.?$/, () => "Le fichier de config du serveur le nomme\u00a0: retire-le de là."],
  [/^(.+) is the model in service: switch to another model, or unload it, first\.?$/s,
   (n) => `Le modèle ${n} est celui en service\u00a0: passe à un autre modèle, ou décharge-le, d'abord.`],
  [/^(.+) is loading or a request waits for it: try again when it is idle\.?$/s,
   (n) => `Le modèle ${n} se charge, ou une requête l'attend\u00a0: réessaie quand il sera au repos.`],
  [/^(.+) is the server's first model, which holds the settings the models share\.?$/s,
   (n) => `Le modèle ${n} est le premier du serveur, celui qui porte les réglages communs aux modèles.`],
  [/^(.+) is the server's only model\.?$/s, (n) => `Le modèle ${n} est le seul du serveur.`],
  [/^This server cannot take a model out of its list\.$/, () => "Ce serveur ne sait pas retirer un modèle de sa liste."],
  [/^Its file could not be deleted: (.*)\.$/, (e) => `Son fichier n'a pas pu être effacé\u00a0: ${e}.`],
  // (v0.9) the conversations kept by the server (serve/page_conversations.py)
  [/^this server does not keep the page's conversations and images: each browser keeps its own \(About > Page settings\)$/,
   () => "ce serveur ne garde pas les conversations et les images de la page\u00a0: chaque navigateur garde les siennes (À propos › Réglages de la page)"],
  // (v0.9) the gallery kept by the server (serve/page_gallery.py)
  [/^this server does not keep a gallery$/, () => "ce serveur ne garde pas de galerie"],
  [/^this item has no (\w+) here$/, () => "ce fichier n'est plus sur le serveur"],
  [/^this item is no longer in the trash$/, () => "cet élément n'est plus dans la corbeille"],
  [/^an item holds at most (\d+) MB on the server$/, (n) => `un élément tient au plus ${n}\u00a0Mo sur le serveur`],
  [/^the server keeps at most (\d+) images and videos: delete some first$/, (n) => `le serveur garde au plus ${n} images et vidéos\u00a0: supprimes-en d'abord`],
  [/^the item could not be written: (.*)$/, (e) => `l'élément n'a pas pu être écrit\u00a0: ${e}`],
  [/^the item could not be deleted: (.*)$/, (e) => `l'élément n'a pas pu être supprimé\u00a0: ${e}`],
  [/^the item could not come back from the trash: (.*)$/, (e) => `l'élément n'a pas pu revenir de la corbeille\u00a0: ${e}`],
  [/^the gallery's state could not be written: (.*)$/, (e) => `l'état de la galerie n'a pas pu être écrit\u00a0: ${e}`],
  [/^this server does not keep conversations$/, () => "ce serveur ne garde pas de conversations"],
  [/^the server keeps at most (\d+) conversations: delete some first$/, (n) => `le serveur garde au plus ${n} conversations\u00a0: supprimes-en d'abord`],
  [/^a conversation holds at most (\d+) MB on the server, its images included$/,
   (n) => `une conversation tient au plus ${n}\u00a0Mo sur le serveur, ses images comprises`],
  [/^the conversation could not be written: (.*)$/, (e) => `la conversation n'a pas pu être écrite\u00a0: ${e}`],
  [/^the conversation could not be deleted: (.*)$/, (e) => `la conversation n'a pas pu être supprimée\u00a0: ${e}`],
  [/^the server's conversation state could not be written: (.*)$/, (e) => `l'état des conversations du serveur n'a pas pu être écrit\u00a0: ${e}`],
  // the images' files that sd-cli makes here (serve/images_install.py)
  [/^(.+): sd-cli made another file than the one measured, and it was removed\. .*$/s,
   (f) => `Le programme sd-cli a fait pour ${f} un autre fichier que celui qui a été mesuré, et il a été retiré. C'est une autre version de sd-cli\u00a0: docs/images.md donne le commit de stable-diffusion.cpp à compiler.`],
  // (v0.14) the voices recorded here (serve/voice_people.py)
  [/^the microphone heard almost nothing$/, () => "le micro n'a presque rien entendu\u00a0: parle plus fort, ou plus près"],
  [/^(\d+) s of speech were heard: (\d+) are needed$/, (a, b) => `${a}\u00a0s de voix entendues, il en faut au moins ${b}`],
  [/^(\d+) voices are recorded already: remove one first$/, (n) => `${n} voix sont déjà enregistrées\u00a0: efface-en une d'abord`],
  [/^name: from 1 to (\d+) characters$/, (n) => `le nom fait de 1 à ${n} lettres`],
  [/^there is no such voice here$/, () => "cette voix n'est plus ici"],
  [/^who: no voice is recorded here yet$/, () => "aucune voix n'est encore enregistrée ici"],
  // (v0.14) the voice: why it cannot listen, or speak (serve/voice.py, _why; serve/voice_companions.py; serve/voice_session.py)
  [/^the detectors stopped .*$/s, () => "l'écoute s'est arrêtée plusieurs fois de suite\u00a0: Moniteur › Journal dit pourquoi"],
  [/^(the ear|the voice): its files are not here yet, download them in About > Voice$/, (q) => `${QUI_FR[q]}\u00a0: ses fichiers ne sont pas encore là, télécharge-les dans À propos › Voix`],
  [/^(the ear|the voice) stopped on card (\d+): .*$/s, (q, n) => `${QUI_FR[q]} s'est arrêtée sur la carte ${n}\u00a0: Moniteur › Journal dit pourquoi`],
  [/^(the ear|the voice): not enough free memory on card (\d+)(?: \(([\d.]+) GB needed, ([\d.]+) free\))?$/,
   (q, n, a, b) => `${QUI_FR[q]}\u00a0: pas assez de place sur la carte ${n}${a ? ` (il faut ${a.replace(".", ",")}\u00a0Go, il y a ${b.replace(".", ",")}\u00a0Go)` : ""}`],
  [/^(the ear|the voice): this machine has no card (\d+)$/, (q, n) => `${QUI_FR[q]}\u00a0: cette machine n'a pas de carte ${n}`],
  [/^(the ear|the voice): no card is free of the chat model, and this one needs a card$/, (q) => `${QUI_FR[q]}\u00a0: aucune carte n'est libre du modèle, et il lui en faut une`],
  [/^(the ear|the voice): this one needs a card, it does not run well on the processor$/, (q) => `${QUI_FR[q]}\u00a0: il lui faut une carte, elle est trop lente sur le processeur`],
  [/^(the ear|the voice): not enough free memory in this machine(?: \(([\d.]+) GB needed, ([\d.]+) free\))?$/,
   (q, a, b) => `${QUI_FR[q]}\u00a0: pas assez de mémoire dans cette machine${a ? ` (il faut ${a.replace(".", ",")}\u00a0Go, il y a ${b.replace(".", ",")}\u00a0Go)` : ""}`],
  [/^(the ear|the voice|the listening companion|pocket-tts)[ :].*$/s, (q) => `${QUI_FR[q]} a échoué\u00a0: Moniteur › Journal dit pourquoi`],
  // (v0.16) About › Default answers, a refused Save (serve/service.py set_answer_defaults, serve/engine/settings.py check_default):
  // the key keeps its name, as in English
  [/^(\w+) is set on the server's command line or in its config file: change it there$/,
   (k) => `${k} vient de la ligne de commande du serveur ou de son fichier de config\u00a0: change-le là`],
  [/^(temperature|top_p|top_k|min_p|presence_penalty|frequency_penalty|repetition_penalty): expected (.+), not (.+)$/s,
   (k, att, v) => `${k}\u00a0: il faut ${ATTENDU_FR[att] || att}, pas ${nombreFr(v)}`],
  [/^reasoning_budget_tokens: a whole number of tokens from 0 \(none\) to (\d+), not (.+)$/s,
   (n, v) => `reasoning_budget_tokens\u00a0: un nombre entier de jetons, de 0 (sans limite) à ${Number(n).toLocaleString("fr-FR")}, pas ${nombreFr(v)}`],
  [/^this server cannot keep answer defaults for this model$/, () => "ce serveur ne peut pas garder de réponses par défaut pour ce modèle"],
  // (v0.16) About › Engine settings, « Appliquer et relancer » refused (serve/service.py request_engine_settings and check_page_lora,
  // serve/api/lora.py check_page, api_path and refused_file, serve/engine/settings.py check_context). Keys and flags keep their names. The
  // adapters' refusals start with "lora: ", which the French leaves out: where it carried the meaning, the French says "adaptateur"
  [/^this server cannot change its engine settings$/, () => "ce serveur ne peut pas changer les réglages de son moteur"],
  [/^the context is set on the server's command line \(--max-context\): change it there$/,
   () => "le contexte vient de la ligne de commande du serveur (--max-context)\u00a0: change-le là"],
  [/^several slots each hold the whole context \(--no-kv-pool\): set --max-context on the command line$/,
   () => "plusieurs places gardent chacune tout le contexte (--no-kv-pool)\u00a0: donne --max-context sur la ligne de commande"],
  [/^image input is set on the server's command line \(--vision\): change it there$/,
   () => "la lecture des images vient de la ligne de commande du serveur (--vision)\u00a0: change-la là"],
  [/^this model file carries no image projector$/, () => "ce fichier de modèle n'a pas de projecteur de vision"],
  [/^the drafts are set on the server's command line or in its config file \(--spec\): change it there$/,
   () => "les brouillons viennent de la ligne de commande du serveur ou de son fichier de config (--spec)\u00a0: change-les là"],
  [/^this model has no drafter$/, () => "ce modèle n'a pas de brouillon"],
  [/^(\w+): this model has no such setting$/, (k) => `${k}\u00a0: ce modèle n'a pas ce réglage`],
  [/^(\w+): set on the server's command line or in its config file \((--[\w-]+)\): change it there$/,
   (k, f) => `${k} vient de la ligne de commande du serveur ou de son fichier de config (${f})\u00a0: change-le là`],
  [/^the table takes up to (\d+) GB of RAM, and (\d+) GB are free$/, (a, b) => `la table du modèle prend jusqu'à ${a}\u00a0Go de RAM, et ${b}\u00a0Go sont libres`],
  [/^context: at least (\d+) tokens$/, (n) => `context\u00a0: au moins ${Number(n).toLocaleString("fr-FR")}\u00a0jetons`],
  [/^context: this model reads at most (\d+) tokens$/, (n) => `context\u00a0: ce modèle lit au plus ${Number(n).toLocaleString("fr-FR")}\u00a0jetons`],
  [/^lora: this server cannot change its adapters from the page$/, () => "ce serveur ne peut pas changer ses adaptateurs depuis la page"],
  [/^lora: the adapters are set on the server's command line or in its config file \(--lora\): change it there$/,
   () => "les adaptateurs viennent de la ligne de commande du serveur ou de son fichier de config (--lora)\u00a0: change-les là"],
  [/^lora: the adapters of a model on several engines \(--gpu-mode pool\) are set on its command line$/,
   () => "les adaptateurs d'un modèle sur plusieurs moteurs (--gpu-mode pool) se donnent sur sa ligne de commande"],
  [/^lora: what this model takes is known once it has loaded: load it first$/,
   () => "les adaptateurs que ce modèle accepte se sauront quand il aura chargé\u00a0: charge-le d'abord"],
  [/^lora: this model takes no adapters: Lapilli applies them to Gemma 4 for now$/,
   () => "ce modèle ne prend pas d'adaptateurs\u00a0: Lapilli les applique à Gemma 4 pour l'instant"],
  [/^lora: this engine cannot apply adapters$/, () => "ce moteur ne sait pas appliquer d'adaptateurs"],
  [/^lora: the (adapter name|model name) (['"])(.*)\2 is not a name: letters, digits, '\.', '_' and '-', 64 at most$/s,
   (q, _, n) => `${q === "model name" ? "l'autre nom du modèle" : "le nom de l'adaptateur"} «\u00a0${n}\u00a0» ne convient pas\u00a0: des lettres, des chiffres, «\u00a0.\u00a0», «\u00a0_\u00a0» et «\u00a0-\u00a0», 64\u00a0caractères au plus`],
  [/^lora: two adapters are named (.+): give each its own$/s, (n) => `deux adaptateurs s'appellent ${n}\u00a0: donne à chacun le sien`],
  [/^lora: the scale of (.+) in the model name (.+) must be a number from -10 to 10$/s,
   (a, n) => `l'échelle de ${a} dans l'autre nom du modèle ${n} doit être un nombre de -10 à 10`],
  [/^lora: the scale of (.+) must be a number from -10 to 10$/s, (a) => `l'échelle de l'adaptateur ${a} doit être un nombre de -10 à 10`],
  [/^lora: (\d+) adapters, the most is (\d+)$/, (n, m) => `${n}\u00a0adaptateurs\u00a0: ${m} au plus`],
  [/^lora: at most (\d+) adapters apply at once: give some a scale of 0, or keep the model alone for the requests that choose no adapter$/,
   (n) => `${n}\u00a0adaptateurs au plus s'appliquent à la fois\u00a0: mets l'échelle de certains à 0, ou choisis «\u00a0Le modèle seul\u00a0» pour les requêtes qui n'en choisissent aucun`],
  [/^lora: the model name (.+) applies no adapter$/s, (n) => `l'autre nom du modèle ${n} n'applique aucun adaptateur`],
  [/^lora: the model name (.+) applies (.+), which the list does not load$/s, (n, a) => `l'autre nom du modèle ${n} applique ${a}, que la liste ne charge pas`],
  [/^lora: the model name (.+): at most (\d+) adapters in one mix$/s, (n, m) => `l'autre nom du modèle ${n}\u00a0: ${m}\u00a0adaptateurs au plus dans un mélange`],
  [/^lora: the name (.+) is taken$/s, (n) => `le nom ${n} est déjà pris`],
  [/^lora: (\d+) adapters with those the API loaded, the most is (\d+)$/, (n, m) => `${n}\u00a0adaptateurs avec ceux que l'API a chargés\u00a0: ${m} au plus`],
  [/^lora: these adapters need (\d+) MiB of VRAM, --lora-vram-mib (\d+) keeps less: give --lora-vram-mib (\d+) or more on the command line$/,
   (a, b, c) => `ces adaptateurs demandent ${a}\u00a0Mo de VRAM, et --lora-vram-mib ${b} en garde moins\u00a0: donne --lora-vram-mib ${c} ou plus sur la ligne de commande`],
  // an adapter's file: refused at Apply (with "lora: ") or left out at a start (without it, « Laissé de côté au dernier départ »)
  [/^(?:lora: )?no such file: (.+) in (.+)$/s, (f, d) => `pas de fichier d'adaptateur ${f} dans ${d}`],
  [/^(?:lora: )?this model has no adapters folder$/, () => "ce modèle n'a pas de dossier d'adaptateurs"],
  [/^(?:lora: )?(.+) is not inside the adapters folder (.+)$/s, (f, d) => `${f} n'est pas dans le dossier des adaptateurs ${d}`],
  [/^(?:lora: )?(.+): (.+) is a link out of the adapters folder (.+)$/s, (f, n, d) => `${f}\u00a0: ${n} est un lien hors du dossier des adaptateurs ${d}`],
  [/^(?:lora: )?(.+) is a pickle file, which can run code: use safetensors or GGUF$/s,
   (n) => `${n} est un fichier pickle, qui peut faire tourner du code\u00a0: prends un safetensors ou un GGUF`],
  [/^(?:lora: )?(.+) is not an adapter: it has no general\.type$/s, (n) => `${n} n'est pas un adaptateur\u00a0: il n'a pas de general.type`],
  [/^(?:lora: )?(.+) is a (.+), not an adapter \(general\.type\)$/s, (n, t) => `${n} est un ${t}, pas un adaptateur (general.type)`],
  [/^(?:lora: )?(.+) is not a LoRA adapter \(adapter\.type (.*)\)$/s, (n, k) => `${n} n'est pas un adaptateur LoRA (adapter.type ${k})`],
  [/^(?:lora: )?(.+) does not say which model it is made for \(general\.architecture\)$/s,
   (n) => `${n} ne dit pas pour quel modèle il est fait (general.architecture)`],
  [/^(?:lora: )?(.+) is made for (.+), this model is (.+)$/s, (n, a, m) => `${n} est fait pour ${a}, ce modèle est ${m}`],
  [/^(?:lora: )?(.+) does not fit in the (\d+) MiB of VRAM kept for adapters \(with it they need (\d+)\): start the model with --lora-vram-mib (\d+)$/s,
   (n, k, b, c) => `${n} ne tient pas dans les ${k}\u00a0Mo de VRAM gardés pour les adaptateurs (avec lui, il en faut ${b})\u00a0: démarre le modèle avec --lora-vram-mib ${c}`],
  [/^(?:lora: )?it applies (.+), which was left out$/s, (a) => `il applique ${a}, qui a été laissé de côté`],
  // (v0.16) Engine settings, « Non appliqué » after the restart (its error, its note, the previous settings' own error), and Models'
  // Load and Use: the server's words about the engine (serve/engine/process.py, progress.py, serve/service.py, serve/router.py,
  // serve/handler.py). The engine's own lines (C++) stay as they are, inside the French sentence
  [/^(.+)\. mtp: the draft head does not fit\. (.*)$/s, (r, h) => `${trServeur(r)}. mtp\u00a0: la tête du brouillon ne tient pas. ${
    h === "Hint: free VRAM, or run without the drafter (--spec 0)" ? "Conseil\u00a0: libère de la VRAM, ou lance sans le brouillon (--spec 0)" : h}`],
  [/^(.+); the next request restarts it$/s, (r) => `${trServeur(r)}\u00a0; la prochaine requête relance le moteur`],
  [/^the engine did not report READY within (\d+) s$/, (n) => `le moteur n'a pas dit READY en ${n}\u00a0s`],
  [/^the engine exited before it was ready$/, () => "le moteur s'est arrêté avant d'être prêt"],
  [/^the engine could not be started: (.*)$/s, (e) => `le moteur n'a pas pu démarrer\u00a0: ${e}`],
  [/^the engine stopped unexpectedly \(exit code (-?\d+|None)\)$/, (c) => `le moteur s'est arrêté sans prévenir (code de sortie ${c})`],
  [/^the engine stopped while this request waited; it was not sent$/, () => "le moteur s'est arrêté pendant que cette requête attendait\u00a0: elle n'a pas été envoyée"],
  [/^the engine is unavailable; this request was not sent$/, () => "le moteur n'est pas disponible\u00a0: cette requête n'a pas été envoyée"],
  [/^the engine said nothing for (\d+) s during the request$/, (n) => `le moteur n'a rien dit pendant ${n}\u00a0s au milieu de la requête`],
  [/^the engine ended$/, () => "le moteur s'est arrêté"],
  [/^the engine ended while the server waited for its reply$/, () => "le moteur s'est arrêté pendant que le serveur attendait sa réponse"],
  [/^the engine is not running$/, () => "le moteur ne tourne pas"],
  [/^the engine is still releasing GPU\/RAM; retry (starting|unloading) after it exits$/,
   (q) => `le moteur libère encore la mémoire des cartes et la RAM\u00a0: ${q === "starting" ? "réessaie de le démarrer" : "réessaie de le décharger"} quand il se sera arrêté`],
  [/^the engine could not be ended; retry unloading after it exits$/, () => "le moteur n'a pas pu être arrêté\u00a0: réessaie de le décharger quand il se sera arrêté"],
  [/^the engine is starting \(a minute or two\); try again shortly$/, () => "le moteur démarre (une minute ou deux)\u00a0: réessaie dans un instant"],
  [/^not kept for the next start \((.*)\)$/s, (e) => `pas gardé pour le prochain démarrage (${e})`],
  [/^a request is running or queued$/, () => "une requête est en cours ou en attente"],
  [/^model not found$/, () => "modèle introuvable"],
  [/^the GPU is in use by another program: (\d+) MiB of VRAM free, the model needs (\d+) \(min_free_vram_mib\)(?:; held by (.+?))? - it stays unloaded until that is free$/s,
   (a, b, h) => `la carte sert à un autre programme\u00a0: ${Number(a).toLocaleString("fr-FR")}\u00a0Mo de VRAM libres, le modèle en demande ${Number(b).toLocaleString("fr-FR")} (min_free_vram_mib)${h ? `, elle est tenue par ${h}` : ""}\u00a0; il reste déchargé tant qu'elle n'est pas libre`],
  [/^GPU control is held; POST \/wake before (loading a model|using the model)$/,
   (q) => `un autre outil tient les cartes\u00a0: réveille le serveur (POST /wake) avant ${q === "using the model" ? "de te servir du modèle" : "de charger un modèle"}`],
  [/^the model was put to sleep externally; POST \/wake before using it$/, () => "le modèle a été mis en veille par un autre outil\u00a0: réveille-le (POST /wake) avant de t'en servir"],
  [/^the model cannot wake: (.*)$/s, (e) => `le modèle ne se réveille pas\u00a0: ${e}`],
  [/^the server is stopping$/, () => "le serveur s'arrête"],
  // (v0.16) About › Page settings: the update check's switch (serve/update_check.py), as the page's own note says it
  [/^turned off on the server's command line or in its config file \(--no-update-check\): change it there$/,
   () => "éteint par la ligne de commande ou le fichier de config du serveur (--no-update-check)\u00a0: change-le là"],
  // (v0.16) About › Models: what the download refuses or where it stops (serve/models_install.py)
  [/^[Tt]he server is still checking its models: try again in a moment\.?$/, () => "Le serveur vérifie encore ses modèles\u00a0: réessaie dans un instant."],
  [/^The copy of (.+) stopped at ([\d.]+) GB\.$/s, (f, g) => `La copie de ${f} s'est arrêtée à ${g.replace(".", ",")}\u00a0Go.`],
  [/^the converter's working-set cap could not be set$/, () => "le plafond de mémoire du convertisseur n'a pas pu être posé"],
  [/^A download is running: stop it first\.$/, () => "Un téléchargement est en cours\u00a0: arrête-le d'abord."],
  [/^(.+): this model cannot be downloaded from the page\.?$/s, (m) => `Le modèle ${m} ne se télécharge pas depuis la page.`],
  [/^[Uu]nknown model: (.+?)\.?$/s, (m) => `modèle inconnu\u00a0: ${m}`],
  // (v0.16) Images: a creation that fails, and the install of a model (serve/images.py, serve/images_install.py)
  [/^prompt: (\d+) characters at most$/, (n) => `la description fait au plus ${Number(n).toLocaleString("fr-FR")}\u00a0caractères`],
  [/^the image server stopped at start \(exit code (-?\d+|None), log (.+)\)$/s,
   (c, f) => `le serveur d'images s'est arrêté au démarrage (code de sortie ${c}, journal ${f})`],
  [/^the image server did not answer within (\d+) s$/, (n) => `le serveur d'images n'a pas répondu en ${n}\u00a0s`],
  [/^Lapilli is for V100 cards only \(compute capability 7\.0\): card (\d+) reports (.+)$/s,
   (n, c) => `Lapilli n'est fait que pour les V100 (capacité de calcul 7.0)\u00a0: la carte ${n} annonce ${c}`],
  [/^the image server gave no AVI$/, () => "le serveur d'images n'a rendu aucun AVI"],
  [/^editing with reference images needs the vision projector \(mmproj\) in text_encoders\/$/,
   () => "pour modifier une image avec des images de référence, il faut le projecteur de vision (mmproj) dans text_encoders/"],
  [/^the (.+) files are not in (.+)$/s, (l, d) => `les fichiers de ${l} ne sont pas dans ${d}`],
  [/^the image server did not list its LoRAs$/, () => "le serveur d'images n'a pas donné la liste de ses LoRA"],
  [/^the image server does not list the LoRA (.+)$/s, (n) => `le serveur d'images ne connaît pas le LoRA ${n}`],
  [/^(.+) arrived damaged \(its checksum differs\): it was removed; Install downloads it again\.$/s,
   (n) => `Le fichier ${n} est arrivé abîmé (son empreinte diffère)\u00a0: il a été supprimé\u00a0; «\u00a0Installer\u00a0» le télécharge de nouveau.`],
  [/^(.+): the download failed \((.*)\); ([\d.]+) GB kept: Install goes on from there\.$/s,
   (n, e, g) => `Le téléchargement de ${n} a échoué (${e})\u00a0; ${g.replace(".", ",")}\u00a0Go gardés\u00a0: «\u00a0Installer\u00a0» reprend à partir de là.`],
  [/^(.+): sd-cli could not make it \(exit code (-?\d+); see (.+)\)\.$/s, (n, c, f) => `Le programme sd-cli n'a pas pu fabriquer ${n} (code de sortie ${c}\u00a0; voir ${f}).`],
  [/^ffmpeg\.exe was not in its archive\.$/, () => "Le fichier ffmpeg.exe n'était pas dans son archive."],
  [/^Another install is running: wait for it, or stop it\.?$/, () => "Une autre installation est en cours\u00a0: attends-la, ou arrête-la."],
  [/^(.+): this model cannot be installed from the page\.?$/s, (m) => `Le modèle ${m} ne s'installe pas depuis la page.`],
  [/^(.+) is already installed\.?$/s, (l) => `Le modèle ${l} est déjà installé.`],
  // (v0.16) Voice: its switch « Micro des autres appareils », its files, a setting fixed at start (serve/voice.py, serve/voice_install.py)
  [/^this server cannot answer https$/, () => "ce serveur ne sait pas répondre en https"],
  [/^https could not be turned on: (.*)$/s, (e) => `Le https n'a pas pu être allumé\u00a0: ${e}`],
  [/^(\w+): set when the server was started \(the command line or its configuration file\)$/,
   (k) => `Le réglage ${k} a été fixé au démarrage du serveur (par la ligne de commande ou son fichier de configuration)`],
  [/^the files of «\s(.+)\s» are not here yet: download them in About > Voice$/s,
   (n) => `les fichiers de «\u00a0${n}\u00a0» ne sont pas encore là\u00a0: télécharge-les dans À propos › Voix`],
  [/^(\d+) other voices are speaking: ask again in a moment$/, (n) => `${n} autres voix parlent déjà\u00a0: redemande dans un instant`],
  [/^(\d+) voice conversations are open on this server already$/, (n) => `${n} conversations à voix haute sont déjà ouvertes sur ce serveur`],
  [/^These voice files cannot be downloaded from the page\.$/, () => "Ces fichiers de voix ne se téléchargent pas depuis la page."],
  [/^These files are already here\.$/, () => "Ces fichiers sont déjà là."],
  [/^The archive (.+) holds a file outside its folder \((.+)\): it was not opened\.?$/s, (a, b) => `L'archive ${a} contient un fichier hors de son dossier (${b})\u00a0: elle n'a pas été ouverte.`],
  [/^Python 3\.10\.12 or later is needed to open this archive\.$/, () => "Il faut Python 3.10.12 ou plus récent pour ouvrir cette archive."],
  [/^There are no such voice files\.$/, () => "Ces fichiers de voix n'existent pas."],
  [/^A download is running: wait for it, or stop it\.$/, () => "Un téléchargement est en cours\u00a0: attends-le, ou arrête-le."],
  [/^The folder (.+) is not this server's own: it was left as it is\.?$/s, (d) => `Le dossier ${d} n'appartient pas à ce serveur\u00a0: il a été laissé tel quel.`],
  // (v0.16) the chat: a request refused before its answer (serve/service.py)
  [/^the request's videos are larger than (\d+) MiB$/, (n) => `les vidéos de la requête dépassent ${n}\u00a0Mo`],
  [/^too many images are waiting to be encoded; try again shortly$/, () => "trop d'images attendent d'être lues\u00a0: réessaie dans un instant"],
];
const QUI_FR = {"the ear": "l'oreille", "the voice": "la voix", "the listening companion": "l'écoute", "pocket-tts": "la voix"};
// (v0.16) what a sampling default expects (serve/config.py SAMPLING_KEYS), for the keys the page sets; a number with a decimal comma
const ATTENDU_FR = {"a number >= 0 (0 = greedy)": "un nombre ≥ 0 (0\u00a0: toujours la même réponse)", "0 < top_p <= 1": "0 < top_p ≤ 1",
                    "0 <= min_p <= 1": "0 ≤ min_p ≤ 1", "an integer >= 0 (0 or -1 = off: every token)": "un nombre entier ≥ 0 (0 ou -1\u00a0: tous)",
                    "a number": "un nombre", "a number > 0 (1 = off)": "un nombre > 0 (1\u00a0: aucune)"};
const nombreFr = (v) => /^-?\d+(\.\d+)?$/.test(v) ? v.replace(".", ",") : v;
function trServeur(t) {
  if (LANGUE !== "fr" || !t) return t;
  const s = String(t);
  for (const [re, fr] of SERVEUR_FR) { const m = s.match(re); if (m) return fr(...m.slice(1)); }
  return s;
}

/** The language choice of About → Page settings (two buttons, English and Français): the one shown is checked, a click on
 *  the other reloads the page in it. (Not in the header: on a phone the header has no room left for it, measured.) */
function brancherLangue() {
  const g = document.getElementById("langue");
  if (!g) return;
  for (const b of g.querySelectorAll("[data-v]")) {
    b.setAttribute("aria-checked", String(b.dataset.v === LANGUE));
    b.addEventListener("click", () => {
      if (b.dataset.v === LANGUE) return;
      try { localStorage.setItem("lapilli-langue", b.dataset.v); } catch (_) { return; }
      location.reload();
    });
  }
}

traduirePage();
brancherLangue();
