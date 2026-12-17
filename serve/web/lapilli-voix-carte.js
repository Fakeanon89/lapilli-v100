// Lapilli (v0.14): About > Voice. The voice mode's switch, its downloads, the language, the voices (a touch plays one and chooses
// it), how one talks, and what listens where. Everything is the server's (GET and POST api/voice, serve/voice.py): a change is
// sent at once, and what is shown is its answer.
"use strict";

const VoixCarte = (() => {
  let etat = null;                                   // GET api/voice
  let numero = 0, vu = 0, revLue = null;             // the readings, numbered: a late one never covers a newer one
  let minuterie = null, travail = null;              // the download's state when it was last drawn
  let enVol = 0;                                     // changes sent and not answered yet
  let echec = "";
  let son = null;                                    // the sample: {ctx, cle, source, controleur}
  let effacer = null;                                // the item whose removal waits for its confirmation
  const $v = (x) => $("vx-" + x);
  const mille = (o) => taillePlace(o, LANGUE === "fr");
  const langues = () => (etat.settings.language === "auto" ? etat.languages.map((l) => l.id) : [etat.settings.language]);
  const nomLangue = (id) => (LANGUE === "fr" ? {fr: "français", en: "anglais", de: "allemand", es: "espagnol", it: "italien", pt: "portugais", nl: "néerlandais", zh: "chinois", ja: "japonais", ko: "coréen"}
    : {fr: "French", en: "English", de: "German", es: "Spanish", it: "Italian", pt: "Portuguese", nl: "Dutch", zh: "Chinese", ja: "Japanese", ko: "Korean"})[id] || id;
  // the voices' models: the name in full, the button, and what to know of each
  const MODELES = {
    pocket: [() => "Pocket TTS", () => "Pocket", () => tr("Light and quick, on the processor.", "Léger et vif, sur le processeur.")],
    "pocket-24l": [() => tr("Pocket TTS, large", "Pocket TTS, grand"), () => tr("Pocket, large", "Pocket, grand"),
      () => tr("Four times the size, and three times the work for the processor. Its authors give it as a preview.", "Quatre fois plus gros, et trois fois plus de travail pour le processeur. Ses auteurs le donnent comme un aperçu.")],
    qwen3: [() => "Qwen3-TTS 0.6B", () => tr("Qwen3 0.6B", "Qwen3 0,6B"),
      () => tr("Nine voices, the same ones in every language. It needs a card that the model does not use.", "Neuf voix, les mêmes dans toutes les langues. Il lui faut une carte dont le modèle ne se sert pas.")],
    "qwen3-1.7b": [() => "Qwen3-TTS 1.7B", () => tr("Qwen3 1.7B", "Qwen3 1,7B"),
      () => tr("The same nine voices, finer, and you can tell them how to speak. It needs a card that the model does not use.", "Les neuf mêmes voix, plus fines, et tu peux leur dire comment parler. Il lui faut une carte dont le modèle ne se sert pas.")],
  };
  const moteurDe = (voix) => voix.split(":")[0];
  const surCarte = (moteur) => moteur.startsWith("qwen3");
  const elementDe = (voix, l) => `voice:${surCarte(moteurDe(voix)) ? moteurDe(voix) : l + (moteurDe(voix) === "pocket-24l" ? "-24l" : "")}`;
  const oreille = (id) => (etat.ears.find((e) => e.id === id) || {label: id}).label;
  const fixe = (cle) => etat.fixed.includes(cle);
  // an item of the download, in the page's words
  const nomElement = (cle) => {
    const i = etat.items[cle], [sorte, x] = cle.split(":");
    if (cle === "listen") return tr("Listening", "Écoute");
    if (cle === "filter") return tr("The filter of the other voices", "Le filtre des autres voix");
    if (sorte === "ear") return tr(`${i.label}, the ear`, `${i.label}, l'oreille`);
    if (surCarte(x)) return tr(`${MODELES[x][0]()}, nine voices`, `${MODELES[x][0]()}, neuf voix`);
    const [l, taille] = x.split("-");
    return taille ? tr(`Larger voices in ${nomLangue(l)}`, `Grandes voix en ${nomLangue(l)}`) : tr(`Voices in ${nomLangue(l)}`, `Voix en ${nomLangue(l)}`);
  };

  // ------------------------------------------------------------------------------------------------------- the server
  // the voice's own words (a 503 of its routes is not the chat engine's, which refus() words); a key or an origin refused: the page's
  const raisonDe = (e) => phrase(trServeur(e.detail && e.statut !== 401 && e.statut !== 403 ? e.detail : String(e.message || e)));
  async function appeler(chemin, corps) {
    const r = await fetch(chemin, corps === undefined ? {headers: entetes(), cache: "no-store"} : {method: "POST", headers: entetes(true), body: JSON.stringify(corps)});
    if (!r.ok) throw await refus(r);
    return r;
  }
  async function lire() {
    const n = ++numero;
    clearTimeout(minuterie);
    try {
      const e = await (await appeler("api/voice")).json();
      if (n < vu || enVol) return;
      vu = n;
      etat = e; echec = "";
    } catch (e) { if (n >= vu) echec = String(e.message || e); }
    dessiner();
  }
  async function changer(quoi, retour = null) {
    const n = ++numero;
    enVol++;
    try {
      const e = await (await appeler("api/voice", quoi)).json();
      if (n > vu) { vu = n; etat = e; }
    } catch (e) {
      annonce("erreur", tr("The setting could not be changed", "Impossible de changer ce réglage"), raisonDe(e), 8000);
      if (retour) retour();
    }
    enVol--;
    dessiner();
  }

  // ------------------------------------------------------------------------------------------------------- a voice's sample
  function taire() {
    if (!son) return;
    if (son.controleur) son.controleur.abort();
    if (son.source) { son.source.onended = null; try { son.source.stop(); } catch (e) { /* not started */ } }
    son.cle = son.source = son.controleur = null;
    marquerSon();
  }
  function marquerSon() {
    for (const b of $v("voix").querySelectorAll("[data-voix]")) {
      const moi = son && son.cle === `${b.dataset.langue} ${b.dataset.voix}`;
      b.dataset.son = moi ? (son.source ? "joue" : "attend") : "";
    }
  }
  const ecouter = (voix, langue) => jouer(`${langue} ${voix}`, "api/voice/sample", {voice: voix, lang: langue});
  const entendre = (id) => jouer(`people ${id}`, "api/voice/people/sound", {id});      // a voice recorded here
  function enregistrer() {
    taire();
    VoixMoi.ouvrir((e) => { if (e) { etat = e; vu = ++numero; } dessiner(); }, etat.people.length ? "" : tr("Me", "Moi"));
    dessiner();
  }
  /** The same from a conversation: the card as it is now, then the text to read. */
  async function inviter() { await lire(); if (etat) enregistrer(); }
  /** "My voice" from a conversation, which goes on. */
  async function maVoix() { await lire(); if (etat && etat.people.length) changer({who: "known"}); }
  async function jouer(cle, chemin, corps) {
    if (son && son.cle === cle) { taire(); return; }  // a second touch stops it
    taire();
    son = son || {ctx: new AudioContext()};
    son.ctx.resume();                                 // now, in the click: a browser starts sound on a gesture only
    const c = son.controleur = new AbortController();
    son.cle = cle;
    marquerSon();
    try {
      const r = await fetch(chemin, {method: "POST", headers: entetes(true), body: JSON.stringify(corps), signal: c.signal});
      if (!r.ok) throw await refus(r);
      const x = await son.ctx.decodeAudioData(await r.arrayBuffer());
      if (son.controleur !== c) return;               // another voice was touched meanwhile
      const q = son.source = son.ctx.createBufferSource();
      q.buffer = x;
      q.connect(son.ctx.destination);
      q.onended = () => { if (son.source === q) taire(); };
      q.start();
      marquerSon();
    } catch (e) {
      if (e.name === "AbortError" || son.controleur !== c) return;
      taire();
      annonce("erreur", tr("This voice cannot be heard", "Impossible d'écouter cette voix"), raisonDe(e), 8000);
    }
  }

  // ------------------------------------------------------------------------------------------------------------ the card
  const option = (v, texte, non = false) => { const o = document.createElement("option"); o.value = v; o.textContent = texte; o.disabled = non; return o; };
  function segments(boite, liste, choisi, interdit) {   // [value, label, why not]; redrawn only when its buttons change (the focus stays)
    const cle = JSON.stringify(liste);
    if (boite._cle !== cle) {
      boite._cle = cle;
      boite.replaceChildren(...liste.map(([v, texte]) => {
        const b = document.createElement("button");
        b.type = "button"; b.setAttribute("role", "radio"); b.dataset.v = v; b.textContent = texte;
        return b;
      }));
    }
    for (const b of boite.children) {
      const non = (liste.find(([v]) => v === b.dataset.v) || [])[2] || "", pris = b.dataset.v === choisi;
      b.setAttribute("aria-checked", String(pris));
      b.disabled = interdit || (!!non && !pris);
      b.title = interdit ? tr("Set when the server was started", "Réglé au démarrage du serveur") : non;
    }
  }

  function dessiner() {
    const carte = $("carte-voix");
    carte.hidden = !etat && !echec;
    if (carte.hidden) return;
    $v("echec").hidden = !echec;
    $v("echec").textContent = echec;
    if (!etat) { $v("ligne").hidden = $v("corps").hidden = true; return; }
    $v("ligne").hidden = false;
    const r = etat.settings, marche = r.on, manque = etat.needs, j = etat.job, charge = j && !j.finished;
    // (v0.16) About's column: "On" only when the server says the voice is on and lacks nothing
    Apropos.pastille("voix", marche && !(manque && manque.length) ? {genre: "allume", texte: tr("On", "Activée")} : null);
    const b = $v("on");
    b.setAttribute("aria-checked", String(marche));
    b.disabled = fixe("on");
    $v("on-note").textContent = !marche ? tr("Off: nothing runs and nothing is loaded.", "Éteint\u00a0: rien ne tourne, rien n'est chargé.")
      : manque.length ? tr("Its files are missing: download them below.", "Il lui manque des fichiers\u00a0: télécharge-les ci-dessous.")
        : tr("The microphone is in Chat, beside the Send button.", "Le micro est dans la discussion, à côté du bouton d'envoi.");
    $v("corps").hidden = !marche && !charge;
    if ($v("corps").hidden) { planifier(); return; }
    dessinerTelechargement(manque, charge ? j : null);
    $v("reglages").hidden = !marche;
    $v("pret").hidden = !marche || !!manque.length;
    const non = Voix.empechement();                  // on an http address, the way to the https one takes the button's place
    $v("page").hidden = !non;
    if (non) $v("page").textContent = non.detail || `${non.titre}. ${non.texte}`;
    $v("essayer").hidden = !!non && !non.action;
    $v("essayer-texte").textContent = non && non.action ? non.action.libelle : tr("Talk now", "Parler maintenant");

    segments($v("langue"), [...etat.languages.map((l) => [l.id, l.name]), ["auto", tr("Either one", "Les deux")]], r.language, fixe("language"));
    $v("langue-note").textContent = r.language === "auto" ? tr("It hears which language you speak, and each answer is read by the voice of its own language.",
      "Il entend quelle langue tu parles, et chaque réponse est lue par la voix de sa langue.") : "";
    dessinerQui();
    dessinerVoix();
    segments($v("parler"), [["libre", tr("Hands free", "Mains libres")], ["appui", tr("Push to talk", "Appuyer pour parler")]], r.hands_free ? "libre" : "appui", fixe("hands_free"));
    $v("parler-note").textContent = r.hands_free ? tr("It hears when you have finished. Speak to interrupt it.", "Il entend quand tu as fini. Parle pour l'interrompre.")
      : tr("Hold the orb, or the space bar, while you talk.", "Garde l'orbe appuyé, ou la barre d'espace, pendant que tu parles.");
    $v("patience-champ").hidden = !r.hands_free;
    if (document.activeElement !== $v("patience")) $v("patience").value = r.patience;
    $v("patience").disabled = fixe("patience");
    $v("o-patience").textContent = `${nf(+$v("patience").value, 1)}\u00a0s`;
    $v("pense").setAttribute("aria-checked", String(r.thinking));
    $v("pense").disabled = fixe("thinking");
    const porte = etat.door, iciHttps = location.protocol === "https:";
    $v("https-ligne").hidden = !porte || !porte.hosts.length;            // a server that answers its own machine only has no need of it
    if (porte) {
      $v("https").setAttribute("aria-checked", String(porte.on));
      $v("https").disabled = fixe("https") || (iciHttps && porte.on);
      $v("https").title = fixe("https") ? tr("Set when the server was started", "Réglé au démarrage du serveur") : iciHttps && porte.on ? tr("This page uses it: turn it off from the http address", "Cette page s'en sert\u00a0: éteins-le depuis l'adresse en http") : "";
      $v("https-note").textContent = tr("Browsers give the microphone to https pages only. On, this server answers https too, at the same address.", "Les navigateurs ne donnent le micro qu'aux pages en https. Allumé, ce serveur répond aussi en https, à la même adresse.") +
        (porte.own ? " " + tr("The browser warns once: the server made its certificate itself.", "Le navigateur avertit une fois\u00a0: le serveur a fait son certificat lui-même.") : "");
      const h = porte.hosts.map((x) => `https://${x.includes(":") ? `[${x}]` : x}:${porte.port}/`);
      $v("https-adresses").hidden = !porte.on || $v("https-ligne").hidden;
      const cle = JSON.stringify(h);
      if ($v("https-adresses")._cle !== cle) {
        $v("https-adresses")._cle = cle;
        $v("https-adresses").innerHTML = h.map((x) => `<span class="vx-adresse"><code>${esc(x)}</code><button type="button" class="btn btn--icone btn--mini" data-copier="${esc(x)}" aria-label="${esc(tr(`Copy ${x}`, `Copier ${x}`))}" title="${tr("Copy", "Copier")}">${ic("copier")}</button></span>`).join("");
      }
    } else $v("https-adresses").hidden = true;
    dessinerDetail();
    planifier();
  }

  /** Who it listens to: one voice, those recorded here, everyone. */
  function dessinerQui() {
    const r = etat.settings, gens = etat.people, choisi = VoixMoi.ouvert() && !gens.length ? "known" : r.who;
    segments($v("qui"), [["near", tr("One voice", "Une voix")], ["known", tr("My voice", "Ma voix")], ["all", tr("Everyone", "Tout le monde")]], choisi, fixe("who"));
    $v("qui-note").textContent = etat.who_off === "slow" ? tr("This server's processor is too slow to leave the other voices out: it hears everyone.",
      "Le processeur de ce serveur est trop lent pour ignorer les autres voix\u00a0: il entend tout le monde.")
      : etat.who_off === "failed" && choisi !== "all" ? tr("The filter stopped twice, and it hears everyone: Monitor > Logs says why.",
        "Le filtre s'est arrêté deux fois, et il entend tout le monde\u00a0: Moniteur › Journal dit pourquoi.") + " " +
          (fixe("who") ? tr("Restart this server to try it again.", "Redémarre ce serveur pour le réessayer.") : tr("Choose again to try it again.", "Choisis de nouveau pour le réessayer."))
      : choisi === "near" ? tr("It follows the voice that starts the conversation and ignores the others. With a television on, record your voice instead.",
      "Il suit la voix qui commence la conversation et ignore les autres. Avec une télé allumée, enregistre plutôt ta voix.")
      : choisi === "all" ? tr("It hears the whole room, a television too.", "Il entend toute la pièce, la télé aussi.")
        : gens.length ? tr("It listens to the voices recorded here only, even with a television on.", "Il n'écoute que les voix enregistrées ici, même avec une télé allumée.")
          : VoixMoi.ouvert() ? "" : tr("No voice is recorded here yet: for now, it follows the voice that starts.", "Aucune voix n'est enregistrée ici\u00a0: en attendant, il suit celle qui commence.");
    $v("gens").hidden = choisi !== "known" || !gens.length;
    $v("gens-ligne").hidden = choisi !== "known" || VoixMoi.ouvert();
    const lignes = gens.map((p) => {
      const nom = esc(p.name), sur = effacer === `people:${p.id}`;
      return `<div class="vx-fichier"${sur ? " data-sur" : ""}><span class="vx-fichier__nom"><span>${nom}</span><span class="doux petit">${nf(p.s)}\u00a0s</span></span><span class="vx-fichier__actions">` +
        (sur ? `<span class="vx-fichier__sur">${tr("Remove it?", "L'effacer\u00a0?")}</span><button type="button" class="btn btn--doux btn--petit" data-garder>${tr("Cancel", "Annuler")}</button>` +
            `<button type="button" class="btn btn--accent btn--petit" data-oublier="${p.id}">${tr("Remove", "Effacer")}</button>`
          : `<button type="button" class="btn btn--icone btn--mini" data-ecouter="${p.id}" title="${tr("Hear it", "L'écouter")}" aria-label="${esc(tr(`Hear ${p.name}`, `Écouter ${p.name}`))}">${ic("jouer")}</button>` +
            `<button type="button" class="btn btn--icone btn--mini" data-demander="${p.id}" title="${tr("Remove it", "L'effacer")}" aria-label="${esc(tr(`Remove ${p.name}`, `Effacer ${p.name}`))}">${ic("corbeille")}</button>`) +
        "</span></div>";
    }).join("");
    if ($v("gens")._lignes !== lignes) $v("gens").innerHTML = $v("gens")._lignes = lignes;      // a button under a finger is not replaced
    VoixMoi.dessiner();
  }

  function dessinerTelechargement(manque, j) {
    const boite = $v("installer");
    boite.hidden = !j && !manque.length;
    if (boite.hidden) return;
    const vif = !!j;
    for (const [x, montre] of [["barre", vif], ["stop", vif], ["licences", !vif], ["accord-ligne", !vif], ["go", !vif]]) $v("inst-" + x).hidden = !montre;
    if (vif) {
      $v("inst-titre").textContent = tr("Downloading", "Téléchargement");
      $v("inst-taille").textContent = tr(`${mille(j.done)} of ${mille(j.total)}`, `${mille(j.done)} sur ${mille(j.total)}`);
      $v("inst-plein").style.width = `${j.total ? Math.min(100, 100 * j.done / j.total) : 0}%`;
      const quoi = {starting: tr("Starting", "Démarrage"), checking: tr("Checking what an earlier download left", "Contrôle de ce qu'a laissé un téléchargement précédent"),
                    extracting: tr("Opening the archive", "Ouverture de l'archive"),
                    retrying: tr("The connection was cut: trying again", "La connexion a été coupée\u00a0: nouvel essai")}[j.state];
      $v("inst-infos").innerHTML = morceaux([quoi || "", j.step ? tr(`File ${nf(j.step)} of ${nf(j.steps)}`, `Fichier ${nf(j.step)} sur ${nf(j.steps)}`) : "",
        j.speed ? tr(`${mille(j.speed)}/s`, `${mille(j.speed)}/s`) : "", j.left_s != null && j.left_s >= 1 ? tr(`${duree(j.left_s)} left`, `encore ${duree(j.left_s)}`) : ""]);
      $v("inst-note").hidden = true;
      return;
    }
    const bloque = etat.need.blocked;                // of them all at once: what two of them share is fetched once
    $v("inst-titre").textContent = tr("To download", "À télécharger");
    $v("inst-taille").textContent = mille(etat.need.download);
    $v("inst-infos").innerHTML = morceaux(manque.map((k) => `${nomElement(k)} (${mille(etat.items[k].plan.download)})`));
    $v("inst-licences").innerHTML = `<span class="im-installer__lib">${tr("Licenses:", "Licences\u00a0:")}</span>` +
      `<span class="morceaux--propres">${etat.need.licenses.map((x) => `<span class="morceau"><a href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(licence(x.name))}</a></span>`).join("")}</span>`;
    const derniere = etat.job && etat.job.state === "failed" ? etat.job.error : "";
    $v("inst-note").hidden = !bloque && !derniere;
    $v("inst-note").dataset.ton = "alerte";
    $v("inst-note").textContent = trServeur(bloque || derniere || "");
    $v("inst-accord-ligne").hidden = !!bloque;
    $v("inst-go").disabled = !!bloque || !$v("inst-accord").checked;
    $v("inst-go").title = bloque ? trServeur(bloque) : $v("inst-accord").checked ? "" : tr("Accept the licenses first", "Accepte d'abord les licences");
  }
  const duree = (s) => (s < 90 ? `${nf(s)}\u00a0s` : `${nf(Math.round(s / 60))}\u00a0min`);
  const licence = (n) => (n === "not stated by its authors" ? tr(n, "non précisée par ses auteurs") : n === "Python Software Foundation License" ? "Python" : n);

  function dessinerVoix() {
    const ls = langues(), boite = $v("voix");
    const cle = JSON.stringify([ls, ls.map((l) => moteurDe(etat.settings.voice[l]))]);
    if (boite._cle !== cle) {                        // the voices of each language, in the chosen model
      boite._cle = cle;
      boite.replaceChildren(...ls.map((l) => {
        const bloc = document.createElement("div"), moteur = moteurDe(etat.settings.voice[l]);
        bloc.className = "champ"; bloc.dataset.langue = l;
        bloc.innerHTML = `<span class="champ__libelle" id="lib-vx-voix-${l}"><span>${ls.length > 1 ? tr(`Voice in ${nomLangue(l)}`, `Voix en ${nomLangue(l)}`) : tr("Voice", "Voix")}</span> <output></output></span>` +
          `<div class="vx-voix" role="radiogroup" aria-labelledby="lib-vx-voix-${l}"></div>` +
          `<button type="button" class="btn btn--doux btn--petit vx-toutes" data-toutes></button><span class="vx-details morceaux--propres"></span>`;
        const grille = bloc.querySelector(".vx-voix");
        const liste = etat.voices.filter((v) => v.engine === moteur && v.languages.includes(l));
        liste.sort((a, b) => (b.native === l) - (a.native === l) || a.name.localeCompare(b.name));      // those recorded in it first
        for (const v of liste) {
          const b = document.createElement("button");
          b.type = "button"; b.className = "vx-une"; b.setAttribute("role", "radio"); b.dataset.voix = v.id; b.dataset.langue = l;
          b.innerHTML = `${ic("jouer", "ic ic--p vx-une__jouer")}<span class="vx-une__onde" aria-hidden="true"><i></i><i></i><i></i></span><span class="vx-une__nom">${esc(v.name)}</span>`;
          grille.appendChild(b);
        }
        bloc.querySelector("[data-toutes]").textContent = tr(`Show the ${liste.length} voices`, `Voir les ${liste.length} voix`);
        if (liste.length < 12) bloc.dataset.tout = "true";       // few enough for a phone
        return bloc;
      }));
    }
    for (const bloc of boite.children) {
      const l = bloc.dataset.langue, choisie = etat.settings.voice[l], v = etat.voices.find((x) => x.id === choisie) || {name: choisie, native: l, source: "", license: ""};
      for (const b of bloc.querySelectorAll("[data-voix]")) {
        b.setAttribute("aria-checked", String(b.dataset.voix === choisie));
        b.disabled = fixe("voice");
        const x = etat.voices.find((y) => y.id === b.dataset.voix);
        b.title = fixe("voice") ? tr("Set when the server was started", "Réglé au démarrage du serveur") : `${tr("Hear and choose", "Écouter et choisir")} ${x ? x.name : ""}`;
      }
      bloc.querySelector("output").textContent = v.name;
      bloc.querySelector(".vx-details").innerHTML = morceaux([surCarte(moteurDe(choisie)) ? tr(`its first language: ${nomLangue(v.native)}`, `sa première langue\u00a0: ${nomLangue(v.native)}`)
        : tr(`recorded in ${nomLangue(v.native)}`, `enregistrée en ${nomLangue(v.native)}`), v.source]) +
        `<span class="morceau">${v.license_url ? `<a href="${esc(v.license_url)}" target="_blank" rel="noopener noreferrer">${esc(licence(v.license))}</a>` : ""}</span>` +
        (v.commercial === false ? `<span class="morceau">${tr("no commercial use", "pas d'usage commercial")}</span>` : "");
    }
    marquerSon();
    // the voice's model, when a language has several
    const moteurs = [...new Set(etat.voices.filter((v) => ls.some((l) => v.languages.includes(l))).map((v) => v.engine))];
    $v("modele-champ").hidden = moteurs.length < 2;
    if (moteurs.length > 1) {
      const m = moteurDe(etat.settings.voice[ls[0]]);
      segments($v("modele"), moteurs.map((x) => [x, MODELES[x][1](), surCarte(x) && !etat.cards.length ? tr("It needs a card, and this server has none for it", "Il lui faut une carte, et ce serveur n'en a pas pour lui") : ""]), m, fixe("voice"));
      $v("modele-note").textContent = MODELES[m][2]();
    }
  }

  // why it listens, or speaks, where it does: the server gives a code and its figures
  function raison(p, parle = false) {
    const g = (m) => `${nf(m / 1024, 1)}\u00a0${tr("GB", "Go")}`;
    const place = p.need_mib != null && p.free_mib != null ? tr(` (${g(p.need_mib)} needed, ${g(p.free_mib)} free)`, ` (il faut ${g(p.need_mib)}, il y a ${g(p.free_mib)})`) : "";
    return {
      free_card: () => tr("this card is free: the model does not use it", "cette carte est libre\u00a0: le modèle ne s'en sert pas"),
      cpu: () => (etat.cards.length && etat.cards.every((c) => c.chat) ? tr("the cards are kept for the model", "les cartes sont gardées pour le modèle") : ""),
      forced_cpu: () => tr("as you chose", "comme tu l'as choisi"), forced_card: () => tr("as you chose", "comme tu l'as choisi"),
      forced_chat_card: () => tr(`as you chose; the model writes up to ${nf((p.chat_cost || 0) * 100)}% slower while it ${parle ? "speaks" : "listens"}`,
        `comme tu l'as choisi\u00a0; le modèle écrit jusqu'à ${nf((p.chat_cost || 0) * 100)}\u00a0% moins vite pendant qu'elle ${parle ? "parle" : "écoute"}`),
      cpu_only: () => tr("this one runs on the processor only", "celle-ci ne tourne que sur le processeur"),
      no_cpu: () => tr("it needs a card: on the processor it would be too slow", "il lui faut une carte\u00a0: sur le processeur, elle serait trop lente"),
      no_room: () => tr(`not enough room on this card${place}`, `pas assez de place sur cette carte${place}`),
      no_card: () => tr("this card is not in the machine", "cette carte n'est pas dans la machine"),
      no_free_card: () => tr("no card is free of the model", "aucune carte n'est libre du modèle"),
      missing: () => tr("to download", "à télécharger"),
      failed: () => tr("it stopped on its card", "elle s'est arrêtée sur sa carte"),
      no_ram: () => tr(`not enough memory in this machine${place}`, `pas assez de mémoire dans cette machine${place}`),
    }[p.reason]?.() ?? p.reason;
  }
  const phrase = (t, noms) => { const x = String(t || "").trim(); if (!x) return "";
    // (v0.16) a name the page knows (the model, the file, the voice it acts on) keeps the case the server wrote it in
    const nom = [].concat(noms || []).some((n) => n && x.startsWith(n));
    return (nom ? x : x[0].toUpperCase() + x.slice(1)) + (/[.!?…]$/.test(x) ? "" : "."); };
  const ou = (p) => (p.where === "cpu" ? tr("on the processor", "sur le processeur") : p.where ? tr(`on card ${p.card}`, `sur la carte ${p.card}`) : "");

  function dessinerDetail() {
    const r = etat.settings, p = etat.places.ear, v = etat.places.voice[langues()[0]];
    const tourne = etat.running, vive = tourne.ear || tourne.listen || tourne.voices.length, n = etat.sessions;
    // its program stopped on a card: none is tried again before someone asks for it, with this button (its place set again, to the same)
    const panne = (x) => {
      if (!x) return "";
      const nom = MODELES[x.engine] ? MODELES[x.engine][0]() : oreille(x.engine);
      return tr(`${nom} stopped on card ${x.card}: Monitor > Logs says why`, `${nom} s'est arrêté sur la carte ${x.card}\u00a0: Moniteur › Journal dit pourquoi`);
    };
    const reessayer = (x, cle) => (x && !fixe(cle) ? `<button type="button" class="btn btn--doux btn--petit" data-reessayer="${cle}">${tr("Try the card again", "Réessayer la carte")}</button>` : "");
    const refusee = !p.extra ? "" : p.extra.failed ? panne(p.extra.failed) : tr(`Card ${p.extra.card} has no room for it.`, `La carte ${p.extra.card} n'a pas la place pour elle.`);
    const nomVoix = (id) => (etat.voices.find((x) => x.id === id) || {name: id}).name, e = v.extra || {};
    const relais = e.instead_of ? tr(`${nomVoix(e.voice)} speaks for ${nomVoix(e.instead_of)}${e.failed ? "" : `: ${raison({...e, reason: e.refused})}`}`,
      `${nomVoix(e.voice)} remplace ${nomVoix(e.instead_of)}${e.failed ? "" : `\u00a0: ${raison({...e, reason: e.refused})}`}`) : "";
    const lignes = [
      [tr("Ear in use", "Oreille en service"), [oreille(p.engine), ou(p)], [p.extra && p.extra.failed ? "" : raison(p), refusee], reessayer(p.extra && p.extra.failed, "ear_place")],
      [tr("Voice in use", "Voix en service"), [MODELES[v.engine][0](), ou(v)], [v.where && !surCarte(v.engine) ? "" : raison(v, true), relais, panne(e.failed)], reessayer(e.failed, "voice_place")],
      [tr("In memory", "En mémoire"), vive ? [tr("yes", "oui"), n ? trN(n, "1 conversation open", `${n} conversations open`, "1 conversation ouverte", `${n} conversations ouvertes`) : ""]
        : [tr("no, a conversation loads them", "non, une conversation les charge")], [], ""],
    ].map(([k, x, notes, bouton]) => `<dt>${esc(k)}</dt><dd><span class="morceaux--propres">${morceaux(x)}</span>` +
      `${notes.filter((y) => y).map((y) => `<span class="doux petit">${esc(phrase(y, etat.voices.map((x) => x.name)))}</span>`).join("")}${bouton}</dd>`).join("");
    if ($v("ou")._lignes !== lignes) $v("ou").innerHTML = $v("ou")._lignes = lignes;      // a button under a finger is not replaced
    const choixOreille = $v("oreille"), aRefaire = JSON.stringify([etat.ears, etat.items]);
    if (choixOreille._cle !== aRefaire) {
      choixOreille._cle = aRefaire;
      choixOreille.replaceChildren(option("auto", tr("Automatic", "Automatique")), ...etat.ears.map((e) => option(e.id, e.label)));
      const absentes = etat.ears.map((e) => [e, etat.items[`ear:${e.id}`]]).filter(([, i]) => !i.installed);      // under the list: inside, it is cut
      $v("oreille-note").innerHTML = morceaux(absentes.map(([e, i]) => tr(`${e.label}: ${mille(i.plan.download)} to download`, `${e.label}\u00a0: ${mille(i.plan.download)} à télécharger`)));
    }
    choixOreille.value = r.ear; choixOreille.disabled = fixe("ear");
    const moteur = moteurDe(r.voice[langues()[0]]);
    lieux($v("lieu"), "ear_place");
    lieux($v("lieu-voix"), "voice_place");
    $v("lieu-voix-champ").hidden = !surCarte(moteur);          // Pocket speaks on the processor only
    $v("ton-champ").hidden = moteur !== "qwen3-1.7b";
    if (document.activeElement !== $v("ton")) $v("ton").value = r.voice_style ?? "";
    $v("ton").disabled = fixe("voice_style");
    const style = $v("style");
    style.placeholder = Voix.consigneDe(r.language === "auto" ? LANGUE : r.language);
    if (document.activeElement !== style) style.value = r.style ?? "";
    style.disabled = fixe("style");
    $v("style-ligne").hidden = r.style == null || fixe("style");
    dessinerFichiers();
  }

  function lieux(choix, cle) {                       // automatic, the processor (a voice of a card does not run there), each card with its room
    const r = etat.settings, neuf = JSON.stringify([etat.cards, r[cle]]);
    if (choix._cle !== neuf) {
      choix._cle = neuf;
      choix.replaceChildren(option("auto", tr("Automatic, from what is free", "Automatique, là où c'est libre")), ...(cle === "ear_place" || r[cle] === "cpu" ? [option("cpu", tr("Processor", "Processeur"))] : []),
        ...etat.cards.map((c) => {
          const go = Math.round(c.free_mib / 102.4) / 10, en = `Card ${c.index}${c.chat ? " (the model)" : ""}, ${nf(go, 1)} GB free`;   // (v0.16) the word agrees with the figure shown
          return option(`card:${c.index}`, trN(go, en, en, `Carte ${c.index}${c.chat ? " (modèle)" : ""}, ${nf(go, 1)}\u00a0Go libre`, `Carte ${c.index}${c.chat ? " (modèle)" : ""}, ${nf(go, 1)}\u00a0Go libres`));
        }));
      if (r[cle].startsWith("card:") && !etat.cards.some((c) => `card:${c.index}` === r[cle])) choix.append(option(r[cle], tr(`Card ${r[cle].slice(5)}`, `Carte ${r[cle].slice(5)}`)));
    }
    choix.value = r[cle]; choix.disabled = fixe(cle);
  }

  function dessinerFichiers() {
    // the voices of a card are not offered to a server that has none for them
    const liste = Object.entries(etat.items).filter(([k, i]) => i.installed || etat.cards.length || !surCarte(k.slice(6)) || !k.startsWith("voice:"));
    const j = etat.job && !etat.job.finished ? etat.job : null;
    $v("fichiers").innerHTML = liste.map(([k, i]) => {
      const ici = i.installed;
      const bouton = effacer === k ? `<span class="vx-fichier__sur">${tr("Remove it?", "L'effacer\u00a0?")}</span><button type="button" class="btn btn--doux btn--petit" data-garder>${tr("Cancel", "Annuler")}</button>` +
          `<button type="button" class="btn btn--accent btn--petit" data-effacer="${k}">${tr("Remove", "Effacer")}</button>`
        : ici ? `<button type="button" class="btn btn--icone btn--mini" data-demander="${k}" title="${tr("Remove its files", "Effacer ses fichiers")}" aria-label="${esc(tr(`Remove ${nomElement(k)}`, `Effacer ${nomElement(k)}`))}"${j ? " disabled" : ""}>${ic("corbeille")}</button>`
          : `<button type="button" class="btn btn--doux btn--petit" data-prendre="${k}"${j || (i.plan && i.plan.blocked) ? " disabled" : ""}${i.plan && i.plan.blocked ? ` title="${esc(trServeur(i.plan.blocked))}"` : ""}>${tr("Download", "Télécharger")}</button>`;
      return `<div class="vx-fichier"${effacer === k ? " data-sur" : ""}><span class="vx-fichier__nom"><span>${esc(nomElement(k))}</span><span class="doux petit">${mille(ici ? i.bytes : i.plan ? i.plan.download : i.bytes)}${ici ? "" : tr(", not here", ", pas encore là")}</span></span>` +
        `<span class="vx-fichier__actions">${bouton}</span></div>`;
    }).join("");
  }

  // ------------------------------------------------------------------------------------------------------ the downloads
  async function telecharger(elements) {
    $v("inst-go").disabled = true;
    try {
      const j = await (await appeler("api/voice/install", {items: elements, accept: true})).json();
      if (etat) etat.job = j;
      travail = j.state;
      $v("inst-accord").checked = false;
    } catch (e) { annonce("erreur", tr("The download could not start", "Le téléchargement n'a pas pu démarrer"), raisonDe(e), 9000); }
    lire();
  }
  function planifier() {                             // read again: every second while something downloads
    clearTimeout(minuterie);
    const j = etat && etat.job, vif = j && !j.finished;
    if (travail && j && j.finished) {
      if (j.state === "done") annonce("succes", tr("The voice's files are here", "Les fichiers de la voix sont là"), etat.needs.length ? "" : tr("You can talk to the model.", "Tu peux parler au modèle."), 8000);
      else if (j.state === "failed") annonce("erreur", tr("The download failed", "Le téléchargement a échoué"), trServeur(j.error || ""), 12000);
      else if (j.state === "cancelled") annonce("info", tr("The download was stopped", "Le téléchargement a été arrêté"), "", 6000);
    }
    travail = vif ? j.state : null;
    if (vif && Apropos.ouvert()) minuterie = setTimeout(lire, document.hidden ? 4000 : 1000);
  }

  // ------------------------------------------------------------------------------------------------------------- the page
  function montrer() { if (Voix.serveur() || etat) lire(); }
  function releve(m) {                                // each reading of /metrics: the state again when it has changed
    const v = m && m.voice;
    if (!v) { if (etat) { etat = null; echec = ""; dessiner(); } revLue = null; return; }
    // (v0.16) once at the start too, the window closed: its Voice line is then in the column when it opens (it came a moment after)
    if (v.rev !== revLue) { revLue = v.rev; if (Apropos.ouvert() || !etat) lire(); }
  }
  function brancherPage() {
    $v("on").onclick = () => {
      const veut = !etat.settings.on;
      // turned on for the first time: the language of the page, whose voices alone are then asked for
      changer({on: veut, ...(veut && !etat.kept.includes("language") && !fixe("language") && etat.languages.some((l) => l.id === LANGUE) ? {language: LANGUE} : {})});
    };
    $v("langue").onclick = (e) => { const b = e.target.closest("[data-v]"); if (b && b.dataset.v !== etat.settings.language) { taire(); changer({language: b.dataset.v}); } };
    $v("voix").onclick = (e) => {
      const toutes = e.target.closest("[data-toutes]"), b = e.target.closest("[data-voix]");
      if (toutes) { toutes.closest(".champ").dataset.tout = "true"; return; }
      if (!b) return;
      const l = b.dataset.langue, v = b.dataset.voix;
      if ((etat.items[elementDe(v, l)] || {}).installed) ecouter(v, l);
      if (etat.settings.voice[l] !== v) changer({voice: {[l]: v}});
    };
    $v("modele").onclick = (e) => {
      const b = e.target.closest("[data-v]");
      if (!b) return;
      const neuf = {};
      for (const l of langues()) {                   // the same voice in the other model when it has it, else its first one
        const meme = `${b.dataset.v}:${etat.settings.voice[l].split(":")[1]}`;
        const v = etat.voices.some((x) => x.id === meme && x.languages.includes(l)) ? meme : etat.first_voices[b.dataset.v][l];
        if (v && etat.settings.voice[l] !== v) neuf[l] = v;
      }
      if (Object.keys(neuf).length) { taire(); changer({voice: neuf}); }
    };
    $v("qui").onclick = (e) => {
      const b = e.target.closest("[data-v]");
      if (!b) return;
      if (b.dataset.v === "known" && !etat.people.length) { enregistrer(); return; }
      if (VoixMoi.ouvert()) VoixMoi.fermer();
      if (b.dataset.v !== etat.settings.who || etat.who_off) changer({who: b.dataset.v}); else dessiner();
    };
    $v("gens-plus").onclick = enregistrer;
    $v("gens").onclick = async (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.ecouter) { entendre(b.dataset.ecouter); return; }
      effacer = b.dataset.demander ? `people:${b.dataset.demander}` : null;
      if (b.dataset.oublier) {
        taire();
        try { etat = await (await appeler("api/voice/people/remove", {id: b.dataset.oublier})).json(); vu = ++numero; } catch (err) { annonce("erreur", tr("It could not be removed", "Impossible de l'effacer"), raisonDe(err), 8000); }
      }
      dessiner();
    };
    $v("parler").onclick = (e) => { const b = e.target.closest("[data-v]"); if (b && (b.dataset.v === "libre") !== etat.settings.hands_free) changer({hands_free: b.dataset.v === "libre"}); };
    $v("patience").oninput = () => { $v("o-patience").textContent = `${nf(+$v("patience").value, 1)}\u00a0s`; };
    $v("patience").onchange = () => changer({patience: +$v("patience").value});
    $v("pense").onclick = () => changer({thinking: !etat.settings.thinking});
    $v("oreille").onchange = () => changer({ear: $v("oreille").value});
    $v("lieu").onchange = () => changer({ear_place: $v("lieu").value});
    $v("lieu-voix").onchange = () => changer({voice_place: $v("lieu-voix").value});
    $v("ou").onclick = (e) => { const b = e.target.closest("[data-reessayer]"); if (b) { b.disabled = true; changer({[b.dataset.reessayer]: etat.settings[b.dataset.reessayer]}); } };
    $v("ton").onchange = () => changer({voice_style: $v("ton").value.trim() || null});
    $v("style").onchange = () => { const t = $v("style").value.trim(); changer({style: t || null}); };
    $v("style-defaut").onclick = () => { $v("style").value = ""; changer({style: null}); };
    $v("inst-accord").onchange = dessiner;
    $v("inst-go").onclick = () => telecharger(etat.needs);
    $v("inst-stop").onclick = async () => {
      $v("inst-stop").disabled = true;
      try { await appeler("api/voice/install/cancel", {}); } catch (e) { annonce("erreur", tr("The download could not be stopped", "Impossible d'arrêter le téléchargement"), raisonDe(e), 6000); }
      $v("inst-stop").disabled = false;
      lire();
    };
    $v("fichiers").onclick = async (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.demander) { effacer = b.dataset.demander; dessinerFichiers(); } else if ("garder" in b.dataset) { effacer = null; dessinerFichiers(); } else if (b.dataset.prendre) {
        // its license is beside its name in the list above when it is one the settings need; here it is said before the download
        const i = etat.items[b.dataset.prendre];
        annonce("info", nomElement(b.dataset.prendre), tr(`License: ${i.plan.licenses.map((x) => licence(x.name)).join(", ")}.`, `Licence\u00a0: ${i.plan.licenses.map((x) => licence(x.name)).join(", ")}.`), 15000,
                {libelle: tr("Accept and download", "Accepter et télécharger"), dessous: true, faire: () => telecharger([b.dataset.prendre])});
      } else if (b.dataset.effacer) {
        const k = b.dataset.effacer;
        effacer = null;
        try { etat = await (await appeler("api/voice/remove", {item: k})).json(); vu = ++numero; } catch (err) { annonce("erreur", tr("It could not be removed", "Impossible de l'effacer"), raisonDe(err), 8000); }
        dessiner();
      }
    };
    $v("essayer").onclick = () => {
      if (VoixMoi.active()) { VoixMoi.occupe(); return; }
      const non = Voix.empechement();
      if (non) { non.action.faire(); return; }
      montrerVue("discussion"); Voix.ouvrir();
    };
    $v("https").onclick = () => changer({https: !etat.door.on});
  }
  return {montrer, releve, brancherPage, quitter: () => { taire(); VoixMoi.quitter(); }, inviter, maVoix};
})();
