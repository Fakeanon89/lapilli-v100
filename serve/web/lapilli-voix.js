// Lapilli (v0.14): talk to the model and hear it answer (Chat's microphone button).
//
// The server listens and speaks (GET api/voice/ws, serve/voice_session.py says what goes through it); this page leads. What was
// said becomes a message of the conversation like a typed one, the answer is asked and streamed as always, and its words go back
// to the server as they are written, to be said: read and heard at once. Here: the microphone and the loudspeaker (their work is
// on the audio thread, lapilli-voix-son.js), who speaks, and the orb.
//
// Two things make it a conversation:
//  - who speaks is heard at once: the voice is held the moment someone speaks; it goes on if it was a noise, and is dropped with
//    what was still being written if it was words;
//  - a sentence that goes on is one message: someone who speaks again before they heard the answer (or just its first second) had
//    not finished; their words join their message and the answer starts again.
// And a link that breaks (a Wi-Fi that stalls closes nothing, and a browser may take minutes to know it) is opened again: the same voice is
// listened to, and the answer goes on from the sentence that was cut.
"use strict";

const Voix = (() => {
  const RATE = 24000;
  const REPRISE_S = 1.0;                             // an answer heard for less than this was not listened to: the sentence goes on
  const MUET_MS = 10000, RENOUER_MS = 30000;         // the server says something every four seconds: silent for this long, the link is dead;
                                                     // how long another one is tried
  let serveur = null;                                // what /metrics says: {on, rev, sessions}; null: this server has no voice
  let choix = {thinking: false, style: null, hands_free: true, language: "auto"};   // its settings, read when a conversation opens
  let s = null;                                      // the conversation under way

  // ---------------------------------------------------------------------------------------------------- what the page shows
  const ETATS = {
    prepare: ["Getting ready…", "Je me prépare…"],
    renoue: ["Reconnecting…", "Je me reconnecte…"],
    ecoute: ["I'm listening", "Je t'écoute"],
    ecouteSeul: ["I'm listening to you only", "Je n'écoute que toi"],
    appuie: ["Hold the orb, or the space bar, to talk", "Garde l'orbe appuyé, ou la barre d'espace, pour parler"],
    appuieDoigt: ["Hold the orb to talk", "Garde l'orbe appuyé pour parler"],
    entend: ["I hear you", "Je t'entends"],
    comprend: ["One moment…", "Un instant…"],
    reflechit: ["Thinking…", "Je réfléchis…"],
    parle: ["Tap the orb to interrupt", "Touche l'orbe pour m'interrompre"],
    coupe: ["Microphone off", "Micro coupé"],
  };
  function poser(etat) {
    if (!s) return;
    s.etat = etat;
    $("voix").dataset.etat = etat;
    const t = tr(...(ETATS[etat === "appuie" && estTactile() ? "appuieDoigt" : etat === "ecoute" && s.seul ? "ecouteSeul" : etat === "prepare" && s.fil ? "renoue" : etat]));
    if ($("voix-etat").textContent !== t) $("voix-etat").textContent = t;
  }
  function repos() {                                 // the state when nobody speaks
    if (!s) return;
    const r = s.rep;
    poser(!s.pret ? "prepare" : s.parole ? "entend" : r && r.debute && !r.finie ? "parle" : r ? "reflechit" : s.coupe ? "coupe" : s.tient ? "appuie" : "ecoute");
  }

  // ------------------------------------------------------------------------------------------------------ the connection
  const dire = (type, x = {}) => { if (s && s.pret && s.ws.readyState === 1) s.ws.send(JSON.stringify({type, ...x})); };

  /** Why this page cannot have the microphone, or null: browsers give it to a secure page only. */
  function empechement() {
    if (window.isSecureContext && navigator.mediaDevices && window.AudioWorkletNode) return null;
    if (window.isSecureContext) return {titre: tr("No microphone here", "Pas de micro ici"), texte: tr("This browser cannot record sound.", "Ce navigateur ne sait pas enregistrer le son.")};
    return {titre: tr("The microphone needs a secure page", "Le micro demande une page sécurisée"),
            texte: tr("One click opens the same page by https. Your browser warns once: that is expected.", "Un clic ouvre la même page en https. Ton navigateur avertira une fois\u00a0: c'est normal."),
            detail: tr("Browsers give the microphone to https pages only. This button opens the same page by https; your browser warns once, because this server made its certificate itself.",
                       "Les navigateurs ne donnent le micro qu'aux pages en https. Ce bouton ouvre la même page en https\u00a0; ton navigateur avertira une fois, car ce serveur a fait son certificat lui-même.") +
              (Partage.actif() ? "" : " " + tr("The conversations kept in this browser stay at the http address.", "Les conversations gardées dans ce navigateur restent à l'adresse en http.")),
            action: {libelle: tr("Open it by https", "Ouvrir en https"), faire: versHttps}};
  }
  /** This page by https, at the same address; the server is asked to answer it when it does not yet. */
  async function versHttps() {
    try {
      if (!(serveur && serveur.https)) {
        const r = await fetch("api/voice", {method: "POST", headers: entetes(true), body: JSON.stringify({https: true})});
        if (!r.ok) throw await refus(r);
      }
      location.href = `https://${location.host}/#sure/${LANGUE}/${document.documentElement.dataset.theme === "dark" ? "dark" : "light"}`;
    } catch (e) { annonce("erreur", tr("https could not be turned on", "Impossible d'allumer https"), trServeur(String(e.message || e)), 9000); }
  }

  function refusMicro(e) {
    if (e.name === "NotAllowedError" || e.name === "SecurityError")
      return tr("The browser refused the microphone: allow it for this page, beside its address.", "Le navigateur a refusé le micro\u00a0: autorise-le pour cette page, à côté de son adresse.");
    if (e.name === "NotFoundError" || e.name === "OverconstrainedError") return tr("No microphone was found on this device.", "Aucun micro n'a été trouvé sur cet appareil.");
    if (e.name === "NotReadableError") return tr("Another program is using the microphone.", "Un autre programme se sert du micro.");
    return String(e.message || e);
  }

  /** What is asked of the microphone, for a conversation and for a voice that is recorded (tous: false). Not the browser's own gain when
   *  one voice is listened to: it turns a television up, by 15 to 20 dB in Chromium (measured), each time that voice is silent. */
  const prise = (tous = false) => ({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: tous, channelCount: 1}});

  async function ouvrir() {
    if (s) return;
    if (VoixMoi.active()) { VoixMoi.occupe(); return; }
    const non = empechement();
    if (non) { annonce("alerte", non.titre, non.texte, 0, non.action || null); return; }
    const moi = s = {ws: null, pret: false, etat: "prepare", coupe: false, parole: false, tenu: false, tient: false, appui: false, id: 0, rep: null,
                     niveau: 0, mesures: {}, flux: null, micro: null, voix: null, ctx: null, veille: null, avant: [], relache: 0, attente: [],
                     fil: "", liens: 0, signe: 0, coup: 0, depuis: 0, rompu: 0, essais: 0};
    $("saisie-form").hidden = true;
    $("voix").hidden = false;
    $("voix-micro").setAttribute("aria-pressed", "false");
    $("voix-micro-ic").setAttribute("href", `${ICONES}#i-micro`);
    repos();
    Orbe.tourner();
    try {
      // the audio context first, while this is still the user's click (a browser starts sound on a gesture only); ONE for the microphone
      // and the voice, at the machine's rate: the browser then takes the one out of the other (lapilli-voix-son.js)
      const ctx = moi.ctx = new AudioContext({latencyHint: "interactive"});
      ctx.resume();
      const module = ctx.audioWorklet.addModule("web/lapilli-voix-son.js");
      module.catch(() => {});
      const r = await fetch("api/voice", {headers: entetes()});
      if (!r.ok) throw await refus(r);
      choix = {...choix, ...((await r.json()).settings || {})};
      moi.tient = choix.hands_free === false;
      moi.flux = await navigator.mediaDevices.getUserMedia(prise(!choix.who || choix.who === "all"));
      await module;
      if (s !== moi) { lacher(moi); return; }       // closed meanwhile
      moi.voix = new AudioWorkletNode(ctx, "lapilli-voix", {numberOfInputs: 0, outputChannelCount: [1]});
      moi.voix.port.onmessage = ({data}) => { if (s === moi) joue(data); };
      moi.voix.connect(ctx.destination);
      moi.micro = new AudioWorkletNode(ctx, "lapilli-micro", {outputChannelCount: [1], channelCount: 1, channelCountMode: "explicit"});
      moi.micro.port.onmessage = ({data}) => { if (s === moi) entendu(data); };
      ctx.createMediaStreamSource(moi.flux).connect(moi.micro);
      moi.micro.connect(ctx.destination);           // it plays nothing: connected, so that every browser runs it
      for (const p of moi.flux.getAudioTracks()) p.onended = () => { if (s === moi) fermer(tr("The microphone was unplugged.", "Le micro a été débranché.")); };
      brancher(moi);
      veiller();
    } catch (e) {
      if (s === moi) fermer(refusMicro(e)); else lacher(moi);
    }
  }

  /** A phone's screen stays on while one talks, and again when one comes back to the page: leaving it gives that up; its sound too,
   *  which a call or another app may have stopped. */
  function veiller() {
    const moi = s;
    if (moi && moi.ctx && moi.ctx.state !== "running" && document.visibilityState === "visible") moi.ctx.resume().catch(() => {});
    if (moi && navigator.wakeLock && document.visibilityState === "visible") navigator.wakeLock.request("screen").then((v) => { if (s === moi) moi.veille = v; else v.release(); }).catch(() => {});
  }

  /** The same conversation over plain requests (serve/voice_http.py): Safari refuses a WebSocket to a certificate that it has just let the
   *  page have, and some proxies refuse them all. What is needed of a WebSocket, under the same names. */
  function parRequetes(debut) {
    const l = {readyState: 0, onmessage: null, onclose: null}, c = new AbortController(), T = 84, B = 66, P = 80, C = 67, V = 86;
    let id = "", file = [], enVol = false;
    const trame = (sorte, x) => {
      const d = typeof x === "string" ? new TextEncoder().encode(x) : new Uint8Array(x), t = new Uint8Array(5 + d.length);
      t[0] = sorte; new DataView(t.buffer).setUint32(1, d.length, true); t.set(d, 5);
      return t;
    };
    const poster = (corps, plus = {}) => fetch(`api/voice/talk/${id}`, {method: "POST", headers: entetes(), body: corps, ...plus});
    const fin = (code = 1006) => { if (l.readyState === 3) return; l.readyState = 3; c.abort(); if (l.onclose) l.onclose({code}); };
    async function pousser() {                       // one request at a time, with all that waits
      if (enVol) return;
      enVol = true;
      while (file.length && l.readyState === 1) {
        try { if (!(await poster(new Blob(file.splice(0)))).ok) fin(); } catch (e) { fin(); }
      }
      enVol = false;
    }
    l.send = (x) => { file.push(trame(typeof x === "string" ? T : B, x)); pousser(); };
    l.close = (code) => {
      if (l.readyState === 1 && code !== REVIENT) poster(trame(C, ""), {keepalive: true}).catch(() => {});
      l.readyState = 3;
      c.abort();
    };
    (async () => {
      const r = await fetch("api/voice/talk", {method: "POST", headers: entetes(true), body: JSON.stringify(debut), signal: c.signal});
      if (!r.ok) { fin(r.status === 401 || r.status === 403 ? 1008 : 1006); return; }
      const lecteur = r.body.getReader();
      let reste = new Uint8Array(0);
      for (let m = await lecteur.read(); !m.done; m = await lecteur.read()) {
        const tout = new Uint8Array(reste.length + m.value.length);
        tout.set(reste); tout.set(m.value, reste.length);
        let i = 0;
        for (let n; i + 5 <= tout.length && i + 5 + (n = new DataView(tout.buffer).getUint32(i + 1, true)) <= tout.length; i += 5 + n) {
          const sorte = tout[i], d = tout.slice(i + 5, i + 5 + n);
          if (l.readyState === 3) return;
          if (sorte === V) continue;                 // nothing: it pushed out what was before it
          if (sorte === P) { file.push(trame(P, "")); pousser(); }
          else if (sorte === C) { fin(new DataView(d.buffer).getUint16(0, true)); return; }
          else if (!id) { id = JSON.parse(new TextDecoder().decode(d)).id; l.readyState = 1; pousser(); }
          else l.onmessage({data: sorte === T ? new TextDecoder().decode(d) : d.buffer});
        }
        reste = tout.slice(i);
      }
      fin();
    })().catch(() => fin());
    return l;
  }

  const REVIENT = 4000;                              // what a dead link is closed with: the server keeps the voice it was listening to
  function brancher(moi) {
    const debut = {type: "start", key: memoire.lire("cle", "") || undefined, hold: moi.tient, tongue: moi.langue || LANGUE, after: moi.fil || undefined};
    moi.signe = performance.now();
    const u = new URL("api/voice/ws", location.href);
    u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
    u.hash = "";
    const recevoir = ({data}) => {
      if (s !== moi) return;
      moi.signe = performance.now();
      if (typeof data === "string") recu(JSON.parse(data));
      else {
        const id = new DataView(data).getUint32(0, true);
        if (moi.rep && id === moi.rep.id) { const son = data.slice(8); moi.rep.recu += son.byteLength / 2 / RATE; moi.voix.port.postMessage({id, son}, [son]); }
      }
    };
    const finir = (e) => {
      if (s !== moi) return;
      if (moi.fil && !moi.adieu && e.code !== 1008) renouer(moi);
      else fermer(moi.adieu || (e.code === 1008 ? tr("The server refused: check the API key (About > Page settings).", "Le serveur a refusé\u00a0: vérifie la clé d'API (À propos › Réglages de la page).")
        : tr("The connection to the server was lost.", "La connexion avec le serveur a été perdue.")));
    };
    let ouverte = false;
    const secours = () => { if (s !== moi || moi.ws !== ws) return; Object.assign(moi.ws = parRequetes(debut), {onmessage: recevoir, onclose: finir}); };
    let ws = null;
    try { ws = moi.ws = new WebSocket(u.href); } catch (e) { secours(); return; }
    ws.binaryType = "arraybuffer";
    ws.onopen = () => { ouverte = true; ws.send(JSON.stringify(debut)); };
    ws.onmessage = recevoir;
    ws.onclose = (e) => (ouverte ? finir(e) : secours());      // refused before it was open
  }

  function delier(x, code) {
    if (!x.ws) return;
    x.ws.onclose = x.ws.onmessage = null;
    try { if (code) x.ws.close(code); else x.ws.close(); } catch (e) { /* closed already */ }
  }
  /** The link broke, or says nothing any more: another one, and the conversation goes on. */
  function renouer(moi) {
    const t = performance.now();
    if (!moi.rompu || (moi.pret && t - moi.depuis > 2 * MUET_MS)) { moi.rompu = t; moi.essais = 0; }      // (the last one had held)
    delier(moi, REVIENT);
    moi.pret = moi.parole = false;
    moi.signe = t;
    if (t - moi.rompu > RENOUER_MS) { fermer(tr("The connection to the server was lost.", "La connexion avec le serveur a été perdue.")); return; }
    reprendre();                                     // what had come of the answer is heard
    setTimeout(() => { if (s === moi) brancher(moi); }, Math.min(3000, 400 * moi.essais++));
  }
  /** The new link is there: it says the rest of the answer, from the sentence that was cut. */
  function redire() {
    const r = s.rep, p = r && r.phrases[r.phrases.length - 1];
    if (!r) return;
    if (r.joue) dire("playing", {on: true, late: retard()});
    if (r.dite) return;                              // all its sound had come
    if (p && !p.entiere) r.phrases.pop();
    r.id = ++s.id;                                   // its sound is counted anew, after what had come
    r.base = r.recu;
    dire("say", {id: r.id, text: r.texte.slice(p ? p.ou + (p.entiere ? p.texte.length : 0) : 0)});
    if (r.ecrite) dire("said", {id: r.id});
  }

  function lacher(x) {
    if (x.flux) for (const p of x.flux.getTracks()) { p.onended = null; p.stop(); }
    delier(x);
    if (x.ctx) x.ctx.close().catch(() => {});
    if (x.veille) x.veille.release().catch(() => {});
  }

  /** End the conversation by voice and give the keyboard back; what was being written goes on. pourquoi: said when it was not asked. */
  function fermer(pourquoi = "") {
    if (!s) return;
    const x = s;
    s = null;
    lacher(x);
    Orbe.arreter();
    autre(false);
    $("voix").hidden = true;
    $("saisie-form").hidden = false;
    ajusterSaisie();
    if (vue === "discussion" && !estTactile()) $("saisie").focus();
    if (pourquoi) annonce("erreur", tr("The voice conversation ended", "La conversation à voix haute s'est arrêtée"), pourquoi, 9000);
  }

  // --------------------------------------------------------------------------------------------------- what the server says
  const CODES = {
    off: () => tr("The voice mode is off: turn it on in About > Voice.", "Le mode vocal est éteint\u00a0: allume-le dans À propos › Voix."),
    busy: () => tr("Too many voice conversations are open on this server already.", "Trop de conversations à voix haute sont déjà ouvertes sur ce serveur."),
    voices: () => tr("Other voices are speaking already: try again in a moment.", "D'autres voix parlent déjà\u00a0: réessaie dans un instant."),
    missing: () => tr("Some of the voice's files are not here yet: download them in About > Voice.", "Il manque des fichiers pour la voix\u00a0: télécharge-les dans À propos › Voix."),
    no_ram: () => tr("This machine is short of memory for the voice.", "Cette machine manque de mémoire pour la voix."),
    no_room: () => tr("The card set for the ear has no room left.", "La carte choisie pour l'oreille n'a plus assez de place."),
    https: () => tr("This server cannot answer https.", "Ce serveur ne sait pas répondre en https."),
    no_free_card: () => tr("Every card holds the model: choose the processor for the ear in About > Voice.", "Toutes les cartes tiennent le modèle\u00a0: choisis le processeur pour l'oreille dans À propos › Voix."),
  };
  const phrase = (m) => (CODES[m.code] ? CODES[m.code]() : trServeur(m.message));

  function recu(m) {
    if (m.type === "ready") {
      const suite = !!s.fil;
      s.pret = true; s.langue = (suite && s.langue) || m.tongue; s.oreille = m.ear; s.nom = m.voice; s.seul = m.who === "known" || !!m.same;
      s.fil = m.talk; s.liens++; s.depuis = performance.now();
      if (suite) redire();
      repos();
    } else if (m.type === "voice") {                 // the filter has the voice it follows; or it cannot; or the setting was changed
      s.seul = m.who === "known" || !!m.who && m.how !== "set";
      autre(false);
      if (m.how === "slow" || m.how === "failed") annonce("info", tr("It hears everyone now", "Il entend tout le monde maintenant"),
        m.how === "slow" ? tr("This server's processor is too slow to leave the other voices out.", "Le processeur de ce serveur est trop lent pour ignorer les autres voix.")
          : tr("The filter that leaves the other voices out stopped: Monitor > Logs says why.", "Le filtre des autres voix s'est arrêté\u00a0: Moniteur › Journal dit pourquoi."), 12000);
      for (const p of s.flux ? s.flux.getAudioTracks() : []) p.applyConstraints(prise(!m.who).audio).catch(() => {});      // the browser's gain, where it may change
      if (s.etat === "ecoute") poser("ecoute");
    } else if (m.type === "other") {
      autre(true);
    } else if (m.type === "crowd") {
      annonce("info", tr("Someone else is talking in the room", "Quelqu'un d'autre parle dans la pièce"),
        m.recorded ? tr("Is a television on? It can listen to your recorded voice only.", "Une télé est allumée\u00a0? Il peut n'écouter que ta voix enregistrée.")
          : tr("Is a television on? Record your voice once, and it will listen to you only.", "Une télé est allumée\u00a0? Enregistre ta voix une fois, et il n'écoutera que toi."), 20000,
        m.recorded ? {libelle: tr("My voice only", "Ma voix seulement"), dessous: true, faire: VoixCarte.maVoix}
          : {libelle: tr("Record my voice", "Enregistrer ma voix"), dessous: true, faire: () => { fermer(); Apropos.ouvrir("voix", {cible: "vx-qui"}); VoixCarte.inviter(); }});
    } else if (m.type === "speech") {
      s.parole = true;
      if (s.rep && !s.tenu) { s.tenu = true; s.voix.port.postMessage({ordre: "tenir"}); }
      repos();
    } else if (m.type === "echo") {
      annonce("info", tr("The microphone hears the voice", "Le micro entend la voix"), tr("This browser does not take it out. With headphones, or a lower volume, you can interrupt it by speaking; a touch of the orb always does.",
        "Ce navigateur ne l'efface pas. Avec un casque, ou un volume plus bas, tu peux l'interrompre en parlant\u00a0; toucher l'orbe marche toujours."), 14000);
    } else if (m.type === "silence") {
      s.parole = false;
      reprendre();
    } else if (m.type === "turn") {
      s.parole = false;
      poser("comprend");
    } else if (m.type === "heard") {
      s.parole = false;
      if (m.lang) s.langue = m.lang;
      s.mesures = {oreille: m.ms, parole: m.seconds, fin: performance.now() - 1000 * (m.quiet || 0)};      // fin: their last word
      if (m.text.trim()) tour(m.text.trim()); else reprendre();
    } else if (m.type === "saying") {
      const r = s.rep;
      if (r && r.id === m.id) {
        const p = r.phrases[r.phrases.length - 1], a = p ? p.ou + p.texte.length : 0, i = r.texte.indexOf(m.text, a);
        r.phrases.push({texte: m.text, debut: r.recu, ou: i < 0 ? a : i, entiere: false});
      }
    } else if (m.type === "sent") {
      if (s.rep && s.rep.id === m.id && s.rep.phrases.length) s.rep.phrases[s.rep.phrases.length - 1].entiere = true;
    } else if (m.type === "spoken") {
      if (s.rep && s.rep.id === m.id) { s.rep.dite = true; s.rep.total = m.s; finReponse(); }
    } else if (m.type === "error") {
      if (m.what === "start" || m.what === "listen") s.adieu = phrase(m);      // the connection closes next
      else if (m.what === "voice") {
        annonce("alerte", tr("This answer is not said aloud", "Cette réponse n'est pas dite à voix haute"), phrase(m), 9000);
        if (s.rep) { s.rep.dite = true; finReponse(); }
      } else if (m.what === "ear") {
        annonce("alerte", tr("That sentence was not understood", "Cette phrase n'a pas été comprise"), phrase(m), 9000);
        reprendre();
      }
    } else if (m.type === "bye" && !s.adieu) {
      s.adieu = m.why === "off" ? tr("The voice mode was turned off.", "Le mode vocal a été éteint.") : tr("The server is stopping.", "Le serveur s'arrête.");
    }
  }

  /** Someone spoke who is not the one it listens to: said for a moment, with the way to put it right. */
  function autre(oui) {
    clearTimeout(minuteAutre);
    $("voix-autre").hidden = !oui;
    if (oui) minuteAutre = setTimeout(() => autre(false), 9000);
  }
  let minuteAutre = null;

  /** It was a noise, or no words: the voice goes on where it was. */
  function reprendre() {
    if (s.tenu) { s.tenu = false; s.voix.port.postMessage({ordre: "reprendre"}); }
    repos();
  }

  // ------------------------------------------------------------------------------------------------------------- a turn
  /** What was said becomes a message: a new one, or the rest of the last one when its answer was not listened to. */
  async function tour(texte) {
    const moi = s, r = s.rep, c = convCourante(), coupe = r ? jusquOu(r) : s.coupee;
    s.coupee = null;
    autre(false);
    dire("hush");
    s.voix.port.postMessage({ordre: "vider"});
    s.tenu = false; s.rep = null;
    poser("reflechit");
    const i = r && c === r.c ? c.messages.indexOf(r.m) : -1;
    const avant = i > 0 && i === c.messages.length - 1 && r.entendu < REPRISE_S ? c.messages[i - 1] : null;
    if (enCours) enCours.controleur.abort();
    while (enCours || compactage) await new Promise((f) => moi.attente.push(f));      // looked at with each piece of the microphone
    if (s !== moi) return;                           // closed meanwhile: what was said is not sent without its speaker
    if (avant && avant.parle) {
      const k = c.messages.indexOf(avant);
      c.messages.splice(k + 1);
      avant.texte = `${avant.texte} ${texte}`;
      demander(c);
    } else envoyer({texte, coupe: coupe && interrompu(coupe)});
  }

  /** An answer cut off: the last words of it that were heard; null when it was heard to its end, or not at all. */
  function jusquOu(r) {
    if (r.entendu < REPRISE_S || (r.dite && r.entendu > r.recu - 0.4)) return null;
    let i = r.phrases.length - 1;
    while (i >= 0 && r.phrases[i].debut >= r.entendu) i--;
    if (i < 0) return null;
    const net = (t) => t.replace(/```[\s\S]*?(```|$)/g, " ").replace(/[*_`#>|]/g, "").replace(/\s+/g, " ").trim();      // as it was said: without its signs
    const p = r.phrases[i], fin = i + 1 < r.phrases.length ? r.phrases[i + 1].debut : r.recu, t = net(p.texte);
    const n = Math.round(t.length * Math.min(1, (r.entendu - p.debut) / Math.max(0.1, fin - p.debut)));
    const dit = n >= t.length ? t : t.slice(0, n).replace(/\S*$/, "");                                // a word cut in two was not heard
    return `${i ? net(r.phrases[i - 1].texte) : ""} ${dit}`.trim().split(" ").slice(-12).join(" ").replace(/[\s,;:]+$/, "") || null;
  }
  const interrompu = (mots) => (s.langue === "fr" ? `Je t'ai coupé la parole\u00a0: je n'ai entendu ta réponse que jusqu'à «\u00a0${mots}\u00a0».`
    : `I interrupted you: I only heard your answer up to "${mots}".`);

  // called by lapilli.js: an answer begins, its words, its end
  function commence(en) {
    if (!s || !(s.pret || s.fil)) return;            // (the link being opened again will say it)
    if (s.rep) { dire("hush"); s.voix.port.postMessage({ordre: "vider"}); }
    // texte: what was given to be said; base: the seconds that came by the links before this one
    s.rep = {id: ++s.id, m: en.m, c: en.c, texte: "", ecrite: false, base: 0, entendu: 0, recu: 0, phrases: [], debute: false, dite: false, finie: false, joue: false};
    s.coupee = null;
    repos();
  }
  function ecrit(texte) { if (s && s.rep) { s.rep.texte += texte; dire("say", {id: s.rep.id, text: texte}); } }
  function finit(m) {
    if (!s || !s.rep || s.rep.m !== m) return;
    if (m.arretee) { taire(); return; }              // stopped by hand: the voice too
    s.rep.ecrite = true;
    dire("said", {id: s.rep.id});
  }
  /** The request of a spoken answer: without thinking unless the settings say so (it starts sooner), and before the requests that wait
   *  (a lower priority goes first, 0 is everyone's): someone is listening to a silence. */
  function corps(x) {
    if (!s) return;
    if (!choix.thinking) x.reasoning_effort = "none";
    x.priority = -1;
  }

  function taire() {
    if (!s || !s.rep) return;
    s.coupee = jusquOu(s.rep);                       // for the next message
    dire("hush");
    s.voix.port.postMessage({ordre: "vider"});
    s.tenu = false; s.rep = null;
    repos();
  }
  function finReponse() {
    const r = s.rep;
    if (!r || !r.dite || r.joue || s.tenu) return;   // its last words are still being played
    if (r.debute || !r.total) { r.finie = true; s.rep = null; repos(); }
  }

  const retard = () => s.ctx.outputLatency || s.ctx.baseLatency || 0;      // the loudspeaker's own, in seconds
  /** What the loudspeaker says: an answer starts, how much of it was heard, nothing more to play. */
  function joue(d) {
    const r = s.rep;
    if (d.debut != null) {
      dire("playing", {on: true, late: retard()});
      if (r && d.debut === r.id) {
        r.joue = true;
        if (!r.debute) {
          r.debute = true;
          if (s.mesures.fin) s.mesures.premierSon = performance.now() - s.mesures.fin;      // from their last word
        }
      }
      if (!s.parole) repos();
      return;
    }
    if (d.niveau != null) Orbe.niveau(d.niveau, false);
    for (const [id, sec] of d.joue || []) {
      if (r && id === r.id && r.base + sec !== r.entendu) { r.entendu = r.base + sec; dire("played", {id, s: Math.round(sec * 100) / 100}); }
    }
    if (d.fin) {
      dire("playing", {on: false, late: retard()});
      if (r) { r.joue = false; if (!d.tenu) finReponse(); }
    }
  }

  // ------------------------------------------------------------------------------------------------------- the microphone
  const AVANT = 10;                                  // push to talk: the pieces kept from before the button, a third of a second
  function entendu(d) {
    for (const f of s.attente.splice(0)) f();        // (a timer would sleep for a second in a page behind another)
    const t = performance.now();
    if (t - s.coup > 1000) s.signe = t;              // this page slept: what came meanwhile is still to be read
    s.coup = t;
    if (t - s.signe > MUET_MS) { renouer(s); return; }
    if (s.coupe || s.rep) s.avant.length = 0;        // (not what the voice says)
    if (s.coupe) return;
    if (!s.tient || s.appui) {
      if (s.etat !== "parle" || s.parole) Orbe.niveau(d.niveau, true);
      if (s.pret && s.ws.readyState === 1) s.ws.send(d.son);
    } else if (!s.rep && s.avant.push(d.son) > AVANT) s.avant.shift();
  }
  function couper() {
    if (!s) return;
    s.coupe = !s.coupe;
    if (s.flux) for (const p of s.flux.getAudioTracks()) p.enabled = !s.coupe;
    if (s.coupe && s.parole) dire("commit");         // what was being said ends there
    $("voix-micro").setAttribute("aria-pressed", String(s.coupe));
    $("voix-micro-ic").setAttribute("href", `${ICONES}#i-micro${s.coupe ? "-coupe" : ""}`);
    $("voix-micro").title = s.coupe ? tr("Turn the microphone on", "Rallumer le micro") : tr("Turn the microphone off", "Couper le micro");
    $("voix-micro").setAttribute("aria-label", $("voix-micro").title);
    repos();
  }
  // the orb: an interruption, or "I am done"; held down, push to talk
  function appuyer() {
    if (!s || !s.pret || !s.tient) return;
    clearTimeout(s.relache);                         // let go for an instant: the same sentence goes on
    if (s.appui) return;
    if (s.rep) { if (enCours) enCours.controleur.abort(); taire(); }
    s.appui = true;
    for (const son of s.avant.splice(0)) if (s.ws.readyState === 1) s.ws.send(son);      // one often speaks a moment before the button is down
    $("voix").dataset.appui = "true";
  }
  function relacher() {
    if (!s || !s.appui) return;
    const moi = s;
    clearTimeout(moi.relache);
    moi.relache = setTimeout(() => {                  // the last syllable is still on its way
      if (s !== moi) return;
      moi.appui = false;
      $("voix").dataset.appui = "false";
      dire("commit");
    }, 180);
  }
  function toucher() {
    if (!s || !s.pret || s.tient) return;
    if (s.rep) { if (enCours) enCours.controleur.abort(); taire(); }
    else if (s.parole) dire("commit");
  }

  // ------------------------------------------------------------------------------------------------ what the model is told
  /** Said once, where a conversation turns spoken: the answers are heard, not read. */
  const consigne = () => (choix.style != null ? choix.style : consigneDe(s && s.langue));
  function consigneDe(langue) {
    return langue === "fr"
      ? "Je te parle à voix haute et ta réponse me sera lue à voix haute : réponds comme dans une conversation, en quelques phrases courtes, sans mise en forme, ni liste, ni tableau, ni code, sauf si je te le demande. Mes mots viennent d'une transcription : s'il y a une erreur évidente, comprends ce que je voulais dire."
      : "I am speaking to you and your answer will be read aloud to me: answer as in a conversation, in a few short sentences, without formatting, lists, tables or code, unless I ask for them. My words come from a transcription: if one is obviously wrong, take what I meant.";
  }
  /** And once where it turns typed again. */
  const finConsigne = () => ((choix.style == null ? (LANGUE === "fr" ? "J'écris de nouveau au clavier : réponds par écrit, comme d'habitude." : "I am typing again: answer in writing, as usual.") : ""));

  // ------------------------------------------------------------------------------------------------------------- the page
  function releve(m) {                                // each reading of /metrics
    serveur = (m && m.voice) || null;
    $("btn-voix").hidden = !(serveur && serveur.on);
  }
  function brancherPage() {
    $("btn-voix").onclick = ouvrir;
    $("voix-fermer").onclick = () => fermer();
    $("voix-micro").onclick = couper;
    $("voix-autre-moi").onclick = () => { autre(false); dire("listen"); };
    const o = $("voix-orbe");
    o.onclick = toucher;
    o.onpointerdown = (e) => { if (s && s.tient) { o.setPointerCapture(e.pointerId); appuyer(); } };
    o.onpointerup = o.onpointercancel = relacher;
    o.oncontextmenu = (e) => { if (s && s.tient) e.preventDefault(); };      // a long press on a phone
    const ailleurs = (e) => vue !== "discussion" || /^(INPUT|TEXTAREA|SELECT)$/.test((e.target || {}).tagName || "");
    addEventListener("keydown", (e) => {
      if (!s || ailleurs(e)) return;
      if (e.key === "Escape" && $("tiroir").dataset.ouvert !== "true") { e.preventDefault(); fermer(); }
      else if (e.key === " " && s.tient) { e.preventDefault(); if (!e.repeat) appuyer(); }
    });
    addEventListener("keyup", (e) => { if (s && s.tient && e.key === " ") { e.preventDefault(); relacher(); } });
    addEventListener("blur", relacher);
    document.addEventListener("visibilitychange", veiller);
    addEventListener("pagehide", () => { if (s) { const x = s; s = null; lacher(x); } });
  }

  return {ouvrir, fermer, releve, brancherPage, commence, ecrit, finit, corps, consigne, consigneDe, finConsigne, empechement, prise, refusMicro,
          active: () => !!s, etat: () => (s ? s.etat : null), liens: () => (s ? s.liens : 0), mesures: () => (s ? {...s.mesures} : null), serveur: () => serveur};
})();

// ------------------------------------------------------------------------------------------------------------------ the orb
/** A drop of lava: still when it waits, it swells with the voice it hears, turns while it thinks, beats with the voice it says. */
const Orbe = (() => {
  let tourne = 0, n = 0, cible = 0, t0 = 0, phase = 0, teinte = null, clair = 0;
  const calme = matchMedia("(prefers-reduced-motion: reduce)");
  // each state: its colors (from the page's own), how fast it turns, how much the sound moves it
  const FORMES = {
    prepare: {c: ["--encre-douce", "--surface-3"], v: 0.5, s: 0}, ecoute: {c: ["--accent-vif", "--accent"], v: 0.35, s: 1},
    appuie: {c: ["--encre-douce", "--surface-3"], v: 0.2, s: 0.6}, entend: {c: ["--accent-vif", "--accent"], v: 0.9, s: 1.5},
    comprend: {c: ["--reflexion", "--reflexion"], v: 2.2, s: 0}, reflechit: {c: ["--reflexion", "--reflexion"], v: 1.7, s: 0},
    parle: {c: ["--accent-vif", "--accent"], v: 0.8, s: 1.6, clair: 0.3}, coupe: {c: ["--encre-douce", "--surface-3"], v: 0.1, s: 0},
  };
  const lire = (nom) => {                             // a CSS color as [r, g, b]
    const p = document.createElement("canvas").getContext("2d");
    p.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(nom).trim();
    p.fillRect(0, 0, 1, 1);
    return [...p.getImageData(0, 0, 1, 1).data].slice(0, 3);
  };
  let cache = {theme: null};
  const couleur = (nom) => {
    const theme = document.documentElement.dataset.theme;
    if (cache.theme !== theme) cache = {theme};
    return cache[nom] || (cache[nom] = lire(nom));
  };
  const rgba = (c, a) => `rgba(${c.map(Math.round).join(", ")}, ${a})`;
  const mele = (a, b, k) => a.map((x, i) => x + (b[i] - x) * k);

  function niveau(rms) {                              // 0 to 1, on the scale an ear has: -55 dB is silence, -15 dB a loud voice
    cible = Math.max(0, Math.min(1, (20 * Math.log10(Math.max(rms, 1e-5)) + 55) / 40));
  }
  function dessiner(t) {
    tourne = requestAnimationFrame(dessiner);
    const cv = $("voix-canevas"), cote = cv.clientWidth;
    if (!cote || document.hidden) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (cv.width !== Math.round(cote * dpr)) cv.width = cv.height = Math.round(cote * dpr);
    const dt = Math.min(0.05, (t - t0) / 1000 || 0);
    t0 = t;
    const f = FORMES[$("voix").dataset.etat] || FORMES.ecoute;
    n += (cible * f.s - n) * (1 - Math.exp(-dt * (cible * f.s > n ? 22 : 7)));      // quick to rise, slower to fall
    cible *= Math.exp(-dt * 6);                       // a level not said again dies away
    phase += dt * f.v * (calme.matches ? 0.15 : 1);
    const voulu = f.c.map(couleur);
    teinte = teinte ? teinte.map((c, i) => mele(c, voulu[i], 1 - Math.exp(-dt * 6))) : voulu;
    clair += ((f.clair || 0) - clair) * (1 - Math.exp(-dt * 6));
    const g = cv.getContext("2d"), r = cote * 0.29, m = cote / 2;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cote, cote);
    const amp = calme.matches ? n * 0.3 : n, sombre = document.documentElement.dataset.theme === "dark";
    const R = r * (1 + 0.16 * amp + (calme.matches ? 0 : 0.02 * Math.sin(phase * 2.1)));
    // its glow: gone before the canvas's edge, whatever the sound (it was cut in a square when the voice rose)
    const h = g.createRadialGradient(m, m, R * 0.7, m, m, m), force = (sombre ? 0.3 : 0.2) + 0.34 * amp;
    h.addColorStop(0, rgba(teinte[0], force)); h.addColorStop(0.45, rgba(teinte[0], force * 0.42));
    h.addColorStop(0.75, rgba(teinte[0], force * 0.1)); h.addColorStop(1, rgba(teinte[0], 0));
    g.fillStyle = h; g.fillRect(0, 0, cote, cote);
    // its outline: a circle the sound pushes, never the same twice
    const bord = (k) => R * (1 + (0.012 + 0.085 * amp) * (Math.sin(k * 3 + phase * 2.3) * 0.5 + Math.sin(k * 2 - phase * 1.7) * 0.35 + Math.sin(k * 5 + phase * 3.1) * 0.25));
    g.beginPath();
    for (let i = 0; i <= 72; i++) { const a = i / 72 * 2 * Math.PI, q = bord(a); g.lineTo(m + q * Math.cos(a), m + q * Math.sin(a)); }
    g.closePath();
    g.save(); g.clip();
    g.fillStyle = rgba(mele(teinte[1], [20, 12, 10], sombre ? 0.45 : 0.18), 1); g.fillRect(0, 0, cote, cote);
    // the light that moves inside
    for (let i = 0; i < 4; i++) {
      const a = phase * (0.7 + i * 0.23) * (i % 2 ? -1 : 1) + i * 1.9, d = R * (0.34 + 0.16 * Math.sin(phase * 0.9 + i * 2));
      const x = m + d * Math.cos(a), y = m + d * Math.sin(a), q = R * (0.62 + 0.3 * amp + 0.08 * i);
      const b = g.createRadialGradient(x, y, 0, x, y, q), c = mele(teinte[0], [255, 236, 200], (i === 0 ? 0.45 : 0.12 * i) + clair);
      b.addColorStop(0, rgba(c, 0.78)); b.addColorStop(0.55, rgba(c, 0.26)); b.addColorStop(1, rgba(c, 0));
      g.fillStyle = b; g.fillRect(0, 0, cote, cote);
    }
    const e = g.createRadialGradient(m - R * 0.34, m - R * 0.42, 0, m - R * 0.34, m - R * 0.42, R * 0.9);
    e.addColorStop(0, "rgba(255, 255, 255, .42)"); e.addColorStop(0.5, "rgba(255, 255, 255, .07)"); e.addColorStop(1, "rgba(255, 255, 255, 0)");
    g.fillStyle = e; g.fillRect(0, 0, cote, cote);
    g.restore();
  }
  return {
    niveau,
    tourner() { if (!tourne) { n = cible = 0; teinte = null; t0 = 0; tourne = requestAnimationFrame(dessiner); } },
    arreter() { cancelAnimationFrame(tourne); tourne = 0; },
  };
})();
