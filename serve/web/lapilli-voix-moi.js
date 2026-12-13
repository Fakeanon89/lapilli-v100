// Lapilli (v0.14): About > Voice, "Record your voice": a few sentences read into the microphone, for the filter that listens to the voices
// recorded on this machine and to nobody else. The same microphone, with the same settings, as a conversation's (lapilli-voix.js), and the
// same 16 kHz (lapilli-voix-son.js). The server keeps the sound (serve/voice_people.py); nothing is sent before "I am done".
"use strict";

const VoixMoi = (() => {
  const TEXTES = {
    fr: "Bonjour, c'est moi. Quand je te parle, n'écoute que ma voix. Ce soir, il y aura peut-être la télé, ou quelqu'un qui discute à côté. Demain matin, je te demanderai la météo, une recette de cuisine, ou un coup de main pour mon travail.",
    en: "Hello, it's me. When I talk to you, listen to my voice only. Tonight the television may be on, or someone may be chatting next to me. Tomorrow morning I will ask you for the weather, a recipe, or a little help with my work.",
  };
  const ASSEZ_S = 12, MOINS_S = 6, TROP_S = 60;      // seconds of speech that fill the bar; from which one may stop; of sound at most
  let r = null;                                      // the recording under way: {flux, ctx, sons, niveaux, parle, clos, envoi}; clos: its sound
                                                     // is whole, and waits for "I am done"
  let ouvert = false, apres = null, note = "";
  const $m = (x) => $("vx-moi-" + x);

  function dessiner() {
    $("vx-moi").hidden = !ouvert;
    if (!ouvert) return;
    const non = Voix.empechement(), vif = !!r;
    const texte = TEXTES[LANGUE] || TEXTES.en;
    if ($m("texte").textContent !== texte) { $m("texte").textContent = texte; $m("texte").lang = LANGUE; }
    $m("mesure").hidden = !vif;
    $m("go").hidden = vif || (!!non && !non.action);
    $m("go-texte").textContent = non && non.action ? non.action.libelle : tr("Start reading", "Commencer la lecture");
    $m("fin").hidden = !vif;
    $m("fin").disabled = !vif || r.envoi || r.parle < MOINS_S;
    $m("annuler").disabled = vif && r.envoi;
    $m("nom").disabled = vif && r.envoi;
    if (vif) {
      $m("plein").style.width = `${Math.min(100, 100 * r.parle / ASSEZ_S)}%`;
      const t = r.envoi ? tr("Saving…", "Enregistrement…") : r.clos ? tr("That is enough, the microphone is off: press I am done", "Ça suffit, le micro est coupé\u00a0: appuie sur J'ai fini") : r.parle < MOINS_S ? tr("I'm listening: read the text", "Je t'écoute\u00a0: lis le texte") : r.parle < ASSEZ_S ? tr("That's good, go on to the end", "C'est bien, continue jusqu'au bout") : tr("That is enough: press I am done", "Ça suffit\u00a0: appuie sur J'ai fini");
      if ($m("etat").textContent !== t) $m("etat").textContent = t;
    }
    const n = note || (non ? `${non.titre}. ${non.texte}` : "");
    $m("note").hidden = !n;
    $m("note").dataset.ton = note ? "alerte" : "";
    $m("note").textContent = n;
  }
  function clore() {                                 // the microphone is given back; what was heard stays
    r.clos = true;
    for (const p of r.flux ? r.flux.getTracks() : []) { p.onended = null; p.stop(); }
    if (r.ctx) r.ctx.close().catch(() => {});
    r.ctx = r.flux = null;
  }
  function lacher() { if (r) { clore(); r = null; } }
  /** Ask for a voice; quand: called with the server's state once it is kept. */
  function ouvrir(quand, nom) {
    ouvert = true; apres = quand; note = "";
    if (!$m("nom").value) $m("nom").value = nom;
    dessiner();
    $("vx-moi").scrollIntoView({block: "nearest"});
  }
  function fermer() { lacher(); ouvert = false; note = ""; $m("nom").value = ""; dessiner(); }
  /** Someone wants to talk to the model meanwhile: there is one microphone. */
  function occupe() {
    annonce("alerte", tr("Your voice is being recorded", "Ta voix est en train d'être enregistrée"), tr("Press I am done, or Cancel, in About > Voice first.", "Appuie d'abord sur J'ai fini, ou sur Annuler, dans À propos › Voix."), 8000);
  }
  /** The page shows something else: nobody reads any more, and the microphone is given back. */
  function quitter() {
    if (!r || r.envoi) return;
    lacher();
    note = tr("The recording stopped when you left this page: start again.", "L'enregistrement s'est arrêté quand tu as quitté cette page\u00a0: recommence.");
    dessiner();
  }

  async function commencer() {
    const non = Voix.empechement();
    if (non) { if (non.action) non.action.faire(); return; }
    if (r) return;
    note = Voix.active() ? tr("A voice conversation is open: close it first.", "Une conversation à voix haute est ouverte\u00a0: ferme-la d'abord.") : "";
    if (note) { dessiner(); return; }
    const moi = r = {flux: null, ctx: null, sons: [], niveaux: [], parle: 0, clos: false, envoi: false};
    dessiner();
    try {
      const ctx = moi.ctx = new AudioContext();
      ctx.resume();
      const module = ctx.audioWorklet.addModule("web/lapilli-voix-son.js");
      module.catch(() => {});
      moi.flux = await navigator.mediaDevices.getUserMedia(Voix.prise());
      await module;
      if (r !== moi) { for (const p of moi.flux.getTracks()) p.stop(); return; }
      const micro = new AudioWorkletNode(ctx, "lapilli-micro", {outputChannelCount: [1], channelCount: 1, channelCountMode: "explicit"});
      micro.port.onmessage = ({data}) => { if (r === moi && !moi.envoi && !moi.clos) piece(data); };
      ctx.createMediaStreamSource(moi.flux).connect(micro);
      micro.connect(ctx.destination);                // it plays nothing: connected, so that every browser runs it
      for (const p of moi.flux.getAudioTracks()) p.onended = () => { if (r === moi) { lacher(); note = tr("The microphone was unplugged.", "Le micro a été débranché."); dessiner(); } };
    } catch (e) {
      if (r !== moi) return;
      lacher();
      note = Voix.refusMicro(e);
      dessiner();
    }
  }
  /** The seconds of speech in what was heard so far, as the server counts them: within 20 dB of its loudest fifth, whatever knocked on the
   *  desk; and well over the quietest tenth, the room's own noise. */
  function parole(niveaux) {
    const t = Float32Array.from(niveaux).sort(), dixieme = Math.floor(t.length / 10);
    const seuil = Math.max(0.001, 0.1 * t[t.length - 1 - dixieme], 4 * t[dixieme]);
    return t.reduce((n, x) => n + (x > seuil), 0) * 0.032;
  }
  function piece(d) {
    r.sons.push(new Int16Array(d.son));
    r.niveaux.push(d.niveau);
    const plein = r.sons.length * 0.032 >= TROP_S;
    if (plein || r.sons.length % 4 === 0) r.parle = Math.max(r.parle, parole(r.niveaux));
    if (!plein) { if (r.sons.length % 4 === 0) dessiner(); return; }
    if (r.parle >= MOINS_S) clore();                 // enough: it waits for "I am done"
    else { lacher(); note = tr("The microphone heard almost nothing in a minute: check it, then start again.", "Le micro n'a presque rien entendu en une minute\u00a0: vérifie-le, puis recommence."); }
    dessiner();
  }
  async function finir() {
    if (!r || r.envoi) return;
    const moi = r;
    moi.envoi = true;
    dessiner();
    const tout = new Int16Array(moi.sons.length * 512);
    moi.sons.forEach((x, i) => tout.set(x, i * 512));
    const o = new Uint8Array(tout.buffer), bouts = [];
    for (let i = 0; i < o.length; i += 32766) bouts.push(btoa(String.fromCharCode(...o.subarray(i, i + 32766))));      // a multiple of 3: the pieces join
    try {
      const rep = await fetch("api/voice/people", {method: "POST", headers: entetes(true), body: JSON.stringify({name: $m("nom").value.trim() || tr("Me", "Moi"), sound: bouts.join("")})});
      if (!rep.ok) throw await refus(rep);
      const etat = await rep.json(), f = apres;
      if (r !== moi) return;
      fermer();
      if (f) f(etat);
      annonce("succes", tr("Your voice is recorded", "Ta voix est enregistrée"), etat.settings.who === "known" ? tr("From now on, it listens to the voices recorded here only.", "À partir de maintenant, il n'écoute que les voix enregistrées ici.")
        : tr("Who it listens to was set when this server was started: your voice is kept, and not used for now.", "Qui il écoute a été fixé au démarrage de ce serveur\u00a0: ta voix est gardée, et ne sert pas pour l'instant."), 8000);
    } catch (e) {
      if (r !== moi) return;
      lacher();
      const t = trServeur(e.detail || "") || String(e.message || e);
      note = t ? t[0].toUpperCase() + t.slice(1) + (/[.!?…]$/.test(t) ? "" : ".") : "";
      dessiner();
    }
  }
  function brancherPage() {
    $m("go").onclick = commencer;
    $m("fin").onclick = finir;
    $m("annuler").onclick = () => { fermer(); if (apres) apres(null); };
    addEventListener("pagehide", lacher);
  }
  return {ouvrir, fermer, quitter, occupe, dessiner, brancherPage, ouvert: () => ouvert, active: () => !!r};
})();
