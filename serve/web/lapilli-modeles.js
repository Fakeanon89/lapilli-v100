// Lapilli v0.8: About > Models, the catalog. The server serves the models of its config and the packs of its catalog that its
// model folder holds (serve/models_install.py); the catalog's others are offered here, one tile each, with its Download. A
// Download opens the download card: what it takes (bytes, disk, licenses), then its steps as they go (download, build when the
// pack is made here, check), then its result. A model downloaded joins the server's list by itself, without a restart.
// The page reads GET api/models every second while a download runs (every 4 s in a hidden tab), every 20 s while About is
// open, and not otherwise.
"use strict";

const Catalogue = (() => {
  const EN_COURS = ["starting", "checking", "downloading", "retrying", "building", "verifying", "adding"];
  const delai = (ms) => (typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(ms) : undefined);
  let etat = null;                 // GET api/models
  let choisi = null;               // the model whose plan the card shows (its Download clicked), until it starts or is cancelled
  let vu = null;                   // the job's state at the last reading: its end is told once
  let ferme = null;                // the `started` of the ended job whose card was closed
  let minuterie = null, enVol = false, encore = false;
  let aSupprimer = null;           // (v0.9) the tile whose Remove asks first, until it is answered or cancelled
  let supprimeEnVol = null;        // the model whose Remove the server is answering

  const enCours = () => !!(etat && etat.install_job && EN_COURS.includes(etat.install_job.state));
  const ligne = (id) => (etat && etat.models || []).find((m) => m.id === id) || null;
  // a server's sentence as one: its capital, its full stop (as the Images tab's phrase)
  const phrase = (t, noms) => { const x = String(t || "").trim(); if (!x) return "";
    // (v0.16) a name the page knows (the model, the file, the voice it acts on) keeps the case the server wrote it in
    const nom = [].concat(noms || []).some((n) => n && x.startsWith(n));
    return (nom ? x : x[0].toUpperCase() + x.slice(1)) + (/[.!?…]$/.test(x) ? "" : "."); };
  const gbT = (o) => tr(`${go(o)} GB`, `${go(o)}\u00a0Go`);
  const pct = (a, b) => (b ? Math.max(0, Math.min(100, (100 * a) / b)) : 0);
  function duree(s) {
    s = Math.max(0, Math.round(s));
    if (s < 60) return tr(`${s} s`, `${s}\u00a0s`);
    if (s < 3600) { const m = Math.floor(s / 60), r = s % 60; return r && m < 10 ? tr(`${m} min ${r} s`, `${m}\u00a0min ${r}\u00a0s`) : tr(`${m} min`, `${m}\u00a0min`); }
    const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
    return tr(`${h} h ${String(m).padStart(2, "0")} min`, `${h}\u00a0h ${String(m).padStart(2, "0")}\u00a0min`);
  }
  // a speed the server measured and the time left at it: the download's over its last second, a build's or a check's
  // over its last minute, its time left once a whole minute is measured (a hard disk keeps its pace for an hour, a build's
  // first seconds may write next to nothing); nothing until it is measured
  const allure = (x) => morceaux([x && x.speed ? tr(`${nf(x.speed / 1e6)} MB/s`, `${nf(x.speed / 1e6)}\u00a0Mo/s`) : "",
    x && x.speed && x.left_s != null ? tr(`about ${duree(x.left_s)} left`, `il reste ${duree(x.left_s)} environ`) : ""]);
  const besoins = (n) => (n.gpus === 2
    ? tr("2 × V100 32 GB", "2 × V100 32\u00a0Go") : tr("1 × V100 32 GB", "1 × V100 32\u00a0Go"));
  const motEtape = {download: () => tr("Download", "Télécharger"), build: () => tr("Build", "Construire"),
                    check: () => tr("Check", "Vérifier"), ready: () => tr("Ready", "Prêt")};

  // ------------------------------------------------------------------ the server
  async function lire() {
    if (enVol) { encore = true; return; }
    enVol = true;
    clearTimeout(minuterie);
    try {
      const r = await fetch("api/models", {cache: "no-store", headers: entetes(), signal: delai(15000)});
      if (!r.ok) throw await refus(r);
      const j = await r.json();
      const avant = vu;
      etat = j && j.configured !== false && Array.isArray(j.models) ? j : null;
      const job = etat && etat.install_job;
      vu = job ? job.state : null;
      if (job && avant && EN_COURS.includes(avant) && !EN_COURS.includes(job.state)) fin(job);
    // (a server before the "adding" step said done, then added the model: its row comes a moment later) the end is read again
    const fini = job && ligne(job.model);
    if (job && job.state === "done" && fini && fini.state !== "served" && !fini.unavailable && (job.now || 0) - (job.finished || 0) < 30) setTimeout(lire, 1000);
    } catch (e) { /* the card keeps what it showed; the next reading tries again */ }
    enVol = false;
    dessiner();
    planifier();
    if (encore) { encore = false; lire(); }
  }
  function planifier() {
    clearTimeout(minuterie);
    const ms = enCours() ? (document.hidden ? 4000 : 1000) : (Apropos.ouvert() && !document.hidden ? 20000 : 0);
    if (ms) minuterie = setTimeout(lire, ms);
  }
  function fin(job) {
    const r = ligne(job.model);
    if (job.state === "done") {
      const nom = r && r.name;
      annonce("succes", tr(`${job.label} is ready`, `${job.label} est prêt`), nom ? tr("It joined the list of models.", "Il a rejoint la liste des modèles.") : "", 9000,
              nom ? {libelle: tr("Use it", "L'utiliser"), faire: () => utiliser(nom)} : null);
    } else if (job.state === "failed") {
      annonce("erreur", tr(`${job.label} could not be downloaded`, `${job.label} n'a pas pu être téléchargé`), phrase(trServeur(job.error || ""), [job.file, job.label, job.model]), 12000);
    } else if (job.state === "cancelled") {
      annonce("info", tr("The download was stopped", "Le téléchargement a été arrêté"), job.label, 6000);
    }
    relever();                         // the router's list now, with the new model
  }

  // ------------------------------------------------------------------ gestures
  function ouvrir(id) {
    choisi = id;
    ferme = etat && etat.install_job ? etat.install_job.started : null;   // an ended job's card gives way to the plan
    $("tl-accord").checked = false;
    dessiner();
    const carte = $("carte-telechargement");
    carte.scrollIntoView({block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
    const acc = $("tl-accord");
    if (!acc.closest("[hidden]")) acc.focus({preventScroll: true});
  }
  async function lancer() {
    const id = choisi, r = ligne(id);
    if (!r || !$("tl-accord").checked || $("tl-go").disabled) return;
    $("tl-go").disabled = true;
    try {
      const rep = await fetch("api/models/install", {method: "POST", headers: entetes(true), body: JSON.stringify({model: id, accept: true}), signal: delai(30000)});
      if (!rep.ok) throw await refus(rep);
      etat.install_job = await rep.json();
      vu = etat.install_job.state;
      choisi = null;
      ferme = null;
      $("tl-accord").checked = false;
    } catch (e) {
      annonce("erreur", tr(`${r.label} could not be downloaded`, `${r.label} n'a pas pu être téléchargé`), phrase(trServeur(e.detail || e.message), [r.label, r.id]), 9000);
    }
    dessiner();
    planifier();
  }
  async function arreter() {
    $("tl-stop").disabled = true;
    try {
      const rep = await fetch("api/models/install/cancel", {method: "POST", headers: entetes(true), body: "{}", signal: delai(15000)});
      if (!rep.ok) throw await refus(rep);
    } catch (e) {
      annonce("erreur", tr("The download could not be stopped", "Impossible d'arrêter le téléchargement"), phrase(trServeur(e.detail || e.message)), 6000);
    }
    $("tl-stop").disabled = false;
    lire();
  }
  async function effacer(id) {
    const r = ligne(id);
    try {
      const rep = await fetch("api/models/install/clear", {method: "POST", headers: entetes(true), body: JSON.stringify({model: id}), signal: delai(30000)});
      if (!rep.ok) throw await refus(rep);
      annonce("succes", tr("The files kept were removed", "Les fichiers gardés ont été supprimés"), r ? r.label : "", 3000);
    } catch (e) {
      annonce("erreur", tr("The files kept could not be removed", "Impossible de supprimer les fichiers gardés"), phrase(trServeur(e.detail || e.message)), 8000);
    }
    lire();
  }
  // (v0.9) Remove: a pack of the model folder that no config names goes from the disk (POST api/models/remove); the server
  // refuses the model in service, and anything while a download runs. A tile's Remove (a pack the server does not serve)
  // asks in the tile; a served model's asks in its row of the list above (lapilli.js), which calls these.
  async function demanderSuppression(id) {
    const rep = await fetch("api/models/remove", {method: "POST", headers: entetes(true), body: JSON.stringify({model: id}), signal: delai(60000)});
    if (!rep.ok) throw await refus(rep);
    return rep.json();
  }
  // (v0.16) translated first, then made a sentence: a name the page knows keeps its case (the server's words, with or without their period)
  const raison = (t, noms) => phrase(trServeur(t), noms);
  // the catalog's row of the model the server serves as `nom`, when the page may delete its pack: {id, label, size, ok, why}
  function suppression(nom) {
    const r = etat && etat.models.find((x) => x.state === "served" && x.name === nom);
    return r && (r.removable || r.remove_why) ? {id: r.id, label: r.label, size: r.size, ok: !!r.removable, why: r.remove_why || ""} : null;
  }
  async function supprimerTuile(id) {
    const r = ligne(id), nom = r ? r.label : id;
    aSupprimer = null;
    supprimeEnVol = id;
    dessiner();
    try {
      const j = await demanderSuppression(id);
      annonce("succes", tr(`${nom} removed`, `${nom} supprimé`), tr(`${go(j.freed)}\u00a0GB freed on the disk.`, `${go(j.freed)}\u00a0Go rendus sur le disque.`), 5000);
    } catch (e) {
      annonce("erreur", tr(`${nom} was not removed`, `${nom} n'a pas été supprimé`), raison(e.detail || e.message, [r && r.name, id, nom]), 8000);
    }
    supprimeEnVol = null;
    lire();
  }
  function boutonTuile(action, libelle, titre, interdit = false, genre = "btn--doux") {
    const b = document.createElement("button");
    b.type = "button"; b.className = `btn ${genre} btn--petit`; b.dataset.action = action; b.textContent = libelle;
    b.title = titre; b.setAttribute("aria-label", titre); b.disabled = !!interdit;
    return b;
  }
  function focusTuile(id, action) {
    const b = $("mo-catalogue-liste").querySelector(`.offre[data-modele="${CSS.escape(id)}"] button[data-action="${action}"]`);
    if (b) b.focus();
  }
  function utiliser(nom) { if (typeof demanderUtiliser === "function") demanderUtiliser(nom); }
  function fermer() {
    const job = etat && etat.install_job;
    if (choisi) choisi = null;
    else if (job && !EN_COURS.includes(job.state)) ferme = job.started;
    dessiner();
  }

  // ------------------------------------------------------------------ the catalog's tiles
  const kept = (id) => ((etat && etat.kept) || []).find((k) => k.model === id) || null;
  function tuile(r) {
    const job = etat.install_job, ici = job && job.model === r.id && EN_COURS.includes(job.state);
    const garde = !ici && kept(r.id);
    const d = document.createElement("div");
    d.className = "offre";
    d.dataset.modele = r.id;
    d.dataset.etat = ici ? "cours" : r.state === "installed" ? "dossier" : garde ? "garde" : "absent";
    const haut = document.createElement("div");
    haut.className = "offre__haut";
    const nom = document.createElement("span");
    nom.className = "offre__nom"; nom.textContent = r.label;
    haut.append(nom);
    if (r.install || r.size) {
      const t = document.createElement("span");
      t.className = "offre__taille";
      t.textContent = gbT(r.install ? r.install.download : r.size);
      t.title = r.install && r.install.build ? tr("To download; the pack is built from it here", "À télécharger\u00a0; le paquet est construit ici avec") : tr("The pack's size", "La taille du paquet");
      haut.append(t);
    }
    const desc = document.createElement("p");
    desc.className = "offre__desc"; desc.textContent = trServeur(r.description);
    const puces = document.createElement("div");
    puces.className = "offre__puces";
    const puce = (texte, icone, genre = "") => {
      const p = document.createElement("span");
      p.className = `puce${genre ? ` puce--${genre}` : ""}`;
      p.innerHTML = (icone ? ic(icone) : "") + `<span>${esc(texte)}</span>`;
      return p;
    };
    puces.append(puce(besoins(r.needs), "carte"));
    if (r.needs.ram_gib) puces.append(puce(tr("96 GB of RAM", "96\u00a0Go de RAM"), "memoire"));
    if (r.build) puces.append(puce(tr("Built here", "Construit ici"), "outil"));
    d.append(haut, desc, puces);
    const note = (texte, alerte) => {
      const p = document.createElement("p");
      p.className = `offre__note${alerte ? " offre__note--alerte" : ""}`;
      p.textContent = texte;
      d.append(p);
    };
    if (r.state === "installed") note(r.unavailable ? tr(`In the model folder, but it cannot run on this server: ${sansPoint(trServeur(r.unavailable))}.`, `Dans le dossier des modèles, mais il ne peut pas tourner sur ce serveur\u00a0: ${sansPoint(trServeur(r.unavailable))}.`)
                                            : tr("In the model folder: it joins the list when the server starts.", "Dans le dossier des modèles\u00a0: il rejoint la liste au démarrage du serveur."), !!r.unavailable);
    else if (r.fits) note(trServeur(r.fits), true);
    const bas = document.createElement("div");
    bas.className = "offre__bas";
    if (ici) {
      const p = progres(job);
      const barre = document.createElement("div");
      barre.className = "barre"; barre.innerHTML = `<div class="barre__plein" style="width:${p.pct.toFixed(1)}%"></div>`;
      const st = document.createElement("span");
      st.className = "offre__etat"; st.textContent = `${p.mot} · ${nf(p.pct)}${LANGUE === "fr" ? "\u00a0%" : "%"}`;
      bas.append(barre, st);
    } else if (r.state === "absent") {
      if (garde) {
        const k = document.createElement("span");
        k.className = "offre__note"; k.textContent = tr(`${go(garde.bytes)} GB kept from an earlier download`, `${go(garde.bytes)}\u00a0Go gardés d'un téléchargement précédent`);
        bas.append(k);
      }
      const a = document.createElement("div");
      a.className = "offre__actions";
      const occupe = enCours();
      const b = document.createElement("button");
      b.type = "button"; b.className = "btn btn--doux btn--petit"; b.dataset.action = "ouvrir";
      b.innerHTML = ic("telecharger") + `<span>${esc(garde ? tr("Resume", "Reprendre") : tr("Download", "Télécharger"))}</span>`;
      b.disabled = occupe || !r.measured;
      const titre = occupe ? tr("Another download is running: wait for it.", "Un autre téléchargement est en cours\u00a0: attends-le.")
        : tr(`Download ${r.label}`, `Télécharger ${r.label}`);
      b.title = titre; b.setAttribute("aria-label", titre);
      a.append(b);
      if (garde) {
        const x = document.createElement("button");
        x.type = "button"; x.className = "btn btn--doux btn--petit"; x.dataset.action = "effacer";
        x.textContent = tr("Remove", "Supprimer");
        x.disabled = occupe;
        x.title = tr(`Remove the ${go(garde.bytes)} GB kept`, `Supprimer les ${go(garde.bytes)}\u00a0Go gardés`);
        a.append(x);
      }
      bas.append(a);
    } else if (r.state === "installed" && (r.removable || r.remove_why)) {
      // (v0.9) its Remove, which asks first in the tile
      const a = document.createElement("div");
      a.className = "offre__actions";
      if (aSupprimer === r.id) {
        const c = document.createElement("div");
        c.className = "offre__confirmer";
        const q = document.createElement("span");
        q.textContent = tr(`Remove ${r.label}? Its file (${go(r.size)}\u00a0GB) is deleted from the model folder; you can download it again here.`,
          `Supprimer ${r.label}\u00a0? Son fichier (${go(r.size)}\u00a0Go) est effacé du dossier des modèles\u00a0; tu pourras le retélécharger ici.`);
        a.append(boutonTuile("garder", tr("Cancel", "Annuler"), tr("Cancel", "Annuler")),
          boutonTuile("confirmer", tr("Remove", "Supprimer"), tr(`Remove ${r.label}`, `Supprimer ${r.label}`), false, "btn--accent"));
        c.append(q, a);
        bas.append(c);
      } else {
        a.append(boutonTuile("supprimer", supprimeEnVol === r.id ? tr("Removing…", "Suppression…") : tr("Remove", "Supprimer"),
          r.removable ? tr(`Remove ${r.label} from the disk`, `Supprimer ${r.label} du disque`) : raison(r.remove_why, [r.name, r.id, r.label]),
          !r.removable || supprimeEnVol != null));
        bas.append(a);
      }
    }
    if (bas.childElementCount) d.append(bas);
    return d;
  }
  function dessinerCatalogue() {
    const sec = $("mo-catalogue"), rows = etat ? etat.models.filter((r) => r.state !== "served") : [];
    if (aSupprimer && !rows.some((r) => r.id === aSupprimer && r.state === "installed" && r.removable)) aSupprimer = null;
    sec.hidden = !rows.length;
    if (sec.hidden) return;
    $("mo-catalogue-titre").textContent = rows.every((r) => r.state === "installed") ? tr("In the model folder", "Dans le dossier des modèles") : tr("Available to download", "À télécharger");
    $("mo-dossier").innerHTML = `<span class="morceau morceau--long">${esc(etat.folder)}</span>` + morceaux([tr(`${go(etat.free)} GB free`, `${go(etat.free)}\u00a0Go libres`)]);
    $("mo-dossier").title = etat.folder;
    const liste = $("mo-catalogue-liste");
    const cle = LANGUE + JSON.stringify([rows, etat.kept, etat.install_job && [etat.install_job.model, etat.install_job.state,
      Math.round(progres(etat.install_job).pct)], aSupprimer, supprimeEnVol]);
    if (liste.dataset.cle === cle) return;
    liste.dataset.cle = cle;
    // (v0.9) a button of these tiles holds the focus (its click, or the keyboard): drawn again, it would go with its tile, and
    // Chrome then takes About back to its top (measured at 800 px: 390 px to 0 on a tile's Remove); its focus goes first, and
    // comes back on its twin, without a scroll
    const f = document.activeElement, t = f && liste.contains(f) && f.closest(".offre");
    const garde = t ? [t.dataset.modele, f.dataset.action] : null;
    if (garde) f.blur();
    liste.replaceChildren(...rows.map(tuile));
    if (garde) {
      const b = liste.querySelector(`.offre[data-modele="${CSS.escape(garde[0] || "")}"] button[data-action="${CSS.escape(garde[1] || "")}"]`);
      if (b && !b.disabled) b.focus({preventScroll: true});
    }
  }

  // ------------------------------------------------------------------ the download card
  // what a job's bar measures: the bytes downloaded, the pack's size as it is written, or the bytes hashed
  function progres(j) {
    if (!j) return {pct: 0, mot: ""};
    if (j.check && (j.state === "verifying" || j.state === "checking")) {
      return {pct: pct(j.check.done, j.check.total), fait: j.check.done, tout: j.check.total, mot: j.state === "verifying" ? tr("Checking", "Vérification") : tr("Checking", "Contrôle")};
    }
    if (j.stage === "build" && j.build) return {pct: pct(j.build.done, j.build.total), fait: j.build.done, tout: j.build.total, mot: tr("Building", "Construction")};
    if (j.state === "done" || j.state === "adding") return {pct: 100, fait: j.total, tout: j.total, mot: j.state === "adding" ? tr("Adding", "Ajout") : tr("Ready", "Prêt")};
    return {pct: pct(j.done, j.total), fait: j.done, tout: j.total, mot: tr("Downloading", "Téléchargement")};
  }
  // the steps: done, under way, waiting; the step a failure stopped at (red), or the one a stop paused (amber: a stop is no
  // failure, what was downloaded stays)
  function etapes(stages, courant, fin) {
    const liste = [...stages, "ready"];
    const i = courant === "done" ? liste.length : liste.indexOf(courant);
    $("tl-etapes").innerHTML = liste.map((s, k) => {
      const e = k < i ? "fait" : k === i ? (fin === "failed" ? "echec" : fin === "cancelled" ? "arret" : "cours") : "attente";
      const rond = e === "fait" ? ic("coche") : e === "echec" ? ic("croix") : e === "arret" ? ic("arreter") : `${k + 1}`;
      return `<li class="etape" data-etat="${e}"${e === "cours" ? ' aria-current="step"' : ""}><span class="etape__rond">${rond}</span><span class="etape__mot">${esc(motEtape[s]())}</span></li>`;
    }).join("");
  }
  function notes(liste) {
    const icones = {info: "info", alerte: "alerte", danger: "erreur"};
    $("tl-notes").innerHTML = liste.filter(Boolean).map(([ton, texte]) =>
      `<p class="tl-note" data-ton="${ton}">${ic(icones[ton])}<span>${esc(texte)}</span></p>`).join("");
  }
  function plan(r) {
    const p = r.install;
    $("tl-titre").textContent = tr(`Download ${r.label}`, `Télécharger ${r.label}`);
    $("tl-sous-titre").textContent = trServeur(r.description);
    $("tl-taille").textContent = gbT(p.download);
    etapes(p.build ? ["download", "build", "check"] : ["download"], null, null);
    $("tl-progres").hidden = true;
    // a resume: what is left to download (what an earlier download left is checked, not fetched again). Seen on the bench:
    // "Download · 24.0 GB" for DaisyRose with 1.3 GB here; the DeepSeek Coder with all of it here would have said
    // "Download · 178.5 GB"
    const reste = Math.max(0, p.download - (p.kept || 0));
    faits($("tl-plan"), [
      [tr("To download", "À télécharger"), !p.kept
        ? tr(`${go(p.download)} GB · ${nf(p.files)} ${p.files > 1 ? "files" : "file"}`, `${go(p.download)}\u00a0Go · ${nf(p.files)}\u00a0${p.files > 1 ? "fichiers" : "fichier"}`)
        : reste > 0 ? tr(`${go(reste)} GB left of ${go(p.download)} GB`, `${go(reste)}\u00a0Go restants sur ${go(p.download)}\u00a0Go`)
        : tr("Nothing left: all of it is here", "Plus rien\u00a0: tout est là")],
      [tr("Already here", "Déjà là"), p.kept ? tr(`${go(p.kept)} GB, kept from an earlier download`, `${go(p.kept)}\u00a0Go, gardés d'un téléchargement précédent`) : null],
      [tr("Room needed", "Place nécessaire"), p.build ? tr(`${go(p.disk + p.margin)} GB at most, while the pack is built (${go(p.margin, 0)} GB of it kept free)`, `${go(p.disk + p.margin)}\u00a0Go au plus, pendant la construction (dont ${go(p.margin, 0)}\u00a0Go gardés libres)`)
        : tr(`${go(p.disk + p.margin)} GB (${go(p.margin, 0)} GB of it kept free)`, `${go(p.disk + p.margin)}\u00a0Go (dont ${go(p.margin, 0)}\u00a0Go gardés libres)`)],
      [tr("Free on the disk", "Libre sur le disque"), gbT(p.free)],
      [tr("Folder", "Dossier"), etat.folder],
    ]);
    notes([
      p.uses && p.uses.length ? ["info", tr(`First the ${p.uses[0].label} pack (${go(p.uses[0].size)} GB): this model is built from it, and it joins the list too.`,
                                            `D'abord le paquet ${p.uses[0].label} (${go(p.uses[0].size)}\u00a0Go)\u00a0: ce modèle est construit à partir de lui, et il rejoint la liste lui aussi.`)] : null,
      p.build ? ["info", tr("Its pack is built here from its published files, then compared, byte for byte, with the pack measured.",
                            "Son paquet est construit ici à partir de ses fichiers publiés, puis comparé, octet par octet, au paquet mesuré.")] : null,
      r.fits ? ["alerte", trServeur(r.fits)] : null,
      p.blocked ? ["danger", trServeur(p.blocked)] : null,
    ]);
    $("tl-licences").innerHTML = `<span>${tr("Licenses:", "Licences\u00a0:")}</span>` + (p.licenses || []).map((x) =>
      `<a href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(trServeur(x.name))}${ic("externe")}</a>`).join("");
    $("tl-accord-ligne").hidden = !!p.blocked;
    $("tl-resultat").hidden = true;
    const go_ = $("tl-go");
    go_.hidden = false;
    go_.textContent = !p.kept ? tr(`Download · ${go(p.download)} GB`, `Télécharger · ${go(p.download)}\u00a0Go`)
      : reste > 0 ? tr(`Resume · ${go(reste)} GB`, `Reprendre · ${go(reste)}\u00a0Go`) : tr("Resume", "Reprendre");
    go_.disabled = !!p.blocked || !$("tl-accord").checked || enCours();
    go_.title = p.blocked ? trServeur(p.blocked) : enCours() ? tr("Another download is running: wait for it.", "Un autre téléchargement est en cours\u00a0: attends-le.")
      : $("tl-accord").checked ? "" : tr("Accept the licenses first", "Accepte d'abord les licences");
    $("tl-annuler").hidden = false;
    for (const id of ["tl-stop", "tl-utiliser", "tl-effacer"]) $(id).hidden = true;
    $("tl-fermer").hidden = false;
  }
  function suivi(j, r) {
    const fini = !EN_COURS.includes(j.state);
    const titres = {download: tr(`Downloading ${j.label}`, `Téléchargement de ${j.label}`), build: tr(`Building ${j.label}`, `Construction de ${j.label}`),
                    check: tr(`Checking ${j.label}`, `Vérification de ${j.label}`), ready: tr(`Adding ${j.label}`, `Ajout de ${j.label}`)};
    $("tl-titre").textContent = j.state === "done" ? tr(`${j.label} is ready`, `${j.label} est prêt`) : j.state === "failed" ? tr(`${j.label} was not downloaded`, `${j.label} n'a pas été téléchargé`)
      : j.state === "cancelled" ? tr(`Download of ${j.label} stopped`, `Téléchargement de ${j.label} arrêté`) : titres[j.stage] || titres.download;
    $("tl-sous-titre").textContent = r ? trServeur(r.description) : "";
    $("tl-taille").textContent = gbT(j.total);
    etapes(j.stages || ["download"], j.state === "done" ? "done" : j.stage, j.state);
    const p = progres(j);
    $("tl-progres").hidden = fini && j.state !== "done";
    $("tl-plein").style.width = `${p.pct.toFixed(2)}%`;
    if (fini) $("tl-barre").removeAttribute("data-anime"); else $("tl-barre").dataset.anime = "";
    if (j.state === "adding") {
      $("tl-chiffres").textContent = tr("Joining the server's list of models…", "Ajout à la liste des modèles du serveur…");
      $("tl-reste").textContent = "";
      $("tl-fichier").textContent = "";
    } else if (j.stage === "build" && j.build && !fini) {
      $("tl-chiffres").textContent = tr(`${go(p.fait)} of ${go(p.tout)} GB built`, `${go(p.fait)} sur ${go(p.tout)}\u00a0Go construits`);
      $("tl-reste").innerHTML = allure(j.build);
      $("tl-fichier").innerHTML = morceaux([tr(`Step ${j.build.index} of ${j.build.count}`, `Étape ${j.build.index} sur ${j.build.count}`),
        j.build.what === "drafter" ? tr("adding its drafter", "ajout de son brouillon") : tr("writing the pack", "écriture du paquet")]);
    } else if (j.check && !fini) {
      $("tl-chiffres").textContent = tr(`${go(p.fait)} of ${go(p.tout)} GB checked`, `${go(p.fait)} sur ${go(p.tout)}\u00a0Go vérifiés`);
      $("tl-reste").innerHTML = allure(j.check);
      // a sentence, as a long piece of its line (a line of clean pieces masks the 14 px of each piece's dot: a bare text lost
      // its first letters there, "Its SHA-256" showed "SHA-256", seen on the bench's captures)
      $("tl-fichier").innerHTML = `<span class="morceau morceau--long">${esc(j.state === "verifying" ? tr("Its SHA-256, against the pack measured", "Son SHA-256, contre celui du paquet mesuré")
        : tr("What an earlier download left, before it goes on", "Ce qu'a laissé un téléchargement précédent, avant de continuer"))}</span>`;
    } else {
      $("tl-chiffres").textContent = tr(`${go(p.fait)} of ${go(p.tout)} GB`, `${go(p.fait)} sur ${go(p.tout)}\u00a0Go`);
      $("tl-reste").innerHTML = fini ? "" : allure(j.state === "downloading" ? j : null);
      const quoi = {starting: tr("Starting", "Démarrage"), retrying: tr("The connection was cut: trying again", "La connexion a été coupée\u00a0: nouvel essai")}[j.state];
      $("tl-fichier").innerHTML = fini ? "" : morceaux([j.step ? tr(`File ${nf(j.step)} of ${nf(j.steps)}`, `Fichier ${nf(j.step)} sur ${nf(j.steps)}`) : "", quoi || j.file || ""]);
    }
    $("tl-plan").innerHTML = "";
    notes([]);
    $("tl-licences").innerHTML = "";
    $("tl-accord-ligne").hidden = true;
    const res = $("tl-resultat");
    res.hidden = !fini;
    if (fini) {
      const genre = j.state === "done" ? (r && r.unavailable ? "echec" : "ok") : j.state === "failed" ? "echec" : "";
      if (genre) res.dataset.genre = genre; else delete res.dataset.genre;
      $("tl-resultat-ic").querySelector("use").setAttribute("href", `${ICONES}#i-${genre === "ok" ? "succes" : genre === "echec" ? "erreur" : "info"}`);
      const k = kept(j.model);
      $("tl-resultat-texte").textContent = j.state === "done"
        ? (r && r.unavailable ? tr(`It is in the model folder, but cannot run on this server: ${sansPoint(trServeur(r.unavailable))}.`, `Il est dans le dossier des modèles, mais ne peut pas tourner sur ce serveur\u00a0: ${sansPoint(trServeur(r.unavailable))}.`)
          : r && r.name ? tr(`It joined the list of models, as ${r.name}.`, `Il a rejoint la liste des modèles, sous le nom ${r.name}.`)
            : tr("It is in the model folder.", "Il est dans le dossier des modèles."))
        : j.state === "failed" ? phrase(trServeur(j.error || ""), [j.file, j.label, j.model])
          : k ? tr(`${go(k.bytes)} GB downloaded are kept: a resume goes on from there.`, `${go(k.bytes)}\u00a0Go téléchargés sont gardés\u00a0: une reprise continue à partir de là.`)
            : tr("Nothing was kept.", "Rien n'a été gardé.");
    }
    $("tl-go").hidden = !fini || j.state === "done";
    $("tl-go").disabled = false;
    $("tl-go").title = "";
    $("tl-go").textContent = j.state === "cancelled" ? tr("Resume", "Reprendre") : tr("Try again", "Réessayer");
    $("tl-stop").hidden = fini;
    $("tl-stop").textContent = j.stage === "build" ? tr("Stop the build", "Arrêter la construction")
      : j.stage === "check" ? tr("Stop the check", "Arrêter la vérification") : tr("Stop the download", "Arrêter le téléchargement");
    const nom = r && r.name;
    $("tl-utiliser").hidden = !(j.state === "done" && nom);
    if (nom) $("tl-utiliser").textContent = tr(`Use ${nom}`, `Utiliser ${nom}`);
    const k = fini && j.state !== "done" ? kept(j.model) : null;
    $("tl-effacer").hidden = !k;
    if (k) $("tl-effacer").textContent = tr(`Remove the files kept · ${go(k.bytes)} GB`, `Supprimer les fichiers gardés · ${go(k.bytes)}\u00a0Go`);
    $("tl-annuler").hidden = true;
    $("tl-fermer").hidden = !fini;
  }
  function dessinerCarte() {
    const carte = $("carte-telechargement");
    const j = etat && etat.install_job;
    const r = choisi && ligne(choisi);
    if (choisi && (!r || r.state !== "absent" || !r.install)) choisi = null;
    // (its state as an attribute, whatever the page's language: the bench reads it)
    if (choisi && !enCours()) { carte.hidden = false; carte.dataset.etat = "plan"; plan(r); return; }
    if (j && (EN_COURS.includes(j.state) || j.started !== ferme)) { carte.hidden = false; carte.dataset.etat = j.state; suivi(j, ligne(j.model)); return; }
    carte.hidden = true;
    delete carte.dataset.etat;
  }

  // ------------------------------------------------------------------ the card's head, folded or not
  let tete = {enService: "", texte: "", n: 0};
  function resume(enService, texte, n) {
    tete = {enService, texte, n};
    dessinerResume();
  }
  function dessinerResume() {
    const j = etat && etat.install_job;
    const offre = etat ? etat.models.filter((r) => r.state === "absent").length : 0;
    let pieces;
    if (j && EN_COURS.includes(j.state)) {
      const p = progres(j);
      pieces = [tr(`${p.mot} ${j.label}`, `${p.mot} de ${j.label}`), `${nf(p.pct)}${LANGUE === "fr" ? "\u00a0%" : "%"}`];
      Apropos.pastille("modeles", {genre: "anneau", p: p.pct, titre: `${pieces[0]} · ${pieces[1]}`});   // (v0.16) the column says it too
    } else {
      pieces = [tete.enService, tete.texte,
        tete.n > 1 ? tr(`${tete.n} on this server`, `${tete.n} sur ce serveur`) : "",
        offre ? tr(`${offre} to download`, `${offre} à télécharger`) : ""];
      Apropos.pastille("modeles", tete.n > 0 ? {texte: nf(tete.n), titre: tr(`${tete.n} on this server`, `${tete.n} sur ce serveur`)} : null);
    }
    $("mo-resume").innerHTML = morceaux(pieces);
  }
  // (v0.16) the card no longer folds: About's Models section is its own (its fold button left with the About page)
  function basculer() { $("mo-corps").hidden = false; }

  function dessiner() {
    if (!$("carte-modeles")) return;
    dessinerCatalogue();
    dessinerCarte();
    dessinerResume();
  }
  function init() {
    basculer();
    $("mo-catalogue-liste").addEventListener("click", (ev) => {
      const b = ev.target.closest("button[data-action]");
      const t = b && b.closest(".offre");
      if (!b || b.disabled || !t) return;
      if (b.dataset.action === "ouvrir") ouvrir(t.dataset.modele);
      else if (b.dataset.action === "effacer") effacer(t.dataset.modele);
      else if (b.dataset.action === "supprimer") { aSupprimer = t.dataset.modele; dessiner(); focusTuile(aSupprimer, "garder"); }
      else if (b.dataset.action === "garder") { aSupprimer = null; dessiner(); focusTuile(t.dataset.modele, "supprimer"); }
      else if (b.dataset.action === "confirmer") supprimerTuile(t.dataset.modele);
    });
    $("tl-accord").addEventListener("change", dessiner);
    $("tl-go").onclick = () => {
      const j = etat && etat.install_job;
      if (choisi) lancer();
      else if (j) ouvrir(j.model);          // after a failure or a stop: the plan again (its licenses, its room)
    };
    $("tl-stop").onclick = arreter;
    $("tl-annuler").onclick = () => { choisi = null; dessiner(); };
    $("tl-fermer").onclick = fermer;
    $("tl-utiliser").onclick = () => { const j = etat && etat.install_job, r = j && ligne(j.model); if (r && r.name) utiliser(r.name); };
    $("tl-effacer").onclick = () => { const j = etat && etat.install_job; if (j) effacer(j.model); };
    document.addEventListener("visibilitychange", () => { if (!document.hidden && (enCours() || Apropos.ouvert())) lire(); else planifier(); });
    lire();                            // a download another tab started, or one under way before a reload
  }
  return {
    init, lire, resume, basculer, suppression, demanderSuppression, raison,
    montrer() { lire(); },
    offre: () => (etat ? etat.models.filter((r) => r.state !== "served").length : 0),
    aDesOffres: () => !!(etat && etat.models.some((r) => r.state === "absent")),
  };
})();
