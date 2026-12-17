/* (Lapilli v0.16) About, a window of its own.
 *
 * About had become a long page of ten cards: a click on About now opens a window of the right size over
 * the view in use. The column on its left says who answers (the model in service), searches every setting (in both languages) and
 * lists the sections, each with a live pill; the panel on its right shows one section at a time. The cards inside are the page's
 * own, with their ids: lapilli.js, lapilli-modeles.js and lapilli-voix-carte.js fill them as before. A section whose cards that
 * code hides (a server without the voice...) hides its line in the column.
 *
 * The address follows the section (#apropos/reglages): a link, or a reload (the change of language), opens the same one. On a
 * phone (720 px and less) the list of sections is a screen of its own: opening the window, then a section, each add a step to the
 * browser's history, so its Back button goes to the list, then closes. Elsewhere the address is replaced, never added: closing
 * with the cross or Esc leaves no step behind (Back after it would have opened the window again). Esc clears the search first.
 */
"use strict";

const Apropos = (() => {
  const RUBRIQUES = ["modeles", "moteur", "reglages", "defauts", "voix", "materiel", "connecter", "page", "credits"];
  const TEL = matchMedia("(max-width: 720px)");
  let ouvert_ = false, rubrique = null, ouvreur = null, pousses = 0, retour = "", hooks = {};
  // (v0.16) a phone's close goes back over the window's steps in the history (revenir): until that step lands, a window asked for
  // waits for it, or the step's hashchange would close it (lapilli.js gives the window's place to the view at that address).
  // avant: the address before the window's first step, where that step lands
  let retourEnCours = null, avant = null;
  const positions = {};                    // each section's scroll, while the page lives
  let resultats = [], choisi = -1;         // the search's results and the one the arrows chose
  let efface = false;                      // an Esc has just cleared the search: its "cancel" leaves the window open
  // the section asked for (the address, a link, the last one seen) whose cards the page fills only once the window is open
  // (Engine settings, Voice: their reading starts there): the window shows another one meanwhile, then comes to it, unless the
  // hand has chosen in between (a reload on #apropos/reglages opened Model and engine)
  let attendue = null, attendueCible = null, attendueJusqua = 0;
  let version = "";                        // Lapilli's version, the last one read (a restart has none for a moment)

  const fen = () => $("apropos");
  const zone = () => $("vue-apropos");
  const lien = (id) => $(`ap-r-${id}`);
  const section = (id) => $(`rub-${id}`);
  const nomDe = (id) => lien(id).querySelector(".reglages__libelle").textContent;
  /** A section is there when one of its cards is (the code hides the cards a server does not have). */
  const presente = (id) => [...section(id).children].some((c) => c.classList.contains("carte") && !c.hidden);
  const base = () => location.pathname + location.search;
  const doux = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ the sections there, and the column that follows them
  function presences() {
    for (const id of RUBRIQUES) {
      const sans = !presente(id);
      if (lien(id).hidden !== sans) lien(id).hidden = sans;   // written only when it changes: the observer below sees every write
    }
    if (!ouvert_) return;
    if (attendue && presente(attendue)) {
      const id = attendue, cible = attendueCible;
      attendue = attendueCible = null;
      if (performance.now() < attendueJusqua && id !== rubrique) { choisir(id, {cible, liste: TEL.matches && fen().dataset.ecran === "liste"}); return; }
    }
    if (rubrique && !presente(rubrique)) choisir(premiere(), {remplacer: true});
  }
  /** The section asked for, when it is not there yet: the window goes to it as soon as its cards are (for 10 s at most). */
  function attendre(veut, cible) {
    const garde = memoire.lire("apropos.rubrique", null);
    const souhait = veut && RUBRIQUES.includes(veut) ? veut : !veut && RUBRIQUES.includes(garde) ? garde : null;
    attendue = souhait && !presente(souhait) ? souhait : null;
    attendueCible = attendue ? cible || null : null;
    attendueJusqua = performance.now() + 10000;
  }
  const laisser = () => { attendue = attendueCible = null; };   // the hand has chosen: nothing is awaited any more
  function premiere(veut) {
    if (veut && RUBRIQUES.includes(veut) && presente(veut)) return veut;
    const garde = memoire.lire("apropos.rubrique", null);
    if (RUBRIQUES.includes(garde) && presente(garde)) return garde;
    return RUBRIQUES.find(presente) || "moteur";
  }

  // ------------------------------------------------------------------ open, choose, close
  function ouvrir(veut, o = {}) {
    if (retourEnCours) {                       // a phone's close is still going back over the window's steps
      // that step itself, landing on a window address (the window came from one: a link, a reload): it stays closed, at the view's
      // address, as a close does when the window came from an address
      if (o.depuisHash && location.hash === retourEnCours.vers) { history.replaceState(null, "", base() + retour); return; }
      // the gesture waits for the step, with what it asks for now: its section, its target, the element the focus goes back to
      const a = document.activeElement;
      retourEnCours.apres = () => ouvrir(veut, {...o, depuisHash: false, ouvreur: a});
      return;
    }
    const d = fen();
    if (!ouvert_) {
      const a = o.ouvreur || document.activeElement;
      ouvreur = a instanceof HTMLElement && a !== document.body && !d.contains(a) ? a : $("onglet-apropos");
      retour = hooks.hash ? hooks.hash() : "";
      ouvert_ = true;
      if (hooks.ouverture) hooks.ouverture();   // what the page draws only while the window is open (the Models card), before choosing
      presences();
      attendre(veut, o.cible);
      d.dataset.ecran = TEL.matches && !veut ? "liste" : "rubrique";
      // the hand on the chosen section's line (the arrows change it), not on the search field the dialog would take first: on a
      // tablet that field brings up the keyboard. The dialog gives it to an [autofocus] element when it opens (a focus() right
      // after showModal() was undone by it, seen in Chromium)
      const voulue = o.voulue = premiere(veut);   // the section chosen now, for the focus and below
      for (const id of RUBRIQUES) lien(id).autofocus = id === voulue && !o.cible;
      try { d.showModal(); } catch (e) { d.setAttribute("open", ""); }
      d.append($("annonces"));       // the page's notices come along: over the window, and still closable (the page behind is inert)
      $("onglet-apropos").setAttribute("aria-expanded", "true");
      pousses = 0;
      if (!o.depuisHash) {
        const h = `${base()}#apropos${veut ? `/${veut}` : ""}`;
        if (TEL.matches) { avant = location.hash; history.pushState(null, "", h); pousses = 1; } else history.replaceState(null, "", h);
      }
    } else if (TEL.matches && !veut && o.depuisHash) {     // Back from a section, on a phone: the list
      laisser();
      pousses = Math.min(pousses, 1);                      // our steps in the history: the window's own, no longer the section's
      d.dataset.ecran = "liste";
      lien(rubrique || premiere()).focus({preventScroll: true});
      return;
    }
    else attendre(veut, o.cible);                          // open already: a link to a section not there yet
    choisir(ouvert_ && o.voulue ? o.voulue : premiere(veut), {cible: o.cible, remplacer: true, liste: TEL.matches && !veut});
  }

  /** Shows section `id`; `o.cible`: a setting to reach (it glows once); `o.pousser`: a step in the history (a phone's list -> a section). */
  function choisir(id, o = {}) {
    const d = fen();
    if (rubrique && rubrique !== id) positions[rubrique] = zone().scrollTop;
    rubrique = id;
    for (const r of RUBRIQUES) {
      const actif = r === id;
      section(r).classList.toggle("rubrique--active", actif);
      lien(r).setAttribute("aria-selected", String(actif));
      lien(r).tabIndex = actif ? 0 : -1;
    }
    $("ap-barre-titre").textContent = nomDe(id);
    memoire.ecrire("apropos.rubrique", id);
    if (!o.liste) d.dataset.ecran = "rubrique";
    const h = `#apropos/${id}`;
    if (location.hash !== h && !(o.liste && TEL.matches)) {
      if (o.pousser && TEL.matches) {
        if (!pousses) avant = location.hash;                    // the window's first step (it came from an address)
        history.pushState(null, "", base() + h);
        pousses += 1;
      } else history.replaceState(null, "", base() + h);
    }
    zone().scrollTop = o.cible ? 0 : (positions[id] || 0);
    defile();
    if (hooks.rubrique) hooks.rubrique(id);
    if (o.cible) requestAnimationFrame(() => viser(o.cible));
  }

  /** A setting reached from a link or the search: brought into view, glowing once; a closed "more" block opens first. */
  function viser(cible) {
    const el = typeof cible === "string" ? $(cible) : cible;
    if (!el || !fen().contains(el)) return;
    const bloc = el.closest("details");
    if (bloc && !bloc.open && el !== bloc) bloc.open = true;
    const cadre = el.closest(".champ, .bascule-ligne, .defaut, details, .faits dt, .credit, .modele, .carte") || el;
    cadre.scrollIntoView({block: "center", behavior: doux() ? "auto" : "smooth"});
    cadre.classList.remove("brille");
    void cadre.offsetWidth;                // the glow again, when it glows already
    cadre.classList.add("brille");
    cadre.addEventListener("animationend", () => cadre.classList.remove("brille"), {once: true});
    const champ = cadre.matches("input, select, textarea, button") ? cadre : cadre.querySelector("input:not([type=hidden]), select, textarea, button.bascule, [role=radio][aria-checked=true]");
    if (champ && !champ.disabled) champ.focus({preventScroll: true});
  }

  function fermer(o = {}) {
    if (!ouvert_) return;
    const d = fen();
    ouvert_ = false;
    laisser();
    viderRecherche();
    if (d.open) d.close();     // (its "close" event comes later: the window is closed by then, or open again, and the listener leaves it)
    document.body.append($("annonces"));
    $("onglet-apropos").setAttribute("aria-expanded", "false");
    if (rubrique) positions[rubrique] = zone().scrollTop;
    if (hooks.fermeture) hooks.fermeture();
    if (!o.depuisHash) {
      if (pousses > 0) { const n = pousses; pousses = 0; revenir(n); } else history.replaceState(null, "", base() + retour);
    }
    pousses = 0;
    const a = ouvreur;
    ouvreur = null;
    if (a && a.isConnected && !o.depuisHash) a.focus({preventScroll: true});
  }

  /** A phone's close: back over the window's own n steps in the history. The step lands later (a task), at the address before the
   *  window's first step: a window asked for meanwhile (retourEnCours.apres) opens in a task of its own after that hashchange, once
   *  every listener of it has run, lapilli.js's included, whatever their order. Another address arriving meanwhile is not that step.
   *  The 1 s guard is a net for a step that would never land. */
  function revenir(n) {
    const r = retourEnCours = {vers: avant, apres: null};
    const fin = (e) => {
      if (e && location.hash !== r.vers) return;
      removeEventListener("hashchange", fin);
      clearTimeout(garde);
      setTimeout(() => {
        if (retourEnCours === r) retourEnCours = null;
        if (r.apres) r.apres();
      });
    };
    const garde = setTimeout(fin, 1000);
    addEventListener("hashchange", fin);
    history.go(-n);
  }

  /** Back to the list of sections, on a phone. */
  function liste() {
    if (!TEL.matches) return;
    laisser();
    if (pousses > 1) { history.back(); return; }     // the hash goes back to #apropos: the list shows there
    fen().dataset.ecran = "liste";
    history.replaceState(null, "", `${base()}#apropos`);
    lien(rubrique || premiere()).focus({preventScroll: true});
  }

  /** The small title in the bar, once the section's own title has gone up under it. */
  function defile() {
    const t = rubrique && section(rubrique).querySelector(".rubrique__titre");
    const barre = $("ap-barre-titre").parentElement.getBoundingClientRect();
    fen().classList.toggle("reglages--defile", !!t && zone().scrollTop > 0 && t.getBoundingClientRect().bottom < barre.bottom);
  }

  // ------------------------------------------------------------------ the search, in both languages
  const plat = (s) => String(s || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase().replace(/\s+/g, " ").trim();
  /** The words of an element in the page's language, and in the other one when the page holds it (data-fr, or data-en: lapilli-langue.js). */
  function mots(el) {
    if (!el) return "";
    const ici = el.innerText || el.textContent || "";
    const autre = el.dataset.fr || el.dataset.frTexte || el.dataset.en || "";
    let sous = "";
    for (const x of el.querySelectorAll("[data-fr], [data-fr-texte], [data-en]")) sous += ` ${x.dataset.fr || x.dataset.frTexte || ""} ${x.dataset.en || ""}`;
    return `${ici} ${autre}${sous}`;
  }
  function premiereLigne(el) {                     // a switch's name: the words before its note
    const n = [...el.childNodes].find((x) => x.nodeType === 3 && x.textContent.trim());
    return n ? n.textContent.trim() : (el.innerText || "").split("\n")[0].trim();
  }
  /** Every setting the window shows: its name, its section, the element to reach, and the words that find it. */
  function index() {
    const out = [];
    const vu = new Set();
    for (const id of RUBRIQUES) {
      if (!presente(id)) continue;
      const s = section(id);
      const ajoute = (cible, nom, texte) => {
        if (!cible || vu.has(cible) || !nom || cible.closest("[hidden]")) return;
        vu.add(cible);
        const genre = cible.matches(".champ, .bascule-ligne, .defaut, details") ? 0 : cible.matches("dt") ? 2 : 1;   // a setting, then the rest, then a fact
        out.push({rubrique: id, cible, nom, genre, texte: plat(`${nom} ${texte}`), nomPlat: plat(nom)});
      };
      const tete = s.querySelector(".rubrique__tete");
      ajoute(tete, nomDe(id), mots(tete));
      for (const l of s.querySelectorAll(".champ__libelle")) {
        const c = l.closest(".champ");
        ajoute(c, premiereLigne(l) || l.textContent.trim(), mots(c));
      }
      for (const b of s.querySelectorAll(".bascule-ligne")) ajoute(b, premiereLigne(b.firstElementChild || b), mots(b));
      for (const sm of s.querySelectorAll("details > summary")) ajoute(sm.parentElement, sm.textContent.trim(), mots(sm));
      for (const dt of s.querySelectorAll(".faits dt")) ajoute(dt, dt.textContent.trim(), `${mots(dt)} ${mots(dt.nextElementSibling)}`);
      for (const l of s.querySelectorAll(".defaut__tete label")) ajoute(l.closest(".defaut"), l.textContent.trim(), mots(l.closest(".defaut")));
      for (const n of s.querySelectorAll(".modele__nom, .credit__nom, .catalogue__titre")) {
        const c = n.closest(".modele, .credit, .catalogue") || n;
        ajoute(c, n.textContent.trim(), mots(c));
      }
    }
    return out;
  }
  function chercher() {
    const q = plat($("ap-recherche").value);
    const boite = $("ap-resultats");
    const nav = $("ap-rubriques");
    if (!q) { viderRecherche(false); return; }
    const termes = q.split(" ");
    resultats = index().filter((e) => termes.every((t) => e.texte.includes(t)))
      .map((e, k) => ({...e, k, score: e.nomPlat.startsWith(termes[0]) ? 0 : e.nomPlat.includes(termes[0]) ? 1 : 2}))
      .sort((a, b) => a.score - b.score || a.genre - b.genre || a.k - b.k).slice(0, 9);
    choisi = resultats.length ? 0 : -1;
    boite.replaceChildren();
    if (!resultats.length) {
      const p = document.createElement("p");
      p.className = "reglages__vide";
      p.textContent = tr("No setting matches.", "Aucun réglage ne correspond.");
      boite.append(p);
    }
    resultats.forEach((r, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "reglages__resultat";
      b.id = `ap-res-${i}`;
      b.setAttribute("role", "option");
      b.setAttribute("aria-selected", String(i === choisi));
      const nom = document.createElement("span");
      const k = plat(r.nom).indexOf(termes[0]);
      // the word found, marked in the name (the name's own letters: the flat text keeps their places, accents apart)
      if (k >= 0 && r.nom.normalize("NFD").replace(/[̀-ͯ]/g, "").length === r.nom.length) {
        nom.append(r.nom.slice(0, k));
        const m = document.createElement("mark");
        m.textContent = r.nom.slice(k, k + termes[0].length);
        nom.append(m, r.nom.slice(k + termes[0].length));
      } else nom.textContent = r.nom;
      const ou = document.createElement("span");
      ou.className = "reglages__resultat-ou";
      ou.innerHTML = lien(r.rubrique).querySelector(".reglages__ic").innerHTML;
      ou.append(nomDe(r.rubrique));
      b.append(nom, ou);
      b.onclick = () => aller(i);
      boite.append(b);
    });
    boite.hidden = false;
    nav.hidden = true;
    $("ap-recherche").setAttribute("aria-activedescendant", choisi >= 0 ? `ap-res-${choisi}` : "");
  }
  function marquer(i) {
    if (!resultats.length) return;
    choisi = (i + resultats.length) % resultats.length;
    for (const [k, b] of [...$("ap-resultats").querySelectorAll(".reglages__resultat")].entries()) b.setAttribute("aria-selected", String(k === choisi));
    $("ap-recherche").setAttribute("aria-activedescendant", `ap-res-${choisi}`);
    $(`ap-res-${choisi}`).scrollIntoView({block: "nearest"});
  }
  function aller(i) {
    const r = resultats[i];
    if (!r) return;
    laisser();
    viderRecherche();
    choisir(r.rubrique, {cible: r.cible, pousser: TEL.matches && fen().dataset.ecran === "liste"});
  }
  function viderRecherche(vider = true) {
    if (vider) $("ap-recherche").value = "";
    $("ap-resultats").hidden = true;
    $("ap-resultats").replaceChildren();
    $("ap-rubriques").hidden = false;
    $("ap-recherche").removeAttribute("aria-activedescendant");
    resultats = []; choisi = -1;
  }

  // ------------------------------------------------------------------ what the column says: who answers, and the live pills
  /** The model in service and its state ("ready", "loading"…), the version: lapilli.js, at each reading while the window is open. */
  function identite({version: v, modele, etat, texte}) {
    if (v) version = v;                    // kept through a restart: its readings have no engine for a moment (seen by the bench)
    $("ap-version").textContent = version ? `Lapilli ${version}` : "";
    $("ap-point").dataset.etat = etat || "inconnu";
    // its pieces go to the line between them, never inside one ("Clé d'API / requise" was cut at 1280 px, in French); the model's
    // name may go to the line at one of its hyphens
    const m = $("ap-modele");
    m.replaceChildren();
    const morceau = (x, long) => { const sp = document.createElement("span"); sp.className = long ? "morceau morceau--long" : "morceau"; sp.append(x); m.append(sp); };
    if (modele) { const b = document.createElement("b"); b.textContent = modele; morceau(b, true); }
    for (const t of String(texte || "").split(" · ").map((x) => x.trim()).filter(Boolean)) morceau(t);
  }
  /** A section's pill: null (none), {texte} (a count), {genre: "allume", texte} (on), {genre: "point"} (a change not applied yet),
   *  {genre: "occupe"} (a restart), {genre: "anneau", p} (a download's percent). */
  function pastille(id, p) {
    const el = $(`ap-p-${id}`);
    if (!el) return;
    el.hidden = !p;
    if (!p) { delete el.dataset.genre; el.textContent = ""; el.removeAttribute("title"); return; }
    if (p.genre) el.dataset.genre = p.genre; else delete el.dataset.genre;
    el.textContent = p.genre === "point" || p.genre === "occupe" || p.genre === "anneau" ? "" : (p.texte || "");
    el.style.setProperty("--p", String(Math.max(0, Math.min(100, p.p || 0))));
    if (p.titre) el.title = p.titre; else el.removeAttribute("title");
  }

  // ------------------------------------------------------------------ the keyboard and the gestures
  function init(h = {}) {
    hooks = h;
    const d = fen();
    for (const id of RUBRIQUES) {
      lien(id).addEventListener("click", () => { laisser(); choisir(id, {pousser: TEL.matches && d.dataset.ecran === "liste"}); });
    }
    $("ap-rubriques").addEventListener("keydown", (e) => {
      const vis = RUBRIQUES.filter((id) => !lien(id).hidden);
      const k = vis.indexOf(rubrique);
      let n = null;
      if (e.key === "ArrowDown") n = vis[(k + 1) % vis.length];
      else if (e.key === "ArrowUp") n = vis[(k - 1 + vis.length) % vis.length];
      else if (e.key === "Home") n = vis[0];
      else if (e.key === "End") n = vis[vis.length - 1];
      if (!n) return;
      e.preventDefault();
      laisser();
      if (TEL.matches) { lien(n).focus(); return; }   // a phone's list: the arrows move, Enter opens
      choisir(n);
      lien(n).focus();
    });
    $("ap-fermer").onclick = () => fermer();
    $("ap-fermer-liste").onclick = () => fermer();
    $("ap-retour").onclick = liste;
    d.addEventListener("cancel", (e) => {           // Esc: the search first, then the window
      e.preventDefault();
      if (efface) return;          // the same Esc that has just cleared the search (its keydown came first, in this same task)
      if ($("ap-recherche").value) { viderRecherche(); $("ap-recherche").focus(); return; }
      fermer();
    });
    d.addEventListener("click", (e) => { if (e.target === d) fermer(); });   // a click on the dimmed page around it
    // closed by the browser itself (a second Esc it does not let a page hold back). The "close" event comes later (Chromium: at the
    // next frame): one that comes when the window is open again (the cross, then the tab or a link to #apropos/..., before that
    // frame) is an old one, and the window stays open
    d.addEventListener("close", () => { if (!d.open) fermer(); });
    zone().addEventListener("scroll", defile, {passive: true});
    const r = $("ap-recherche");
    r.addEventListener("input", chercher);
    r.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && r.value) { e.preventDefault(); e.stopPropagation(); viderRecherche(); efface = true; setTimeout(() => { efface = false; }, 0); return; }
      if (e.key === "ArrowDown") { e.preventDefault(); marquer(choisi + 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); marquer(choisi - 1); }
      else if (e.key === "Enter") { e.preventDefault(); aller(Math.max(choisi, 0)); }
    });
    d.addEventListener("keydown", (e) => {          // "/" goes to the search, from anywhere but a field
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target;
      if (t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      e.preventDefault();
      if (TEL.matches) d.dataset.ecran = "liste";
      r.focus();
    });
    // the cards the code shows or hides: their section and its line in the column follow
    new MutationObserver(presences).observe(d, {subtree: true, attributes: true, attributeFilter: ["hidden"]});
    presences();
    // An action bar grows when its state gets a line (after Save or Apply). At the end of the scroll, where it hides no line, it
    // would then hide the last ones until a scroll: the panel stays at its end instead. Anywhere else nothing moves (the bar covers
    // what is still below, as before), nor for a bar that comes into view (a section shown, the window opened).
    const hauteurs = new WeakMap();
    const barres = new ResizeObserver((entrees) => {
      const z = zone();
      for (const en of entrees) {
        const pied = en.target, h = pied.getBoundingClientRect().height, avant = hauteurs.get(pied) || 0;
        hauteurs.set(pied, h);
        if (!avant || h <= avant + 0.5) continue;
        if (z.scrollTop + z.clientHeight >= z.scrollHeight - (h - avant) - 2) z.scrollTop = z.scrollHeight;   // it was at its end
      }
    });
    for (const pied of d.querySelectorAll(".carte > .carte__pied")) barres.observe(pied);
    TEL.addEventListener("change", () => { if (ouvert_ && !TEL.matches) d.dataset.ecran = "rubrique"; });
  }

  return {
    init, ouvrir, fermer, identite, pastille, viser,
    ouvert: () => ouvert_,
    rubrique: () => rubrique,
    /** Whether section `id` is on screen now (open, chosen, and not behind a phone's list). */
    montre: (id) => ouvert_ && rubrique === id && fen().dataset.ecran !== "liste",
  };
})();
