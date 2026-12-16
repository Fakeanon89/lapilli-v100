// Lapilli: the Monitor's five sections (Overview, Requests, Slots, Hardware, Logs) and the Experts tab, for lapilli.js.
// Loaded just before lapilli.js; it only defines the Moniteur object: lapilli.js calls Moniteur.init() once its helpers
// ($, esc, nf, morceaux, ic...) exist, then Moniteur.dessiner(m) / Moniteur.dessinerExperts(m) with each /metrics reading.
// The expert map and the slots' figures come from the engine's console lines (STATS), as in upstream Basalt's dashboard
// (jesdga95, MIT license). Nothing is sent anywhere but to this server.
"use strict";

const Moniteur = (() => {
  const SOUS = ["apercu", "requetes", "creneaux", "materiel", "journal"];
  const NS = "http://www.w3.org/2000/svg";
  let sous = "apercu";
  let dernier = null;                                   // the last /metrics, for a redraw (a resize, a section opened)
  // the engine copies a share of the RAM experts it needs to GPU 0 over PCIe (the Flash-Next's pcie_frac): then the RAM
  // home is not only the CPU's, and a response's offloaded share (DONE) is GPU 1 and PCIe together
  const copiesPcie = (eng) => +((eng || (dernier && dernier.engine) || {}).pcie_frac) > 0;
  const creneaux = {rangs: null, enVol: false, erreur: null, quand: 0};
  const journal = {lignes: [], dernier: 0, enVol: false, suivre: true, filtre: "tout", quand: 0, erreur: null, rendus: 0};
  const carte = {mode: "vivant", geo: null, survol: -1, m: null, couleurs: null, image: false};

  // ------------------------------------------------------------------ small helpers
  const css = (nom) => getComputedStyle(document.documentElement).getPropertyValue(nom).trim();
  const pct = (x, d = 0) => (x == null || !Number.isFinite(+x) ? "–" : tr(`${nf(x * 100, d)}%`, `${nf(x * 100, d)}\u00a0%`));
  const pctFin = (x) => (x == null ? "–" : x > 0 && x < 0.005 ? tr("< 1%", "<\u00a01\u00a0%") : x < 1 && x > 0.995 ? tr("> 99%", ">\u00a099\u00a0%") : pct(x));
  const parS = (n) => (n == null ? "–" : n >= 10000 ? `${nf(n / 1000, 1)}k` : nf(n));
  const mo = (mib) => (mib == null ? "–" : go(mib * 1048576));
  const debit = (mbs) => (mbs == null ? "–" : mbs >= 1000 ? tr(`${nf(mbs / 1024, 2)} GB/s`, `${nf(mbs / 1024, 2)}\u00a0Go/s`) : tr(`${nf(mbs, mbs < 10 ? 1 : 0)} MB/s`, `${nf(mbs, mbs < 10 ? 1 : 0)}\u00a0Mo/s`));
  const secondes = (s) => (s == null ? "–" : s < 10 ? tr(`${nf(s, 2)} s`, `${nf(s, 2)}\u00a0s`) : s < 100 ? tr(`${nf(s, 1)} s`, `${nf(s, 1)}\u00a0s`) : tr(`${nf(s)} s`, `${nf(s)}\u00a0s`));
  const numero = (id) => { const m = /(\d+)$/.exec(String(id || "")); return m ? String(+m[1]) : String(id || "–"); };
  const POINTS = {"/v1/chat/completions": "Chat", "/v1/messages": "Messages", "/v1/responses": "Responses", "/v1/completions": "Completions"};
  const pointDe = (p) => (p ? POINTS[p] || p : "–");
  const FINS = {stop: ["badge--fini", tr("Done", "Terminée")], length: ["badge--arretee", tr("Max length", "Longueur max.")], cancelled: ["badge--arretee", tr("Stopped", "Arrêtée")],
                cancel: ["badge--arretee", tr("Stopped", "Arrêtée")], disconnect: ["badge--arretee", tr("Stopped", "Arrêtée")], error: ["badge--erreur", tr("Error", "Erreur")],
                tool_calls: ["badge--fini", tr("Tool call", "Appel d'outil")]};
  // a response's reading speed, only for a message long enough to measure it (at least 256 tokens read)
  function lectureDe(r) {
    const lus = r.prompt_tokens == null ? 0 : Math.max(0, r.prompt_tokens - (r.reused || 0));
    return lus >= 256 && r.prompt_ms >= 20 ? lus / (r.prompt_ms / 1000) : null;
  }
  function el(nom, attrs, parent, ns) {
    const e = ns ? document.createElementNS(NS, nom) : document.createElement(nom);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  const svg = (nom, attrs, parent) => el(nom, attrs, parent, true);
  // facts on one line, a pair each, wrapping between pairs: [term, value (html)]
  function faitsLigne(boite, lignes) {
    boite.innerHTML = lignes.filter((l) => l && l[1] != null && l[1] !== "")
      .map(([k, v]) => `<span class="fait"><span class="doux">${esc(k)}</span> <b>${v}</b></span>`).join("");
    boite.hidden = !boite.innerHTML;
  }
  // a definition list of facts: [term, value (text), value class]
  function faits(dl, lignes) {
    dl.innerHTML = lignes.filter((l) => l && l[1] != null && l[1] !== "")
      .map(([k, v, cls]) => `<dt>${esc(k)}</dt><dd${cls ? ` class="${cls}"` : ""}>${v}</dd>`).join("");
    dl.hidden = !dl.innerHTML;
  }

  // ------------------------------------------------------------------ the tooltip (one for every chart and the map)
  let bulle = null;
  function montrerBulle(x, y, titre, lignes) {
    if (!bulle) { bulle = el("div", {class: "infobulle", role: "tooltip"}, document.body); }
    bulle.textContent = "";
    if (titre) el("div", {class: "infobulle__titre"}, bulle).textContent = titre;
    for (const l of lignes) {
      const r = el("div", {class: "infobulle__ligne"}, bulle);
      if (l.c) el("span", {class: "infobulle__trait", style: `--c:${l.c}`}, r);
      el("b", null, r).textContent = l.valeur;
      if (l.nom) el("span", null, r).textContent = l.nom;
    }
    bulle.hidden = false;
    const w = bulle.offsetWidth, h = bulle.offsetHeight;
    let gx = x + 14, gy = y + 16;
    if (gx + w > innerWidth - 8) gx = Math.max(8, x - w - 14);
    if (gy + h > innerHeight - 8) gy = Math.max(8, y - h - 12);
    bulle.style.left = `${gx}px`;
    bulle.style.top = `${gy}px`;
  }
  const cacherBulle = () => { if (bulle) bulle.hidden = true; };

  // ------------------------------------------------------------------ charts: 60 s lines, stacked areas, columns (SVG)
  function sommet(max) {                                // a clean top for the axis
    if (!(max > 0)) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(max)));
    for (const k of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (k * p >= max * 1.0001) return k * p;
    return 10 * p;
  }
  const tic = (v) => (v >= 10000 ? `${nf(v / 1000)}k` : v >= 1000 ? `${nf(v / 1000, v % 1000 ? 1 : 0)}k` : nf(v, v > 0 && v < 10 && v % 1 ? 1 : 0));
  // el: a .graphe box. o: {series: [{nom, c (css color), v: [...]}], empile, max, plancher, unite, fmt, hauteur, aire}
  function graphe(boite, o) {
    boite._g = o;
    const W = boite.clientWidth;
    if (!W) return;
    const H = o.hauteur || 112;
    boite.style.height = `${H}px`;
    boite.textContent = "";
    const s = svg("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.titre || ""}, boite);
    const n = Math.max(0, ...o.series.map((x) => (x.v || []).length));
    if (n < 2 && o.vide !== false) {
      boite.textContent = "";
      el("div", {class: "colonnes__vide doux"}, boite).textContent = o.vide || tr("The curve starts within a few seconds", "La courbe commence dans quelques secondes");
      return;
    }
    const val = (x, i) => { const v = (x.v || [])[i]; return v == null || !Number.isFinite(+v) ? null : Math.max(0, +v); };
    let haut = 0;
    for (let i = 0; i < n; i++) {
      if (o.empile) haut = Math.max(haut, o.series.reduce((a, x) => a + (val(x, i) || 0), 0));
      else for (const x of o.series) haut = Math.max(haut, val(x, i) || 0);
    }
    const max = o.max != null ? o.max : sommet(Math.max(haut, o.plancher || 1));
    const ticks = [0, max / 2, max];
    const etiquettes = ticks.map((t) => (o.fmtTic || tic)(t));
    const g = Math.max(...etiquettes.map((e) => e.length)) * 6.6 + 10;
    const x0 = Math.round(g), x1 = W - 4, y0 = 6, y1 = H - (o.bande || 20);   // o.bande, o.basTexte: a neighbour's bottom rows
    const X = (i) => (n <= 1 ? x1 : x0 + ((x1 - x0) * i) / (n - 1));
    const Y = (v) => y1 - ((y1 - y0) * Math.min(v, max)) / max;
    ticks.forEach((t, k) => {
      const y = Math.round(Y(t)) + 0.5;
      svg("line", {x1: x0, x2: x1, y1: y, y2: y, class: k ? "grille" : "base"}, s);
      svg("text", {x: x0 - 8, y: y + 4, "text-anchor": "end", class: "tic"}, s).textContent = etiquettes[k];
    });
    svg("text", {x: x0, y: H - (o.basTexte || 4), class: "tic"}, s).textContent = tr(`${nf(n)} s ago`, `il y a ${nf(n)}\u00a0s`);
    svg("text", {x: x1, y: H - (o.basTexte || 4), "text-anchor": "end", class: "tic"}, s).textContent = tr("now", "maintenant");
    if (n >= 2) {
      const bas = new Array(n).fill(0);
      for (const x of o.series) {
        const pts = [];
        let d = "", aire = "", ouvert = false, debut = 0;
        for (let i = 0; i < n; i++) {
          const v = val(x, i);
          if (v == null && !o.empile) { if (ouvert) { aire += `L${X(i - 1).toFixed(1)},${y1}L${X(debut).toFixed(1)},${y1}Z`; } ouvert = false; continue; }
          const haut2 = (o.empile ? bas[i] : 0) + (v || 0);
          const px = X(i).toFixed(1), py = Y(haut2).toFixed(1);
          d += `${ouvert ? "L" : "M"}${px},${py}`;
          if (!ouvert) { debut = i; aire += `M${px},${o.empile ? Y(bas[i]).toFixed(1) : y1}`; }
          aire += `L${px},${py}`;
          pts.push([i, haut2]);
          ouvert = true;
        }
        if (o.empile) {
          for (let i = n - 1; i >= 0; i--) aire += `L${X(i).toFixed(1)},${Y(bas[i]).toFixed(1)}`;
          aire += "Z";
          for (let i = 0; i < n; i++) bas[i] += val(x, i) || 0;
          svg("path", {d: aire, class: "bande", style: `fill:${x.c}`}, s);
        } else {
          if (ouvert) aire += `L${X(n - 1).toFixed(1)},${y1}L${X(debut).toFixed(1)},${y1}Z`;
          if (o.aire !== false) svg("path", {d: aire, class: "lavis", style: `fill:${x.c}`}, s);
        }
        svg("path", {d, class: "serie", style: `stroke:${x.c}`}, s);
        const fin = pts[pts.length - 1];
        if (fin && fin[0] === n - 1 && !o.empile) svg("circle", {cx: X(fin[0]), cy: Y(fin[1]), r: 3.5, class: "point", style: `fill:${x.c}`}, s);
      }
    }
    // the hover layer: a crosshair that snaps to the nearest second, one readout for every series
    const viseur = svg("line", {y1: y0, y2: y1, class: "viseur", visibility: "hidden"}, s);
    const zone = svg("rect", {x: x0, y: 0, width: Math.max(1, x1 - x0), height: H, fill: "transparent"}, s);
    const suivre = (ev) => {
      if (n < 1) return;
      const r = s.getBoundingClientRect();
      const i = Math.max(0, Math.min(n - 1, Math.round(((ev.clientX - r.left - x0) / Math.max(1, x1 - x0)) * (n - 1))));
      viseur.setAttribute("x1", X(i)); viseur.setAttribute("x2", X(i)); viseur.setAttribute("visibility", "visible");
      const fmt = o.fmt || ((v) => `${nf(v, v < 10 && v % 1 ? 1 : 0)}${o.unite ? tr(` ${o.unite}`, `\u00a0${o.unite}`) : ""}`);
      const lignes = o.series.map((x) => ({c: x.c, valeur: val(x, i) == null ? "–" : fmt(val(x, i)), nom: x.nom}));
      if (o.empile && o.series.length > 1) lignes.push({valeur: fmt(o.series.reduce((a, x) => a + (val(x, i) || 0), 0)), nom: tr("in all", "en tout")});
      const ago = n - 1 - i;
      montrerBulle(ev.clientX, ev.clientY, ago === 0 ? tr("Now", "Maintenant") : tr(`${nf(ago)} s ago`, `Il y a ${nf(ago)}\u00a0s`), lignes);
    };
    zone.addEventListener("pointermove", suivre);
    zone.addEventListener("pointerdown", suivre);
    zone.addEventListener("pointerleave", () => { viseur.setAttribute("visibility", "hidden"); cacherBulle(); });
  }
  // columns: one per item, stacked parts. o: {items: [{titre, parts: [v...]}], parts: [{nom, c}], fmt, hauteur}
  function colonnes(boite, o) {
    boite._c = o;
    const W = boite.clientWidth;
    if (!W) return;
    const H = o.hauteur || 168;
    boite.style.height = `${H}px`;
    boite.textContent = "";
    const s = svg("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.titre || ""}, boite);
    const n = o.items.length;
    const haut = Math.max(0, ...o.items.map((it) => it.parts.reduce((a, v) => a + (v || 0), 0)));
    const max = o.max || sommet(Math.max(haut, 1));
    const ticks = [0, max / 2, max];
    const etiquettes = ticks.map((t) => (o.fmtTic || tic)(t));
    const x0 = Math.round(Math.max(...etiquettes.map((e) => e.length)) * 6.6 + 10), x1 = W - 2, y0 = 6, y1 = H - (o.basEtiquette ? 22 : 6);
    const Y = (v) => y1 - ((y1 - y0) * Math.min(v, max)) / max;
    ticks.forEach((t, k) => {
      const y = Math.round(Y(t)) + 0.5;
      svg("line", {x1: x0, x2: x1, y1: y, y2: y, class: k ? "grille" : "base"}, s);
      svg("text", {x: x0 - 8, y: y + 4, "text-anchor": "end", class: "tic"}, s).textContent = etiquettes[k];
    });
    if (!n) {
      boite.textContent = "";
      el("div", {class: "colonnes__vide doux"}, boite).textContent = o.vide || tr("After the first response", "Après la première réponse");
      return;
    }
    const pas = (x1 - x0) / n;
    const large = Math.max(2, Math.min(24, pas - Math.max(2, pas * 0.28)));
    // the labels under the columns: every one when they fit, else one in 2, 5, 10... (no two labels touch)
    const plusLong = o.basEtiquette ? Math.max(1, ...o.items.map((it, i) => String(o.basEtiquette(it, i) || "").length)) : 1;
    const chaque = [1, 2, 5, 10, 20, 50].find((k) => k * pas >= plusLong * 6.6 + 6) || 100;
    o.items.forEach((it, i) => {
      const cx = x0 + pas * (i + 0.5);
      let bas = 0;
      const vis = it.parts.map((v, k) => [v || 0, k]).filter(([v]) => v > 0);
      vis.forEach(([v, k], j) => {
        const yb = Y(bas), yh = Y(bas + v);
        const top = j === vis.length - 1;
        const h = Math.max(top ? 1.5 : 0, yb - yh - (j ? 2 : 0));   // a 2 px surface gap between the parts
        const yy = yb - (j ? 2 : 0) - h;
        if (h > 0) {
          const r = top ? Math.min(4, large / 2, h) : 0;
          const xg = cx - large / 2;
          const dd = r ? `M${xg},${yy + h}V${yy + r}Q${xg},${yy} ${xg + r},${yy}H${xg + large - r}Q${xg + large},${yy} ${xg + large},${yy + r}V${yy + h}Z`
            : `M${xg},${yy + h}V${yy}H${xg + large}V${yy + h}Z`;
          svg("path", {d: dd, style: `fill:${o.parts[k].c}`, class: "colonne"}, s);
        }
        bas += v;
      });
      if (o.basEtiquette && i % chaque === 0) svg("text", {x: cx, y: H - 5, "text-anchor": "middle", class: "tic"}, s).textContent = o.basEtiquette(it, i);
      const zone = svg("rect", {x: x0 + pas * i, y: 0, width: pas, height: H, fill: "transparent", tabindex: "-1"}, s);
      const montrer = (ev) => montrerBulle(ev.clientX, ev.clientY, it.titre,
        [...o.parts.map((p, k) => ({c: p.c, valeur: (o.fmt || nf)(it.parts[k] || 0), nom: p.nom})), ...(it.extra || [])]);
      zone.addEventListener("pointermove", montrer);
      zone.addEventListener("pointerdown", montrer);
      zone.addEventListener("pointerleave", cacherBulle);
    });
  }
  // a thin bar split in parts: [[name, css color, share]]
  const partsBarre = (parts) => parts.filter((p) => p[2] > 0).map((p) => `<i style="width:${(p[2] * 100).toFixed(2)}%;background:${p[1]}"></i>`).join("");
  const legende = (parts, avecPart = true) => parts.map((p) => `<span class="cle" style="--c:${p[1]}">${esc(p[0])}${avecPart && p[2] != null ? ` <b>${pctFin(p[2])}</b>` : ""}</span>`).join("");
  const C = {gpu0: "var(--s-gpu0)", gpu1: "var(--s-gpu1)", ram: "var(--s-ram)", ssd: "var(--s-ssd)",
             lu: "var(--s-lu)", ecrit: "var(--s-ecrit)", reutilise: "var(--s-reutilise)", ecriture: "var(--accent-vif)", lecture: "var(--lecture)"};
  const MAISONS = [[tr("GPU 0", "Carte\u00a00"), C.gpu0], [tr("GPU 1", "Carte\u00a01"), C.gpu1], ["RAM", C.ram], ["SSD", C.ssd]];

  // the experts' split of a finished response, from its counts: GPU 0, the other GPU (or a copy over PCIe), the CPU
  function partsReponse(r) {
    if (!r || !Number.isFinite(+r.hit_rate)) return null;
    const pair = Number.isFinite(+r.pcie_share) ? +r.pcie_share : 0, t = +r.hit_rate;
    return [[tr("GPU 0", "Carte\u00a00"), C.gpu0, t * (1 - pair)], [tr("GPU 1 or PCIe", "Carte\u00a01 ou PCIe"), C.gpu1, pair], [tr("CPU", "Processeur"), C.ram, Math.max(0, (1 - t) * (1 - pair))]];
  }

  // ------------------------------------------------------------------ sections
  function init() {
    // the Overview's tiles
    const TUILES = [{id: "carte0", titre: tr("GPU 0", "Carte\u00a00"), icone: "carte"}, {id: "carte1", titre: tr("GPU 1", "Carte\u00a01"), icone: "carte"},
                    {id: "processeur", titre: tr("CPU", "Processeur"), icone: "processeur"}, {id: "ram", titre: "RAM", icone: "memoire"},
                    {id: "disque", titre: tr("Disk", "Disque"), icone: "disque"}, {id: "experts", titre: "Experts", icone: "experts"}];
    $("tuiles").innerHTML = TUILES.map((t) => `
      <div class="carte tuile" id="tuile-${t.id}">
        <div class="tuile__tete">${ic(t.icone, "ic ic--p")}<span id="tt-${t.id}">${esc(t.titre)}</span>${t.id === "experts"
          ? `<a class="tuile__lien" href="#experts">${tr("Open the map", "Ouvrir le plan")}</a>` : ""}</div>
        <div class="tuile__valeurs"><span class="tuile__valeur" id="tv-${t.id}">–</span></div>
        <div class="tuile__sous" id="ts-${t.id}"></div>
        ${t.id === "ram" ? `<div class="barre" id="tb-ram"><div class="barre__plein"></div></div>`
          : t.id === "experts" ? `<div class="repartition repartition--fine" id="tb-experts" aria-hidden="true"></div>`
          : `<div class="graphe graphe--mini" id="tg-${t.id}"></div>`}
      </div>`).join("");
    for (const b of document.querySelectorAll(".sous-onglet")) {
      b.onclick = () => montrerSousVue(b.dataset.sous, true);
      b.onkeydown = (e) => {                            // the arrow keys move between the sections (tabs pattern)
        const k = SOUS.indexOf(b.dataset.sous);
        const j = e.key === "ArrowRight" ? k + 1 : e.key === "ArrowLeft" ? k - 1 : e.key === "Home" ? 0 : e.key === "End" ? SOUS.length - 1 : null;
        if (j == null) return;
        e.preventDefault();
        const n = SOUS[(j + SOUS.length) % SOUS.length];
        montrerSousVue(n, true);
        $(`so-${n}`).focus();
      };
    }
    // the map's colors
    carte.mode = ["vivant", "place", "activite"].includes(memoire.lire("carte", "vivant")) ? memoire.lire("carte", "vivant") : "vivant";
    for (const b of document.querySelectorAll("#ex-mode button")) {
      b.setAttribute("aria-checked", String(b.dataset.v === carte.mode));
      b.onclick = () => {
        carte.mode = b.dataset.v;
        memoire.ecrire("carte", carte.mode);
        for (const x of document.querySelectorAll("#ex-mode button")) x.setAttribute("aria-checked", String(x === b));
        if (dernier) dessinerExperts(dernier);
      };
    }
    const toile = $("ex-canevas");
    toile.addEventListener("pointermove", (e) => survolCarte(e));
    toile.addEventListener("pointerdown", (e) => survolCarte(e));
    toile.addEventListener("pointerleave", () => { carte.survol = -1; peindreCarte(); cacherBulle(); });
    // the log
    for (const b of document.querySelectorAll("#journal-filtre button")) {
      b.onclick = () => {
        journal.filtre = b.dataset.v;
        for (const x of document.querySelectorAll("#journal-filtre button")) x.setAttribute("aria-checked", String(x === b));
        $("journal").dataset.filtre = journal.filtre;
        compterJournal();
        if (journal.suivre) allerEnBas();
      };
    }
    $("journal-suivre").onclick = () => poserSuivre($("journal-suivre").getAttribute("aria-checked") !== "true");
    $("journal-dernier").onclick = () => poserSuivre(true);
    $("journal").addEventListener("scroll", () => {
      const j = $("journal");
      const enBas = j.scrollHeight - j.scrollTop - j.clientHeight < 24;
      if (!enBas && journal.suivre && !journal.auto) poserSuivre(false);
      $("journal-dernier").hidden = enBas;
    });
    // a size change redraws the charts and the map at their new width
    if (window.ResizeObserver) {
      let attente = 0;
      new ResizeObserver(() => {
        cancelAnimationFrame(attente);
        attente = requestAnimationFrame(() => {
          for (const b of document.querySelectorAll(".graphe")) if (b._g && b.offsetParent) graphe(b, b._g);
          for (const b of document.querySelectorAll(".colonnes")) if (b._c && b.offsetParent) colonnes(b, b._c);
          if (carte.m && $("vue-experts").hidden === false) { carte.geo = null; peindreCarte(); }
        });
      }).observe(document.querySelector(".corps"));
    }
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { carte.couleurs = null; });
  }

  const sousVue = () => sous;
  function montrerSousVue(nom, parClic) {
    sous = SOUS.includes(nom) ? nom : "apercu";
    for (const b of document.querySelectorAll(".sous-onglet")) {
      const oui = b.dataset.sous === sous;
      b.setAttribute("aria-selected", String(oui));
      b.tabIndex = oui ? 0 : -1;
    }
    for (const n of SOUS) $(`sv-${n}`).hidden = n !== sous;
    cacherBulle();
    if (parClic) {
      const h = sous === "apercu" ? "#moniteur" : `#moniteur/${sous}`;
      if (location.hash !== h) history.replaceState(null, "", location.pathname + location.search + h);
      $("vue-moniteur").scrollTop = 0;
    }
    if (dernier) dessiner(dernier);
  }

  function dessiner(m) {
    dernier = m;
    if (sous === "apercu") apercu(m);
    else if (sous === "requetes") requetes(m);
    else if (sous === "creneaux") { lireCreneaux(); dessinerCreneaux(m); }
    else if (sous === "materiel") materiel(m);
    else if (sous === "journal") lireJournal();
  }

  // ---- Overview
  function apercu(m) {
    const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
    const req = m.requests || [], dern = req[0];
    const e = etatDe(live);
    // the model's status
    const libelles = {connexion: tr("Connecting…", "Connexion…"), chargement: tr("Loading the model", "Chargement du modèle"), lecture: tr("Reading the message", "Lecture du message"), reflexion: tr("Thinking", "Réflexion"),
                      ecriture: tr("Writing", "Écriture"), repos: tr("Idle", "Au repos"), attente: live.state === "unloaded" ? tr("Model unloaded", "Modèle déchargé") : live.state === "asleep" ? tr("Asleep", "En veille") : tr("Waiting", "En attente")};
    $("etat-libelle").textContent = libelles[e] || tr("Idle", "Au repos");
    for (const b of document.querySelectorAll("#etat-badges .badge")) b.classList.toggle("allume", b.dataset.b === e || (b.dataset.b === "attente" && live.queued > 0));
    let detail = [], part = 0, ton = null;
    if (e === "chargement") {
      part = ((live.load || {}).percent || 0) / 100; ton = "lecture";
      detail = [(live.load || {}).percent != null ? tr(`${nf(live.load.percent)}%`, `${nf(live.load.percent)}\u00a0%`) : null];
    } else if (e === "lecture") {
      const lu = partLue(live); part = lu || 0; ton = "lecture";
      detail = [tr(`${nf(live.prompt_tokens)} tokens`, `${nf(live.prompt_tokens)}\u00a0jetons`), lu != null ? tr(`about ${nf(lu * 100)}%`, `environ ${nf(lu * 100)}\u00a0%`) : null,
                live.prefill_tok_s_mean ? tr(`${nf(live.prefill_tok_s_mean)} tokens/s`, `${nf(live.prefill_tok_s_mean)}\u00a0jetons/s`) : null];
    } else if (e === "reflexion" || e === "ecriture") {
      ton = e === "reflexion" ? "reflexion" : null;
      const max = enCours && reglages.longueur > 0 ? reglages.longueur : 0;
      part = max ? (live.generated || 0) / max : 0;
      detail = [trN(live.generated, `${nf(live.generated)} token written`, `${nf(live.generated)} tokens written`, `${nf(live.generated)}\u00a0jeton écrit`, `${nf(live.generated)}\u00a0jetons écrits`), live.tok_s ? tr(`${nf(live.tok_s, 1)} tokens/s`, `${nf(live.tok_s, 1)}\u00a0jetons/s`) : null, live.elapsed_s != null ? tr(`${nf(live.elapsed_s, 1)} s`, `${nf(live.elapsed_s, 1)}\u00a0s`) : null];
    } else if (dern) {
      detail = [tr(`Last response: ${nf(dern.output_tokens)} ${trN(dern.output_tokens, "token", "tokens", "jeton", "jetons")}${dern.decode_tok_s ? ` at ${nf(dern.decode_tok_s, 1)} tokens/s` : ""}`, `Dernière réponse\u00a0: ${nf(dern.output_tokens)}\u00a0${trN(dern.output_tokens, "token", "tokens", "jeton", "jetons")}${dern.decode_tok_s ? ` à ${nf(dern.decode_tok_s, 1)}\u00a0jetons/s` : ""}`), ilYa(dern.time * 1000)];
    } else {
      detail = [tr("Waiting for a question", "En attente d'une question")];
    }
    $("etat-detail").innerHTML = morceaux(detail) || "&nbsp;";
    const b = $("etat-barre");
    b.querySelector(".barre__plein").style.width = `${Math.max(0, Math.min(100, part * 100)).toFixed(1)}%`;
    if (ton) b.dataset.ton = ton; else delete b.dataset.ton;

    // writing, all slots
    const slots = live.slots || {total: 1, active: 0};
    const ecrit = live.state === "generating";
    const ecr = ecrit ? live.tok_s : dern ? dern.decode_tok_s : null;
    chiffre("vv-ecr", "vu-ecr", ecr == null ? null : nf(ecr, 1));
    $("vc-ecr-note").textContent = ecrit ? tr("now", "maintenant") : dern ? tr("last response", "dernière réponse") : "";
    $("vs-ecr").innerHTML = morceaux([
      slots.total > 1 ? tr(`${nf(slots.total)} slots · ${nf(slots.active)} busy`, `${nf(slots.total)}\u00a0créneaux · ${nf(slots.active)} ${trN(slots.active, "busy", "busy", "occupé", "occupés")}`) : null,
      ecrit ? tr(`${nf(live.generated)} ${trN(live.generated, "token", "tokens", "jeton", "jetons")} so far`, `${nf(live.generated)}\u00a0${trN(live.generated, "token", "tokens", "jeton", "jetons")} pour l'instant`) : dern ? tr(`${nf(dern.output_tokens)} ${trN(dern.output_tokens, "token", "tokens", "jeton", "jetons")}`, `${nf(dern.output_tokens)}\u00a0${trN(dern.output_tokens, "token", "tokens", "jeton", "jetons")}`) : tr("no response yet", "pas encore de réponse"),
      ecrit ? null : dern && dern.drafts_offered ? tr(`drafts ${pct(dern.drafts_accepted / dern.drafts_offered)} accepted`, `${pct(dern.drafts_accepted / dern.drafts_offered)} des brouillons acceptés`) : null]);
    graphe($("g-ecr"), {titre: tr("Writing speed over the last minute", "Vitesse d'écriture sur la dernière minute"), series: [{nom: tr("Writing", "Écriture"), c: C.ecriture, v: h.tok_s}], unite: tr("tokens/s", "jetons/s"), plancher: 10});
    // reading: this message, otherwise the last long one (a short one is read in an instant)
    // the same rule as a finished response's: a speed only for a message of 256 tokens or more (a short one is read at once)
    const longue = req.find((r) => lectureDe(r) != null);
    const lit = (live.state === "reading" || live.state === "generating") && live.prefill_tok_s_mean > 0 && (live.prompt_tokens || 0) >= 256;
    const lec = lit ? live.prefill_tok_s_mean : longue ? lectureDe(longue) : null;
    chiffre("vv-lec", "vu-lec", lec == null || lec <= 0 ? null : nf(lec));
    $("vc-lec-note").textContent = lit ? tr("this message", "ce message") : longue ? tr("last long message", "dernier long message") : "";
    $("vs-lec").innerHTML = lit ? morceaux([tr(`${nf(live.prompt_tokens)} tokens`, `${nf(live.prompt_tokens)}\u00a0jetons`), live.state === "reading"
      ? (partLue(live) != null ? tr(`about ${nf(partLue(live) * 100)}% read`, `environ ${nf(partLue(live) * 100)}\u00a0% lus`) : null) : tr("read", "lus")])
      : longue ? morceaux([tr(`${nf(longue.prompt_tokens - (longue.reused || 0))} tokens in ${secondes(longue.prompt_ms / 1000)}`, `${nf(longue.prompt_tokens - (longue.reused || 0))}\u00a0jetons en ${secondes(longue.prompt_ms / 1000)}`),
                          longue.prompt_tokens ? tr(`${pctFin((longue.reused || 0) / longue.prompt_tokens)} cached`, `${pctFin((longue.reused || 0) / longue.prompt_tokens)} en cache`) : null])
      : morceaux([tr("after a message of 256 tokens or more", "après un message de 256\u00a0jetons ou plus")]);
    graphe($("g-lec"), {titre: tr("Reading speed over the last minute", "Vitesse de lecture sur la dernière minute"), series: [{nom: tr("Reading", "Lecture"), c: C.lecture, v: h.prefill_tok_s_mean}], unite: tr("tokens/s", "jetons/s"), plancher: 100});

    // tiles: the two GPUs, the CPU, RAM, disk, the experts
    const cartesHist = h.gpus || [];
    for (const k of [0, 1]) {
      const g = (hw.gpus || [])[k];
      $(`tuile-carte${k}`).hidden = !g && k === 1;
      if (!g) { tuile(`carte${k}`, null); $(`ts-carte${k}`).innerHTML = morceaux([tr("no reading", "aucune mesure")]); continue; }
      tuile(`carte${k}`, g.util == null ? null : nf(g.util), "%");
      $(`ts-carte${k}`).innerHTML = morceaux([g.mem_used != null ? tr(`${go(g.mem_used)} of ${go(g.mem_total, 0)} GB`, `${go(g.mem_used)} sur ${go(g.mem_total, 0)}\u00a0Go`) : null,
                                               g.temp != null ? tr(`${nf(g.temp)} °C`, `${nf(g.temp)}\u00a0°C`) : null, g.power != null ? tr(`${nf(g.power)} W`, `${nf(g.power)}\u00a0W`) : null]);
      const hg = cartesHist.find((x) => x.index === g.index) || cartesHist[k] || {};
      graphe($(`tg-carte${k}`), {titre: tr(`GPU ${k} load`, `Charge de la carte\u00a0${k}`), series: [{nom: tr("Load", "Charge"), c: C.ecriture, v: hg.util}], max: 100, unite: "%", hauteur: 46, vide: false, mini: true, fmtTic: () => ""});
    }
    tuile("processeur", hw.cpu == null ? null : nf(hw.cpu), "%");
    $("ts-processeur").innerHTML = morceaux([nomProcesseur(st), st.cores ? tr(`${nf(st.cores)} cores`, `${nf(st.cores)}\u00a0cœurs`) : null, st.threads ? tr(`${nf(st.threads)} threads`, `${nf(st.threads)}\u00a0threads`) : null]);
    graphe($("tg-processeur"), {titre: tr("CPU load", "Charge du processeur"), series: [{nom: tr("Load", "Charge"), c: C.ecriture, v: h.cpu}], max: 100, unite: "%", hauteur: 46, vide: false, fmtTic: () => ""});
    const ramPart = hw.ram_total ? hw.ram_used / hw.ram_total : 0;
    tuile("ram", hw.ram_used == null ? null : go(hw.ram_used), hw.ram_total ? tr(`of ${go(hw.ram_total)} GB`, `sur ${go(hw.ram_total)}\u00a0Go`) : tr("GB", "Go"));
    const exRam = ((m.experts || {}).tiers || {}).ram;
    $("ts-ram").innerHTML = morceaux([hw.ram_total ? tr(`${go(hw.ram_total - hw.ram_used)} GB free`, `${go(hw.ram_total - hw.ram_used)}\u00a0Go libres`) : null,
                                      exRam && exRam.bytes ? tr(`experts ${go(exRam.bytes)} GB`, `experts ${go(exRam.bytes)}\u00a0Go`) : null]);
    const rb = $("tb-ram");
    rb.querySelector(".barre__plein").style.width = `${(Math.min(1, ramPart) * 100).toFixed(1)}%`;
    if (ramPart > 0.92) rb.dataset.ton = "danger"; else delete rb.dataset.ton;
    const dl = hw.disk_read_mb, dw = hw.disk_write_mb;
    tuile("disque", dl == null ? null : dl >= 1000 ? nf(dl / 1024, 2) : nf(dl, dl < 10 ? 1 : 0), dl == null ? "" : dl >= 1000 ? tr("GB/s", "Go/s") : tr("MB/s", "Mo/s"));
    $("ts-disque").innerHTML = morceaux([dl == null ? tr("no reading", "aucune mesure") : tr("read", "lecture"), dw != null ? tr(`write ${debit(dw)}`, `écriture ${debit(dw)}`) : null]);
    graphe($("tg-disque"), {titre: tr("Disk reads", "Lectures du disque"), series: [{nom: tr("Read", "Lecture"), c: C.lecture, v: h.disk_read_mb}], unite: tr("MB/s", "Mo/s"), hauteur: 46, vide: false, plancher: 1, fmtTic: () => ""});
    // the experts: lookups a second now, and where they were served
    const ex = resumeExperts(m);
    $("tuile-experts").hidden = !ex;
    if (ex) {
      tuile("experts", ex.total > 0 ? parS(ex.total) : ex.carte ? "0" : null, ex.carte ? tr("lookups/s", "consultations/s") : "");
      const parts = ex.parts || partsReponse(dern);
      $("ts-experts").innerHTML = parts ? morceaux(parts.filter((p) => p[2] > 0).map((p) => `${p[0]} ${pctFin(p[2])}`)) :
        morceaux([ex.carte ? tr("after the first response", "après la première réponse") : tr("no expert map from this engine", "aucun plan des experts de ce moteur")]);
      $("tb-experts").innerHTML = parts ? partsBarre(parts) : "";
    }

    // context
    const ctx = eng.max_context || 0;
    let utilise = 0;
    if (live.state === "reading" || live.state === "generating") utilise = (live.prompt_tokens || 0) + (live.generated || 0);
    else if (dern) utilise = (dern.prompt_tokens || 0) + (dern.output_tokens || 0);
    const frac = ctx ? Math.min(1, utilise / ctx) : 0;
    $("ctx-plein").setAttribute("stroke-dasharray", `${(235.6 * frac).toFixed(1)} 314.2`);
    $("ctx-plein").style.opacity = 235.6 * frac >= 3 ? "1" : "0";
    $("ctx-pct").textContent = tr(`${frac > 0 && frac < 0.01 ? "< 1" : nf(frac * 100)}%`, `${frac > 0 && frac < 0.01 ? "<\u00a01" : nf(frac * 100)}\u00a0%`);
    $("ctx-sous").textContent = ctx ? tr(`${kf(utilise)} of ${kf(ctx)} tokens`, `${kf(utilise)} sur ${kf(ctx)}\u00a0jetons`) : "–";
    const kv = {int8: tr("8-bit", "8\u00a0bits"), q4_0: tr("4-bit", "4\u00a0bits"), fp16: tr("16-bit", "16\u00a0bits"), f16: tr("16-bit", "16\u00a0bits"), bf16: tr("16-bit", "16\u00a0bits"), "fp8+fp4": tr("8- and 4-bit", "8 et 4\u00a0bits")}[eng.kv] || eng.kv;
    const conv = m.conversation || {};
    faits($("cache-faits"), [
      [tr("Context size", "Taille du contexte"), ctx ? tr(`${nf(ctx)} tokens`, `${nf(ctx)}\u00a0jetons`) : null],
      [tr("In use", "Utilisé"), ctx ? tr(`${nf(utilise)} tokens${live.state === "reading" || live.state === "generating" ? "" : dern ? " (last response)" : ""}`, `${nf(utilise)}\u00a0${trN(utilise, "token", "tokens", "jeton", "jetons")}${live.state === "reading" || live.state === "generating" ? "" : dern ? " (réponse finie)" : ""}`) : null],
      [tr("Context memory", "Mémoire du contexte"), kv || null],
      [tr("Kept conversations", "Conversations gardées"), conv.parked != null ? `${nf(conv.parked)}${conv.bytes ? tr(` · ${go(conv.bytes)} GB`, ` · ${go(conv.bytes)}\u00a0Go`) : ""}` : null],
      [tr("Restored", "Restaurées"), conv.restored != null ? `${nf(conv.restored)}${conv.restored_ms ? tr(` · ${nf(conv.restored_ms, 1)} ms`, ` · ${nf(conv.restored_ms, 1)}\u00a0ms`) : ""}` : null],
      [tr("Evicted", "Évincées"), conv.evictions != null ? nf(conv.evictions) : null],
    ]);

    // last response
    if (dern) {
      const [cls, texte] = FINS[dern.finish] || ["", dern.finish || "–"];
      $("derniere-quand").innerHTML = morceaux([`#${numero(dern.id)}`, quand(dern.time * 1000, true)]);
      const lect = lectureDe(dern), lus = Math.max(0, (dern.prompt_tokens || 0) - (dern.reused || 0));
      faits($("derniere-faits"), [
        ["Message", tr(`${nf(dern.prompt_tokens)} tokens`, `${nf(dern.prompt_tokens)}\u00a0${trN(dern.prompt_tokens, "token", "tokens", "jeton", "jetons")}`)],
        [tr("Reused from the cache", "Réutilisés depuis le cache"), dern.prompt_tokens ? `${nf(dern.reused || 0)} · ${pctFin((dern.reused || 0) / dern.prompt_tokens)}` : null],
        [tr("Read", "Lus"), lect != null ? tr(`${nf(lus)} at ${nf(lect)} tokens/s`, `${nf(lus)} à ${nf(lect)}\u00a0jetons/s`) : tr(`${nf(lus)} ${trN(lus, "token", "tokens", "jeton", "jetons")}`, `${nf(lus)}\u00a0${trN(lus, "token", "tokens", "jeton", "jetons")}`)],
        [tr("First token", "Premier jeton"), dern.ttft_s != null ? tr(`after ${secondes(dern.ttft_s)}`, `après ${secondes(dern.ttft_s)}`) : null],
        [tr("Written", "Écrits"), `${nf(dern.output_tokens)}${dern.decode_tok_s ? tr(` at ${nf(dern.decode_tok_s, 1)} tokens/s`, ` à ${nf(dern.decode_tok_s, 1)}\u00a0jetons/s`) : ""}`],
        [tr("Drafts accepted", "Brouillons acceptés"), dern.drafts_offered ? tr(`${nf(dern.drafts_accepted)} of ${nf(dern.drafts_offered)} · ${pct(dern.drafts_accepted / dern.drafts_offered)}`, `${nf(dern.drafts_accepted)} sur ${nf(dern.drafts_offered)} · ${pct(dern.drafts_accepted / dern.drafts_offered)}`) : null],
        [tr("Finish", "Fin"), `<span class="badge ${cls}">${esc(texte)}</span>`],
        [tr("Duration", "Durée"), secondes(dern.duration_s)],
      ]);
      const parts = partsReponse(dern);
      $("repartition").innerHTML = parts ? partsBarre(parts) : "";
      $("repartition-legende").innerHTML = parts ? legende(parts) : `<span class="doux">${tr("No expert counts for this response", "Pas de comptage des experts pour cette réponse")}</span>`;
      $("derniere-part-note").textContent = dern.ssd_share ? tr(`${pctFin(dern.ssd_share)} read from the SSD`, `${pctFin(dern.ssd_share)} lus sur le SSD`) : "";
    } else {
      $("derniere-quand").textContent = "";
      faits($("derniere-faits"), [[tr("Status", "État"), tr("No response yet", "Pas encore de réponse")]]);
      $("repartition").innerHTML = "";
      $("repartition-legende").innerHTML = `<span class="doux">${tr("After the first response", "Après la première réponse")}</span>`;
      $("derniere-part-note").textContent = "";
    }

    // records and totals
    const best = m.best || {}, t = m.totals || {};
    const rec = [];
    if (best.decode) rec.push(`<div class="record">${ic("trophee", "ic ic--p")}<span>${tr("Fastest writing", "Écriture la plus rapide")} <b>${tr(`${nf(best.decode.tok_s, 1)} tokens/s`, `${nf(best.decode.tok_s, 1)}\u00a0jetons/s`)}</b> <span class="doux">${morceauxEnLigne([tr(`${nf(best.decode.output_tokens)} tokens`, `${nf(best.decode.output_tokens)}\u00a0jetons`), `#${numero(best.decode.id)}`, quand(best.decode.time * 1000)])}</span></span></div>`);
    if (best.prefill) rec.push(`<div class="record">${ic("trophee", "ic ic--p")}<span>${tr("Fastest reading", "Lecture la plus rapide")} <b>${tr(`${nf(best.prefill.tok_s)} tokens/s`, `${nf(best.prefill.tok_s)}\u00a0jetons/s`)}</b> <span class="doux">${morceauxEnLigne([tr(`${nf(best.prefill.read_tokens)} tokens`, `${nf(best.prefill.read_tokens)}\u00a0jetons`), `#${numero(best.prefill.id)}`, quand(best.prefill.time * 1000)])}</span></span></div>`);
    $("records").innerHTML = rec.join("") || `<div class="record doux">${ic("trophee", "ic ic--p")}<span>${tr("Records appear after a few responses.", "Les records apparaissent après quelques réponses.")}</span></div>`;
    const lus = (t.prompt || 0) - (t.reused || 0);
    // since when: in the card's head (a server up since another day writes a long date, which would wrap a value)
    $("totaux-depuis").textContent = t.since ? tr(`since ${quand(t.since * 1000)}`, `depuis ${quand(t.since * 1000)}`) : "";
    faits($("totaux-faits"), t.requests ? [
      [tr("Responses", "Réponses"), nf(t.requests)],
      [tr("Tokens read", "Jetons lus"), `${nf(lus)}${t.prompt_ms > 0 && lus > 0 ? tr(` at ${nf(lus / (t.prompt_ms / 1000))} tokens/s`, ` à ${nf(lus / (t.prompt_ms / 1000))}\u00a0jetons/s`) : ""}`],
      [tr("Reused from the cache", "Réutilisés depuis le cache"), t.reused ? nf(t.reused) : tr("none", "aucun")],
      [tr("Tokens written", "Jetons écrits"), nf(t.written)],
    ] : [[tr("Responses", "Réponses"), tr("none yet", "aucune pour l'instant")]]);
  }
  // pieces inside a sentence (a record's details): the same unbreakable pieces, inline
  const morceauxEnLigne = (liste) => `<span class="morceaux-ligne">${morceaux(liste)}</span>`;
  function chiffre(idV, idU, texte) {
    $(idV).textContent = texte == null ? "–" : texte;
    $(idV).classList.toggle("est-vide", texte == null);
    $(idU).hidden = texte == null;
  }
  function tuile(id, texte, unite) {
    const vide = texte == null || texte === "–";
    $(`tv-${id}`).innerHTML = vide ? "–" : `${esc(texte)}${unite ? `<small>${esc(unite)}</small>` : ""}`;
    $(`tv-${id}`).classList.toggle("est-vide", vide);
  }

  // ---- Requests
  function requetes(m) {
    const live = m.live || {}, req = m.requests || [], t = m.totals || {};
    const q = live.queue || [];
    $("attente-nombre").textContent = q.length ? tr(`${nf(q.length)} waiting`, `${nf(q.length)} en attente`) : "";
    $("file-attente").innerHTML = q.length ? `<ul class="file">${q.map((w) => `<li>${morceaux([w.api === "anthropic" ? tr("Anthropic API", "API Anthropic") : tr("OpenAI API", "API OpenAI"),
      w.model || null, w.prompt_tokens != null ? tr(`${nf(w.prompt_tokens)} tokens`, `${nf(w.prompt_tokens)}\u00a0jetons`) : null, w.waited_s != null ? tr(`waiting for ${secondes(w.waited_s)}`, `en attente depuis ${secondes(w.waited_s)}`) : null])}</li>`).join("")}</ul>`
      : `<p class="doux vide-ligne">${tr("No request is waiting.", "Aucune requête en attente.")}${(live.slots || {}).total > 1 ? tr(` ${nf(live.slots.total)} slots serve requests side by side.`, ` ${nf(live.slots.total)}\u00a0créneaux servent les requêtes en parallèle.`) : tr(" One slot: a request waits while another runs.", " Un seul créneau\u00a0: une requête attend pendant qu'une autre est en cours.")}</p>`;
    $("requetes-nombre").textContent = t.requests ? tr(`${nf(Math.min(req.length, 12))} of ${nf(t.requests)} since ${quand(t.since * 1000)}`, `${nf(Math.min(req.length, 12))} sur ${nf(t.requests)} depuis ${quand(t.since * 1000)}`) : "";
    const corps = $("requetes-corps");
    $("table-requetes").dataset.unCreneau = String(((live.slots || {}).total || 1) <= 1 ? 1 : 0);
    corps.innerHTML = !req.length ? `<tr><td colspan="12" class="doux">${tr("No responses yet", "Pas encore de réponse")}</td></tr>` : req.slice(0, 12).map((r) => {
      const [cls, texte] = FINS[r.finish] || ["", r.finish || "–"];
      const lect = lectureDe(r);
      return `<tr><td>${esc(quand(r.time * 1000, true))}</td><td class="doux c-num">${esc(numero(r.id))}</td><td class="c-creneau">${r.slot == null ? "–" : nf(r.slot + 1)}</td>` +
        `<td class="c-point">${esc(pointDe(r.path))}</td><td><span class="badge ${cls}">${esc(texte)}</span></td>` +
        `<td class="num c-msg">${nf(r.prompt_tokens)}</td><td class="num c-reut">${nf(r.reused)}</td><td class="num c-ecrit">${nf(r.output_tokens)}</td>` +
        `<td class="num c-lec">${lect == null ? "–" : nf(lect)}</td><td class="num">${nf(r.decode_tok_s, 1)}</td>` +
        `<td class="num c-pj">${r.ttft_s == null ? "–" : secondes(r.ttft_s)}</td><td class="num c-duree">${secondes(r.duration_s)}</td></tr>`;
    }).join("");
    // tokens per response: reused, read, written, oldest on the left
    const parts = [{nom: tr("Reused", "Réutilisés"), c: C.reutilise}, {nom: tr("Read", "Lus"), c: C.lu}, {nom: tr("Written", "Écrits"), c: C.ecrit}];
    $("jetons-legende").innerHTML = parts.map((p) => `<span class="cle" style="--c:${p.c}">${esc(p.nom)}</span>`).join("");
    const items = req.slice(0, 12).reverse().map((r) => ({
      titre: `#${numero(r.id)} · ${quand(r.time * 1000, true)}`,
      parts: [r.reused || 0, Math.max(0, (r.prompt_tokens || 0) - (r.reused || 0)), r.output_tokens || 0],
      extra: [{valeur: secondes(r.duration_s), nom: tr("duration", "durée")}]}));
    colonnes($("g-jetons"), {titre: tr("Tokens per response", "Jetons par réponse"), items, parts, fmt: (v) => tr(`${nf(v)} ${trN(v, "token", "tokens", "jeton", "jetons")}`, `${nf(v)}\u00a0${trN(v, "token", "tokens", "jeton", "jetons")}`), hauteur: 180, vide: tr("No responses yet", "Pas encore de réponse"),
                              basEtiquette: (it) => it.titre.split(" · ")[0]});
  }

  // ---- Slots (/slots, read only while this section is open)
  async function lireCreneaux() {
    if (creneaux.enVol || Date.now() - creneaux.quand < 400) return;
    creneaux.enVol = true;
    try {
      const r = await fetch("slots", {cache: "no-store", headers: entetes()});
      if (!r.ok) throw await refus(r);
      creneaux.rangs = await r.json();
      creneaux.erreur = null;
    } catch (e) {
      creneaux.erreur = String((e && e.message) || e);
    }
    creneaux.quand = Date.now();
    creneaux.enVol = false;
    if (sous === "creneaux" && dernier) dessinerCreneaux(dernier);
  }
  function dessinerCreneaux(m) {
    const boite = $("creneaux");
    if (!creneaux.rangs) {
      boite.innerHTML = `<div class="carte vide doux">${creneaux.erreur ? tr(`The slots could not be read: ${esc(creneaux.erreur)}`, `Impossible de lire les créneaux\u00a0: ${esc(creneaux.erreur)}`) : tr("Reading the slots…", "Lecture des créneaux…")}</div>`;
      return;
    }
    if (!Array.isArray(creneaux.rangs) || !creneaux.rangs.length) {
      boite.innerHTML = `<div class="carte vide doux">${tr("The model is not loaded: no slot to show.", "Le modèle n'est pas chargé\u00a0: aucun créneau à montrer.")}</div>`;
      return;
    }
    const n = creneaux.rangs.length;
    boite.dataset.n = String(Math.min(n, 3));
    // one card per slot, built once, then filled at each reading
    if (boite.children.length !== n || !boite.querySelector(".creneau")) {
      boite.innerHTML = creneaux.rangs.map((_, i) => `
        <div class="carte creneau" id="cr-${i}">
          <div class="carte__tete"><span class="carte__titre">${tr(`Slot ${i + 1}`, `Créneau ${i + 1}`)}</span><span class="badge" id="cr-etat-${i}"></span></div>
          <div class="vitesse__chiffre"><span class="vitesse__valeur vitesse__valeur--petit" id="cr-v-${i}">–</span><span class="vitesse__unite" id="cr-u-${i}">${tr("tokens/s", "jetons/s")}</span></div>
          <div class="vitesse__sous" id="cr-s-${i}"></div>
          <div class="ligne-barre"><span>${tr("Context used", "Contexte utilisé")}</span><span class="doux" id="cr-ctx-t-${i}"></span></div>
          <div class="barre" id="cr-ctx-${i}"><div class="barre__plein"></div></div>
          <div class="faits-ligne" id="cr-f-${i}"></div>
          <div class="creneau__bloc"><div class="ligne-barre"><span>${tr("Drafts accepted, by position", "Brouillons acceptés, par position")}</span><span class="doux" id="cr-acc-t-${i}"></span></div>
            <div class="colonnes colonnes--petites" id="cr-acc-${i}"></div></div>
          <div class="creneau__bloc"><div class="ligne-barre"><span>${tr("Tokens per window", "Jetons par fenêtre")}</span><span class="doux" id="cr-dl-t-${i}"></span></div>
            <div class="graphe graphe--petit" id="cr-dl-${i}"></div></div>
          <div class="creneau__bloc"><div class="ligne-barre"><span>${tr("Its experts", "Ses experts")}</span><span class="doux" id="cr-ex-t-${i}"></span></div>
            <div class="creneau__zone"><div class="repartition" id="cr-ex-${i}" aria-hidden="true"></div>
            <div class="repartition-legende" id="cr-ex-l-${i}"></div></div></div>
        </div>`).join("");
    }
    // /slots and /metrics are read one after the other: at the end of a response the slots may still say "decoding" while
    // /metrics, which the header's pill shows, says nothing runs; then the slots show their last figures, idle - never a
    // "Writing" slot beside an "Idle" pill (whichever of the two readings is newer)
    const live = (m && m.live) || {};
    const fini = live.state === "idle" && !((live.slots || {}).active > 0);
    creneaux.rangs.forEach((s0, i) => {
      const s = fini && (s0.is_processing || s0.state === "decoding" || s0.state === "prefill") ? {...s0, state: "idle", is_processing: false} : s0;
      const etat = s.state === "decoding" ? ["badge--ecriture allume", tr("Writing", "Écriture")] : s.state === "prefill" ? ["badge--lecture allume", tr("Reading", "Lecture")] : ["", tr("Idle", "Au repos")];
      const be = $(`cr-etat-${i}`);
      be.className = `badge ${etat[0]}`;
      be.textContent = etat[1];
      if (s.state === "decoding") { chiffre(`cr-v-${i}`, `cr-u-${i}`, nf(s.tok_s, 1)); }
      else if (s.state === "prefill") {
        const p = s.prompt_tokens ? (s.prefill_done || 0) / s.prompt_tokens : null;
        $(`cr-v-${i}`).textContent = p == null ? tr("Reading", "Lecture") : tr(`${nf(p * 100)}%`, `${nf(p * 100)}\u00a0%`);
        $(`cr-u-${i}`).hidden = false;
        $(`cr-u-${i}`).textContent = tr("read", "lus");
      } else { $(`cr-v-${i}`).textContent = tr("Idle", "Au repos"); $(`cr-u-${i}`).hidden = true; }
      if (s.state === "decoding") $(`cr-u-${i}`).textContent = tr("tokens/s", "jetons/s");
      $(`cr-s-${i}`).innerHTML = morceaux(s.is_processing ? [pointDe(s.path), s.api === "anthropic" ? tr("Anthropic API", "API Anthropic") : s.api ? tr("OpenAI API", "API OpenAI") : null,
        s.started ? tr(`started ${quand(s.started * 1000, true)}`, `début ${quand(s.started * 1000, true)}`) : null] : [tr("figures of its last request", "chiffres de sa dernière requête")]);
      const ctxPart = s.n_ctx ? Math.min(1, (s.ctx_used || 0) / s.n_ctx) : 0;
      $(`cr-ctx-${i}`).querySelector(".barre__plein").style.width = `${(ctxPart * 100).toFixed(1)}%`;
      $(`cr-ctx-t-${i}`).textContent = s.n_ctx ? tr(`${kf(s.ctx_used || 0)} of ${kf(s.n_ctx)} tokens`, `${kf(s.ctx_used || 0)} sur ${kf(s.n_ctx)}\u00a0jetons`) : "–";
      faitsLigne($(`cr-f-${i}`), s.is_processing ? [
        ["Message", tr(`${nf(s.prompt_tokens)} tokens${s.reused ? ` · ${nf(s.reused)} reused` : ""}`, `${nf(s.prompt_tokens)}\u00a0jetons${s.reused ? ` · ${nf(s.reused)} ${trN(s.reused, "reused", "reused", "réutilisé", "réutilisés")}` : ""}`)],
        [tr("Written", "Écrits"), tr(`${nf(s.generated)}${s.max_tokens ? ` of ${nf(s.max_tokens)} at most` : ""}`, `${nf(s.generated)}${s.max_tokens ? ` sur ${nf(s.max_tokens)} au maximum` : ""}`)],
        [tr("First token", "Premier jeton"), s.ttft_s != null ? tr(`after ${secondes(s.ttft_s)}`, `après ${secondes(s.ttft_s)}`) : s.state === "prefill" ? tr("after the reading", "après la lecture") : null],
      ] : [
        [tr("Drafts accepted", "Brouillons acceptés"), s.drafts_offered ? tr(`${nf(s.drafts_accepted)} of ${nf(s.drafts_offered)} · ${pct(s.drafts_accepted / s.drafts_offered)}`, `${nf(s.drafts_accepted)} sur ${nf(s.drafts_offered)} · ${pct(s.drafts_accepted / s.drafts_offered)}`) : tr("none", "aucun")],
      ]);
      // acceptance by draft position: the share of drafts kept at position 1, 2, ...
      const acc = s.accept_pos || [];
      $(`cr-acc-t-${i}`).textContent = s.drafts_offered ? tr(`${pct(s.drafts_accepted / s.drafts_offered)} in all`, `${pct(s.drafts_accepted / s.drafts_offered)} en tout`) : tr("no drafts", "aucun brouillon");
      colonnes($(`cr-acc-${i}`), {titre: tr("Drafts accepted by position", "Brouillons acceptés par position"), parts: [{nom: tr("accepted", "acceptés"), c: C.ecriture}], max: 1, hauteur: 92,
        vide: tr("No drafts in its last request", "Aucun brouillon dans sa dernière requête"),
        fmt: (v) => pct(v), fmtTic: (v) => tr(`${nf(v * 100)}%`, `${nf(v * 100)}\u00a0%`), basEtiquette: (it, k) => String(k + 1),
        items: acc.map((v, k) => ({titre: tr(`Draft position ${k + 1}`, `Position ${k + 1} du brouillon`), parts: [v]}))});
      const dl = (s.accept_hist || []).filter((v) => v != null);
      $(`cr-dl-t-${i}`).textContent = s.draft_len != null ? tr(`${nf(s.draft_len, 2)} on average`, `${nf(s.draft_len, 2)} en moyenne`) : dl.length ? tr(`${nf(dl.reduce((a, v) => a + v, 0) / dl.length, 2)} on average`, `${nf(dl.reduce((a, v) => a + v, 0) / dl.length, 2)} en moyenne`) : "–";
      graphe($(`cr-dl-${i}`), {titre: tr("Tokens written per verify window, by second", "Jetons écrits par fenêtre de vérification, seconde par seconde"), series: [{nom: tr("Tokens per window", "Jetons par fenêtre"), c: C.ecriture, v: s.accept_hist || []}],
        hauteur: 92, bande: 22, basTexte: 5, plancher: 2, unite: tr("tokens", "jetons")});   // the drafts' columns beside it: 92 px, base 70, labels 87
      const hh = s.hit;
      const parts = hh ? [[tr("GPU 0", "Carte\u00a00"), C.gpu0, hh.vram], [tr("GPU 1 or PCIe", "Carte\u00a01 ou PCIe"), C.gpu1, hh.peer], [tr("CPU", "Processeur"), C.ram, hh.cpu]] : null;
      $(`cr-ex-${i}`).innerHTML = parts ? partsBarre(parts) : "";
      $(`cr-ex-l-${i}`).innerHTML = parts ? legende(parts) : `<span class="doux">${tr("No expert counts yet", "Pas encore de comptage des experts")}</span>`;
      // a rate only while the slot works (the server keeps its last one 2.5 s after the end: never "Idle" beside 18k/s)
      $(`cr-ex-t-${i}`).textContent = hh && s.is_processing && hh.lookups_s ? tr(`${parS(hh.lookups_s)} lookups/s`, `${parS(hh.lookups_s)}\u00a0consultations/s`) : hh ? tr("idle", "au repos") : "";
    });
  }

  // ---- Hardware
  function materiel(m) {
    const hw = m.hardware || {}, st = m.hardware_static || {}, h = m.history || {}, ex = (m.experts || {}).tiers || {};
    const gpus = hw.gpus || [];
    const boite = $("materiel-cartes");
    if (boite.children.length !== gpus.length || !boite.querySelector(".gpu")) {
      boite.innerHTML = gpus.map((g, k) => `
        <div class="carte gpu" id="gp-${k}">
          <div class="carte__tete"><span class="carte__titre">${tr(`GPU ${esc(g.index)}`, `Carte\u00a0${esc(g.index)}`)}</span><span class="doux petit" id="gp-nom-${k}"></span></div>
          <div class="gpu__chiffres">
            <div class="gpu__chiffre"><span class="tuile__mini">${tr("Load", "Charge")}</span><span class="gpu__valeur" id="gp-util-${k}">–</span></div>
            <div class="gpu__chiffre"><span class="tuile__mini">${tr("Power", "Consommation")}</span><span class="gpu__valeur" id="gp-w-${k}">–</span></div>
            <div class="gpu__chiffre"><span class="tuile__mini">${tr("Temperature", "Température")}</span><span class="gpu__valeur" id="gp-t-${k}">–</span></div>
            <div class="gpu__chiffre"><span class="tuile__mini">${tr("PCIe link", "Lien PCIe")}</span><span class="gpu__valeur" id="gp-l-${k}">–</span></div>
          </div>
          <div class="ligne-barre"><span>${tr("Memory", "Mémoire")}</span><span class="doux" id="gp-mem-t-${k}"></span></div>
          <div class="repartition repartition--memoire" id="gp-mem-${k}" aria-hidden="true"></div>
          <div class="repartition-legende" id="gp-mem-l-${k}"></div>
          <div class="gpu__graphes">
            <div><div class="graphe__titre">${tr("Load", "Charge")} <span class="doux">%</span></div><div class="graphe graphe--petit" id="gp-g-util-${k}"></div></div>
            <div><div class="graphe__titre">${tr("Power", "Consommation")} <span class="doux">W</span></div><div class="graphe graphe--petit" id="gp-g-w-${k}"></div></div>
            <div><div class="graphe__titre">${tr("Temperature", "Température")} <span class="doux">°C</span></div><div class="graphe graphe--petit" id="gp-g-t-${k}"></div></div>
            <div><div class="graphe__titre">${tr("PCIe traffic", "Trafic PCIe")} <span class="doux">${tr("MB/s", "Mo/s")}</span><span class="legende legende--titre" id="gp-pcie-l-${k}"></span></div><div class="graphe graphe--petit" id="gp-g-p-${k}"></div></div>
          </div>
        </div>`).join("") || `<div class="carte vide doux">${tr("No GPU reading.", "Aucune mesure des cartes.")}</div>`;
    }
    gpus.forEach((g, k) => {
      const nom = ((st.gpus || []).find((x) => x.index === g.index) || {}).name;
      $(`gp-nom-${k}`).textContent = nom || "";
      $(`gp-util-${k}`).innerHTML = g.util == null ? "–" : `${nf(g.util)}<small>%</small>`;
      $(`gp-w-${k}`).innerHTML = g.power == null ? "–" : `${nf(g.power)}<small>${g.power_limit ? tr(`of ${nf(g.power_limit)} W`, `sur ${nf(g.power_limit)}\u00a0W`) : "W"}</small>`;
      $(`gp-t-${k}`).innerHTML = g.temp == null ? "–" : `${nf(g.temp)}<small>°C</small>`;
      $(`gp-l-${k}`).innerHTML = g.pcie_gen ? `Gen ${nf(g.pcie_gen)}<small>×${nf(g.pcie_width)}${g.pcie_gen_max && g.pcie_gen_max !== g.pcie_gen ? ` · Gen ${nf(g.pcie_gen_max)} max` : ""}</small>` : "–";
      // its memory: the experts it keeps (the engine's own figures), the rest (weights, context, work buffers)
      const tier = k === 0 ? ex.main : k === 1 ? ex.peer : null;
      const used = g.mem_used, total = g.mem_total;
      $(`gp-mem-t-${k}`).textContent = used != null && total ? tr(`${go(used)} of ${go(total, 0)} GB`, `${go(used)} sur ${go(total, 0)}\u00a0Go`) : "–";
      const parts = used != null && total ? (tier && tier.bytes ? [["Experts", k === 0 ? C.gpu0 : C.gpu1, Math.min(used, tier.bytes) / total],
        [tr("Weights, context and work buffers", "Poids, contexte et tampons de travail"), C.reutilise, Math.max(0, used - tier.bytes) / total]] : [[tr("In use", "Utilisée"), k === 0 ? C.gpu0 : C.gpu1, used / total]]) : [];
      $(`gp-mem-${k}`).innerHTML = partsBarre(parts);
      $(`gp-mem-l-${k}`).innerHTML = parts.map((p) => `<span class="cle" style="--c:${p[1]}">${esc(p[0])} <b>${tr(`${go(p[2] * total)} GB`, `${go(p[2] * total)}\u00a0Go`)}</b></span>`).join("");
      const hg = (h.gpus || []).find((x) => x.index === g.index) || {};
      graphe($(`gp-g-util-${k}`), {titre: tr(`GPU ${g.index} load`, `Charge de la carte\u00a0${g.index}`), series: [{nom: tr("Load", "Charge"), c: C.ecriture, v: hg.util}], max: 100, unite: "%", hauteur: 84});
      graphe($(`gp-g-w-${k}`), {titre: tr(`GPU ${g.index} power`, `Consommation de la carte\u00a0${g.index}`), series: [{nom: tr("Power", "Consommation"), c: C.ecriture, v: hg.power}], max: g.power_limit || null, plancher: 50, unite: "W", hauteur: 84});
      graphe($(`gp-g-t-${k}`), {titre: tr(`GPU ${g.index} temperature`, `Température de la carte\u00a0${g.index}`), series: [{nom: tr("Temperature", "Température"), c: C.ecriture, v: hg.temp}], max: 100, unite: "°C", hauteur: 84});
      const pcie = [{nom: tr("To the GPU", "Vers la carte"), c: C.lu, v: hg.pcie_rx_mb}, {nom: tr("From the GPU", "Depuis la carte"), c: C.ecrit, v: hg.pcie_tx_mb}];
      $(`gp-pcie-l-${k}`).innerHTML = pcie.map((p) => `<span class="cle cle--trait" style="--c:${p.c}">${esc(p.nom)}</span>`).join("");
      graphe($(`gp-g-p-${k}`), {titre: tr(`GPU ${g.index} PCIe traffic`, `Trafic PCIe de la carte\u00a0${g.index}`), series: pcie, plancher: 10, unite: tr("MB/s", "Mo/s"), hauteur: 84, aire: false});
    });
    // the machine: CPU, RAM, disk
    const mach = $("materiel-machine");
    if (!mach.querySelector(".machine")) {
      mach.innerHTML = `
        <div class="carte machine"><div class="carte__tete"><span class="carte__titre">${tr("CPU", "Processeur")}</span><span class="doux petit" id="mc-nom"></span></div>
          <div class="vitesse__chiffre"><span class="vitesse__valeur vitesse__valeur--petit" id="mc-v">–</span><span class="vitesse__unite" id="mc-u">${tr("% load", "% de charge")}</span></div>
          <div class="vitesse__sous" id="mc-s"></div><div class="graphe graphe--petit" id="mc-g"></div></div>
        <div class="carte machine"><div class="carte__tete"><span class="carte__titre">RAM</span><span class="doux petit" id="mr-note"></span></div>
          <div class="vitesse__chiffre"><span class="vitesse__valeur vitesse__valeur--petit" id="mr-v">–</span><span class="vitesse__unite" id="mr-u"></span></div>
          <div class="repartition repartition--memoire" id="mr-b" aria-hidden="true"></div><div class="repartition-legende" id="mr-l"></div></div>
        <div class="carte machine"><div class="carte__tete"><span class="carte__titre">${tr("Disk", "Disque")}</span><span class="legende" id="md-l"></span></div>
          <div class="vitesse__chiffre"><span class="vitesse__valeur vitesse__valeur--petit" id="md-v">–</span><span class="vitesse__unite" id="md-u">${tr("MB/s read", "Mo/s en lecture")}</span></div>
          <div class="vitesse__sous" id="md-s"></div><div class="graphe graphe--petit" id="md-g"></div></div>`;
    }
    $("mc-nom").textContent = nomProcesseur(st) || "";
    chiffre("mc-v", "mc-u", hw.cpu == null ? null : nf(hw.cpu));
    $("mc-s").innerHTML = morceaux([st.cores ? tr(`${nf(st.cores)} cores`, `${nf(st.cores)}\u00a0cœurs`) : null, st.threads ? tr(`${nf(st.threads)} threads`, `${nf(st.threads)}\u00a0threads`) : null]);
    graphe($("mc-g"), {titre: tr("CPU load", "Charge du processeur"), series: [{nom: tr("Load", "Charge"), c: C.ecriture, v: h.cpu}], max: 100, unite: "%", hauteur: 84});
    const exRam = ex.ram && ex.ram.bytes ? Math.min(ex.ram.bytes, hw.ram_used || 0) : 0;
    if (hw.ram_total) {
      $("mr-v").textContent = go(hw.ram_used);
      $("mr-u").hidden = false;
      $("mr-u").textContent = tr(`of ${go(hw.ram_total)} GB in use`, `sur ${go(hw.ram_total)}\u00a0Go utilisés`);
      const parts = [["Experts", C.ram, exRam / hw.ram_total], [tr("Everything else", "Tout le reste"), C.reutilise, Math.max(0, hw.ram_used - exRam) / hw.ram_total]].filter((p) => p[2] > 0);
      $("mr-b").innerHTML = partsBarre(parts);
      $("mr-l").innerHTML = parts.map((p) => `<span class="cle" style="--c:${p[1]}">${esc(p[0])} <b>${tr(`${go(p[2] * hw.ram_total)} GB`, `${go(p[2] * hw.ram_total)}\u00a0Go`)}</b></span>`).join("") +
        `<span class="cle" style="--c:var(--surface-3)">${tr("Free", "Libre")} <b>${tr(`${go(hw.ram_total - hw.ram_used)} GB`, `${go(hw.ram_total - hw.ram_used)}\u00a0Go`)}</b></span>`;
      $("mr-note").textContent = exRam ? tr("experts kept in RAM are pinned", "les experts gardés en RAM y sont verrouillés") : "";
    } else { chiffre("mr-v", "mr-u", null); $("mr-b").innerHTML = ""; $("mr-l").innerHTML = ""; }
    const dl = hw.disk_read_mb, dw = hw.disk_write_mb;
    chiffre("md-v", "md-u", dl == null ? null : dl >= 1000 ? nf(dl / 1024, 2) : nf(dl, dl < 10 ? 1 : 0));
    $("md-u").textContent = dl != null && dl >= 1000 ? tr("GB/s read", "Go/s en lecture") : tr("MB/s read", "Mo/s en lecture");
    $("md-s").innerHTML = morceaux([dw != null ? tr(`write ${debit(dw)}`, `écriture ${debit(dw)}`) : null]);
    const disque = [{nom: tr("Read", "Lecture"), c: C.lu, v: h.disk_read_mb}, {nom: tr("Write", "Écriture"), c: C.ecrit, v: h.disk_write_mb}];
    $("md-l").innerHTML = disque.map((p) => `<span class="cle cle--trait" style="--c:${p.c}">${esc(p.nom)}</span>`).join("");
    graphe($("md-g"), {titre: tr("Disk traffic", "Trafic du disque"), series: disque, plancher: 1, unite: tr("MB/s", "Mo/s"), hauteur: 84, aire: false});
    $("materiel-pied").innerHTML = morceaux([st.driver ? tr(`NVIDIA driver ${st.driver}`, `pilote NVIDIA ${st.driver}`) : null, st.cuda ? `CUDA ${st.cuda}` : null, tr("60 seconds, one reading a second", "60\u00a0secondes, une mesure par seconde")]);
  }

  // ---- Logs (/api/logs, read only while this section is open)
  async function lireJournal() {
    if (journal.enVol || Date.now() - journal.quand < 900) return;
    journal.enVol = true;
    try {
      const r = await fetch(journal.dernier ? `api/logs?after=${journal.dernier}` : "api/logs", {cache: "no-store", headers: entetes()});
      if (!r.ok) throw await refus(r);
      const j = await r.json();
      const neuves = (j.lines || []).filter((l) => l.id > journal.dernier);
      if (j.last != null && j.last < journal.dernier) { journal.lignes = []; journal.rendus = 0; journal.jour = null; $("journal").textContent = ""; }   // a restarted server
      journal.lignes.push(...neuves);
      if (neuves.length) journal.dernier = neuves[neuves.length - 1].id;
      else if (j.last != null && j.last > journal.dernier && !(j.lines || []).length) journal.dernier = j.last;
      journal.erreur = null;
    } catch (e) {
      journal.erreur = String((e && e.message) || e);
    }
    journal.quand = Date.now();
    journal.enVol = false;
    rendreJournal();
  }
  const NIVEAUX = {warn: "warning", err: "error"};
  const NOMS_NIVEAUX = {warn: tr("warning", "avertissement"), err: tr("error", "erreur")};   // the words shown (NIVEAUX: the server's own prefix)
  function rendreJournal() {
    const boite = $("journal");
    if (journal.lignes.length > 3000) {                // the newest 3,000 lines stay
      const coupe = journal.lignes.length - 2500;
      journal.lignes = journal.lignes.slice(coupe);
      boite.textContent = "";
      journal.rendus = 0;
      journal.jour = null;
    }
    const frag = document.createDocumentFragment();
    for (let i = journal.rendus; i < journal.lignes.length; i++) {
      const l = journal.lignes[i];
      // a time alone does not say which day: each day's lines open with its name (a server up for days keeps yesterday's)
      const jour = debutJour(l.t * 1000);
      if (jour !== journal.jour) {
        journal.jour = jour;
        el("div", {class: "journal__jour"}, frag).textContent = jourDe(l.t * 1000);
      }
      const d = el("div", {class: `journal__ligne${NIVEAUX[l.lvl] ? ` ${l.lvl}` : ""}`});
      el("span", {class: "journal__heure"}, d).textContent = heure(l.t * 1000, true);
      el("span", {class: "journal__src"}, d).textContent = l.src === "eng" ? tr("engine", "moteur") : tr("server", "serveur");
      const msg = el("span", {class: "journal__msg"}, d);
      let texte = l.msg;
      if (NIVEAUX[l.lvl]) {
        el("b", {class: "journal__niveau"}, msg).textContent = `${NOMS_NIVEAUX[l.lvl]} `;
        texte = texte.replace(new RegExp(`^${NIVEAUX[l.lvl]}:\\s*`, "i"), "");
      }
      msg.appendChild(document.createTextNode(texte));
      frag.appendChild(d);
    }
    const ajout = journal.lignes.length - journal.rendus;
    journal.rendus = journal.lignes.length;
    if (ajout > 0) boite.appendChild(frag);
    let vide = boite.querySelector(".journal__vide");
    const montres = compterJournal();
    if (!montres) {
      if (!vide) vide = el("div", {class: "journal__vide doux"}, boite);
      vide.textContent = journal.erreur ? tr(`The log could not be read: ${journal.erreur}`, `Impossible de lire le journal\u00a0: ${journal.erreur}`) : journal.filtre === "alertes" ? tr("No warnings or errors.", "Aucun avertissement ni erreur.") : tr("No lines yet.", "Pas encore de ligne.");
    } else if (vide) vide.remove();
    if (journal.suivre && ajout > 0) allerEnBas();
  }
  function compterJournal() {
    const alertes = journal.lignes.filter((l) => NIVEAUX[l.lvl]).length;
    const montres = journal.filtre === "alertes" ? alertes : journal.lignes.length;
    $("journal-nombre").textContent = journal.lignes.length ? `${trN(montres, `${nf(montres)} line`, `${nf(montres)} lines`, `${nf(montres)}\u00a0ligne`, `${nf(montres)}\u00a0lignes`)}${journal.filtre === "tout" && alertes ? ` · ${trN(alertes, `${nf(alertes)} warning or error`, `${nf(alertes)} warnings or errors`, `${nf(alertes)}\u00a0avertissement ou erreur`, `${nf(alertes)}\u00a0avertissements ou erreurs`)}` : ""}` : "";
    return montres;
  }
  function allerEnBas() {
    const j = $("journal");
    journal.auto = true;
    j.scrollTop = j.scrollHeight;
    requestAnimationFrame(() => { journal.auto = false; });
    $("journal-dernier").hidden = true;
  }
  function poserSuivre(oui) {
    journal.suivre = oui;
    $("journal-suivre").setAttribute("aria-checked", String(oui));
    if (oui) allerEnBas();
  }

  // ------------------------------------------------------------------ the Experts tab
  // what the server says of the model's experts: the map (all the experts, or runs of them past 32,768), the tiers, their lookups now
  function resumeExperts(m) {
    const em = m.experts_map, ti = m.experts, eng = m.engine || {}, vit = m.experts_live;
    if (!em && !vit && !ti && !eng.expert_slots) return null;
    const out = {carte: !!(em || vit), total: 0, parts: null, homes: [0, 0, 0, 0], maintenant: [0, 0, 0, 0]};
    if (!(em && em.tier) && vit) {                    // the server's summary (/metrics without ?experts=full)
      out.homes = (vit.homes || [0, 0, 0, 0]).slice(0, 4);
      out.maintenant = (vit.lookups_s || [0, 0, 0, 0]).slice(0, 4);
    } else if (em && em.tier) {
      const echelle = em.total && em.tier.length ? em.total / em.tier.length : 1;
      em.tier.forEach((h, i) => {
        const k = Math.max(0, Math.min(3, h | 0));
        out.homes[k] += echelle;
        out.maintenant[k] += em.routed[i] || 0;      // a cell's lookups are all its experts'
      });
    }
    out.total = out.maintenant.reduce((a, v) => a + v, 0);
    if (out.total > 0) {
      const t = out.total;
      // the map's RAM home: the CPU's, or also GPU 0's copies over PCIe (the Flash-Next): then it is "RAM", not "CPU"
      out.parts = [[tr("GPU 0", "Carte\u00a00"), C.gpu0, out.maintenant[0] / t], [tr("GPU 1", "Carte\u00a01"), C.gpu1, out.maintenant[1] / t],
                   [copiesPcie(eng) ? "RAM" : tr("CPU", "Processeur"), C.ram, (out.maintenant[2] + out.maintenant[3]) / t]];
    }
    return out;
  }
  const aDesExperts = (m) => !!(m && (m.experts_map || m.experts_live || m.experts || (m.engine || {}).expert_slots));

  function dessinerExperts(m) {
    dernier = m;
    const em = m.experts_map, ti = m.experts, eng = m.engine || {}, dern = (m.requests || [])[0];
    const ex = resumeExperts(m) || {homes: [0, 0, 0, 0], maintenant: [0, 0, 0, 0], total: 0};
    const couches = ti ? ti.layers : null, parCouche = ti ? ti.per_layer : null;
    const tous = em ? em.total : ti ? ti.layers * ti.per_layer : eng.expert_total;
    $("ex-resume").innerHTML = morceaux([
      couches && parCouche ? tr(`${nf(couches)} layers × ${nf(parCouche)} experts`, `${nf(couches)}\u00a0couches × ${nf(parCouche)}\u00a0experts`) : null,
      tous ? tr(`${nf(tous)} experts in all`, `${nf(tous)}\u00a0experts en tout`) : null,
      eng.expert_slots ? tr(`${nf(eng.expert_slots)} places on GPU 0`, `${nf(eng.expert_slots)}\u00a0places sur la carte\u00a00`) : null]);
    const actif = ex.total > 0;
    const be = $("ex-etat");
    be.className = `badge ${actif ? "badge--ecriture allume" : "allume"}`;
    // the header's word: "Thinking" while the model thinks (its tokens are written too), "Writing" otherwise
    const pense = (m.live || {}).state === "generating" && (m.live || {}).phase === "thinking";
    const verbe = pense ? tr("Thinking", "Réflexion") : tr("Writing", "Écriture");
    be.textContent = actif ? tr(`${verbe}: live lookups`, `${verbe}\u00a0: consultations en direct`) : tr("No lookups right now", "Aucune consultation en ce moment");
    // the figures: lookups now, and who served them (now, otherwise the last response)
    const parts = ex.parts || partsReponse(dern);
    const source = ex.parts ? "maintenant" : parts ? "derniere" : null;   // a key; texteSource is what the page writes
    const texteSource = source === "maintenant" ? tr("now", "maintenant") : source ? tr("last response", "dernière réponse") : null;
    const kpi = (nom, valeur, unite, sous2, c) => `<div class="kpi">${c ? `<span class="kpi__cle" style="--c:${c}"></span>` : ""}<span class="kpi__nom">${esc(nom)}</span>` +
      `<span class="kpi__valeur${valeur === "–" ? " est-vide" : ""}">${esc(valeur)}${unite && valeur !== "–" ? `<small>${esc(unite)}</small>` : ""}</span><span class="kpi__sous">${sous2 || "&nbsp;"}</span></div>`;
    const homes = ex.homes;
    // now (the map): GPU 1 = the experts it keeps, RAM = the CPU or a PCIe copy; the last response (DONE): GPU 1 and PCIe
    // together, the CPU alone
    const pcie = copiesPcie(eng);
    const nom1 = pcie && source === "derniere" ? tr("Served by GPU 1 or PCIe", "Servi par la carte\u00a01 ou PCIe") : tr("Served by GPU 1", "Servi par la carte\u00a01");
    const nom2 = pcie && source === "maintenant" ? tr("Served from RAM", "Servi depuis la RAM") : tr("Computed by the CPU", "Calculé par le processeur");
    $("ex-kpis").innerHTML =
      kpi(tr("Lookups", "Consultations"), ex.carte ? (actif ? parS(ex.total) : "0") : "–", ex.carte ? "/s" : "", morceaux([ex.carte ? (actif ? tr(`while ${verbe.toLowerCase()}`, pense ? "pendant la réflexion" : "pendant l'écriture") : tr("they are counted while writing", "comptées pendant l'écriture")) : tr("no map from this engine", "aucune carte de ce moteur")])) +
      kpi(tr("Served by GPU 0", "Servi par la carte\u00a00"), parts ? pctFin(parts[0][2]) : "–", "", morceaux([texteSource, ex.carte ? tr(`${nf(Math.round(homes[0]))} experts there`, `${nf(Math.round(homes[0]))}\u00a0${trN(Math.round(homes[0]), "expert there", "experts there", "expert présent", "experts présents")}`) : null]), C.gpu0) +
      kpi(nom1, parts ? pctFin(parts[1][2]) : "–", "", morceaux([texteSource, ex.carte ? tr(`${nf(Math.round(homes[1]))} experts there`, `${nf(Math.round(homes[1]))}\u00a0${trN(Math.round(homes[1]), "expert there", "experts there", "expert présent", "experts présents")}`) : null]), C.gpu1) +
      kpi(nom2, parts ? pctFin(parts[2][2]) : "–", "", morceaux([texteSource, ex.carte ? tr(`${nf(Math.round(homes[2] + homes[3]))} only in RAM${homes[3] ? " or on the SSD" : ""}`, `${nf(Math.round(homes[2] + homes[3]))} seulement en RAM${homes[3] ? " ou sur le SSD" : ""}`) : null]), C.ram);

    // the map
    carte.m = em ? {em, couches: couches || 1, parCouche: parCouche || em.total} : null;
    const boite = $("ex-carte");
    boite.classList.toggle("ex-carte--vide", !em);
    $("ex-mode").hidden = !em && !m.experts_live;
    if (!em) {
      $("ex-canevas").hidden = true;
      let v = boite.querySelector(".ex-carte__vide");
      if (!v) v = el("div", {class: "ex-carte__vide doux"}, boite);
      // a summary without the arrays: the tab has just opened, its reading with the map is on its way
      v.textContent = m.experts_live ? tr("Reading the map…", "Lecture du plan…")
        : ti || eng.expert_slots ? tr("This engine does not send its expert map: the map appears with an engine that does (Lapilli with DeepSeek).", "Ce moteur n'envoie pas son plan des experts\u00a0: il apparaît avec un moteur qui l'envoie (Lapilli avec DeepSeek).")
        : tr("No experts: this model is not a mixture of experts.", "Pas d'experts\u00a0: ce modèle n'est pas un mélange d'experts.");
      $("ex-legende").innerHTML = "";
      $("ex-note").textContent = "";
    } else {
      $("ex-canevas").hidden = false;
      const v = boite.querySelector(".ex-carte__vide");
      if (v) v.remove();
      legendeCarte(ex);
      peindreCarte();
    }

    // lookups a second over the last minute, by where the expert is kept
    const h = m.history || {};
    const flux = [{nom: tr("GPU 0", "Carte\u00a00"), c: C.gpu0, v: h.experts_vram_s}, {nom: tr("GPU 1", "Carte\u00a01"), c: C.gpu1, v: h.experts_peer_s},
                  {nom: copiesPcie(eng) ? tr("RAM: CPU or PCIe", "RAM\u00a0: processeur ou PCIe") : tr("CPU, from RAM", "Processeur, depuis la RAM"), c: C.ram, v: h.experts_ram_s}];
    if ((h.experts_file_s || []).some((v) => v > 0)) flux.push({nom: tr("CPU, from the SSD", "Processeur, depuis le SSD"), c: C.ssd, v: h.experts_file_s});
    $("ex-flux-legende").innerHTML = em ? flux.map((f) => `<span class="cle" style="--c:${f.c}">${esc(f.nom)}</span>`).join("") : "";
    $("ex-flux-note").textContent = em ? tr("while writing, one reading a second", "pendant l'écriture, une mesure par seconde") : "";
    graphe($("g-experts"), {titre: tr("Expert lookups a second over the last minute", "Consultations des experts par seconde sur la dernière minute"), series: flux, empile: true, unite: "/s", plancher: 100,
                            vide: em ? null : tr("No lookups from this engine: it does not send its expert map", "Aucune consultation de ce moteur\u00a0: il n'envoie pas son plan des experts"),
                            fmt: (v) => `${parS(Math.round(v))}/s`, hauteur: 168});

    // where the experts are kept: the engine's tiers
    occupation(ti, ex, tous, eng);

    // by layer: who served each layer's recent lookups (or, with none lately, where its experts are kept)
    parCouches(em, couches, parCouche);
    // the busiest experts
    plusUtilises(em, parCouche);
    aide(ti, em, eng);
  }

  function legendeCarte(ex) {
    const total = ex.homes.reduce((a, v) => a + v, 0) || 1;
    if (carte.mode === "activite") {
      $("ex-legende").innerHTML = `<span class="ex-echelle"><span class="doux">${tr("quiet", "peu sollicité")}</span><i class="ex-echelle__barre"></i><span class="doux">${tr("busy", "très sollicité")}</span></span>`;
      $("ex-note").textContent = tr("Activity: how many lookups each expert had in the last seconds, wherever it is kept. Hover an expert for its figures.", "Activité\u00a0: le nombre de consultations de chaque expert ces dernières secondes, où qu'il soit gardé. Survole un expert pour voir ses chiffres.");
    } else {
      $("ex-legende").innerHTML = MAISONS.map((mm, k) => (ex.homes[k] > 0 || k < 3 ? `<span class="cle" style="--c:${mm[1]}">${k === 2 ? (copiesPcie() ? tr("RAM (the CPU, or GPU 0 over PCIe)", "RAM (le processeur, ou la carte\u00a00 par PCIe)") : tr("RAM (the CPU computes it)", "RAM (le processeur le calcule)")) : esc(mm[0])} <b>${nf(Math.round(ex.homes[k]))}</b> <span class="doux">${pctFin(ex.homes[k] / total)}</span></span>` : "")).join("");
      // fewer cells than experts (past 32,768 of them: each cell a run of experts) is one honeycomb, not a block per layer
      const em = carte.m && carte.m.em, echantillon = !!em && (em.tier || []).length < (em.total || 0);
      $("ex-note").textContent = carte.mode === "place"
        ? tr("Placement: where each expert is kept now. Hover an expert for its figures.", "Emplacement\u00a0: où chaque expert est gardé maintenant. Survole un expert pour voir ses chiffres.")
        : echantillon
          ? tr(`${nf((em.tier || []).length)} hexagons for the ${nf(em.total)} experts: each one stands for about ${nf(Math.round(em.total / em.tier.length))} experts in a row. The color says where most of their lookups are served, the brightness how much they were used in the last seconds. Hover one for its figures.`, `${nf((em.tier || []).length)} hexagones pour les ${nf(em.total)}\u00a0experts\u00a0: chacun en représente environ ${nf(Math.round(em.total / em.tier.length))} qui se suivent. La couleur dit d'où viennent leurs réponses, la luminosité leur usage ces dernières secondes. Survole un hexagone pour voir ses chiffres.`)
          : tr("One hexagon per expert, one block per layer. The color says where it is kept, the brightness how much it was used in the last seconds. Hover an expert for its figures.", "Un hexagone par expert, un bloc par couche. La couleur dit où il est gardé, la luminosité son usage ces dernières secondes. Survole un expert pour voir ses chiffres.");
    }
  }

  // the map's colors, read from the page's tokens (both themes), and the ramp of the activity view
  function couleursCarte() {
    const theme = document.documentElement.dataset.theme;
    if (carte.couleurs && carte.couleurs.theme === theme) return carte.couleurs;
    const rgb = (hex) => { const h = hex.replace("#", ""); const n = parseInt(h.length === 3 ? h.split("").map((x) => x + x).join("") : h, 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
    const melange = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
    const fond = rgb(css("--surface") || "#ffffff");
    const maisons = ["--s-gpu0", "--s-gpu1", "--s-ram", "--s-ssd"].map((v) => rgb(css(v) || "#888888"));
    const NIV = 24;
    // live: the color of its home, faded toward the surface when quiet (22% of the color) up to full when busy
    const vivant = maisons.map((c) => Array.from({length: NIV}, (_, k) => `rgb(${melange(fond, c, 0.22 + (0.78 * k) / (NIV - 1)).join(",")})`));
    const pleine = maisons.map((c) => `rgb(${c.join(",")})`);
    const rampe = (css("--s-rampe") || "").split(",").map((x) => rgb(x.trim()));
    const activite = Array.from({length: NIV}, (_, k) => {
      const t = (k / (NIV - 1)) * (rampe.length - 1), i = Math.min(rampe.length - 2, Math.floor(t));
      return `rgb(${melange(rampe[i], rampe[i + 1], t - i).join(",")})`;
    });
    carte.couleurs = {theme, vivant, pleine, activite, NIV, encre: css("--encre"), surface: css("--surface"), doux: css("--encre-douce")};
    return carte.couleurs;
  }

  // where each cell goes: one block of hexagons per layer (all the experts), or one honeycomb for runs of experts
  function geometrie(W) {
    const {em, couches, parCouche} = carte.m;
    const n = em.tier.length, total = em.total || n;
    const complet = n === total && couches > 1 && parCouche * couches === total;
    const cx = new Float32Array(n), cy = new Float32Array(n);
    let H, rayon, blocs = [];
    if (complet) {
      const cols = Math.max(4, Math.round(Math.sqrt(parCouche * 4 / 3))), rangs = Math.ceil(parCouche / cols);
      const ecart = Math.max(10, Math.min(18, W / 64)), titre = 16;
      let par = 1, w = 0;
      for (let b = Math.min(couches, 12); b >= 1; b--) {
        w = (W - (b - 1) * ecart) / (b * (cols + 0.5));
        // big layers (the Flash-Next's 512 experts) take smaller hexagons, or the map would be taller than a few screens
        if (w >= (W < 560 ? (parCouche > 256 ? 4.6 : 5.6) : (parCouche > 256 ? 6.2 : 7.4))) { par = b; break; }
        par = 1;
      }
      // full rows when a divisor of the layer count is within 2 blocks of the most that fit (Inkling's 24 layers in
      // three rows of 8, not 9, 9 and 6 with a gap at the right of the last row)
      for (let b = par; b >= Math.max(1, par - 2); b--) if (couches % b === 0) { par = b; break; }
      w = Math.min(14, (W - (par - 1) * ecart) / (par * (cols + 0.5)));
      rayon = w / Math.sqrt(3);
      const largeurBloc = (cols + 0.5) * w, hauteurBloc = (rangs - 1) * 1.5 * rayon + 2 * rayon;
      const pasX = largeurBloc + ecart + ((W - par * largeurBloc - (par - 1) * ecart) / Math.max(1, par - 1 || 1)) * (par > 1 ? 1 : 0);
      const pasY = hauteurBloc + titre + ecart;
      for (let l = 0; l < couches; l++) {
        const bx = (l % par) * (par > 1 ? pasX : 0), by = Math.floor(l / par) * pasY;
        blocs.push({x: bx, y: by, l});
        for (let e = 0; e < parCouche; e++) {
          const i = l * parCouche + e, r = Math.floor(e / cols), c = e % cols;
          cx[i] = bx + w / 2 + c * w + (r % 2 ? w / 2 : 0);
          cy[i] = by + titre + rayon + r * 1.5 * rayon;
        }
      }
      H = Math.ceil(Math.floor((couches - 1) / par) * pasY + titre + hauteurBloc + 2);
      return {W, H, cx, cy, rayon, w, blocs, complet, cols};
    }
    // runs of experts: one honeycomb, as wide as the box: hexagons of at most 18 px across and as many columns as fill the width
    // (the columns were sized for a square-ish honeycomb, and the 18 px cap left a gap at the right of a wide box)
    let cols = Math.max(8, Math.round(Math.sqrt(n * (W / 360))));
    if (W / (cols + 0.5) > 18) cols = Math.max(8, Math.min(n, Math.ceil(W / 18 - 0.5)));
    const rangs = Math.ceil(n / cols);
    const w = Math.min(18, W / (cols + 0.5));
    rayon = w / Math.sqrt(3);
    for (let i = 0; i < n; i++) {
      const r = Math.floor(i / cols), c = i % cols;
      cx[i] = w / 2 + c * w + (r % 2 ? w / 2 : 0);
      cy[i] = rayon + r * 1.5 * rayon;
    }
    H = Math.ceil((rangs - 1) * 1.5 * rayon + 2 * rayon + 2);
    return {W, H, cx, cy, rayon, w, blocs, complet};
  }
  // the (layer, expert) of cell i, or the first of its run: the same pairs as the engine's (core/expert_map.hpp)
  function paireDe(i) {
    const {em, parCouche} = carte.m;
    const n = em.tier.length, total = em.total || n;
    const p = Math.floor((i * total) / n);
    return [Math.floor(p / parCouche), p % parCouche];
  }
  function peindreCarte() {
    if (!carte.m) return;
    const toile = $("ex-canevas"), boite = $("ex-carte");
    const W = Math.floor(boite.clientWidth);
    if (!W) return;
    if (!carte.geo || carte.geo.W !== W || carte.geo.n !== carte.m.em.tier.length) { carte.geo = geometrie(W); carte.geo.n = carte.m.em.tier.length; }
    const g = carte.geo, k = couleursCarte(), em = carte.m.em;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (toile.width !== Math.round(W * dpr) || toile.height !== Math.round(g.H * dpr)) {
      toile.width = Math.round(W * dpr); toile.height = Math.round(g.H * dpr);
      toile.style.height = `${g.H}px`;
    }
    const cx = toile.getContext("2d");
    cx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cx.clearRect(0, 0, W, g.H);
    // the layers' names
    if (g.complet) {
      cx.fillStyle = k.doux;
      cx.font = `500 11px ${css("--police") || "sans-serif"}`;
      cx.textBaseline = "alphabetic";
      for (const b of g.blocs) cx.fillText(tr(`Layer ${b.l}`, `Couche ${b.l}`), b.x + 1, b.y + 11);
    }
    // the cells, grouped by color: one path per color
    const n = em.tier.length;
    let maxR = 1;
    for (let i = 0; i < n; i++) if (em.recent[i] > maxR) maxR = em.recent[i];
    const lmax = Math.log1p(maxR);
    const groupes = new Map();
    for (let i = 0; i < n; i++) {
      const h = Math.max(0, Math.min(3, em.tier[i] | 0));
      const v = em.recent[i] > 0 ? Math.log1p(em.recent[i]) / lmax : 0;
      const niv = Math.max(0, Math.min(k.NIV - 1, Math.round(v * (k.NIV - 1))));
      const coul = carte.mode === "place" ? k.pleine[h] : carte.mode === "activite" ? k.activite[niv] : k.vivant[h][niv];
      let liste = groupes.get(coul);
      if (!liste) { liste = []; groupes.set(coul, liste); }
      liste.push(i);
    }
    const r = g.rayon * (g.w > 9 ? 0.9 : 0.86), dx = r * Math.sqrt(3) / 2;
    for (const [coul, liste] of groupes) {
      cx.beginPath();
      for (const i of liste) hexagone(cx, g.cx[i], g.cy[i], r, dx);
      cx.fillStyle = coul;
      cx.fill();
    }
    if (carte.survol >= 0 && carte.survol < n) {
      cx.beginPath();
      hexagone(cx, g.cx[carte.survol], g.cy[carte.survol], g.rayon * 1.08, g.rayon * 1.08 * Math.sqrt(3) / 2, true);
      cx.lineWidth = 2;
      cx.strokeStyle = k.encre;
      cx.stroke();
    }
    const ex = resumeExperts(dernier) || {homes: [0, 0, 0, 0]};
    toile.setAttribute("role", "img");
    toile.setAttribute("aria-label", tr(`Map of the ${nf(em.total)} experts: ${nf(Math.round(ex.homes[0]))} kept on GPU 0, ${nf(Math.round(ex.homes[1]))} on GPU 1, ` +
      `${nf(Math.round(ex.homes[2]))} only in RAM${ex.homes[3] ? `, ${nf(Math.round(ex.homes[3]))} on the SSD` : ""}. The busiest experts are listed below the map.`,
      `Plan des ${nf(em.total)}\u00a0experts\u00a0: ${nf(Math.round(ex.homes[0]))} gardés sur la carte\u00a00, ${nf(Math.round(ex.homes[1]))} sur la carte\u00a01, ` +
      `${nf(Math.round(ex.homes[2]))} seulement en RAM${ex.homes[3] ? `, ${nf(Math.round(ex.homes[3]))} sur le SSD` : ""}. Les experts les plus sollicités sont listés sous le plan.`));
  }
  // one hexagon in the current path; `fermer` for a stroke only: fill() closes each shape itself, and closePath in a path
  // of 24,576 hexagons cost Chrome 128 ms a draw (profiled on the Flash-Next's size)
  function hexagone(cx, x, y, r, dx, fermer = false) {
    cx.moveTo(x, y - r);
    cx.lineTo(x + dx, y - r / 2);
    cx.lineTo(x + dx, y + r / 2);
    cx.lineTo(x, y + r);
    cx.lineTo(x - dx, y + r / 2);
    cx.lineTo(x - dx, y - r / 2);
    if (fermer) cx.closePath();
  }
  function survolCarte(e) {
    if (!carte.m || !carte.geo) return;
    const b = $("ex-canevas").getBoundingClientRect();
    const x = e.clientX - b.left, y = e.clientY - b.top, g = carte.geo;
    let meilleur = -1, d2 = g.rayon * g.rayon * 1.3;
    for (let i = 0; i < g.cx.length; i++) {
      const ddx = g.cx[i] - x, ddy = g.cy[i] - y, d = ddx * ddx + ddy * ddy;
      if (d < d2) { d2 = d; meilleur = i; }
    }
    if (meilleur !== carte.survol) { carte.survol = meilleur; peindreCarte(); }
    if (meilleur < 0) { cacherBulle(); return; }
    const em = carte.m.em, [l, ex] = paireDe(meilleur), h = Math.max(0, Math.min(3, em.tier[meilleur] | 0));
    // in French the place carries its own preposition: "Gardé sur la carte 0", "Gardé en RAM"
    const ou = [tr("GPU 0", "sur la carte\u00a00"), tr("GPU 1", "sur la carte\u00a01"), copiesPcie() ? tr("RAM: the CPU computes it, or GPU 0 copies it over PCIe", "en RAM\u00a0: le processeur le calcule, ou la carte\u00a00 le copie par PCIe") : tr("RAM: the CPU computes it", "en RAM\u00a0: le processeur le calcule"),
                tr("the SSD: the CPU reads and computes it", "sur le SSD\u00a0: le processeur le lit et le calcule")][h];
    montrerBulle(e.clientX, e.clientY, tr(`Layer ${l} · expert ${ex}`, `Couche ${l} · expert ${ex}`), [
      {c: MAISONS[h][1], valeur: tr(`Kept on ${ou}`, `Gardé ${ou}`)},
      {valeur: `${nf(em.routed[meilleur] || 0, (em.routed[meilleur] || 0) % 1 ? 1 : 0)}`, nom: tr("lookups a second now", "consultations/s maintenant")},
      {valeur: nf(em.recent[meilleur] || 0, 1), nom: tr("recent lookups (fading)", "consultations récentes (en baisse)")}]);
  }

  function occupation(ti, ex, tous, eng = {}) {
    const boite = $("ex-occupation");
    if (!ti) {
      boite.innerHTML = `<p class="doux">${tr("This engine does not say where it keeps its experts.", "Ce moteur ne dit pas où il garde ses experts.")}</p>`;
      $("ex-occ-note").textContent = "";
      return;
    }
    const t = ti.tiers, total = tous || ti.layers * ti.per_layer || 1;
    // the Flash-Next's engine copies a share of the RAM experts it needs to GPU 0 over PCIe (pcie_frac of the misses)
    // in pieces short enough for one line at phone width: "…, la carte 0 en copie certains par PCIe" in one piece ran past
    // the card at 390 px in French (as "des copies des experts les plus utilisés, échangées pendant l'écriture" did, measured)
    const ramDit = [tr("the CPU computes them", "le processeur les calcule"), ...(+eng.pcie_frac > 0 ? [tr("GPU 0 copies some over PCIe", "la carte\u00a00 en copie certains par PCIe")] : [])];
    const parCouche = (tier) => (tier.per_layer == null ? null : tr(`${nf(tier.per_layer)} per layer`, `${nf(tier.per_layer)} par couche`));
    const mots = {experts: (n) => trN(n, "experts", "experts", "expert", "experts"), places: (n) => trN(n, "places", "places", "place", "places")};   // mot: a key
    const ligne = (nom, c, tier, detail, mot = "experts") => `<div class="occ"><div class="occ__tete"><span class="cle" style="--c:${c}">${esc(nom)}</span>` +
      `<span class="occ__chiffre"><b>${nf(tier.experts)}</b> ${mots[mot](tier.experts)}<span class="doux"> · ${tr(`${go(tier.bytes)} GB`, `${go(tier.bytes)}\u00a0Go`)}</span></span></div>` +
      `<div class="barre barre--fine"><div class="barre__plein" style="width:${Math.min(100, (100 * tier.experts) / total).toFixed(1)}%;background:${c}"></div></div>` +
      `<div class="occ__detail doux">${morceaux(detail)}</div></div>`;
    boite.innerHTML =
      // with copies, a place swapped for another expert is free at once and counts again once the copy has arrived
      (ti.pool
        ? ligne(tr("GPU 0", "Carte\u00a00"), C.gpu0, t.main, [tr("one pool for every layer", "une réserve commune à toutes les couches"), tr("the experts used most first", "les experts les plus utilisés d'abord"), ex.homes[0] ? tr(`${nf(Math.round(ex.homes[0]))} there now`, `${nf(Math.round(ex.homes[0]))} présents maintenant`) : null], "places")
        : ligne(tr("GPU 0", "Carte\u00a00"), C.gpu0, t.main, ti.main_copies
          ? [parCouche(t.main), tr("copies of the experts used most", "des copies des experts les plus utilisés"), tr("swapped while it writes", "échangées pendant l'écriture"), trN(Math.round(ex.homes[0]), `${nf(Math.round(ex.homes[0]))} ready now`, `${nf(Math.round(ex.homes[0]))} ready now`, `${nf(Math.round(ex.homes[0]))} prête maintenant`, `${nf(Math.round(ex.homes[0]))} prêtes maintenant`)]
          : [parCouche(t.main), tr("kept only there", "gardés seulement là")], ti.main_copies ? "places" : "experts")) +
      (t.peer.experts || !ti.pool ? ligne(tr("GPU 1", "Carte\u00a01"), C.gpu1, t.peer, [parCouche(t.peer), tr("it computes them and sends the result over PCIe", "elle les calcule et renvoie le résultat par PCIe")]) : "") +
      ligne("RAM", C.ram, t.ram, [parCouche(t.ram), ...(ti.main_copies && t.main.experts ? [tr(`${nf(Math.round(ex.homes[2]))} only there`, `${nf(Math.round(ex.homes[2]))} seulement là`)] : []), ...ramDit]) +
      (t.file.experts ? ligne("SSD", C.ssd, t.file, [parCouche(t.file), tr("read from the disk when needed", "lus sur le disque au besoin")]) : "");
    $("ex-occ-note").textContent = t.file.experts ? "" : tr("none on the SSD: every expert fits in memory", "aucun sur le SSD\u00a0: tous les experts tiennent en mémoire");
  }

  function parCouches(em, couches, parCouche) {
    const boite = $("ex-couches");
    if (!em || !couches || !parCouche || em.tier.length !== couches * parCouche) {
      boite.innerHTML = `<p class="doux">${em ? tr("Each hexagon stands for several experts: no figures by layer.", "Chaque hexagone représente plusieurs experts\u00a0: pas de chiffres par couche.") : tr("No expert map from this engine.", "Aucun plan des experts de ce moteur.")}</p>`;
      boite.classList.remove("colonnes");
      boite.style.height = "";
      boite._c = null;
      $("ex-couches-legende").innerHTML = "";
      $("ex-couches-note").textContent = "";
      return;
    }
    const recentes = new Array(couches).fill(0).map(() => [0, 0, 0]);
    const gardes = new Array(couches).fill(0).map(() => [0, 0, 0]);
    for (let i = 0; i < em.tier.length; i++) {
      const l = Math.floor(i / parCouche), h = Math.min(2, Math.max(0, em.tier[i] | 0));
      recentes[l][h] += em.recent[i] || 0;
      gardes[l][h] += 1;
    }
    const somme = recentes.reduce((a, r) => a + r[0] + r[1] + r[2], 0);
    const vivant = somme > couches;                   // lookups lately: who served them; otherwise where the experts are kept
    // the map's RAM home (the SSD's with it): "RAM" when GPU 0 also copies from it over PCIe (the Flash-Next), else "CPU"
    const parts = [{nom: tr("GPU 0", "Carte\u00a00"), c: C.gpu0}, {nom: tr("GPU 1", "Carte\u00a01"), c: C.gpu1}, {nom: copiesPcie() ? "RAM" : tr("CPU", "Processeur"), c: C.ram}];
    $("ex-couches-legende").innerHTML = parts.map((p) => `<span class="cle" style="--c:${p.c}">${esc(p.nom)}</span>`).join("");
    $("ex-couches-note").textContent = vivant ? tr("who served its recent lookups", "qui a servi ses consultations récentes") : tr("where its experts are kept (no lookups lately)", "où ses experts sont gardés (pas de consultation récente)");
    if (!boite.classList.contains("colonnes")) { boite.textContent = ""; boite.classList.add("colonnes"); }
    colonnes(boite, {titre: tr("By layer", "Par couche"), parts, max: 1, hauteur: 170, fmt: (v) => pct(v), fmtTic: (v) => tr(`${nf(v * 100)}%`, `${nf(v * 100)}\u00a0%`),
      basEtiquette: (it, k) => String(k),
      items: (vivant ? recentes : gardes).map((r, l) => {
        const s = r[0] + r[1] + r[2] || 1;
        return {titre: tr(`Layer ${l}`, `Couche ${l}`), parts: r.map((v) => v / s)};
      })});
  }

  function plusUtilises(em, parCouche) {
    const corps = $("ex-top");
    if (!em) { corps.innerHTML = `<tr><td colspan="5" class="doux">${tr("No expert map from this engine", "Aucun plan des experts de ce moteur")}</td></tr>`; $("ex-top-note").textContent = ""; return; }
    // the ten busiest in one pass (a sort of every expert used lately cost ~45 ms on the Flash-Next's 24,576)
    const plus = (a, b) => (em.recent[a] || 0) - (em.recent[b] || 0) || (em.routed[a] || 0) - (em.routed[b] || 0);
    const top = [];
    let utilises = 0;
    for (let i = 0; i < em.tier.length; i++) {
      if (!((em.recent[i] || 0) > 0.05 || (em.routed[i] || 0) > 0)) continue;
      utilises++;
      if (top.length < 10) { top.push(i); top.sort((a, b) => plus(b, a)); }
      else if (plus(i, top[9]) > 0) { top[9] = i; top.sort((a, b) => plus(b, a)); }
    }
    $("ex-top-note").textContent = utilises ? tr(`${nf(Math.min(10, utilises))} of ${nf(utilises)} used lately`, `${nf(Math.min(10, utilises))} sur ${nf(utilises)} ${trN(utilises, "used", "used", "utilisé", "utilisés")} récemment`) : "";
    corps.innerHTML = top.length ? top.map((i) => {
      const [l, e] = paireDe(i), h = Math.max(0, Math.min(3, em.tier[i] | 0));
      return `<tr><td>${nf(l)}</td><td>${nf(e)}</td><td><span class="cle" style="--c:${MAISONS[h][1]}">${esc(MAISONS[h][0])}</span></td>` +
        `<td class="num">${nf(em.routed[i] || 0, (em.routed[i] || 0) % 1 ? 1 : 0)}</td><td class="num">${nf(em.recent[i] || 0, 1)}</td></tr>`;
    }).join("") : `<tr><td colspan="5" class="doux">${tr("No lookups lately: they are counted while the model writes.", "Pas de consultation récente\u00a0: elles sont comptées pendant que le modèle écrit.")}</td></tr>`;
    void parCouche;
  }

  function aide(ti, em, eng) {
    const boite = $("ex-aide");
    const pcie = !!eng && +eng.pcie_frac > 0;
    const cle = [!!em, ti ? ti.layers : 0, ti ? ti.per_layer : 0, ti ? !!ti.pool : false, ti ? ti.tiers.file.experts > 0 : false, pcie].join("/");
    if (boite.dataset.fait === cle) return;     // rewritten when the model (or its tiers) changes, not at each reading
    boite.dataset.fait = cle;
    const lesCouches = ti ? tr(`each of its ${nf(ti.layers)} layers holds ${nf(ti.per_layer)}`, `chacune de ses ${nf(ti.layers)}\u00a0couches contient ${nf(ti.per_layer)}`) : tr("each of its layers holds many", "chacune de ses couches contient de nombreux");
    boite.innerHTML = tr(`
      <p><b>What an expert is.</b> This model is a mixture of experts: ${lesCouches} small networks, the experts.
        For every token, a router picks a few experts in each layer and skips the others, so a token only goes through a small part of the model.</p>
      <p><b>Where they are kept.</b> Lapilli keeps as many experts as it can on the GPUs. GPU 0, the main one, keeps the experts used most
        and changes them as the text changes. GPU 1 computes the experts it keeps and sends the result back over PCIe. The other experts stay in RAM
        and the CPU computes them, which is much slower${pcie ? ", or GPU 0 copies them over PCIe and computes them itself" : ""}${ti && ti.tiers.file.experts ? "; those on the SSD are read from the disk first" : ""}.</p>
      <p><b>Reading the map.</b> One hexagon per expert, one block per layer, expert 0 at the top left of its block.
        <i>Live</i>: the color says where the expert is kept, its brightness how much it was used in the last seconds.
        <i>Placement</i>: where each expert is kept. <i>Activity</i>: how busy each expert is, wherever it is kept.</p>
      <p><b>What is counted.</b> Lookups are counted while the model writes: in each verify window, every expert it needs counts once.
        Reading a message is not counted. The figures come from the engine itself, twice a second.</p>`, `
      <p><b>Ce qu'est un expert.</b> Ce modèle est un mélange d'experts\u00a0: ${lesCouches} petits réseaux, les experts.
        Pour chaque jeton, un routeur choisit quelques experts dans chaque couche et ignore les autres. Un jeton ne passe donc que par une petite partie du modèle.</p>
      <p><b>Où ils sont gardés.</b> Lapilli garde autant d'experts que possible sur les cartes. La carte\u00a00, la principale, garde les experts les plus utilisés
        et les change quand le texte change. La carte\u00a01 calcule les experts qu'elle garde et renvoie le résultat par PCIe. Les autres experts restent en RAM
        et le processeur les calcule, ce qui est beaucoup plus lent${pcie ? ", ou la carte\u00a00 les copie par PCIe et les calcule elle-même" : ""}${ti && ti.tiers.file.experts ? "\u202f; ceux du SSD sont d'abord lus sur le disque" : ""}.</p>
      <p><b>Lire le plan.</b> Un hexagone par expert, un bloc par couche, l'expert 0 en haut à gauche de son bloc.
        <i>En direct</i>\u00a0: la couleur dit où l'expert est gardé, sa luminosité son usage ces dernières secondes.
        <i>Emplacement</i>\u00a0: où chaque expert est gardé. <i>Activité</i>\u00a0: à quel point chaque expert est sollicité, où qu'il soit gardé.</p>
      <p><b>Ce qui est compté.</b> Les consultations sont comptées pendant que le modèle écrit\u00a0: dans chaque fenêtre de vérification, chaque expert dont il a besoin compte une fois.
        La lecture d'un message n'est pas comptée. Les chiffres viennent du moteur lui-même, deux fois par seconde.</p>`);
    void em;
  }

  return {init, sousVue, montrerSousVue, dessiner, dessinerExperts, aDesExperts, cacherBulle};
})();
