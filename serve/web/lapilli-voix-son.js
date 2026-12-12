// Lapilli (v0.14): the voice's sound, on the browser's audio thread (lapilli-voix.js loads this with audioWorklet.addModule).
//   "lapilli-micro"  the microphone, at whatever rate the browser gives it, made 16 kHz, 16-bit, mono, 32 ms at a time
//   "lapilli-voix"   the answer's sound, 16-bit mono at 24 kHz, as it comes: held the moment someone speaks, taken up where it was, or
//                    dropped; it says how much of which answer was heard
"use strict";

const VERS = 16000, TRAME = 512;

class Micro extends AudioWorkletProcessor {
  constructor() {
    super();
    // one output sample every `pas` input samples, through a low-pass at 7.2 kHz (what is above half of 16 kHz would fold back
    // into the voice): a windowed sine, 16 of its zero crossings each side, kept as a table of 64 points per input sample
    this.pas = sampleRate / VERS;
    this.demi = Math.ceil(16 * Math.max(1, this.pas));
    const fc = Math.min(0.5, 7200 / sampleRate), n = this.demi * 64 + 1;
    this.table = new Float32Array(n + 1);
    for (let i = 0; i < n; i++) {
      const t = i / 64, x = 2 * Math.PI * fc * t;
      this.table[i] = 2 * fc * (i ? Math.sin(x) / x : 1) * (0.5 + 0.5 * Math.cos(Math.PI * t / this.demi));
    }
    this.avant = new Float32Array(this.demi * 2 + 1024);       // the input not used up yet
    this.n = this.demi;                                        // how much of it is filled: silence before the first sample
    this.t = this.demi;                                        // where the next output sample falls in it
    this.trame = new Int16Array(TRAME);
    this.k = 0;
    this.somme = 0;
  }
  process(entrees) {
    const x = entrees[0] && entrees[0][0];
    if (!x) return true;                                       // the microphone is not connected yet, or no longer
    if (this.n + x.length > this.avant.length) {
      const garde = Math.max(0, Math.floor(this.t) - this.demi);
      this.avant.copyWithin(0, garde, this.n);
      this.n -= garde; this.t -= garde;
    }
    this.avant.set(x, this.n);
    this.n += x.length;
    while (this.t + this.demi < this.n) {
      let v = 0;
      const de = Math.ceil(this.t - this.demi), a = Math.floor(this.t + this.demi);
      for (let i = de < 0 ? 0 : de; i <= a; i++) {
        const u = Math.abs(i - this.t) * 64, j = u | 0;
        v += this.avant[i] * (this.table[j] + (this.table[j + 1] - this.table[j]) * (u - j));
      }
      this.t += this.pas;
      this.somme += v * v;
      this.trame[this.k++] = Math.max(-32767, Math.min(32767, Math.round(v * 32767)));
      if (this.k === TRAME) {
        const son = this.trame.slice().buffer;
        this.port.postMessage({son, niveau: Math.sqrt(this.somme / TRAME)}, [son]);
        this.k = 0; this.somme = 0;
      }
    }
    return true;
  }
}

class Voix extends AudioWorkletProcessor {
  constructor() {
    super();
    this.file = [];                                            // what is to be played: {id, x, i}
    this.gain = 1; this.but = 1;                               // faded over 30 ms: no click when it is held or dropped
    this.vider = false;
    this.pas = 24000 / sampleRate;                             // 1: the page asks for a context at 24 kHz
    this.joue = new Map();                                     // answer -> samples heard
    this.depuis = 0; this.somme = 0; this.compte = 0; this.actif = false;
    this.port.onmessage = ({data}) => {
      if (data.son) this.file.push({id: data.id, x: new Int16Array(data.son), i: 0});
      else if (data.ordre === "tenir") this.but = 0;
      else if (data.ordre === "reprendre") this.but = 1;
      else if (data.ordre === "vider") { this.vider = true; this.but = 0; }
    };
  }
  process(_, sorties) {
    const s = sorties[0][0], pente = 1 / (0.03 * sampleRate);
    for (let k = 0; k < s.length; k++) {
      if (this.gain !== this.but) this.gain = this.but > this.gain ? Math.min(this.but, this.gain + pente) : Math.max(this.but, this.gain - pente);
      if (this.gain === 0) {
        if (this.vider) { this.file = []; this.vider = false; this.but = 1; }
        s[k] = 0;
        continue;                                              // held: it does not move on
      }
      const t = this.file[0];
      if (!t) {
        if (this.vider) { this.vider = false; this.but = 1; }
        s[k] = 0;
        continue;
      }
      const i = t.i | 0, f = t.i - i;
      const v = (t.x[i] * (1 - f) + (i + 1 < t.x.length ? t.x[i + 1] : t.x[i]) * f) / 32768 * this.gain;
      s[k] = v;
      this.somme += v * v; this.compte++;
      this.joue.set(t.id, (this.joue.get(t.id) || 0) + this.pas);
      if (!this.actif) { this.actif = true; this.port.postMessage({debut: t.id}); }
      t.i += this.pas;
      if (t.i >= t.x.length) this.file.shift();
    }
    this.depuis += s.length;
    const muet = !this.file.length || this.gain === 0;
    if (this.actif && muet) {                                  // nothing more to play, or held: said at once
      this.actif = false;
      this.port.postMessage({fin: true, tenu: this.file.length > 0, ...this.mesure()});
    } else if (this.actif && this.depuis >= 0.05 * sampleRate) this.port.postMessage(this.mesure());
    return true;
  }
  mesure() {
    const m = {joue: [...this.joue].map(([id, n]) => [id, n / 24000]), niveau: this.compte ? Math.sqrt(this.somme / this.compte) : 0};
    for (const id of this.joue.keys()) if (this.joue.size > 2) this.joue.delete(id);      // the answers before the last two
    this.depuis = 0; this.somme = 0; this.compte = 0;
    return m;
  }
}

registerProcessor("lapilli-micro", Micro);
registerProcessor("lapilli-voix", Voix);
