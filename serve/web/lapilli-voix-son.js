// Lapilli (v0.14): the voice's sound, on the browser's audio thread (lapilli-voix.js loads this with audioWorklet.addModule).
//   "lapilli-micro"  the microphone, at whatever rate the browser gives it, made 16 kHz, 16-bit, mono, 32 ms at a time
//   "lapilli-voix"   the answer's sound, 16-bit mono at 24 kHz, as it comes, at whatever rate the loudspeaker takes: held the moment
//                    someone speaks, taken up where it was, or dropped; it says how much of which answer was heard
// Both run in ONE audio context, at the machine's own rate: Firefox takes out of the microphone only the sound of the context it is in
// (measured: with two, the voice heard itself, and answered itself for ever).
"use strict";

const VERS = 16000, TRAME = 512, VOIX = 24000;

/** A low-pass at fc (of the input's rate), read between its points: a windowed sine, `demi` input samples each side, 64 points each. */
function passeBas(fc, demi) {
  const n = demi * 64 + 1, table = new Float32Array(n + 1);
  for (let i = 0; i < n; i++) {
    const t = i / 64, x = 2 * Math.PI * fc * t;
    table[i] = 2 * fc * (i ? Math.sin(x) / x : 1) * (0.5 + 0.5 * Math.cos(Math.PI * t / demi));
  }
  return table;
}

class Micro extends AudioWorkletProcessor {
  constructor() {
    super();
    // one output sample every `pas` input samples, through a low-pass at 7.2 kHz (what is above half of 16 kHz would fold back
    // into the voice): a windowed sine, 16 of its zero crossings each side, kept as a table of 64 points per input sample
    this.pas = sampleRate / VERS;
    this.demi = Math.ceil(16 * Math.max(1, this.pas));
    this.table = passeBas(Math.min(0.5, 7200 / sampleRate), this.demi);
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
    this.joue = new Map();                                     // answer -> samples heard
    this.depuis = 0; this.somme = 0; this.compte = 0; this.actif = false;
    // the last samples of the voice, and where the next output sample falls after the middle one; what is above the voice's own band
    // (its mirror, in a loudspeaker's faster rate) is taken out, and above the loudspeaker's when that one is slower
    this.pas = VOIX / sampleRate;
    this.demi = Math.ceil(32 * Math.max(1, this.pas));
    this.table = this.pas === 1 ? null : passeBas(0.475 / Math.max(1, this.pas), this.demi);
    this.passe = new Float32Array(this.demi * 2);              // a ring: `tete` is its oldest sample
    this.tete = 0; this.t = 0; this.reste = 0;                 // reste: what the ring still holds of the voice
    this.port.onmessage = ({data}) => {
      if (data.son) this.file.push({id: data.id, x: new Int16Array(data.son), i: 0});
      else if (data.ordre === "tenir") this.but = 0;
      else if (data.ordre === "reprendre") this.but = 1;
      else if (data.ordre === "vider") { this.vider = true; this.but = 0; }
    };
  }
  /** The next sample of the voice into the ring; 0 once there is none. */
  avance() {
    const f = this.file[0];
    let v = 0;
    if (f) {
      v = f.x[f.i++] / 32768;
      this.joue.set(f.id, (this.joue.get(f.id) || 0) + 1);
      if (!this.actif) { this.actif = true; this.port.postMessage({debut: f.id}); }
      if (f.i >= f.x.length) this.file.shift();
      this.reste = this.passe.length;
    } else this.reste--;
    this.passe[this.tete] = v;
    this.tete = (this.tete + 1) % this.passe.length;
  }
  process(_, sorties) {
    const s = sorties[0][0], pente = 1 / (0.03 * sampleRate), p = this.passe, n = p.length;
    for (let k = 0; k < s.length; k++) {
      if (this.gain !== this.but) this.gain = this.but > this.gain ? Math.min(this.but, this.gain + pente) : Math.max(this.but, this.gain - pente);
      s[k] = 0;
      if (this.gain === 0) {
        if (this.vider) { this.file = []; this.vider = false; this.but = 1; p.fill(0); this.reste = 0; }
        continue;                                              // held: it does not move on
      }
      if (!this.file.length && this.reste <= 0) {
        if (this.vider) { this.vider = false; this.but = 1; }
        continue;
      }
      this.t += this.pas;
      while (this.t >= 1) { this.avance(); this.t -= 1; }
      let v = 0;
      if (!this.table) v = p[(this.tete + this.demi - 1) % n];
      else {
        for (let i = 0, j = this.tete; i < n; i++) {           // the output falls between the samples demi - 1 and demi of the ring
          const u = Math.abs(i - this.demi + 1 - this.t) * 64, w = u | 0;
          if (w < this.table.length - 1) v += p[j] * (this.table[w] + (this.table[w + 1] - this.table[w]) * (u - w));
          if (++j === n) j = 0;
        }
      }
      v *= this.gain;
      s[k] = v > 1 ? 1 : v < -1 ? -1 : v;
      this.somme += v * v; this.compte++;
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
    const m = {joue: [...this.joue].map(([id, n]) => [id, n / VOIX]), niveau: this.compte ? Math.sqrt(this.somme / this.compte) : 0};
    for (const id of this.joue.keys()) if (this.joue.size > 2) this.joue.delete(id);      // the answers before the last two
    this.depuis = 0; this.somme = 0; this.compte = 0;
    return m;
  }
}

registerProcessor("lapilli-micro", Micro);
registerProcessor("lapilli-voix", Voix);
