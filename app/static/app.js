// Gschribe – was im Browser passiert
// 1. Aufnahme mit dem Mikrofon (oder Datei), 2. im Browser in 16-kHz-WAV umwandeln,
// 3. an den Server schicken, 4. Text Satz für Satz anzeigen, 5. kopieren / teilen / speichern.
"use strict";

const $ = (id) => document.getElementById(id);

const els = {
  recorder: $("recorder"), recBtn: $("rec-btn"), timer: $("timer"), status: $("status-text"),
  wave: $("wave"), fileIn: $("file-in"), examples: $("examples"), chips: $("chips"),
  result: $("sheet"), text: $("result-text"), meta: $("meta"), skeleton: $("skeleton"), player: $("player"),
  empty: $("empty"), actions: $("actions"), tip: $("tip"),
  copyBtn: $("copy-btn"), shareBtn: $("share-btn"), dlBtn: $("dl-btn"), playBtn: $("play-btn"), fixBtn: $("fix-btn"),
  history: $("history"), historyList: $("history-list"), clearBtn: $("clear-btn"), toast: $("toast"),
};
const isTouch = matchMedia("(pointer: coarse)").matches;
const IDLE_TEXT = isTouch ? "Tippen und reden" : "Klicken oder Leertaste";
let INFO = { max_sec: 600, name: "Gschribe" };
let state = "idle"; // idle | recording | working

// ------------------------------------------------------------------ Hilfsfunktionen
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
};
function fmtTime(s) { s = Math.max(0, Math.floor(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
function fmtSec(s) { return s < 10 ? s.toFixed(1).replace(".", ",") + " s" : Math.round(s) + " s"; }
let toastTimer;
function toast(msg) {
  els.toast.textContent = msg; els.toast.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => els.toast.classList.remove("show"), 2200);
}
function setState(s, msg) {
  state = s;
  els.recorder.classList.remove("state-idle", "state-recording", "state-working");
  els.recorder.classList.add("state-" + s);
  els.recBtn.setAttribute("aria-label", s === "recording" ? "Aufnahme beenden" : s === "working" ? "Wird abgeschrieben" : "Aufnahme starten");
  els.status.textContent = msg || (s === "idle" ? IDLE_TEXT : "");
  els.chips.querySelectorAll("button").forEach((b) => (b.disabled = s !== "idle"));
}

// ------------------------------------------------------------------ Einstellungen vom Server
async function loadInfo() {
  try {
    INFO = await (await fetch("/api/info")).json();
  } catch (e) { return; }
  document.title = `${INFO.name} · Schweizerdeutsch zu Hochdeutsch`;
  const [u1, ...rest] = (INFO.untertitel || "").split(/(?<=\.)\s+/);
  const fill = { name: INFO.name, beschreibung: INFO.beschreibung, autor: INFO.autor,
    modell_version: INFO.modell_version, ergebnisse_hinweis: INFO.ergebnisse_hinweis,
    vergleich_hinweis: INFO.vergleich_hinweis, titel_1: u1, titel_2: rest.join(" ") };
  document.querySelectorAll("[data-cfg]").forEach((el) => { const v = fill[el.dataset.cfg]; if (v) el.textContent = v; });
  const gh = INFO.links?.github, md = INFO.links?.modell;
  ["link-github", "link-github2"].forEach((id) => { if (gh) $(id).href = gh; else $(id).hidden = true; });
  if (md) $("link-model").href = md; else $("link-model").hidden = true;
  $("model-line").textContent = INFO.demo
    ? "Demo-Modus: kein Modell geladen, der Text ist ein Platzhalter."
    : `Modell: ${INFO.modell_name} (${INFO.modell_version || ""}), läuft auf ${INFO.geraet}`;
  if (INFO.max_sec && INFO.max_sec <= 180) $("empty-hint").textContent += ` Pro Aufnahme höchstens ${INFO.max_sec} Sekunden.`;
  renderStats(INFO.ergebnisse || [], INFO.kantone || []);
  renderDemo(INFO.vergleich || []);
  renderCompare(INFO.vergleich || []);
  renderCantons(INFO.kantone || [], INFO.ergebnisse || []);
  renderFacts(INFO.fakten || []);
  renderExamples(INFO.beispiele || []);
}

const KT = { AG: "Aargau", AI: "Appenzell I.", AR: "Appenzell A.", BE: "Bern", BL: "Basel-Land", BS: "Basel-Stadt",
  FR: "Freiburg", GL: "Glarus", GR: "Graubünden", LU: "Luzern", NW: "Nidwalden", OW: "Obwalden", SG: "St. Gallen",
  SH: "Schaffhausen", SO: "Solothurn", SZ: "Schwyz", TG: "Thurgau", UR: "Uri", VS: "Wallis", ZG: "Zug", ZH: "Zürich" };
const pct = (x) => (x * 100).toFixed(1).replace(".", ",") + " %";
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

// Kennzahlen unter dem Titel
function renderStats(erg, kt) {
  const box = $("stats"), items = [];
  const minus = (r) => "−" + Math.round((1 - r.modell / r.basis) * 100) + " %";
  if (erg[0]) items.push([minus(erg[0]), "falsche Wörter über alle Dialekte"]);
  if (erg[1]) items.push([minus(erg[1]), `falsche Wörter im ${erg[1].titel}`]);
  if (kt.length) items.push([String(kt.length), "Kantone im Test, nur fremde Stimmen"]);
  if (!items.length) return;
  for (const [v, l] of items) { const d = el("div"); d.append(el("dt", null, l), el("dd", null, v)); box.appendChild(d); }
  box.hidden = false;
}

// Leeres Textblatt: wechselnde Beispiele aus dem Testset
function renderDemo(list) {
  if (!list.length) return;
  const fig = $("demo"), dots = $("demo-dots");
  let i = 0, timer = 0;
  const show = (k) => {
    i = (k + list.length) % list.length;
    const v = list[i];
    $("demo-kt").textContent = `Beispiel aus dem Test · ${KT[v.kt] || v.kt}`;
    $("demo-a").textContent = v.whisper; $("demo-b").textContent = v.modell;
    dots.querySelectorAll("i").forEach((d, j) => d.classList.toggle("on", j === i));
    fig.classList.remove("swap"); void fig.offsetWidth; fig.classList.add("swap");
  };
  list.forEach(() => dots.appendChild(el("i")));
  fig.hidden = false; show(0);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const tick = () => { if (!document.hidden && !els.empty.hidden) show(i + 1); };
  if (!still && list.length > 1) timer = setInterval(tick, 4500);
  fig.addEventListener("click", () => { show(i + 1); clearInterval(timer); timer = still ? 0 : setInterval(tick, 4500); });
}

function renderCompare(list) {
  const box = $("compare");
  if (!list.length) { const inner = box.closest(".model-inner"); inner.querySelector(".kicker").hidden = true; inner.querySelector("h2").hidden = true; box.hidden = true; return; }
  for (const v of list) {
    const row = el("div", "compare-row"); row.setAttribute("role", "row");
    const kt = el("span", "kt", v.kt); kt.setAttribute("role", "cell");
    kt.appendChild(el("small", null, KT[v.kt] || ""));
    const a = el("span"); a.setAttribute("role", "cell");
    a.append(el("span", "m-label", "Whisper large-v3"), el("span", "wrong", v.whisper));
    const b = el("span"); b.setAttribute("role", "cell");
    b.append(el("span", "m-label", INFO.name), el("span", "right", v.modell));
    row.append(kt, a, b);
    box.appendChild(row);
  }
}

function renderCantons(kt, erg) {
  const box = $("dumbbell");
  const total = erg[0];
  if (total) {
    const less = Math.round((1 - total.modell / total.basis) * 100);
    const how = less >= 18 && less <= 22 ? "rund ein Fünftel weniger Fehler" : `${less} % weniger Fehler`;
    $("kanton-lead").textContent = `Über alle Dialektregionen sinkt der Anteil falscher Wörter von ${pct(total.basis)} auf ${pct(total.modell)}: ${how}. Jeder Punkt ist ein Kanton, links ist besser.`;
  }
  if (erg[1]) $("spc-line").textContent = `${erg[1].titel} (${erg[1].detail}): ${pct(erg[1].basis)} bei Whisper, ${pct(erg[1].modell)} bei ${INFO.name}.`;
  if (!kt.length) { box.hidden = true; return; }
  const rows = total ? [{ kt: "ALLE", name: "Gesamt", basis: total.basis, modell: total.modell, n: null }, ...kt] : kt;
  const max = Math.ceil(Math.max(...rows.map((r) => Math.max(r.basis, r.modell))) * 10) / 10; // z.B. 0.4
  const ticks = []; for (let t = 0; t <= max + 1e-9; t += 0.1) ticks.push(+t.toFixed(1));
  const x = (v) => (v / max) * 100 + "%";
  const axis = el("div", "db-axis"); axis.setAttribute("aria-hidden", "true");
  const tk = el("div", "ticks");
  ticks.forEach((t, i) => { const sp = el("span", i % 2 ? "odd" : null, Math.round(t * 100) + " %"); sp.style.left = x(t); tk.appendChild(sp); });
  axis.append(el("span"), tk, el("span", null, "in %"));
  axis.lastChild.style.textAlign = "right";
  box.appendChild(axis);
  for (const r of rows) {
    const row = el("div", "db-row" + (r.kt === "ALLE" ? " db-total" : "")); row.setAttribute("role", "row");
    const name = el("span", "db-name", r.name || KT[r.kt] || r.kt); name.setAttribute("role", "rowheader");
    if (r.n) name.appendChild(el("small", null, r.kt));
    const tr = el("span", "db-track"); tr.setAttribute("aria-hidden", "true");
    ticks.slice(1).forEach((t) => { const g = el("i", "db-grid"); g.style.left = x(t); tr.appendChild(g); });
    const lo = Math.min(r.basis, r.modell), hi = Math.max(r.basis, r.modell);
    const line = el("i", "db-line"); line.style.left = x(lo); line.style.width = `calc(${x(hi)} - ${x(lo)})`;
    const da = el("i", "db-dot a"); da.style.left = x(r.basis);
    const db = el("i", "db-dot b"); db.style.left = x(r.modell);
    tr.append(line, da, db);
    const val = el("span", "db-val"); val.setAttribute("role", "cell");
    val.append(el("span", "a", (r.basis * 100).toFixed(1).replace(".", ",")), document.createTextNode(" → "), el("b", null, (r.modell * 100).toFixed(1).replace(".", ",")));
    row.append(name, tr, val);
    const tipText = `${r.name || KT[r.kt] || r.kt}${r.n ? ` (${r.n} Aufnahmen)` : ""}\nWhisper: ${pct(r.basis)}\n${INFO.name}: ${pct(r.modell)}`;
    const show = (e) => {
      els.tip.textContent = tipText; els.tip.style.whiteSpace = "pre-line"; els.tip.hidden = false;
      const rr = row.getBoundingClientRect();
      const px = e && e.clientX ? e.clientX : rr.left + rr.width / 2;
      const tw = els.tip.offsetWidth;
      els.tip.style.left = Math.min(innerWidth - tw - 8, Math.max(8, px - tw / 2)) + "px";
      els.tip.style.top = rr.top - els.tip.offsetHeight - 6 + "px";
    };
    const hide = () => (els.tip.hidden = true);
    row.addEventListener("pointermove", show); row.addEventListener("pointerleave", hide);
    box.appendChild(row);
  }
  addEventListener("scroll", () => (els.tip.hidden = true), { passive: true });
}

function renderFacts(list) {
  const dl = $("facts");
  for (const [k, v] of list) { const d = el("div"); d.append(el("dt", null, k), el("dd", null, v)); dl.appendChild(d); }
  if (INFO.modell_version) { const d = el("div"); d.append(el("dt", null, "Version"), el("dd", null, INFO.modell_version)); dl.appendChild(d); }
}

function renderExamples(list) {
  if (!list.length) return;
  els.examples.hidden = false;
  for (const b of list) {
    const c = document.createElement("button");
    c.className = "chip";
    c.innerHTML = `<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l11-6.5a1 1 0 0 0 0-1.72l-11-6.5A1 1 0 0 0 8 5.5Z"/></svg><span></span>`;
    c.querySelector("span").textContent = b.label;
    c.addEventListener("click", async () => {
      if (state !== "idle") return;
      try {
        const blob = await (await fetch("/examples/" + encodeURIComponent(b.datei))).blob();
        handleAudio(blob, `Beispiel ${b.label}`);
      } catch (e) { toast("Beispiel konnte nicht geladen werden"); }
    });
    els.chips.appendChild(c);
  }
}

// ------------------------------------------------------------------ Wellenform
const wave = {
  ctx: els.wave.getContext("2d"), levels: [], analyser: null, raf: 0,
  resize() {
    const r = els.wave.getBoundingClientRect(), d = devicePixelRatio || 1;
    els.wave.width = r.width * d; els.wave.height = r.height * d;
    this.draw();
  },
  draw() {
    const c = this.ctx, w = els.wave.width, h = els.wave.height, d = devicePixelRatio || 1;
    c.clearRect(0, 0, w, h);
    const bw = 3 * d, gap = 3 * d, n = Math.floor(w / (bw + gap));
    const css = getComputedStyle(document.documentElement);
    const col = state === "recording" ? css.getPropertyValue("--red").trim() : css.getPropertyValue("--rule").trim();
    c.fillStyle = col;
    const lv = this.levels.slice(-n);
    const off = w - lv.length * (bw + gap);
    for (let i = 0; i < n; i++) {
      const v = i < n - lv.length ? 0 : lv[i - (n - lv.length)];
      const bh = Math.max(3 * d, v * h * .95);
      const x = state === "recording" ? off + (i - (n - lv.length)) * (bw + gap) : i * (bw + gap);
      if (state === "recording" && i < n - lv.length) continue;
      const y = (h - bh) / 2;
      c.beginPath();
      c.roundRect ? c.roundRect(x, y, bw, bh, bw / 2) : c.rect(x, y, bw, bh);
      c.fill();
    }
  },
  start(stream, actx) {
    this.levels = [];
    const src = actx.createMediaStreamSource(stream);
    this.analyser = actx.createAnalyser();
    this.analyser.fftSize = 1024;
    src.connect(this.analyser);
    const buf = new Float32Array(this.analyser.fftSize);
    let last = 0;
    const loop = (t) => {
      this.raf = requestAnimationFrame(loop);
      this.analyser.getFloatTimeDomainData(buf);
      let sum = 0; for (const x of buf) sum += x * x;
      const rms = Math.sqrt(sum / buf.length);
      const lvl = Math.min(1, Math.pow(rms * 4, .7));
      els.recBtn.style.setProperty("--lvl", (1 + lvl * .35).toFixed(3));
      if (t - last > 45) { this.levels.push(lvl); last = t; this.draw(); }
    };
    this.raf = requestAnimationFrame(loop);
  },
  stop() {
    cancelAnimationFrame(this.raf);
    els.recBtn.style.removeProperty("--lvl");
    this.levels = []; this.draw();
  },
};
addEventListener("resize", () => wave.resize());

// ------------------------------------------------------------------ Aufnahme
let rec = null; // { mr, stream, actx, chunks, t0, tick }
function pickMime() {
  const opts = ["audio/webm;codecs=opus", "audio/mp4", "audio/webm", "audio/ogg;codecs=opus"];
  return opts.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
}
async function startRecording() {
  setState("working", "Mikrofon wird gestartet …"); // sofort sperren, sonst startet ein Doppelklick zwei Aufnahmen
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    const why = location.protocol === "http:" && location.hostname !== "localhost" && location.hostname !== "127.0.0.1"
      ? "Das Mikrofon geht nur über HTTPS. Starte den Server mit --handy oder lade eine Datei hoch."
      : "Dieser Browser kann nicht aufnehmen. Lade eine Datei hoch.";
    toast(why); setState("idle", why); return;
  }
  // AudioContext sofort (noch im Klick) erzeugen, sonst bleibt er auf dem iPhone stumm
  const actx = new (window.AudioContext || window.webkitAudioContext)();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    const msg = e.name === "NotAllowedError" ? "Mikrofon nicht erlaubt. Bitte in den Browser-Einstellungen freigeben." : "Kein Mikrofon gefunden.";
    toast(msg); setState("idle", msg); actx.close(); return;
  }
  if (actx.state === "suspended") actx.resume().catch(() => {});
  const mime = pickMime();
  let mr;
  try { mr = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined); }
  catch (e) { stream.getTracks().forEach((t) => t.stop()); actx.close(); setState("idle", "Aufnahme geht in diesem Browser nicht. Lade eine Datei hoch."); return; }
  const chunks = [];
  mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  mr.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    actx.close();
    const blob = new Blob(chunks, { type: mr.mimeType || mime || "audio/webm" });
    if (lv) finishLive(lv, blob); else handleAudio(blob, "Aufnahme");
  };
  let lv = null;
  mr.start(250);
  rec = { mr, stream, actx, t0: performance.now() };
  setState("recording", isTouch ? "Tippen zum Beenden" : "Klicken zum Beenden");
  wave.start(stream, actx);
  if (INFO.live) { try { lv = rec.live = live.start(stream, actx); } catch (e) { lv = null; } }
  rec.tick = setInterval(() => {
    const s = (performance.now() - rec.t0) / 1000;
    els.timer.textContent = fmtTime(s);
    if (s >= INFO.max_sec) stopRecording();
  }, 200);
  if (navigator.vibrate) navigator.vibrate(15);
}
function stopRecording() {
  if (!rec) return;
  clearInterval(rec.tick);
  wave.stop();
  const dur = (performance.now() - rec.t0) / 1000;
  const r = rec; rec = null;
  if (r.live) { liveStop(r.live, dur >= 0.6); if (dur < 0.6 && !current) { els.text.hidden = true; els.empty.hidden = false; els.meta.textContent = ""; } }
  if (dur < 0.6) { r.mr.onstop = () => { r.stream.getTracks().forEach((t) => t.stop()); r.actx.close(); };
    r.mr.stop(); setState("idle", "Zu kurz. Rede mindestens eine Sekunde."); els.timer.textContent = "0:00"; return; }
  setState("working", r.live ? "Letzter Satz wird abgeschrieben …" : "Wird vorbereitet …");
  r.mr.stop();
  if (navigator.vibrate) navigator.vibrate(10);
}
els.recBtn.addEventListener("click", () => {
  if (state === "idle") startRecording();
  else if (state === "recording") stopRecording();
});
addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat) return;
  const t = e.target;
  if (t.isContentEditable || t.getAttribute?.("role") === "button" || ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A", "LABEL"].includes(t.tagName)) return;
  e.preventDefault();
  els.recBtn.click();
});

// ------------------------------------------------------------------ Datei / Drag & Drop
$("file-btn").addEventListener("keydown", (e) => {
  if ((e.key === "Enter" || e.key === " ") && state === "idle") { e.preventDefault(); els.fileIn.click(); }
});
els.fileIn.addEventListener("change", () => {
  const f = els.fileIn.files[0];
  if (f && state === "idle") handleAudio(f, f.name);
  els.fileIn.value = "";
});
let dragDepth = 0;
addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { dragDepth++; els.recorder.classList.add("drag"); } });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; els.recorder.classList.remove("drag"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; els.recorder.classList.remove("drag");
  const f = e.dataTransfer.files[0];
  if (f && state === "idle") handleAudio(f, f.name);
});

// ------------------------------------------------------------------ Audio -> 16 kHz WAV (im Browser)
async function toWav16k(blob) {
  const buf = await blob.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let decoded;
  try {
    decoded = await new Promise((res, rej) => { const p = ctx.decodeAudioData(buf, res, rej); if (p?.then) p.then(res, rej); });
  } finally { ctx.close(); }
  const sec = Math.min(decoded.duration, INFO.max_sec || 600);
  const off = new OfflineAudioContext(1, Math.ceil(sec * 16000), 16000);
  const src = off.createBufferSource();
  src.buffer = decoded; src.connect(off.destination); src.start();
  const out = (await off.startRendering()).getChannelData(0);
  return { wav: wavBlob(out), dauer: decoded.duration };
}
function wavBlob(out) {
  // WAV-Datei bauen (16 kHz mono): 44 Byte Kopf + 16-Bit-Werte
  const dv = new DataView(new ArrayBuffer(44 + out.length * 2));
  const w = (o, s) => [...s].forEach((c, i) => dv.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); dv.setUint32(4, 36 + out.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, 16000, true); dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  w(36, "data"); dv.setUint32(40, out.length * 2, true);
  for (let i = 0; i < out.length; i++) dv.setInt16(44 + i * 2, Math.max(-1, Math.min(1, out[i])) * 0x7fff, true);
  return new Blob([dv], { type: "audio/wav" });
}

// ------------------------------------------------------------------ An den Server schicken
let current = null; // { text, audioUrl, quelle }
async function handleAudio(blob, quelle) {
  setState("working", "Wird vorbereitet …");
  els.timer.textContent = "0:00";
  showResult();
  setCurrent(blob, quelle);

  let upload = blob, name = "audio";
  try {
    // Sehr grosse Dateien nicht im Browser entpacken (das Handy hat zu wenig Speicher), der Server kürzt sie selbst
    if (blob.size > 40 * 1024 * 1024) throw new Error("zu gross");
    const r = await toWav16k(blob);
    upload = r.wav; name = "audio.wav";
  } catch (e) {
    // Browser kann die Datei nicht lesen (z.B. Video-Format): Server versucht es selbst
  }
  setState("working", "Wird abgeschrieben …");
  const fd = new FormData();
  fd.append("audio", upload, name);
  const parts = [], unsicher = [];
  let dauer = 0, fertig = false;
  try {
    const resp = await fetch("/api/transcribe", { method: "POST", body: fd });
    if (!resp.ok) {
      let msg = `Fehler ${resp.status}`;
      try { const j = await resp.json(); msg = j.fehler || j.detail || msg; } catch (e) {}
      throw new Error(msg);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let rest = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      rest += dec.decode(value, { stream: true });
      let i;
      while ((i = rest.indexOf("\n")) >= 0) {
        const line = rest.slice(0, i); rest = rest.slice(i + 1);
        if (!line.trim()) continue;
        const m = JSON.parse(line);
        if (m.typ === "start") {
          dauer = m.dauer;
          els.meta.textContent = `${fmtSec(dauer)} Audio`;
          if (m.warten) els.status.textContent = "Kurz warten, jemand anderes ist dran …";
          if (m.gekuerzt) toast(m.max_sec < 120 ? `Nur die ersten ${m.max_sec} Sekunden werden abgeschrieben` : `Nur die ersten ${Math.round(m.max_sec / 60)} Minuten werden abgeschrieben`);
        } else if (m.typ === "satz") {
          parts.push(m.text);
          if (m.unsicher) unsicher.push(...m.unsicher);
          els.skeleton.classList.remove("show");
          const span = document.createElement("span");
          span.className = "new";
          span.textContent = (els.text.textContent ? " " : "") + m.text;
          els.text.appendChild(span);
        } else if (m.typ === "fehler") {
          throw new Error(m.text);
        } else if (m.typ === "fertig") {
          fertig = true;
          els.meta.textContent = `${fmtSec(dauer)} Audio, in ${fmtSec(m.rechenzeit)} abgeschrieben`;
        }
      }
    }
    current.text = parts.join(" ").trim();
    if (!fertig) throw new Error("Die Verbindung zum Server ist abgebrochen. Bitte nochmals versuchen.");
    if (!current.text) {
      els.text.textContent = "Kein Text erkannt. Rede näher am Mikrofon oder etwas lauter.";
      els.text.classList.add("error");
    } else {
      zeige(current.text, unsicher); // Animationen aufräumen, unsichere Wörter markieren
      addHistory(current.text, quelle);
    }
    els.actions.hidden = !current.text;
    setState("idle");
  } catch (e) {
    els.text.textContent = e.message || "Verbindung zum Server unterbrochen.";
    els.text.classList.add("error");
    setState("idle");
  } finally {
    els.result.classList.remove("working");
    els.skeleton.classList.remove("show");
  }
}
function setCurrent(blob, quelle) {
  if (current?.audioUrl) URL.revokeObjectURL(current.audioUrl);
  current = { text: "", audioUrl: URL.createObjectURL(blob), quelle, blob };
  els.fixBtn.hidden = true;
  els.playBtn.hidden = false;
  els.player.src = current.audioUrl; els.player.hidden = true;
}

// ------------------------------------------------------------------ Live-Text während der Aufnahme
// Die Seite hört mit (16 kHz), schickt alle gut 1 s das Gesagte als schnelle Vorschau (grau) und
// nach jeder Sprechpause den fertigen Satz zum genauen Abschreiben (schwarz). Am Ende ist der Text
// schon fast fertig: nur der letzte Satz fehlt noch.
const live = {
  start(stream, actx) {
    const ratio = actx.sampleRate / 16000;
    const lv = {
      audio: new Float32Array(16000 * 60), len: 0, pos: 0, prev: 0, segStart: 0, segId: 0,
      speech: 0, silence: 0, nf: 0.02, busy: false, lastPrev: 0, ended: false, failed: false,
      pending: [], curEl: null, t0: performance.now(),
    };
    els.empty.hidden = true; els.text.hidden = false; els.actions.hidden = true;
    els.text.classList.remove("error"); els.text.textContent = ""; els.meta.textContent = "Live"; els.meta.classList.add("live-on");
    els.skeleton.classList.remove("show");
    lv.curEl = live.span(lv);
    lv.src = actx.createMediaStreamSource(stream);
    lv.node = actx.createScriptProcessor(4096, 1, 1);
    lv.node.onaudioprocess = (e) => {
      if (lv.ended) return;
      const x = e.inputBuffer.getChannelData(0);
      // auf 16 kHz umrechnen (lineare Interpolation, Rest wird ins nächste Stück mitgenommen)
      let p = lv.pos;
      if (lv.len + x.length >= lv.audio.length) { const a = new Float32Array(lv.audio.length * 2); a.set(lv.audio); lv.audio = a; }
      while (p < x.length - 1) {
        const i = Math.floor(p), f = p - i, a = i < 0 ? lv.prev : x[i];
        lv.audio[lv.len++] = a * (1 - f) + x[i + 1] * f;
        p += ratio;
      }
      lv.pos = p - x.length; lv.prev = x[x.length - 1];
      // Sprechen oder Pause? (Schwelle passt sich dem Grundrauschen an)
      let sum = 0; for (const v of x) sum += v * v;
      const rms = Math.sqrt(sum / x.length), ms = x.length / actx.sampleRate * 1000;
      lv.nf = rms < lv.nf ? rms : lv.nf * 1.01;
      if (rms > Math.max(0.006, lv.nf * 3)) { lv.speech += ms; lv.silence = 0; } else lv.silence += ms;
      const segSec = (lv.len - lv.segStart) / 16000;
      if (lv.speech >= 500 && lv.silence >= 550 && segSec >= 1.2) live.cut(lv, lv.len - Math.round(lv.silence / 2 * 16));
      else if (segSec >= 24) live.cut(lv, lv.len);
      else if (lv.speech < 150 && lv.silence > 1500) { lv.segStart = Math.max(lv.segStart, lv.len - 8000); lv.speech = 0; } // nur Stille: nicht mitschicken
    };
    lv.src.connect(lv.node); lv.node.connect(actx.destination); // ohne Verbindung ruft Chrome onaudioprocess nicht auf
    lv.timer = setInterval(() => live.preview(lv), 300);
    return lv;
  },
  span(lv) {
    const s = document.createElement("span");
    s.className = "live"; els.text.appendChild(s); return s;
  },
  async post(audio, genau) {
    const fd = new FormData();
    fd.append("audio", wavBlob(audio), "live.wav");
    fd.append("genau", genau ? "1" : "0");
    const r = await fetch("/api/live", { method: "POST", body: fd });
    if (!r.ok) throw new Error("live " + r.status);
    return r.json();
  },
  setText(el, t) { el.textContent = t ? (el.previousSibling && el.previousSibling.textContent ? " " : "") + t : ""; },
  async preview(lv) {
    const now = performance.now();
    if (lv.ended || lv.busy || lv.failed || now - lv.lastPrev < 1200 || lv.speech < 300 || lv.len - lv.segStart < 12800) return;
    lv.busy = true; lv.lastPrev = now;
    const el = lv.curEl, from = Math.max(lv.segStart, lv.len - 30 * 16000);
    try {
      const j = await live.post(lv.audio.slice(from, lv.len), false);
      // auch wenn der Satz inzwischen fertig ist: grau zeigen, bis die genaue Fassung da ist
      if (j.text && el.isConnected && el.classList.contains("live")) live.setText(el, j.text);
    } catch (e) { /* Vorschau ist nur ein Extra */ }
    lv.busy = false;
  },
  cut(lv, at) {
    const seg = lv.audio.slice(lv.segStart, at), el = lv.curEl;
    lv.segStart = at; lv.segId++; lv.speech = 0; lv.silence = 0;
    if (!lv.ended) lv.curEl = live.span(lv);
    if (seg.length < 0.4 * 16000) { if (!el.textContent) el.remove(); return; }
    lv.pending.push(live.post(seg, true).then((j) => {
      live.setText(el, j.text || ""); el.classList.remove("live");
      if (!j.text) el.remove();
    }, () => { lv.failed = true; }));
  },
};
function liveStop(lv, behalten) {
  if (lv.ended) return;
  lv.ended = true;
  els.meta.classList.remove("live-on");
  clearInterval(lv.timer);
  try { lv.node.disconnect(); lv.src.disconnect(); } catch (e) {}
  if (behalten && lv.speech >= 150) live.cut(lv, lv.len); // letzter Satz: genau abschreiben (Span bleibt stehen)
  else if (!lv.curEl.textContent) lv.curEl.remove();
}
// Text anzeigen, unsichere Wörter (Whisper unter 50 % sicher) leicht unterstreichen
function zeige(text, unsicher) {
  els.text.textContent = "";
  const offen = new Map();
  for (const w of unsicher || []) offen.set(w, (offen.get(w) || 0) + 1);
  for (const tok of text.split(/(\s+)/)) {
    if (offen.get(tok) > 0) {
      offen.set(tok, offen.get(tok) - 1);
      const m = document.createElement("mark");
      m.className = "unsicher"; m.title = "Hier ist sich das Modell unsicher"; m.textContent = tok;
      els.text.appendChild(m);
    } else els.text.appendChild(document.createTextNode(tok));
  }
}

// Korrektur lernen: wer den Text von Hand verbessert, kann Audio + richtigen Text fürs nächste Training speichern
els.text.addEventListener("input", () => {
  const t = getText();
  els.fixBtn.hidden = !(INFO.sammeln && current?.blob && t && t !== current.text);
});
els.fixBtn.addEventListener("click", async () => {
  const t = getText(); if (!t || !current?.blob) return;
  els.fixBtn.disabled = true;
  try {
    let audio = current.blob, name = "audio";
    try { audio = (await toWav16k(current.blob)).wav; name = "audio.wav"; } catch (e) {}
    const fd = new FormData(); fd.append("audio", audio, name); fd.append("text", t);
    const r = await fetch("/api/korrektur", { method: "POST", body: fd });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.fehler || j.detail || `Fehler ${r.status}`);
    current.text = t; els.fixBtn.hidden = true;
    toast(`Gespeichert. Kommt ins nächste Training (${j.anzahl} gesammelt)`);
  } catch (e) { toast(e.message || "Speichern ging nicht"); }
  finally { els.fixBtn.disabled = false; }
});

// Ganze Aufnahme in einem Durchgang abschreiben (gibt null zurück, wenn etwas schiefgeht)
async function fullPass(wav) {
  try {
    const fd = new FormData(); fd.append("audio", wav, "audio.wav");
    const resp = await fetch("/api/transcribe", { method: "POST", body: fd });
    if (!resp.ok) return null;
    const body = await resp.text();
    const parts = [], unsicher = []; let fertig = false;
    for (const line of body.split("\n")) {
      if (!line.trim()) continue;
      const m = JSON.parse(line);
      if (m.typ === "satz") { parts.push(m.text); if (m.unsicher) unsicher.push(...m.unsicher); }
      else if (m.typ === "fehler") return null;
      else if (m.typ === "fertig") fertig = true;
    }
    const t = parts.join(" ").trim();
    return fertig && t ? { text: t, unsicher } : null;
  } catch (e) { return null; }
}

async function finishLive(lv, blob) {
  const t0 = performance.now();
  setCurrent(blob, "Aufnahme");
  els.result.classList.add("working");
  await Promise.all(lv.pending);
  els.result.classList.remove("working");
  const segs = els.text.querySelectorAll("span").length;
  const text = [...els.text.querySelectorAll("span")].map((s) => s.textContent.trim()).filter(Boolean).join(" ");
  if (lv.failed || !text) { handleAudio(blob, "Aufnahme"); return; } // Live hat nicht geklappt: wie bisher alles auf einmal
  current.text = text;
  els.text.textContent = text;
  const dauer = lv.len / 16000;
  // Der Live-Text ist sofort benutzbar. Im Hintergrund wird die ganze Aufnahme nochmals am Stück
  // abgeschrieben (das Modell sieht dann den Zusammenhang). Kommt etwas anderes heraus, wird der Text ersetzt.
  const fertig = `${fmtSec(dauer)} Audio, ${fmtSec((performance.now() - t0) / 1000)} nach dem Stopp fertig`;
  els.meta.textContent = fertig;
  els.actions.hidden = false;
  setState("idle");
  const meins = current;
  let endText = text;
  if ((dauer >= 3 && segs > 1) || (INFO.markieren && dauer >= 1)) {
    els.meta.textContent = `${fmtSec(dauer)} Audio, wird noch geprüft …`;
    const ganz = await fullPass(wavBlob(lv.audio.subarray(0, lv.len)));
    if (ganz) endText = ganz.text;
    // Nur ersetzen, wenn dieser Text noch angezeigt wird und nicht von Hand geändert wurde
    if (current === meins && !rec && getText() === text) {
      const anders = ganz && ganz.text !== text;
      if (ganz) { current.text = ganz.text; zeige(ganz.text, ganz.unsicher); }
      if (anders) { els.text.classList.add("refined"); setTimeout(() => els.text.classList.remove("refined"), 1200); }
      els.meta.textContent = fertig + (anders ? ", im Zusammenhang verbessert" : "");
    }
  }
  addHistory(endText, "Aufnahme");
}

function showResult() {
  els.empty.hidden = true; els.text.hidden = false; els.actions.hidden = true;
  els.result.classList.add("working");
  els.text.classList.remove("error");
  els.text.textContent = ""; els.meta.textContent = "";
  els.skeleton.classList.add("show");
  if (innerWidth <= 860) setTimeout(() => els.result.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
}

// ------------------------------------------------------------------ Kopieren, Teilen, Speichern
const getText = () => els.text.innerText.trim();
async function copyText(t) {
  try { await navigator.clipboard.writeText(t); return true; } catch (e) {
    const ta = document.createElement("textarea"); ta.value = t; ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    const ok = document.execCommand("copy"); ta.remove(); return ok;
  }
}
els.copyBtn.addEventListener("click", async () => {
  const t = getText(); if (!t) return;
  if (await copyText(t)) {
    const span = els.copyBtn.querySelector("span");
    els.copyBtn.classList.add("done"); span.textContent = "Kopiert";
    setTimeout(() => { els.copyBtn.classList.remove("done"); span.textContent = "Kopieren"; }, 1600);
  } else toast("Kopieren ging nicht");
});
els.shareBtn.addEventListener("click", async () => {
  const t = getText(); if (!t) return;
  if (navigator.share) {
    try { await navigator.share({ text: t }); } catch (e) {}
  } else if (await copyText(t)) toast("Text kopiert. Dieser Browser kann nicht direkt teilen.");
});
els.dlBtn.addEventListener("click", () => {
  const t = getText(); if (!t) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([t + "\n"], { type: "text/plain;charset=utf-8" }));
  a.download = `${(INFO.name || "text").toLowerCase()}-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.txt`;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
els.playBtn.addEventListener("click", () => {
  if (!current?.audioUrl) return;
  els.player.hidden = !els.player.hidden;
  if (!els.player.hidden) els.player.play().catch(() => {});
  else els.player.pause();
});

// ------------------------------------------------------------------ Verlauf (nur auf diesem Gerät)
function addHistory(text, quelle) {
  const h = store.get("verlauf", []);
  h.unshift({ text, quelle, zeit: Date.now() });
  store.set("verlauf", h.slice(0, 20));
  renderHistory();
}
function renderHistory() {
  const h = store.get("verlauf", []);
  els.history.hidden = !h.length;
  els.historyList.innerHTML = "";
  const fmt = new Intl.DateTimeFormat("de-CH", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  for (const item of h) {
    const li = document.createElement("li");
    li.tabIndex = 0;
    li.innerHTML = `<span class="h-text"></span><span class="h-time"></span>`;
    li.setAttribute("role", "button");
    li.querySelector(".h-text").textContent = item.text;
    li.querySelector(".h-time").textContent = fmt.format(item.zeit);
    const open = () => {
      if (state !== "idle") return;
      els.result.classList.remove("working"); els.empty.hidden = true; els.text.hidden = false; els.actions.hidden = false;
      els.text.classList.remove("error"); els.text.textContent = item.text;
      els.meta.textContent = item.quelle || ""; els.player.hidden = true;
      if (current?.audioUrl) URL.revokeObjectURL(current.audioUrl);
      current = { text: item.text }; els.fixBtn.hidden = true;
      els.playBtn.hidden = true;
      els.result.scrollIntoView({ behavior: "smooth", block: "start" });
    };
    li.addEventListener("click", open);
    li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
    els.historyList.appendChild(li);
  }
}
els.clearBtn.addEventListener("click", () => { store.set("verlauf", []); renderHistory(); toast("Verlauf gelöscht"); });

// ------------------------------------------------------------------ Hell / Dunkel
$("theme-btn").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  store.set("theme", root.dataset.theme);
  try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  wave.draw();
});

// ------------------------------------------------------------------ Start
const topBar = document.querySelector(".top");
addEventListener("scroll", () => topBar.classList.toggle("scrolled", scrollY > 4), { passive: true });
setState("idle");
wave.resize();
renderHistory();
loadInfo();
