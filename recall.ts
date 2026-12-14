#!/usr/bin/env bun
// poc-history-recall.ts — lane B feature: semantic-ish recall + "rarest anomaly" mining over every agent transcript on pens.
// IDEAS
//  1. Zero-API pseudo-embeddings: hashed word/bigram/char-n-gram features -> seeded signed random projection (D dims).
//  2. Two modes. `ask`: hybrid cosine + lexical overlap, MMR-diversified across sessions, with time-neighbour context.
//     `rare`: anomaly mining — SimHash-LSH bands put each chunk in buckets; chunks that share buckets with almost
//     nobody (low local density) are the one-off events humans skim past. Different --seed = different hyperplanes =
//     a different "lens" on rarity; run several seeds and intersect for robust oddities (--lenses N does it in one run).
//  3. Output is redacted: token-shaped + high-entropy strings are masked before printing; nothing is written.
// RUN: bun -i poc-history-recall.ts ask "when did the guided_json 400 happen" --seed 3
//      bun -i poc-history-recall.ts rare --seed 9 --lenses 3 --k 12 [--since 2026-11-15] [--roots a,b]
import seedrandom from "seedrandom";
import { parseArgs } from "node:util";
import { readdirSync, statSync, readFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";

const { values: a, positionals } = parseArgs({ allowPositionals: true, options: {
  seed: { type: "string", default: "1" }, k: { type: "string", default: "8" }, dims: { type: "string", default: "256" },
  roots: { type: "string", default: "" }, since: { type: "string", default: "2026-11-01" }, "max-files": { type: "string", default: "4000" },
  "max-chunks": { type: "string", default: "60000" }, "chunk-chars": { type: "string", default: "700" }, lenses: { type: "string", default: "1" },
  bands: { type: "string", default: "16" }, code: { type: "boolean", default: false }, rows: { type: "string", default: "8" }, json: { type: "boolean", default: false },
}});
const [mode = "ask", ...rest] = positionals; const query = rest.join(" ");
const H = homedir(); const rng = seedrandom(a.seed);
const roots = (a.roots ? a.roots.split(",").map(r => resolve(r.replace(/^~/, H))) :
  [".tau/agent/sessions", "tmp/.tau/agent/sessions", ".rig/workspaces", ".local/share/sigma/sessions", ".claude/projects", ".codex/sessions", ".gemini/tmp", ".copilot/session-state", "pens/control-plane/product/squawk", ".local/share/squawk"].map(p => join(H, p))).filter(existsSync);
const sinceMs = Date.parse(a.since!);

// ---------- collect files (seeded sample if over budget) ----------
let files: { f: string; m: number }[] = [];
const walk = (d: string, depth = 0) => { if (depth > 6) return; let ents: any[] = []; try { ents = readdirSync(d, { withFileTypes: true }); } catch { return; }
  for (const e of ents) { const p = join(d, e.name); if (e.isDirectory()) { if (!/node_modules|\.git$|cache/i.test(e.name)) walk(p, depth + 1); }
    else if (/\.(jsonl|json|md|txt|log)$/i.test(e.name)) { try { const st = statSync(p); if (st.mtimeMs >= sinceMs && st.size < 64e6 && st.size > 200) files.push({ f: p, m: st.mtimeMs }); } catch {} } } };
roots.forEach(r => walk(r));
if (files.length > Number(a["max-files"])) files = files.map(x => [rng(), x] as const).sort((p, q) => p[0] - q[0]).slice(0, Number(a["max-files"])).map(x => x[1]);

// ---------- chunk: pull human/agent text out of jsonl, else raw ----------
type Chunk = { file: string; ts: number; text: string };
const chunks: Chunk[] = []; const CC = Number(a["chunk-chars"]);
const texty = (o: any, acc: string[], depth = 0) => { if (depth > 6 || acc.join("").length > 20000) return; if (typeof o === "string") { if (o.length > 20) acc.push(o); return; }
  if (Array.isArray(o)) return o.forEach(x => texty(x, acc, depth + 1)); if (o && typeof o === "object") for (const [k, v] of Object.entries(o)) if (/text|content|message|thinking|output|prompt|summary|body/i.test(k)) texty(v, acc, depth + 1); };
outer: for (const { f, m } of files) {
  let raw = ""; try { raw = readFileSync(f, "utf8"); } catch { continue; }
  const lines = f.endsWith(".jsonl") ? raw.split("\n") : [raw];
  for (const ln of lines) { if (!ln.trim()) continue; let txt = ln, ts = m;
    if (f.endsWith(".jsonl") || f.endsWith(".json")) { try { const j = JSON.parse(ln); const acc: string[] = []; texty(j, acc); txt = acc.join("\n");
      const t = j.timestamp ?? j.ts ?? j.created_at ?? j.time; if (t) { const p = typeof t === "number" ? (t < 1e12 ? t * 1000 : t) : Date.parse(t); if (!isNaN(p)) ts = p; } } catch {} }
    for (let i = 0; i < txt.length; i += CC) { const c = txt.slice(i, i + CC).trim(); if (c.length > 60) chunks.push({ file: f, ts, text: c }); if (chunks.length >= Number(a["max-chunks"])) break outer; } }
}
// exact-dup suppression (tool echoes repeat a lot)
const seen = new Set<string>(); // drop binary garbage (red herring: binary is "rare" for boring reasons)
const printable = (t: string) => (t.match(/[\x20-\x7e\n\t]/g)?.length ?? 0) / t.length;
const uniq = chunks.filter(c => { if (printable(c.text) < 0.95) return false; const k = c.text.slice(0, 160); if (seen.has(k)) return false; seen.add(k); return true; });
console.error(`[index] roots=${roots.length} files=${files.length} chunks=${chunks.length} unique=${uniq.length} seed=${a.seed}`);
if (!uniq.length) { console.error("nothing to index (check --roots/--since)"); process.exit(2); }

// ---------- pseudo-embedding ----------
const D = Number(a.dims);
const fnv = (s: string) => { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } return h >>> 0; };
const toks = (s: string) => s.toLowerCase().split(/[^a-z0-9_]+/).filter(w => w.length > 1 && w.length < 30);
function embed(text: string, salt: number) { const v = new Float32Array(D); const ws = toks(text);
  const add = (f: string, w: number) => { const h = (fnv(f) ^ salt) >>> 0; v[h % D] += (h & 0x80000000 ? -1 : 1) * w; };
  ws.forEach((w, i) => { add(`w:${w}`, 1); if (i) add(`b:${ws[i - 1]}_${w}`, 0.5); if (w.length > 5) for (let j = 0; j + 4 <= w.length; j++) add(`c:${w.slice(j, j + 4)}`, 0.25); });
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; for (let i = 0; i < D; i++) v[i] /= n; return v; }
const cos = (x: Float32Array, y: Float32Array) => { let s = 0; for (let i = 0; i < D; i++) s += x[i] * y[i]; return s; };
const redact = (s: string) => s.replace(/\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{16,}|nvapi-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|xox[abp]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9._-]+)\b/g, "‹token›")
  .replace(/\b[A-Za-z0-9+/_-]{32,}={0,2}\b/g, m => (new Set(m).size > 14 ? "‹hi-entropy›" : m));
const short = (c: Chunk) => ({ when: new Date(c.ts).toISOString().slice(0, 16).replace("T", " ") + "Z", file: c.file.replace(H, "~"), text: redact(c.text.replace(/\s+/g, " ")).slice(0, 260) });

const salt0 = fnv(`seed:${a.seed}`); const V = uniq.map(c => embed(c.text, salt0));
let out: any[] = [];
if (mode === "ask") {
  if (!query) { console.error('usage: ask "question"'); process.exit(2); }
  const qv = embed(query, salt0); const qt = new Set(toks(query));
  const scored = uniq.map((c, i) => { const ct = toks(c.text); const lex = ct.filter(w => qt.has(w)).length / Math.sqrt(1 + ct.length); return { i, s: cos(qv, V[i]) + 0.35 * lex }; }).sort((x, y) => y.s - x.s).slice(0, 200);
  const picked: typeof scored = [];
  while (picked.length < Number(a.k) && scored.length) { let bi = 0, best = -1e9;
    scored.forEach((c, j) => { const red = picked.length ? Math.max(...picked.map(p => cos(V[p.i], V[c.i]) + (uniq[p.i].file === uniq[c.i].file ? 0.1 : 0))) : 0; const v = 0.75 * c.s - 0.25 * red; if (v > best) { best = v; bi = j; } });
    picked.push(scored.splice(bi, 1)[0]); }
  out = picked.map(p => ({ score: +p.s.toFixed(3), ...short(uniq[p.i]) }));
} else if (mode === "rare") {
  // LSH over L lenses; rarity = 1 / mean bucket population across bands; robust = rare under every lens
  const L = Number(a.lenses), B = Number(a.bands), R = Number(a.rows); const rarity = new Float64Array(uniq.length);
  for (let lens = 0; lens < L; lens++) {
    const lr = seedrandom(`${a.seed}:${lens}`); const planes = Array.from({ length: B * R }, () => Float32Array.from({ length: D }, () => lr() - 0.5));
    const sig = V.map(v => planes.map(p => (cos(p as any, v) >= 0 ? 1 : 0)));
    for (let b = 0; b < B; b++) { const buckets = new Map<string, number[]>();
      sig.forEach((s, i) => { const k = s.slice(b * R, b * R + R).join(""); (buckets.get(k) ?? buckets.set(k, []).get(k)!).push(i); });
      for (const ids of buckets.values()) for (const i of ids) rarity[i] += 1 / (ids.length * B * L); }
  }
  // demote junk: very short or mostly-symbol chunks are "rare" for boring reasons (red herrings)
  // prose-ness: share of letters+spaces; code/minified/symbol soup is rare-by-construction, demote it (--code keeps it)
  const quality = (t: string) => { const w = toks(t); if (w.length < 12) return 0.2; const prose = (t.match(/[A-Za-z ]/g)?.length ?? 0) / t.length;
    const sym = (t.match(/[{}();=<>\[\]\\]/g)?.length ?? 0) / t.length; return Math.min(1, new Set(w).size / 25) * (a.code ? 1 : Math.max(0.05, prose - 3 * sym)); };
  const ranked = uniq.map((c, i) => ({ i, r: rarity[i] * quality(c.text) })).sort((x, y) => y.r - x.r);
  const picked: typeof ranked = [];
  for (const c of ranked) { if (picked.length >= Number(a.k)) break; if (picked.some(p => cos(V[p.i], V[c.i]) > 0.5)) continue; picked.push(c); }
  out = picked.map(p => ({ rarity: +p.r.toFixed(4), ...short(uniq[p.i]) }));
} else { console.error(`unknown mode ${mode} (ask|rare)`); process.exit(2); }
if (a.json) console.log(JSON.stringify({ mode, query, seed: a.seed, chunks: uniq.length, results: out }, null, 2));
else { console.log(`${mode}${query ? ` "${query}"` : ""} seed=${a.seed} chunks=${uniq.length}`); out.forEach((r, i) => console.log(`${String(i + 1).padStart(2)}. [${r.when}] ${r.file}\n    ${r.text}`)); }
