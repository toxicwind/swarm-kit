#!/usr/bin/env bun
// poc-tool-ranker.ts — lane B feature: "which of thresher's ~700 tools should the agent call?"
// UNCONVENTIONAL BITS
//  1. Snowball catalog crawl: thresher only exposes a BM25 search (retrieve_tools), not a dump. We reconstruct the
//     whole catalog by walking its index: seeded probe words -> results -> mine new terms from descriptions -> probe
//     again until the frontier stops yielding new tool ids (budgeted, cached, resumable). Read-only calls only.
//  2. Pseudo-embeddings with zero model calls: feature-hashed word + char-3/4/5-gram vectors, signed-random-projected
//     (seeded) to D dims. Synonym-ish recall without an embedding API; deterministic per --seed, tunable --dims.
//  3. Rank fusion of three views (thresher live BM25, local BM25, pseudo-embedding cosine) via reciprocal-rank fusion,
//     then MMR so the top-k spans different servers instead of 5 near-identical CDP tools. Risk-aware: --safe drops
//     destructive tools; each result carries the call_with variant.
// RUN: bun -i poc-tool-ranker.ts --seed 5 "take a screenshot of the tv"   [--k 8] [--refresh] [--budget 60] [--safe]
import seedrandom from "seedrandom";
import { fastMatroidDppSelect } from "../../../control-plane/product/alembun/src/dpp-matroid.ts";
import { parseArgs } from "node:util";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, dirname } from "node:path";

const { values: a, positionals } = parseArgs({ allowPositionals: true, options: {
  seed: { type: "string", default: "1" }, k: { type: "string", default: "8" }, dims: { type: "string", default: "384" },
  budget: { type: "string", default: "80" }, refresh: { type: "boolean", default: false }, safe: { type: "boolean", default: false },
  url: { type: "string", default: process.env.THRESHER_URL ?? (Bun.which("pitchfork") ? "http://127.0.0.1:25127/mcp" : "https://pens.tailc9ac71.ts.net:25127/mcp") },
  cache: { type: "string", default: join(homedir(), ".cache", "pens-toolrank", "catalog.json") },
  lambda: { type: "string", default: "0.72" }, json: { type: "boolean", default: false }, "max-age-h": { type: "string", default: "24" },
}});
const query = positionals.join(" ").trim() || "read a web page and save it as markdown";
const rng = seedrandom(a.seed);

// ---------------- MCP client (streamable http, session aware) ----------------
let sid = ""; let rid = 0;
async function rpc(method: string, params: any = {}) {
  const r = await fetch(a.url!, { method: "POST", signal: AbortSignal.timeout(30000), headers: { "content-type": "application/json", accept: "application/json, text/event-stream", ...(sid ? { "mcp-session-id": sid } : {}) },
    body: JSON.stringify({ jsonrpc: "2.0", id: ++rid, method, params }) });
  if (r.status === 401 || r.status === 403) throw new Error(`thresher ${r.status}: auth required`);
  if (!r.ok) throw new Error(`thresher HTTP ${r.status}`);
  sid = r.headers.get("mcp-session-id") ?? sid; const t = await r.text();
  const line = (t.includes("data:") ? t.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trim()).filter(l => l.startsWith("{")).pop() : t) ?? "";
  if (!line.trim().startsWith("{")) throw new Error(`non-JSON reply (${t.length}b)`);
  const j = JSON.parse(line); if (j.error) throw new Error(j.error.message); return j.result;
}
async function retrieve(q: string, limit = 50): Promise<any[]> {
  const res = await rpc("tools/call", { name: "retrieve_tools", arguments: { query: q, limit } });
  try { return JSON.parse(res.content?.[0]?.text ?? "{}").tools ?? []; } catch { return []; }
}

// ---------------- catalog: cache or snowball crawl ----------------
type Tool = { id: string; server: string; name: string; desc: string; sig: string; lossy?: boolean };
let catalog: Record<string, Tool> = {};
const fresh = existsSync(a.cache!) && (Date.now() - Bun.file(a.cache!).lastModified) / 3.6e6 < Number(a["max-age-h"]);
let live = true;
try { await rpc("initialize", { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "pens-toolrank", version: "0.1" } }); }
catch (e: any) { live = false; console.error(`[warn] thresher unreachable (${e.message}); using cached catalog only`); }
if (existsSync(a.cache!)) try { catalog = JSON.parse(readFileSync(a.cache!, "utf8")).tools ?? {}; } catch {}
if (live && (a.refresh || !fresh || !Object.keys(catalog).length)) {
  const STOP = new Set("the a an and or of to for in on with by from is are be this that it as at use using via into your you can will all any get set list".split(" "));
  const seedWords = ["file", "browser", "search", "git", "docker", "screenshot", "tv", "android", "memory", "index", "code", "web", "image", "audio", "terminal", "secret", "calendar", "model", "graph", "log", "email", "video", "map", "database", "kubernetes", "test", "build", "chat", "pdf", "process"];
  const frontier = seedWords.map(w => [rng(), w] as const).sort((x, y) => x[0] - y[0]).map(x => x[1]);
  const asked = new Set<string>(); let calls = 0, dry = 0;
  while (frontier.length && calls < Number(a.budget) && dry < 12) {
    const q = frontier.shift()!; if (asked.has(q)) continue; asked.add(q); calls++;
    let got: any[] = []; try { got = await retrieve(q); } catch (e: any) { console.error(`[crawl] ${q}: ${e.message}`); await Bun.sleep(500); continue; }
    let newN = 0;
    for (const t of got) { if (!t.id || catalog[t.id]) continue; newN++;
      const [server, ...rest] = String(t.id).split(":"); catalog[t.id] = { id: t.id, server, name: rest.join(":"), desc: t.desc ?? "", sig: t.sig ?? "", lossy: t.lossy };
      // mine fresh vocabulary from the new description (the "walk")
      for (const w of `${rest.join(" ")} ${t.desc}`.toLowerCase().split(/[^a-z0-9]+/)) if (w.length > 3 && !STOP.has(w) && !asked.has(w) && rng() < 0.35) frontier.splice(Math.floor(rng() * (frontier.length + 1)), 0, w); }
    dry = newN ? 0 : dry + 1;
  }
  console.error(`[crawl] seed=${a.seed} calls=${calls} catalog=${Object.keys(catalog).length} servers=${new Set(Object.values(catalog).map(t => t.server)).size}`);
  try { mkdirSync(dirname(a.cache!), { recursive: true }); writeFileSync(a.cache!, JSON.stringify({ at: new Date().toISOString(), tools: catalog })); } catch (e: any) { console.error(`[warn] cache not written: ${e.code}`); }
}
const tools = Object.values(catalog);
if (!tools.length) { console.error("no catalog (thresher down and no cache)"); process.exit(2); }

// ---------------- pseudo-embedding ----------------
const D = Number(a.dims);
function fnv(s: string) { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } return h >>> 0; }
const salt = fnv(`seed:${a.seed}`);
const toks = (s: string) => s.toLowerCase().replace(/([a-z])([A-Z])/g, "$1 $2").split(/[^a-z0-9]+/).filter(Boolean);
function embed(text: string) {
  const v = new Float32Array(D); const ws = toks(text);
  const feats: [string, number][] = ws.map(w => [`w:${w}`, 1.0]);
  for (const w of ws) { const p = `^${w}$`; for (const n of [3, 4, 5]) for (let i = 0; i + n <= p.length; i++) feats.push([`c${n}:${p.slice(i, i + n)}`, 0.35]); }
  for (let i = 0; i + 1 < ws.length; i++) feats.push([`b:${ws[i]}_${ws[i + 1]}`, 0.6]);
  for (const [f, w] of feats) { const h = fnv(f) ^ salt; for (let r = 0; r < 2; r++) { const hh = Math.imul(h ^ (r * 0x9e3779b9), 0x85ebca6b) >>> 0; v[hh % D] += (hh & 0x80000000 ? -1 : 1) * w; } }
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; for (let i = 0; i < D; i++) v[i] /= n; return v;
}
const cos = (x: Float32Array, y: Float32Array) => { let s = 0; for (let i = 0; i < D; i++) s += x[i] * y[i]; return s; };
const docText = (t: Tool) => `${t.name.replace(/[_-]/g, " ")} ${t.name} ${t.desc} ${t.server.replace(/[_-]/g, " ")} ${t.sig}`;
const vecs = new Map(tools.map(t => [t.id, embed(docText(t))]));

// ---------------- local BM25 ----------------
const docs = tools.map(t => toks(docText(t))); const avg = docs.reduce((s, d) => s + d.length, 0) / docs.length;
const df = new Map<string, number>(); for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1);
function bm25(q: string[]) { return tools.map((t, i) => { let s = 0; const d = docs[i]; for (const w of q) { const f = d.filter(x => x === w).length; if (!f) continue;
  const idf = Math.log(1 + (tools.length - (df.get(w) ?? 0) + 0.5) / ((df.get(w) ?? 0) + 0.5)); s += idf * (f * 2.2) / (f + 1.2 * (1 - 0.75 + 0.75 * d.length / avg)); } return [t.id, s] as const; }); }

// ---------------- fuse + MMR ----------------
const qv = embed(query);
const rank = (pairs: (readonly [string, number])[]) => new Map([...pairs].filter(p => p[1] > 0).sort((x, y) => y[1] - x[1]).map((p, i) => [p[0], i + 1]));
const rEmb = rank(tools.map(t => [t.id, cos(qv, vecs.get(t.id)!)] as const));
const rBm = rank(bm25(toks(query)));
let rLive = new Map<string, number>();
if (live) try { const got = await retrieve(query, 30); rLive = new Map(got.map((t: any, i: number) => [t.id, i + 1])); for (const t of got) if (!catalog[t.id]) { const [server, ...rest] = t.id.split(":"); catalog[t.id] = { id: t.id, server, name: rest.join(":"), desc: t.desc, sig: t.sig }; } } catch {}
const K = 60; const fused = new Map<string, number>();
for (const [m, w] of [[rEmb, 1.0], [rBm, 0.9], [rLive, 1.1]] as const) for (const [id, r] of m) fused.set(id, (fused.get(id) ?? 0) + w / (K + r));
const DESTRUCT = /delete|remove|drop|kill|destroy|wipe|purge|reset|force|truncate|format|uninstall|revoke/i;
const WRITE = /create|update|write|send|post|set|add|edit|move|rename|install|push|commit|upload|exec|run|click|type|press|navigate|play|seek|launch|store|remember|save|record|report|file_|publish|notify|message|reply|broadcast|emit|open|start|stop|pause|toggle|volume|power/i;
const callWith = (t: Tool) => DESTRUCT.test(t.name) ? "call_tool_destructive" : WRITE.test(t.name) ? "call_tool_write" : "call_tool_read";
let cand = [...fused.entries()].sort((x, y) => y[1] - x[1]).slice(0, 80).map(([id]) => catalog[id]).filter(Boolean) as Tool[];
if (a.safe) cand = cand.filter(t => callWith(t) !== "call_tool_destructive");
const lam = Number(a.lambda); const picked: Tool[] = []; const maxF = Math.max(...cand.map(t => fused.get(t.id) ?? 0), 1e-9);
if (a.dpp && cand.length) {
  const res = fastMatroidDppSelect(
    cand.map(t => ({ id: t.id, canonicalId: t.id, basin: t.server, vec: Array.from(vecs.get(t.id) ?? embed(docText(t))), payload: t })),
    { k: Number(a.k), dim: D, basinCap: Number(a["basin-cap"] ?? 3), eps: 0.25, noveltyWeight: 0.35, noveltyDecay: 0.85, noiseAmp: 1e-4, rng },
  );
  for (const s of res.selected) if (s.payload) picked.push(s.payload);
} else while (picked.length < Number(a.k) && cand.length) {
  let best = -1e9, bi = 0;
  cand.forEach((t, i) => { const rel = (fused.get(t.id) ?? 0) / maxF; const red = picked.length ? Math.max(...picked.map(p => cos(vecs.get(p.id) ?? embed(docText(p)), vecs.get(t.id) ?? embed(docText(t))) + (p.server === t.server ? 0.15 : 0))) : 0;
    const s = lam * rel - (1 - lam) * red + rng() * 1e-6; if (s > best) { best = s; bi = i; } });
  picked.push(cand.splice(bi, 1)[0]);
}
const out = picked.map((t, i) => ({ rank: i + 1, id: t.id, call_with: callWith(t), fused: +(fused.get(t.id) ?? 0).toFixed(5),
  views: { live: rLive.get(t.id) ?? null, bm25: rBm.get(t.id) ?? null, emb: rEmb.get(t.id) ?? null }, sig: t.sig, desc: (t.desc ?? "").slice(0, 110) }));
if (a.json) console.log(JSON.stringify({ query, seed: a.seed, catalog: tools.length, live, results: out }, null, 2));
else { console.log(`query="${query}" seed=${a.seed} catalog=${Object.keys(catalog).length} live=${live}`);
  for (const r of out) console.log(`${String(r.rank).padStart(2)}. ${r.id.padEnd(44)} ${r.call_with.padEnd(22)} live#${r.views.live ?? "-"} bm25#${r.views.bm25 ?? "-"} emb#${r.views.emb ?? "-"}  ${r.desc}`); }
