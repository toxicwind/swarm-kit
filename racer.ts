#!/usr/bin/env bun
// poc-model-racer.ts — lane B feature POC: multi-provider structured-output racer with a learning bandit.
// IDEA: one JSON schema in, one *validated* JSON object out, from whichever external model answers first
// and correctly. Each provider gets its own structured-output dialect + a fallback ladder:
//   nvidia  : top-level guided_json  -> response_format json_schema -> prompt+extract   (nvext.guided_json 400s; top-level works)
//   openrouter: response_format json_schema strict (+provider.data_collection=deny) -> json_object -> prompt+extract
//   gemini  : generationConfig.responseJsonSchema -> responseSchema -> prompt+extract  (rotates GEMINI_EAP_KEY_1..6 on 429)
//   custom  : any OpenAI-compatible base (e.g. muse / starfleet gateway) via --custom name=URL|KRYPTOS_LABEL|model
// A persisted epsilon-greedy bandit (EWMA latency x validity) reorders/hedges providers run-to-run; --seed makes it reproducible.
// Keys: kryptos at runtime (local binary if present, else `ssh $KRYPTOS_SSH kryptos get`). Keys never printed or written.
// RUN: bun -i poc-model-racer.ts --seed 3 --mode hedge --task "..." [--schema file.json] [--providers nvidia,openrouter,gemini]
import Ajv from "ajv";               // auto-installed by `bun -i`
import seedrandom from "seedrandom"; // auto-installed by `bun -i`
import { parseArgs } from "node:util";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, dirname } from "node:path";

const { values: a } = parseArgs({ options: {
  seed: { type: "string", default: String(Date.now() % 1e6) },
  task: { type: "string", default: "Extract the city, country and a 1-5 'confidence' integer from: 'Meet me by the Marina Bay Sands next week.'" },
  schema: { type: "string", default: "" },
  providers: { type: "string", default: "nvidia,openrouter,gemini" },
  mode: { type: "string", default: "hedge" },              // race | hedge | consensus
  "hedge-ms": { type: "string", default: "900" },
  "attempt-timeout": { type: "string", default: "20000" },
  timeout: { type: "string", default: "45000" },
  epsilon: { type: "string", default: "0.2" },
  temperature: { type: "string", default: "0.2" },
  "max-tokens": { type: "string", default: "512" },
  "nvidia-model": { type: "string", default: "" },          // empty => discover via /v1/models + prefer regex
  "openrouter-model": { type: "string", default: "" },
  "gemini-model": { type: "string", default: "" },
  prefer: { type: "string", default: "nemotron.*(nano|super)|llama-3\\.3-70b|qwen3|gpt-oss|mistral-small|flash|gemma-3-27b" },
  avoid: { type: "string", default: "ultra|550b|405b|vl-|reason.*large" },
  fanout: { type: "string", default: "3" },                  // models raced inside one provider (nvidia)
  custom: { type: "string", multiple: true, default: [] },  // name=https://base/v1|KRYPTOS_LABEL|model
  state: { type: "string", default: join(homedir(), ".cache", "pens-racer", "bandit.json") },
  json: { type: "boolean", default: false },
  "kryptos-ssh": { type: "string", default: process.env.KRYPTOS_SSH ?? "toxic@pens.tailc9ac71.ts.net" },
}});
if (!Bun.version.startsWith("1.4")) console.error(`[warn] targeted Bun 1.4.4 canary; running ${Bun.version}`);
const rng = seedrandom(a.seed);
const T = Number(a.timeout);

// ---------- schema ----------
const defaultSchema = { type: "object", additionalProperties: false, required: ["city", "country", "confidence"],
  properties: { city: { type: "string" }, country: { type: "string" }, confidence: { type: "integer", minimum: 1, maximum: 5 } } };
const schema = a.schema ? JSON.parse(readFileSync(a.schema, "utf8")) : defaultSchema;
const ajv = new Ajv({ allErrors: true, strict: false }); const validate = ajv.compile(schema);

// ---------- kryptos (runtime, in-memory) ----------
const keyCache = new Map<string, string | null>();
async function kget(label: string): Promise<string | null> {
  if (keyCache.has(label)) return keyCache.get(label)!;
  const local = Bun.which("kryptos");
  const cmd = local ? [local, "--json", "get", label, "--no-fuzzy"] : ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", a["kryptos-ssh"]!, `kryptos --json get ${label} --no-fuzzy`];
  const p = Bun.spawn(cmd, { stdout: "pipe", stderr: "pipe" });
  const out = await new Response(p.stdout).text(); const code = await p.exited;
  let v: string | null = null; if (code === 0) { try { v = (JSON.parse(out).secret ?? "").trim() || null; } catch {} }
  keyCache.set(label, v); return v;
}

// all items sharing a label (pens has 3x OPENROUTER_API_KEY) -> every value, in keyring order
async function kgetAll(label: string): Promise<string[]> {
  const local = Bun.which("kryptos");
  const sh = `kryptos --json search ${label} | jq -c '.items[] | select(.label=="${label}") | .attributes' | while read -r at; do args=$(echo "$at" | jq -r 'to_entries[] | "--attr \\(.key)=\\(.value)"' | tr '\\n' ' '); kryptos --json get ${label} --no-fuzzy $args | jq -r .secret; done`;
  const cmd = local ? ["bash", "-c", sh] : ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", a["kryptos-ssh"]!, sh];
  const p = Bun.spawn(cmd, { stdout: "pipe", stderr: "ignore" }); const out = await new Response(p.stdout).text(); await p.exited;
  return [...new Set(out.split("\n").map(s => s.trim()).filter(s => s.length > 8 && s !== "null"))];
}
// ---------- helpers ----------
type Attempt = { provider: string; model: string; strategy: string; ms: number; ok: boolean; status?: number; err?: string; out?: any };
const extractJson = (s: string) => { if (!s) return null; const t = s.replace(/<think>[\s\S]*?<\/think>/g, "");
  const m = t.match(/```(?:json)?\s*([\s\S]*?)```/) ?? t.match(/(\{[\s\S]*\})/); try { return JSON.parse((m?.[1] ?? t).trim()); } catch { return null; } };
const sys = `Return ONLY a JSON object that validates against this JSON Schema, no prose:\n${JSON.stringify(schema)}`;
async function post(url: string, headers: Record<string, string>, body: any, signal: AbortSignal) {
  const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json", ...headers }, body: JSON.stringify(body), signal });
  const txt = await r.text(); let j: any = null; try { j = JSON.parse(txt); } catch {} return { status: r.status, j, txt };
}
async function getJ(url: string, headers: Record<string, string>) { try { const r = await fetch(url, { headers, signal: AbortSignal.timeout(15000) }); return r.ok ? await r.json() : null; } catch { return null; } }
const pickN = (ids: string[], explicit: string, n: number, dead: Set<string> = new Set()) => { if (explicit) return explicit.split(",");
  const pre = new RegExp(a.prefer!, "i"), av = new RegExp(a.avoid!, "i"); const live = ids.filter(i => !dead.has(i) && !av.test(i));
  const good = live.filter(i => pre.test(i)); const pool = (good.length ? good : live.length ? live : ids).map(x => [rng(), x] as const).sort((x, y) => x[0] - y[0]).map(x => x[1]);
  return pool.slice(0, n); };
const pick = (ids: string[], explicit: string) => pickN(ids, explicit, 1)[0];

// ---------- providers ----------
type Provider = { name: string; run: (signal: AbortSignal, log: Attempt[]) => Promise<any | null> };
async function openaiCompat(name: string, base: string, key: string, model: string, ladder: [string, (b: any) => void][], extra: any, signal: AbortSignal, log: Attempt[]) {
  for (const [strategy, mut] of ladder) {
    if (signal.aborted) return null;
    const body: any = { model, temperature: Number(a.temperature), max_tokens: Number(a["max-tokens"]), ...extra,
      messages: [{ role: "system", content: sys }, { role: "user", content: a.task }] };
    mut(body); const t0 = performance.now();
    try {
      const r = await post(`${base}/chat/completions`, { authorization: `Bearer ${key}` }, body, AbortSignal.any([signal, AbortSignal.timeout(Number(a["attempt-timeout"]))]));
      const content = r.j?.choices?.[0]?.message?.content ?? (r.j?.choices?.[0]?.message?.parsed ? JSON.stringify(r.j.choices[0].message.parsed) : "");
      const out = extractJson(content); const ok = r.status === 200 && out !== null && validate(out);
      log.push({ provider: name, model, strategy, ms: Math.round(performance.now() - t0), ok, status: r.status,
        err: ok ? undefined : (r.status !== 200 ? (r.j?.error?.message ?? r.txt).slice(0, 140) : `invalid: ${ajv.errorsText(validate.errors).slice(0, 120)}`), out: ok ? out : undefined });
      if (ok) return { provider: name, model, strategy, out };
      if (r.status === 401 || r.status === 403) return null;           // bad key: don't burn the ladder
      if (r.status === 429) await Bun.sleep(300 + rng() * 700);
    } catch (e: any) { log.push({ provider: name, model, strategy, ms: Math.round(performance.now() - t0), ok: false, err: e.name === "AbortError" ? "aborted" : e.name === "TimeoutError" ? "attempt-timeout" : String(e.message).slice(0, 120) }); if (signal.aborted) return null; if (e.name === "TimeoutError") return null; }
  }
  return null;
}
const promptOnly: [string, (b: any) => void] = ["prompt+extract", () => {}];
const providers: Record<string, () => Promise<Provider | null>> = {
  nvidia: async () => {
    const key = (await kget("NVIDIA_API_KEY")) ?? (await kget("NVIDIA_NIM_API_KEY")); if (!key) return null;
    const base = "https://integrate.api.nvidia.com/v1";
    const ids: string[] = ((await getJ(`${base}/models`, { authorization: `Bearer ${key}` }))?.data ?? []).map((m: any) => m.id).filter((i: string) => !/embed|rerank|guard|vision|vlm|clip|parse|safety|reward|retriev/i.test(i));
    const dead = new Set(Object.entries(state.__dead ?? {}).filter(([, t]) => Date.now() - (t as number) < 864e5).map(([m]) => m.replace(/^nvidia:/, "")));
    const models = pickN(ids.length ? ids : ["meta/llama-3.3-70b-instruct"], a["nvidia-model"]!, Number(a.fanout), dead);
    const ladder: [string, (b: any) => void][] = [["guided_json(top-level)", b => { b.guided_json = schema; }],
      ["response_format.json_schema", b => { b.response_format = { type: "json_schema", json_schema: { name: "out", schema } }; }], promptOnly];
    return { name: "nvidia", run: async (s, log) => {
      const inner = new AbortController(); const sig = AbortSignal.any([s, inner.signal]);
      const res = await Promise.any(models.map(m => openaiCompat("nvidia", base, key, m, ladder, {}, sig, log).then(r => { if (!r) { if (log.some(l => l.model === m && l.status === 404)) (state.__dead ??= {})[`nvidia:${m}`] = Date.now(); throw 0; } return r; }))).catch(() => null);
      inner.abort(); return res; } };
  },
  openrouter: async () => {
    const base = "https://openrouter.ai/api/v1"; let key: string | null = null;
    for (const k of await kgetAll("OPENROUTER_API_KEY")) { try { const r = await fetch(`${base}/key`, { headers: { authorization: `Bearer ${k}` }, signal: AbortSignal.timeout(8000) }); if (r.ok) { key = k; break; } } catch {} }
    if (!key) throw new Error("all OPENROUTER_API_KEY items rejected by /key (dead keys)");
    const all: any[] = (await getJ(`${base}/models?supported_parameters=structured_outputs`, {}))?.data ?? [];
    const free = all.filter(m => /:free$/.test(m.id)).map(m => m.id);
    const model = pick(free.length ? free : ["openrouter/auto"], a["openrouter-model"]!);
    return { name: "openrouter", run: (s, log) => openaiCompat("openrouter", base, key, model, [
      ["response_format.json_schema(strict)", b => { b.response_format = { type: "json_schema", json_schema: { name: "out", strict: true, schema } }; }],
      ["response_format.json_object", b => { b.response_format = { type: "json_object" }; }], promptOnly],
      { provider: { data_collection: "deny", require_parameters: false } }, s, log) };
  },
  gemini: async () => {
    const labels = ["GEMINI_EAP_KEY_1", "GEMINI_EAP_KEY_2", "GEMINI_EAP_KEY_3", "GEMINI_EAP_KEY_4", "GEMINI_EAP_KEY_5", "GEMINI_EAP_KEY_6", "MOONBOX_GOOGLE_API_KEY"]
      .map(l => [rng(), l] as const).sort((x, y) => x[0] - y[0]).map(x => x[1]);
    let key: string | null = null, ids: string[] = [];
    for (const l of labels) { const k = await kget(l); if (!k) continue;
      const j = await getJ(`https://generativelanguage.googleapis.com/v1beta/models?pageSize=200`, { "x-goog-api-key": k });
      if (j?.models) { key = k; ids = j.models.filter((m: any) => m.supportedGenerationMethods?.includes("generateContent")).map((m: any) => m.name.replace(/^models\//, "")).filter((i: string) => /gemini|gemma/i.test(i) && !/tts|image|embed|live|audio|robotics|computer/i.test(i)); break; } }
    if (!key) throw new Error("no GEMINI_EAP_KEY_*/MOONBOX_GOOGLE_API_KEY accepted by generativelanguage /models (401/400)");
    const model = pick(ids, a["gemini-model"]!);
    const ladder: [string, (g: any) => void][] = [["responseJsonSchema", g => { g.responseMimeType = "application/json"; g.responseJsonSchema = schema; }],
      ["responseMimeType=json", g => { g.responseMimeType = "application/json"; }], ["prompt+extract", () => {}]];
    return { name: "gemini", run: async (signal, log) => {
      for (const [strategy, mut] of ladder) { if (signal.aborted) return null;
        const gc: any = { temperature: Number(a.temperature), maxOutputTokens: Number(a["max-tokens"]) * 4 }; mut(gc); const t0 = performance.now();
        try { const r = await post(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, { "x-goog-api-key": key! },
            { systemInstruction: { parts: [{ text: sys }] }, contents: [{ role: "user", parts: [{ text: a.task }] }], generationConfig: gc }, AbortSignal.any([signal, AbortSignal.timeout(Number(a["attempt-timeout"]))]));
          const txt = (r.j?.candidates?.[0]?.content?.parts ?? []).filter((p: any) => !p.thought).map((p: any) => p.text ?? "").join("");
          const out = extractJson(txt); const ok = r.status === 200 && out !== null && validate(out);
          log.push({ provider: "gemini", model, strategy, ms: Math.round(performance.now() - t0), ok, status: r.status, err: ok ? undefined : (r.status !== 200 ? (r.j?.error?.message ?? r.txt).slice(0, 140) : `invalid: ${ajv.errorsText(validate.errors).slice(0, 120)}`), out: ok ? out : undefined });
          if (ok) return { provider: "gemini", model, strategy, out }; if (r.status === 401 || r.status === 403) return null;
        } catch (e: any) { log.push({ provider: "gemini", model, strategy, ms: Math.round(performance.now() - t0), ok: false, err: e.name === "AbortError" ? "aborted" : e.name === "TimeoutError" ? "attempt-timeout" : String(e.message).slice(0, 120) }); if (signal.aborted) return null; }
      } return null; } };
  },
};
for (const c of a.custom ?? []) { const [name, rest] = c.split("="); const [base, label, model] = (rest ?? "").split("|");
  if (name && base && label && model) providers[name] = async () => { const key = await kget(label); return key ? { name, run: (s, log) => openaiCompat(name, base.replace(/\/$/, ""), key, model,
    [["response_format.json_schema", b => { b.response_format = { type: "json_schema", json_schema: { name: "out", schema } }; }], promptOnly], {}, s, log) } : null; }; }

// ---------- bandit state ----------
type Arm = { n: number; wins: number; ewmaMs: number };
let state: Record<string, any> = {}; try { state = JSON.parse(readFileSync(a.state!, "utf8")); } catch {}
const score = (n: string) => { const s = state[n] as Arm | undefined; if (!s || s.n === 0) return 1e9 + rng(); return (s.wins / s.n) * 10000 / Math.max(200, s.ewmaMs); };
let order = a.providers!.split(",").map(s => s.trim()).filter(n => providers[n]);
order = rng() < Number(a.epsilon) ? order.map(n => [rng(), n] as const).sort((x, y) => x[0] - y[0]).map(x => x[1]) : order.sort((x, y) => score(y) - score(x));

// ---------- run ----------
const t0 = performance.now(); const log: Attempt[] = []; const ctrl = new AbortController(); const timer = setTimeout(() => ctrl.abort(), T);
const inited = (await Promise.all(order.map(async n => { try { return await providers[n](); } catch (e: any) { log.push({ provider: n, model: "-", strategy: "init", ms: 0, ok: false, err: String(e.message).slice(0, 100) }); return null; } }))).filter(Boolean) as Provider[];
for (const n of order) if (!inited.find(p => p.name === n) && !log.find(l => l.provider === n)) log.push({ provider: n, model: "-", strategy: "init", ms: 0, ok: false, err: "no usable key/model (kryptos or /models failed)" });
let winner: any = null; const results: any[] = [];
if (a.mode === "consensus") {
  const rs = await Promise.all(inited.map(p => p.run(ctrl.signal, log))); results.push(...rs.filter(Boolean));
  const votes = new Map<string, number>(); for (const r of results) { const k = JSON.stringify(r.out, Object.keys(r.out).sort()); votes.set(k, (votes.get(k) ?? 0) + 1); }
  const best = [...votes.entries()].sort((x, y) => y[1] - x[1])[0]; winner = best ? { ...results.find(r => JSON.stringify(r.out, Object.keys(r.out).sort()) === best[0]), votes: best[1], of: results.length } : null;
} else {
  const hedge = a.mode === "race" ? 0 : Number(a["hedge-ms"]);
  winner = await new Promise(res => { let pending = inited.length; if (!pending) res(null);
    inited.forEach((p, i) => setTimeout(() => { if (ctrl.signal.aborted) { if (--pending === 0) res(null); return; }
      p.run(ctrl.signal, log).then(r => { if (r && !winner) { res(r); ctrl.abort(); } if (--pending === 0) res(null); }).catch(() => { if (--pending === 0) res(null); }); }, i * hedge * (0.75 + rng() * 0.5))); });
}
clearTimeout(timer);
// update bandit
for (const l of log) { if (l.strategy === "init" || l.err === "aborted") continue; for (const arm of [l.provider, `${l.provider}:${l.model}`]) { const s = state[arm] ??= { n: 0, wins: 0, ewmaMs: l.ms }; s.n++; if (l.ok) s.wins++; s.ewmaMs = 0.7 * s.ewmaMs + 0.3 * l.ms; } }
try { mkdirSync(dirname(a.state!), { recursive: true }); writeFileSync(a.state!, JSON.stringify(state, null, 2)); } catch (e: any) { console.error(`[warn] bandit state not saved: ${e.code}`); }
const summary = { seed: a.seed, mode: a.mode, order, totalMs: Math.round(performance.now() - t0), winner, attempts: log.map(({ out, ...r }) => r), bandit: state };
if (a.json) console.log(JSON.stringify(summary, null, 2));
else { console.log(`seed=${a.seed} mode=${a.mode} order=[${order}] total=${summary.totalMs}ms`);
  for (const l of log) console.log(`  ${l.ok ? "✔" : "✗"} ${l.provider.padEnd(10)} ${l.model.slice(0, 44).padEnd(44)} ${l.strategy.padEnd(36)} ${String(l.ms).padStart(6)}ms ${l.status ?? ""} ${l.err ?? ""}`);
  console.log(winner ? `WINNER ${winner.provider}/${winner.model} via ${winner.strategy}${winner.votes ? ` (votes ${winner.votes}/${winner.of})` : ""}: ${JSON.stringify(winner.out)}` : "NO VALID RESULT"); }
process.exit(winner ? 0 : 1);
