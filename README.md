# swarm-kit (lane B, 2026-12-01)

Three zero-config Bun 1.4.x CLIs. Keys come from kryptos at runtime (never printed or stored). Each one is seeded with `--seed`.

Extracted 2026-12-14 from the `dedicated` pen into its own private repo
(`toxicwind/swarm-kit`), boundary-only `git init` in place — paths unchanged.
Source files are `racer.ts`, `toolrank.ts`, `recall.ts` (run directly with
`bun -i <file>`); the `pens-*` names below are the installed names in
`~/.local/bin`.

| CLI | What it does |
| --- | --- |
| `pens-racer` | Races NVIDIA, OpenRouter, Gemini and custom OpenAI-compatible bases for **schema-validated JSON**. It tries each provider's structured-output form in turn (NVIDIA top-level `guided_json`, then `response_format`, then prompt+extract) and races several NVIDIA models at once. A saved epsilon-greedy bandit learns which arms answer fastest, and 404'd models are skipped for 24h. Modes: `race`, `hedge`, `consensus`. |
| `pens-toolrank` | Rebuilds thresher's tool catalog by walking its BM25 `retrieve_tools` index (read-only), then ranks tools for a task. It fuses live BM25, local BM25 and pseudo-embeddings (hashed n-grams with a seeded random projection) using RRF, then applies MMR across servers. `--safe` drops destructive tools. |
| `pens-recall` | `ask`: hybrid pseudo-embedding recall over agent transcripts (tau, rig, sigma, claude, codex, gemini, copilot, squawk). `rare`: anomaly mining with seeded SimHash-LSH lenses, which surfaces the one-off events nobody re-read. Output is redacted. |
| `pens-ports` | Pitchfork port map + conflict detector (Python 3, read-only; source file `pens-ports` in this dir — not a Bun CLI). Claims from `pitchfork.toml` daemons vs live `ss -ltnpH` listeners; exit 1 when conflicts exist. |

State and caches: `~/.cache/pens-racer/bandit.json`, `~/.cache/pens-toolrank/catalog.json`. recall writes nothing.
Rollback: `rm ~/.local/bin/pens-{racer,toolrank,recall} && git -C <this repo> revert --no-edit <commit>`
