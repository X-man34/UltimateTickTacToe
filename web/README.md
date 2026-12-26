# Ultimate Tic Tac Toe on the web

The game in the browser, with the Rust engine (`../engine`) compiled to WebAssembly and running on the player's own
machine. On a cross-origin isolated page (the headers in `public/_headers`) the engine searches one shared tree with as
many Web Workers as the player allows, up to every core; elsewhere it falls back to a single thread.

```
npm install
npm run engine      # builds the wasm engine into src/engine/pkg (Rust stable + nightly, wasm-bindgen-cli; see ../engine/uttt-wasm/build.sh)
npm run dev         # http://localhost:5173, isolated like the real site
npm run build       # dist/, ready for Netlify
npm run e2e         # after a build: plays a move in headless Chrome, threaded and single-threaded
npm test            # unit tests (vitest): the online game protocol, join codes, encryption
npm run relays      # checks that the public relays in src/online/relays.json can carry online games (needs internet)
npm run test:all    # everything: engine tests (cargo test), engine build, type check, unit tests, site build, e2e
```

- `src/engine/engine.worker.ts`: the engine's worker (loads the threaded or single-threaded build, keeps the time, reports statistics)
- `src/engine/client.ts`: the page's side of it; `src/engine/rules.ts`: the rules, from the same Rust code
- `src/App.svelte`, `src/lib/Board.svelte`: the UI
- `public/networks/networks.json`: the opponents with a policy network; the `.uttn` files are copied from `../data/models` at build time
- `src/online/`: games between two devices (the "Online friend" card). No server of ours: the two browsers exchange
  signed, encrypted messages through public Nostr relays (`relays.json`; `?relays=ws://...` in the address overrides it,
  which the e2e test uses with its own relay, `tests/relay.mjs`). `code.ts` join codes and links, `secure.ts` room tag and
  encryption, `transport.ts` the relays, `room.ts` the protocol (seating, moves, resync, take-backs, rematches, chat; unit
  tested in `room.test.ts` with the real rules), `session.svelte.ts` the page's side (saving, so a reload continues).
- Deployment: `.github/workflows/web.yml` (build, test, `netlify deploy`)
