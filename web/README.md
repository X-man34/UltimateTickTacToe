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
```

- `src/engine/engine.worker.ts`: the engine's worker (loads the threaded or single-threaded build, keeps the time, reports statistics)
- `src/engine/client.ts`: the page's side of it; `src/engine/rules.ts`: the rules, from the same Rust code
- `src/App.svelte`, `src/lib/Board.svelte`: the UI
- `public/networks/networks.json`: the opponents with a policy network; the `.uttn` files are copied from `../data/models` at build time
- Deployment: `.github/workflows/web.yml` (build, test, `netlify deploy`)
