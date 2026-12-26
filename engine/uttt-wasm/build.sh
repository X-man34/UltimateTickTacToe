#!/usr/bin/env bash
# Builds the engine for the browser into web/src/engine/pkg/:
#   single/   one thread, stable Rust, works on any page
#   threads/  shared-memory threads (rayon on Web Workers), nightly Rust; needs a cross-origin isolated page
# Needs: rustup with stable and nightly (+ rust-src), the wasm32-unknown-unknown target, and wasm-bindgen-cli of the same
# version as the wasm-bindgen crate in Cargo.lock (cargo install wasm-bindgen-cli --version <that version>).
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:/opt/rust/cargo/bin:$PATH"
OUT=../web/src/engine/pkg
WANT=$(grep -A1 '^name = "wasm-bindgen"$' Cargo.lock | sed -n 's/^version = "\(.*\)"/\1/p')
HAVE=$(wasm-bindgen --version 2>/dev/null | awk '{print $2}')
if [ "$WANT" != "$HAVE" ]; then
  echo "wasm-bindgen-cli $WANT is needed (found '${HAVE:-none}'): cargo install wasm-bindgen-cli --version $WANT" >&2
  exit 1
fi

echo "--- single-threaded build"
cargo build --release --target wasm32-unknown-unknown -p uttt-wasm
wasm-bindgen --target web --out-dir "$OUT/single" target/wasm32-unknown-unknown/release/uttt_wasm.wasm

echo "--- threaded build"
# atomics + shared memory; the standard library is rebuilt with them. Up to 1 GB of memory.
CARGO_TARGET_DIR=target/threads \
RUSTFLAGS='-C target-feature=+atomics,+bulk-memory,+mutable-globals -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=1073741824 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base' \
  rustup run nightly cargo build --release --target wasm32-unknown-unknown -Z build-std=panic_abort,std --features threads -p uttt-wasm
wasm-bindgen --target web --out-dir "$OUT/threads" target/threads/wasm32-unknown-unknown/release/uttt_wasm.wasm

# a package.json per build: wasm-bindgen-rayon's worker helper imports its package by directory ('../../..'), as
# wasm-pack output would allow
for variant in single threads; do
  printf '{"name":"uttt-wasm-%s","type":"module","main":"uttt_wasm.js","module":"uttt_wasm.js","types":"uttt_wasm.d.ts"}\n' "$variant" > "$OUT/$variant/package.json"
done

ls -la "$OUT"/*/uttt_wasm_bg.wasm
