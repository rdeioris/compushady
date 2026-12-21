// Build the WebAssembly module into dist/: `node build.mjs` (needs the wasm32-unknown-unknown
// target and a wasm-bindgen CLI matching the crate's wasm-bindgen version). `--debug` skips
// optimizations; wasm-opt runs when it is on the PATH.
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import os from 'node:os';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const debug = process.argv.includes('--debug');
const profile = debug ? 'dev' : 'wasm-release';
// The module is published: keep the folders of the machine that built it out of its panic messages.
const flags = process.env.CARGO_ENCODED_RUSTFLAGS?.split('\x1f') ?? process.env.RUSTFLAGS?.split(/\s+/) ?? [];
flags.push(`--remap-path-prefix=${os.homedir()}=~`, `--remap-path-prefix=${root}=compushady`);
const env = { ...process.env, CARGO_ENCODED_RUSTFLAGS: flags.filter((f) => f).join('\x1f') };
const run = (cmd, args) => execFileSync(cmd, args, { cwd: root, stdio: 'inherit', env });

run('cargo', ['build', '--profile', profile, '--target', 'wasm32-unknown-unknown', '-p', 'compushady-wasm']);
// Cargo's target directory: CARGO_TARGET_DIR or `build.target-dir` move it from <root>/target.
const metadata = JSON.parse(execFileSync('cargo', ['metadata', '--format-version', '1', '--no-deps'], { cwd: root, encoding: 'utf8', maxBuffer: 64 << 20 }));
const wasm = path.join(metadata.target_directory, 'wasm32-unknown-unknown', debug ? 'debug' : profile, 'compushady_wasm.wasm');
const dist = path.join(here, 'dist');
run('wasm-bindgen', ['--target', 'web', '--out-dir', dist, '--out-name', 'compushady_wasm', ...(debug ? ['--debug', '--keep-debug'] : []), wasm]);

if (!debug && spawnSync('wasm-opt', ['--version']).status === 0) {
  const out = path.join(dist, 'compushady_wasm_bg.wasm');
  run('wasm-opt', ['-Os', '--enable-bulk-memory', '--enable-nontrapping-float-to-int', '--enable-sign-ext', '--enable-mutable-globals', out, '-o', out]);
}
console.log(`built ${dist}`);
