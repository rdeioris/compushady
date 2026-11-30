// Write formats.js and formats.d.ts from python/compushady/formats.py: `node gen-formats.mjs`.
import { execFileSync, spawnSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = path.resolve(here, '..', 'python', 'compushady', 'formats.py');
const python = process.env.PYTHON || (spawnSync('python', ['--version']).status === 0 ? 'python' : 'python3');
const dump = `
import json, runpy, sys
g = runpy.run_path(sys.argv[1])
names = [(k, v) for k, v in g.items() if k.isupper() and isinstance(v, int)]
print(json.dumps({"names": names, "pixel": g["_pixel_size"], "blocks": g["_blocks"]}))
`;
const { names, pixel, blocks } = JSON.parse(execFileSync(python, ['-I', '-c', dump, source], { encoding: 'utf8' }));
const nameOf = Object.fromEntries(names.map(([k, v]) => [v, k]));
const header = '// Pixel formats (DXGI values, as in compushady.formats; compushady-only values for formats\n'
  + '// DXGI lacks). Generated from python/compushady/formats.py by gen-formats.mjs: do not edit.\n';

let js = header + '\n';
for (const [k, v] of names) js += `export const ${k} = ${v};\n`;
js += '\nconst PIXEL_SIZE = {\n';
for (const [v, size] of Object.entries(pixel)) js += `  [${nameOf[v]}]: ${size},\n`;
js += '};\n\n// [bytes per block, block width, block height]\nconst BLOCKS = {\n';
for (const [v, [size, w, h]] of Object.entries(blocks)) js += `  [${nameOf[v]}]: [${size}, ${w}, ${h}],\n`;
js += `};

/** Bytes per pixel of \`format\` (not for block-compressed or planar formats). */
export function getPixelSize(format) {
  const size = PIXEL_SIZE[format];
  if (size === undefined) throw new Error(\`unknown pixel format \${format}\`);
  return size;
}

/** Bytes per block of \`format\` (per pixel for uncompressed formats). */
export function getBlockSize(format) {
  return BLOCKS[format] ? BLOCKS[format][0] : getPixelSize(format);
}

/** [width, height] of a block of \`format\` in texels ([1, 1] for uncompressed formats). */
export function getBlockExtent(format) {
  return BLOCKS[format] ? [BLOCKS[format][1], BLOCKS[format][2]] : [1, 1];
}
`;

let dts = header + '\n';
for (const [k, v] of names) dts += `export declare const ${k}: ${v};\n`;
dts += `
/** Bytes per pixel of \`format\` (not for block-compressed or planar formats). */
export declare function getPixelSize(format: number): number;
/** Bytes per block of \`format\` (per pixel for uncompressed formats). */
export declare function getBlockSize(format: number): number;
/** [width, height] of a block of \`format\` in texels. */
export declare function getBlockExtent(format: number): [number, number];
`;

writeFileSync(path.join(here, 'formats.js'), js);
writeFileSync(path.join(here, 'formats.d.ts'), dts);
console.log(`wrote ${names.length} formats`);
