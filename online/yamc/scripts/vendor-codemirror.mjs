// Rebuild ../vendor/codemirror.js, which both pages use, from the versions
// pinned in package-lock.json.
//
// The bundle is committed, so `node build.mjs` and the Pages
// workflow need no npm install to produce the page. It starts with the licenses
// of the packages in it, read from the packages. Run this after bumping a
// CodeMirror package:
//
//   npm ci && node scripts/vendor-codemirror.mjs

import { readFile, readdir, writeFile } from "node:fs/promises";
import { build } from "esbuild";

const PAGE = new URL("../", import.meta.url);
const BUNDLE = new URL("../../vendor/codemirror.js", import.meta.url);

const result = await build({
  absWorkingDir: PAGE.pathname,
  entryPoints: ["scripts/codemirror-entry.js"],
  bundle: true,
  format: "esm",
  minify: true,
  legalComments: "eof",
  outfile: BUNDLE.pathname,
  metafile: true,
  write: false,
});

/// The licenses of the packages in the bundle, which have to go with it, as one
/// comment. A license that several packages share is written once, under the
/// copyright line of each.
async function notice(inputs) {
  const packages = new Set(
    inputs.map((file) => file.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)\//)?.[1]).filter(Boolean),
  );
  const licenses = new Map(); // text -> copyright line -> packages
  for (const name of [...packages].sort()) {
    const folder = new URL(`node_modules/${name}/`, PAGE);
    const file = (await readdir(folder)).find((f) => /^licen[cs]e/i.test(f));
    if (!file) throw new Error(`${name} has no license file: add its license to the notice by hand`);
    const lines = (await readFile(new URL(file, folder), "utf8")).trim().split(/\r?\n/);
    const holders = lines.filter((line) => /^copyright/i.test(line)).join("\n");
    // Some of the files have a title above the same text.
    const text = lines.filter((line) => !/^(copyright|mit license$)/i.test(line)).join("\n").trim();
    if (!licenses.has(text)) licenses.set(text, new Map());
    const byHolder = licenses.get(text);
    byHolder.set(holders, [...(byHolder.get(holders) ?? []), name]);
  }
  const parts = [...licenses].map(([text, byHolder]) =>
    [...[...byHolder].map(([holders, names]) => `${names.join(", ")}:\n${holders}`), text].join("\n\n"),
  );
  const body = ["CodeMirror, bundled and minified by yamc/scripts/vendor-codemirror.mjs.", ...parts].join("\n\n");
  if (body.includes("*/")) throw new Error("a license would end the comment it is in");
  return `/*!\n${body}\n*/\n`;
}

const text = (await notice(Object.keys(result.metafile.inputs))) + result.outputFiles[0].text;
await writeFile(BUNDLE, text);
console.log(`../vendor/codemirror.js  ${(Buffer.byteLength(text) / 1024).toFixed(0)} kB`);
