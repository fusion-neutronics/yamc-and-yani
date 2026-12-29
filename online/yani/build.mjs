// Produce dist/index.html: one file, no runtime dependencies.
//
// The page in src/ is written to be servable as-is during development, with the
// wasm, its glue and plotly fetched from beside it. This substitutes them in
// as base64 so the built page needs nothing but a browser.
//
// Plotly is gzipped before base64 and inflated with DecompressionStream in the
// page: 0.98 MB raw becomes 0.36 MB gzipped, and base64 inflates by a third, so
// carrying it compressed costs 0.45 MB against 1.31 MB. The wasm is left
// uncompressed -- it is already LZ4-dense and gzip buys little, while the page
// would pay to inflate 2.5 MB before it can start.
//
//   node build.mjs [--wheel path/to/yani-...-pyemscripten_..._wasm32.whl]
//
// The solver is this repository's crates/yani-wasm, so run
// `wasm-pack build --target web --out-dir pkg` there first.
//
// The Python tab is the exception to the one file, and only it: it is loaded
// the first time the tab is opened, from files beside index.html (its module,
// its Pyodide worker, the worker's fetch helper, CodeMirror, coi-serviceworker
// and config.js, which pins Pyodide and yani and carries the examples).
// Pyodide comes from the jsDelivr CDN, at the version ci-pyodide.yml builds
// the wheels against, and yani from PyPI, at its newest release
// (../versions.mjs). `--wheel` copies a Pyodide wheel of yani into dist/ and
// installs that instead: CI checks every pull request's page with the wheel
// built from that pull request. A published page is built without it.

import { readFile, writeFile, mkdir, readdir, rm, copyFile } from "node:fs/promises";
import { basename, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { gzipSync } from "node:zlib";
import { existsSync } from "node:fs";
import { latestRelease, pyodideVersion as readPyodideVersion, wheelVersion } from "../versions.mjs";

const SRC = new URL("./src/", import.meta.url);
const VENDOR = new URL("../vendor/", import.meta.url);
const SOLVER = new URL("../../crates/yani-wasm/pkg/", import.meta.url);
const EXAMPLES = new URL("./examples/", import.meta.url);
const DIST = new URL("./dist/", import.meta.url);

// The order of the Python tab's examples menu. The first is what a new
// visitor sees.
const EXAMPLE_ORDER = ["iron_activation", "lithium_breeding"];

/// The title is the first comment line up to its colon: "# Iron activation: ..."
function exampleTitle(name, code) {
  const m = code.match(/^#\s*([^:\n]+):/);
  if (!m) throw new Error(`examples/${name}.py must open with "# Title: description"`);
  return m[1].trim();
}

/// dist/config.js and the examples it carries.
async function pythonTab(wheel) {
  const text = async (url) => (await readFile(url, "utf8")).trim();
  const pyodideVersion = await readPyodideVersion();
  const yaniCoreVersion = wheel ? wheelVersion(wheel) : await latestRelease("yani", pyodideVersion);
  const names = (await readdir(EXAMPLES)).filter((f) => f.endsWith(".py")).map((f) => f.slice(0, -3));
  const unlisted = names.filter((n) => !EXAMPLE_ORDER.includes(n));
  if (unlisted.length) throw new Error(`examples not in EXAMPLE_ORDER: ${unlisted.join(", ")}`);
  const examples = [];
  for (const name of EXAMPLE_ORDER) {
    const code = `${await text(new URL(`${name}.py`, EXAMPLES))}\n`;
    examples.push({ name, title: exampleTitle(name, code), code });
  }
  const config =
    "// Written by build.mjs. Edit src/, ../vendor/ and examples/, not this file.\n" +
    `export const PYODIDE_VERSION = ${JSON.stringify(pyodideVersion)};\n` +
    `export const YANI_CORE_VERSION = ${JSON.stringify(yaniCoreVersion)};\n` +
    "// A wheel beside the page to install instead of the PyPI release, or null.\n" +
    `export const WHEEL = ${JSON.stringify(wheel)};\n` +
    `export const EXAMPLES = ${JSON.stringify(examples, null, 2)};\n`;
  return { config, pyodideVersion, yaniCoreVersion, examples };
}

const read = (base, name) => readFile(new URL(name, base));
const b64 = (buf) => buf.toString("base64");

const mb = (n) => `${(n / 1048576).toFixed(2)} MB`;

async function main() {
  const args = process.argv.slice(2);
  const wheelArg = args.indexOf("--wheel");
  const localWheel = wheelArg >= 0 ? resolve(args[wheelArg + 1] || "") : null;
  if (localWheel && !/^yani-.+-pyemscripten_\d+_\d+_wasm32\.whl$/.test(basename(localWheel))) {
    throw new Error(`--wheel wants a Pyodide wheel of yani (yani-*-pyemscripten_*_wasm32.whl), not ${localWheel}`);
  }
  const wheel = localWheel && basename(localWheel);
  if (!existsSync(new URL("yani_wasm_bg.wasm", SOLVER))) {
    throw new Error("no solver in crates/yani-wasm/pkg: run `wasm-pack build --target web --out-dir pkg` in crates/yani-wasm first");
  }

  const [html, appJs, plotsJs, pythonJs, rangesJs, bytestoreJs, schedulesJs, spectraJs, unitsJs, tablesJs, librariesJs, workerJs, wasm, glue, plotly] = await Promise.all([
    read(SRC, "index.html").then(String),
    read(SRC, "app.js").then(String),
    read(SRC, "plots.js").then(String),
    read(SRC, "python.js").then(String),
    read(SRC, "ranges.js").then(String),
    read(SRC, "bytestore.js").then(String),
    read(SRC, "schedules.js").then(String),
    read(SRC, "spectra.js").then(String),
    read(SRC, "units.js").then(String),
    read(SRC, "tables.js").then(String),
    read(SRC, "libraries.js").then(String),
    read(SRC, "worker.js").then(String),
    read(SOLVER, "yani_wasm_bg.wasm"),
    read(SOLVER, "yani_wasm.js").then(String),
    read(VENDOR, "plotly-basic.min.js"),
  ]);

  // plots.js, python.js, ranges.js, bytestore.js, schedules.js, spectra.js,
  // units.js and libraries.js are imported by app.js as modules, units.js and
  // tables.js by plots.js, schedules.js by tables.js, and libraries.js by
  // python.js. With everything inlined into one
  // <script type="module"> there is no module graph left to resolve, so the
  // imports are dropped and the files concatenated -- libraries.js, units.js
  // and tables.js first, since python.js and plots.js use them, and app.js
  // last, since it is the one calling into the others. Every cross-file use is
  // inside a function, so the order only has to hold by the time the page
  // calls in.
  const local = /^import\s+\{[^}]*\}\s+from\s+"\.\/(plots|python|ranges|bytestore|schedules|spectra|units|tables|libraries)\.js";\s*$/gm;
  const app = appJs.replace(local, "");
  const libraries = librariesJs.replace(/^export\s+/gm, "");
  const units = unitsJs.replace(/^export\s+/gm, "");
  const tables = tablesJs.replace(local, "").replace(/^export\s+/gm, "");
  const plots = plotsJs.replace(local, "").replace(/^export\s+/gm, "");
  const python = pythonJs.replace(local, "").replace(/^export\s+/gm, "");
  const ranges = rangesJs.replace(/^export\s+/gm, "");
  const bytestore = bytestoreJs.replace(/^export\s+/gm, "");
  const schedules = schedulesJs.replace(/^export\s+/gm, "");
  const spectra = spectraJs.replace(/^export\s+/gm, "");

  const plotlyGz = gzipSync(plotly, { level: 9 });
  // Before the page, which names the release it works out.
  const tab = await pythonTab(wheel);

  // worker.js is inlined as a string rather than concatenated: it is the
  // source the page hands to `new Worker`, so it has to survive as text.
  const out = html
    .replace('"__WASM_B64__"', JSON.stringify(b64(wasm)))
    .replace('"__WASM_JS__"', JSON.stringify(glue))
    .replace('"__WORKER_JS__"', JSON.stringify(workerJs))
    .replace('"__PLOTLY_GZ_B64__"', JSON.stringify(b64(plotlyGz)))
    .replace('"__YANI_VERSION__"', JSON.stringify(tab.yaniCoreVersion))
    .replace('"__YANI_WHEEL__"', JSON.stringify(wheel))
    .replace("__APP_JS__", () => `${libraries}\n${units}\n${tables}\n${plots}\n${python}\n${ranges}\n${bytestore}\n${schedules}\n${spectra}\n${app}`);

  // A leftover placeholder means the page would fetch its parts at runtime
  // and silently stop being self-contained, which is the one property the
  // single-file build exists to provide.
  const left = out.match(/__[A-Z_]+__/g);
  if (left) throw new Error(`unsubstituted placeholders: ${[...new Set(left)].join(", ")}`);

  // From empty, so a wheel from an earlier `--wheel` build cannot linger.
  await rm(DIST, { recursive: true, force: true });
  await mkdir(DIST, { recursive: true });
  await writeFile(new URL("index.html", DIST), out);

  // The Python tab, beside the page.
  for (const f of ["script.js", "script-worker.js", "fetcher.js"]) await copyFile(new URL(f, SRC), new URL(f, DIST));
  for (const f of ["codemirror.js", "coi-serviceworker.min.js"]) await copyFile(new URL(f, VENDOR), new URL(f, DIST));
  if (wheel) await copyFile(pathToFileURL(localWheel), new URL(wheel, DIST));
  await writeFile(new URL("config.js", DIST), tab.config);
  // GitHub Pages runs Jekyll otherwise, which would drop nothing here today
  // but has opinions about underscored names.
  await writeFile(new URL(".nojekyll", DIST), "");
  const tabBytes = (await Promise.all(
    ["script.js", "script-worker.js", "fetcher.js", "codemirror.js", "config.js"].map((f) => readFile(new URL(f, DIST))),
  )).reduce((n, b) => n + b.length, 0);

  console.log(
    `dist/index.html  ${mb(Buffer.byteLength(out))}\n` +
    `  wasm          ${mb(wasm.length)} raw -> ${mb(b64(wasm).length)} base64\n` +
    `  plotly-basic  ${mb(plotly.length)} raw -> ${mb(plotlyGz.length)} gzip ` +
    `-> ${mb(b64(plotlyGz).length)} base64\n` +
    `  page + code   ${mb(html.length + app.length + plots.length + pythonJs.length + rangesJs.length + schedulesJs.length + workerJs.length + glue.length)}\n` +
    `  spectra       ${mb(spectraJs.length)}\n` +
    `Python tab, loaded when first opened: ${mb(tabBytes)} beside the page, ` +
    `Pyodide ${tab.pyodideVersion} from the CDN, ` +
    `${wheel ? `yani from ${wheel} (not PyPI)` : `yani ${tab.yaniCoreVersion} from PyPI`}, ` +
    `${tab.examples.length} examples`,
  );
}

main().catch((e) => {
  console.error(e.message);
  process.exit(1);
});
