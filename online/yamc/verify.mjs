// End-to-end check: run the examples in a real browser and look at what comes
// back.
//
// The page is served from dist/ with the repository's nuclear-data fixtures beside it
// (see ../serve.mjs), and opened with `?data=/fixtures/`, so the worker's own
// fetch path is exercised against real data without the network. Pyodide
// comes from the CDN and yamc from PyPI, as in production, unless the
// page was built with `node build.mjs --wheel <path>`: then the wheel is
// installed from beside the page, and PyPI is not asked at all.
//
//   node verify.mjs [--headed] [--live]
//
// `--live` runs the default example and the gamma shield once more against
// the published data origin, which is the only part that needs yamc-data.xsplot.com.
//
// Needs `node build.mjs` first, and the nuclear data scripts/fetch-fixtures.mjs
// lists, from the repository's fixtures or from `node scripts/fetch-fixtures.mjs`.

import { existsSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright";

import { serve, fixtureDir, FIXTURES, FETCHED_FIXTURES } from "../serve.mjs";
import { WHEEL, YAMC_CORE_VERSION } from "./dist/config.js";
import { NEUTRON, PHOTON, TRANSMUTATION } from "./scripts/fetch-fixtures.mjs";
import { CREDITS, citations, citeListHtml, dataSet, doiUrl } from "./src/citations.js";

const PYODIDE_CDN = "https://cdn.jsdelivr.net";
// Where yamc comes from when the page installs the PyPI release: the
// JSON API naming the wheel, and the host serving it.
const PYPI = ["https://pypi.org/", "https://files.pythonhosted.org/"];
const RUN_TIMEOUT = 180_000;

const fail = (msg) => { console.error(`FAIL  ${msg}`); process.exitCode = 1; };
const ok = (msg) => console.log(`ok    ${msg}`);
const check = (cond, msg, detail = "") => (cond ? ok(msg) : fail(`${msg}${detail ? `: ${detail}` : ""}`));

const args = process.argv.slice(2);

// -- What to cite, without a browser ------------------------------------------
// The references are the library's (credits.rs), so this checks their shape and the
// page's use of them, not their text.
check(Object.keys(CREDITS).join(",") === "endf-b8.1,jeff-4.0,jendl-5.0,tendl-2025,tendl-2017,fendl-3.2d,irdff-ii,ukdd-2012,ukdd-2020,ukfy-4.2",
  "a credit for every hosted library keyword", Object.keys(CREDITS).join(","));
for (const [id, c] of Object.entries(CREDITS)) {
  const bad = c.references.filter((r) => (r.doi ? !/^10\.\d+\/\S+$/.test(r.doi) : !r.text.includes("processed for FISPACT-II by UKAEA")));
  check(c.references.length > 0 && bad.length === 0, `${id}: every reference has a DOI, or is UKAEA's worded attribution`);
}
check(["neutron/Fe56", "photon/Fe", "thermal/c_H_in_H2O", "transmutation/reactions", "transmutation/branching",
  "transmutation/decay", "transmutation/fission_yields"].map((p) => dataSet(...p.split("/"))).join(",")
  === "neutron,photon,thermal,neutron,neutron,decay,fission_yields", "each fetched file's data set");
const jeffRead = citations(new Map([["jeff-4.0", new Set(["neutron", "decay"])]]));
check(jeffRead[0].references.map((r) => r.doi).join(",") === "10.82555/e9ajn-a3p20,10.82555/tw0c6-t1386",
  "JEFF-4.0 is cited by the data sets read", jeffRead[0].references.map((r) => r.doi).join(","));
check(citations(new Map([["not-a-library", new Set(["neutron"])]])).length === 0, "an unknown library is left out");
const citeHtml = citeListHtml(new Map([["tendl-2017", new Set(["neutron"])], ["ukdd-2012", new Set(["decay"])]]));
check(citeHtml.includes(`href="${doiUrl("10.1016/j.nds.2012.11.002")}"`) && citeHtml.includes("&quot;Modern Nuclear Data Evaluation"),
  "the citation list links each DOI and escapes its text");
check(/<li>decay_2012 data processed for FISPACT-II by UKAEA[^<]*<\/li>/.test(citeHtml), "and a reference with no DOI is text, with no link");

// The neutron, photon and transmutation-chain data scripts/fetch-fixtures.mjs
// lists. The tokamak is listed in the menu but not run: lead is too much data
// for a check.
const fixtureFiles = [
  ...[...NEUTRON, ...PHOTON].map((name) => [`${name}.arrow`, "version.json"]),
  ...TRANSMUTATION.map((sub) => [join("transmutation", `${sub}.arrow`), sub === "decay" ? "nuclides.arrow" : `${sub}.arrow`]),
];
for (const [dir, file] of fixtureFiles) {
  if (!existsSync(join(fixtureDir(dir), dir, file))) {
    console.error(`no ${dir} fixture under ${FIXTURES} or ${FETCHED_FIXTURES}; run node scripts/fetch-fixtures.mjs, or set YAMC_FIXTURES`);
    process.exit(1);
  }
}

const server = await serve({ port: 0 });
const base = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch({ headless: !args.includes("--headed") });
const context = await browser.newContext({ viewport: { width: 1400, height: 900 } });

// Every request the page, its worker and its frames make. The page promises to
// fetch nothing but Pyodide from anywhere but its own origin.
const offOrigin = new Set();
context.on("request", (r) => {
  const url = r.url();
  if (url.startsWith(base) || url.startsWith(`${PYODIDE_CDN}/`) || url.startsWith("data:") || url.startsWith("blob:")) return;
  if (!WHEEL && PYPI.some((p) => url.startsWith(p))) return;
  if (url === "about:srcdoc") return;
  offOrigin.add(url);
});

// Nuclear-data requests in flight, from the page, its worker and the worker's
// fetch helper: a batch has several at once.
let dataInFlight = 0;
let dataPeak = 0;
const isData = (r) => r.url().startsWith(`${base}fixtures/`);
context.on("request", (r) => { if (isData(r)) dataPeak = Math.max(dataPeak, ++dataInFlight); });
context.on("requestfinished", (r) => { if (isData(r)) dataInFlight--; });
context.on("requestfailed", (r) => { if (isData(r)) dataInFlight--; });

/// The download counter's lines in `out`: one, reading "Downloaded M of M",
/// is what a run that fetched anything should leave.
// The examples run until every scored bin passes the statistical checks, and
// where that stops depends on wall time (the figure-of-merit checks), so
// values are checked against the native answer within its error.
const CONVERGED = "Every scored bin passed the standard statistical checks";
function near(out, re, expected, tolerance, label) {
  const m = out.match(re);
  const got = m ? parseFloat(m[1]) : NaN;
  check(Math.abs(got - expected) <= tolerance, label, m ? m[0] : out.slice(-300));
}

// A tallied mean against a reference from a run of many more histories,
// within four of the standard deviations the run printed beside it: `re`
// captures the mean and its deviation. A run that stops once its checks pass
// carries a few per cent of noise, which a change to the random stream moves,
// so a fixed window around one run's value would fail on such a change alone.
function nearStats(out, re, reference, label) {
  const m = out.match(re);
  const [mean, std] = m ? [parseFloat(m[1]), parseFloat(m[2])] : [NaN, NaN];
  check(Math.abs(mean - reference) <= 4 * std, label, m ? `${m[0]} (reference ${reference})` : out.slice(-300));
}

function checkDownloadCounter(out, label, what) {
  const lines = out.split("\n").filter((l) => l.startsWith("Downloaded "));
  const m = lines.length === 1 && lines[0].match(/^Downloaded (\d+) of (\d+) (.+)$/);
  check(m && m[1] === m[2] && m[3] === what, `${label}: the download counter reaches M of M ${what}, on one line`, lines.join(" | "));
}

// The 60 cm shields' first and last layers: depth, mean and its deviation.
const FIRST_LAYER = /^ +3\.0 +([0-9.e+-]+) \+\/- ([0-9.e+-]+)/m;
const LAST_LAYER = /^ +57\.0 +([0-9.e+-]+) \+\/- ([0-9.e+-]+)/m;

// A shield's attenuation, its first layer's mean over its last's, against a
// reference within four standard deviations, taken from the two layers'
// printed deviations as if independent (the layers share histories, so this
// overstates it).
function nearAttenuation(out, reference, label) {
  const a = out.match(FIRST_LAYER);
  const b = out.match(LAST_LAYER);
  const [m0, s0, m1, s1] = a && b ? [a[1], a[2], b[1], b[2]].map(parseFloat) : [NaN, NaN, NaN, NaN];
  const ratio = m0 / m1;
  const std = ratio * Math.hypot(s0 / m0, s1 / m1);
  check(Math.abs(ratio - reference) <= 4 * std, label,
    a && b ? `${ratio.toFixed(2)} +/- ${std.toFixed(2)} (reference ${reference})` : out.slice(-300));
}

const page = await context.newPage();
const pageErrors = [];
page.on("pageerror", (e) => pageErrors.push(e.message));

const app = (fn, arg) => page.evaluate(fn, arg);
const output = () => page.textContent("#output");
const status = () => page.textContent("#status");

async function waitReady() {
  await page.waitForFunction(() => window.yamcOnline && window.yamcOnline.state === "ready", null, { timeout: RUN_TIMEOUT });
}

/// Put `code` in the editor, run it, and wait for the run to end.
async function runCode(code) {
  await app((c) => window.yamcOnline.setCode(c), code);
  await app(() => window.yamcOnline.run());
  await page.waitForFunction(() => window.yamcOnline.state !== "running", null, { timeout: RUN_TIMEOUT });
  await waitReady();
  return output();
}

try {
  // -- Boot -----------------------------------------------------------------
  await page.goto(`${base}?data=/fixtures/`);
  await waitReady();
  const booted = await status();
  ok(`booted: ${booted}`);
  if (WHEEL) ok(`installed yamc from ${WHEEL}, not PyPI`);
  else check(booted.includes(`yamc ${YAMC_CORE_VERSION} `), `installed yamc ${YAMC_CORE_VERSION} from PyPI`, booted);
  check((await page.textContent("#version")) === `yamc ${YAMC_CORE_VERSION}`, "the header names the yamc version",
    await page.textContent("#version"));
  const versionHref = await page.getAttribute("#version", "href");
  if (WHEEL) check(versionHref === null, "with no PyPI link for a wheel built here", versionHref);
  else check(versionHref === `https://pypi.org/project/yamc/${YAMC_CORE_VERSION}/`, "and links to it on PyPI", versionHref);
  check(await app(() => self.crossOriginIsolated), "cross-origin isolated, so Stop can interrupt");

  const titles = await app(() => [...document.getElementById("example").options].map((o) => o.text));
  check(titles.join("|") === "Lithium sphere|Shielding slab|Mesh tally|Gamma shielding|Neutrons and photons|Weight windows|Tokamak|Lithium activation|Activated sphere", "examples menu", titles.join(", "));

  // -- The default example, with one click ----------------------------------
  // What a first visitor gets: the editor holds the lithium sphere, and Run.
  check((await app(() => window.yamcOnline.code())).startsWith("# Lithium sphere:"), "the editor opens on the lithium sphere");
  await page.click("#run");
  await page.waitForFunction(() => window.yamcOnline.state === "ready" && window.yamcOnline.plots > 0, null, { timeout: RUN_TIMEOUT });
  let out = await output();
  // The example sets no stop condition, so it runs until its tally passes the
  // statistical checks. Where it stops depends on wall time (the figure-of-
  // merit checks), so the value is not pinned to the digit as a fixed
  // particle count would be.
  check(out.includes(CONVERGED), "the lithium sphere runs until its statistical checks pass", out);
  near(out, /Tritium production: ([0-9.e+-]+)/, 1.260, 0.02, "lithium: tritium production matches native");
  // The transport's verdict on the tally's statistical checks, which the
  // TallyResult in the Plots tab shows too.
  const lithiumVerdict = out.split("\n").find((l) => l.trimStart().startsWith("tritium production:")) ?? "";
  check(lithiumVerdict.includes("checks=PASSED"), "lithium: the tally passes its statistical checks", lithiumVerdict);
  check((await app(() => window.yamcOnline.plots)) === 2, "lithium drew the tally and the geometry");
  check((await page.locator("#plots iframe").count()) === 2, "two sandboxed plot frames");
  check((await page.getAttribute("#plots iframe", "sandbox")) === "allow-scripts", "plot frames are sandboxed");
  check(await page.isVisible('[data-panel="plots"]'), "a successful run lands on the Plots tab");
  // The geometry viewer draws into a canvas from its own script.
  const viewer = page.frameLocator("#plots figure:nth-of-type(2) iframe");
  await viewer.locator("canvas").first().waitFor({ timeout: 30_000 });
  ok("geometry viewer drew a canvas");
  const progressLines = out.split("\n").filter((l) => l.startsWith("Progress:")).length;
  check(progressLines === 1, "progress lines collapse into one", `${progressLines} lines`);
  checkDownloadCounter(out, "lithium", "nuclides");
  const lithiumRun = await app(() => window.yamcOnline.runFetch);
  check(lithiumRun.batched > 1 && lithiumRun.batched <= lithiumRun.requests, "the downloads went out as a batch", JSON.stringify(lithiumRun));
  check(dataPeak > 1, "data requests were in flight together", `peak ${dataPeak}`);

  // Besides the release index (latest.json and the manifest).
  const nuclearData = async () => (await app(() => window.yamcOnline.fetched)).filter((f) => f.kind !== "release");
  let fetched = await nuclearData();
  const names = fetched.map((f) => f.name).sort().join(",");
  check(names === "Li6,Li7", "fetched Li6 and Li7 and nothing else", JSON.stringify(fetched));
  const bytesOf = (f) => f.map((x) => x.bytes).reduce((a, b) => a + b, 0);
  const lithiumBytes = bytesOf(fetched);

  // -- Reruns read the held data --------------------------------------------
  await app(() => window.yamcOnline.run());
  await page.waitForFunction(() => window.yamcOnline.state === "ready" && window.yamcOnline.plots > 0, null, { timeout: RUN_TIMEOUT });
  fetched = await nuclearData();
  check(bytesOf(fetched) === lithiumBytes, "a rerun fetches nothing", `${bytesOf(fetched)} vs ${lithiumBytes}`);

  // -- Data tab -------------------------------------------------------------
  await page.click('[data-tab="data"]');
  const dataText = await page.textContent("#data");
  check(dataText.includes("Li6") && dataText.includes("Python heap"), "Data tab lists the nuclide and the heap");
  // The fixtures are ENDF/B-VIII.1's, so that is the one library to cite.
  const cited = await page.$$eval("#data .cite-entry", (els) => els.map((el) => el.dataset.library));
  check(cited.join(",") === "endf-b8.1", "Data tab cites the library the run read", cited.join(","));
  check(await page.$$eval('#data .cite-entry a[href^="https://doi.org/"]', (els) => els.length) === 2,
    "with ENDF/B-VIII.1's paper and data DOIs as links");

  // -- The other small examples ---------------------------------------------
  const examples = await app(() => {
    const select = document.getElementById("example");
    const out = {};
    for (const o of select.options) {
      select.value = o.value;
      select.dispatchEvent(new Event("change"));
      out[o.text] = window.yamcOnline.code();
    }
    return out;
  });
  out = await runCode(examples["Shielding slab"]);
  check(out.includes(CONVERGED), "slab: runs until its statistical checks pass", out);
  // References from 3,000,000 histories: 11.959 +/- 0.008 and 13.51 +/- 0.05.
  nearStats(out, FIRST_LAYER, 11.959, "slab: flux in the first layer matches native");
  nearAttenuation(out, 13.51, "slab: attenuation matches native");

  // -- Another page reads what the browser kept --------------------------------
  // The release files and byte ranges a run fetches are kept in Cache Storage,
  // so a reload (here a second page of the same browser) reads them instead of
  // asking the network, and a run that reads a library's current release drops
  // its other releases. The slab is the first example to ask for ranges (of H1
  // and O16), as well as whole files.
  const keptKeys = (p) => p.evaluate(async () => (await (await caches.open("yamc-online-data")).keys()).map((r) => r.url));
  // Kept after each answer is handed over, so not necessarily by the run's end.
  const until = async (test) => {
    for (let t = 0; t < 100 && !(await test()); t++) await new Promise((r) => setTimeout(r, 100));
  };
  await until(async () => (await keptKeys(page)).length > 0);
  const kept = await keptKeys(page);
  const ranges = kept.filter((u) => /\?bytes=\d+-\d+$/.test(u)).length;
  check(ranges > 0 && ranges < kept.length && kept.every((u) => /\/fixtures\/[^/]+\/[^/]+\/[^/]+\/[^/]+\/[^/?]+(\?bytes=\d+-\d+)?$/.test(u)),
    "the release files and ranges fetched are kept in Cache Storage, one entry each", `${kept.length} entries, ${ranges} of them ranges`);
  const stale = kept[0].replace(/(\/fixtures\/[^/]+\/)[^/]+\//, "$1an-older-release/");
  await page.evaluate(async (k) => (await caches.open("yamc-online-data")).put(k, new Response("x")), stale);
  const reload = await context.newPage();
  reload.on("pageerror", (e) => pageErrors.push(e.message));
  // Every data request but the release index, latest.json and the manifest.
  let asked = 0;
  reload.context().on("request", (r) => { if (isData(r) && !/(latest|manifest)\.json(\?|$)/.test(r.url())) asked++; });
  await reload.goto(`${base}?data=/fixtures/`);
  await reload.waitForFunction(() => window.yamcOnline && window.yamcOnline.state === "ready", null, { timeout: RUN_TIMEOUT });
  asked = 0;
  await reload.evaluate((c) => { window.yamcOnline.setCode(c); window.yamcOnline.run(); }, examples["Shielding slab"]);
  await reload.waitForFunction(() => window.yamcOnline.state !== "running", null, { timeout: RUN_TIMEOUT });
  await reload.waitForFunction(() => window.yamcOnline.state === "ready", null, { timeout: RUN_TIMEOUT });
  nearStats(await reload.textContent("#output"), FIRST_LAYER, 11.959, "after a reload, the kept data gives the same answer");
  const again = await reload.evaluate(() => window.yamcOnline.runFetch);
  check(again.cached > 0 && asked === 0, "after a reload, no data request but the release index goes to the network", `${asked} requests, ${again.cached} bytes from the browser`);
  const reloadStatus = await reload.textContent("#status");
  check(reloadStatus.includes("more already downloaded"), "the status says how much was already downloaded", reloadStatus);
  await until(async () => !(await keptKeys(reload)).includes(stale));
  const keptAfter = await keptKeys(reload);
  check(!keptAfter.includes(stale) && keptAfter.length === kept.length, "a run drops the library's other releases and keeps the current one", `${keptAfter.length} of ${kept.length} entries`);
  await reload.close();
  out = await runCode(examples["Mesh tally"]);
  // The peak is the largest of the voxels' noisy means, so it depends on the
  // number of histories: 24 seeds of this run give 0.3887 +/- 0.0029.
  near(out, /3600 mesh voxels, peak flux ([0-9.e+-]+)/, 0.3887, 0.012, "mesh tally matches native");
  check((await app(() => window.yamcOnline.plots)) === 2, "mesh tally drew its results and map");

  // -- Photons ---------------------------------------------------------------
  // Values taken from the page with the wheel in vendor/, against the fixtures.
  out = await runCode(examples["Gamma shielding"]);
  check(out.includes(CONVERGED), "gamma shield: runs until its statistical checks pass", out);
  // References from 400,000 histories: 10.963 +/- 0.015 and 2.153 +/- 0.009.
  nearStats(out, FIRST_LAYER, 10.963, "gamma shield: flux in the first layer");
  nearStats(out, LAST_LAYER, 2.153, "gamma shield: flux in the last layer");
  check((await app(() => window.yamcOnline.plots)) === 2, "gamma shield drew the tally and the geometry");
  fetched = await app(() => window.yamcOnline.fetched);
  const photonData = fetched.filter((f) => f.kind === "photon").map((f) => f.name).sort().join(",");
  check(photonData === "H,O", "gamma shield fetched photon data for H and O", photonData);
  checkDownloadCounter(out, "gamma shield", "elements");

  out = await runCode(examples["Neutrons and photons"]);
  // References from three runs of 1,000,000 histories: 3.087e6 +/- 0.001e6 eV
  // and 0.7663 +/- 0.0002. 24 seeds of this run spread the captures by 0.010.
  nearStats(out, /photon heating: mean=([0-9.e+-]+) \+\/- ([0-9.e+-]+)/, 3.087e6, "coupled: photon heating");
  near(out, /Captures on H1: ([0-9.]+) per source neutron/, 0.7663, 0.04, "coupled: hydrogen captures");
  check((await app(() => window.yamcOnline.plots)) === 2, "coupled drew its results and the photon flux map");

  out = await runCode(examples["Weight windows"]);
  // The last layer's flux: analog, then with the windows, each with its
  // relative error. Reference from three runs of 3,000,000 histories:
  // 1.122e-05 +/- 0.013e-05. An analog photon gets this far in some runs only,
  // and never more than one or two of them.
  const back = (out.match(/^ +295 +(\S+) \+\/- +(\d+)% +(\S+) \+\/- +(\d+)%$/m) ?? []).slice(1).map(parseFloat);
  check(back.length === 4 && (back[0] === 0 || back[1] >= 50) && back[3] <= 25, "weight windows: only the windows resolve the back", out);
  check(Math.abs(back[2] - 1.122e-5) <= 4 * back[2] * back[3] / 100, "weight windows: flux at the back", back.join(" "));
  check(/Layers with a score: analog \d+ of 30, weight windows 30 of 30/.test(out), "weight windows: layers reached");
  check((await app(() => window.yamcOnline.plots)) === 4, "weight windows drew both results and both flux maps");

  // -- Transmutation ---------------------------------------------------------
  // Values from the native wheel, which gives the same to the printed digit.
  // Li7's tritium includes its (n,n't), which the data sums from the LR=33 levels as MT 33.
  const before = new Set((await app(() => window.yamcOnline.fetched)).map((f) => `${f.kind}/${f.name}`));
  out = await runCode(examples["Lithium activation"]);
  check(out.includes("Tritium made: 425.1 appm, helium-4: 433.0 appm"), "lithium activation: gas production", out);
  check(out.includes("30 days of irradiation     5.4701e+13    H3 64.2%"), "lithium activation: activity at shutdown");
  check(out.includes("1 year more                3.3188e+13    H3 100.0%"), "lithium activation: activity after a year");
  // What this run fetched: the earlier examples already hold Li6, Li7 and H1.
  fetched = (await app(() => window.yamcOnline.fetched)).filter((f) => !before.has(`${f.kind}/${f.name}`));
  const chain = fetched.filter((f) => f.kind === "transmutation").map((f) => f.name).sort().join(",");
  check(chain === "decay,fission_yields,reactions", "lithium activation fetched the transmutation chain", chain);
  const reached = fetched.filter((f) => f.kind === "neutron").map((f) => f.name).sort().join(",");
  check(reached === "H2,H3,He3", "lithium's chain reaches only H, He and Li", reached);
  check((await app(() => window.yamcOnline.plots)) === 1, "lithium activation drew its results");

  out = await runCode(examples["Activated sphere"]);
  // References from three runs of 1,000,000 histories, with windows of four
  // times the spread over 24 seeds of this run.
  near(out, /Tritium bred in a year: ([0-9.]+) g/, 10.76, 0.48, "activated sphere: tritium bred");
  near(out, /^1 year of operation +([0-9.e+-]+)/m, 4.517e15, 0.17e15, "activated sphere: activity at shutdown");
  near(out, /^1 year of operation +\S+ +([0-9.e+-]+)/m, 208.5, 4, "activated sphere: decay heat at shutdown");
  near(out, /^10 years more +([0-9.e+-]+)/m, 2.182e15, 0.1e15, "activated sphere: activity after cooling");
  near(out, /^10 years more +\S+ +([0-9.e+-]+)/m, 1.989, 0.09, "activated sphere: decay heat after cooling");
  const shown = await app(() => [...document.querySelectorAll("#plots figcaption span")].map((s) => s.textContent));
  check(shown.join(",") === "ModelTransmutationResults", "activated sphere drew its results", shown.join(", "));

  // -- A rich line anywhere in the script is drawn ---------------------------
  // `model.plot()` above `show(result)` is drawn where it stands, before the
  // result, as a notebook cell would, and not only as the script's last line.
  const reordered = examples["Lithium sphere"].replace("show(result)\nmodel.plot()", "model.plot()\nshow(result)\nx = 1");
  check(reordered !== examples["Lithium sphere"], "the reordered script differs");
  await runCode(reordered);
  const captions = await app(() => [...document.querySelectorAll("#plots figcaption span")].map((s) => s.textContent));
  check(captions.length === 2 && captions[0] !== "TallyResult" && captions[1] === "TallyResult",
    "a model.plot() line partway down is drawn, in order", captions.join(", "));

  // -- Errors ---------------------------------------------------------------
  out = await runCode("import yamc\n\nx = 1\nyamc.Sphere(radius=-1.0).nonexistent\n");
  check(/File "model\.py", line 4/.test(out), "a traceback points at the script's line", out);
  check(!out.includes("_pyodide") && !out.includes("eval_code"), "the traceback hides Pyodide's frames");
  check((await status()).startsWith("Failed"), "status says Failed");
  check(await page.isVisible('[data-panel="output"]'), "a failed run lands on the Output tab");

  out = await runCode("import yamc\nyamc.MeshGeometry.from_step(b'not a STEP file', {})\n");
  check(out.includes("not an ISO-10303-21 file"), "mesh geometry reads STEP in the browser", out);

  out = await runCode(
    "import yamc\n" +
    "sphere = yamc.Sphere(radius=1.0, boundary='vacuum')\n" +
    "geometry = yamc.Geometry([yamc.Cell(region=sphere.below)])\n" +
    "yamc.Model(geometry).to_html()\n",
  );
  check(out.includes("Model.to_html() is not available in the browser"), "to_html says it needs an installed yamc", out);

  out = await runCode("def f(:\n  pass\n");
  check(out.includes("SyntaxError"), "a syntax error is reported", out);

  // -- Stop -----------------------------------------------------------------
  await app((c) => window.yamcOnline.setCode(c), "import time\nwhile True:\n    time.sleep(0.01)\n");
  await app(() => window.yamcOnline.run());
  await page.waitForFunction(() => window.yamcOnline.state === "running");
  await page.waitForTimeout(500);
  await page.click("#stop");
  await waitReady();
  out = await output();
  check(out.includes("KeyboardInterrupt"), "Stop interrupts Python", out);
  fetched = await app(() => window.yamcOnline.fetched);
  check(fetched.length > 0, "an interrupt keeps the held data (no restart)");

  // Transport is one call into Rust, which never looks at the interrupt, so
  // Stop falls back to restarting Python once the grace period is up.
  await app((c) => window.yamcOnline.setCode(c), examples["Lithium sphere"].replace("simulate_transport()", "simulate_transport(total_particles=50_000_000)"));
  await app(() => window.yamcOnline.run());
  await page.waitForFunction(() => document.getElementById("output").textContent.includes("Progress:"), null, { timeout: RUN_TIMEOUT });
  await page.click("#stop");
  await waitReady();
  out = await output();
  check(out.includes("Stopped. Python was restarted."), "Stop during transport restarts Python", out.slice(-300));

  // -- No library is an ordinary error --------------------------------------
  // With no neutron_cross_section_data the load stops with a message naming
  // the setting, as an exception `except Exception` catches rather than a
  // Rust panic.
  out = await runCode(
    "import yamc\nyamc.neutron_cross_section_data = None\n" +
    "m = yamc.Material(composition={'Li6': 1.0}, density=0.46)\n" +
    "c = yamc.Cell(region=yamc.Sphere(radius=1, boundary='vacuum').below, material=m)\n" +
    "yamc.Model(geometry=yamc.Geometry([c]), tallies=[], source=yamc.NeutronSource(energy=1e6))" +
    ".simulate_transport(total_particles=10)\n",
  );
  check(out.includes("no neutron cross-section library is configured") && !out.includes("PanicException"),
    "no neutron_cross_section_data is an ordinary error naming the setting", out);

  // -- Lost particles are an ordinary error --------------------------------
  // The lithium sphere with a gap cut into it: a hollow shell from 50 to 60 cm
  // that no cell fills. Every neutron that reaches the gap is lost, and
  // transport stops with a ValueError. 100 histories lose more than the 10
  // allowed, without the example's run to convergence.
  const gap = "region=sphere.below & (yamc.Sphere(radius=50.0).below | yamc.Sphere(radius=60.0).above),";
  const lost = examples["Lithium sphere"]
    .replace("region=sphere.below,", gap)
    .replace("simulate_transport()", "simulate_transport(total_particles=100)");
  check(lost.includes(gap) && lost.includes("total_particles=100)"),
    "the script cuts a gap into the sphere and runs 100 histories");
  out = await runCode(lost);
  check(out.includes("ValueError: Maximum lost particles exceeded") && !out.includes("PanicException"),
    "too many lost particles is an ordinary error", out);

  // -- A Rust panic is a Python exception ----------------------------------
  // An internal mesher function given a triangle past the end of its vertices
  // panics. pyo3 turns the panic into PanicException, and the interpreter
  // carries on. If this comes to raise an ordinary exception too, the check
  // needs another input that panics.
  out = await runCode(
    "from yamc._core import _tet_mesh_solids\n" +
    "_tet_mesh_solids([[0.0, 0.0, 0.0]], [[0, 1, 2]], [0], [], [([0], [[0, 1, 2, 3]])])\n",
  );
  check(out.includes("PanicException") && !out.includes("Restarting Python"), "a Rust panic is a Python exception, not a crash", out);
  out = await runCode(examples["Lithium sphere"]);
  // The example runs until its statistical checks pass, and the stop point
  // depends on wall time (the figure-of-merit checks), so no exact value.
  check(out.includes(CONVERGED) && out.includes("Tritium production: "),
    "Python runs the example to convergence again after a panic", out.slice(-300));

  // -- Completion list is readable in the dark palette ---------------------
  {
    const dark = await browser.newContext({ colorScheme: "dark", viewport: { width: 1400, height: 900 } });
    const dp = await dark.newPage();
    await dp.goto(`${base}#code=`);
    await dp.waitForFunction(() => window.yamcOnline);
    await dp.evaluate(() => window.yamcOnline.setCode(""));
    await dp.click("#editor .cm-content");
    await dp.keyboard.type("imp");
    const tooltip = dp.locator(".cm-tooltip-autocomplete").first();
    await tooltip.waitFor({ timeout: 10_000 });
    const colours = await tooltip.evaluate((el) => {
      const s = getComputedStyle(el);
      return [s.color, s.backgroundColor];
    });
    // Luminance of an rgb() string, 0 (black) to 1 (white).
    const lum = (c) => { const [r, g, b] = c.match(/\d+/g).map(Number); return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255; };
    check(Math.abs(lum(colours[0]) - lum(colours[1])) > 0.5, "the completion list is readable in dark mode", colours.join(" on "));
    await dark.close();
  }

  // -- Drafts ---------------------------------------------------------------
  // Edited code is kept for the next visit; an unedited example is not, so a
  // stale copy of one never hides the example as updated.
  {
    const fresh = await browser.newContext({ viewport: { width: 1400, height: 900 } });
    const dp = await fresh.newPage();
    const draft = () => dp.evaluate(() => localStorage.getItem("yamc-online:draft"));
    const opened = () => dp.evaluate(() => window.yamcOnline.code());
    await dp.goto(base);
    await dp.waitForFunction(() => window.yamcOnline);
    await dp.evaluate((c) => localStorage.setItem("yamc-online:draft", c), examples["Gamma shielding"]);
    await dp.reload();
    await dp.waitForFunction(() => window.yamcOnline);
    check((await opened()).startsWith("# Lithium sphere:"), "a draft that is an unedited example is not restored");
    const edited = `${examples["Gamma shielding"]}print("edited")\n`;
    await dp.evaluate((c) => window.yamcOnline.setCode(c), edited);
    await dp.waitForFunction(() => localStorage.getItem("yamc-online:draft") !== null && localStorage.getItem("yamc-online:draft").endsWith('print("edited")\n'));
    await dp.reload();
    await dp.waitForFunction(() => window.yamcOnline);
    check((await opened()) === edited, "an edited draft is restored");
    await dp.evaluate(() => {
      // Accept the "Replace the code?" prompt, as a user would.
      window.confirm = () => true;
      const select = document.getElementById("example");
      select.value = "1";
      select.dispatchEvent(new Event("change"));
    });
    await dp.waitForFunction(() => localStorage.getItem("yamc-online:draft") === null);
    check((await draft()) === null, "choosing an example leaves no draft");
    await fresh.close();
  }

  // -- Example links ---------------------------------------------------------
  // The docs' "Run it online" buttons open `#example=<name>`: that example,
  // chosen in the menu, with any draft left alone.
  {
    const fresh = await browser.newContext({ viewport: { width: 1400, height: 900 } });
    const dp = await fresh.newPage();
    await dp.goto(base);
    await dp.waitForFunction(() => window.yamcOnline);
    const mine = "import yamc\nprint('my draft')\n";
    await dp.evaluate((c) => localStorage.setItem("yamc-online:draft", c), mine);
    await dp.goto(`${base}#example=gamma_shield`);
    await dp.reload();
    await dp.waitForFunction(() => window.yamcOnline);
    check((await dp.evaluate(() => window.yamcOnline.code())) === examples["Gamma shielding"], "#example=gamma_shield opens that example");
    const chosen = await dp.evaluate(() => document.getElementById("example").selectedOptions[0].textContent);
    check(chosen === "Gamma shielding", "and chooses it in the menu", chosen);
    await dp.waitForTimeout(800);
    check((await dp.evaluate(() => localStorage.getItem("yamc-online:draft"))) === mine, "and leaves the draft alone");
    await dp.goto(`${base}#example=no_such_example`);
    await dp.reload();
    await dp.waitForFunction(() => window.yamcOnline);
    check((await dp.textContent("#output")).includes('There is no example called "no_such_example"'), "an unknown example says so");
    await fresh.close();
  }

  // -- Share link -----------------------------------------------------------
  const shared = "import yamc\nprint('shared ✓', 2 + 2)\n";
  await app((c) => window.yamcOnline.setCode(c), shared);
  await page.click("#share");
  await page.waitForFunction(() => location.hash.startsWith("#code="));
  const link = page.url();
  check(link.includes("#code="), "Share puts the code in the hash");
  const second = await context.newPage();
  await second.goto(link);
  await second.waitForFunction(() => window.yamcOnline);
  check((await second.evaluate(() => window.yamcOnline.code())) === shared, "a shared link opens the same code");
  await second.close();

  // -- Live origin ----------------------------------------------------------
  if (args.includes("--live")) {
    const live = await context.newPage();
    await live.goto(`${base}#code=`);
    await live.waitForFunction(() => window.yamcOnline && window.yamcOnline.state === "ready", null, { timeout: RUN_TIMEOUT });
    await live.evaluate((c) => { window.yamcOnline.setCode(c); window.yamcOnline.run(); }, examples["Lithium sphere"]);
    await live.waitForFunction(() => window.yamcOnline.state === "ready" && window.yamcOnline.plots > 0, null, { timeout: RUN_TIMEOUT });
    const liveOut = await live.textContent("#output");
    near(liveOut, /Tritium production: ([0-9.e+-]+)/, 1.260, 0.02, "live: the published data gives the same answer");
    // And the published photon data, through the gamma shield.
    await live.evaluate((c) => { window.yamcOnline.setCode(c); window.yamcOnline.run(); }, examples["Gamma shielding"]);
    await live.waitForFunction(() => window.yamcOnline.state === "ready" && window.yamcOnline.plots > 0, null, { timeout: RUN_TIMEOUT });
    const livePhoton = await live.textContent("#output");
    nearStats(livePhoton, FIRST_LAYER, 10.963, "live: the published photon data gives the same answer");
    await live.close();
  }

  // -- What the page asked for ----------------------------------------------
  const allowed = args.includes("--live") ? [...offOrigin].filter((u) => !u.startsWith("https://yamc-data.xsplot.com/")) : [...offOrigin];
  const except = WHEEL ? "the Pyodide CDN" : "the Pyodide CDN and PyPI";
  check(allowed.length === 0, `no requests off-origin except ${except}`, allowed.slice(0, 5).join(", "));
  check(pageErrors.length === 0, "no uncaught page errors", pageErrors.join("; "));

  await page.screenshot({ path: "verify.png" });
} catch (e) {
  fail(e.stack || String(e));
} finally {
  await browser.close();
  server.close();
}
