// End-to-end check: run a transmutation in a real browser and look at what it
// draws.
//
// The point is to exercise the page's own fetch path rather than a stub of it,
// so requests to the data origin are intercepted and answered from the local
// test fixtures. Everything else -- the wasm boot, the chain parse, the
// cross-section load, the solve, the plots -- is the real thing.
//
//   node verify.mjs [--headed] [--live [Nuclide ...]]
//
// `--live` adds a check against the real data origin, on the release its
// `latest.json` names: that the published byte-range indexes and their sha256s
// describe the published objects, that ranges are honoured, and that a stream
// spliced at one temperature is byte-for-byte the whole file's bytes; and runs
// the Python tab's iron example against the published release. It is the only
// part that needs the network, apart from the Python tab's Pyodide (from its
// CDN) and yani and plotly (from PyPI).
//
// Needs `node build.mjs` first, and the repository's fixtures:
//   python3 scripts/fetch_test_fixtures.py   (at the repository root)
// The Python tab's checks read those too, or what `node
// scripts/fetch-fixtures.mjs` downloads into .fixtures/ (see ../serve.mjs).

import { chromium } from "playwright";
import { readFile, writeFile } from "node:fs/promises";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { gunzipSync, gzipSync } from "node:zlib";

import {
  COALESCE_GAP, assembleNuclideData, energyRanges, kelvin, neededTemperatures, planEnergyFetch,
  planFetch, planNuclide, publishedTemperatures, rangeHeader, reactionRanges, spliceStream,
  checkFile, checkParts, latestUrl, parseLatest, parseManifest, sha256Hex, POINTER_WINDOW_SECONDS,
  FORMAT_VERSION,
  wantedParts,
} from "./src/ranges.js";
import { SCENARIOS, UNIT_SECONDS, formatDuration, scenarioSchedule, scheduleFluence } from "./src/schedules.js";
import { ByteStore, buildByteranges, cachePersist, fetchBytes, parseByteranges, parseRange, retryable, sharedFetch } from "./src/bytestore.js";
import { UNITS, amountLabel, factorTable, isTotal, unitLabel, wantedFactors } from "./src/units.js";
import * as glue from "../../crates/yani-wasm/pkg/yani_wasm.js";
import { SHARE_FLOOR, coolingLabel, shareTable } from "./src/tables.js";
import { SOURCE, SPECTRA } from "./src/spectra.js";
import { CREDITS, LIBRARIES, citations, citeListHtml, citePython, citeTitle, doiUrl } from "./src/libraries.js";
import { durationToSeconds, initSync } from "../../crates/yani-wasm/pkg/yani_wasm.js";
import { serve, FETCHED_FIXTURES } from "../serve.mjs";

// Core's downloaded test fixtures. Override with YAMC_FIXTURES; the default is
// a sibling checkout, which is where they land after
// `python3 scripts/fetch_test_fixtures.py` at the repository root.
const FIXTURES = process.env.YAMC_FIXTURES || "../../crates/yamc/tests";
const CHAIN = `${FIXTURES}/transmutation-endf-b8.1-sfr.arrow`;
const ORIGIN = "https://yamc-data.xsplot.com";

// The release the fixtures are served as, under every library keyword.
const FIXTURE_RELEASE = "fixtures";

/// The fixtures as one data release, in the layout the origin publishes:
/// `latest.json` naming a release called `fixtures`, its `manifest.json`
/// listing every file with its size and sha256, and the files under
/// `<keyword>/fixtures/`. The same tree answers for every keyword: the
/// fixtures are ENDF/B-8.1's, and a library change is checked by what it
/// refetches, not by what it reads.
///
/// Only the files an activation load reads are listed: per nuclide its
/// `version.json`, `nuclide.arrow`, `energy.arrow` and `reactions.arrow`, and
/// the chain's subsections, which the fixtures keep in directories named
/// without the `.arrow` the URL carries. The fixtures predate the per-batch
/// sha256 in the byte-range indexes, so each
/// `version.json` is served with them added from the section it indexes, as
/// the converter writes them now; the page's per-batch check then runs on
/// every range it fetches here.
let fixtureRelease = null;
async function fixtureFiles() {
  if (fixtureRelease) return fixtureRelease;
  const files = new Map();
  const NEUTRON = ["version.json", "nuclide.arrow", "energy.arrow", "reactions.arrow"];
  for (const d of readdirSync(FIXTURES)) {
    if (!/^[A-Z][a-z]?\d+(_m\d+)?\.arrow$/.test(d) || !statSync(`${FIXTURES}/${d}`).isDirectory()) continue;
    for (const f of NEUTRON) {
      const file = `${FIXTURES}/${d}/${f}`;
      if (existsSync(file)) files.set(`neutron/${d}/${f}`, file);
    }
  }
  for (const sub of existsSync(CHAIN) ? readdirSync(CHAIN) : []) {
    if (!statSync(`${CHAIN}/${sub}`).isDirectory()) continue;
    for (const f of readdirSync(`${CHAIN}/${sub}`)) {
      if (/\.(arrow|json)$/.test(f)) files.set(`transmutation/${sub}.arrow/${f}`, `${CHAIN}/${sub}/${f}`);
    }
  }
  const bodies = new Map();
  const listed = [];
  for (const [path, file] of [...files].sort()) {
    let body = await readFile(file);
    if (path.endsWith("/version.json")) body = await withRangeHashes(body, file.slice(0, -"version.json".length));
    bodies.set(path, body);
    listed.push({ path, bytes: body.length, sha256: await sha256Hex(body) });
  }
  fixtureRelease = { bodies, listed };
  return fixtureRelease;
}

/// A `version.json` with a sha256 on every byte-range index entry, from the
/// sections in `folder` it indexes.
async function withRangeHashes(bytes, folder) {
  const version = JSON.parse(bytes);
  for (const [key, section, nested] of [["reaction_ranges", "reactions.arrow", true], ["energy_ranges", "energy.arrow", false]]) {
    const index = version[key];
    if (!index || !existsSync(`${folder}${section}`)) continue;
    const body = await readFile(`${folder}${section}`);
    const groups = nested ? Object.values(index.mts) : [index.temperatures];
    for (const entry of [index.schema, ...groups.flatMap((g) => Object.values(g))]) {
      if (entry.length < 3) entry[2] = await sha256Hex(body.subarray(entry[0], entry[0] + entry[1]));
    }
  }
  return Buffer.from(JSON.stringify(version));
}

/// The fixture answer to a data-origin URL, `{ path, body }`, or null for
/// anything the release does not carry. A URL in the unversioned layout (no
/// release folder) is null too, and counted by the caller. Matched by path,
/// as the origin matches it, so the query the page puts on `latest.json` to
/// get past the CDN edge's copy is answered as the pointer.
async function fixtureBody(url) {
  const m = new URL(url).pathname.slice(1).match(/^([^/]+)\/(.+)$/);
  if (!m) return null;
  const [, keyword, rest] = m;
  const { bodies, listed } = await fixtureFiles();
  const manifest = Buffer.from(JSON.stringify({
    schema: "yamc-data-manifest", keyword, release: FIXTURE_RELEASE, format_version: 3, files: listed,
  }));
  if (rest === "latest.json") {
    return {
      path: `${keyword}/latest.json`,
      body: Buffer.from(JSON.stringify({
        schema: "yamc-data-latest", keyword, release: FIXTURE_RELEASE, format_version: 3,
        manifest: `${FIXTURE_RELEASE}/manifest.json`, manifest_bytes: manifest.length,
        manifest_sha256: await sha256Hex(manifest),
      })),
    };
  }
  if (rest === `${FIXTURE_RELEASE}/manifest.json`) return { path: `${keyword}/${rest}`, body: manifest };
  const inRelease = rest.startsWith(`${FIXTURE_RELEASE}/`) && rest.slice(FIXTURE_RELEASE.length + 1);
  const body = inRelease && bodies.get(inRelease);
  return body ? { path: inRelease, body } : null;
}

const fail = (msg) => { console.error(`FAIL  ${msg}`); process.exitCode = 1; };
const ok = (msg) => console.log(`ok    ${msg}`);

const eq = (got, want, what) =>
  (got === want ? ok(`${what}: ${got}`) : fail(`${what}: got ${got}, wanted ${want}`));

const threw = (what, fn) => {
  try {
    fn();
    fail(`${what}: no error raised`);
  } catch {
    ok(`${what}: refused`);
  }
};

/// Pseudo-random bytes, so a cut in the wrong place cannot coincidentally match
/// the right one.
function noise(length, seed) {
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i++) {
    seed = (seed * 1103515245 + 12345) >>> 0;
    out[i] = seed & 0xff;
  }
  return out;
}

/// A stand-in reactions.arrow and energy.arrow, and the index over them.
///
/// 128 kB of noise for the reactions. The MTs are laid out to put every case
/// the fetch has to get right into one file:
///
///   MT 1     20 kB of transport total, wide enough to keep the schema out of
///            the same request
///   MT 16    wanted, at two temperatures that are two batches back to back,
///            and MT 102 wanted and touching them
///   MT 2     1 kB of elastic between two wanted batches: close enough to be
///            swallowed by the coalesce, and it must not reach the decoder. At
///            0 K, as ENDF/B-8.1 publishes it, which is the one label in a
///            real index that no activation channel is tabulated at.
///   MT 103   wanted, on the far side of it
///   MT 301   100 kB of heating, which is most of the file and none of the run
///
/// The index is keyed by MT and then by temperature, one batch per pair, the
/// shape the converter writes. Every other MT here has
/// the one temperature.
///
/// The energy file is 32 kB of noise carrying a grid per label the reactions
/// use, plus the 0 K one, laid out the way the writer does: the schema, then
/// the grids back to back, with the 0 K grid first and wide enough to keep the
/// schema and the wanted grid in separate requests, as it is in the real files
/// (200 kB on Fe56).
///
/// Real published data exercises none of the swallowing: the writer puts the
/// activation MTs in contiguous runs, so on every ENDF/B-8.1 nuclide checked the
/// coalesce merges only ranges that already touch. That is why the case is built
/// here rather than measured there.
function synthetic() {
  return {
    file: noise(131072, 1),
    energyFile: noise(32768, 7),
    version: {
      reaction_ranges: {
        schema: [64, 64],
        mts: {
          1: { "294K": [128, 20000] },
          16: { "294K": [20128, 64], "600K": [20192, 64] },
          102: { "294K": [20256, 256] },
          2: { "0K": [20512, 1000] },
          103: { "294K": [21512, 64] },
          301: { "294K": [30000, 100000] },
        },
      },
      energy_ranges: {
        schema: [64, 64],
        temperatures: { "0K": [128, 20000], "294K": [20128, 300], "600K": [20428, 300] },
      },
    },
  };
}

/// Check the byte-range arithmetic, without a browser and without fixtures.
///
/// This is the part of the cross-section fetch with sums in it, and the part
/// whose failures are quiet: a range off by one splices a stream that still
/// decodes, out of bytes that mean something else.
function checkRanges() {
  const { file, energyFile, version } = synthetic();

  eq(reactionRanges(null), null, "no version.json is no index");
  eq(reactionRanges({}), null, "a version.json without the key is no index");
  eq(reactionRanges({ reaction_ranges: { schema: [64, 64], mts: { 16: [20128, 128] } } }), null,
     "an index from before the temperature split is no index");

  const ranges = reactionRanges(version);
  eq([...ranges.mts.get(16).keys()].join(","), "294K,600K", "the temperatures of an MT are read");
  const plan = planFetch(ranges, new Set([16, 102, 103]));
  eq(plan.full, 130000, "the file is as long as its last batch ends");

  // File order, not MT order, and the schema first whatever the sort would do.
  // Both temperatures of (n,2n) are wanted, since no temperature was named.
  eq(plan.parts.map((p) => p.off).join(","), "64,20128,20192,20256,21512", "parts in file order");

  // The schema is 20 kB clear of the first wanted batch, so it keeps its own
  // request. The four wanted batches and the elastic between them are one run.
  eq(plan.spans.length, 2, "five parts coalesce into two requests");
  eq(plan.spans[1].off, 20128, "the second span starts at (n,2n)");
  eq(plan.spans[1].len, 1448, "and runs to the end of (n,p), elastic included");
  eq(plan.bytes, 1512, "the transfer is the two spans");
  eq(plan.parts.reduce((n, p) => n + p.len, 0), 512, "of which 512 bytes are wanted");
  eq(plan.bytes < plan.full / 80, true, "which is under a hundredth of the file");

  // One temperature of one MT is one batch: the plotter's request, and the
  // reason the index carries the temperature axis at all.
  const one = planFetch(ranges, new Set([16]), COALESCE_GAP, new Set(["600K"]));
  eq(one.parts.map((p) => p.off).join(","), "64,20192", "one temperature of (n,2n) is its own batch");
  eq(one.parts.reduce((n, p) => n + p.len, 0), 128, "the schema and that batch");

  // A file written one batch per MT lists the same batch under each of its
  // temperatures; asking for both must fetch it once.
  const shared = reactionRanges({ reaction_ranges: { schema: [64, 64],
    mts: { 16: { "294K": [128, 100], "600K": [128, 100] } } } });
  eq(wantedParts(shared, new Set([16])).length, 2, "a batch shared by two temperatures is one part");

  // Elastic was fetched because it sat in the middle of a run. It has to be
  // dropped on the way into the stream rather than handed to the decoder: a
  // batch the loader was not asked for is a reaction it would fold into a rate.
  const bodies = plan.spans.map((s) => file.subarray(s.off, s.off + s.len));
  const stream = spliceStream(plan.parts, plan.spans, bodies);
  eq(stream.length, 512 + 8, "the stream is the wanted parts plus the marker");

  let at = 0;
  let exact = true;
  for (const part of plan.parts) {
    for (let i = 0; i < part.len; i++) {
      if (stream[at + i] !== file[part.off + i]) exact = false;
    }
    at += part.len;
  }
  eq(exact, true, "every spliced byte is the file's byte at that offset");
  eq([...stream.slice(-8)].join(","), "255,255,255,255,0,0,0,0", "the stream ends in the EOS marker");

  // A span that came back short would splice a stream whose framing still
  // walks, out of the wrong bytes. It has to be refused rather than trusted.
  threw("a short span", () => spliceStream(plan.parts, plan.spans, [bodies[0], bodies[1].subarray(0, 1400)]));
  threw("a missing span", () => spliceStream(plan.parts, plan.spans, [bodies[0], undefined]));

  // A nuclide publishing none of the wanted reactions plans nothing but a
  // schema, and that plan is kept rather than dropped: the solver reads a
  // schema-and-nothing-after-it stream as the empty subset it is, which is the
  // same zero reactions the whole file would have given once the MT filter ran.
  // He4 is the real case. So this is the plan that saves the most -- the whole
  // file -- and reading it as "fetch everything" would have inverted that.
  eq(planFetch(ranges, new Set([200])).parts.length, 1, "no wanted MT is a schema-only plan");

  // The header is inclusive at both ends, so a span of 64 bytes at offset 64
  // ends at 127 and not 128. One past would splice from a body a byte longer
  // than the span, one short would truncate every batch in the stream.
  eq(rangeHeader({ off: 64, len: 64 }), "bytes=64-127", "the range header is inclusive at both ends");
  eq(rangeHeader(plan.spans[1]), "bytes=20128-21575", "and covers the whole coalesced span");

  // The threshold is a tuning constant rather than a correctness one, so it is
  // stated rather than pinned. A zero would quietly turn every run of MTs back
  // into one request each, which is the thing it exists to prevent.
  eq(COALESCE_GAP > 0, true, "the coalesce threshold is set");

  // --- the energy grids, and choosing a temperature ---------------------

  eq(energyRanges({}), null, "a version.json without energy_ranges is no grid index");
  eq(energyRanges({ energy_ranges: { schema: [64, 64], temperatures: {} } }), null,
     "a grid index naming no temperature is no index");
  const grids = energyRanges(version);
  eq([...grids.temperatures.keys()].join(","), "0K,294K,600K", "every grid is indexed, the 0 K one included");

  // One temperature is the schema and that grid, two requests: the 0 K grid
  // between them is not wanted, and the merge does not reach across it.
  const grid = planEnergyFetch(grids, new Set(["294K"]));
  eq(grid.parts.map((p) => p.off).join(","), "64,20128", "one temperature's grid is the schema and one batch");
  eq(grid.spans.length, 2, "in two requests");
  eq(grid.bytes, 364, "of 364 bytes");
  eq(grid.full, 20728, "where the whole file runs to the end of the last grid");
  const gridStream = spliceStream(grid.parts, grid.spans,
    grid.spans.map((s) => energyFile.subarray(s.off, s.off + s.len)));
  eq(gridStream.length, 364 + 8, "and splices to those bytes plus the marker");
  eq(planEnergyFetch(grids, new Set(["1200K"])).parts.length, 1,
     "a grid the nuclide does not publish is simply absent");

  eq(kelvin("294K"), 294, "a label reads as Kelvin");
  eq(kelvin("293.6K"), 293.6, "with a decimal");
  eq(Number.isNaN(kelvin("room")), true, "and anything else does not");

  // The labels to choose among are the ones a wanted MT is tabulated at. The
  // 0 K label is real and indexed, and carries elastic scattering only: chosen,
  // it would plan a stream with every wanted channel absent, which the solver
  // reads as a nuclide that reacts at zero.
  eq([...publishedTemperatures(ranges, new Set([16, 102, 103]))].join(","), "294K,600K",
     "the candidate temperatures are those carrying a wanted MT");
  eq(publishedTemperatures(ranges, new Set([16, 102, 103])).has("0K"), false,
     "a label only elastic is tabulated at is not a candidate");

  const labels = ["294K", "600K"];
  const needed = (...args) => neededTemperatures(...args).join(",");
  eq(needed(labels, 294), "294K", "a published temperature is read alone");
  eq(needed(["1200K", "294K", "600K", "250K"], 500), "294K,600K", "and one between two needs both, in any order of labels");
  eq(needed(labels, 5000), "600K", "above every label is the highest");
  eq(needed(labels, 4), "294K", "and below them the lowest");
  eq(needed([], 294), "", "no label is no choice");
  eq(needed(["warm"], 294), "", "a label that is not a temperature is never chosen");

  // The whole decision for one nuclide, as loadCrossSections takes it.
  const at294 = planNuclide(version, new Set([16, 102, 103]), 294);
  eq(at294.temperatures.join(","), "294K", "the form's temperature is chosen when published");
  eq(at294.reactions.parts.map((p) => p.off).join(","), "64,20128,20256,21512",
     "the reactions are the wanted MTs at that temperature alone");
  eq(at294.energy.parts.map((p) => p.off).join(","), "64,20128", "and the grid is that temperature's");

  const at600 = planNuclide(version, new Set([16, 102, 103]), 600);
  eq(at600.temperatures.join(","), "600K", "another temperature is another plan");
  eq(at600.reactions.parts.map((p) => p.off).join(","), "64,20192",
     "with the one wanted MT published there, and the others absent");
  eq(at600.energy.parts.map((p) => p.off).join(","), "64,20428", "and its own grid");
  const between = planNuclide(version, new Set([16, 102, 103]), 450);
  eq(between.temperatures.join(","), "294K,600K", "a temperature between two plans both");
  eq(between.energy.parts.map((p) => p.off).join(","), "64,20128,20428", "with both grids");

  // No reaction index is no narrowing of either file.
  const unindexed = planNuclide({ energy_ranges: version.energy_ranges }, new Set([16]), 294);
  eq(unindexed.temperatures.length, 0, "no reaction index chooses no temperature");
  eq(unindexed.reactions, null, "and fetches the reactions whole");
  eq(unindexed.energy, null, "and the grids whole");

  // A reaction index without a grid index narrows the reactions and fetches
  // the grids whole, which carry every temperature.
  const halfIndexed = planNuclide({ reaction_ranges: version.reaction_ranges }, new Set([16]), 294);
  eq(halfIndexed.temperatures.join(","), "294K", "a reaction index alone still chooses a temperature");
  eq(halfIndexed.reactions.parts.length, 2, "and narrows the reactions");
  eq(halfIndexed.energy, null, "while the grids are fetched whole");

  // A nuclide publishing none of the wanted MTs: the reaction schema alone, and
  // one grid nearest the form's temperature, because the loader requires the
  // section for a nuclide whose nuclide.arrow lists temperatures.
  const inert = planNuclide(version, new Set([200]), 294);
  eq(inert.temperatures.join(","), "294K", "with no wanted MT published the grid decides the label");
  eq(inert.reactions.parts.length, 1, "the reactions are a schema-only plan");
  eq(inert.energy.parts.map((p) => p.off).join(","), "64,20128", "and one grid is fetched");

  // A plan no smaller than the file is no plan: the whole file asked for plainly
  // is one request rather than one plus a splice.
  const single = planNuclide({
    reaction_ranges: { schema: [0, 8], mts: { 16: { "294K": [8, 8] } } },
    energy_ranges: { schema: [0, 8], temperatures: { "294K": [8, 8] } },
  }, new Set([16]), 294);
  eq(single.reactions, null, "a plan covering the whole reactions file is fetched whole");
  eq(single.energy, null, "and so is one covering the whole grid file");
}

/// The presets' layout: five places in each of four blankets, then the two
/// emissions, and the group count of every structure spectra/data carries.
const BLANKETS = ["hcpb", "hcll", "wcll", "wccb"];
const PLACES = ["fw", "bz", "vv", "tf", "bio"];
const TOKAMAK = BLANKETS.flatMap((b) => PLACES.map((p) => `${b}-${p}`));
const EMISSIONS = ["dt-plasma", "dd-plasma"];
const DATA_STRUCTURES = {
  "XMAS-172": 172, "VITAMIN-J-175": 175, "SCALE-252": 252, "TRIPOLI-315": 315, "SHEM-361": 361,
  "LLNL-616": 616, "CCFE-709": 709, "SCALE-999": 999, "UKAEA-1102": 1102, "ECCO-1968": 1968,
};

/// One of spectra/data's files: its comment lines, its column names, and its
/// rows as numbers.
function readSpectraCsv(structure) {
  const lines = readFileSync(`spectra/data/${structure}.csv`, "utf8").split("\n").filter(Boolean);
  const [head, ...rows] = lines.filter((l) => !l.startsWith("#"));
  return {
    comments: lines.filter((l) => l.startsWith("#")),
    columns: head.split(","),
    rows: rows.map((r) => r.split(",").map(Number)),
  };
}

/// Check the spectrum presets and the data files, without a browser.
///
/// They are generated data (spectra/make_spectra.py), so what can go wrong is
/// what goes wrong with data: a file half-written, a preset copied over another,
/// a shape that is not one, a magnitude in the wrong place. The physics is the
/// generator's business and is not re-derived here; what is checked is that
/// the 22 are 22, each a shape on one structure, that the magnitudes fall the
/// way a shield makes them fall, that each place's spectrum has the character
/// it should (a hard first wall, a thermalised bioshield), and that the data
/// files agree with what the page carries.
function checkSpectra() {
  const keys = Object.keys(SPECTRA);
  eq(keys.join(","), [...TOKAMAK, ...EMISSIONS].join(","),
    "22 spectrum presets: five places in each of four blankets, then the two emissions");
  eq([...new Set(keys.map((k) => SPECTRA[k].structure))].join(","), "CCFE-709", "all on one structure");
  eq([...new Set(keys.map((k) => SPECTRA[k].values.length))].join(","), "709", "one value per group");
  let shapes = 0;
  for (const key of keys) {
    const { values, label, description, group } = SPECTRA[key];
    const sum = values.reduce((n, v) => n + v, 0);
    if (Math.abs(sum - 1) > 1e-3) fail(`${key} sums to ${sum}, not one`);
    else if (values.some((v) => !(v >= 0))) fail(`${key} has a negative or missing value`);
    else if (!label || !description || !group) fail(`${key} has no label, description or group`);
    else shapes++;
  }
  eq(shapes, keys.length, "every preset is a non-negative shape summing to one, labelled and grouped");
  eq(new Set(keys.map((k) => SPECTRA[k].label)).size, keys.length, "with distinct labels");

  // A copy of one spectrum under two names passes everything above.
  const fingerprint = (k) => SPECTRA[k].values.map((v) => v.toExponential(3)).join();
  eq(new Set(keys.map(fingerprint)).size, keys.length, "no two presets are the same spectrum");

  // The magnitudes. The tokamak presets carry their total at full power; the
  // emissions are shapes and carry none. The source is the fusion power over
  // the energy of a D-T reaction.
  eq(TOKAMAK.filter((k) => Number.isFinite(SPECTRA[k].flux) && SPECTRA[k].flux > 0).length, TOKAMAK.length,
    "every tokamak preset has a finite positive full-power flux");
  eq(EMISSIONS.every((k) => SPECTRA[k].flux === null), true, "and the emissions have none");
  // How well each magnitude is known, and whether the page can say so: every
  // tokamak preset carries a relative uncertainty, its description quotes it,
  // and one short of its statistics gate says why, in `shortOfGate` and in the
  // description both.
  let quoted = 0;
  for (const key of TOKAMAK) {
    const { fluxRelErr, shortOfGate, description } = SPECTRA[key];
    const percent = `+/- ${Number((100 * fluxRelErr).toPrecision(2))}%`;
    if (!(fluxRelErr > 0 && fluxRelErr < 1)) fail(`${key}: fluxRelErr is ${fluxRelErr}`);
    else if (!description.includes(percent)) fail(`${key}: the description does not quote ${percent}`);
    else if (shortOfGate !== null && !(typeof shortOfGate === "string" && description.includes(shortOfGate))) fail(`${key}: shortOfGate is ${shortOfGate}`);
    else if (shortOfGate === null && /Short of its statistics gate/.test(description)) fail(`${key}: short of its gate in its description but not flagged`);
    else quoted++;
  }
  eq(quoted, TOKAMAK.length, "every tokamak preset has an uncertainty its description quotes, and says when it is short of its gate");
  eq(EMISSIONS.every((k) => SPECTRA[k].fluxRelErr === null && SPECTRA[k].shortOfGate === null), true,
    "and the emissions have neither");
  const rate = SOURCE.fusionPowerMW * 1e6 / (17.589e6 * 1.602176634e-19);
  eq(Math.abs(SOURCE.neutronsPerSecond / rate - 1) < 1e-3, true,
    `the source: ${SOURCE.neutronsPerSecond.toExponential(3)} n/s at ${SOURCE.fusionPowerMW} MW`);
  // A shield is what makes the flux fall: first wall, breeder zone, vessel in
  // that order, and both the coil and the bioshield behind the vessel. The coil
  // and the bioshield are not ordered against each other: the bioshield is
  // reached through the outboard side, which has no coil in the way.
  for (const blanket of BLANKETS) {
    const f = (p) => SPECTRA[`${blanket}-${p}`].flux;
    eq(f("fw") > f("bz") && f("bz") > f("vv") && f("vv") > f("tf") && f("vv") > f("bio"), true,
      `${blanket}: fw > bz > vv, and vv above tf and bio (${PLACES.map((p) => f(p).toExponential(1)).join(", ")})`);
    eq(f("fw") > 1e14 && f("fw") < 2e15, true, `${blanket}: a first-wall flux a DEMO has (${f("fw").toExponential(2)} n/cm2/s)`);
  }

  // Where the mass sits, by energy, read off the data file's boundaries. A
  // first wall sees mostly fast neutrons and almost no thermal ones; a concrete
  // wall twenty metres out sees a thermalised spectrum.
  const page = readSpectraCsv("CCFE-709");
  const lower = page.rows.map((r) => r[1]);
  const upper = page.rows.map((r) => r[2]);
  const share = (key, keep) => SPECTRA[key].values.reduce((n, v, g) => n + (keep(g) ? v : 0), 0);
  const thermal = (key) => share(key, (g) => upper[g] <= 0.625);
  const fast = (key) => share(key, (g) => lower[g] >= 1e5);
  for (const blanket of BLANKETS) {
    eq(fast(`${blanket}-fw`) > 0.5 && thermal(`${blanket}-fw`) < 0.05, true,
      `${blanket}: the first wall is hard (${(100 * fast(`${blanket}-fw`)).toFixed(0)}% above 0.1 MeV, ` +
      `${(100 * thermal(`${blanket}-fw`)).toFixed(1)}% thermal)`);
    eq(thermal(`${blanket}-bio`) > 0.3, true,
      `${blanket}: the bioshield is thermalised (${(100 * thermal(`${blanket}-bio`)).toFixed(0)}% under 0.625 eV)`);
  }

  // The groups ascend in energy, so the D-T emission peaks in a higher group
  // than the D-D one, and both are narrow: a Gaussian a few hundred keV wide
  // covers a handful of the 709 groups. A first wall's spectrum is the same
  // source after the blanket behind it has scattered it back, so it is spread
  // over hundreds of groups and still carries the uncollided source: the group
  // the D-T emission peaks in holds a good percent of it. A breeder zone's is
  // spread across the structure too.
  const argmax = (k) => SPECTRA[k].values.indexOf(Math.max(...SPECTRA[k].values));
  const populated = (k) => SPECTRA[k].values.filter((v) => v > 1e-6).length;
  const sourceGroup = argmax("dt-plasma");
  eq(sourceGroup > argmax("dd-plasma"), true, "the D-T emission peaks above the D-D one");
  eq(populated("dt-plasma") < 40 && populated("dd-plasma") < 40, true, "the emissions are narrow");
  for (const blanket of BLANKETS) {
    eq(populated(`${blanket}-fw`) > 250 && populated(`${blanket}-bz`) > 250, true,
      `${blanket}: the first wall and the breeder zone are spread across the structure`);
    eq(SPECTRA[`${blanket}-fw`].values[sourceGroup] > 0.01, true, `${blanket}: the first wall carries the uncollided source`);
  }

  // The data files. Each is the same runs on its own structure, so the page's
  // file and the page's presets have to agree: normalised, every CCFE-709
  // column is the preset, to the four figures both are written to and then
  // some.
  let agree = 0;
  for (const key of TOKAMAK) {
    const column = page.columns.indexOf(key);
    if (column < 0 || page.columns[column + 1] !== `${key}_rel_err`) {
      fail(`spectra/data/CCFE-709.csv has no ${key} and ${key}_rel_err columns`);
      continue;
    }
    const values = page.rows.map((r) => r[column]);
    const total = values.reduce((n, v) => n + v, 0);
    const preset = SPECTRA[key].values;
    const off = values.findIndex((v, g) => {
      const a = v / total;
      const b = preset[g];
      return a === 0 || b === 0 ? a !== b : Math.abs(a / b - 1) > 5e-4;
    });
    if (off >= 0) fail(`${key}: spectra/data/CCFE-709.csv's group ${off + 1} is ${values[off] / total} normalised, the preset ${preset[off]}`);
    else if (Math.abs(total / SPECTRA[key].flux - 1) > 5e-4) fail(`${key}: the file's total ${total} against the preset's ${SPECTRA[key].flux}`);
    else agree++;
  }
  eq(agree, TOKAMAK.length, "spectra/data/CCFE-709.csv, normalised, is every tokamak preset to four figures, and its total the flux");
  const wanted = [...TOKAMAK.flatMap((k) => [k, `${k}_rel_err`]), ...EMISSIONS];
  let files = 0;
  for (const [structure, groups] of Object.entries(DATA_STRUCTURES)) {
    const file = readSpectraCsv(structure);
    const contiguous = file.rows.every((r, g) => r[0] === g + 1 && r[1] < r[2] && (g === 0 || r[1] === file.rows[g - 1][2]));
    const emissions = EMISSIONS.every((k) => {
      const column = file.columns.indexOf(k);
      return Math.abs(file.rows.reduce((n, r) => n + r[column], 0) - 1) < 1e-3;
    });
    const provenance = file.comments.some((l) => /yamc-core \d+\.\d+\.\d+/.test(l) && /release/.test(l));
    if (file.rows.length !== groups) fail(`spectra/data/${structure}.csv has ${file.rows.length} rows for ${groups} groups`);
    else if (file.columns.slice(3).join(",") !== wanted.join(",")) fail(`spectra/data/${structure}.csv's columns are ${file.columns.join(",")}`);
    else if (!contiguous) fail(`spectra/data/${structure}.csv's groups are not numbered, ascending and contiguous`);
    else if (!emissions) fail(`spectra/data/${structure}.csv's emissions do not sum to one`);
    else if (!provenance) fail(`spectra/data/${structure}.csv does not say which yamc-core and data release made it`);
    else files++;
  }
  eq(files, Object.keys(DATA_STRUCTURES).length, "spectra/data has every structure, a row per group, every preset with its error, and its provenance");
}

/// Check the schedules the page builds and the scenario buttons write, without
/// a browser, with durations converted by the solver's own
/// `durationToSeconds`, which is what a run uses.
/// The download store the form and the Python tab share: what it holds is
/// answered from it, only the gaps go to the network, and every answer has the
/// shape a direct fetch would, multi-range bodies included.
async function checkByteStore() {
  const file = Uint8Array.from({ length: 5000 }, (_, i) => (i * 7 + 3) % 251);
  const network = [];
  // A fake origin that serves `file` as R2 does: 200 whole, 206 for one range,
  // 206 multipart/byteranges for several.
  const origin = async (url, { headers = {} } = {}) => {
    network.push(headers.Range || null);
    const ranges = parseRange(headers.Range || null);
    const body = ranges == null ? file
      : ranges.length === 1 ? file.slice(ranges[0][0], ranges[0][1] + 1)
      : buildByteranges(ranges.map(([a, b]) => [a, file.slice(a, b + 1)]), "R2BOUNDARY");
    return { ok: true, status: ranges == null ? 200 : 206, arrayBuffer: async () => body.slice().buffer };
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const url = "https://yamc-data.xsplot.com/lib/rel/neutron/Fe56.arrow/reactions.arrow";

  eq(JSON.stringify(parseRange("bytes=64-767,1000-1999")), "[[64,767],[1000,1999]]", "a Range header reads as its spans");
  eq(parseRange(null), null, "no header is the whole object");
  const parts = parseByteranges(buildByteranges([[10, file.slice(10, 20)], [300, file.slice(300, 450)]]));
  eq(parts && parts.length === 2 && parts[0][0] === 10 && same(parts[1][1], file.slice(300, 450)), true,
    "a multipart/byteranges body built here reads back");

  // The form first: two narrow slices, the way ranges.js asks.
  const store = new ByteStore();
  for (const [a, b] of [[100, 199], [1000, 1499]]) {
    const r = await sharedFetch(store, url, `bytes=${a}-${b}`, { fetchImpl: origin });
    eq(r.status === 206 && same(r.body, file.slice(a, b + 1)), true, `the form's slice ${a}-${b} arrives as asked`);
  }
  // Then the wheel: one wide block around both, and one beyond them, at once.
  network.length = 0;
  const wide = await sharedFetch(store, url, "bytes=64-1599,4000-4099", { fetchImpl: origin });
  eq(JSON.stringify(network), JSON.stringify(["bytes=64-99,200-999,1500-1599,4000-4099"]),
    "the wheel's wider request asks the network only for the gaps");
  const answer = parseByteranges(wide.body);
  eq(wide.status === 206 && answer && answer.length === 2 && same(answer[0][1], file.slice(64, 1600))
    && same(answer[1][1], file.slice(4000, 4100)), true, "and is answered as one multipart body, in the bytes asked for");
  eq(wide.reused, 600, "counting the 600 bytes the form had fetched as reused");

  // Again, and from either side: nothing more goes to the network.
  network.length = 0;
  const again = await sharedFetch(store, url, "bytes=500-599", { fetchImpl: origin });
  eq(network.length === 0 && same(again.body, file.slice(500, 600)), true, "a slice inside what is held is not fetched again");

  // Whole files: held once, then answered whole or in slices.
  const whole = "https://yamc-data.xsplot.com/lib/rel/transmutation/decay.arrow/nuclides.arrow";
  network.length = 0;
  await sharedFetch(store, whole, null, { fetchImpl: origin });
  const second = await sharedFetch(store, whole, null, { fetchImpl: origin });
  const slice = await sharedFetch(store, whole, "bytes=10-19", { fetchImpl: origin });
  eq(network.length === 1 && second.status === 200 && same(second.body, file) && slice.status === 206 && same(slice.body, file.slice(10, 20)),
    true, "a whole file is fetched once, then answered whole or as a slice");

  // latest.json changes: it always goes to the network.
  network.length = 0;
  const pointer = "https://yamc-data.xsplot.com/lib/latest.json?release-check=0123";
  await sharedFetch(store, pointer, null, { fetchImpl: origin });
  await sharedFetch(store, pointer, null, { fetchImpl: origin });
  eq(network.length, 2, "a URL with a query (latest.json) is never answered from the store");

  // An answer is a copy: the caller may transfer or change it.
  const copy = await sharedFetch(store, whole, null, { fetchImpl: origin });
  copy.body[0] ^= 0xff;
  eq((await sharedFetch(store, whole, null, { fetchImpl: origin })).body[0], file[0], "and handing out a copy leaves the store as it was");

  // Bounded: past its limit the files held longest are dropped.
  const small = new ByteStore(3000);
  small.putWhole("https://x/a", file.slice(0, 2000));
  small.putWhole("https://x/b", file.slice(0, 2000));
  eq(small.whole("https://x/a") == null && small.whole("https://x/b") != null && small.size === 2000, true,
    "past its limit the store drops what it held longest");

  // An origin that drops the Range header answers whole: held as the whole file.
  const stripping = async () => ({ ok: true, status: 200, arrayBuffer: async () => file.slice().buffer });
  const fresh = new ByteStore();
  const r = await sharedFetch(fresh, url, "bytes=5-9", { fetchImpl: stripping });
  eq(r.status === 206 && same(r.body, file.slice(5, 10)) && fresh.whole(url) != null, true,
    "a Range dropped on the way is held as the whole file and still answered as the slice asked for");

  // Failures: an origin that fails the first `n` tries in the given way, then
  // answers as R2 does. No waiting between tries here.
  const sleep = async () => {};
  const flaky = (n, how) => {
    let tries = 0;
    const fetchImpl = async (target, init) => {
      tries++;
      if (tries <= n) {
        if (how === "throw") throw new TypeError("Failed to fetch");
        if (how === "body") return { ok: true, status: 206, arrayBuffer: async () => { throw new TypeError("Failed to fetch"); } };
        return { ok: false, status: how, arrayBuffer: async () => new ArrayBuffer(0) };
      }
      return origin(target, init);
    };
    return { fetchImpl, tries: () => tries };
  };
  for (const how of ["throw", "body", 503, 429]) {
    const o = flaky(2, how);
    const got = await sharedFetch(new ByteStore(), url, "bytes=100-199", { fetchImpl: o.fetchImpl, sleep });
    eq(got.status === 206 && same(got.body, file.slice(100, 200)) && o.tries() === 3, true,
      `a request that fails twice (${typeof how === "number" ? `HTTP ${how}` : how === "body" ? "the body cut off" : "no answer"}) is asked again and arrives`);
  }
  const gone = flaky(Infinity, 404);
  const missing = await sharedFetch(new ByteStore(), url, "bytes=100-199", { fetchImpl: gone.fetchImpl, sleep });
  eq(missing.status === 404 && missing.body === null && gone.tries() === 1, true, "a 404 is an answer, asked once");
  const down = flaky(Infinity, 503);
  const failed = await sharedFetch(new ByteStore(), url, "bytes=100-199", { fetchImpl: down.fetchImpl, sleep });
  eq(failed.status === 503 && failed.body === null && down.tries() === 4, true, "a 503 that persists is given back after four tries");
  const cut = flaky(Infinity, "body");
  const thrown = await fetchBytes(cut.fetchImpl, url, {}, { sleep }).then(() => null, (e) => e);
  eq(thrown instanceof TypeError && cut.tries() === 4, true, "a body cut off every time throws after four tries");
  eq([0, 408, 429, 500, 503].every(retryable) && ![200, 206, 400, 403, 404, 416].some(retryable), true,
    "what is retried: no answer, 408, 429 and 5xx");

  // Kept across a reload: a fresh store, as a reloaded page has, with the
  // ranges the last page fetched in a persistent cache, fetches nothing again.
  const kept = new Map();
  const persist = {
    get: async (u, [a, b]) => kept.get(`${u} ${a}-${b}`) || null,
    put: (u, [a, b], bytes) => kept.set(`${u} ${a}-${b}`, bytes),
  };
  network.length = 0;
  const first = await sharedFetch(new ByteStore(), url, "bytes=64-1599,4000-4099", { fetchImpl: origin, persist });
  eq(network.length === 1 && kept.size === 2, true, "ranges fetched are kept, one entry each");
  network.length = 0;
  const reloaded = await sharedFetch(new ByteStore(), url, "bytes=64-1599,4000-4099", { fetchImpl: origin, persist });
  eq(network.length === 0 && same(reloaded.body, first.body) && reloaded.reused === 1636 && reloaded.fetched === 0, true,
    "and after a reload are answered from there, counted as reused, with nothing fetched");
  network.length = 0;
  const wider = await sharedFetch(new ByteStore(), url, "bytes=64-1599,2000-2099", { fetchImpl: origin, persist });
  eq(JSON.stringify(network) === JSON.stringify(["bytes=2000-2099"]) && same(parseByteranges(wider.body)[1][1], file.slice(2000, 2100)), true,
    "a request partly kept fetches only the rest");
  kept.set(`${url} 4000-4099`, file.slice(0, 10));
  network.length = 0;
  const short = await sharedFetch(new ByteStore(), url, "bytes=4000-4099", { fetchImpl: origin, persist });
  eq(network.length === 1 && same(short.body, file.slice(4000, 4100)), true, "an entry of the wrong length is not trusted");
  eq(cachePersist(), null, "with no Cache Storage (a page from a file, or here) nothing is kept");

  // Pruning, against a stand-in for Cache Storage.
  const old = "https://o/lib/r1/neutron/Fe56.arrow/s?bytes=0-9";
  const entries = new Set([old, "https://o/lib/r2/neutron/Fe56.arrow/s?bytes=0-9", "https://o/lib-b/r1/neutron/H1.arrow/s?bytes=0-9"]);
  globalThis.caches = {
    open: async () => ({ keys: async () => [...entries].map((u) => ({ url: u })), delete: async (k) => entries.delete(k) }),
  };
  try {
    const pruning = cachePersist("test");
    pruning.prune("https://o/lib/", "https://o/lib/r2/");
    await new Promise((r) => setTimeout(r, 10));
    eq([...entries].join(" "), "https://o/lib/r2/neutron/Fe56.arrow/s?bytes=0-9 https://o/lib-b/r1/neutron/H1.arrow/s?bytes=0-9",
      "pruning drops the library's other releases, and keeps its current one and other libraries");
    entries.add(old);
    pruning.prune("https://o/lib/", "https://o/lib/r2/");
    await new Promise((r) => setTimeout(r, 10));
    eq(entries.has(old), true, "once per library a page");
  } finally {
    delete globalThis.caches;
  }
}

function checkSchedules() {
  initSync({ module: readFileSync(new URL("../../crates/yani-wasm/pkg/yani_wasm_bg.wasm", import.meta.url)) });
  const seconds = (step) => durationToSeconds(step.value, step.unit);
  const year = durationToSeconds(1, "a");
  eq(Math.abs(year / UNIT_SECONDS.a - 1) < 1e-12, true, "the page's year is the solver's");
  eq(Object.keys(SCENARIOS).join(","), "one-year,five-years-80", "two scenarios");

  const one = scenarioSchedule("one-year", 1e14);
  eq(JSON.stringify(one[0]), JSON.stringify({ kind: "pulse", rate: 1e14, value: 1, unit: "a" }),
    "one year: a pulse of a year at the rate given");
  eq(one.slice(1).filter((s) => s.kind === "cooldown").length, 10, "then ten cooling steps");

  const rate = 3.74e14;
  const five = scenarioSchedule("five-years-80", rate);
  const last = five.findLastIndex((s) => s.kind === "pulse");
  const pulses = five.filter((s) => s.kind === "pulse");
  const breaks = five.slice(0, last).filter((s) => s.kind === "cooldown");
  const cooling = five.slice(last + 1);
  eq(pulses.length === 5 && pulses.every((s) => s.rate === rate && s.value === 0.8 && s.unit === "a"), true,
    "five years at 80%: five pulses of 0.8 a at the rate given");
  eq(breaks.length === 4 && breaks.every((s) => s.value === 0.2 && s.unit === "a") && five[0].kind === "pulse", true,
    "with four breaks of 0.2 a between them");
  eq(cooling.length === 12 && cooling.every((s) => s.kind === "cooldown"), true, "then twelve cooling steps");
  eq(five.length, 21, "21 rows in all");
  const fullPower = pulses.reduce((n, s) => n + seconds(s), 0) / year;
  const shutdown = five.slice(0, last + 1).reduce((n, s) => n + seconds(s), 0) / year;
  if (Math.abs(fullPower - 4) < 1e-9 && Math.abs(shutdown - 4.8) < 1e-9) {
    ok(`by the solver's durations, ${fullPower.toFixed(1)} full-power years, shut down at ${shutdown.toFixed(1)} a`);
  } else {
    fail(`the five-year scenario is ${fullPower} full-power years, shut down at ${shutdown} a`);
  }
  const cumulative = [];
  for (const step of cooling) cumulative.push((cumulative.at(-1) || 0) + seconds(step));
  const ratios = cumulative.slice(1).map((t, i) => t / cumulative[i]);
  if (Math.abs(cumulative[0] - 1) < 1e-9 && Math.abs(cumulative.at(-1) / (100 * year) - 1) < 0.01
      && ratios.every((r) => Math.abs(r / ratios[0] - 1) < 0.03)) {
    ok(`and its cooling runs log-evenly from 1 s to 100 a (ratio ${ratios[0].toFixed(2)} per step)`);
  } else {
    fail(`the five-year cooling times are ${cumulative.map((t) => t.toExponential(2)).join(", ")} s`);
  }
  threw("an unknown scenario", () => scenarioSchedule("ten-years", 1e14));

  // The fluence line: flux times irradiation time, the pulses only.
  const yearOne = scheduleFluence(scenarioSchedule("one-year", 3.755e14));
  eq(Math.abs(yearOne.fluence / (3.755e14 * year) - 1) < 1e-12, true,
    `a year at 3.755e14 is ${yearOne.fluence.toExponential(3)} n/cm2`);
  eq(yearOne.meanFlux, 3.755e14, "at its one rate");
  const fiveYears = scheduleFluence(five);
  eq(Math.abs(fiveYears.fluence / (4 * rate * year) - 1) < 1e-9 && Math.abs(fiveYears.seconds / (4 * year) - 1) < 1e-9, true,
    "five years at 80% is four full-power years of fluence, breaks left out");
  const mixed = scheduleFluence([
    { kind: "pulse", rate: 1e14, value: 1, unit: "a" },
    { kind: "cooldown", value: 1, unit: "d" },
    { kind: "pulse", rate: 3e14, value: 1, unit: "a" },
  ]);
  eq(mixed.meanFlux, 2e14, "two pulses average their flux over the time irradiating");
  eq(JSON.stringify(scheduleFluence([{ kind: "cooldown", value: 1, unit: "d" }])),
    JSON.stringify({ fluence: 0, seconds: 0, meanFlux: 0 }), "a schedule without pulses has no fluence");
  eq([formatDuration(year), formatDuration(4 * year), formatDuration(36.5 * 86400)].join(", "), "1 a, 4 a, 36.5 d",
    "irradiation times read in the largest unit they fill");
}

/// Check the decay charts' units, without a browser: that the page asks the
/// solver for a factor per offered unit and files the answers by chart, and,
/// where the solver converts units, that it accepts every unit
/// offered and gives the factors a hand calculation does.
function checkUnits() {
  const wanted = wantedFactors();
  const offered = Object.values(UNITS).reduce((n, u) => n + u.offered.length, 0);
  eq(wanted.length, offered, "a factor asked for per offered unit");
  eq(Object.entries(UNITS).every(([, u]) => u.offered[0] === u.native), true, "each chart's list opens on the solver's own unit");
  const table = factorTable(wanted, wanted.map((_, i) => i));
  eq(table["plot-heat"]["W/kg"], wanted.findIndex((w) => w.id === "plot-heat" && w.units === "W/kg"), "answers are filed by chart and unit");
  eq(unitLabel("uGy/h"), "µGy/h", "micro shown as µ");
  eq(Object.entries(UNITS).map(([id, u]) => `${id}:${u.defaults[0]}`).join(" "),
    "plot-activity:Bq/kg plot-heat:W/kg plot-dose:Gy/h", "activity and heat open per kg, the dose in Gy/h");
  eq(Object.entries(UNITS).every(([, u]) => u.defaults.at(-1) === u.native && u.defaults.every((d) => u.offered.includes(d))), true,
    "and fall back through offered units to the solver's own");
  eq(["Bq", "TBq", "W", "Bq/kg", "W/cm3"].map((u) => isTotal(u.startsWith("W") ? "plot-heat" : "plot-activity", u)).join(","),
    "true,true,true,false,false", "Bq, TBq and W are totals, per kg and per cm3 are not");
  eq(isTotal("plot-dose", "Gy/h"), false, "nor is a dose rate");
  eq(amountLabel({ name: "Iron", volume: 1000, density: 7.874, density_units: "g/cm3" }), "1000 cm³ / 7.87 kg of Iron",
    "a total is labelled with the volume, mass and material");
  eq(amountLabel({ name: null, volume: 1000, density: 7874, density_units: "kg/m3" }), "1000 cm³ / 7.87 kg", "without a name if it has none");
  eq(amountLabel({ name: null, volume: 2, density: 0.08, density_units: "atom/barn-cm" }), "2 cm³", "and without a mass if it has no mass density");

  initSync({ module: readFileSync(new URL("../../crates/yani-wasm/pkg/yani_wasm_bg.wasm", import.meta.url)) });
  if (typeof glue.YaniSession.prototype.totalToUnits !== "function" || typeof glue.convertUnits !== "function") {
    console.log("note  the solver predates totalToUnits and convertUnits: the unit selects offer only the solver's own units");
    return;
  }
  const session = new glue.YaniSession();
  session.libraryMaterial("pnnl", "Iron", 1000);
  const factorOf = ({ native, kind, units }) =>
    (kind === "rate" ? glue.convertUnits(native, units) : session.totalToUnits(native, units));
  const refused = wanted.filter((w) => {
    try {
      return !(factorOf(w) > 0);
    } catch {
      return true;
    }
  });
  eq(refused.map((w) => w.units).join(","), "", "the solver gives every offered unit for 1000 cm3 of iron");
  const near = (got, want) => Math.abs(got / want - 1) < 1e-12;
  const f = (id, units) => factorOf(wanted.find((w) => w.id === id && w.units === units));
  if (near(f("plot-activity", "Bq/kg"), 1 / 7.874) && near(f("plot-activity", "Bq/cm3"), 1e-3)
      && near(f("plot-activity", "Ci"), 1 / 3.7e10) && near(f("plot-heat", "MW/m3"), 1e-3)
      && near(f("plot-dose", "uGy/h"), 1e6) && near(f("plot-dose", "mGy/a"), 1e3 * 24 * 365.25)) {
    ok("and the factors a hand calculation gives: Bq/kg, Bq/cm3, Ci, MW/m3, µGy/h, mGy/a");
  } else {
    fail("a unit factor from the solver is not the hand calculation's");
  }
  session.free();
}

/// Check the handbook tables the decay charts switch to, without a browser.
function checkTables() {
  const day = UNIT_SECONDS.d;
  eq([0, 1, 8.8, 320, 5400, 3.7 * day, UNIT_SECONDS.a, 100 * UNIT_SECONDS.a].map(coolingLabel).join(", "),
    "0 s, 1 s, 8.8 s, 5.3 min, 1.5 h, 3.7 d, 1 a, 100 a", "cooling times read compactly");
  eq(SHARE_FLOOR, 1, "cells below 1% are blank");
  // A pulse that ends at shutdown, two cooling steps, and one step before
  // shutdown that is not a column. Mn56 leads at shutdown and is gone by the
  // end; Fe55 is there throughout; Mn53 only turns up at the end; Cr51 is
  // under the floor everywhere and gets no row.
  const perStep = [
    { Mn56: 99, Fe55: 1 },
    { Mn56: 50, Fe55: 40, Cr51: 0.5, Co58: 9.5 },
    { Mn56: 10, Fe55: 89.5, Cr51: 0.5 },
    { Fe55: 90, Mn53: 9.95, Cr51: 0.05 },
  ];
  const totals = perStep.map((s) => Object.values(s).reduce((n, v) => n + v, 0));
  const { columns, rows } = shareTable(perStep, totals, [-10, 0, 320, 100 * UNIT_SECONDS.a], 1e-3);
  eq(columns.map((c) => c.label).join(","), "0 s,5.3 min,100 a", "a column per step at and after shutdown");
  eq(columns.map((c) => c.total).join(","), "0.1,0.1,0.1", "and the totals in the chosen unit");
  eq(rows.map((r) => r.name).join(","), "Mn56,Fe55,Co58,Mn53", "rows in the order they first reach the floor, then by share");
  eq(JSON.stringify(rows[0].shares), JSON.stringify([50, 10, null]), "a nuclide gone below the floor is blank");
  eq(rows.some((r) => r.name === "Cr51"), false, "and one never above it has no row");
  eq(shareTable([{}], [0], [0], 1).rows.length, 0, "an empty step makes no rows");
}

/// Check the library table and what the page says to cite, without a browser.
///
/// Every library the page offers has to carry its credit: a dropdown entry
/// with no citation behind it is a library used without its evaluators being
/// named. The references are the library's (credits.rs), so this checks their shape
/// and the page's use of them, not their text.
function checkCitations() {
  const offered = Object.keys(LIBRARIES);
  eq(offered.filter((id) => !CREDITS[id]).join(",") || "none", "none", "libraries offered with no credit");
  eq(Object.keys(CREDITS).filter((id) => !LIBRARIES[id]).join(",") || "none", "none", "credits for libraries not offered");
  for (const [id, c] of Object.entries(CREDITS)) {
    const bad = c.references.filter((r) => (r.doi
      ? !/^10\.\d+\/\S+$/.test(r.doi)
      : !r.text.includes("processed for FISPACT-II by UKAEA")));
    eq(bad.length, 0, `${id}: every reference has a DOI, or is UKAEA's worded attribution`);
    const first = c.references.find((r) => r.doi);
    if (first) eq(c.short.includes(`doi:${first.doi}`), true, `${id}: the hover text cites its first DOI`);
    eq(citeTitle(id).startsWith(`${c.library}. `), true, `${id}: the hover text names the library`);
  }
  eq(LIBRARIES["ukfy-4.2"], undefined, "ukfy-4.2 is not offered (its fission yields are fetched whole)");
  eq(["ukdd-2012", "ukdd-2020"].every((id) => LIBRARIES[id].decay && !LIBRARIES[id].xs && !LIBRARIES[id].reactions
    && !LIBRARIES[id].fission_yields && !LIBRARIES[id].branching), true, "the UKAEA libraries are offered for decay data only");

  // The FISPACT-II setup: TENDL-2017 cross sections and network, UKAEA decay
  // data, and JEFF-4.0 fission yields standing in for UKFY.
  const mixed = { xs: "tendl-2017", reactions: "tendl-2017", decay: "ukdd-2012", fission_yields: "jeff-4.0", branching: "tendl-2017" };
  const cited = citations(mixed);
  eq(cited.map((c) => c.id).join(","), "tendl-2017,ukdd-2012,jeff-4.0", "one entry per library, in the order its parts are listed");
  eq(cited[0].parts.join(", "), "cross sections, reaction network, isomeric branching", "with the parts it supplies");
  eq(cited[2].references.map((r) => r.doi).join(","), "10.82555/trtwt-k2828", "JEFF-4.0 for fission yields cites only that data set");
  const jeff = citations({ xs: "jeff-4.0", reactions: "jeff-4.0", decay: "jeff-4.0", fission_yields: "jeff-4.0", branching: "jeff-4.0" });
  eq(jeff[0].references.length, 3, "JEFF-4.0 for everything cites its neutron, decay and fission yield data sets");
  eq(citations({ ...mixed, decay: "ukdd-2020" })[1].references.map((r) => r.doi).join(","),
    ",10.11484/jaea-data-code-2015-030", "ukdd-2020 cites JENDL/DDF-2015, as JAEA requires");
  eq(citations({ ...mixed, decay: "not-a-library" }).length, 2, "an unknown library is left out");

  const html = citeListHtml(mixed);
  eq(html.includes(`href="${doiUrl("10.1016/j.nds.2012.11.002")}"`), true, "the list links each DOI");
  eq(html.includes("&quot;Modern Nuclear Data Evaluation"), true, "and escapes the reference text");
  eq(/<li>decay_2012 data processed for FISPACT-II by UKAEA[^<]*<\/li>/.test(html), true, "a reference with no DOI is text, with no link");

  const lines = citePython(mixed).split("\n");
  eq(lines.every((l) => l.startsWith("#")), true, "the generated script's citations are all comments");
  eq(lines.length, 7, "one line per library and one per reference");
}

/// Check what gets handed to the solver, out of what came back.
///
/// The fetch answers in whatever order the network does, so this is where a
/// silent error would live: a span filed by arrival rather than by plan splices
/// a stream from the right bytes in the wrong order, and the loader reads that
/// without complaint. Every case is built with the spans deliberately out of
/// order for exactly that reason, and with both ranged files of one nuclide in
/// flight together, since a span of the grids filed under the reactions would
/// be the same silent error across files.
async function checkAssembly() {
  const { file, energyFile, version } = synthetic();
  const { reactions: plan, energy: grid } = planNuclide(version, new Set([16, 102, 103]), 294);
  const plans = new Map([["Fe56", new Map([["energy.arrow", grid], ["reactions.arrow", plan]])]]);
  const body = (i) => file.slice(plan.spans[i].off, plan.spans[i].off + plan.spans[i].len);
  const gridBody = (i) => energyFile.slice(grid.spans[i].off, grid.spans[i].off + grid.spans[i].len);
  const nuclideArrow = new Uint8Array([1, 2, 3]);

  // The jobs as loadCrossSections builds them, but with every second span
  // ahead of its first, which is what a slower first request looks like.
  const jobs = [
    { nuclide: "Fe56", file: "nuclide.arrow" },
    { nuclide: "Fe56", file: "energy.arrow", range: grid.spans[1], spanIndex: 1, status: 206 },
    { nuclide: "Fe56", file: "reactions.arrow", range: plan.spans[1], spanIndex: 1, status: 206 },
    { nuclide: "Fe56", file: "energy.arrow", range: grid.spans[0], spanIndex: 0, status: 206 },
    { nuclide: "Fe56", file: "reactions.arrow", range: plan.spans[0], spanIndex: 0, status: 206 },
  ];
  const arrived = [nuclideArrow, gridBody(1), body(1), gridBody(0), body(0)];

  const got = await assembleNuclideData(jobs, arrived, plans);
  eq(got.items.length, 3, "all three files are handed over");
  eq(got.missing.size, 0, "nothing is missing");
  eq(got.saved, (plan.full - plan.bytes) + (grid.full - grid.bytes), "the saving is both files less their spans");
  eq(got.stripped, false, "the ranges were honoured");

  const reactions = got.items.find((it) => it.file === "reactions.arrow").bytes;
  const wanted = spliceStream(plan.parts, plan.spans, [body(0), body(1)]);
  eq(reactions.length, wanted.length, "the spliced reactions are the expected length");
  eq(reactions.every((b, i) => b === wanted[i]), true,
     "spans out of order splice in plan order, not arrival order");
  const grids = got.items.find((it) => it.file === "energy.arrow").bytes;
  const wantedGrids = spliceStream(grid.parts, grid.spans, [gridBody(0), gridBody(1)]);
  eq(grids.every((b, i) => b === wantedGrids[i]) && grids.length === wantedGrids.length, true,
     "and the grids splice from their own spans, not the reactions'");

  // A span that never arrived. The nuclide has to be reported rather than given
  // a stream with a hole in it, whichever file the hole is in.
  const short = await assembleNuclideData(jobs, [nuclideArrow, gridBody(1), body(1), gridBody(0), undefined], plans);
  eq(short.items.some((it) => it.file === "reactions.arrow"), false, "a lost span hands over no stream");
  eq(short.items.some((it) => it.file === "energy.arrow"), true, "while the file that did arrive whole is handed over");
  eq(short.missing.has("Fe56"), true, "and the nuclide is reported missing");
  const noGrid = await assembleNuclideData(jobs, [nuclideArrow, undefined, body(1), gridBody(0), body(0)], plans);
  eq(noGrid.missing.has("Fe56"), true, "a lost span of the grids reports the nuclide too");

  // A proxy that stripped the header: 200 with the whole object rather than 206
  // with the slice. The body is the file, so it is used as the file.
  const stripped = await assembleNuclideData(
    [jobs[0], jobs[1], { ...jobs[2], status: 200 }, jobs[3], { ...jobs[4], status: 200 }],
    [nuclideArrow, gridBody(1), file, gridBody(0), file], plans);
  eq(stripped.stripped, true, "a 200 answer to a range is noticed");
  eq(stripped.items.find((it) => it.file === "reactions.arrow").bytes.length, file.length,
     "and the whole object is handed over as the file");
  eq(stripped.items.find((it) => it.file === "energy.arrow").bytes.length, wantedGrids.length,
     "while the file whose ranges were honoured is still spliced");
  eq(stripped.saved, grid.full - grid.bytes, "with only that file's saving claimed");
  eq(stripped.missing.size, 0, "and the nuclide is not reported missing");

  // A nuclide with no plan at all, which is what a library without an index
  // gives: every file passes straight through, and a 404 on any reports it.
  const plainJobs = [
    { nuclide: "Li6", file: "nuclide.arrow" },
    { nuclide: "Li6", file: "energy.arrow" },
    { nuclide: "Li6", file: "reactions.arrow" },
  ];
  const plain = await assembleNuclideData(plainJobs, [nuclideArrow, nuclideArrow, nuclideArrow], new Map());
  eq(plain.items.length, 3, "an unplanned nuclide hands over every file");
  eq(plain.saved, 0, "and saves nothing");
  // A 404 on the grids reports the nuclide too: the solver refuses a load with no
  // energy.arrow, so handing over the other two would fail later and less
  // clearly.
  const noGrids = await assembleNuclideData(plainJobs, [nuclideArrow, undefined, nuclideArrow], new Map());
  eq(noGrids.missing.has("Li6"), true, "a 404 on energy.arrow reports the nuclide");
  const gap = await assembleNuclideData(plainJobs, [nuclideArrow, nuclideArrow, undefined], new Map());
  eq(gap.missing.has("Li6"), true, "a 404 on the whole-file path reports the nuclide");
}

/// Check the sha256 checks: the per-batch hashes a byte-range index can carry,
/// and the release pointer, manifest and whole
/// files. No browser and no network; WebCrypto is Node's.
async function checkHashes() {
  const { file, energyFile, version } = synthetic();
  const hashed = structuredClone(version);
  const add = async (entry, body) => entry.push(await sha256Hex(body.subarray(entry[0], entry[0] + entry[1])));
  await add(hashed.reaction_ranges.schema, file);
  for (const byTemperature of Object.values(hashed.reaction_ranges.mts)) {
    for (const entry of Object.values(byTemperature)) await add(entry, file);
  }
  await add(hashed.energy_ranges.schema, energyFile);
  for (const entry of Object.values(hashed.energy_ranges.temperatures)) await add(entry, energyFile);

  const index = reactionRanges(hashed);
  eq(index !== null && /^[0-9a-f]{64}$/.test(index.mts.get(16).get("294K").sha256), true,
     "a range index entry of [offset, length, sha256] is read with its hash");
  eq(reactionRanges(version).mts.get(16).get("294K").sha256, undefined, "and one of [offset, length] without");
  const badHash = structuredClone(hashed);
  badHash.reaction_ranges.mts[16]["294K"][2] = "not a hash";
  eq(reactionRanges(badHash), null, "a third element that is not a sha256 makes the index unusable");
  const four = structuredClone(hashed);
  four.reaction_ranges.mts[16]["294K"].push(0);
  eq(reactionRanges(four), null, "and so does a fourth element");

  const wanted = new Set([16, 102, 103]);
  const { reactions: plan, energy: grid } = planNuclide(hashed, wanted, 294);
  const plain = planNuclide(version, wanted, 294);
  eq(JSON.stringify(plan.spans), JSON.stringify(plain.reactions.spans), "the hashes change no span asked for");
  const plans = new Map([["Fe56", new Map([["energy.arrow", grid], ["reactions.arrow", plan]])]]);
  const slice = (bytes, s) => bytes.slice(s.off, s.off + s.len);
  const jobs = [
    ...grid.spans.map((range, spanIndex) => ({ nuclide: "Fe56", file: "energy.arrow", range, spanIndex, status: 206 })),
    ...plan.spans.map((range, spanIndex) => ({ nuclide: "Fe56", file: "reactions.arrow", range, spanIndex, status: 206 })),
  ];
  const bodies = [...grid.spans.map((sp) => slice(energyFile, sp)), ...plan.spans.map((sp) => slice(file, sp))];
  const got = await assembleNuclideData(jobs, bodies, plans);
  eq(got.checked, plan.parts.length + grid.parts.length, "every batch fetched by range is checked against its sha256");
  eq(got.items.length, 2, "and the checked streams are handed over");
  const unhashed = await assembleNuclideData(jobs, bodies,
    new Map([["Fe56", new Map([["energy.arrow", plain.energy], ["reactions.arrow", plain.reactions]])]]));
  eq(unhashed.checked, 0, "an index without hashes checks nothing and still splices");

  // One byte flipped inside a wanted batch, which the splice would hand over
  // without complaint since the framing still walks.
  const damaged = bodies.map((b) => b.slice());
  const part = plan.parts[1];
  const span = plan.spans.findIndex((sp) => part.off >= sp.off && part.off + part.len <= sp.off + sp.len);
  damaged[grid.spans.length + span][part.off - plan.spans[span].off] ^= 0xff;
  try {
    await assembleNuclideData(jobs, damaged, plans);
    fail("a batch that differs from its sha256 was spliced");
  } catch (e) {
    if (/do not match the sha256/.test(e.message)) ok(`a batch that differs from its sha256 is refused: ${e.message}`);
    else fail(`a damaged batch threw something else: ${e.message}`);
  }
  eq(await checkParts(plan, plan.spans.map((sp) => slice(file, sp)), "Fe56"), plan.parts.length, "checkParts counts what it checked");

  // The pointer is asked for at its own path, with a query naming the
  // one-hour window the request is made in: one URL for the whole window,
  // which the CDN edge can answer for all but the first request, and another
  // for the next, so no copy the edge kept from an earlier window answers.
  // The browser run below checks that the page's requests are these.
  const windowMs = POINTER_WINDOW_SECONDS * 1000;
  const opens = 499000 * windowMs;
  const pointerUrl = new URL(latestUrl(ORIGIN, "endf-b8.1", opens));
  eq(`${pointerUrl.origin}${pointerUrl.pathname}`, `${ORIGIN}/endf-b8.1/latest.json`, "latest.json is asked for at the pointer's path");
  eq(pointerUrl.search, "?release-check=499000", "with a release-check query naming the window");
  eq(latestUrl(ORIGIN, "endf-b8.1", opens + windowMs - 1), pointerUrl.href, "the same URL until the window closes");
  eq(new URL(latestUrl(ORIGIN, "endf-b8.1", opens + windowMs)).search, "?release-check=499001", "and another in the next window");
  eq(new URL(latestUrl(ORIGIN, "endf-b8.1", opens - 1)).search, "?release-check=498999", "as in the one before");
  const windowNow = () => Math.floor(Date.now() / windowMs);
  const asked = [windowNow(), Number(new URL(latestUrl(ORIGIN, "endf-b8.1")).searchParams.get("release-check")), windowNow()];
  if (asked[0] <= asked[1] && asked[1] <= asked[2]) ok("with no time given, the window is the clock's");
  else fail(`with no time given latestUrl named window ${asked[1]}, and the clock was in ${asked[0]} to ${asked[2]}`);

  // The release pointer and manifest, the way the origin publishes them.
  const manifestBytes = new TextEncoder().encode(JSON.stringify({
    keyword: "endf-b8.1", release: "r1", format_version: 3,
    files: [{ path: "neutron/Fe56.arrow/reactions.arrow", bytes: file.length, sha256: await sha256Hex(file) }],
  }));
  const pointer = {
    keyword: "endf-b8.1", release: "r1", format_version: 3, manifest: "r1/manifest.json",
    manifest_bytes: manifestBytes.length, manifest_sha256: await sha256Hex(manifestBytes),
  };
  const latest = parseLatest(JSON.stringify(pointer), "endf-b8.1");
  eq(latest.release, "r1", "latest.json is read for its release");
  threw("a release in a format this solver does not read",
    () => parseLatest(JSON.stringify({ ...pointer, format_version: FORMAT_VERSION + 1 }), "endf-b8.1"));
  threw("a latest.json without a manifest", () => parseLatest(JSON.stringify({ ...pointer, manifest: undefined }), "endf-b8.1"));
  const files = await parseManifest(manifestBytes, latest, "endf-b8.1");
  eq(files.get("neutron/Fe56.arrow/reactions.arrow").bytes, file.length, "the manifest is indexed by path");
  const refused = async (what, promise) => {
    try {
      await promise;
      fail(`${what}: accepted`);
    } catch {
      ok(`${what}: refused`);
    }
  };
  await refused("a manifest that is not the one latest.json names",
    parseManifest(manifestBytes, { ...latest, manifest_sha256: "0".repeat(64) }, "endf-b8.1"));
  const entry = files.get("neutron/Fe56.arrow/reactions.arrow");
  eq(await checkFile(file, entry, "reactions.arrow"), true, "a whole file is checked against its manifest line");
  const flipped = file.slice();
  flipped[5] ^= 1;
  await refused("a whole file that differs from its manifest line", checkFile(flipped, entry, "reactions.arrow"));
  eq(await checkFile(file, undefined, "reactions.arrow"), false, "and a file with no manifest line is not checked");
}

/// Check the byte-range fetch against the real origin.
///
/// Opt-in, with `node verify.mjs --live [Nuclide ...]`, because it needs the
/// network and downloads whole objects to compare against. What it proves is
/// the part no synthetic fixture can: that the published indexes describe the
/// published objects, that the origin honours the ranges asked of it, and that
/// a stream spliced at one temperature is byte-for-byte the bytes the
/// whole-file path would have read, for the reactions and for the grids.
///
/// It reads the current release the way the page and the wheel do:
/// `latest.json`, the manifest it names, then the nuclide's files under the
/// release folder. Each whole file is checked against its manifest line and
/// each fetched batch against the sha256 its index gives, which the wheel
/// needs on every batch before it reads byte ranges at all. The origin has no
/// unversioned `<keyword>/neutron/...` paths to read instead.
///
/// Byte-exactness is the claim rather than "it decodes", because there is
/// nothing here that decodes Arrow. It was confirmed once with pyarrow that a
/// byte-exact splice of these ranges opens as a stream and yields record
/// batches, a fused table and (n,gamma) values identical to reading the whole
/// file, on Fe56, Li6, Cr52 and Pu239. That is a property of the format, so it
/// is recorded in dev-readme.md rather than re-run here. That a one-temperature
/// splice solves to the same answer as the whole file at that temperature is
/// checked by the browser run against the fixtures, where the solver is real.
async function checkLive(names) {
  const ORIGIN_LIVE = "https://yamc-data.xsplot.com";
  const library = "endf-b8.1";
  // The MTs a chain can name, which is the widest set the solver could ask for.
  // Hard-coded here and nowhere in the page: this is a check, and what the page
  // uses comes from the solver.
  const wantedMts = new Set([
    102, 18, 16, 17, 37, 152, 153, 160, 161, 103, 104, 105, 106, 107, 111, 108,
    109, 22, 28, 32, 33, 112, 117, 155, 115, 116, 182, 34, 11, 29, 23, 24, 25,
    30, 35, 36, 113, 114, 45, 158, 189, 41, 42, 44, 154, 193, 183, 184, 185,
    191, 192, 186, 187, 188, 156, 162, 163, 164, 157, 169, 170, 171, 172, 173,
    174, 175, 165, 166, 167, 168, 176, 177, 178, 179, 180, 181, 159, 190, 194,
    195, 196, 197, 198, 199, 200,
  ]);

  // The release, found as the page finds it. Anything that goes wrong here or
  // below is a failure reported and passed: thrown, it would stop verify
  // before the Python tab's own live check, which is how a layout change on
  // the origin once hid that check.
  let latest;
  let listed;
  try {
    latest = parseLatest(await (await fetch(latestUrl(ORIGIN_LIVE, library))).text(), library);
    const manifestResp = await fetch(`${ORIGIN_LIVE}/${library}/${latest.manifest}`);
    listed = await parseManifest(new Uint8Array(await manifestResp.arrayBuffer()), latest, library);
  } catch (e) {
    fail(`live: the current release of ${library}: ${e.message || e}`);
    return;
  }
  ok(`live: ${library} release ${latest.release}, ${listed.size} files in its manifest`);
  const releaseUrl = `${ORIGIN_LIVE}/${library}/${latest.release}`;

  /// Whether `bytes` are the file the manifest lists at `path`, failing with
  /// why when they are not.
  async function listedAs(bytes, path, what) {
    try {
      if (await checkFile(bytes, listed.get(path), what)) return true;
      fail(`${what}: release ${latest.release} does not list ${path}`);
    } catch (e) {
      fail(e.message);
    }
    return false;
  }

  /// Fetch a plan's spans, requiring 206 with exactly the bytes asked for,
  /// check every batch against its sha256, and compare the splice against the
  /// object fetched whole.
  async function checkSplice(nuclide, folder, file, plan) {
    const url = `${releaseUrl}/${folder}/${file}`;
    const bodies = [];
    for (const span of plan.spans) {
      const resp = await fetch(url, { headers: { Range: rangeHeader(span) } });
      if (resp.status !== 206) {
        fail(`${nuclide} ${file}: ${rangeHeader(span)} answered ${resp.status}, not 206`);
        return;
      }
      const body = new Uint8Array(await resp.arrayBuffer());
      if (body.length !== span.len) {
        fail(`${nuclide} ${file}: asked for ${span.len} bytes, got ${body.length}`);
        return;
      }
      bodies.push(body);
    }
    ok(`${nuclide} ${file}: ${plan.spans.length} ranges answered 206 exactly, ` +
       `${(plan.bytes / 1048576).toFixed(2)} MB of ${(plan.full / 1048576).toFixed(2)} MB ` +
       `(${(plan.full / plan.bytes).toFixed(1)}x less)`);
    try {
      const checked = await checkParts(plan, bodies, `${nuclide} ${file}`);
      if (checked === plan.parts.length) {
        ok(`${nuclide} ${file}: all ${checked} batches match the sha256 their index gives`);
      } else {
        fail(`${nuclide} ${file}: ${plan.parts.length - checked} of ${plan.parts.length} batches have no sha256 ` +
          "in the index, so the wheel would read the whole file");
      }
    } catch (e) {
      fail(e.message);
    }

    const stream = spliceStream(plan.parts, plan.spans, bodies);
    const whole = new Uint8Array(await (await fetch(url)).arrayBuffer());
    if (await listedAs(whole, `${folder}/${file}`, `${nuclide} ${file}`)) {
      ok(`${nuclide} ${file}: the whole file is the one the manifest lists`);
    }

    // Every part, in the order the stream carries them, against the same bytes
    // of the object fetched whole.
    let at = 0;
    let exact = true;
    for (const part of plan.parts) {
      for (let i = 0; i < part.len; i++) {
        if (stream[at + i] !== whole[part.off + i]) exact = false;
      }
      at += part.len;
    }
    if (exact) ok(`${nuclide} ${file}: the spliced stream is the whole file's bytes at those offsets`);
    else fail(`${nuclide} ${file}: the spliced stream differs from the whole file`);
    eq(at + 8, stream.length, `${nuclide} ${file}: the stream is its parts plus the marker`);
  }

  for (const nuclide of names) {
    try {
      const folder = `neutron/${nuclide}.arrow`;
      const versionBytes = new Uint8Array(await (await fetch(`${releaseUrl}/${folder}/version.json`)).arrayBuffer());
      if (!await listedAs(versionBytes, `${folder}/version.json`, `${nuclide} version.json`)) continue;
      const version = JSON.parse(new TextDecoder().decode(versionBytes));
      const plan = planNuclide(version, wantedMts, 294);
      if (!plan.reactions) {
        fail(`${nuclide}: version.json carries no reaction_ranges this build can plan from`
          + (version.reaction_ranges
            ? " (it has one in an outdated shape; reindex it)"
            : ""));
        continue;
      }
      ok(`${nuclide}: planned at ${plan.temperatures.join(", ")} for 294 K`);
      await checkSplice(nuclide, folder, "reactions.arrow", plan.reactions);
      if (plan.energy) await checkSplice(nuclide, folder, "energy.arrow", plan.energy);
      else fail(`${nuclide}: version.json carries no energy_ranges, so the grids would be fetched whole`);
    } catch (e) {
      fail(`live: ${nuclide}: ${e.message || e}`);
    }
  }
}

async function main() {
  if (!existsSync("dist/index.html")) {
    console.error("dist/index.html missing -- run `node build.mjs` first");
    process.exit(2);
  }
  // First, and without a browser or a byte of nuclear data: the range
  // arithmetic the cross-section fetch is built on.
  checkRanges();
  await checkAssembly();
  await checkHashes();
  checkSpectra();
  checkSchedules();
  await checkByteStore();
  checkUnits();
  checkTables();
  checkCitations();
  if (process.argv.includes("--live")) {
    const named = process.argv.slice(2).filter((a) => !a.startsWith("--"));
    await checkLive(named.length ? named : ["Li6", "Al27"]);
  }
  // A transmutation needs the repository's nuclear-data fixtures, which are gigabytes and
  // are not present in CI. Everything before the first run does not: whether the
  // page boots, whether the solver starts, and whether it fetches anything it
  // should have carried are all answerable without a single nuclide. So the run
  // is skipped rather than the check failed, and the parts that still mean
  // something still run.
  const haveFixtures = existsSync(`${CHAIN}/decay/nuclides.arrow`);
  if (!haveFixtures) {
    console.log(`note  no fixtures at ${CHAIN}: skipping the transmutation`);
    console.log("note  set YAMC_FIXTURES, or run scripts/fetch_test_fixtures.py at the repository root");
  }

  // Only pin the binary when this environment ships one at a fixed path. On a
  // runner, `playwright install` puts it under ~/.cache/ms-playwright and
  // Playwright finds it itself; pointing at a path that does not exist there
  // fails the launch outright.
  const pinned = "/opt/pw-browsers/chromium";
  const browser = await chromium.launch({
    ...(existsSync(pinned) ? { executablePath: pinned } : {}),
    headless: !process.argv.includes("--headed"),
  });
  const page = await browser.newPage({ viewport: { width: 1400, height: 1600 } });

  const errors = [];
  page.on("pageerror", (e) => errors.push(`PAGEERROR ${e.message}`));
  // The 404s are deliberate -- this fixture set covers a handful of nuclides
  // and the chain names hundreds -- so the browser logs one per miss. Filtering
  // them keeps the check meaningful; anything else is a real error.
  page.on("console", (m) => {
    if (m.type() !== "error") return;
    if (/status of 404/.test(m.text())) return;
    // So are the connections dropped further down, each of which is logged once.
    if (/net::ERR_CONNECTION_RESET/.test(m.text())) return;
    errors.push(m.text());
  });

  let served = 0;
  let missed = 0;
  // Anything the page asks for that is not nuclear data. The built file is
  // supposed to carry the solver and the plotting library inside it, and the
  // only way to know it does is to watch what it actually requests: the dev
  // fallback that fetches them from vendor/ is still present in the bundle as
  // dead code, so its absence cannot be grepped for.
  const foreign = [];
  page.on("request", (r) => {
    const url = r.url();
    // blob: is the page reading its own bytes back -- the worker source and the
    // wasm glue are handed to the browser as blobs because a Worker takes a URL
    // and a one-file page has no file to give it. Nothing leaves the machine.
    if (url.startsWith("file://") || url.startsWith("blob:") || url.startsWith(ORIGIN)) return;
    foreign.push(url);
  });
  // Range requests are answered the way the origin answers them, 206 with the
  // slice and a content-range. The page's cross-section fetch depends on that:
  // with an MT byte-range index it asks for reactions.arrow in pieces, and a
  // fixture server that ignored the header would hand back whole files, which
  // the page correctly takes as "the range was stripped" and falls back on. The
  // path under test would then never run while every check still passed.
  let ranged = 0;
  let rangedBytes = 0;
  // The whole size of each object a range was asked of, once per object. It is
  // what the same run would download without the index, and without it the
  // transfer below is a number with nothing to be small against.
  const rangedFull = new Map();
  // Requests in the unversioned layout (no release folder), which the page
  // should not make at all.
  let unversioned = 0;
  // The query of every `latest.json` request, and every other request that
  // carried one. The pointer has to be asked for by the one-hour window
  // the request is made in: the CDN edge's copy of the plain URL can name a
  // deleted release for days, and a copy of a window's URL is never older
  // than the window. The manifest and the release's files are immutable and
  // asked for plainly, so that the edge caches them.
  const pointerWindow = () => Math.floor(Date.now() / 1000 / POINTER_WINDOW_SECONDS);
  const firstWindow = pointerWindow();
  const pointerQueries = [];
  const queried = [];
  // The first run loses the first request for every energy.arrow, as a
  // dropped connection loses requests on the live origin: the page asks again
  // and the run is none the wiser.
  let dropping = true;
  const dropped = new Set();
  const checkPointers = (when) => {
    // The windows the check has run in so far: the clock can cross from one
    // into the next between two requests.
    const lastWindow = pointerWindow();
    const windowed = pointerQueries.filter((q) => {
      const m = /^\?release-check=([0-9]+)$/.exec(q);
      return m && firstWindow <= Number(m[1]) && Number(m[1]) <= lastWindow;
    });
    if (pointerQueries.length && windowed.length === pointerQueries.length) {
      ok(`${when}, every latest.json request carries a release-check query naming its window (${pointerQueries.length})`);
    } else {
      fail(`${when}, latest.json was asked for ${pointerQueries.length} time(s), ${windowed.length} with a ` +
        `release-check query naming a window from ${firstWindow} to ${lastWindow}: ` +
        `${pointerQueries.map((q) => q || "(none)").join(", ")}`);
    }
    eq(queried.length, 0, `and manifest and release-file requests with a query${queried.length ? ` (${queried.slice(0, 3).join(", ")})` : ""}`);
  };
  await page.route(`${ORIGIN}/**`, async (route) => {
    const found = await fixtureBody(route.request().url());
    const { pathname, search } = new URL(route.request().url());
    if (!/^\/[^/]+\/(latest\.json$|fixtures\/)/.test(pathname)) unversioned++;
    if (pathname.endsWith("/latest.json")) pointerQueries.push(search);
    else if (search) queried.push(`${pathname}${search}`);
    const path = found && found.path;
    if (!found) {
      // A 404 is the honest answer for a nuclide this fixture set does not
      // carry, and exercising it is the point: the page has to survive gaps.
      missed++;
      await route.fulfill({ status: 404, body: "" });
      return;
    }
    if (dropping && pathname.endsWith("/energy.arrow") && !dropped.has(pathname)) {
      dropped.add(pathname);
      await route.abort("connectionreset");
      return;
    }
    served++;
    const body = found.body;
    const want = (route.request().headers().range || "").match(/^bytes=(\d+)-(\d+)$/);
    if (!want) {
      await route.fulfill({ status: 200, body });
      return;
    }
    const start = Number(want[1]);
    const end = Math.min(Number(want[2]), body.length - 1);
    ranged++;
    rangedBytes += end - start + 1;
    rangedFull.set(path, body.length);
    await route.fulfill({
      status: 206,
      headers: { "content-range": `bytes ${start}-${end}/${body.length}` },
      body: body.subarray(start, end + 1),
    });
  });

  const bootStarted = Date.now();
  await page.goto(`file://${process.cwd()}/dist/index.html`);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready"), null, { timeout: 30000 });
  ok(`page boots and the solver starts (${Date.now() - bootStarted} ms from file://)`);

  // The header names the release the page is built for, from the build rather
  // than from config.js, which the form must not load.
  const { WHEEL: builtWheel, YANI_CORE_VERSION: builtVersion } = await import("./dist/config.js");
  eq(await page.textContent("#version"), `yani ${builtVersion}`, "the header names the yani version");
  eq(await page.getAttribute("#version", "href"), builtWheel ? null : `https://pypi.org/project/yani/${builtVersion}/`,
    builtWheel ? "with no PyPI link for a wheel built here" : "and links to it on PyPI");

  // What to cite sits under the dropdowns and follows them. ENDF/B-VIII.1 for
  // everything by default, so one entry; UKAEA's decay data for decay makes
  // two, and its reference has no DOI to link.
  const citedLibraries = () => page.$$eval("#cite-data .cite-entry", (els) => els.map((el) => el.dataset.library).join(","));
  eq(await citedLibraries(), "endf-b8.1", "the page cites the default library");
  eq(await page.$eval('#data-decay option[value="ukdd-2012"]', (el) => el.title.startsWith("UKAEA decay_2012. Credit:")),
    true, "UKAEA's decay_2012 is offered for decay data, with its credit as hover text");
  eq(await page.$$eval("#data-xs option", (els) => els.some((el) => el.value.startsWith("ukdd"))), false,
    "and not for cross sections");
  await page.selectOption("#data-decay", "ukdd-2012");
  eq(await citedLibraries(), "endf-b8.1,ukdd-2012", "choosing it adds it to the citations");
  eq(await page.textContent('#cite-data [data-library="ukdd-2012"]').then((t) => t.includes("(decay data)")), true,
    "with the part it supplies");
  await page.selectOption("#data-decay", "endf-b8.1");
  eq(await citedLibraries(), "endf-b8.1", "and choosing ENDF/B-VIII.1 again takes it out");

  // The fluence under the schedule follows the table as it is edited.
  const fluenceLine = () => page.textContent("#schedule-fluence");
  const fluenceBefore = await fluenceLine();
  eq(/^Fluence \S+ n\/cm2: 1 a of irradiation at \S+ n\/cm2\/s\.$/.test(fluenceBefore), true, `the schedule says its fluence: ${fluenceBefore}`);
  await page.fill('#schedule input[data-k="value"]', "2");
  await page.dispatchEvent('#schedule input[data-k="value"]', "input");
  const doubled = await fluenceLine();
  const fluenceOf = (text) => Number(text.match(/^Fluence (\S+)/)[1]);
  eq(Math.abs(fluenceOf(doubled) / fluenceOf(fluenceBefore) - 2) < 0.01 && doubled.includes("2 a of irradiation"), true,
    `and doubles with the pulse: ${doubled}`);
  await page.fill('#schedule input[data-k="value"]', "1");
  await page.dispatchEvent('#schedule input[data-k="value"]', "input");

  // The Python tab is not in the one file: from a file it says where it does
  // work, and asks for nothing.
  await page.click('.modes [data-mode="python"]');
  const unavailable = await page.$eval("#script-unavailable", (el) => !el.hidden && el.textContent);
  if (unavailable && /served over http/.test(unavailable)) ok("from a file, the Python tab says it needs http(s)");
  else fail(`the Python tab from a file shows: ${unavailable || "nothing"}`);
  eq(await page.$eval("#form-mode", (el) => el.hidden), true, "and the form is out of the way");
  await page.click('.modes [data-mode="form"]');
  eq(await page.$eval("#form-mode", (el) => el.hidden), false, "the Form tab brings the form back");

  // Where the solver started, which is the whole point of the worker: a page
  // that boots and answers is not evidence of anything if it is answering from
  // the thread that paints.
  const workers = page.workers();
  if (workers.length) ok(`the solver runs in a Worker (${workers[0].url().slice(0, 22)}…)`);
  else fail("no Worker was created -- the solve would block the UI");

  // The layout: the spectrum ahead of the material in both columns, and the
  // inventory under the material's make-up rather than among the results, so
  // the material before and the material after are two bar charts a glance
  // apart. Checked by document order, which is what a reader scrolls.
  const layout = await page.evaluate(() => {
    const before = (a, b) => Boolean(document.getElementById(a).compareDocumentPosition(document.getElementById(b)) & Node.DOCUMENT_POSITION_FOLLOWING);
    const panel = (id) => document.getElementById(id).closest(".panel");
    return {
      inputsOrdered: before("spectrum-panel", "material-panel"),
      viewsOrdered: before("plot-spectrum", "plot-material"),
      inventoryWithMaterial: panel("plot-inventory") === panel("plot-material") && before("plot-material", "plot-inventory"),
      inventoryHidden: document.getElementById("material-steps").hidden,
    };
  });
  eq(layout.inputsOrdered, true, "the spectrum inputs come before the material inputs");
  eq(layout.viewsOrdered, true, "and the spectrum plot before the material plot");
  eq(layout.inventoryWithMaterial, true, "the inventory sits under the material's make-up");
  eq(layout.inventoryHidden, true, "and is hidden until there are results");

  // The material as built is drawn before any run, from the solver's own
  // expansion of the form: natural iron is four isotopes, and their atom
  // fractions add to a hundred. It follows the form, so a single nuclide is
  // one bar, and a compendium material is many. The page opens on the
  // compendium tab with nothing picked, where there is no material to draw
  // and the line under the chart says so; the custom tab carries iron.
  const materialBars = () => page.$eval("#plot-material", (el) => ({
    names: el.data[0].y.slice(),
    fractions: el.data[0].x.slice(),
    title: el.layout.title.text,
  }));
  const unpicked = await page.textContent("#material-status");
  if (/No material to show/.test(unpicked)) ok("with nothing picked, the material panel says so");
  else fail(`the material line before a pick reads: ${unpicked}`);
  await page.click('[data-tab="custom"]');
  await page.waitForFunction(() => {
    const el = document.getElementById("plot-material");
    return el.data && el.data[0].y.length === 4;
  }, null, { timeout: 10000 }).then(
    () => ok("the material's make-up is drawn before any run"),
    () => fail("the material chart did not draw natural iron"),
  );
  const iron = await materialBars();
  eq([...iron.names].sort().join(","), "Fe54,Fe56,Fe57,Fe58", "natural iron expands to its four isotopes");
  const ironTotal = iron.fractions.reduce((n, v) => n + v, 0);
  if (Math.abs(ironTotal - 100) < 1e-6) ok("whose atom fractions add to a hundred");
  else fail(`the atom fractions add to ${ironTotal}`);
  eq(iron.title, "Material as built: 4 nuclides", "and the title counts them");
  const ironStatus = await page.textContent("#material-status");
  if (/4 nuclides, 7\.87 g\/cm3, .* atom\/barn-cm in all, 1000 cm3, 7870 g/.test(ironStatus)) {
    ok("and the line under it adds the material up");
  } else {
    fail(`the material line reads: ${ironStatus}`);
  }
  await page.click('[data-tab="pnnl"]');

  // The spectrum is an input, so it is drawn before anything has been run and
  // before any nuclear data exists to draw it from. Checked here rather than
  // after the run, because after the run a plot that only ever appeared with
  // results would pass too.
  const spectrumBefore = await page.$eval("#plot-spectrum", (el) => (el.data ? el.data.length : 0));
  if (spectrumBefore > 0) ok("the neutron spectrum is plotted before any run");
  else fail("no spectrum drawn before the run");

  // The scale toggles, checked by their effect rather than their presence: a
  // select that renders and changes nothing is the failure this is for. The
  // spectrum's is the one that works before a run.
  const flipped = await page.evaluate(async () => {
    const select = document.querySelector('.axis-scale[data-for="plot-spectrum"] select');
    select.value = "linear";
    select.dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 300));
    const type = document.getElementById("plot-spectrum").layout.xaxis.type;
    select.value = "log";
    select.dispatchEvent(new Event("change"));
    return type;
  });
  if (flipped === "linear") ok("an axis scale toggle changes the axis");
  else fail(`toggling the spectrum's x scale left it '${flipped}'`);

  // The default schedule: a pulse, then ten cooling steps whose cumulative
  // times run log-evenly from a second to ten years. Read off the table as a
  // user would, since the rows are what the run is built from. Rounded to
  // three figures for display, so the ratio between consecutive times is
  // constant to a percent or so rather than exactly.
  const SECONDS = { s: 1, min: 60, h: 3600, d: 86400, a: 365.25 * 86400 };
  const schedule = await page.$$eval("#schedule tr", (trs) => trs.map((tr) => ({
    kind: tr.children[0].textContent.trim(),
    value: Number(tr.querySelector('input[data-k="value"]').value),
    unit: tr.querySelector('select[data-k="unit"]').value,
  })));
  const cooling = schedule.filter((s) => s.kind === "Cooldown");
  eq(schedule[0].kind, "Pulse", "the default schedule starts with a pulse");
  eq(cooling.length, 10, "and has ten cooling steps");
  const cumulative = [];
  for (const step of cooling) {
    cumulative.push((cumulative.at(-1) || 0) + step.value * SECONDS[step.unit]);
  }
  const ratios = cumulative.slice(1).map((t, i) => t / cumulative[i]);
  const logEven = ratios.every((r) => Math.abs(r / ratios[0] - 1) < 0.03);
  if (Math.abs(cumulative[0] - 1) < 1e-9 && Math.abs(cumulative.at(-1) / (10 * SECONDS.a) - 1) < 0.01 && logEven) {
    ok(`the cooling times run log-evenly from 1 s to 10 a (ratio ${ratios[0].toFixed(2)} per step)`);
  } else {
    fail(`the cooling times are ${cumulative.map((t) => t.toExponential(2)).join(", ")} s`);
  }

  // The Python export. Checked by reading what it actually writes: the failure
  // that matters is a script that downloads but does not describe the setup on
  // screen, which a "did the click work" check would pass.
  // A material first: with none chosen the export refuses, which is correct --
  // there is no setup to describe -- and is checked immediately after.
  await page.selectOption("#pnnl-select", { index: 0 });
  await page.waitForFunction(() => {
    const el = document.getElementById("plot-material");
    return el.data && el.data[0].y.length > 4;
  }, null, { timeout: 10000 }).then(
    () => ok("a compendium material draws its many nuclides"),
    () => fail("the material chart did not follow the compendium pick"),
  );
  const exportScript = async () => {
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.click("#download-python"),
    ]);
    return { download, script: await readFile(await download.path(), "utf8") };
  };
  const { download, script } = await exportScript();
  const rows = await page.$$eval("#schedule tr", (trs) => trs.length);
  const wants = [
    ["import yani", /^import yani$/m],
    ["a material", /^material = yani\./m],
    ["the spectrum", /yani\.sources\.Histogram\(/],
    // By the structure's name, not 710 inlined boundaries: the preset is a flux
    // on CCFE-709 and the wheel resolves that itself.
    ["the group structure", /yani\.sources\.Histogram\("CCFE-709", flux\)/],
    ["the schedule", /yani\.PulseSchedule\(\[/],
    ["the run", /material\.transmute\(schedule=schedule\)/],
    // At its defaults, which is the point: those defaults are what the page
    // reports, so a script that passed its own would quietly disagree with the
    // chart it is meant to reproduce.
    ["the contact dose", /m\.contact_dose\(by_nuclide=True\)/],
    // The temperature the page fetched at, so the script reads the same one
    // rather than the library's lowest, which is what the wheel settles on when
    // a material names none.
    ["the temperature", /^ {4}temperature=294,/m],
    ["plotly", /^import plotly\.graph_objects as go$/m],
  ];
  const missing = wants.filter(([, pattern]) => !pattern.test(script)).map(([name]) => name);
  const steps = (script.match(/^ {4}\("(pulse|cooldown)"/gm) || []).length;
  if (download.suggestedFilename() !== "yani_run.py") {
    fail(`the export is named ${download.suggestedFilename()}`);
  } else if (missing.length) {
    fail(`the exported script is missing: ${missing.join(", ")}`);
  } else if (steps !== rows) {
    fail(`the exported schedule has ${steps} steps against ${rows} on screen`);
  } else {
    ok(`the Python export describes the setup (${steps} schedule steps)`);
  }

  // The nmm materials, and the conditions that the density of some of them
  // depends on. Read off the line under the chart, which is the solver's own
  // answer, and off the export, which has to ask the wheel for the same.
  const options = (id) => page.$$eval(`#${id} option`, (els) => els.map((el) => el.value));
  eq((await options("pnnl-select")).length, 411, "the compendium tab lists every material its label counts");
  await page.click('[data-tab="nmm"]');
  eq((await options("nmm-select")).length, 65, "and so does the nmm tab");
  const statusSays = (pattern, what) => page.waitForFunction(
    ([source]) => new RegExp(source).test(document.getElementById("material-status").textContent),
    [pattern.source], { timeout: 10000 },
  ).then(() => ok(what), async () => fail(`${what}: the line reads ${await page.textContent("#material-status")}`));
  const conditionFields = () => page.evaluate(() => ["pressure-field", "enrichment-field"]
    .filter((id) => !document.getElementById(id).hidden).join(","));

  await page.fill("#nmm-search", "EUROFER97");
  eq((await options("nmm-select")).join(","), "Eurofer97,Eurofer97-with-impurities", "a search finds names in any case");
  await page.selectOption("#nmm-select", "Eurofer97-with-impurities");
  await statusSays(/ 7\.75 g\/cm3, .*, Eurofer97-with-impurities$/, "a fusion steel is built at its density");
  eq(await conditionFields(), "", "and asks for no pressure or enrichment");
  if (/^Source: \S/.test(await page.textContent("#nmm-source"))) ok("and says where its values are from");
  else fail("the steel shows no source");

  await page.fill("#nmm-search", "");
  eq(await page.$eval("#nmm-select", (el) => el.value), "Eurofer97-with-impurities", "a pick survives a search that still finds it");
  await page.selectOption("#nmm-select", "He");
  eq(await conditionFields(), "pressure-field", "helium asks for a pressure");
  await statusSays(/No material to show: .*pressure is needed/, "and is not built without one");
  await page.fill("#temperature", "673");
  await page.fill("#pressure", "8.2");
  await page.dispatchEvent("#pressure", "change");
  // 5.77 kg/m3 by the ideal gas law with helium's second virial coefficient.
  await statusSays(/ 0\.0057\d* g\/cm3, .*, He$/, "helium at 673 K and 8.2 MPa has its density");
  const helium = (await exportScript()).script;
  if (/yani\.materials\.nmm\.material\(\n {4}"He",[^)]*^ {4}temperature=673,[^)]*^ {4}pressure=8\.2e\+6,/m.test(helium)
      && !/enrichment=/.test(helium)) ok("and the export gives both, in K and Pa");
  else fail(`the helium export reads: ${helium.match(/^material = [^)]*\)/m)}`);

  await page.fill("#temperature", "294");
  await page.selectOption("#nmm-select", "Li4SiO4");
  eq(await conditionFields(), "enrichment-field", "a lithium ceramic asks for an enrichment");
  await statusSays(/ 2\.39\d* g\/cm3, .*, Li4SiO4$/, "and is natural without one");
  await page.fill("#enrichment", "90");
  await page.dispatchEvent("#enrichment", "change");
  await statusSays(/ 2\.3[2-5]\d* g\/cm3, .*, Li4SiO4$/, "and lighter with more Li6");
  const ceramic = (await exportScript()).script;
  if (/^ {4}enrichment=90,/m.test(ceramic) && !/pressure=/.test(ceramic)) ok("and the export gives that and not helium's pressure");
  else fail(`the ceramic export reads: ${ceramic.match(/^material = [^)]*\)/m)}`);
  await page.selectOption("#nmm-select", "Pb");
  await statusSays(/, Pb\. Warning: .* extrapolated to 294 K$/, "a density outside its fit is warned of");

  // Refusing is part of the contract: an export written from an empty form
  // would be a script that cannot run, handed over as though it could.
  await page.click('[data-tab="custom"]');
  const before = await page.$eval("#composition input[data-k='name']", (el) => el.value);
  await page.fill("#composition input[data-k='name']", "");
  await page.click("#download-python");
  await page.waitForTimeout(200);
  const refused = await page.$eval("#warning", (el) => !el.hidden && el.textContent);
  if (refused && /composition is empty/.test(refused)) ok("an empty composition is refused, not exported");
  else fail(`an empty composition exported anyway (warning: ${refused || "none"})`);
  await page.fill("#composition input[data-k='name']", before);
  await page.click('[data-tab="pnnl"]');

  // The presets are offered from the data, so the dropdown has to carry every
  // one of them, and the spectrum has to follow the form rather than being
  // drawn once. Every preset has the same group count now, so the curve itself
  // is compared: the unmoderated emission and a first-wall spectrum share no
  // more than their peak.
  const offered = await page.$$eval("#spectrum-preset option", (opts) => opts.map((o) => o.value));
  eq(offered.join(","), Object.keys(SPECTRA).join(","), "the dropdown offers every preset in order");
  // Under one heading per blanket, in the file's order, then the emissions,
  // each heading holding the presets that name it.
  const headings = await page.$$eval("#spectrum-preset optgroup", (groups) =>
    groups.map((g) => [g.label, [...g.querySelectorAll("option")].map((o) => o.value).join(",")]));
  const wantHeadings = [];
  for (const [key, preset] of Object.entries(SPECTRA)) {
    if (!wantHeadings.length || wantHeadings.at(-1)[0] !== preset.group) wantHeadings.push([preset.group, []]);
    wantHeadings.at(-1)[1].push(key);
  }
  eq(JSON.stringify(headings), JSON.stringify(wantHeadings.map(([g, keys]) => [g, keys.join(",")])),
    `grouped under ${headings.map(([g]) => g).join(", ")}`);
  eq(headings.map(([g]) => g).join("|"), "HCPB blanket|HCLL blanket|WCLL blanket|WCCB blanket|Plasma emission, unmoderated",
    "one heading per blanket, then the emissions");
  const curve = () => page.$eval("#plot-spectrum", (el) => JSON.stringify(el.data[0].y.slice(0, 200)));
  const firstWall = await curve();
  await page.selectOption("#spectrum-preset", "dt-plasma");
  await page.waitForFunction(
    (before) => document.getElementById("spectrum-status").textContent.startsWith("709 groups")
      && JSON.stringify(document.getElementById("plot-spectrum").data[0].y.slice(0, 200)) !== before,
    firstWall, { timeout: 5000 },
  ).then(
    () => ok("the spectrum follows the preset, on 709 groups"),
    () => fail("the spectrum did not follow the preset"),
  );
  await page.selectOption("#spectrum-preset", offered[0]);

  // The magnitude. The line under the dropdown gives a tokamak preset's total
  // flux at full power and says an emission has none; the button that offers
  // it to the pulses is live only when there is one to offer; and choosing a
  // preset, which is choosing a shape, changes no rate by itself.
  const asRate = (rate) => {
    const [mantissa, exponent] = rate.toExponential(3).split("e");
    return `${Number(mantissa)}e${Number(exponent)}`;
  };
  const asFlux = (rate) => {
    const [mantissa, exponent] = rate.toExponential(2).split("e");
    return `${Number(mantissa)}e${Number(exponent)}`;
  };
  const asPercent = (fraction) => `${Number((100 * fraction).toPrecision(2))}%`;
  const fluxLine = (key) => `Full-power flux ${asFlux(SPECTRA[key].flux)} n/cm2/s +/- ${asPercent(SPECTRA[key].fluxRelErr)} `
    + `at ${SOURCE.fusionPowerMW} MW fusion${SPECTRA[key].shortOfGate ? "; short of its statistics gate, see below" : ""}`;
  const presetState = () => page.evaluate(() => ({
    line: document.getElementById("preset-flux").textContent,
    description: document.getElementById("preset-description").textContent,
    disabled: document.getElementById("use-preset-flux").disabled,
    rates: [...document.querySelectorAll('#schedule input[data-k="rate"]')].map((el) => el.value),
    rows: [...document.querySelectorAll("#schedule tr")].map((tr) => [
      tr.children[0].textContent.trim(),
      tr.querySelector('input[data-k="rate"]')?.value ?? "",
      tr.querySelector('input[data-k="value"]').value,
      tr.querySelector('select[data-k="unit"]').value,
    ].join(" ")),
  }));
  const defaultRows = (await presetState()).rows;
  let shown = await presetState();
  if (shown.line === fluxLine(offered[0]) && !shown.disabled) {
    ok(`the preset's magnitude and its uncertainty are shown under it, and offered (${shown.line})`);
  } else {
    fail(`under ${offered[0]} the flux line reads "${shown.line}", the button ${shown.disabled ? "disabled" : "live"}`);
  }
  eq(shown.description, SPECTRA[offered[0]].description, "and what the preset is, from its description, under that");
  await page.selectOption("#spectrum-preset", "wcll-tf");
  shown = await presetState();
  eq(shown.line === fluxLine("wcll-tf") && shown.description === SPECTRA["wcll-tf"].description, true,
    `#preset-flux and the description follow the selection (${shown.line})`);
  // A preset short of its gate says so where it is chosen, not only in the
  // data: the flux line points at the description, which says why.
  const shortKey = TOKAMAK.find((k) => SPECTRA[k].shortOfGate);
  if (shortKey) {
    await page.selectOption("#spectrum-preset", shortKey);
    shown = await presetState();
    eq(shown.line.endsWith("short of its statistics gate, see below") && shown.description.includes(SPECTRA[shortKey].shortOfGate), true,
      `a preset short of its statistics gate says so on the page (${shortKey}: ${shown.line})`);
  } else {
    ok("no preset is short of its statistics gate, so none is marked");
  }
  await page.selectOption("#spectrum-preset", "dt-plasma");
  shown = await presetState();
  eq(/no magnitude/.test(shown.line) && shown.disabled, true, `an emission has no magnitude to offer (${shown.line})`);
  eq(shown.rates.join(","), "1e14", "and choosing presets left the rate alone");
  await page.selectOption("#spectrum-preset", "wcll-tf");
  await page.click('#spectrum-panel [role="tab"][data-tab="groups"]');
  eq(await page.$eval("#use-preset-flux", (el) => el.disabled), true, "the offer is withdrawn on the Group structure tab");
  await page.click('#spectrum-panel [role="tab"][data-tab="preset"]');
  await page.click("#add-pulse");
  await page.click("#use-preset-flux");
  shown = await presetState();
  const tfRate = asRate(SPECTRA["wcll-tf"].flux);
  eq(shown.rates.length === 2 && shown.rates.every((r) => r === tfRate), true,
    `#use-preset-flux fills every pulse's rate (${shown.rates.join(", ")})`);

  // The scenarios, which replace the table, at the preset's flux. Five years at
  // 80% availability is five pulses with four breaks between them and twelve
  // cooling steps after, and the Python export carries every row of it.
  await page.click("#scenario-five-years");
  shown = await presetState();
  const fivePulses = shown.rows.filter((r) => r.startsWith("Pulse"));
  eq(shown.rows.length, 21, "the five-year button gives 21 rows");
  eq(fivePulses.length === 5 && fivePulses.every((r) => r === `Pulse ${tfRate} 0.8 a`), true,
    `five pulses of 0.8 a at the preset's flux (${fivePulses[0]})`);
  const [fiveDownload] = await Promise.all([page.waitForEvent("download"), page.click("#download-python")]);
  const fiveScript = await new Promise((resolve, reject) => {
    fiveDownload.createReadStream().then((stream) => {
      let text = "";
      stream.on("data", (chunk) => { text += chunk; });
      stream.on("end", () => resolve(text));
      stream.on("error", reject);
    }, reject);
  });
  const fiveSteps = (fiveScript.match(/^ {4}\("(pulse|cooldown)"/gm) || []).length;
  const magnitude = fiveScript.includes(`full power is ${SPECTRA["wcll-tf"].flux.toExponential()} n/cm2/s `
    + `+/- ${asPercent(SPECTRA["wcll-tf"].fluxRelErr)} (${SOURCE.fusionPowerMW} MW fusion)`);
  const gateComment = /^# Short of its statistics gate/m.test(fiveScript) === Boolean(SPECTRA["wcll-tf"].shortOfGate);
  eq(fiveSteps === 21 && magnitude && gateComment, true,
    `and the Python export carries its ${fiveSteps} rows and the preset's magnitude, uncertainty and caveat`);
  // The page opens activity and heat per kg, which the Python API does not
  // default to, so the script asks for them; a solver that cannot convert
  // units leaves the page, and so the script, on the totals.
  const perKg = /activity\(by_nuclide=True, units="Bq\/kg"\)/.test(fiveScript)
    && /decay_heat\(by_nuclide=True, units="W\/kg"\)/.test(fiveScript);
  const noUnits = !/units=/.test(fiveScript);
  eq(typeof glue.convertUnits === "function" ? perKg : noUnits, true,
    typeof glue.convertUnits === "function"
      ? 'and asks for units="Bq/kg" and "W/kg", the page\'s defaults'
      : "and passes no units=, the solver converting none");
  // Back to the default, the way a user would get there: the one-year button,
  // then the rate typed back in.
  await page.click("#scenario-one-year");
  await page.fill('#schedule input[data-k="rate"]', "1e14");
  await page.selectOption("#spectrum-preset", offered[0]);
  shown = await presetState();
  eq(shown.rows.join("|"), defaultRows.join("|"), "the one-year button writes the default schedule back");

  if (haveFixtures) {
  // A single-nuclide material, so the fixture set covers the seed even though
  // it cannot cover the whole closure.
  await page.click('[data-tab="custom"]');
  await page.fill('#composition input[data-k="name"]', "Fe56");
  await page.fill("#density", "7.874");
  await page.fill("#volume", "1000");
  await page.waitForFunction(() => {
    const el = document.getElementById("plot-material");
    return el.data && el.data[0].y.length === 1 && el.data[0].y[0] === "Fe56";
  }, null, { timeout: 10000 }).then(
    () => ok("a single nuclide draws as one bar"),
    () => fail("the material chart did not follow the composition to Fe56"),
  );

  // Count frames while the run happens, and count separately those painted
  // while the solve is in flight. A solve on the main thread paints none: the
  // status says "Solving" and then nothing moves until wasm returns. So the
  // second number is a direct test of where the solve ran, and unlike a timing
  // threshold it does not depend on how big the fixture set is.
  //
  // Measured inside the page rather than by polling over CDP: the fetch phase
  // makes over a thousand intercepted requests, and the interception delays
  // replies on the same channel by seconds, which reads as a freeze that the
  // page is not having.
  await page.evaluate(() => {
    const status = document.getElementById("status");
    const live = { frames: 0, solving: 0, worstGap: 0, last: performance.now() };
    window.__liveness = live;
    const tick = () => {
      const now = performance.now();
      live.worstGap = Math.max(live.worstGap, now - live.last);
      live.last = now;
      live.frames++;
      if (status.textContent.startsWith("Solving")) live.solving++;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });

  await page.click("#run");
  await page.waitForFunction(
    () => document.getElementById("status").textContent.startsWith("Done"),
    null, { timeout: 300000 },
  );
  ok(`run fetched and solved (${served} fixture responses, ${missed} 404s survived)`);
  if (typeof glue.YaniSession.prototype.productScreening === "function") {
    const budget = await page.textContent("#budget");
    const counts = budget.match(/^Cross sections for (\d+) of the (\d+) nuclides the chain reaches/);
    eq(Boolean(counts) && Number(counts[1]) < Number(counts[2]), true,
      `the run fetched the nuclides its solve reached, not the closure: ${budget}`);
  } else {
    console.log("skip  fetching as the solve goes: the solver has no productScreening");
  }
  dropping = false;
  const afterDrops = await page.textContent("#warning");
  eq(dropped.size > 0 && !/Could not download/.test(afterDrops)
    && ![...dropped].some((p) => new RegExp(`published for [^.]*\\b${p.split("/").at(-2).replace(".arrow", "")}\\b`).test(afterDrops)), true,
    `${dropped.size} dropped energy.arrow request(s) were asked again, and none of their nuclides reported missing`);
  await checkDownloadFailure(browser);
  // Every file through the release: the pointer, the manifest, and paths
  // under the release folder. Nuclides the manifest does not list are not
  // asked for at all, so the 404s above are what is left after that.
  eq(unversioned, 0, "requests outside the release layout");
  checkPointers("in the first run");

  // Whether the run fetched MTs or whole files. Both are correct -- the whole
  // file is the fallback and has to keep working -- so this reports rather than
  // gates, and says which of the two preconditions is missing when it is the
  // fallback that ran, because "no range requests" on its own reads as a bug.
  if (ranged) {
    const full = [...rangedFull.values()].reduce((n, v) => n + v, 0);
    ok(
      `fetched byte ranges: ${ranged} requests, ` +
      `${(rangedBytes / 1048576).toFixed(1)} MB of ${(full / 1048576).toFixed(1)} MB ` +
      `across ${rangedFull.size} objects`);
    // Both files, or the grids are still coming down whole: at one temperature
    // the grids are a sixth of their whole size, and a fetch that left them
    // whole would pass every check above while paying for bytes the run never
    // reads.
    for (const file of ["reactions.arrow", "energy.arrow"]) {
      const objects = [...rangedFull.keys()].filter((path) => path.endsWith(`/${file}`)).length;
      if (objects) ok(`  ${file}: ${objects} objects fetched by range`);
      else fail(`  ${file}: fetched whole rather than by range`);
    }
  } else {
    const sample = `${FIXTURES}/Fe56.arrow/version.json`;
    const version = existsSync(sample) ? JSON.parse(await readFile(sample, "utf8")) : {};
    // Planned from, not merely present: a fixture carrying the one-level index
    // in the outdated shape has the key and is still no index
    // to this build, and blaming the solver for that reads as the wrong bug.
    const indexed = reactionRanges(version) !== null;
    const stale = !indexed && Boolean(version.reaction_ranges);
    const from = execFileSync("git", ["rev-parse", "--short=8", "HEAD"], { encoding: "utf8" }).trim();
    console.log(
      `skip  MT byte ranges: ${indexed
        ? `the solver built from ${from} cannot say which MTs a chain needs`
        : stale
          ? "these fixtures carry an outdated reaction_ranges shape "
            + "-- run index_reactions over them"
          : "these fixtures carry no reaction_ranges -- run index_reactions over them"}`);
  }

  const live = await page.evaluate(() => window.__liveness);
  if (!live.frames) {
    fail("no frames were painted at all -- liveness could not be measured");
  } else if (!live.solving) {
    fail("no frame was painted while the solve was in flight: it ran on the main thread");
  } else {
    // The worst gap is reported rather than gated. Plotting four charts is
    // main-thread work by nature and costs a couple of hundred milliseconds;
    // the number worth watching is whether it grows, not whether it is zero.
    ok(`UI stayed live: ${live.solving} frames painted during the solve, ` +
       `worst gap ${live.worstGap.toFixed(0)} ms`);
  }

  const warning = await page.textContent("#warning");
  if (!/No cross sections published for/.test(warning || "")) {
    fail("missing nuclides should be reported, not swallowed");
  } else {
    ok("missing nuclides are named in the warning");
  }

  // Re-running must not refetch. The data a run needs is decided by the
  // material, so iterating on a schedule has to be free.
  const before = served + missed;
  await page.click("#run");
  await page.waitForFunction(
    () => document.getElementById("status").textContent.startsWith("Done"),
    null, { timeout: 120000 },
  );
  if (served + missed === before) ok("a second run refetches nothing");
  else fail(`second run made ${served + missed - before} requests; should make none`);

  // The charts have to have actually drawn, not merely been asked to.
  for (const id of ["plot-activity", "plot-heat", "plot-inventory", "plot-photons"]) {
    const traces = await page.$eval(`#${id}`, (el) => el.data ? el.data.length : 0);
    if (traces > 0) ok(`${id} drew ${traces} traces`);
    else fail(`${id} drew nothing`);
  }

  // The controls above a series chart: how many nuclides it names, whether
  // the total is drawn, whether the nuclides are. Read off the activity chart
  // by what it draws, since a control that renders and changes nothing is the
  // failure this is for. The fixture set gives iron more than four products,
  // so "Other" is non-empty at four and the count has room to move both ways.
  const control = (name) => `.axis-scale[data-for="plot-activity"] [data-control="${name}"]`;
  const drawn = () => page.$eval("#plot-activity", (el) => ({
    names: el.data.map((t) => t.name),
    first: Object.fromEntries(el.data.map((t) => [t.name, t.y[0]])),
  }));
  const namedCount = (d) => d.names.filter((n) => n !== "Other" && n !== "total").length;
  const opening = await drawn();
  eq(namedCount(opening), 4, "a series chart opens naming four nuclides");
  eq(opening.names.includes("Other"), true, "with the rest as Other");
  eq(opening.names.includes("total"), true, "and the total drawn with them");
  await page.selectOption(control("named"), "2");
  await page.waitForTimeout(300);
  eq(namedCount(await drawn()), 2, "the count control names fewer");
  await page.selectOption(control("named"), "8");
  await page.waitForTimeout(300);
  const eight = await drawn();
  eq(namedCount(eight) >= 5 && namedCount(eight) <= 8, true, `and more (${namedCount(eight)} at eight)`);
  await page.selectOption(control("named"), "4");
  await page.waitForTimeout(300);
  const withTotal = await drawn();
  // Summed from the drawn traces, which the log floor has cut six decades
  // below the peak, so the sum runs a few parts in a billion short of the
  // total: within a hundred thousandth is the floor's dust and no more.
  const summed = withTotal.names.filter((n) => n !== "total").reduce((n, k) => n + (withTotal.first[k] || 0), 0);
  if (withTotal.names.includes("total") && Math.abs(withTotal.first.total / summed - 1) < 1e-5) {
    ok("the total is the sum of the nuclides and Other");
  } else {
    fail(`the chart drew ${withTotal.names.join(", ")}, total ${withTotal.first.total} against a sum of ${summed}`);
  }
  await page.uncheck(control("byNuclide"));
  await page.waitForTimeout(300);
  eq((await drawn()).names.join(","), "total", "the by-nuclide box off leaves the total alone");
  await page.check(control("byNuclide"));
  await page.uncheck(control("total"));
  await page.waitForTimeout(300);
  const nuclidesOnly = await drawn();
  eq(namedCount(nuclidesOnly) === 4 && !nuclidesOnly.names.includes("total"), true, "the total box off leaves the nuclides alone");
  await page.check(control("total"));
  await page.waitForTimeout(300);
  eq((await drawn()).names.includes("total") && namedCount(await drawn()) === 4, true, "and the chart comes back as it opened");

  // The unit select rescales what is drawn without a solve: 1000 cm3 of Fe56
  // at 7.874 g/cm3 is 7.874 kg, so Bq/kg is the total over that, and the axis
  // says so.
  // Activity and decay heat open per kg where the solver converts
  // units, and in its own totals where it does not; a total says what it is
  // the total of.
  const yTitle = (id = "plot-activity") => page.$eval(`#${id}`, (el) => el.layout.yaxis.title.text);
  const converts = typeof glue.convertUnits === "function";
  const totalTitle = "activity [Bq, 1000 cm³ / 7.87 kg]";
  eq(await yTitle(), converts ? "activity [Bq/kg]" : totalTitle, `the activity chart opens in ${converts ? "Bq/kg" : "Bq, its fallback"}`);
  eq(await yTitle("plot-heat"), converts ? "decay heat [W/kg]" : "decay heat [W, 1000 cm³ / 7.87 kg]",
    `and decay heat in ${converts ? "W/kg" : "W"}`);
  const openingTotal = (await drawn()).first.total;
  await page.selectOption(control("unit"), "Bq");
  await page.waitForTimeout(300);
  const inBq = (await drawn()).first.total;
  eq(await yTitle(), totalTitle, "a total is labelled with the volume and mass it is for");
  if (!converts) {
    eq(await page.$eval(`${control("unit")} option[value="Bq/kg"]`, (o) => o.disabled), true,
      "the solver converts no units, so Bq/kg is offered disabled");
  } else {
    if (Math.abs(openingTotal / (inBq / 7.874) - 1) < 1e-9) {
      ok("Bq/kg is the total over the material's 7.874 kg");
    } else {
      fail(`Bq/kg drew ${openingTotal} from ${inBq} Bq`);
    }
    await page.selectOption(control("unit"), "Bq/kg");
    await page.waitForTimeout(300);
    eq((await drawn()).first.total, openingTotal, "and back in Bq/kg it is the same number again");
    await page.selectOption(control("unit"), "Bq");
    await page.waitForTimeout(300);
  }

  // The table toggle swaps the chart for a handbook table in the chosen unit:
  // a column per step at and after shutdown, the total first, then shares.
  // In Bq/kg where the solver converts units, else in Bq.
  const table = '.decay-table[data-for="plot-activity"]';
  const [tableUnit, tableScale] = converts ? ["Bq/kg", 1 / 7.874] : ["Bq", 1];
  await page.selectOption(control("unit"), tableUnit);
  await page.check(control("table"));
  await page.waitForTimeout(300);
  const read = await page.$eval(table, (el) => ({
    shown: !el.hidden && el.previousElementSibling.hidden,
    head: [...el.querySelectorAll("tr:first-child th")].map((th) => th.textContent),
    total: [...el.querySelectorAll("tr.total th, tr.total td")].map((c) => c.textContent),
    rows: [...el.querySelectorAll("tr:not(:first-child):not(.total)")].map((tr) =>
      [...tr.children].map((c) => c.textContent)),
  }));
  eq(read.shown, true, "the table toggle replaces the activity chart with its table");
  eq(read.head.slice(0, 2).join(" | "), "Activity | 0 s", "headed by the quantity, from shutdown");
  eq(read.head.length - 1, cooling.length + 1, "with a column per step at and after shutdown");
  eq(read.total[0], converts ? "Bq/kg" : "Bq, 1000 cm³ / 7.87 kg",
    "its total row in the chosen unit, saying what a total is for");
  if (Math.abs(Number(read.total[1]) / (inBq * tableScale) - 1) < 5e-3) ok("whose shutdown value is the chart's");
  else fail(`the table's shutdown total is ${read.total[1]}, the chart's ${inBq * tableScale}`);
  const shutdownShares = read.rows.map((r) => Number(r[1]) || 0);
  if (read.rows.length > 0 && read.rows[0][1] !== "" && shutdownShares.reduce((n, v) => n + v, 0) <= 100.05) {
    ok(`and ${read.rows.length} nuclide rows, the first leading at shutdown (${read.rows[0][0]} ${read.rows[0][1]}%)`);
  } else {
    fail(`the table's rows are ${JSON.stringify(read.rows)}`);
  }
  await page.uncheck(control("table"));
  await page.selectOption(control("unit"), "Bq");
  await page.waitForTimeout(300);
  const chartAgain = await page.$eval(table, (el) => el.hidden && !el.previousElementSibling.hidden);
  eq(chartAgain && (await drawn()).first.total === inBq, true, "and unticked it is the chart again");

  // The decay charts plot time after shutdown, so the ten cooling points of the
  // default schedule spread evenly across the log axis instead of bunching
  // against the end of the year of irradiation; the pulse itself sits at zero,
  // which a log axis leaves off. Checked on the activity chart's x values, and
  // on the marks it labels the axis with, which are the units a reader thinks
  // in rather than powers of ten of years.
  const axis = await page.$eval("#plot-activity", (el) => ({
    x: el.data[0].x.slice(),
    ticks: el.layout.xaxis.ticktext ? el.layout.xaxis.ticktext.slice() : [],
    title: el.layout.xaxis.title.text,
  }));
  const afterShutdown = axis.x.filter((t) => t > 0);
  const xRatios = afterShutdown.slice(1).map((t, i) => t / afterShutdown[i]);
  if (axis.x.length === schedule.length && axis.x[0] <= 0 && afterShutdown.length === cooling.length
      && xRatios.every((r) => Math.abs(r / xRatios[0] - 1) < 0.03)) {
    ok("the activity chart plots the cooling steps log-evenly after shutdown");
  } else {
    fail(`the activity chart's x is ${axis.x.map((t) => t.toExponential(2)).join(", ")}`);
  }
  eq(axis.ticks.join(" "), "1 s 1 min 1 h 1 d 30 d 1 a 10 a", "and marks the axis in units a reader thinks in");
  eq(axis.title, "time after shutdown", "under the right name");

  // The inventory has a slider of its own, like the photon lines, and its x
  // axis holds still across the steps for the same reason: a bar's length has
  // to mean the same thing at every step for two steps to be comparable. The
  // first step and the last differ in what they show, since the trace products
  // of the first hour are gone by ten years.
  const inventory = () => page.$eval("#plot-inventory", (el) => ({
    title: el.layout.title.text,
    range: JSON.stringify(el.layout.xaxis.range),
    bars: el.data[0].y.slice(),
  }));
  const setInventoryStep = async (i) => {
    await page.evaluate((i) => {
      const slider = document.getElementById("inventory-step");
      slider.value = String(i);
      slider.dispatchEvent(new Event("input"));
    }, i);
    await page.waitForTimeout(250);
  };
  eq(await page.$eval("#material-steps", (el) => el.hidden), false, "the inventory is shown once there are results");
  const inventorySteps = await page.$eval("#inventory-step", (el) => Number(el.max) + 1);
  eq(inventorySteps, schedule.length, "the inventory slider has a step per result");
  const lastInventory = await inventory();
  eq(lastInventory.title, `Inventory at step ${inventorySteps}`, "the inventory opens on the last step");
  const inventoryMoved = [];
  for (let i = 0; i < inventorySteps; i++) {
    await setInventoryStep(i);
    if ((await inventory()).range !== lastInventory.range) inventoryMoved.push(i + 1);
  }
  if (!inventoryMoved.length) ok("the inventory x axis holds still across the steps");
  else fail(`the inventory x axis moved at steps ${inventoryMoved.join(", ")}`);
  await setInventoryStep(0);
  const firstInventory = await inventory();
  eq(firstInventory.title, "Inventory at step 1", "the slider changes the inventory's step");
  eq(firstInventory.bars.join() !== lastInventory.bars.join(), true, "and the first step's inventory differs from the last");
  await setInventoryStep(inventorySteps - 1);

  // The photon x axis holds still while the slider walks the steps. Its range
  // is set from every step's lines rather than the one drawn, so the reader
  // sees where the whole spectrum lives and nothing jumps as they scroll, and
  // a zoom they make persists across steps. Each is checked by moving the
  // slider, because the failure is one a single drawn step cannot show.
  const photonAxis = () => page.$eval("#plot-photons", (el) => ({
    range: JSON.stringify(el.layout.xaxis.range),
    type: el.layout.xaxis.type,
    yRange: JSON.stringify(el.layout.yaxis.range),
    yType: el.layout.yaxis.type,
    // The marker trace carries one point per line, in MeV and photons/s.
    lines: el.data[1].x.slice(),
    intensities: el.data[1].y.slice(),
  }));
  const setPhotonStep = async (i) => {
    await page.evaluate((i) => {
      const slider = document.getElementById("photon-step");
      slider.value = String(i);
      slider.dispatchEvent(new Event("input"));
    }, i);
    await page.waitForTimeout(250);
  };
  const stepCount = await page.$eval("#photon-step", (el) => Number(el.max) + 1);
  const initial = await photonAxis();
  const [lo, hi] = JSON.parse(initial.range);
  const [yLo, yHi] = JSON.parse(initial.yRange);
  const moved = [];
  const movedY = [];
  let outside = 0;
  let outsideY = 0;
  let peaks = 0;
  for (let i = 0; i < stepCount; i++) {
    await setPhotonStep(i);
    const axis = await photonAxis();
    if (axis.range !== initial.range) moved.push(i + 1);
    if (axis.yRange !== initial.yRange) movedY.push(i + 1);
    // A log axis's range is in decades; the lines are in MeV and photons/s
    // either way.
    for (const x of axis.lines) {
      const v = axis.type === "log" ? Math.log10(x) : x;
      if (v < lo || v > hi) outside++;
    }
    for (const y of axis.intensities) {
      const v = axis.yType === "log" ? Math.log10(y) : y;
      if (v < yLo || v > yHi) outsideY++;
    }
    // The y range is set from the strongest line of the whole run, so at
    // least one step's strongest has to come close to its top: an axis with
    // decades of empty headroom passes the containment check and is still
    // wrong.
    const strongest = Math.max(...axis.intensities);
    const top = axis.yType === "log" ? Math.log10(strongest) : strongest;
    if (top > yHi - 1.5) peaks++;
  }
  if (!moved.length) ok(`the photon x axis holds still across ${stepCount} steps`);
  else fail(`the photon x axis moved at steps ${moved.join(", ")}`);
  if (!outside) ok("and its initial range covers every step's lines");
  else fail(`${outside} photon lines fall outside the initial x range`);
  if (!movedY.length) ok("the photon y axis holds still across the steps too");
  else fail(`the photon y axis moved at steps ${movedY.join(", ")}`);
  if (!outsideY && peaks) ok("and its initial range is set from the strongest line of the run");
  else fail(`${outsideY} photon lines fall outside the initial y range, ${peaks} steps reach its top`);

  // A zoom the reader makes, by dragging across the plot as they would. Not
  // `Plotly.relayout`: that is the page's edit, not the reader's, and it is
  // the reader's that `uirevision` keeps. A level drag zooms the x axis alone.
  await page.$eval("#plot-photons", (el) => el.scrollIntoView({ block: "center" }));
  await page.waitForTimeout(250);
  const box = await page.$eval("#plot-photons .nsewdrag", (el) => {
    const r = el.getBoundingClientRect();
    return { x: r.x, y: r.y, w: r.width, h: r.height };
  });
  const level = box.y + box.h / 2;
  await page.mouse.move(box.x + box.w * 0.3, level);
  await page.mouse.down();
  await page.mouse.move(box.x + box.w * 0.7, level, { steps: 10 });
  await page.mouse.up();
  await page.waitForTimeout(300);
  const zoomed = await photonAxis();
  await setPhotonStep(0);
  const after = await photonAxis();
  if (zoomed.range === initial.range) fail("dragging across the photon plot did not zoom it");
  else if (after.range === zoomed.range) ok("a zoom of the photon x axis survives moving the slider");
  else fail(`the slider undid a zoom: ${after.range} against ${zoomed.range}`);
  // And the same up the plot, which zooms the y axis alone.
  const upright = box.x + box.w / 2;
  await page.mouse.move(upright, box.y + box.h * 0.3);
  await page.mouse.down();
  await page.mouse.move(upright, box.y + box.h * 0.7, { steps: 10 });
  await page.mouse.up();
  await page.waitForTimeout(300);
  const zoomedY = await photonAxis();
  await setPhotonStep(stepCount - 1);
  const afterY = await photonAxis();
  if (zoomedY.yRange === initial.yRange) fail("dragging up the photon plot did not zoom it");
  else if (afterY.yRange === zoomedY.yRange) ok("a zoom of the photon y axis survives moving the slider");
  else fail(`the slider undid a y zoom: ${afterY.yRange} against ${zoomedY.yRange}`);

  // The dose chart draws only when the solver reports the field, so a
  // checkout whose vendor/ predates it skips rather than fails. Once bumped
  // this is an assertion like the others.
  const doseTraces = await page.$eval("#plot-dose", (el) => el.data ? el.data.length : 0);
  if (doseTraces > 0) {
    ok(`plot-dose drew ${doseTraces} traces`);
    const shown = await page.$eval("#plot-dose", (el) => !el.closest(".plot-wrap").hidden);
    if (shown) ok("the dose chart is visible");
    else fail("the dose chart drew but stayed hidden");
    // Non-zero, checked here rather than beside the activity check below so it
    // inherits the same skip: the dose is folded against photon attenuation
    // tables the other series never touch, so it can be zero while they are
    // fine, and a chart drawn from an empty fold still has traces.
    const peak = await page.$eval("#plot-dose", (el) =>
      Math.max(...el.data.flatMap((t) => t.y.filter((v) => v != null))));
    if (peak > 0) ok(`peak contact dose ${peak.toExponential(3)} Gy/h`);
    else fail("contact dose is zero -- the photon coefficient fold produced nothing");
  } else {
    const from = execFileSync("git", ["rev-parse", "--short=8", "HEAD"], { encoding: "utf8" }).trim();
    console.log(`skip  plot-dose: the solver built from ${from} predates contact dose`);
  }

  // Non-zero physics: a page that renders empty axes passes a "did it draw"
  // check and is still useless.
  const activity = await page.$eval("#plot-activity", (el) =>
    Math.max(...el.data.flatMap((t) => t.y.filter((v) => v != null))));
  if (activity > 0) ok(`peak activity ${activity.toExponential(3)} Bq`);
  else fail("activity is zero -- data is loaded but nothing activated");

  // The material is only rebuilt when something about it changed, because a
  // rebuilt Material is an empty one and the solver keeps its decoded cross
  // sections in the one it was handed. The hazard that opens is a cache key
  // that misses a field: the page would then solve a changed material against
  // the one before it and report the old answer as the new one, with nothing
  // to see. So each input is changed and the answer has to follow it.
  //
  // Volume and density are the probes because they move the answer without
  // moving which nuclides are needed, so none of this refetches. Both are
  // linear in the inventory, which is what makes the expected value exact
  // rather than merely different.
  await page.evaluate(() => {
    window.__done = 0;
    const el = document.getElementById("status");
    new MutationObserver(() => {
      if (el.textContent.startsWith("Done")) window.__done++;
    }).observe(el, { childList: true, characterData: true, subtree: true });
  });
  const solve = async () => {
    const before = await page.evaluate(() => window.__done);
    await page.click("#run");
    await page.waitForFunction((b) => window.__done > b, before, { timeout: 300000 });
    // The status reaches "Done" inside the same task that asks Plotly to draw,
    // so the traces on the element can still be the previous run's. Settle
    // before reading, or every value here is one run behind.
    await page.waitForTimeout(400);
    return page.$eval("#plot-activity", (el) =>
      Math.max(...el.data.flatMap((t) => t.y.filter((v) => v != null))));
  };
  const close = (got, want) => Math.abs(got - want) <= Math.abs(want) * 1e-9;

  // Left on Bq from the unit checks above: these probe the material key
  // through the total, which the volume scales and per kg would not.
  eq(await yTitle(), totalTitle, "the probes read the activity as a total");
  const volume = await page.$eval("#volume", (el) => el.value);
  const base = await solve();

  // A scenario, solved: the five-year button at a tokamak preset, which has
  // to come back with a point per row and the activity its flux makes. Then
  // that session exported and reopened, here rather than only at the end,
  // which the temperature probe below does not always reach, and early, while
  // the page holds the least, since the export clones the page and the reopen
  // loads a second copy: the preset, its flux line, the button and the 21 rows
  // have to come back with the peak.
  await page.selectOption("#spectrum-preset", "hcll-tf");
  await page.click("#scenario-five-years");
  const scenarioPeak = await solve();
  const scenarioPoints = await page.$eval("#plot-activity", (el) => el.data[0].x.length);
  eq(scenarioPoints === 21 && scenarioPeak > 0, true,
    `the five-year scenario solves at hcll-tf: ${scenarioPoints} steps, peak ${scenarioPeak.toExponential(4)} Bq`);
  const [scenarioDownload] = await Promise.all([page.waitForEvent("download"), page.click("#export")]);
  const scenarioPath = `${process.cwd()}/verify-session.html`;
  await scenarioDownload.saveAs(scenarioPath);
  const scenarioPage = await browser.newPage({ viewport: { width: 1400, height: 1600 } });
  let scenarioFetched = 0;
  await scenarioPage.route(`${ORIGIN}/**`, async (route) => {
    scenarioFetched++;
    await route.abort();
  });
  const scenarioErrors = [];
  scenarioPage.on("pageerror", (e) => scenarioErrors.push(e.message));
  await scenarioPage.goto(`file://${scenarioPath}`);
  await scenarioPage.waitForFunction(
    () => document.getElementById("status").textContent.startsWith("Restored"), null, { timeout: 60000 },
  ).catch(() => {});
  await scenarioPage.waitForTimeout(500);
  // The unit selects are not part of a session, as the scale toggles are not,
  // so the reopened page opens on its defaults: read it in Bq, as the run was.
  await scenarioPage.selectOption('.axis-scale[data-for="plot-activity"] [data-control="unit"]', "Bq");
  await scenarioPage.waitForTimeout(300);
  const reopened = await scenarioPage.evaluate(() => ({
    preset: document.getElementById("spectrum-preset").value,
    line: document.getElementById("preset-flux").textContent,
    live: !document.getElementById("use-preset-flux").disabled,
    rows: document.querySelectorAll("#schedule tr").length,
    peak: Math.max(...document.getElementById("plot-activity").data.flatMap((t) => t.y.filter((v) => v != null))),
  }));
  eq(reopened.preset === "hcll-tf" && reopened.line === fluxLine("hcll-tf") && reopened.live && reopened.rows === 21
    && reopened.peak === scenarioPeak && scenarioFetched === 0 && scenarioErrors.length === 0, true,
    "and its session reopens on the preset, its flux line and the 21 rows, with the same peak and no fetch");
  await scenarioPage.close();
  await page.click("#scenario-one-year");
  await page.fill('#schedule input[data-k="rate"]', "1e14");
  await page.selectOption("#spectrum-preset", offered[0]);
  const defaultAgain = await solve();
  if (defaultAgain === base) ok("and the default schedule and preset come back exactly");
  else fail(`after the scenario the default gave ${defaultAgain.toExponential(6)} against ${base.toExponential(6)}`);

  await page.fill("#volume", String(Number(volume) * 2));
  const doubled = await solve();
  if (close(doubled, base * 2)) ok("doubling the volume doubles the activity");
  else fail(`volume is missing from the material key: ${doubled.toExponential(4)} against ${(base * 2).toExponential(4)}`);

  await page.fill("#volume", volume);
  const restored = await solve();
  if (restored === base) ok("restoring the volume restores the answer exactly");
  else fail(`volume round trip drifted: ${restored.toExponential(6)} against ${base.toExponential(6)}`);

  const density = await page.$eval("#density", (el) => el.value);
  await page.fill("#density", String(Number(density) * 2));
  const denser = await solve();
  if (close(denser, base * 2)) ok("doubling the density doubles the activity");
  else fail(`density is missing from the material key: ${denser.toExponential(4)} against ${(base * 2).toExponential(4)}`);
  await page.fill("#density", density);

  // The flux. Shown in exponent form, since a number input showed 1e14 as
  // fifteen digits in a cell with room for eight, and read back the same way.
  // Doubling it doubles the activity to within the burn-up of the target over
  // a year, which is a fraction of a percent at 1e14; a half-typed value is
  // marked and the last good one kept rather than reaching the solver.
  const rateInput = '#schedule input[data-k="rate"]';
  eq(await page.$eval(rateInput, (el) => el.value), "1e14", "the flux reads as an exponent");
  await page.fill(rateInput, "2e");
  eq(await page.$eval(rateInput, (el) => el.classList.contains("invalid")), true, "a half-typed flux is marked");
  await page.fill(rateInput, "2e14");
  eq(await page.$eval(rateInput, (el) => el.classList.contains("invalid")), false, "and a whole one is not");
  const brighter = await solve();
  if (Math.abs(brighter / (base * 2) - 1) < 0.01) ok(`doubling the flux doubles the activity (${(brighter / base).toFixed(4)}x)`);
  else fail(`doubling the flux gave ${brighter.toExponential(4)} against ${(base * 2).toExponential(4)}`);
  await page.fill(rateInput, "1e14");
  const dimmed = await solve();
  if (dimmed === base) ok("and restoring it restores the answer exactly");
  else fail(`flux round trip drifted: ${dimmed.toExponential(6)} against ${base.toExponential(6)}`);

  // The composition itself, on a nuclide the fixtures carry, so this does not
  // fetch either. Fe57 activates differently from Fe56; equal answers would
  // mean the second run was solved against the first one's material.
  await page.fill('#composition input[data-k="name"]', "Fe57");
  const fe57 = await solve();
  if (fe57 !== base && fe57 > 0) ok(`changing the nuclide changes the answer (Fe57 ${fe57.toExponential(3)} Bq)`);
  else fail(`composition is missing from the material key: Fe57 gave ${fe57.toExponential(6)}`);
  await page.fill('#composition input[data-k="name"]', "Fe56");
  const back = await solve();
  if (back === base) ok("and changing it back restores the original exactly");
  else fail(`composition round trip drifted: ${back.toExponential(6)} against ${base.toExponential(6)}`);

  // Which nuclides get a name. Aluminium is the case that tells the rules
  // apart: its four largest peaks (Al28, Mg27, Na24 and its isomer) are all
  // gone within a week, so naming by peak leaves the whole of the years as
  // the grey "Other" line. Naming by who leads at some step has to put a name
  // on the largest series at the last step as well as at the first, and keep
  // the early leader too.
  await page.fill('#composition input[data-k="name"]', "Al27");
  await solve();
  const leaders = await page.$eval("#plot-activity", (el) => {
    // The total is drawn too, and is by construction the largest; the
    // question is which nuclide series leads, so it is left out here.
    const at = (i) => el.data
      .filter((t) => t.name !== "total")
      .map((t) => [t.name, t.y[i]])
      .filter(([, v]) => v != null)
      .sort((a, b) => b[1] - a[1])[0];
    return { first: at(0), last: at(el.data[0].y.length - 1), names: el.data.map((t) => t.name) };
  });
  if (leaders.last && leaders.last[0] !== "Other") ok(`the nuclide leading at the last step is named (${leaders.last[0]})`);
  else fail(`the last step's largest series is ${leaders.last ? leaders.last[0] : "nothing"}: ${leaders.names.join(", ")}`);
  if (leaders.first && leaders.first[0] !== "Other") ok(`and so is the one leading at the first (${leaders.first[0]})`);
  else fail(`the first step's largest series is ${leaders.first ? leaders.first[0] : "nothing"}`);
  await page.fill('#composition input[data-k="name"]', "Fe56");
  const ironAgain = await solve();
  if (ironAgain === base) ok("and iron comes back exactly");
  else fail(`iron drifted after aluminium: ${ironAgain.toExponential(6)} against ${base.toExponential(6)}`);

  // The temperature. Unlike the probes above it changes what is fetched, not
  // just what is built: the cross sections held are held at 294 K, so a run at
  // 600 K has to fetch again, solve against the new bytes rather than the ones
  // decoded into the old material, and come back to the original exactly when
  // the form does, from the bytes the page kept. Every failure here is a silent
  // one: a stale set of held nuclides would solve the 600 K run at 294 K and
  // report it as 600 K.
  const fetched = () => served + missed;
  const beforeHot = fetched();
  await page.fill("#temperature", "600");
  const hot = await solve();
  if (fetched() > beforeHot) ok(`changing the temperature refetches (${fetched() - beforeHot} requests)`);
  else fail("changing the temperature refetched nothing: the held nuclides were not invalidated");
  if (hot > 0 && hot !== base) ok(`and changes the answer (600 K: ${hot.toExponential(4)} Bq against ${base.toExponential(4)})`);
  else fail(`the 600 K run gave ${hot.toExponential(6)}: the same data as 294 K was solved`);
  const beforeCold = fetched();
  await page.fill("#temperature", "294");
  const cold = await solve();
  eq(fetched() - beforeCold, 0, "changing it back downloads nothing twice");
  if (cold === base) ok("and restores the original exactly");
  else fail(`temperature round trip drifted: ${cold.toExponential(6)} against ${base.toExponential(6)}`);
  // And a run that changes nothing about the data does not fetch: the
  // invalidation above must not have turned every run into a download.
  const beforeStill = fetched();
  await solve();
  if (fetched() === beforeStill) ok("a run at the same temperature refetches nothing");
  else fail(`a run at the same temperature made ${fetched() - beforeStill} requests`);

  // A chain library. The chain is parsed once and held, so a change to any of
  // its four libraries after a run has to start the session over, or the
  // dropdown moves and the held chain solves on. The new library's part of the
  // chain is fetched, and the rest is kept. The fixture server answers for any library from
  // the one fixture set, so the answer has to come back the same; what is
  // checked is that the fetch happened, and that the budget said so before the
  // run.
  await page.selectOption("#data-decay", "jeff-4.0");
  await page.waitForFunction(
    () => document.getElementById("budget").textContent.startsWith("The chain libraries changed"),
    null, { timeout: 5000 },
  ).then(
    () => ok("changing a chain library says the chain will be fetched again"),
    () => fail(`the budget did not notice the chain change: ${"see #budget"}`),
  );
  const beforeChain = fetched();
  const rechained = await solve();
  if (fetched() > beforeChain) ok(`changing a chain library fetches its part of the chain (${fetched() - beforeChain} requests)`);
  else fail("changing a chain library fetched nothing");
  if (rechained === base) ok("and, from the same fixtures, gives the same answer");
  else fail(`the rechained run gave ${rechained.toExponential(6)} against ${base.toExponential(6)}`);
  // A second keyword's pointer, resolved by the page for the new library.
  checkPointers("after the chain library change");
  await page.selectOption("#data-decay", "endf-b8.1");
  await solve();
  const beforeSettled = fetched();
  await solve();
  if (fetched() === beforeSettled) ok("and a run after that refetches nothing again");
  else fail(`a run after the chain change made ${fetched() - beforeSettled} requests`);

  // The session export. The file it writes is this page with the setup and
  // the results inside it, so the check is to open that file in a fresh page
  // with the data origin unreachable and find the run there: the same peak,
  // the same schedule, the same material, and no request for data.
  const [sessionDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.click("#export"),
  ]);
  const sessionPath = `${process.cwd()}/verify-session.html`;
  await sessionDownload.saveAs(sessionPath);
  const sessionBytes = (await readFile(sessionPath)).length;
  if (/^yani_session_.*\.html$/.test(sessionDownload.suggestedFilename())) {
    ok(`the session exports as one file (${(sessionBytes / 1048576).toFixed(2)} MB)`);
  } else {
    fail(`the session export is named ${sessionDownload.suggestedFilename()}`);
  }
  const sessionPage = await browser.newPage({ viewport: { width: 1400, height: 1600 } });
  let fetchedOffline = 0;
  await sessionPage.route(`${ORIGIN}/**`, async (route) => {
    fetchedOffline++;
    await route.abort();
  });
  const restoredErrors = [];
  sessionPage.on("pageerror", (e) => restoredErrors.push(e.message));
  await sessionPage.goto(`file://${sessionPath}`);
  await sessionPage.waitForFunction(
    () => document.getElementById("status").textContent.startsWith("Restored"),
    null, { timeout: 60000 },
  ).then(
    () => ok("the exported file opens on the saved session"),
    () => fail("the exported file did not restore its session"),
  );
  // The units are the page's, not the session's, and it opens on Bq/kg.
  await sessionPage.selectOption('.axis-scale[data-for="plot-activity"] [data-control="unit"]', "Bq");
  await sessionPage.waitForTimeout(500);
  const restoredPeak = await sessionPage.$eval("#plot-activity", (el) =>
    Math.max(...el.data.flatMap((t) => t.y.filter((v) => v != null))));
  if (restoredPeak === base) ok("with the run's results on the charts, to the last digit");
  else fail(`the sessionPage activity is ${restoredPeak} against ${base}`);
  const restoredForm = await sessionPage.evaluate(() => ({
    material: document.querySelector('#composition input[data-k="name"]').value,
    rows: document.querySelectorAll("#schedule tr").length,
    temperature: document.getElementById("temperature").value,
    preset: document.getElementById("spectrum-preset").value,
    inventorySteps: Number(document.getElementById("inventory-step").max) + 1,
  }));
  eq(restoredForm.material, "Fe56", "and the material back on the form");
  eq(restoredForm.rows, schedule.length, "and the schedule");
  eq(restoredForm.temperature, "294", "and the temperature");
  eq(restoredForm.preset, offered[0], "and the spectrum preset");
  eq(restoredForm.inventorySteps, schedule.length, "and the stepped charts sized to the run");
  eq(fetchedOffline, 0, "with nothing fetched from the data origin");
  if (restoredErrors.length) fail(`the exported file raised: ${restoredErrors.slice(0, 3).join(" | ")}`);
  else ok("and no errors in the exported file");

  // The same file with an nmm material in its setup, for the fields that the
  // steel above has no use for.
  const sessionHtml = await readFile(sessionPath, "utf8");
  const carried = /(<script[^>]*id="yani-session"[^>]*>)([^<]*)/;
  const session = JSON.parse(gunzipSync(Buffer.from(sessionHtml.match(carried)[2].trim(), "base64")));
  session.setup.material = {
    kind: "library", library: "nmm", name: "Pb-17Li", pressure: null, enrichment: 90, volume: 5,
  };
  await writeFile(sessionPath, sessionHtml.replace(carried,
    (_, tag) => tag + gzipSync(JSON.stringify(session)).toString("base64")));
  await sessionPage.goto(`file://${sessionPath}`);
  await sessionPage.waitForFunction(
    () => /5 cm3, .*, Pb-17Li/.test(document.getElementById("material-status").textContent),
    null, { timeout: 60000 },
  ).then(
    () => ok("an nmm material is restored from a saved session"),
    () => fail("a saved session did not restore its nmm material"),
  );
  eq(await sessionPage.evaluate(() => [
    document.querySelector('#material-panel [aria-selected="true"]').dataset.tab,
    document.getElementById("nmm-select").value,
    document.getElementById("enrichment-field").hidden,
    document.getElementById("enrichment").value,
  ].join(",")), "nmm,Pb-17Li,false,90", "with its tab, name and enrichment on the form");
  await sessionPage.close();

  await page.screenshot({ path: "verify-light.png", fullPage: true });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.click("#run");
  await page.waitForTimeout(2000);
  await page.screenshot({ path: "verify-dark.png", fullPage: true });
  ok("screenshots written: verify-light.png, verify-dark.png");
  }  // haveFixtures

  // The single-file property, checked by behaviour rather than by text.
  if (foreign.length === 0) {
    ok("self-contained: nothing fetched except nuclear data");
  } else {
    fail(`page fetched ${foreign.length} foreign resources: ${foreign.slice(0, 5).join(", ")}`);
  }

  if (errors.length) fail(`console errors: ${errors.slice(0, 5).join(" | ")}`);
  else ok("no console errors");

  await checkPythonTab(browser);

  await browser.close();
}

// --- the Python tab --------------------------------------------------------

const PYODIDE_CDN = "https://cdn.jsdelivr.net/";
// Where yani comes from when the page installs the PyPI release, and
// where micropip finds plotly, which Pyodide does not carry.
const PYPI = ["https://pypi.org/", "https://files.pythonhosted.org/"];
const RUN_TIMEOUT = 600_000;

/// The form's own run of the setup `fill` puts on it, in a context of its own
/// whose requests to the data origin are answered by the fixture release
/// serve.mjs serves at `base`, the release the Python tab reads. Answers the
/// totals the form draws at every step, which are the solver's own `activity`,
/// `decay_heat` and `contact_dose`.
///
/// A download that keeps failing stops the run and names the nuclide, rather
/// than solving as though it did not react, and the next run fetches it.
async function checkDownloadFailure(browser) {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  let failing = true;
  let asked = 0;
  await page.route(`${ORIGIN}/**`, async (route) => {
    const url = route.request().url();
    if (new URL(url).pathname.endsWith("/neutron/Fe56.arrow/reactions.arrow")) {
      asked++;
      if (failing) {
        await route.fulfill({ status: 503, body: "" });
        return;
      }
    }
    const found = await fixtureBody(url);
    if (!found) {
      await route.fulfill({ status: 404, body: "" });
      return;
    }
    const want = (route.request().headers().range || "").match(/^bytes=(\d+)-(\d+)$/);
    if (!want) {
      await route.fulfill({ status: 200, body: found.body });
      return;
    }
    const start = Number(want[1]);
    const end = Math.min(Number(want[2]), found.body.length - 1);
    await route.fulfill({
      status: 206,
      headers: { "content-range": `bytes ${start}-${end}/${found.body.length}` },
      body: found.body.subarray(start, end + 1),
    });
  });
  const finished = async () => {
    await page.waitForTimeout(200);
    await page.waitForFunction(() => !document.getElementById("run").disabled
      && /^(Done|$)/.test(document.getElementById("status").textContent), null, { timeout: 300000 });
  };
  try {
    await page.goto(`file://${process.cwd()}/dist/index.html`);
    await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready"), null, { timeout: 30000 });
    await page.click('[data-tab="custom"]');
    await page.fill('#composition input[data-k="name"]', "Fe56");
    await page.fill("#density", "7.874");
    await page.fill("#volume", "1000");
    await page.waitForFunction(() => {
      const el = document.getElementById("plot-material");
      return el.data && el.data[0].y[0] === "Fe56";
    }, null, { timeout: 10000 });
    await page.click("#run");
    await finished();
    const warning = await page.textContent("#warning");
    const stopped = !(await page.textContent("#status")).startsWith("Done");
    eq(stopped && /^Could not download Fe56's cross sections \(HTTP 503\), after retrying\./.test(warning)
      && !/published for [^.]*\bFe56\b/.test(warning), true,
      `a download that keeps failing stops the run and names it: ${warning.slice(0, 110)}`);
    const before = asked;
    failing = false;
    await page.click("#run");
    await finished();
    eq((await page.textContent("#status")).startsWith("Done") && asked > before, true,
      "and Run again fetches it and solves");
  } finally {
    await page.close();
  }
}

/// Its own context, so its requests to the data origin stay out of the Python
/// tab's count of what was asked of other origins.
async function formRun(browser, base, fill) {
  const context = await browser.newContext({ viewport: { width: 1400, height: 1000 } });
  // Path for path: serve.mjs answers the release's latest.json, manifest and
  // files under /fixtures/, Range and all. Playwright adds the CORS headers a
  // fulfilled cross-origin response needs.
  await context.route(`${ORIGIN}/**`, async (route) => {
    const { pathname } = new URL(route.request().url());
    await route.fulfill({ response: await route.fetch({ url: `${base}fixtures${pathname}` }) });
  });
  try {
    const page = await context.newPage();
    await page.goto(base);
    await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready"), null, { timeout: 60000 });
    await fill(page);
    await page.click("#run");
    // run() disables Run before its first await and enables it when it is
    // done: "Done in ..." then, or an empty status and the error in #warning.
    await page.waitForFunction(() => !document.getElementById("run").disabled
      && /^(Done|$)/.test(document.getElementById("status").textContent), null, { timeout: RUN_TIMEOUT });
    if (!(await page.textContent("#status")).startsWith("Done")) throw new Error(await page.textContent("#warning"));
    // Drawn in the same task that says Done, so settle before reading. The
    // charts open per kg; read them in the solver's own units, which is what
    // the script prints.
    await page.waitForTimeout(400);
    for (const [id, unit] of [["plot-activity", "Bq"], ["plot-heat", "W"], ["plot-dose", "Gy/h"]]) {
      const select = `.axis-scale[data-for="${id}"] select[data-control="unit"]`;
      if (await page.$(select)) await page.selectOption(select, unit);
    }
    await page.waitForTimeout(400);
    return await page.evaluate(() => {
      const total = (id) => {
        const el = document.getElementById(id);
        const trace = el.data && el.data.find((t) => t.name === "total");
        return trace ? trace.y.slice() : null;
      };
      return { activity: total("plot-activity"), decay_heat: total("plot-heat"), contact_dose: total("plot-dose") };
    });
  } finally {
    await context.close();
  }
}

/// The Python tab, served over http as GitHub Pages serves it, with the
/// fixtures as a data release beside it (serve.mjs).
///
/// What it covers: that the form starts without loading any of it, and that
/// the first open of the tab is what does; the iron example's activity and
/// decay heat, its plot, the batched download and its counter; a rerun that
/// fetches nothing; the form's setup opened in the editor and run, with all
/// of its figures drawn, and the form's own run of that setup giving the same
/// activity, decay heat and contact dose at every step; tracebacks, Stop, and
/// share links; and that nothing but Pyodide's CDN and PyPI is asked for from
/// another origin.
async function checkPythonTab(browser) {
  const { WHEEL, YANI_CORE_VERSION } = await import("./dist/config.js");
  const fixtureRoots = [FIXTURES, FETCHED_FIXTURES];
  const haveIron = fixtureRoots.some((d) => existsSync(`${d}/Fe56.arrow/version.json`))
    && fixtureRoots.some((d) => existsSync(`${d}/transmutation-endf-b8.1-sfr.arrow/decay`) || existsSync(`${d}/transmutation/decay.arrow`));

  const server = await serve({ port: 0 });
  const base = `http://127.0.0.1:${server.address().port}/`;
  const context = await browser.newContext({ viewport: { width: 1400, height: 1000 } });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(`PAGEERROR ${e.message}`));
  // Every request the page, its workers and its frames make, in order.
  const requests = [];
  context.on("request", (r) => requests.push(r.url()));
  const offOrigin = () => requests.filter((u) => !u.startsWith(base) && !/^(data|blob|about):/.test(u));
  const app = (fn, arg) => page.evaluate(fn, arg);
  const output = () => page.textContent("#py-output");
  const status = () => page.textContent("#py-status");
  const waitReady = () => page.waitForFunction(() => window.yaniScript && window.yaniScript.state === "ready", null, { timeout: RUN_TIMEOUT });
  const runCode = async (code) => {
    await app((c) => { window.yaniScript.setCode(c); window.yaniScript.run(); }, code);
    await page.waitForFunction(() => window.yaniScript.state !== "running"
      && /^(Finished|Failed)/.test(document.getElementById("py-status").textContent), null, { timeout: RUN_TIMEOUT });
    return output();
  };

  try {
    // -- The form does not load the Python tab -------------------------------
    // Pyodide, CodeMirror and the wheel are the Python tab's, and a visitor
    // who never opens it should not wait for, or download, any of them.
    const started = Date.now();
    await page.goto(`${base}?data=/fixtures/`);
    await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready"), null, { timeout: 60000 });
    const formMs = Date.now() - started;
    ok(`over http, the form is ready in ${formMs} ms`);
    eq(await app(() => self.crossOriginIsolated), true, "the page is cross-origin isolated");
    await page.waitForTimeout(1000);
    const early = requests.filter((u) => /\/(script|script-worker|fetcher|codemirror|config)\.js$|\.whl$/.test(u) || u.startsWith(PYODIDE_CDN) || PYPI.some((p) => u.startsWith(p)));
    eq(early.length, 0, "nothing of the Python tab is fetched before it is opened");

    // -- The first open ------------------------------------------------------
    const opened = Date.now();
    await page.click('.modes [data-mode="python"]');
    await waitReady();
    const openSeconds = (Date.now() - opened) / 1000;
    const booted = await status();
    ok(`the Python tab's first open starts Python in ${openSeconds.toFixed(1)} s: ${booted}`);
    eq(await page.$eval("#form-mode", (el) => el.hidden), true, "and hides the form");
    if (WHEEL) ok(`installed yani from ${WHEEL}, not PyPI`);
    else eq(booted.includes(`yani ${YANI_CORE_VERSION} `), true, `installed yani ${YANI_CORE_VERSION} from PyPI`);
    const titles = await app(() => [...document.getElementById("py-example").options].map((o) => o.text));
    eq(titles.join("|"), "Iron activation|Lithium breeding", "the examples menu");
    eq((await app(() => window.yaniScript.code())).startsWith("# Iron activation:"), true, "the editor opens on the iron example");

    // Completion of the yani API, from what the wheel has.
    await page.click("#py-editor .cm-content");
    await page.keyboard.press("Control+End");
    await page.keyboard.type("\nyani.PulseSch");
    const completion = page.locator(".cm-tooltip-autocomplete").first();
    await completion.waitFor({ timeout: 10_000 }).then(
      async () => eq((await completion.textContent()).includes("PulseSchedule"), true, "the editor completes yani's names"),
      () => fail("no completion list for yani."),
    );
    await page.keyboard.press("Escape");
    const examples = await app(() => {
      const select = document.getElementById("py-example");
      const out = {};
      for (const o of select.options) {
        window.confirm = () => true;
        select.value = o.value;
        select.dispatchEvent(new Event("change"));
        out[o.text] = window.yaniScript.code();
      }
      return out;
    });

    if (!haveIron) {
      console.log(`note  no Fe56 and chain fixtures under ${FIXTURES} or ${FETCHED_FIXTURES}: skipping the Python runs`);
      console.log("note  run node scripts/fetch-fixtures.mjs, or set YAMC_FIXTURES");
    } else {
      // -- The iron example ------------------------------------------------
      // One click, as a first visitor would.
      await app((c) => window.yaniScript.setCode(c), examples["Iron activation"]);
      const ran = Date.now();
      await page.click("#py-run");
      await page.waitForFunction(() => window.yaniScript.state === "ready"
        && /^(Finished|Failed)/.test(document.getElementById("py-status").textContent), null, { timeout: RUN_TIMEOUT });
      let out = await output();
      const runStatus = await status();
      ok(`the iron example: ${runStatus} (${((Date.now() - ran) / 1000).toFixed(1)} s)`);
      const rows = out.split("\n").filter((l) => /^\s*\d\.\d{3}e[+-]\d\d a\s/.test(l)).map((l) => l.trim().split(/\s+/));
      eq(rows.length, 11, "it prints the activity and decay heat at the end of every step");
      if (rows.length === 11) {
        const activity = rows.map((r) => Number(r[2]));
        const heat = rows.map((r) => Number(r[3]));
        eq(rows[0][4], "Mn56", "Mn56 leads the activity at shutdown");
        eq(rows[10][4], "Fe55", "and Fe55 ten years on");
        eq(activity.every((a, i) => a > 0 && (i === 0 || a <= activity[i - 1])), true, "the activity falls as the iron cools");
        eq(heat.every((h, i) => h > 0 && (i === 0 || h <= heat[i - 1])), true, "and so does the decay heat");
        ok(`  ${activity[0].toExponential(4)} Bq and ${heat[0].toExponential(4)} W at shutdown`);
      }
      eq(await app(() => window.yaniScript.plots), 1, "it draws its figure");
      eq(await page.getAttribute("#py-plots iframe", "sandbox"), "allow-scripts", "in a sandboxed frame");
      eq(await page.isVisible('[data-pypanel="plots"]'), true, "and the run lands on the Plots tab");
      await page.frameLocator("#py-plots iframe").locator(".main-svg").first().waitFor({ timeout: 30_000 }).then(
        () => ok("plotly drew the figure inside the frame"),
        () => fail("the figure's frame has no plotly chart in it"),
      );
      const counter = out.split("\n").filter((l) => l.startsWith("Downloaded "));
      const m = counter.length === 1 && counter[0].match(/^Downloaded (\d+) of (\d+) nuclides$/);
      eq(Boolean(m && m[1] === m[2]), true, `the download counter reaches M of M on one line (${counter.join(" | ")})`);
      const ironRun = await app(() => window.yaniScript.runFetch);
      eq(ironRun.batched > 1, true, `the downloads went out in batches (${ironRun.batched} of ${ironRun.requests} requests)`);
      ok(`  ${(ironRun.bytes / 1048576).toFixed(1)} MB of nuclear data in ${ironRun.requests} requests`);
      const fetched = await app(() => window.yaniScript.fetched);
      const chain = fetched.filter((f) => f.kind === "transmutation").map((f) => f.name).sort().join(",");
      eq(chain.includes("decay") && chain.includes("reactions"), true, `the chain came from the release (${chain})`);
      eq(fetched.some((f) => f.kind === "release" && f.library === "endf-b8.1"), true, "through the release's latest.json and manifest");
      eq(fetched.some((f) => f.kind === "neutron" && f.name === "Fe56"), true, "and Fe56's cross sections from its folder");

      // -- Reruns read the held data ---------------------------------------
      const held = ironRun.requests;
      await runCode(examples["Iron activation"]);
      eq((await app(() => window.yaniScript.runFetch)).requests, 0, `a rerun fetches nothing (the first made ${held} requests)`);

      // -- The form's setup, in the editor ----------------------------------
      // Iron on the form, opened in the Python tab: the script the download
      // writes, drawing its figures in the page instead of writing files. At
      // 450 K, which is between two published temperatures, so that the form is
      // held to the wheel's cross sections there too.
      const ironOnForm = async (p) => {
        await p.click('[data-tab="custom"]');
        await p.fill('#composition input[data-k="name"]', "Fe56");
        await p.fill("#density", "7.874");
        await p.fill("#volume", "1000");
        await p.fill("#temperature", "450");
        await p.waitForFunction(() => {
          const el = document.getElementById("plot-material");
          return el.data && el.data[0].y.length === 1 && el.data[0].y[0] === "Fe56";
        }, null, { timeout: 10000 });
      };
      await page.click('.modes [data-mode="form"]');
      await ironOnForm(page);
      page.once("dialog", (d) => d.accept());
      await page.click("#open-python");
      await page.waitForFunction(() => window.yaniScript.code().includes('"Fe56": 1'), null, { timeout: 10000 });
      let script = await app(() => window.yaniScript.code());
      eq(await page.$eval("#script-mode", (el) => !el.hidden), true, "Open it in the Python tab switches to the editor");
      eq(/^for figure in figures\.values\(\):\n {4}figure\.show\(\)$/m.test(script) && !script.includes("write_html"), true,
        "with the form's script, drawing its figures in the page");
      // Core's chain fixture carries no isomeric branching, which the form
      // reads as no branching at all and the wheel refuses to read as a part
      // of the release, so the script is pointed at none where the release
      // has none.
      const manifest = await (await fetch(`${base}fixtures/endf-b8.1/fixtures/manifest.json`)).json();
      if (!manifest.files.some((f) => f.path.startsWith("transmutation/branching.arrow/"))) {
        script = script.replace('yani.transmutation_branch_ratios = "endf-b8.1"', "yani.transmutation_branch_ratios = None");
      }
      // Every step's totals, at full precision, for the form to be held to, in
      // the solver's own units (formRun reads the charts in those too). Per kg
      // the two differ by design, by parts in 1e6: the page divides by the
      // mass of the material as set, the script by each step's inventory.
      script += "\nfor i, m in enumerate(steps):\n"
        + "    print(f\"step {i} {m.activity()!r} {m.decay_heat()!r} {m.contact_dose()!r}\")\n";
      out = await runCode(script);
      eq(/^Finished/.test(await status()), true, `the form's script runs (${await status()})`);
      const keptRanges = await page.evaluate(async () => (await (await caches.open("yani-online-data")).keys()).length);
      eq(keptRanges > 0, true, `the ranges downloaded are kept in Cache Storage for the next visit (${keptRanges})`);
      // The next visit drops what it kept of the library's other releases: a
      // page that asks for a file of the current release, here from what the
      // browser kept, deletes an entry planted for an older one.
      const keys = await page.evaluate(async () => (await (await caches.open("yani-online-data")).keys()).map((r) => r.url));
      const sample = keys.find((k) => /^https:\/\/yamc-data\.xsplot\.com\/[^/]+\/[^/]+\/[^/]+\/[^/]+\/[^/?]+\?bytes=\d+-\d+$/.test(k));
      if (!sample) {
        fail(`no kept range of a release's file to prune around (${keys[0]})`);
      } else {
        const planted = sample.replace(/^(https:\/\/yamc-data\.xsplot\.com\/[^/]+\/)[^/]+\//, "$1an-older-release/");
        await page.evaluate(async (k) => (await caches.open("yani-online-data")).put(k, new Response("x")), planted);
        const next = await page.context().newPage();
        await next.goto(page.url());
        await next.waitForFunction(() => window.yaniSharedFetch);
        const [url, range] = sample.split("?");
        const answer = await next.evaluate(([u, r]) => window.yaniSharedFetch(u, r, u).then((a) => a.status), [url, range]);
        let left = [];
        for (let t = 0; t < 50; t++) {
          left = await next.evaluate(async () => (await (await caches.open("yani-online-data")).keys()).map((r) => r.url));
          if (!left.includes(planted)) break;
          await new Promise((r) => setTimeout(r, 100));
        }
        eq(answer === 206 && !left.includes(planted) && left.length === keys.length, true,
          `the next visit drops the entries of the library's other releases, and keeps the current one's (${left.length} of ${keys.length} kept)`);
        await next.close();
      }
      const scriptSteps = [...out.matchAll(/^step \d+ (\S+) (\S+) (\S+)$/gm)].map((m) => m.slice(1).map(Number));
      const peak = Math.max(0, ...scriptSteps.map(([activity]) => activity));
      eq(peak > 0, true, `peak activity ${peak.toExponential(4)} Bq`);
      const captions = await app(() => [...document.querySelectorAll("#py-plots figcaption span")].map((el) => el.textContent));
      eq(captions.join("|"), "Activity|Decay heat|Contact dose rate, at the surface|Inventory at the final step|Decay photon lines, final step",
        "and draws the form's five figures, through figure.show()");

      // -- The same numbers as the form --------------------------------------
      // The form's own run of the same setup, on the same release. Its totals
      // come from crates/yani-wasm and the script's from the yani wheel: two
      // builds of the same solver, from the same commit when the page is built
      // with --wheel, as CI builds it. They agree to the last bit or two, so
      // anything past 1e-12 is a disagreement, not rounding.
      let form = null;
      try {
        form = await formRun(browser, base, ironOnForm);
      } catch (e) {
        fail(`the form's own run of the setup: ${e.message || e}`);
      }
      if (form) {
        eq(form.activity ? form.activity.length : 0, scriptSteps.length, "the form's run has the script's steps");
        let compared = 0;
        let worst = 0;
        for (const [k, key] of ["activity", "decay_heat", "contact_dose"].entries()) {
          (form[key] || []).forEach((value, i) => {
            // A value the chart floors off its log axis is drawn as null.
            if (value == null || !scriptSteps[i]) return;
            const want = scriptSteps[i][k];
            const scale = Math.max(Math.abs(value), Math.abs(want));
            worst = Math.max(worst, scale ? Math.abs(value - want) / scale : 0);
            compared++;
          });
        }
        if (scriptSteps.length && compared === 3 * scriptSteps.length && worst <= 1e-12) {
          ok(`the form gives the script's numbers: activity, decay heat and contact dose at ${scriptSteps.length} steps, ` +
            `at most ${worst.toExponential(1)} apart`);
        } else {
          fail(`the form and its script: ${compared} of ${3 * scriptSteps.length} step totals compared, up to ${worst.toExponential(2)} apart`);
        }
      }

      // -- A figure partway down is drawn where it stands ------------------
      // A plotly method answering the figure it was called on is building
      // it, not asking to see it, so only the bare `figure` line draws.
      out = await runCode([
        "import plotly.graph_objects as go",
        "figure = go.Figure()",
        "figure.add_scatter(x=[1, 2], y=[3, 4])",
        "figure.update_layout(title='first')",
        "figure",
        "second = go.Figure(layout={'title': 'second'})",
        "second",
        "x = 1",
      ].join("\n"));
      const drawn = await app(() => [...document.querySelectorAll("#py-plots figcaption span")].map((el) => el.textContent));
      eq(drawn.join("|"), "first|second", "a figure line partway down is drawn, in order, and add_scatter draws nothing");
    }

    // -- Errors ---------------------------------------------------------------
    let out = await runCode("import yani\n\nx = 1\nyani.Material({'Fe56': 1.0}, -1.0).nonexistent\n");
    eq(/File "yani_run\.py", line 4/.test(out), true, "a traceback points at the script's line");
    eq(!out.includes("_pyodide") && !out.includes("eval_code"), true, "and hides Pyodide's frames");
    eq(/^Failed/.test(await status()), true, "the status says Failed");
    out = await runCode("def f(:\n  pass\n");
    eq(out.includes("SyntaxError"), true, "a syntax error is reported");

    // -- Stop -----------------------------------------------------------------
    await app((c) => { window.yaniScript.setCode(c); window.yaniScript.run(); }, "import time\nwhile True:\n    time.sleep(0.01)\n");
    await page.waitForFunction(() => window.yaniScript.state === "running");
    await page.waitForTimeout(500);
    await page.click("#py-stop");
    await waitReady();
    out = await output();
    eq(out.includes("KeyboardInterrupt"), true, "Stop interrupts Python");

    // -- Share link -------------------------------------------------------------
    const shared = "import yani\nprint('shared', yani.__version__)\n";
    await app((c) => window.yaniScript.setCode(c), shared);
    await page.click("#py-share");
    await page.waitForFunction(() => location.hash.startsWith("#code="));
    const second = await context.newPage();
    await second.goto(page.url());
    await second.waitForFunction(() => window.yaniScript, null, { timeout: 60000 });
    eq(await second.evaluate(() => window.yaniScript.code()), shared, "a shared link opens the Python tab on the same code");
    await second.close();

    // -- Live origin ------------------------------------------------------------
    // The iron example against the published release, which the native wheel
    // answers with these rows (yani-core 0.21.0 on release 2026-10-10.1, and
    // 0.21.3 on 2026-10-12.1).
    if (process.argv.includes("--live")) {
      const live = await context.newPage();
      await live.goto(base);
      await live.click('.modes [data-mode="python"]');
      await live.waitForFunction(() => window.yaniScript && window.yaniScript.state === "ready", null, { timeout: RUN_TIMEOUT });
      const liveStarted = Date.now();
      await live.evaluate((c) => { window.yaniScript.setCode(c); window.yaniScript.run(); }, examples["Iron activation"]);
      await live.waitForFunction(() => window.yaniScript.state === "ready"
        && /^(Finished|Failed)/.test(document.getElementById("py-status").textContent), null, { timeout: 1_800_000 });
      const liveOut = await live.textContent("#py-output");
      const liveFetch = await live.evaluate(() => window.yaniScript.runFetch);
      ok(`live: ${await live.textContent("#py-status")}, ${liveFetch.requests} requests, ${((Date.now() - liveStarted) / 1000).toFixed(0)} s`);
      for (const row of [
        " 0.000e+00 a        5.9805e+14       1.4460e+02   Mn56",
        " 1.000e+01 a        1.9255e+13       1.8027e-02   Fe55",
      ]) {
        eq(liveOut.includes(row), true, `live: the published data gives the native wheel's row "${row.trim()}"`);
      }
      await live.close();
    }

    // -- What the page asked for --------------------------------------------------
    const foreign = offOrigin().filter((u) => !u.startsWith(PYODIDE_CDN) && !PYPI.some((p) => u.startsWith(p))
      && !(process.argv.includes("--live") && u.startsWith(`${ORIGIN}/`)));
    eq(foreign.length, 0, `nothing off-origin but Pyodide's CDN and PyPI${foreign.length ? `: ${foreign.slice(0, 5).join(", ")}` : ""}`);
    if (WHEEL) {
      eq(requests.some((u) => u.startsWith("https://pypi.org/pypi/yani/")), false, "and yani is not asked of PyPI");
    }
    if (errors.length) fail(`Python tab page errors: ${errors.slice(0, 5).join(" | ")}`);
    else ok("no page errors in the Python tab");
    await page.screenshot({ path: "verify-python.png" });
  } catch (e) {
    fail(`Python tab: ${e.stack || e}`);
  } finally {
    await context.close();
    server.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
