// The Pyodide and the yamc or yani release a page is built for, worked out
// rather than pinned, so nothing has to be bumped by hand after a release.
//
// Pyodide is the version ci-pyodide.yml builds the wheels against: a Pyodide
// wheel's platform tag is that Pyodide's ABI, so the page has to run the same
// one. The release is the newest on PyPI: the one just published when the docs
// and the pages deploy at the end of a release run (ci-python.yml), and the
// latest one when they deploy on a merge to main.

import { readFile } from "node:fs/promises";

const WORKFLOW = new URL("../.github/workflows/ci-pyodide.yml", import.meta.url);

export async function pyodideVersion() {
  const m = (await readFile(WORKFLOW, "utf8")).match(/^\s*PYODIDE_VERSION:\s*"?([\w.]+)"?\s*$/m);
  if (!m) throw new Error(`no PYODIDE_VERSION in ${WORKFLOW.pathname}`);
  return m[1];
}

async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

/// The newest PyPI release of `project`, which must carry a wheel for `pyodide`.
export async function latestRelease(project, pyodide) {
  const [lock, release] = await Promise.all([
    getJson(`https://cdn.jsdelivr.net/pyodide/v${pyodide}/full/pyodide-lock.json`),
    getJson(`https://pypi.org/pypi/${project}/json`),
  ]);
  const platform = `pyemscripten_${lock.info.abi_version}_${lock.info.arch}`;
  const { version } = release.info;
  if (!release.urls.some((f) => f.filename.endsWith(`-${platform}.whl`))) {
    throw new Error(`${project} ${version} on PyPI has no wheel for Pyodide ${pyodide} (${platform}); release ${project}, or build with --wheel`);
  }
  return version;
}

/// The version in a wheel's file name: yamc-0.5.0-cp310-abi3-....whl -> 0.5.0
export const wheelVersion = (filename) => filename.split("-")[1];
