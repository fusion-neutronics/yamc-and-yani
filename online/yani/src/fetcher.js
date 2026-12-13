// The Python worker's network, for the requests it makes in batches.
//
// Copied from yamc-online's src/fetcher.js, which the yani wheel's data
// fetcher hook shares with yamc-core's: a fix to one belongs in both.
//
// The Python worker cannot await anything during a run: the wheel's downloader
// is blocking Rust, so its requests used to be synchronous XMLHttpRequests made
// one after another, a round trip each. When the downloader has a batch of
// independent requests it hands all of them to this worker and blocks on
// `Atomics.wait`; this worker fetches them concurrently with ordinary async
// fetch(), writes each answer into shared memory, and wakes it.
//
// Message, Python worker to this worker:
//   { requests: [[url, range], ...], ctl, arena, dataOrigin }
// `ctl` is an Int32Array on a SharedArrayBuffer: ctl[0] counts the requests
// answered, and request i's status, offset and length are at 1 + 3i. `arena`
// is a growable SharedArrayBuffer the bodies are appended to. Status 0 means
// the request did not complete. Each answer is also reported to the page, on
// the port it handed over at start, as a `fetch` message.

const PUBLISHED_ORIGIN = "https://yamc-data.xsplot.com/";
// Requests in flight at once. The data origin speaks HTTP/2, so they share
// one connection, and a ranged request costs its round trip rather than its
// bytes: the form's own fetch measured the same closure at 38 s with 12 in
// flight and 21 s with 48 (dev-readme.md).
const CONCURRENCY = 32;

let page = null;
// Whether the page answers `get` requests (it does from the shared store on);
// set by the Python worker when it hands the port over.
let sharing = false;
// Requests awaiting the page's answer, by id.
const pending = new Map();
let nextId = 0;

/// Ask the page for `url` (or its `range`), as `{ status, body, reused }`.
function viaPage(url, range, target) {
  const id = nextId++;
  return new Promise((resolve) => {
    pending.set(id, resolve);
    page.postMessage({ type: "get", id, url, range, target });
  });
}

async function answer(i, [url, range], ctl, arena, dataOrigin, alloc) {
  const target = url.startsWith(PUBLISHED_ORIGIN) ? dataOrigin + url.slice(PUBLISHED_ORIGIN.length) : url;
  const started = performance.now();
  let status = 0;
  let body = null;
  let reused = 0;
  try {
    // The browser's HTTP cache is left on, as for the synchronous path: a file
    // the form already fetched for the same run (the chain, each nuclide's
    // header) is answered from it rather than downloaded again. The release's
    // files are immutable, and latest.json, the one object that changes, is
    // asked for with a release-check query that changes every hour,
    // so nothing older than that can be served.
    if (page && sharing) {
      // Through the page, which holds what the form and earlier scripts
      // downloaded and fetches only what it does not (bytestore.js).
      const got = await viaPage(url, range, target);
      status = got.status;
      body = got.body;
      reused = got.reused;
    } else {
      const response = await fetch(target, { headers: range == null ? {} : { Range: range } });
      status = response.status;
      // Only a success carries a body worth handing over, as in the
      // synchronous path.
      if (response.ok) body = new Uint8Array(await response.arrayBuffer());
    }
  } catch {
    status = 0;
  }
  let offset = 0;
  const length = body ? body.length : 0;
  if (body) {
    try {
      offset = alloc(length);
      new Uint8Array(arena, offset, length).set(body);
    } catch {
      // Bigger than a batch may hold, or memory ran out. Status 0 makes the
      // downloader ask for it again on its own, which goes the synchronous
      // way. Every request is answered whatever happens: the Python worker
      // is waiting for all of them.
      status = 0;
    }
  }
  ctl[1 + 3 * i] = status;
  ctl[2 + 3 * i] = offset;
  ctl[3 + 3 * i] = status === 0 ? 0 : length;
  Atomics.add(ctl, 0, 1);
  Atomics.notify(ctl, 0);
  if (page) {
    // `bytes` is what came over the network, `reused` what the page already
    // held, so the tab's count of downloaded data stays the download.
    const fetchedBytes = status === 0 ? 0 : Math.max(0, length - reused);
    page.postMessage({ type: "fetch", url, range, status, bytes: fetchedBytes, reused, ms: performance.now() - started, batched: true });
  }
}

async function batch({ requests, ctl, arena, dataOrigin }) {
  // The bodies are appended to the arena, which grows as they arrive. This
  // worker is one thread, so the allocation needs no lock.
  let used = 0;
  const alloc = (length) => {
    const need = used + length;
    if (need > arena.maxByteLength) throw new RangeError("the batch is full");
    if (need > arena.byteLength) arena.grow(Math.min(arena.maxByteLength, Math.max(need, 2 * arena.byteLength)));
    const offset = used;
    used = need;
    return offset;
  };
  let next = 0;
  const lane = async () => {
    while (next < requests.length) {
      const i = next++;
      await answer(i, requests[i], ctl, arena, dataOrigin, alloc);
    }
  };
  await Promise.all(Array.from({ length: Math.min(CONCURRENCY, requests.length) }, lane));
}

self.onmessage = (event) => {
  if (event.data.port) {
    page = event.data.port;
    sharing = Boolean(event.data.sharing);
    page.onmessage = ({ data }) => {
      if (data.type !== "got") return;
      const resolve = pending.get(data.id);
      pending.delete(data.id);
      if (resolve) resolve({ status: data.status, body: data.body, reused: data.reused || 0 });
    };
    return;
  }
  batch(event.data);
};
