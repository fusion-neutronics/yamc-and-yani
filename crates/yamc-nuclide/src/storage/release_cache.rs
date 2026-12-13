//! Library keywords resolved against the published release layout, with every
//! downloaded file verified against its release manifest.
//!
//! Per library keyword, once per process:
//!
//! 1. `<origin>/<keyword>/latest.json` names the current release. It is asked
//!    for with a query naming the current one-hour window
//!    ([`super::release::pointer_url`]), so the CDN's edge answers the
//!    processes that start in one window from one read of the origin, and a
//!    copy it holds from an earlier window does not decide the release. Its
//!    `format_version` must be one this build reads
//!    ([`super::release::SUPPORTED_FORMAT_VERSIONS`]). The answer is kept in
//!    the cache under its window (see "The held pointer" below), and a
//!    process that starts later in the same window reads that and asks the
//!    origin nothing.
//! 2. The release's `manifest.json` is fetched (or read back from the cache),
//!    checked against the pointer's size and sha256, and kept in memory and in
//!    the cache beside the release's files.
//! 3. Every file the run needs is served from
//!    `<cache root>/<keyword>/<release>/<path>`, downloaded first when it is
//!    not there: streamed to a temporary file, counted and hashed while
//!    streaming, compared with the manifest entry, fsynced, and renamed into
//!    place. A mismatch is a hard error naming the file.
//!
//! One release per library per process. When the pointer names a newer
//! release than the one the cache holds, every file of that library this run
//! reads comes from the new release (downloaded as needed), and the switch is
//! logged once; files of two releases are never combined.
//!
//! An unreachable origin is not an error when the data is already local. If
//! the pointer or the manifest cannot be fetched for a transport reason (DNS,
//! connect, timeout, TLS, a 5xx), the newest cached release that holds every
//! file the run asks for is used, the fact is logged once, and that release is
//! what the run's provenance records. Only a file missing from the cache is an
//! error then, and the error says no connection was available.
//!
//! The cache layout:
//!
//! ```text
//! <cache root>/<keyword>/latest.<window>.json
//! <cache root>/<keyword>/<release>/manifest.json
//! <cache root>/<keyword>/<release>/neutron/<Nuclide>.arrow/<section>
//! <cache root>/<keyword>/<release>/photon/<Element>.arrow/<section>
//! <cache root>/<keyword>/<release>/transmutation/<subsection>.arrow/<section>
//! ```
//!
//! A file is only ever renamed into a release folder after it verified, so a
//! file that is present there is a verified one.
//!
//! # The held pointer
//!
//! `latest.<window>.json` is the pointer as the origin answered it, byte for
//! byte, named by the window it was fetched in
//! ([`super::release::held_pointer_name`]). Unlike a release's files it does
//! go stale, which is why its name says when: a process whose clock is in
//! that window uses it in place of a request, and one that starts later finds
//! no file under its own window's name, asks, and replaces it. So a machine
//! asks for a library's pointer at most once a window however many processes
//! it starts, and a warm cache serves a run with no request at all, and with
//! no wait when there is no connection.
//!
//! It is written only once the manifest it names has been read and matched,
//! and never trusted past that: a held pointer that does not parse, or whose
//! manifest can be had neither from the cache nor from the origin, is passed
//! over and the origin asked. A cache that cannot be written holds nothing
//! and every process asks, which is not an error.
//!
//! What it costs is the same as the window costs at the edge: a pointer that
//! moves is followed by this machine from the next window on. And within the
//! window a machine with no connection is resolved, not offline: a file its
//! held release lacks is then a failed download, where the offline fallback
//! would have looked for an older cached release that has it.
//!
//! # Byte-range fetches
//!
//! A load that names its MTs (activation) or its temperatures (transport at a
//! material temperature) reads a few batches of `reactions.arrow` and
//! `energy.arrow`, which are most of a nuclide's bytes. Those are fetched as
//! byte ranges when they can be verified, which is when the nuclide's
//! `version.json` gives a sha256 for every index entry the load needs (see
//! `nuclear_data_schema::reaction_ranges`). `version.json` is downloaded and
//! verified against the manifest first, so its hashes are as trustworthy as
//! the manifest's own. Each entry received is checked against its hash before
//! anything is cached, and a mismatch is a hard error naming the nuclide, the
//! file, the MT or temperature, and both hashes, not retried.
//!
//! The ranged copy is spliced and cached exactly as the raw-URL path caches
//! one (`url_cache::fetch_ranged`): under `temperatures/` or `subset/` in the
//! nuclide's folder, with a record of the labels or MTs it holds. Those paths
//! are not manifest paths, so a ranged copy is never taken for the whole
//! verified file, and the whole file, once downloaded for a load that needs
//! it, supersedes the copy.
//!
//! A release whose index carries no hash for some entry a load needs (a
//! library indexed before hashes existed) is fetched whole for that section,
//! verified against the manifest, as before. So is an origin that ignores the
//! `Range` header: the whole object it sends is checked against the manifest.
//!
//! # Prefetched replies
//!
//! A load of many nuclides calls `url_cache::prefetch` first, which asks
//! [`Registry::pending`] what each nuclide's download would fetch, fetches all
//! of it a batch of nuclides at a time with many requests in flight, and holds
//! the replies. The download here then takes a held reply in place of each
//! request it would have sent, and checks it exactly as it checks a reply from
//! the network: a whole file against the manifest as it is written, a range
//! against the index. A request with no held reply goes to the network.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use once_cell::sync::Lazy;
#[cfg(not(target_os = "emscripten"))]
use once_cell::sync::OnceCell;

#[cfg(not(target_os = "emscripten"))]
use super::release::{hash_files, parse_local_manifest, part_of, sha256_hex, PARTS};
use super::release::{
    held_pointer_name, held_pointer_window, parse_latest, parse_manifest, pointer_url,
    pointer_window, verify, write_atomically, DataRelease, LatestPointer, Manifest, ManifestFile,
    Release, StreamHash, LATEST, MANIFEST,
};
use super::url_cache::{
    cache_root, drop_superseded, fetch_ranged, get_path_lock, ranged, ranges_section,
    section_covered, sections_for, transmutation_sections, DataKind, Ranged,
};
#[cfg(not(target_os = "emscripten"))]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// How long each phase of a request may take.
///
/// The first contact with the origin is `latest.json`, a few hundred bytes, so
/// its budget is short: an offline machine whose DNS fails is told so at once,
/// and one whose packets vanish waits at most
/// `pointer_attempts * (connect or pointer timeout)` before falling back to the
/// cache, 2 x 3 s with the defaults. A data file is bounded per read rather
/// than in total, since a 190 MB actinide on a slow link legitimately takes
/// minutes, but a stalled one must not hang forever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Timeouts {
    /// TCP and TLS connection setup, every request.
    pub connect: Duration,
    /// The whole `latest.json` request, per attempt.
    pub pointer: Duration,
    /// Attempts at `latest.json` before the origin is taken as unreachable.
    pub pointer_attempts: usize,
    /// Waiting for response headers, and for each read of a body.
    pub read: Duration,
}

impl Timeouts {
    /// The values every download uses. See the type's docs for why each is
    /// what it is; docs/developer/developer_info.md quotes them.
    pub(crate) const DEFAULT: Timeouts = Timeouts {
        connect: Duration::from_secs(3),
        pointer: Duration::from_secs(3),
        pointer_attempts: 2,
        read: Duration::from_secs(30),
    };
}

/// Build an HTTP client with `timeouts` applied.
#[cfg(not(target_os = "emscripten"))]
pub(crate) fn build_client(timeouts: Timeouts) -> reqwest::Result<reqwest::blocking::Client> {
    #[cfg(feature = "download-tls")]
    super::url_cache::ensure_tls_provider();
    reqwest::blocking::Client::builder()
        .connect_timeout(timeouts.connect)
        // On the blocking client this bounds the wait for headers and each
        // read of the body, not the transfer as a whole.
        .timeout(timeouts.read)
        .build()
}

/// What a download goes through: an HTTP client, or in a build with no
/// sockets of its own, the fetcher the host installed
/// ([`super::url_cache::set_host_fetcher`]).
#[cfg(not(target_os = "emscripten"))]
type Client = reqwest::blocking::Client;
#[cfg(target_os = "emscripten")]
struct Client;

/// A release folder in the cache, with its parsed manifest.
#[derive(Debug)]
struct CachedRelease {
    release: Release,
    /// `<cache root>/<keyword>/<release>`.
    dir: PathBuf,
}

impl CachedRelease {
    fn id(&self) -> &str {
        &self.release.manifest.release
    }

    fn record(&self, offline: bool) -> DataRelease {
        DataRelease {
            release: self.id().to_string(),
            manifest_sha256: self.release.manifest_sha256.clone(),
            format_version: self.release.manifest.format_version,
            offline,
            converters: self.release.manifest.converters.clone(),
            locally_processed: false,
            library: String::new(),
            citations: super::credits::citations(&self.release.manifest.keyword),
            terms: super::credits::terms(&self.release.manifest.keyword),
        }
    }
}

/// How a library resolved for this process.
#[derive(Debug)]
enum Library {
    /// The origin answered: files come from this release, downloaded as needed.
    Online {
        release: Box<CachedRelease>,
        /// `<origin>/<keyword>/<release>/`.
        base_url: String,
    },
    /// The origin could not be reached. The release is chosen on the first
    /// request (the newest cached one holding every file it needs) and then
    /// kept for the rest of the process.
    Offline {
        reason: String,
        candidates: Vec<Arc<CachedRelease>>,
        chosen: Mutex<Option<Arc<CachedRelease>>>,
    },
}

/// One library's resolution, made once: `None` until the first request.
type ResolutionSlot = Mutex<Option<Result<Arc<Library>, String>>>;

/// The per-process state: which release each library resolved to.
pub(crate) struct Registry {
    /// Scheme and host, with a trailing `/`.
    origin: String,
    /// Cache root; `None` resolves [`cache_root`] at each use.
    root: Option<PathBuf>,
    timeouts: Timeouts,
    #[cfg(not(target_os = "emscripten"))]
    client: OnceCell<reqwest::Result<Client>>,
    /// Keyword -> its resolution, success or failure, made once.
    libraries: Mutex<HashMap<String, Arc<ResolutionSlot>>>,
    /// Keyword -> the release the run used, for provenance.
    used: Mutex<BTreeMap<String, DataRelease>>,
    /// Seconds since the Unix epoch now: [`unix_seconds`], except in the tests,
    /// which set the time a process starts at.
    clock: Box<dyn Fn() -> u64 + Send + Sync>,
}

/// Seconds since the Unix epoch by the system clock, which is what picks the
/// window a pointer request names ([`pointer_url`]). A clock set before the
/// epoch reads as zero.
fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// The registry every keyword load goes through.
pub(crate) static REGISTRY: Lazy<Registry> =
    Lazy::new(|| Registry::new(super::url_cache::ORIGIN, None, Timeouts::DEFAULT));

/// The manifest of the release `keyword` resolves to; see
/// [`Registry::resolved_manifest`].
pub(crate) fn resolved_manifest(keyword: &str) -> Result<(Manifest, bool), String> {
    REGISTRY.resolved_manifest(keyword)
}

/// The release each library keyword resolved to in this process, keyed by
/// keyword. Only libraries a file was actually served from appear.
pub fn data_releases() -> BTreeMap<String, DataRelease> {
    REGISTRY.data_releases()
}

impl Registry {
    pub(crate) fn new(origin: &str, root: Option<PathBuf>, timeouts: Timeouts) -> Self {
        let origin = format!("{}/", origin.trim_end_matches('/'));
        Registry {
            origin,
            root,
            timeouts,
            #[cfg(not(target_os = "emscripten"))]
            client: OnceCell::new(),
            libraries: Mutex::new(HashMap::new()),
            used: Mutex::new(BTreeMap::new()),
            clock: Box::new(unix_seconds),
        }
    }

    /// This registry reading the time from `clock`, so a test decides which
    /// pointer window a process starts in.
    #[cfg(test)]
    fn with_clock(mut self, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        self.clock = Box::new(clock);
        self
    }

    fn root(&self) -> Result<PathBuf, String> {
        self.root.clone().or_else(cache_root).ok_or_else(|| {
            "Could not find a cache directory: the platform cache directory did not resolve"
                .to_string()
        })
    }

    #[cfg(not(target_os = "emscripten"))]
    fn client(&self) -> Result<&Client, String> {
        self.client
            .get_or_init(|| build_client(self.timeouts))
            .as_ref()
            .map_err(|e| format!("could not build an HTTP client: {e}"))
    }

    #[cfg(target_os = "emscripten")]
    fn client(&self) -> Result<&Client, String> {
        if super::url_cache::host_fetcher_installed() {
            Ok(&Client)
        } else {
            Err("no data fetcher is installed for this build; \
                 the host must call set_host_fetcher before downloading"
                .to_string())
        }
    }

    pub(crate) fn data_releases(&self) -> BTreeMap<String, DataRelease> {
        self.used.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn record_use(&self, keyword: &str, release: DataRelease) {
        self.used
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(keyword.to_string(), release);
    }

    /// The library's resolution, made on first use and kept for the process.
    fn library(&self, keyword: &str) -> Result<Arc<Library>, String> {
        let slot = self
            .libraries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(keyword.to_string())
            .or_default()
            .clone();
        let mut slot = slot.lock().unwrap_or_else(|p| p.into_inner());
        if slot.is_none() {
            *slot = Some(self.resolve(keyword).map(Arc::new));
        }
        slot.clone().expect("resolved above")
    }

    /// Which release is current: the pointer this machine already fetched in
    /// the current window when the cache holds it, otherwise the origin's
    /// answer, falling back to the cache when the origin cannot be reached.
    fn resolve(&self, keyword: &str) -> Result<Library, String> {
        let root = self.root()?;
        let library_dir = root.join(keyword);
        let now = (self.clock)();
        let held_path = library_dir.join(held_pointer_name(pointer_window(now)));
        // The copy an earlier process of this window kept. One that does not
        // parse, or whose release cannot be read after all (below), is not
        // worth more than asking again.
        if let Ok(bytes) = fs::read(&held_path)
            && let Ok(pointer) = parse_latest(keyword, &bytes)
        {
            let release_dir = library_dir.join(&pointer.release);
            match self.manifest(keyword, &pointer, &release_dir) {
                Ok(release) => return Ok(self.online(keyword, &pointer, release, release_dir)),
                Err(ManifestError::Unreachable(reason)) => {
                    return Ok(self.offline(keyword, &library_dir, reason));
                }
                Err(ManifestError::Invalid(_)) => {}
            }
        }
        let latest_url = pointer_url(&format!("{}{keyword}", self.origin), now);
        let bytes = match self.get_small(&latest_url, true) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Err(not_published_error(keyword, &latest_url)),
            Err(Unreachable(reason)) => return Ok(self.offline(keyword, &library_dir, reason)),
        };
        let pointer = parse_latest(keyword, &bytes)?;
        let release_dir = library_dir.join(&pointer.release);
        // Whether this process is the first to use the release, which is when
        // a switch from an older one is worth saying.
        let first_use = !release_dir.join(MANIFEST).is_file();
        let release = match self.manifest(keyword, &pointer, &release_dir) {
            Ok(release) => release,
            Err(ManifestError::Unreachable(reason)) => {
                return Ok(self.offline(keyword, &library_dir, reason));
            }
            Err(ManifestError::Invalid(e)) => return Err(e),
        };
        // Kept only now that the release it names has a manifest that matches
        // it, so a held pointer is one a run could be served from.
        hold_pointer(&library_dir, &held_path, &bytes);
        let previous = cached_releases(keyword, &library_dir)
            .into_iter()
            .find(|cached| cached.id() != pointer.release);
        if let (true, Some(previous), true) =
            (first_use, previous, crate::output::verbose().summary())
        {
            println!(
                "yamc: updated {keyword} from {} to {}: every {keyword} file this run reads \
                 comes from {}, downloaded and verified where the cache does not hold it yet.",
                previous.id(),
                pointer.release,
                pointer.release
            );
        }
        Ok(self.online(keyword, &pointer, release, release_dir))
    }

    /// The resolution to `pointer`'s release, whose files come from the cache
    /// or, where it does not hold them, from the origin.
    fn online(
        &self,
        keyword: &str,
        pointer: &LatestPointer,
        release: Release,
        release_dir: PathBuf,
    ) -> Library {
        Library::Online {
            base_url: format!("{}{keyword}/{}/", self.origin, pointer.release),
            release: Box::new(CachedRelease {
                release,
                dir: release_dir,
            }),
        }
    }

    /// The release's manifest: the cached copy when it matches the pointer,
    /// otherwise fetched, verified, and written to the cache.
    fn manifest(
        &self,
        keyword: &str,
        pointer: &LatestPointer,
        release_dir: &Path,
    ) -> Result<Release, ManifestError> {
        let cached = release_dir.join(MANIFEST);
        if let Ok(bytes) = fs::read(&cached)
            && let Ok(release) = parse_manifest(keyword, &bytes, Some(pointer))
        {
            return Ok(release);
        }
        let url = format!("{}{keyword}/{}", self.origin, pointer.manifest);
        let bytes = match self.get_small(&url, false) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                return Err(ManifestError::Invalid(format!(
                    "'{keyword}' {LATEST} names release {} but its manifest {url} answers 404. \
                     The release is not completely published; try again shortly.",
                    pointer.release
                )));
            }
            Err(Unreachable(reason)) => return Err(ManifestError::Unreachable(reason)),
        };
        let release =
            parse_manifest(keyword, &bytes, Some(pointer)).map_err(ManifestError::Invalid)?;
        write_atomically(&cached, &bytes).map_err(|e| {
            ManifestError::Invalid(format!("could not cache {}: {e}", cached.display()))
        })?;
        Ok(release)
    }

    /// The manifest of the release `keyword` resolves to, as a load would
    /// resolve it, and whether that is offline (the newest cached release,
    /// or the one a load already chose). Reads the pointer and the manifest,
    /// never the data.
    pub(crate) fn resolved_manifest(&self, keyword: &str) -> Result<(Manifest, bool), String> {
        let library = self.library(keyword)?;
        match &*library {
            Library::Online { release, .. } => Ok((release.release.manifest.clone(), false)),
            Library::Offline {
                reason,
                candidates,
                chosen,
            } => {
                let chosen = chosen.lock().unwrap_or_else(|p| p.into_inner()).clone();
                let release = chosen
                    .or_else(|| candidates.first().cloned())
                    .ok_or_else(|| {
                        format!(
                            "'{keyword}' could not be resolved: the data origin is unreachable \
                         ({reason}) and no release of it is cached"
                        )
                    })?;
                Ok((release.release.manifest.clone(), true))
            }
        }
    }

    /// The offline resolution: every cached release of the library, newest
    /// first, to choose from on the first request.
    fn offline(&self, keyword: &str, library_dir: &Path, reason: String) -> Library {
        Library::Offline {
            reason,
            candidates: cached_releases(keyword, library_dir)
                .into_iter()
                .map(Arc::new)
                .collect(),
            chosen: Mutex::new(None),
        }
    }

    /// GET a small object whole. `Ok(None)` is a 404. A transport failure or
    /// a 5xx that outlasts the retries is `Unreachable`.
    fn get_small(&self, url: &str, pointer: bool) -> Result<Option<Vec<u8>>, Unreachable> {
        let client = self.client().map_err(Unreachable)?;
        let attempts = if pointer {
            self.timeouts.pointer_attempts.max(1)
        } else {
            RETRY_DELAYS_MS.len() + 1
        };
        let mut last = String::new();
        for attempt in 0..attempts {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(
                    RETRY_DELAYS_MS[(attempt - 1).min(RETRY_DELAYS_MS.len() - 1)],
                ));
            }
            let timeout = pointer.then_some(self.timeouts.pointer);
            match get_small_once(client, url, timeout) {
                Ok((404, _)) => return Ok(None),
                Ok((200..=299, body)) => return Ok(Some(body)),
                Ok((status, _)) => last = format!("{url}: HTTP {status}"),
                Err(e) => last = e,
            }
        }
        Err(Unreachable(last))
    }

    /// What a load of `name` at `scope` would download from `keyword` now, or
    /// `None` when it would download nothing: every file is cached, the
    /// release does not publish the nuclide, or the origin is unreachable.
    ///
    /// Resolves the library if nothing has yet, as the download would first.
    /// For `url_cache::prefetch`, which fetches the files ahead of the
    /// download.
    pub(crate) fn pending(
        &self,
        keyword: &str,
        name: &str,
        kind: DataKind,
        scope: &crate::load_scope::LoadScope,
    ) -> Option<Pending> {
        let library = self.library(keyword).ok()?;
        let Library::Online { release, base_url } = &*library else {
            return None;
        };
        let dir = particle_dir(kind, name);
        let ranging = ranged(kind, scope);
        let needed = needed_files(keyword, release, &dir, &sections_for(kind, scope), name).ok()?;
        let sections: Vec<String> = needed
            .into_iter()
            .filter(|f| !held(release, f, ranging))
            .map(|f| section_name(f).to_string())
            .collect();
        (!sections.is_empty()).then(|| Pending {
            url: format!("{base_url}{dir}"),
            local: release.dir.join(&dir),
            sections,
        })
    }

    /// The local folder holding `sections` of `dir` (`neutron/Fe56.arrow`,
    /// `transmutation/decay.arrow`, ...) of `keyword`'s release, downloading
    /// and verifying whatever the cache lacks. `ranging` is which MTs or
    /// temperatures of the indexed sections the load reads, if only some.
    /// `what` names the data in messages.
    pub(crate) fn fetch_dir(
        &self,
        keyword: &str,
        dir: &str,
        sections: &[(&str, bool)],
        ranging: Ranged<'_>,
        what: &str,
    ) -> Result<PathBuf, String> {
        warn_known_gap(keyword, dir);
        let library = self.library(keyword)?;
        match &*library {
            Library::Online { release, base_url } => {
                let needed = needed_files(keyword, release, dir, sections, what)?;
                let local = release.dir.join(dir);
                self.record_use(keyword, release.record(false));
                if needed.iter().all(|f| held(release, f, ranging)) {
                    log_from_cache(keyword, release.id(), what, &local);
                    return Ok(local);
                }
                let lock = get_path_lock(&local);
                let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                let missing: Vec<&ManifestFile> = needed
                    .into_iter()
                    .filter(|f| !held(release, f, ranging))
                    .collect();
                if !missing.is_empty() {
                    self.download(keyword, release, base_url, dir, &missing, ranging, what)?;
                }
                Ok(local)
            }
            Library::Offline {
                reason,
                candidates,
                chosen,
            } => {
                let mut chosen = chosen.lock().unwrap_or_else(|p| p.into_inner());
                if chosen.is_none() {
                    let pick = candidates.iter().find(|c| {
                        needed_files(keyword, c, dir, sections, what)
                            .is_ok_and(|files| files.iter().all(|f| held(c, f, ranging)))
                    });
                    let Some(pick) = pick else {
                        return Err(offline_missing_error(
                            keyword,
                            reason,
                            candidates.first().map(|c| &**c),
                            dir,
                            sections,
                            ranging,
                            what,
                            &self.root()?,
                        ));
                    };
                    if crate::output::verbose().summary() {
                        println!(
                        "yamc: could not reach the nuclear-data origin for {keyword} ({reason}); \
                         using cached release {} (manifest sha256 {}), verified when it was \
                         downloaded.",
                        pick.id(),
                        pick.release.manifest_sha256
                    );
                    }
                    self.record_use(keyword, pick.record(true));
                    *chosen = Some(Arc::clone(pick));
                }
                let release = chosen.as_ref().expect("chosen above");
                let needed = needed_files(keyword, release, dir, sections, what)?;
                if needed.iter().any(|f| !held(release, f, ranging)) {
                    return Err(offline_missing_error(
                        keyword,
                        reason,
                        Some(release),
                        dir,
                        sections,
                        ranging,
                        what,
                        &self.root()?,
                    ));
                }
                let local = release.dir.join(dir);
                log_from_cache(keyword, release.id(), what, &local);
                Ok(local)
            }
        }
    }

    /// Download `files` of `dir` into the release folder, every byte verified.
    ///
    /// The sections `ranging` reads only some of go last, as byte ranges where
    /// the index lets them be verified: that needs the nuclide's
    /// `version.json`, which is among the others when it is not cached yet and
    /// so is in place, verified, by then. Whatever cannot be ranged is
    /// downloaded whole.
    #[allow(clippy::too_many_arguments)]
    fn download(
        &self,
        keyword: &str,
        release: &CachedRelease,
        base_url: &str,
        dir: &str,
        files: &[&ManifestFile],
        ranging: Ranged<'_>,
        what: &str,
    ) -> Result<(), String> {
        let local = release.dir.join(dir);
        let (ranged_files, mut whole): (Vec<&ManifestFile>, Vec<&ManifestFile>) = files
            .iter()
            .copied()
            .partition(|f| ranges_section(section_name(f), ranging));
        self.download_whole(keyword, release, base_url, &whole, what, &local)?;

        whole.clear();
        for file in ranged_files {
            if !self.download_ranged(keyword, release, base_url, dir, file, ranging, what)? {
                whole.push(file);
            }
        }
        self.download_whole(keyword, release, base_url, &whole, what, &local)
    }

    /// Fetch the byte ranges of `file` that `ranging` reads, verify each
    /// against the index in the cached `version.json`, and publish the spliced
    /// copy into the nuclide's folder.
    ///
    /// `Ok(false)` when the file is to be downloaded whole instead (see
    /// [`fetch_ranged`]); nothing has been written then.
    #[allow(clippy::too_many_arguments)]
    fn download_ranged(
        &self,
        keyword: &str,
        release: &CachedRelease,
        base_url: &str,
        dir: &str,
        file: &ManifestFile,
        ranging: Ranged<'_>,
        what: &str,
    ) -> Result<bool, String> {
        self.client()?;
        let local = release.dir.join(dir);
        let name = dir
            .rsplit('/')
            .next()
            .and_then(|n| n.strip_suffix(".arrow"))
            .unwrap_or(dir);
        let section = section_name(file);
        let staging = tempdir_in(&release.dir)?;
        let result = (|| -> Result<bool, String> {
            let Some(fetched) = fetch_ranged(
                &format!("{base_url}{dir}"),
                &staging,
                &local,
                section,
                ranging,
                name,
                Some(file),
            )
            .map_err(|e| e.to_string())?
            else {
                return Ok(false);
            };
            for path in &fetched.staged {
                let to = local.join(path);
                if let Some(parent) = to.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
                }
                fs::rename(staging.join(path), &to)
                    .map_err(|e| format!("could not publish {}: {e}", to.display()))?;
            }
            drop_superseded(&local, &fetched.staged);
            // A prefetch counts nuclides instead.
            if crate::output::verbose().progress() && !super::url_cache::batch::quiet() {
                if fetched.is_whole() {
                    println!(
                        "{what}: {keyword} release {}, the origin answered a range request for \
                         {section} with the whole file; downloaded and verified it, {} bytes -> {}",
                        release.id(),
                        fetched.bytes,
                        local.display()
                    );
                } else {
                    println!(
                        "{what}: {keyword} release {}, downloaded and verified {} byte range(s) of \
                         {section}, {} of its {} bytes -> {}",
                        release.id(),
                        fetched.spans,
                        fetched.bytes,
                        file.bytes,
                        local.display()
                    );
                }
            }
            Ok(true)
        })();
        fs::remove_dir_all(&staging).ok();
        result
    }

    /// Download `files` whole into the release folder, each verified, then
    /// publish them by rename.
    fn download_whole(
        &self,
        keyword: &str,
        release: &CachedRelease,
        base_url: &str,
        files: &[&ManifestFile],
        what: &str,
        local: &Path,
    ) -> Result<(), String> {
        if files.is_empty() {
            return Ok(());
        }
        let client = self.client()?;
        // Nothing halts a load's download, so it always places every file.
        let placed =
            fetch_into(client, base_url, files, &release.dir, None, &|| false)?.unwrap_or_default();
        // A section now held whole supersedes any ranged copy of it.
        let names: Vec<String> = files.iter().map(|f| section_name(f).to_string()).collect();
        drop_superseded(local, &names);
        // A prefetch counts nuclides instead.
        if crate::output::verbose().progress() && !super::url_cache::batch::quiet() {
            println!(
                "{what}: {keyword} release {}, downloaded and verified {} file(s), {} bytes -> {}",
                release.id(),
                files.len(),
                placed.downloaded_bytes,
                local.display()
            );
        }
        Ok(())
    }
}

/// What [`download_library`] did.
#[cfg(not(target_os = "emscripten"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryDownload {
    /// The library keyword.
    pub keyword: String,
    /// The release the keyword resolved to, which every file came from.
    pub release: String,
    /// Hex sha256 of that release's manifest, which pins every file in it.
    pub manifest_sha256: String,
    /// The folder holding the files: the release's folder in the cache, or
    /// the folder a copy was asked for.
    pub path: PathBuf,
    /// The parts fetched, in [`PARTS`] order: those asked for, or every part
    /// the release publishes.
    pub parts: Vec<String>,
    /// The files of those parts, all of which the folder now holds, and the
    /// sum of their sizes. The release's `NOTICE.md` is among them.
    pub file_count: usize,
    pub total_bytes: u64,
    /// How many of them were downloaded from the origin, and their size.
    pub downloaded: usize,
    pub downloaded_bytes: u64,
    /// How many were copied from the cache, which only a copy into a folder
    /// of its own does, and their size.
    pub copied: usize,
    pub copied_bytes: u64,
    /// How many the folder already held, each verified, so needed nothing.
    pub already_present: usize,
}

/// Fetch the release `keyword` resolves to now, whole or only its `parts`
/// (named as [`PARTS`] names them), with every file verified against the
/// release's manifest as a run's downloads are.
///
/// Without `path`, the files go into the release's folder in the cache, where
/// a run looks for them first, so every later run finds them with no
/// connection. Files the cache already holds are kept and not fetched again.
///
/// With `path`, the files go into that folder instead, as a copy to keep: its
/// `manifest.json` is the release's, byte for byte, so the folder is a local
/// library that every data setting can name, and `verify_folder` checks it.
/// Each file is copied from the cache when the cache holds it and the copy
/// verifies, and downloaded otherwise; nothing is added to the cache. The
/// folder must be new, empty or an earlier copy of the same release, and not
/// inside the cache. Files it already holds are re-hashed, kept when they
/// match the manifest and replaced when they do not. A copy of some parts
/// keeps the whole release's manifest, so `verify_folder` reports the other
/// parts' files missing.
///
/// The origin must answer: the release to fetch is the one it names. Each
/// nuclide's, element's or subsection's files are staged and renamed into
/// place together once all of them have verified, several folders at a time.
/// When a file fails, or `stop` is set, what is running finishes, nothing
/// more starts and the call fails; whatever is in place stays, so calling
/// again fetches only the rest.
#[cfg(not(target_os = "emscripten"))]
pub fn download_library(
    keyword: &str,
    parts: Option<&[&str]>,
    path: Option<&Path>,
    stop: Option<&AtomicBool>,
) -> Result<LibraryDownload, String> {
    REGISTRY.download_library(keyword, parts, path, stop)
}

/// Refuse a [`download_library`] request for a library that is not hosted,
/// or for parts that are none of [`PARTS`], without asking the origin
/// anything. Whether the release publishes the parts named is known only once
/// its manifest is read, so the download itself checks that.
#[cfg(not(target_os = "emscripten"))]
pub fn check_library_request(keyword: &str, parts: Option<&[&str]>) -> Result<(), String> {
    if !super::url_cache::is_keyword(keyword) {
        return Err(format!(
            "{keyword:?} is not a hosted library; the libraries are {}",
            super::url_cache::KEYWORDS.join(", ")
        ));
    }
    match parts {
        Some([]) => Err(
            "no parts are named: name at least one, or leave parts out to \
                         download every part of the library"
                .to_string(),
        ),
        Some(parts) => match parts.iter().find(|p| !PARTS.contains(p)) {
            Some(unknown) => Err(format!(
                "{unknown:?} is not a part of a library; the parts are {}",
                PARTS.join(", ")
            )),
            None => Ok(()),
        },
        None => Ok(()),
    }
}

#[cfg(not(target_os = "emscripten"))]
impl Registry {
    /// [`download_library`] through this registry.
    pub(crate) fn download_library(
        &self,
        keyword: &str,
        parts: Option<&[&str]>,
        path: Option<&Path>,
        stop: Option<&AtomicBool>,
    ) -> Result<LibraryDownload, String> {
        check_library_request(keyword, parts)?;
        // The folder is checked before the origin is asked anything.
        let dest = match path {
            Some(path) => Some(copy_destination(path, &self.root()?)?),
            None => None,
        };

        let library = self.library(keyword)?;
        let (release, base_url) = match &*library {
            Library::Online { release, base_url } => (release, base_url),
            Library::Offline { reason, .. } => {
                return Err(format!(
                    "'{keyword}' cannot be downloaded: the nuclear-data origin could not be \
                     reached ({reason}), and the release to download is the one it names. Runs \
                     still read the releases the cache holds."
                ));
            }
        };
        let id = release.id();
        let files = &release.release.manifest.files;
        let published: Vec<&str> = PARTS
            .into_iter()
            .filter(|part| files.iter().any(|f| part_of(&f.path) == Some(part)))
            .collect();
        let parts: Vec<&str> = match parts {
            None => published.clone(),
            Some(asked) => {
                if let Some(absent) = asked.iter().find(|p| !published.contains(p)) {
                    return Err(format!(
                        "'{keyword}' release {id} publishes no {absent} data; it publishes {}",
                        published.join(", ")
                    ));
                }
                PARTS.into_iter().filter(|p| asked.contains(p)).collect()
            }
        };
        // A file outside every part (the NOTICE.md crediting the library's
        // makers) goes with any selection, so the credit travels with the data.
        let selected: Vec<&ManifestFile> = files
            .iter()
            .filter(|f| part_of(&f.path).is_none_or(|p| parts.contains(&p)))
            .collect();

        let (into, cached) = match &dest {
            None => (release.dir.clone(), None),
            Some(dest) => {
                begin_copy(keyword, release, dest)?;
                (dest.clone(), Some(release.dir.as_path()))
            }
        };
        let needed = match &dest {
            None => selected
                .iter()
                .copied()
                .filter(|f| !into.join(&f.path).is_file())
                .collect(),
            Some(dest) => unverified(&selected, dest),
        };
        let from_cache = cached.map_or(0, |dir| {
            needed
                .iter()
                .filter(|f| dir.join(&f.path).is_file())
                .count()
        });
        let mut report = LibraryDownload {
            keyword: keyword.to_string(),
            release: id.to_string(),
            manifest_sha256: release.release.manifest_sha256.clone(),
            path: into.clone(),
            parts: parts.iter().map(|p| p.to_string()).collect(),
            file_count: selected.len(),
            total_bytes: selected.iter().map(|f| f.bytes).sum(),
            downloaded: 0,
            downloaded_bytes: 0,
            copied: 0,
            copied_bytes: 0,
            already_present: selected.len() - needed.len(),
        };
        if needed.is_empty() {
            crate::progress_line!(
                "{keyword} release {id}: all {} file(s) of {} are already in {}, verified",
                selected.len(),
                parts.join(", "),
                into.display()
            );
            return Ok(report);
        }
        let needed_bytes: u64 = needed.iter().map(|f| f.bytes).sum();
        let how = match (from_cache, needed.len() - from_cache) {
            (0, fetched) => format!("downloading {fetched} file(s)"),
            (copied, 0) => format!("copying {copied} file(s) from the cache"),
            (copied, fetched) => {
                format!("copying {copied} file(s) from the cache and downloading {fetched}")
            }
        };
        crate::progress_line!(
            "{keyword} release {id}: {how} ({}) of {} into {}, each verified against the \
             release manifest{}",
            readable_size(needed_bytes),
            parts.join(", "),
            into.display(),
            match report.already_present {
                0 => String::new(),
                n => format!("; {n} already there"),
            }
        );

        let mut folders: BTreeMap<&str, Vec<&ManifestFile>> = BTreeMap::new();
        for file in &needed {
            folders.entry(folder_of(&file.path)).or_default().push(file);
        }
        let folders: Vec<(&str, Vec<&ManifestFile>)> = folders.into_iter().collect();
        let client = self.client()?;
        let next = AtomicUsize::new(0);
        let failure: Mutex<Option<String>> = Mutex::new(None);
        let failed = AtomicBool::new(false);
        let halt =
            || failed.load(Ordering::Relaxed) || stop.is_some_and(|s| s.load(Ordering::Relaxed));
        let progress = Mutex::new(LibraryProgress::new(
            keyword,
            id,
            needed.len(),
            needed_bytes,
        ));
        std::thread::scope(|threads| {
            for _ in 0..super::url_cache::NATIVE_CONCURRENCY.min(folders.len()) {
                threads.spawn(|| loop {
                    if halt() {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((folder, files)) = folders.get(i) else {
                        break;
                    };
                    match self.place_folder(client, base_url, &into, cached, folder, files, &halt) {
                        Ok(Some(placed)) => progress
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .add(placed),
                        Ok(None) => break,
                        Err(e) => {
                            failure
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .get_or_insert(e);
                            failed.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                });
            }
        });
        let placed = progress
            .into_inner()
            .unwrap_or_else(|p| p.into_inner())
            .placed;
        report.already_present += placed.already;
        let in_place = report.already_present + placed.downloaded + placed.copied;
        let left = format!(
            "{in_place} of the {} file(s) are in place in {}, and running again fetches only \
             the rest",
            selected.len(),
            into.display()
        );
        if let Some(e) = failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(format!(
                "'{keyword}' release {id} did not download: {e}. {left}."
            ));
        }
        if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            return Err(format!("'{keyword}' release {id}: stopped. {left}."));
        }
        report.downloaded = placed.downloaded;
        report.downloaded_bytes = placed.downloaded_bytes;
        report.copied = placed.copied;
        report.copied_bytes = placed.copied_bytes;
        let mut done = Vec::new();
        if placed.downloaded > 0 || placed.copied == 0 {
            done.push(format!(
                "downloaded and verified {} file(s), {}",
                placed.downloaded,
                readable_size(placed.downloaded_bytes)
            ));
        }
        if placed.copied > 0 {
            done.push(format!(
                "copied and verified {} from the cache, {}",
                placed.copied,
                readable_size(placed.copied_bytes)
            ));
        }
        if report.already_present > 0 {
            done.push(format!("{} already there", report.already_present));
        }
        crate::progress_line!(
            "{keyword} release {id}: {} -> {}",
            done.join("; "),
            into.display()
        );
        Ok(report)
    }

    /// Place the `files` of one release folder (`neutron/Fe56.arrow`, ...)
    /// into `into` for [`Registry::download_library`]. `Ok(None)` when `halt`
    /// stopped it, with nothing placed.
    ///
    /// Into the cache, under the lock a load of the same folder takes, and
    /// only the files the cache still lacks once the lock is held, so a load
    /// running beside the download neither fetches a file twice nor reads a
    /// folder half written.
    #[allow(clippy::too_many_arguments)]
    fn place_folder(
        &self,
        client: &Client,
        base_url: &str,
        into: &Path,
        cached: Option<&Path>,
        folder: &str,
        files: &[&ManifestFile],
        halt: &dyn Fn() -> bool,
    ) -> Result<Option<Placed>, String> {
        // Only a copy into a folder of its own reads from the cache, and no
        // load reads that folder through the cache's locks.
        if cached.is_some() {
            return fetch_into(client, base_url, files, into, cached, halt);
        }
        let local = into.join(folder);
        let lock = get_path_lock(&local);
        let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        let missing: Vec<&ManifestFile> = files
            .iter()
            .copied()
            .filter(|f| !into.join(&f.path).is_file())
            .collect();
        let placed = fetch_into(client, base_url, &missing, into, None, halt)?;
        // A section now held whole supersedes any ranged copy of it.
        let names: Vec<String> = missing
            .iter()
            .map(|f| section_name(f).to_string())
            .collect();
        drop_superseded(&local, &names);
        // A file a load fetched first is in place all the same.
        Ok(placed.map(|mut p| {
            p.already += files.len() - missing.len();
            p
        }))
    }
}

/// The `<keyword> release <id>: 40 of 1200 file(s), 1.2 GB of 9.8 GB` line a
/// library download prints as it goes, at most every [`LibraryProgress::EVERY`].
#[cfg(not(target_os = "emscripten"))]
struct LibraryProgress {
    label: String,
    files: usize,
    bytes: u64,
    placed: Placed,
    printed: std::time::Instant,
}

#[cfg(not(target_os = "emscripten"))]
impl LibraryProgress {
    /// A library takes minutes, so a line a second is enough to show it moving.
    const EVERY: Duration = Duration::from_secs(1);

    fn new(keyword: &str, release: &str, files: usize, bytes: u64) -> Self {
        LibraryProgress {
            label: format!("{keyword} release {release}"),
            files,
            bytes,
            placed: Placed::default(),
            printed: std::time::Instant::now(),
        }
    }

    fn add(&mut self, placed: Placed) {
        self.placed.downloaded += placed.downloaded;
        self.placed.downloaded_bytes += placed.downloaded_bytes;
        self.placed.copied += placed.copied;
        self.placed.copied_bytes += placed.copied_bytes;
        self.placed.already += placed.already;
        let p = &self.placed;
        let done = p.downloaded + p.copied + p.already;
        if done < self.files && self.printed.elapsed() >= Self::EVERY {
            let bytes = p.downloaded_bytes + p.copied_bytes;
            crate::progress_line!(
                "{}: {done} of {} file(s), {} of {}",
                self.label,
                self.files,
                readable_size(bytes),
                readable_size(self.bytes)
            );
            self.printed = std::time::Instant::now();
        }
    }
}

/// What [`fetch_into`] put in place.
#[derive(Debug, Default, Clone, Copy)]
struct Placed {
    downloaded: usize,
    downloaded_bytes: u64,
    copied: usize,
    copied_bytes: u64,
    /// Files that turned out to be in place already, which a library download
    /// into the cache finds when a load fetched them first.
    already: usize,
}

/// Put `files` of a release into the release folder `into`, each verified
/// against its manifest entry: copied from `cached` (the release's folder in
/// the cache) when that holds the file and the copy verifies, and downloaded
/// from `base_url` otherwise. All are staged beside `into` and renamed in once
/// every one has verified, so a file present there is a verified one.
///
/// `halt` is asked before each file; once it answers true the fetch stops with
/// nothing renamed in, and is `Ok(None)`.
fn fetch_into(
    client: &Client,
    base_url: &str,
    files: &[&ManifestFile],
    into: &Path,
    cached: Option<&Path>,
    halt: &dyn Fn() -> bool,
) -> Result<Option<Placed>, String> {
    if files.is_empty() {
        return Ok(Some(Placed::default()));
    }
    fs::create_dir_all(into).map_err(|e| format!("could not create {}: {e}", into.display()))?;
    let staging = tempdir_in(into)?;
    let result = (|| -> Result<Option<Placed>, String> {
        let mut placed = Placed::default();
        for (i, file) in files.iter().enumerate() {
            if halt() {
                return Ok(None);
            }
            let tmp = staging.join(i.to_string());
            let source = cached.map(|dir| dir.join(&file.path));
            match source.filter(|s| s.is_file()) {
                Some(source) if copy_verified(&source, file, &tmp) => {
                    placed.copied += 1;
                    placed.copied_bytes += file.bytes;
                    continue;
                }
                Some(source) => crate::progress_line!(
                    "yamc: {} does not match the release manifest; downloading {} instead of \
                     copying it",
                    source.display(),
                    file.path
                ),
                None => {}
            }
            fetch_verified(client, &format!("{base_url}{}", file.path), file, &tmp)?;
            placed.downloaded += 1;
            placed.downloaded_bytes += file.bytes;
        }
        for (i, file) in files.iter().enumerate() {
            let to = into.join(&file.path);
            if let Some(parent) = to.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
            }
            fs::rename(staging.join(i.to_string()), &to)
                .map_err(|e| format!("could not publish {}: {e}", to.display()))?;
        }
        Ok(Some(placed))
    })();
    fs::remove_dir_all(&staging).ok();
    result
}

/// Copy `source` to `dest`, hashing as it copies, if it is the file `expected`
/// describes. False, with nothing left at `dest`, when it cannot be read or
/// differs.
fn copy_verified(source: &Path, expected: &ManifestFile, dest: &Path) -> bool {
    let copied = fs::File::open(source)
        .and_then(|mut file| stream_to_file(&mut file, dest))
        .is_ok_and(|(bytes, sha256)| {
            verify(&source.display().to_string(), expected, bytes, &sha256).is_ok()
        });
    if !copied {
        fs::remove_file(dest).ok();
    }
    copied
}

/// The folder a release file is placed with: `<particle>/<Name>.arrow` or
/// `transmutation/<subsection>.arrow` for data, so the files of a nuclide
/// arrive together under the lock a load of it takes, and the file's own
/// folder for the rest (`neutron` for `neutron/index.json`, the release folder
/// itself for `NOTICE.md`).
#[cfg(not(target_os = "emscripten"))]
fn folder_of(path: &str) -> &str {
    let mut slashes = path.match_indices('/').map(|(i, _)| i);
    match (slashes.next(), slashes.next()) {
        (_, Some(second)) => &path[..second],
        (Some(first), None) => &path[..first],
        (None, None) => "",
    }
}

/// `path` as the folder a copy of a release goes into, made absolute, once it
/// is checked to be one a copy can go into: not inside the cache at `cache`
/// (where it could be taken for the cache's own copy of the release), and
/// either absent, empty, or holding a `manifest.json` (an earlier copy, whose
/// release [`begin_copy`] checks once the release is known).
#[cfg(not(target_os = "emscripten"))]
fn copy_destination(path: &Path, cache: &Path) -> Result<PathBuf, String> {
    let absolute = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let real = |p: &Path| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let existing = absolute.ancestors().find(|a| a.exists());
    if absolute.starts_with(cache) || existing.is_some_and(|a| real(a).starts_with(real(cache))) {
        return Err(format!(
            "{} is inside the nuclear data cache ({}). Leave path out to download into the \
             cache, or give a folder outside it for a copy of your own",
            path.display(),
            cache.display()
        ));
    }
    if absolute.exists() && !absolute.is_dir() {
        return Err(format!("{} is not a folder", path.display()));
    }
    if absolute.is_dir() && !absolute.join(MANIFEST).exists() {
        let mut entries = fs::read_dir(&absolute)
            .map_err(|e| format!("could not list {}: {e}", absolute.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "{} already holds files and no {MANIFEST}, so it is not a copy of a release; \
                 download into a new or empty folder",
                path.display()
            ));
        }
    }
    Ok(absolute)
}

/// Make `dest` a copy of `release` to fill: write the release's manifest into
/// it, the bytes the origin published, unless it holds that manifest already
/// (an earlier copy, resumed or extended). A folder holding any other
/// `manifest.json` is refused, since one folder is one release.
#[cfg(not(target_os = "emscripten"))]
fn begin_copy(keyword: &str, release: &CachedRelease, dest: &Path) -> Result<(), String> {
    let cached = release.dir.join(MANIFEST);
    let published =
        fs::read(&cached).map_err(|e| format!("could not read {}: {e}", cached.display()))?;
    if sha256_hex(&published) != release.release.manifest_sha256 {
        return Err(format!(
            "{} changed while '{keyword}' release {} was being downloaded; run again",
            cached.display(),
            release.id()
        ));
    }
    let target = dest.join(MANIFEST);
    match fs::read(&target) {
        Ok(held) if held == published => Ok(()),
        Ok(held) => {
            let holds = match parse_local_manifest(&target, &held) {
                Ok(Some(other)) => format!(
                    "'{}' release {} (manifest sha256 {})",
                    other.manifest.keyword, other.manifest.release, other.manifest_sha256
                ),
                _ => format!("a {MANIFEST} that is not a release's"),
            };
            Err(format!(
                "{} already holds {holds}, not '{keyword}' release {} (manifest sha256 {}). A \
                 folder holds one release: download into a new or empty folder",
                dest.display(),
                release.id(),
                release.release.manifest_sha256
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => write_atomically(&target, &published)
            .map_err(|e| format!("could not write {}: {e}", target.display())),
        Err(e) => Err(format!("could not read {}: {e}", target.display())),
    }
}

/// The files of `selected` that the copy at `dest` does not hold as the
/// manifest lists them: absent, or present with another size or sha256.
#[cfg(not(target_os = "emscripten"))]
fn unverified<'a>(selected: &[&'a ManifestFile], dest: &Path) -> Vec<&'a ManifestFile> {
    let (present, absent): (Vec<&ManifestFile>, Vec<&ManifestFile>) = selected
        .iter()
        .copied()
        .partition(|f| dest.join(&f.path).is_file());
    if !present.is_empty() {
        crate::progress_line!(
            "yamc: checking the {} file(s) already in {} against the release manifest",
            present.len(),
            dest.display()
        );
    }
    let paths: Vec<PathBuf> = present.iter().map(|f| dest.join(&f.path)).collect();
    let mut needed = absent;
    needed.extend(
        present
            .into_iter()
            .zip(hash_files(&paths))
            .filter(|(file, hashed)| {
                !matches!(hashed, Ok((bytes, sha256))
                    if *bytes == file.bytes && sha256.eq_ignore_ascii_case(&file.sha256))
            })
            .map(|(file, _)| file),
    );
    needed
}

/// `bytes` for a person to read: `512 bytes`, `3.4 MB`, `12.1 GB`.
#[cfg(not(target_os = "emscripten"))]
fn readable_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["kB", "MB", "GB", "TB"];
    if bytes < 1000 {
        return format!("{bytes} bytes");
    }
    let mut value = bytes as f64 / 1000.0;
    let mut unit = 0;
    while value >= 1000.0 && unit < UNITS.len() - 1 {
        value /= 1000.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// The files a keyword load of one nuclide or element would download: see
/// [`Registry::pending`].
pub(crate) struct Pending {
    /// `<origin>/<keyword>/<release>/<dir>`: each file is `<url>/<section>`.
    pub url: String,
    /// The release folder's `<dir>` in the cache, which the files go into.
    pub local: PathBuf,
    /// The file names (`version.json`, `reactions.arrow`, ...) the cache lacks.
    /// An indexed one is fetched as byte ranges when the load reads only some
    /// of it and the index allows.
    pub sections: Vec<String>,
}

/// The file name of a manifest entry: `reactions.arrow` for
/// `neutron/Fe56.arrow/reactions.arrow`.
fn section_name(file: &ManifestFile) -> &str {
    file.path.rsplit('/').next().unwrap_or(&file.path)
}

/// Whether `release`'s cache folder already holds `file` as far as a load
/// reading `ranging` of it needs: the whole verified file, or for a section
/// `ranging` reads only some of, a ranged copy covering the load.
fn held(release: &CachedRelease, file: &ManifestFile, ranging: Ranged<'_>) -> bool {
    let path = release.dir.join(&file.path);
    if path.is_file() {
        return true;
    }
    let section = section_name(file);
    ranges_section(section, ranging)
        && path
            .parent()
            .is_some_and(|dir| section_covered(dir, section, ranging))
}

/// Delays before each retry of a transport failure or a 5xx.
pub(super) const RETRY_DELAYS_MS: &[u64] = &[200, 500, 1000];

/// The origin could not be reached, and why.
struct Unreachable(String);

enum ManifestError {
    Unreachable(String),
    Invalid(String),
}

/// One GET of a small object: the status, and the body of a success. A
/// transport failure, or a body cut short, is the error.
#[cfg(not(target_os = "emscripten"))]
fn get_small_once(
    client: &Client,
    url: &str,
    timeout: Option<Duration>,
) -> Result<(u16, Vec<u8>), String> {
    if let Some(reply) = super::url_cache::take_prefetched(url) {
        let (status, body) = reply?;
        return Ok((status, if is_success(status) { body } else { Vec::new() }));
    }
    let mut request = client.get(url);
    if let Some(timeout) = timeout {
        request = request.timeout(timeout);
    }
    let response = request.send().map_err(|e| describe(&e))?;
    let status = response.status();
    if !status.is_success() {
        return Ok((status.as_u16(), Vec::new()));
    }
    let body = response
        .bytes()
        .map_err(|e| format!("{url}: reading the body: {}", describe(&e)))?;
    Ok((status.as_u16(), body.to_vec()))
}

/// One GET of a small object through the host's fetcher. The host owns the
/// request, so `timeout` is not applied here.
#[cfg(target_os = "emscripten")]
fn get_small_once(
    _client: &Client,
    url: &str,
    _timeout: Option<Duration>,
) -> Result<(u16, Vec<u8>), String> {
    let (status, body) = super::url_cache::host_get(url)?;
    Ok((status, if is_success(status) { body } else { Vec::new() }))
}

fn is_success(status: u16) -> bool {
    (200..300).contains(&status)
}

/// One GET of `url` into `dest`, hashed as it is written: the status, and for
/// a success the byte count and sha256 of what was written.
///
/// A reply a prefetch holds for `url` is written through the same hashing
/// path, and checked by the caller the same way.
#[cfg(not(target_os = "emscripten"))]
fn get_to_file(
    client: &Client,
    url: &str,
    dest: &Path,
) -> Result<(u16, Option<(u64, String)>), String> {
    if let Some(reply) = super::url_cache::take_prefetched(url) {
        let (status, body) = reply?;
        return body_to_file(status, &body, dest);
    }
    let mut response = client.get(url).send().map_err(|e| describe(&e))?;
    let status = response.status();
    if !status.is_success() {
        return Ok((status.as_u16(), None));
    }
    let written = stream_to_file(&mut response, dest)
        .map_err(|e| format!("reading the response body: {e}"))?;
    Ok((status.as_u16(), Some(written)))
}

/// One GET of `url` into `dest` through the host's fetcher, which answers
/// with the whole body.
#[cfg(target_os = "emscripten")]
fn get_to_file(
    _client: &Client,
    url: &str,
    dest: &Path,
) -> Result<(u16, Option<(u64, String)>), String> {
    let (status, body) = super::url_cache::host_get(url)?;
    body_to_file(status, &body, dest)
}

/// Write a body already in memory into `dest` as [`get_to_file`] writes one
/// it streams: the status, and for a success the byte count and sha256.
fn body_to_file(
    status: u16,
    body: &[u8],
    dest: &Path,
) -> Result<(u16, Option<(u64, String)>), String> {
    if !is_success(status) {
        return Ok((status, None));
    }
    let written = stream_to_file(&mut &body[..], dest)
        .map_err(|e| format!("writing {}: {e}", dest.display()))?;
    Ok((status, Some(written)))
}

/// A reqwest error with its causes, which is where "dns error" or "timed out"
/// actually is.
#[cfg(not(target_os = "emscripten"))]
pub(super) fn describe(e: &reqwest::Error) -> String {
    let mut text = e.to_string();
    let mut source = std::error::Error::source(e);
    while let Some(s) = source {
        text.push_str(": ");
        text.push_str(&s.to_string());
        source = s.source();
    }
    text
}

/// The manifest entries `sections` of `dir` resolve to. An optional section
/// the manifest does not list is absent, with nothing to fetch; a required one
/// it does not list means the nuclide (or element, or subsection) is not in
/// the release at all, and the error lists what is.
fn needed_files<'a>(
    keyword: &str,
    release: &'a CachedRelease,
    dir: &str,
    sections: &[(&str, bool)],
    what: &str,
) -> Result<Vec<&'a ManifestFile>, String> {
    let mut needed = Vec::with_capacity(sections.len());
    for (name, required) in sections {
        let path = format!("{dir}/{name}");
        match release.release.file(&path) {
            Some(file) => needed.push(file),
            None if *required => {
                return Err(not_in_release_error(keyword, release, dir, what, &path));
            }
            None => {}
        }
    }
    Ok(needed)
}

fn not_in_release_error(
    keyword: &str,
    release: &CachedRelease,
    dir: &str,
    what: &str,
    path: &str,
) -> String {
    let parent = dir.rsplit_once('/').map_or("", |(p, _)| p);
    if release.release.has_dir(dir) {
        return format!(
            "'{keyword}' release {} publishes {dir} without its required file {path}",
            release.id()
        );
    }
    let available = release.release.names_under(parent);
    let listing = if available.is_empty() {
        format!("It publishes no {parent} data at all.")
    } else {
        format!("Available under {parent}/:\n{}", available.join(", "))
    };
    let publishers = subsection_publishers(dir)
        .map(|p| format!("\n\n{p}"))
        .unwrap_or_default();
    format!(
        "{what} is not available in '{keyword}' (release {}).\n\n{listing}{publishers}",
        release.id()
    )
}

/// For a transmutation subsection directory (`transmutation/decay.arrow`),
/// the libraries that publish it, so a refusal says where to find it.
fn subsection_publishers(dir: &str) -> Option<String> {
    let subsection = dir.strip_prefix("transmutation/")?.strip_suffix(".arrow")?;
    (!super::url_cache::libraries_with_subsection(subsection).is_empty())
        .then(|| super::url_cache::publishers_of(subsection))
}

#[allow(clippy::too_many_arguments)]
fn offline_missing_error(
    keyword: &str,
    reason: &str,
    release: Option<&CachedRelease>,
    dir: &str,
    sections: &[(&str, bool)],
    ranging: Ranged<'_>,
    what: &str,
    root: &Path,
) -> String {
    let Some(release) = release else {
        return format!(
            "{what} from '{keyword}' is needed, the nuclear-data origin could not be reached \
             ({reason}), and the cache holds no release of '{keyword}' (looked in {}). Connect \
             to the network once to download it, or point the data source at a local directory.",
            root.join(keyword).display()
        );
    };
    let missing = match needed_files(keyword, release, dir, sections, what) {
        Ok(files) => files
            .into_iter()
            .filter(|f| !held(release, f, ranging))
            .map(|f| f.path.clone())
            .collect::<Vec<_>>()
            .join(", "),
        Err(e) => e,
    };
    format!(
        "{what} from '{keyword}' is needed and no connection to the nuclear-data origin was \
         available ({reason}). The cached release {} does not hold {missing} (in {}). Connect \
         to the network once to download it, or point the data source at a local directory.",
        release.id(),
        release.dir.display()
    )
}

fn not_published_error(keyword: &str, url: &str) -> String {
    format!(
        "'{keyword}' has not been published in the release layout yet: {url} answers 404. This \
         build of yamc reads only versioned releases (<keyword>/<release>/ with a manifest), and \
         the origin still serves only the older unversioned layout for this library. Use a yamc \
         release that reads that layout, or point the data source at a local directory holding \
         the library (e.g. yamc.neutron_cross_section_data = \"/path/to/library\")."
    )
}

/// Every cached release folder of a library that carries a readable manifest
/// of a format this build reads, newest first.
///
/// Newest by release identifier, which the publishing scripts write as an ISO
/// date (`2026-10-01`), so it sorts lexically. A folder without a manifest is
/// not a release this module wrote and is ignored.
fn cached_releases(keyword: &str, library_dir: &Path) -> Vec<CachedRelease> {
    let Ok(entries) = fs::read_dir(library_dir) else {
        return Vec::new();
    };
    let mut found: Vec<CachedRelease> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let dir = entry.path();
            let bytes = fs::read(dir.join(MANIFEST)).ok()?;
            let release = parse_manifest(keyword, &bytes, None).ok()?;
            (dir.file_name()?.to_str()? == release.manifest.release)
                .then_some(CachedRelease { release, dir })
        })
        .collect();
    found.sort_by(|a, b| b.id().cmp(a.id()));
    found
}

/// Keep `bytes`, the pointer the origin just answered with, at `held_path`
/// (the current window's [`held_pointer_name`] in `library_dir`), and drop the
/// copies of other windows, which no process will read again.
///
/// Nothing here can fail a load: the pointer is already in hand, and a cache
/// that cannot be written (a read-only shared one) only means the next process
/// asks the origin as this one did.
fn hold_pointer(library_dir: &Path, held_path: &Path, bytes: &[u8]) {
    if write_atomically(held_path, bytes).is_err() {
        return;
    }
    let Ok(entries) = fs::read_dir(library_dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let other_window = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| held_pointer_window(name).is_some());
        if other_window && path != held_path {
            let _ = fs::remove_file(path);
        }
    }
}

/// Warn, once per process, when a run loads data the library is known to get
/// wrong in a way that changes answers: TENDL-2025's lithium, which has no
/// triton channel below 30 MeV. Only the runs that load it are told.
fn warn_known_gap(keyword: &str, dir: &str) {
    static LITHIUM: std::sync::Once = std::sync::Once::new();
    if let Some(message) = known_gap(keyword, dir) {
        LITHIUM.call_once(|| eprintln!("{message}"));
    }
}

fn known_gap(keyword: &str, dir: &str) -> Option<&'static str> {
    (keyword == "tendl-2025" && matches!(dir, "neutron/Li6.arrow" | "neutron/Li7.arrow")).then_some(
        "warning: tendl-2025's Li6 and Li7 have no triton channel below 30 MeV, so lithium \
         loaded from it breeds no tritium: a 100 cm sphere of natural lithium around a \
         14.06 MeV source has a tritium breeding ratio of 0 on tendl-2025 against 1.217 on \
         endf-b8.1, and its lithium absorbs almost no neutrons. TENDL-2025 replaced the \
         ENDF/B-VIII.0 lithium of earlier TENDL releases with TALYS output that lacks (n,t). \
         For a breeder, blanket or lithium-bearing shield, take lithium from another \
         library and keep tendl-2025 for the rest: \
         set_neutron_cross_section_data_entry(\"Li6\", \"endf-b8.1\") and the same for Li7.",
    )
}

fn log_from_cache(keyword: &str, release: &str, what: &str, local: &Path) {
    if crate::output::verbose().nuclear_data() {
        println!(
            "{what}: {keyword} release {release}, from cache {}",
            local.display()
        );
    }
}

/// A fresh private directory under `parent`, on the same filesystem so a
/// rename out of it is atomic.
fn tempdir_in(parent: &Path) -> Result<PathBuf, String> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = parent.join(format!(".staging-{}-{n}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).ok();
    }
    fs::create_dir_all(&dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    Ok(dir)
}

/// Stream `url` into `dest`, counting and hashing as it arrives, and keep it
/// only if it is the file the manifest describes.
///
/// Transport failures and 5xx answers are retried, since a fresh cache issues
/// hundreds of requests and the occasional dropped connection succeeds on a
/// second attempt. A body that arrives in full and does not match is not: the
/// origin is serving the wrong bytes, and asking again would only make the
/// error slower.
fn fetch_verified(
    client: &Client,
    url: &str,
    expected: &ManifestFile,
    dest: &Path,
) -> Result<(), String> {
    let mut last = String::new();
    for &delay_ms in std::iter::once(&0u64).chain(RETRY_DELAYS_MS.iter()) {
        if delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        match get_to_file(client, url, dest) {
            Ok((404, _)) => {
                return Err(format!(
                    "{url}: 404, but the release manifest lists {} ({} bytes)",
                    expected.path, expected.bytes
                ));
            }
            Ok((_, Some((bytes, sha256)))) => {
                return verify(
                    &format!("{url} ({})", expected.path),
                    expected,
                    bytes,
                    &sha256,
                )
                .inspect_err(|_| {
                    fs::remove_file(dest).ok();
                });
            }
            Ok((status, None)) => last = format!("HTTP {status}"),
            Err(e) => last = e,
        }
    }
    Err(format!(
        "Failed to download {url} after {} attempts: {last}",
        RETRY_DELAYS_MS.len() + 1
    ))
}

/// Copy a body to `dest` in chunks, hashing as it goes, and fsync it.
pub(super) fn stream_to_file(body: &mut impl Read, dest: &Path) -> std::io::Result<(u64, String)> {
    let mut file = fs::File::create(dest)?;
    let written = copy_hashed(body, &mut file)?;
    file.sync_all()?;
    Ok(written)
}

/// Copy `body` into `out` in chunks, counting and hashing as it goes: the byte
/// count and hex sha256 of what was copied.
pub(super) fn copy_hashed(
    body: &mut impl Read,
    out: &mut impl Write,
) -> std::io::Result<(u64, String)> {
    let mut hash = StreamHash::default();
    let mut buffer = vec![0u8; 256 * 1024];
    loop {
        let n = body.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        out.write_all(&buffer[..n])?;
    }
    Ok(hash.finish())
}

/// The release-relative folder of a nuclide's or element's sections.
pub(crate) fn particle_dir(kind: DataKind, name: &str) -> String {
    match kind {
        DataKind::Neutron => format!("neutron/{name}.arrow"),
        DataKind::Photon => format!("photon/{name}.arrow"),
        DataKind::Thermal => format!("thermal/{name}.arrow"),
    }
}

/// Resolve `name` of `keyword` to a local folder holding the sections `scope`
/// needs.
pub(crate) fn fetch_particle(
    registry: &Registry,
    keyword: &str,
    name: &str,
    kind: DataKind,
    scope: &crate::load_scope::LoadScope,
) -> Result<PathBuf, String> {
    let what = match kind {
        DataKind::Neutron => format!("Nuclide '{name}'"),
        DataKind::Photon => format!("Photon data for '{name}'"),
        DataKind::Thermal => format!("Thermal scattering table '{name}'"),
    };
    registry.fetch_dir(
        keyword,
        &particle_dir(kind, name),
        &sections_for(kind, scope),
        ranged(kind, scope),
        &what,
    )
}

/// Resolve one transmutation subsection of `keyword` to a local folder.
pub(crate) fn fetch_subsection(
    registry: &Registry,
    keyword: &str,
    subsection: &str,
) -> Result<PathBuf, String> {
    let sections = transmutation_sections(subsection);
    if sections.is_empty() {
        return Err(format!("Unknown transmutation subsection '{subsection}'"));
    }
    let what = format!("The '{subsection}' transmutation subsection");
    registry
        .fetch_dir(
            keyword,
            &format!("transmutation/{subsection}.arrow"),
            sections,
            Ranged::Whole,
            &what,
        )
        .map_err(|e| {
            if e.starts_with(&what) && e.contains("is not available") {
                format!(
                    "Library '{keyword}' does not provide a '{subsection}' transmutation \
                     subsection. {} Set that part to one of them or to a local folder \
                     holding it.\n\n{e}",
                    super::url_cache::publishers_of(subsection)
                )
            } else {
                e
            }
        })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod known_gap_tests {
    use super::known_gap;

    #[test]
    fn only_tendl_2025_lithium_neutron_data_warns() {
        assert!(known_gap("tendl-2025", "neutron/Li6.arrow").is_some());
        assert!(known_gap("tendl-2025", "neutron/Li7.arrow").is_some());
        assert!(known_gap("tendl-2025", "neutron/Fe56.arrow").is_none());
        assert!(known_gap("tendl-2025", "photon/Li.arrow").is_none());
        assert!(known_gap("endf-b8.1", "neutron/Li6.arrow").is_none());
        assert!(known_gap("tendl-2017", "neutron/Li6.arrow").is_none());
    }
}
