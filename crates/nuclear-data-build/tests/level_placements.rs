//! Every excited product level a branching library gives, placed against
//! every decay library a run can be given, and checked (yamc-and-yani #278).
//!
//! Seven libraries write isomeric branching (ENDF/B-VIII.1, JEFF-4.0,
//! JENDL-5.0, FENDL-3.2d, IRDFF-II, TENDL-2025 and TENDL-2017) and five carry
//! decay data a run can name their levels against (ENDF/B-VIII.1, JEFF-4.0,
//! JENDL-5.0, UKDD-2012 and UKDD-2020). This builds the decay and branching
//! parts of all nine with this checkout's builder, loads each of the 35
//! pairings as a run does ([`yani::load_chain_parts`]), and checks where every
//! excited level lands:
//!
//! A library with decay data of its own names most of its levels when it is
//! built, and a run keeps those names whatever decay data it is given. Checks 2
//! to 4 judge a placement in the pairing that made it: those levels in the
//! library's own pairing, and every level a run places. Check 5 is what says
//! whether a name holds under other decay data.
//!
//! 1. **Placed or reported.** A level lands on an isomer, on the ground state
//!    only when the decay data has no isomer for the product, or is a product
//!    of unknown fate. Unknown fate is reported for review.
//! 2. **Energy.** A level that states an energy lands on an isomer more than
//!    3 keV from it only when that isomer is the only one within a tenth of its
//!    own energy, the product's only isomer, or one of unknown energy.
//! 3. **No contradiction.** A level never lands on an isomer when another
//!    isomer of the product is closer to its stated energy.
//! 4. **Repeated levels.** Two levels of one reaction on one state are
//!    reported, unless both are matched to it by energy from distinct stated
//!    energies.
//! 5. **Same isomer whatever the decay data.** One level lands on isomers of
//!    the same half-life, within a factor of two, in every pairing that places
//!    it on one.
//! 6. **Placement tables.** Where every level lands in each pairing is kept
//!    in `tests/data/level_placements/<library>.tsv`, so a rule change shows
//!    as a diff.
//!
//! A finding a review has accepted is listed, with its reason, in
//! `tests/data/level_placements/reviewed.tsv`.
//!
//! It needs the libraries' pinned source archives, so it runs on demand:
//!
//! ```text
//! YANI_LEVEL_SUITE_DOWNLOADS=<folder> cargo test --release -p nuclear-data-build \
//!     --test level_placements -- --ignored --nocapture
//! ```
//!
//! `<folder>` holds one subfolder per keyword with its archives, as the
//! builder's `downloads` takes them. The parts are built under
//! `YANI_LEVEL_SUITE_WORK` (default `target/level-suite`), afresh each run
//! unless `YANI_LEVEL_SUITE_REUSE=1`, and the full report is written there.
//! `YANI_LEVEL_SUITE_BLESS=1` rewrites the placement tables instead of
//! comparing them. `YANI_LEVEL_SUITE_BRANCHING=jeff-4.0,tendl-2025` checks
//! only those branching libraries, against all five decay libraries.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use endf::radionuclide_production::{
    parse_placeholder, placeholder, ISOMER_ENERGY_RELATIVE_TOLERANCE, ISOMER_ENERGY_TOLERANCE,
};
use nuclear_data_build::{generate, Part, Request};
use nuclear_data_schema::BuildIdentity;

/// The libraries that write isomeric branching.
const BRANCHING: [&str; 7] = [
    "endf-b8.1",
    "jeff-4.0",
    "jendl-5.0",
    "fendl-3.2d",
    "irdff-ii",
    "tendl-2025",
    "tendl-2017",
];

/// The decay libraries a run can name their levels against.
const DECAY: [&str; 5] = [
    "endf-b8.1",
    "jeff-4.0",
    "jendl-5.0",
    "ukdd-2012",
    "ukdd-2020",
];

/// Two half-lives of one level's isomer further apart than this factor are
/// taken to be two different states.
const HALF_LIFE_FACTOR: f64 = 2.0;

/// A level of a branching library: parent, reaction and level number.
type LevelKey = (String, String, i32);

/// The isomers of a pairing's decay data, per product `(Z, A)`.
type Isomers = HashMap<(u32, u32), Vec<Isomer>>;

/// The placements and isomers of each pairing of one branching library, by
/// decay library.
type ByDecay<'a> = BTreeMap<&'a str, (Vec<Placement>, Isomers)>;

/// One isomer of the decay data a pairing was loaded with.
#[derive(Debug, Clone, Copy)]
struct Isomer {
    m: u32,
    energy: Option<f64>,
    half_life: Option<f64>,
}

/// Where one excited level of one reaction landed in one pairing.
#[derive(Debug, Clone)]
struct Placement {
    parent: String,
    reaction: String,
    lfs: i32,
    /// The energy the matching reads, in eV, when the level states one.
    energy: Option<f64>,
    z: u32,
    a: u32,
    /// The isomer it landed on (0 for the ground state), or `None` for a
    /// product of unknown fate.
    m: Option<u32>,
    target: String,
    route: String,
    /// Placed by the run, from the as-evaluated level the library wrote,
    /// rather than named when the library was built.
    run_placed: bool,
}

impl Placement {
    fn key(&self) -> LevelKey {
        (self.parent.clone(), self.reaction.clone(), self.lfs)
    }

    fn describe(&self) -> String {
        let energy = self
            .energy
            .map_or("no energy".to_string(), |e| format!("{:.1} keV", e / 1e3));
        format!(
            "{} {} level {} ({energy}) -> {} [{}]",
            self.parent, self.reaction, self.lfs, self.target, self.route
        )
    }
}

/// A check a placement failed.
#[derive(Debug, Clone)]
struct Finding {
    check: &'static str,
    branching: String,
    decay: String,
    parent: String,
    reaction: String,
    lfs: i32,
    text: String,
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/level_placements")
}

/// Build the decay and branching parts `keyword` has, returning its release
/// folder.
fn build(keyword: &str, work: &Path, downloads: &Path) -> PathBuf {
    let path = work.join(keyword);
    if !env_flag("YANI_LEVEL_SUITE_REUSE") && path.exists() {
        fs::remove_dir_all(&path).unwrap();
    }
    let mut parts = Vec::new();
    if DECAY.contains(&keyword) {
        parts.push(Part::Decay);
    }
    if BRANCHING.contains(&keyword) {
        parts.push(Part::Branching);
    }
    let own = downloads.join(keyword);
    let report = generate(&Request {
        keyword,
        path: &path,
        parts: Some(&parts),
        nuclides: None,
        temperatures: None,
        njoy_exec: "njoy",
        downloads: Some(&own),
        carry: None,
        builder: BuildIdentity {
            package: "level_placements test",
            commit: None,
            dirty: None,
        },
        stop: None,
        progress: None,
    })
    .unwrap_or_else(|e| panic!("building {keyword}: {e}"));
    report.path
}

/// The isomers of the decay data a pairing was loaded with, per product.
fn isomers(chain: &HashMap<String, yani::ChainNuclide>) -> Isomers {
    let mut out: Isomers = HashMap::new();
    for nuclide in chain.values().filter(|n| n.decay_evaluated) {
        let Ok((z, a, m)) = endf::zam(&nuclide.name) else {
            continue;
        };
        if m > 0 {
            out.entry((z, a)).or_default().push(Isomer {
                m,
                energy: nuclide.excitation_energy.filter(|&e| e > 0.0),
                half_life: nuclide.half_life,
            });
        }
    }
    for list in out.values_mut() {
        list.sort_by_key(|i| i.m);
    }
    out
}

/// Every excited level of a loaded pairing, once per reaction and level.
fn placements(loaded: &yani::LoadedChain) -> Vec<Placement> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let source = loaded.branch.sources().first();
    for (parent, kinds) in loaded.branch.curves() {
        for (reaction, curves) in kinds {
            for curve in curves {
                let (z, a, m) = if let Some((z, a, _)) = parse_placeholder(&curve.target) {
                    (z as u32, a as u32, None)
                } else if let Ok((z, a, m)) = endf::zam(&curve.target) {
                    (z, a, Some(m))
                } else {
                    continue;
                };
                for state in curve.states.iter().filter(|s| s.lfs > 0) {
                    if !seen.insert((parent.clone(), reaction.clone(), state.lfs)) {
                        continue;
                    }
                    let energy = state
                        .match_energy
                        .or(Some(state.level_energy))
                        .filter(|&e| e > 0.0);
                    let written = placeholder(z as i64, a as i64, state.lfs as i64);
                    let run_placed =
                        m.is_none() || source.is_some_and(|s| s.named(&written) != written);
                    out.push(Placement {
                        parent: parent.clone(),
                        reaction: reaction.clone(),
                        lfs: state.lfs,
                        energy,
                        z,
                        a,
                        m,
                        target: curve.target.clone(),
                        route: state.level_route.clone(),
                        run_placed,
                    });
                }
            }
        }
    }
    out.sort_by_key(Placement::key);
    out
}

/// Checks 1 to 4 for the placements of one pairing.
fn check_pairing(
    branching: &str,
    decay: &str,
    rows: &[Placement],
    isomers: &Isomers,
    chain: &HashMap<String, yani::ChainNuclide>,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut find = |check, p: &Placement, text: String| {
        findings.push(Finding {
            check,
            branching: branching.to_string(),
            decay: decay.to_string(),
            parent: p.parent.clone(),
            reaction: p.reaction.clone(),
            lfs: p.lfs,
            text,
        })
    };
    // Whether this pairing made the placement: see the module documentation.
    let judged = |p: &Placement| !DECAY.contains(&branching) || branching == decay || p.run_placed;
    let none = Vec::new();
    for p in rows {
        let product = isomers.get(&(p.z, p.a)).unwrap_or(&none);
        let list = || {
            product
                .iter()
                .map(|i| {
                    let e = i
                        .energy
                        .map_or("? keV".to_string(), |e| format!("{:.1} keV", e / 1e3));
                    let t = i
                        .half_life
                        .map_or("? s".to_string(), |t| format!("{t:.3e} s"));
                    format!("m{} {e} {t}", i.m)
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        // 1. Placed or reported.
        match p.m {
            None => {
                find(
                    "1 unknown fate",
                    p,
                    format!("{} | isomers: {}", p.describe(), list()),
                );
                continue;
            }
            Some(0) if !product.is_empty() => {
                find(
                    "1 excited level on the ground state",
                    p,
                    format!("{} | isomers: {}", p.describe(), list()),
                );
                continue;
            }
            Some(m) if m > 0 && !chain.get(&p.target).is_some_and(|n| n.decay_evaluated) => {
                find(
                    "1 placed on a state the decay data lacks",
                    p,
                    format!("{} | isomers: {}", p.describe(), list()),
                );
                continue;
            }
            _ => {}
        }
        let (Some(m), Some(e)) = (p.m, p.energy) else {
            continue;
        };
        if !judged(p) {
            continue;
        }
        if m == 0 {
            continue;
        }
        let Some(isomer) = product.iter().find(|i| i.m == m) else {
            continue;
        };
        let Some(booked) = isomer.energy else {
            continue;
        };
        let distance = (e - booked).abs();
        // 2. Energy.
        if distance > ISOMER_ENERGY_TOLERANCE && product.len() > 1 {
            let near: Vec<u32> = product
                .iter()
                .filter(|i| {
                    i.energy
                        .is_some_and(|ei| (e - ei).abs() <= ISOMER_ENERGY_RELATIVE_TOLERANCE * ei)
                })
                .map(|i| i.m)
                .collect();
            if near != [m] {
                find(
                    "2 far from the isomer it landed on",
                    p,
                    format!(
                        "{} off by {:+.1} keV | isomers: {}",
                        p.describe(),
                        (e - booked) / 1e3,
                        list()
                    ),
                );
            }
        }
        // 3. No contradiction.
        if let Some(closer) = product
            .iter()
            .filter(|i| i.m != m)
            .find(|i| i.energy.is_some_and(|ei| (e - ei).abs() < distance))
        {
            find(
                "3 another isomer is closer",
                p,
                format!(
                    "{} but m{} is closer | isomers: {}",
                    p.describe(),
                    closer.m,
                    list()
                ),
            );
        }
    }
    // 4. Repeated levels: two levels of one reaction on one state.
    let mut by_state: BTreeMap<(String, String, String), Vec<&Placement>> = BTreeMap::new();
    for p in rows.iter().filter(|p| p.m.is_some()) {
        by_state
            .entry((p.parent.clone(), p.reaction.clone(), p.target.clone()))
            .or_default()
            .push(p);
    }
    for group in by_state
        .values()
        .filter(|g| g.len() > 1 && g.iter().any(|p| judged(p)))
    {
        let energies: Vec<Option<i64>> = group
            .iter()
            .map(|p| p.energy.map(|e| e.round() as i64))
            .collect();
        let distinct = energies.iter().collect::<BTreeSet<_>>().len() == energies.len();
        let all_energy = group.iter().all(|p| p.route == "energy");
        if !(distinct && all_energy) {
            let text = group
                .iter()
                .map(|p| p.describe())
                .collect::<Vec<_>>()
                .join("; ");
            find("4 two levels on one state", group[0], text);
        }
    }
    findings
}

/// Check 5 across the pairings of one branching library.
fn check_across(branching: &str, by_decay: &ByDecay<'_>) -> Vec<Finding> {
    let mut half_lives: BTreeMap<LevelKey, Vec<(&str, String, f64)>> = BTreeMap::new();
    for (decay, (rows, isomers)) in by_decay {
        for p in rows {
            let Some(m) = p.m.filter(|&m| m > 0) else {
                continue;
            };
            let half_life = isomers
                .get(&(p.z, p.a))
                .and_then(|list| list.iter().find(|i| i.m == m))
                .and_then(|i| i.half_life)
                .filter(|&t| t > 0.0);
            if let Some(t) = half_life {
                half_lives
                    .entry(p.key())
                    .or_default()
                    .push((*decay, p.target.clone(), t));
            }
        }
    }
    let mut findings = Vec::new();
    for ((parent, reaction, lfs), seen) in half_lives {
        let lo = seen.iter().map(|s| s.2).fold(f64::INFINITY, f64::min);
        let hi = seen.iter().map(|s| s.2).fold(0.0, f64::max);
        if hi > HALF_LIFE_FACTOR * lo {
            let text = seen
                .iter()
                .map(|(d, target, t)| format!("{d}: {target} {t:.3e} s"))
                .collect::<Vec<_>>()
                .join("; ");
            findings.push(Finding {
                check: "5 different isomers in different decay data",
                branching: branching.to_string(),
                decay: "*".to_string(),
                parent: parent.clone(),
                reaction: reaction.clone(),
                lfs,
                text: format!("{parent} {reaction} level {lfs}: {text}"),
            });
        }
    }
    findings
}

/// The placement table of one branching library: one row per excited level,
/// one column per decay library.
fn table(by_decay: &ByDecay<'_>) -> String {
    let mut rows: BTreeMap<LevelKey, (Option<f64>, BTreeMap<&str, String>)> = BTreeMap::new();
    for (decay, (placements, _)) in by_decay {
        for p in placements {
            let row = rows.entry(p.key()).or_insert((p.energy, BTreeMap::new()));
            row.1.insert(*decay, format!("{} {}", p.target, p.route));
        }
    }
    let mut out = String::from("parent\treaction\tlevel\tenergy_keV");
    for decay in DECAY {
        write!(out, "\t{decay}").unwrap();
    }
    out.push('\n');
    for ((parent, reaction, lfs), (energy, cells)) in rows {
        let energy = energy.map_or("-".to_string(), |e| format!("{:.3}", e / 1e3));
        write!(out, "{parent}\t{reaction}\t{lfs}\t{energy}").unwrap();
        for decay in DECAY {
            write!(out, "\t{}", cells.get(decay).map_or("-", String::as_str)).unwrap();
        }
        out.push('\n');
    }
    out
}

/// The findings a review accepted: `check`, `branching`, `decay` (or `*`),
/// `parent`, `reaction`, `level` and a reason, tab separated.
fn reviewed() -> BTreeSet<(String, String, String, String, String, i32)> {
    let Ok(text) = fs::read_to_string(data_dir().join("reviewed.tsv")) else {
        return BTreeSet::new();
    };
    text.lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert!(f.len() >= 7, "reviewed.tsv: a line needs 7 fields: {l}");
            (
                f[0].to_string(),
                f[1].to_string(),
                f[2].to_string(),
                f[3].to_string(),
                f[4].to_string(),
                f[5].parse().unwrap(),
            )
        })
        .collect()
}

#[test]
#[ignore = "builds nine libraries' decay and branching parts from their source archives"]
fn every_level_of_every_pairing() {
    let downloads = PathBuf::from(
        std::env::var("YANI_LEVEL_SUITE_DOWNLOADS")
            .expect("set YANI_LEVEL_SUITE_DOWNLOADS to a folder of per-keyword source archives"),
    );
    let work = std::env::var("YANI_LEVEL_SUITE_WORK").map_or_else(
        |_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/level-suite"),
        PathBuf::from,
    );
    fs::create_dir_all(&work).unwrap();
    let selected: Vec<&str> = match std::env::var("YANI_LEVEL_SUITE_BRANCHING") {
        Ok(list) => {
            let picked: Vec<&str> = BRANCHING
                .into_iter()
                .filter(|b| list.split(',').any(|x| x.trim() == *b))
                .collect();
            assert!(
                !picked.is_empty(),
                "YANI_LEVEL_SUITE_BRANCHING names none of {BRANCHING:?}"
            );
            picked
        }
        Err(_) => BRANCHING.to_vec(),
    };

    let mut built = BTreeMap::new();
    for keyword in selected.iter().chain(DECAY.iter()).collect::<BTreeSet<_>>() {
        eprintln!("building {keyword}");
        built.insert(*keyword, build(keyword, &work, &downloads));
    }

    let accepted = reviewed();
    let bless = env_flag("YANI_LEVEL_SUITE_BLESS");
    let mut findings = Vec::new();
    let mut summary = String::from("branching\tdecay\tlevels\tunknown fate\tfindings\n");
    let mut table_diffs = Vec::new();
    for branching in selected {
        let branching_dir = built[branching].join("transmutation/branching.arrow");
        let mut by_decay = BTreeMap::new();
        for decay in DECAY {
            let decay_dir = built[decay].join("transmutation/decay.arrow");
            let loaded = yani::load_chain_parts(
                decay_dir.to_str().unwrap(),
                None,
                None,
                &[(branching, branching_dir.to_str().unwrap())],
            )
            .unwrap_or_else(|e| panic!("{branching} x {decay}: {e}"));
            let rows = placements(&loaded);
            let isomers = isomers(&loaded.chain);
            let found = check_pairing(branching, decay, &rows, &isomers, &loaded.chain);
            let unknown = rows.iter().filter(|p| p.m.is_none()).count();
            writeln!(
                summary,
                "{branching}\t{decay}\t{}\t{unknown}\t{}",
                rows.len(),
                found.len()
            )
            .unwrap();
            findings.extend(found);
            by_decay.insert(decay, (rows, isomers));
        }
        findings.extend(check_across(branching, &by_decay));

        // 6. The placement table.
        let text = table(&by_decay);
        let path = data_dir().join(format!("{branching}.tsv"));
        if bless {
            fs::create_dir_all(data_dir()).unwrap();
            fs::write(&path, &text).unwrap();
        } else {
            let kept = fs::read_to_string(&path).unwrap_or_default();
            if kept != text {
                let old: BTreeSet<&str> = kept.lines().collect();
                let new: BTreeSet<&str> = text.lines().collect();
                let gone = old.difference(&new).count();
                let added = new.difference(&old).count();
                table_diffs.push(format!(
                    "{}: {gone} rows changed or gone, {added} changed or new",
                    path.display()
                ));
                fs::write(work.join(format!("{branching}.tsv")), &text).unwrap();
            }
        }
    }

    let open: Vec<&Finding> = findings
        .iter()
        .filter(|f| {
            let key = |decay: &str| {
                (
                    f.check.to_string(),
                    f.branching.clone(),
                    decay.to_string(),
                    f.parent.clone(),
                    f.reaction.clone(),
                    f.lfs,
                )
            };
            !accepted.contains(&key(&f.decay)) && !accepted.contains(&key("*"))
        })
        .collect();
    let mut report = summary.clone();
    let mut by_check: BTreeMap<&str, Vec<&Finding>> = BTreeMap::new();
    for f in &open {
        by_check.entry(f.check).or_default().push(f);
    }
    for (check, list) in &by_check {
        writeln!(report, "\n## {check}: {}", list.len()).unwrap();
        for f in list {
            writeln!(report, "{} x {}: {}", f.branching, f.decay, f.text).unwrap();
        }
    }
    fs::write(work.join("report.txt"), &report).unwrap();
    eprintln!("{summary}");
    for (check, list) in &by_check {
        eprintln!("{check}: {}", list.len());
    }
    eprintln!("full report: {}", work.join("report.txt").display());
    assert!(
        open.is_empty() && table_diffs.is_empty(),
        "{} findings not reviewed; placement tables differ: {:?}",
        open.len(),
        table_diffs
    );
}
