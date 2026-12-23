//! Every excited product level a branching library gives, placed against
//! every decay library a run can be given, and checked (yamc-and-yani #278).
//!
//! Seven libraries write isomeric branching (ENDF/B-VIII.1, JEFF-4.0,
//! JENDL-5.0, FENDL-3.2d, IRDFF-II, TENDL-2025 and TENDL-2017) and five carry
//! decay data a run can place their levels against (ENDF/B-VIII.1, JEFF-4.0,
//! JENDL-5.0, UKDD-2012 and UKDD-2020). This builds the decay and branching
//! parts of all nine with this checkout's builder, loads each of the 35
//! pairings as a run does ([`yani::load_chain_parts`]), and checks where every
//! excited level lands. A run places the levels one parent's evaluation gives
//! one product together (see `endf::radionuclide_production::place_levels`),
//! so that is the group checks 1 to 4 read:
//!
//! 1. **Placed or accounted for.** A level lands on an isomer the decay data
//!    has; on the ground state only when the product has no isomer or the level
//!    is left over below every isomer; and is a product of unknown fate only
//!    when it is left over with every isomer taken.
//! 2. **One to one.** No two levels of a group land on one isomer.
//! 3. **In order.** Of two levels placed without an energy match or a
//!    half-life to name their states, the higher never lands on the lower
//!    isomer (by stated energy where both isomers state one, else by ordinal).
//! 4. **Energy matches stand.** A level within 3 keV of an isomer's stated
//!    energy lands on it, unless another level of its group is as close.
//! 5. **The same state whatever the decay data.** Where two decay libraries
//!    agree on a product's isomers (as many, each of the same half-life within
//!    a factor of two, and at the same energy within 3 keV or of unknown
//!    energy in both), a level lands on the same isomer under either.
//! 6. **Known answers.** A level at an energy
//!    `tests/data/level_placements/known.tsv` names (within 0.5 keV, as the
//!    library states it) lands, in every pairing whose decay data has an
//!    isomer of the half-life it gives (within a factor of two), on that
//!    isomer, or another level of its group at that energy does: two levels
//!    an evaluation gives one energy can only be one state.
//! 7. **Placement tables.** Where every level lands in each pairing is kept
//!    in `tests/data/level_placements/<library>.tsv`, so a rule change shows
//!    as a diff.
//!
//! The report also counts, per pairing, the levels of unknown fate, those
//! taken to the ground state, and those paired more than 3 keV from their
//! isomer's stated energy, which two level schemes that disagree on energies
//! make often enough (Bi198's second isomer is 248.5 keV above an unknown
//! first one, so TENDL's 638.5 keV level is it). It lists, without failing,
//! the levels that land on states of different half-lives under decay
//! libraries that disagree on the product's isomers (JEFF-4.0 has Cs122's
//! 222 s isomer at 126 keV, ENDF/B-VIII.1 at 140 keV), and the levels an
//! evaluation gives the energy of another level of the group (JEFF-4.0's
//! Hf178m1 inelastic level 99, at level 5's 1147.4 keV).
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

use endf::radionuclide_production::{parse_placeholder, ISOMER_ENERGY_TOLERANCE};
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
    // The unpacked sources are 59 GB across the nine libraries, and only the
    // parts built from them are read from here on.
    let sources = path.join(".build").join("sources");
    if sources.exists() {
        fs::remove_dir_all(&sources).unwrap();
    }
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
                    });
                }
            }
        }
    }
    out.sort_by_key(Placement::key);
    out
}

/// The isomers of a product as a short list, for a finding's text.
fn list(product: &[Isomer]) -> String {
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
}

/// The lowest energy any isomer of a product could have: a stated energy, or
/// for an isomer of unknown energy the highest stated energy below it.
fn lowest_isomer(product: &[Isomer]) -> f64 {
    product
        .iter()
        .enumerate()
        .map(|(j, i)| {
            i.energy.unwrap_or_else(|| {
                product[..j]
                    .iter()
                    .filter_map(|b| b.energy)
                    .fold(0.0, f64::max)
            })
        })
        .fold(f64::INFINITY, f64::min)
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
    // One parent's levels of one product, once per level number.
    let mut groups: BTreeMap<(String, u32, u32), BTreeMap<i32, &Placement>> = BTreeMap::new();
    for p in rows {
        groups
            .entry((p.parent.clone(), p.z, p.a))
            .or_default()
            .entry(p.lfs)
            .or_insert(p);
    }
    let none = Vec::new();
    for ((_, z, a), levels) in &groups {
        let product = isomers.get(&(*z, *a)).unwrap_or(&none);
        let taken: BTreeSet<u32> = levels
            .values()
            .filter_map(|p| p.m)
            .filter(|&m| m > 0)
            .collect();
        let all_taken = product.iter().all(|i| taken.contains(&i.m));
        let lowest = lowest_isomer(product);
        for p in levels.values() {
            let text = || format!("{} | isomers: {}", p.describe(), list(product));
            // 1. Placed or accounted for.
            match p.m {
                None if !all_taken => find("1 unknown fate with an isomer free", p, text()),
                Some(0) if !product.is_empty() => {
                    let below = p
                        .energy
                        .is_some_and(|e| e < lowest - ISOMER_ENERGY_TOLERANCE);
                    if !(below && all_taken) {
                        find("1 on the ground state with isomers there", p, text());
                    }
                }
                Some(m) if m > 0 && !chain.get(&p.target).is_some_and(|n| n.decay_evaluated) => {
                    find("1 placed on a state the decay data lacks", p, text())
                }
                _ => {}
            }
            // 4. Energy matches stand.
            let Some(e) = p.energy else { continue };
            for isomer in product {
                let Some(ei) = isomer.energy else { continue };
                let distance = (e - ei).abs();
                // Landing on another isomer just as close is an energy match
                // too: decay data can give two isomers one energy (Pm152's at
                // 150 keV in ENDF/B-VIII.1).
                let landed_close = p.m.is_some_and(|m| {
                    product
                        .iter()
                        .find(|i| i.m == m)
                        .and_then(|i| i.energy)
                        .is_some_and(|el| (e - el).abs() <= ISOMER_ENERGY_TOLERANCE)
                });
                if distance > ISOMER_ENERGY_TOLERANCE || p.m == Some(isomer.m) || landed_close {
                    continue;
                }
                let rival = levels.values().any(|o| {
                    o.lfs != p.lfs
                        && o.m == Some(isomer.m)
                        && o.energy.is_some_and(|oe| (oe - ei).abs() <= distance)
                });
                if !rival {
                    find(
                        "4 an energy match overridden",
                        p,
                        format!("{} though m{} is within 3 keV", text(), isomer.m),
                    );
                }
            }
        }
        // 2. One to one.
        let mut on: BTreeMap<u32, Vec<&Placement>> = BTreeMap::new();
        for p in levels.values() {
            if let Some(m) = p.m.filter(|&m| m > 0) {
                on.entry(m).or_default().push(p);
            }
        }
        for shared in on.values().filter(|l| l.len() > 1) {
            let text = shared
                .iter()
                .map(|p| p.describe())
                .collect::<Vec<_>>()
                .join("; ");
            find("2 two levels on one isomer", shared[0], text);
        }
        // 3. In order, for the levels nothing named but their order.
        let mut paired: Vec<&Placement> = levels
            .values()
            .copied()
            .filter(|p| {
                p.m.is_some_and(|m| m > 0) && p.energy.is_some() && p.route == "isomer_order"
            })
            .collect();
        paired.sort_by(|x, y| {
            x.energy
                .unwrap()
                .total_cmp(&y.energy.unwrap())
                .then(x.lfs.cmp(&y.lfs))
        });
        let energy_of = |m: Option<u32>| {
            product
                .iter()
                .find(|i| Some(i.m) == m)
                .and_then(|i| i.energy)
        };
        for w in paired.windows(2) {
            let below = match (energy_of(w[1].m), energy_of(w[0].m)) {
                (Some(high), Some(low)) => high < low,
                _ => w[1].m < w[0].m,
            };
            if below {
                find(
                    "3 out of order",
                    w[1],
                    format!("{}; {}", w[0].describe(), w[1].describe()),
                );
            }
        }
    }
    findings
}

/// Whether two decay libraries agree on a product's isomers: as many, each of
/// the same half-life within [`HALF_LIFE_FACTOR`], and at the same energy
/// within 3 keV or of unknown energy in both.
fn agree(x: &[Isomer], y: &[Isomer]) -> bool {
    x.len() == y.len()
        && x.iter().zip(y).all(|(a, b)| {
            let half_lives = match (a.half_life, b.half_life) {
                (Some(s), Some(t)) => s.max(t) <= HALF_LIFE_FACTOR * s.min(t),
                (None, None) => true,
                _ => false,
            };
            let energies = match (a.energy, b.energy) {
                (Some(e), Some(f)) => (e - f).abs() <= ISOMER_ENERGY_TOLERANCE,
                (None, None) => true,
                _ => false,
            };
            half_lives && energies
        })
}

/// Check 5 across the pairings of one branching library, and the notes on
/// levels that land on states of different half-lives under decay libraries
/// that disagree.
fn check_across(branching: &str, by_decay: &ByDecay<'_>) -> (Vec<Finding>, Vec<Finding>) {
    let within = |x: f64, y: f64| x.max(y) <= HALF_LIFE_FACTOR * x.min(y);
    // Per level: each decay library's state, as (decay, target, half-life).
    type Seen<'a> = Vec<(&'a str, String, f64)>;
    let mut seen: BTreeMap<LevelKey, (u32, u32, Seen<'_>)> = BTreeMap::new();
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
                seen.entry(p.key())
                    .or_insert((p.z, p.a, Vec::new()))
                    .2
                    .push((*decay, p.target.clone(), t));
            }
        }
    }
    let none = Vec::new();
    let (mut findings, mut notes) = (Vec::new(), Vec::new());
    for ((parent, reaction, lfs), (z, a, placed)) in seen {
        let product = |d: &str| by_decay[d].1.get(&(z, a)).unwrap_or(&none);
        let mut differ = false;
        let mut avoidable = false;
        for (d1, _, t1) in &placed {
            for (d2, _, t2) in &placed {
                if !within(*t1, *t2) {
                    differ = true;
                    avoidable |= agree(product(d1), product(d2));
                }
            }
        }
        if !differ {
            continue;
        }
        let text = placed
            .iter()
            .map(|(d, target, t)| format!("{d}: {target} {t:.3e} s"))
            .collect::<Vec<_>>()
            .join("; ");
        let finding = Finding {
            check: if avoidable {
                "5 different states in agreeing decay data"
            } else {
                "note: different states in disagreeing decay data"
            },
            branching: branching.to_string(),
            decay: "*".to_string(),
            parent: parent.clone(),
            reaction: reaction.clone(),
            lfs,
            text: format!("{parent} {reaction} level {lfs}: {text}"),
        };
        if avoidable {
            findings.push(finding);
        } else {
            notes.push(finding);
        }
    }
    (findings, notes)
}

/// A level energy `known.tsv` names, in keV, matches a level within this.
const KNOWN_WINDOW_KEV: f64 = 0.5;

/// One line of `known.tsv`: a level a branching library gives a product, by
/// its energy, and the half-life of the state it is.
struct Known {
    branching: String,
    product: (u32, u32),
    energy_kev: f64,
    half_life: f64,
    why: String,
}

/// The levels whose state is known: `branching`, `product`, `energy_keV` as
/// the library states it, the state's `half_life_s`, and `why`, tab
/// separated.
fn known() -> Vec<Known> {
    let Ok(text) = fs::read_to_string(data_dir().join("known.tsv")) else {
        return Vec::new();
    };
    text.lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert!(f.len() >= 5, "known.tsv: a line needs 5 fields: {l}");
            let (z, a, _) = endf::zam(f[1]).unwrap_or_else(|e| panic!("known.tsv: {e}: {l}"));
            Known {
                branching: f[0].to_string(),
                product: (z, a),
                energy_kev: f[2].parse().unwrap(),
                half_life: f[3].parse().unwrap(),
                why: f[4].to_string(),
            }
        })
        .collect()
}

/// Check 6 for one branching library.
fn check_known(branching: &str, by_decay: &ByDecay<'_>) -> Vec<Finding> {
    let within = |x: f64, y: f64| x.max(y) <= HALF_LIFE_FACTOR * x.min(y);
    let mut findings = Vec::new();
    for k in known().into_iter().filter(|k| k.branching == branching) {
        let at = |p: &Placement| {
            (p.z, p.a) == k.product
                && p.energy
                    .is_some_and(|e| (e / 1e3 - k.energy_kev).abs() <= KNOWN_WINDOW_KEV)
        };
        let mut found_level = false;
        for (decay, (rows, isomers)) in by_decay {
            let product = isomers.get(&k.product).map_or(&[][..], Vec::as_slice);
            if !product
                .iter()
                .any(|i| i.half_life.is_some_and(|t| within(t, k.half_life)))
            {
                continue;
            }
            let on_it = |p: &Placement| {
                p.m.is_some_and(|m| {
                    product
                        .iter()
                        .find(|i| i.m == m)
                        .and_then(|i| i.half_life)
                        .is_some_and(|t| within(t, k.half_life))
                })
            };
            for p in rows.iter().filter(|p| at(p)) {
                found_level = true;
                let shared = rows
                    .iter()
                    .any(|o| o.parent == p.parent && o.lfs != p.lfs && at(o) && on_it(o));
                if !on_it(p) && !shared {
                    findings.push(Finding {
                        check: "6 a known level on the wrong state",
                        branching: branching.to_string(),
                        decay: decay.to_string(),
                        parent: p.parent.clone(),
                        reaction: p.reaction.clone(),
                        lfs: p.lfs,
                        text: format!(
                            "{} should be the {:.3e} s state ({}) | isomers: {}",
                            p.describe(),
                            k.half_life,
                            k.why,
                            list(product)
                        ),
                    });
                }
            }
        }
        assert!(
            found_level,
            "known.tsv: {branching} gives no level of {:?} at {} keV",
            k.product, k.energy_kev
        );
    }
    findings
}

/// The levels of one pairing an evaluation gives the energy of another level
/// of their group, for the report.
fn shared_energies(branching: &str, decay: &str, rows: &[Placement]) -> Vec<Finding> {
    let mut by_energy: BTreeMap<(String, String, u32, u32, i64), Vec<&Placement>> = BTreeMap::new();
    for p in rows {
        if let Some(e) = p.energy {
            by_energy
                .entry((
                    p.parent.clone(),
                    p.reaction.clone(),
                    p.z,
                    p.a,
                    e.round() as i64,
                ))
                .or_default()
                .push(p);
        }
    }
    by_energy
        .values()
        .filter(|g| g.len() > 1)
        .map(|g| Finding {
            check: "note: two levels of one reaction at one energy",
            branching: branching.to_string(),
            decay: decay.to_string(),
            parent: g[0].parent.clone(),
            reaction: g[0].reaction.clone(),
            lfs: g[0].lfs,
            text: g
                .iter()
                .map(|p| p.describe())
                .collect::<Vec<_>>()
                .join("; "),
        })
        .collect()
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
    let mut notes = Vec::new();
    let mut summary = String::from(
        "branching\tdecay\tlevels\tunknown fate\tground\tpaired > 3 keV off\tfindings\n",
    );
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
            let ground = rows.iter().filter(|p| p.m == Some(0)).count();
            let far = rows
                .iter()
                .filter(|p| {
                    let stated = p.m.filter(|&m| m > 0).and_then(|m| {
                        isomers
                            .get(&(p.z, p.a))
                            .and_then(|l| l.iter().find(|i| i.m == m))
                            .and_then(|i| i.energy)
                    });
                    matches!((p.energy, stated), (Some(e), Some(s)) if (e - s).abs() > ISOMER_ENERGY_TOLERANCE)
                })
                .count();
            writeln!(
                summary,
                "{branching}\t{decay}\t{}\t{unknown}\t{ground}\t{far}\t{}",
                rows.len(),
                found.len()
            )
            .unwrap();
            findings.extend(found);
            if decay == DECAY[0] {
                notes.extend(shared_energies(branching, decay, &rows));
            }
            by_decay.insert(decay, (rows, isomers));
        }
        let (across, disagreeing) = check_across(branching, &by_decay);
        findings.extend(across);
        notes.extend(disagreeing);
        findings.extend(check_known(branching, &by_decay));

        // 7. The placement table.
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
    let mut by_note: BTreeMap<&str, Vec<&Finding>> = BTreeMap::new();
    for f in &notes {
        by_note.entry(f.check).or_default().push(f);
    }
    for (check, list) in by_check.iter().chain(&by_note) {
        writeln!(report, "\n## {check}: {}", list.len()).unwrap();
        for f in list {
            writeln!(report, "{} x {}: {}", f.branching, f.decay, f.text).unwrap();
        }
    }
    fs::write(work.join("report.txt"), &report).unwrap();
    eprintln!("{summary}");
    for (check, list) in by_check.iter().chain(&by_note) {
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
