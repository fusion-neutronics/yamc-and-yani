//! A release built from some parts and carried over for the rest.
//!
//! A change to one part (the branching tables, say) need not rebuild the
//! whole library, NJOY included. The build makes the parts asked for and
//! carries every other part of the library's current release over to the new
//! release unchanged: the new manifest lists the carried files exactly as the
//! current one does, and publishing copies them from the current release's
//! prefix to the new one.
//!
//! What a carried release must not do is mix builds, so the build refuses to
//! carry:
//!
//! - from a release of another library, or in another format, since the new
//!   release holds one format;
//! - into a release that is not newer than the one carried from;
//! - when every part is rebuilt, which is a whole build, or when the release
//!   carried from has no files for a part it would carry;
//! - when the library's pinned sources are not exactly those the carried
//!   release records. The rebuilt parts read the same sources the carried
//!   ones were built from: the branching tables name their levels against the
//!   library's own decay evaluation, so they must read the decay files the
//!   carried decay table was made from.
//!
//! The carried release names where each of its parts was built in the
//! manifest's `provenance.built`, and the parts carried, and from which
//! release, in `provenance.carried`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::{json, Value};
use yamc_nuclide::storage::release::{self, ManifestFile, MANIFEST_SCHEMA, NOTICE};

use crate::recipe::{Part, Recipe};

/// What a build carries from the library's current release.
#[derive(Debug, Clone)]
pub struct Carry {
    /// The release carried from.
    pub release: String,
    /// The sha256 of its manifest, as `latest.json` names it.
    pub manifest_sha256: String,
    /// The parts carried, in the order the recipe lists them.
    pub parts: Vec<Part>,
    /// Their files, as the carried release's manifest lists them.
    pub files: Vec<ManifestFile>,
    /// Where each carried part was built: its `provenance.built` entry.
    pub built: BTreeMap<String, Value>,
    /// The `converter` stamps of the builds that wrote the carried files.
    pub converters: Vec<String>,
    /// The carried release's `provenance.sources`, which are the new
    /// release's too.
    pub sources: Value,
}

/// The parts that ran NJOY, whose `provenance.built` entry names its version.
pub fn runs_njoy(part: Part) -> bool {
    matches!(part, Part::Neutron | Part::Thermal)
}

/// The part a published path belongs to, or `None` for the release's
/// `NOTICE.md`, which every build writes for itself.
pub fn part_of(path: &str) -> Result<Option<Part>, String> {
    if path == NOTICE {
        return Ok(None);
    }
    let (top, rest) = path.split_once('/').unwrap_or((path, ""));
    let name = if top == "transmutation" {
        rest.split_once('/')
            .and_then(|(dir, _)| dir.strip_suffix(".arrow"))
            .unwrap_or("")
    } else {
        top
    };
    match Part::parse(name) {
        Ok(part) if part.is_chain() == (top == "transmutation") => Ok(Some(part)),
        _ => Err(format!(
            "{path} belongs to no part of a library, so it cannot be carried"
        )),
    }
}

/// Plan a build of `rebuilt` that carries the rest of `recipe`'s parts from
/// the release whose manifest is `manifest` (its bytes, read from `path`),
/// into release `release`. `sources` are the library's pinned sources, as a
/// whole build of it records them in `provenance.sources`.
pub fn plan(
    recipe: &Recipe,
    rebuilt: &[Part],
    path: &Path,
    manifest: &[u8],
    release: &str,
    sources: &Value,
) -> Result<Carry, String> {
    let shown = path.display();
    let read = release::parse_local_manifest(path, manifest)?
        .ok_or_else(|| format!("{shown} lists no files, so it is not a release manifest"))?;
    let m = &read.manifest;
    if m.schema.as_deref() != Some(MANIFEST_SCHEMA) {
        return Err(format!("{shown} is not a {MANIFEST_SCHEMA} manifest"));
    }
    if m.keyword != recipe.keyword {
        return Err(format!(
            "{shown} is a release of {}, and this build is {}",
            m.keyword, recipe.keyword
        ));
    }
    if m.format_version != nuclear_data_schema::FORMAT_VERSION {
        return Err(format!(
            "{} release {} is format_version {}, and this build writes {}: a release \
             holds one format, so build the whole library",
            m.keyword,
            m.release,
            m.format_version,
            nuclear_data_schema::FORMAT_VERSION
        ));
    }
    if order(release) <= order(&m.release) {
        return Err(format!(
            "this build is release {release}, which is not newer than {}, the release \
             it carries from; start a new release",
            m.release
        ));
    }

    let carried: Vec<Part> = recipe
        .parts
        .iter()
        .copied()
        .filter(|p| !rebuilt.contains(p))
        .collect();
    if carried.is_empty() {
        return Err(format!(
            "every part of {} is rebuilt, so nothing is carried: build the whole \
             library without carrying",
            recipe.keyword
        ));
    }
    let mut files = Vec::new();
    let mut found = BTreeSet::new();
    for file in &m.files {
        let Some(part) = part_of(&file.path)? else {
            continue;
        };
        if !recipe.parts.contains(&part) {
            return Err(format!(
                "{} release {} holds {}, a part {} no longer builds",
                m.keyword,
                m.release,
                part.name(),
                recipe.keyword
            ));
        }
        if carried.contains(&part) {
            found.insert(part);
            files.push(file.clone());
        }
    }
    let missing: Vec<&str> = carried
        .iter()
        .filter(|p| !found.contains(p))
        .map(|p| p.name())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{} release {} has no {} to carry",
            m.keyword,
            m.release,
            missing.join(" or ")
        ));
    }

    let recorded = m.provenance.get("sources").cloned().unwrap_or(Value::Null);
    if let Some(differ) = source_difference(sources, &recorded) {
        return Err(format!(
            "{} release {} was built from other sources than {} pins now ({differ}), so \
             its parts cannot be carried beside parts built from these: build the whole \
             library",
            m.keyword, m.release, recipe.keyword
        ));
    }

    let built = built_by(m, &carried)?;
    let mut converters: Vec<String> = built
        .values()
        .filter_map(|b| b["converter"].as_str().map(str::to_string))
        .collect();
    converters.sort_unstable();
    converters.dedup();
    Ok(Carry {
        release: m.release.clone(),
        manifest_sha256: read.manifest_sha256.clone(),
        parts: carried,
        files,
        built,
        converters,
        sources: recorded,
    })
}

/// `provenance.built` for the carried parts: copied from the carried
/// release's own record, or, for a release built whole before that record
/// existed, its one converter and NJOY for every part.
fn built_by(m: &release::Manifest, carried: &[Part]) -> Result<BTreeMap<String, Value>, String> {
    let mut out = BTreeMap::new();
    if let Some(record) = m.provenance.get("built").and_then(Value::as_object) {
        for part in carried {
            let entry = record.get(part.name()).ok_or_else(|| {
                format!(
                    "{} release {} does not record where its {} was built",
                    m.keyword,
                    m.release,
                    part.name()
                )
            })?;
            out.insert(part.name().to_string(), entry.clone());
        }
        return Ok(out);
    }
    let [converter] = m.converters.as_slice() else {
        return Err(format!(
            "{} release {} names {} converters and not which part each built, so its \
             parts cannot be carried",
            m.keyword,
            m.release,
            m.converters.len()
        ));
    };
    let njoy = m.provenance.get("njoy").cloned().unwrap_or(Value::Null);
    for part in carried {
        let mut entry = json!({"release": m.release, "converter": converter});
        if runs_njoy(*part) {
            entry["njoy"] = njoy.clone();
        }
        out.insert(part.name().to_string(), entry);
    }
    Ok(out)
}

/// How two `provenance.sources` lists differ, or `None` when they name the
/// same files at the same sizes and sha256s.
fn source_difference(pinned: &Value, recorded: &Value) -> Option<String> {
    let index = |list: &Value| -> BTreeMap<String, (Option<u64>, Option<String>)> {
        list.as_array()
            .into_iter()
            .flatten()
            .filter_map(|s| {
                Some((
                    s.get("name")?.as_str()?.to_string(),
                    (
                        s.get("bytes").and_then(Value::as_u64),
                        s.get("sha256")
                            .and_then(Value::as_str)
                            .map(str::to_lowercase),
                    ),
                ))
            })
            .collect()
    };
    let (pinned, recorded) = (index(pinned), index(recorded));
    let mut differ = Vec::new();
    for (name, pin) in &pinned {
        match recorded.get(name) {
            None => differ.push(format!("{name} is not among its sources")),
            Some(was) if was != pin => differ.push(format!("{name} has another sha256")),
            Some(_) => {}
        }
    }
    for name in recorded.keys().filter(|n| !pinned.contains_key(*n)) {
        differ.push(format!("{name} is no longer pinned"));
    }
    (!differ.is_empty()).then(|| differ.join("; "))
}

/// Release ids in their natural order, so `2026-10-01.10` comes after
/// `2026-10-01.9`, as `release_manifest.py` orders them.
fn order(release: &str) -> Vec<(u8, u64, String)> {
    let mut out = Vec::new();
    let mut rest = release;
    while let Some(c) = rest.chars().next() {
        let digits = c.is_ascii_digit();
        let end = rest
            .find(|ch: char| ch.is_ascii_digit() != digits)
            .unwrap_or(rest.len());
        let (run, tail) = rest.split_at(end);
        out.push(match run.parse::<u64>() {
            Ok(n) if digits => (0, n, String::new()),
            _ => (1, 0, run.to_string()),
        });
        rest = tail;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe;

    const OLD: &str = "yani-python 0.27.0 (core 4c80343ae30d57e33b2b1c8bb99f53338ac36f4e)";

    fn file(path: &str) -> Value {
        json!({"path": path, "bytes": 3, "sha256": "ab".repeat(32)})
    }

    /// The endf-b8.1 recipe's pinned sources, as a whole build records them.
    fn pinned() -> Value {
        let recipe = recipe::recipe("endf-b8.1").unwrap();
        crate::generate::pinned_sources(recipe)
    }

    /// A manifest of endf-b8.1 release 2026-11-13, built whole by one
    /// converter, holding one file of each of its parts.
    fn manifest(provenance: Value, converters: &[&str]) -> Vec<u8> {
        let files: Vec<Value> = [
            "NOTICE.md",
            "neutron/Fe56.arrow/nuclide.arrow",
            "neutron/index.json",
            "photon/Fe.arrow/photon.arrow",
            "photon/index.json",
            "thermal/c_H_in_H2O.arrow/thermal.arrow",
            "thermal/index.json",
            "transmutation/branching.arrow/branching.arrow",
            "transmutation/decay.arrow/decay.arrow",
            "transmutation/fission_yields.arrow/fission_yields.arrow",
            "transmutation/reactions.arrow/reactions.arrow",
        ]
        .into_iter()
        .map(file)
        .collect();
        serde_json::to_vec(&json!({
            "schema": MANIFEST_SCHEMA, "schema_version": 1,
            "keyword": "endf-b8.1", "release": "2026-11-13",
            "format_version": nuclear_data_schema::FORMAT_VERSION,
            "converters": converters, "provenance": provenance, "files": files,
        }))
        .unwrap()
    }

    fn whole() -> Vec<u8> {
        manifest(json!({"njoy": "2016.80", "sources": pinned()}), &[OLD])
    }

    fn plan_endf(bytes: &[u8], release: &str) -> Result<Carry, String> {
        let recipe = recipe::recipe("endf-b8.1").unwrap();
        plan(
            recipe,
            &[Part::Branching],
            Path::new("manifest.json"),
            bytes,
            release,
            &pinned(),
        )
    }

    #[test]
    fn every_published_path_belongs_to_a_part() {
        let cases = [
            ("neutron/Fe56.arrow/nuclide.arrow", Part::Neutron),
            ("neutron/index.json", Part::Neutron),
            ("thermal/c_H_in_H2O.arrow/x", Part::Thermal),
            ("transmutation/fission_yields.arrow/x", Part::FissionYields),
            (
                "transmutation/branching.arrow/provenance.json",
                Part::Branching,
            ),
        ];
        for (path, part) in cases {
            assert_eq!(part_of(path).unwrap(), Some(part), "{path}");
        }
        assert_eq!(part_of(NOTICE).unwrap(), None);
        for path in [
            "README.md",
            "transmutation/aliases.arrow/x",
            "decay/x",
            "transmutation/neutron.arrow/x",
        ] {
            assert!(part_of(path).is_err(), "{path}");
        }
    }

    /// Rebuilding the branching of a release built whole carries every other
    /// part, file for file, each recorded as built where it was.
    #[test]
    fn a_whole_release_carries_every_part_not_rebuilt() {
        let carry = plan_endf(&whole(), "2026-11-29").unwrap();
        assert_eq!(carry.release, "2026-11-13");
        assert_eq!(carry.manifest_sha256, release::sha256_hex(&whole()));
        let names: Vec<&str> = carry.parts.iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            [
                "neutron",
                "photon",
                "decay",
                "reactions",
                "fission_yields",
                "thermal"
            ]
        );
        let paths: Vec<&str> = carry.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths.len(), 9);
        assert!(!paths
            .iter()
            .any(|p| p.contains("branching") || *p == NOTICE));
        assert_eq!(carry.converters, [OLD]);
        assert_eq!(
            carry.built["neutron"],
            json!({"release": "2026-11-13", "converter": OLD, "njoy": "2016.80"})
        );
        assert_eq!(
            carry.built["decay"],
            json!({"release": "2026-11-13", "converter": OLD})
        );
        assert_eq!(carry.sources, pinned());
    }

    /// A release that was itself carried says where each part was built, and
    /// carrying again keeps that, so its converters stay exact.
    #[test]
    fn a_carried_release_carries_the_record_of_where_each_part_was_built() {
        let newer = "yani-python 0.38.0 (core ffff)";
        let mut built = serde_json::Map::new();
        for part in recipe::recipe("endf-b8.1").unwrap().parts {
            let entry = if *part == Part::Branching {
                json!({"release": "2026-11-20", "converter": newer})
            } else {
                json!({"release": "2026-11-13", "converter": OLD})
            };
            built.insert(part.name().to_string(), entry);
        }
        let bytes = manifest(json!({"sources": pinned(), "built": built}), &[OLD, newer]);
        let carry = plan_endf(&bytes, "2026-11-29").unwrap();
        assert_eq!(carry.converters, [OLD]);
        assert!(!carry.built.contains_key("branching"));

        let recipe = recipe::recipe("endf-b8.1").unwrap();
        let carry = plan(
            recipe,
            &[Part::Decay],
            Path::new("manifest.json"),
            &bytes,
            "2026-11-29",
            &pinned(),
        )
        .unwrap();
        assert_eq!(carry.converters, [OLD, newer]);
    }

    #[test]
    fn what_cannot_be_carried_is_refused() {
        let refused = |bytes: &[u8], release: &str, want: &str| {
            let err = plan_endf(bytes, release).unwrap_err();
            assert!(err.contains(want), "{want}: {err}");
        };
        refused(&whole(), "2026-11-13", "not newer");
        refused(&whole(), "2026-11-12", "not newer");

        let other = String::from_utf8(whole())
            .unwrap()
            .replace("\"endf-b8.1\"", "\"jeff-4.0\"");
        refused(other.as_bytes(), "2026-11-29", "release of jeff-4.0");

        let current = nuclear_data_schema::FORMAT_VERSION;
        let format = String::from_utf8(whole()).unwrap().replace(
            &format!("\"format_version\":{current}"),
            &format!("\"format_version\":{}", current + 1),
        );
        // Not a format this build reads, refused as the reader refuses it.
        assert!(plan_endf(format.as_bytes(), "2026-11-29").is_err());

        let two = manifest(json!({"sources": pinned()}), &[OLD, "yani-python 0.30.0"]);
        refused(&two, "2026-11-29", "names 2 converters");

        let mut sources = pinned();
        sources[0]["sha256"] = json!("00".repeat(32));
        let stale = manifest(json!({"sources": sources}), &[OLD]);
        refused(&stale, "2026-11-29", "has another sha256");

        let mut sources = pinned();
        sources.as_array_mut().unwrap().pop();
        let fewer = manifest(json!({"sources": sources}), &[OLD]);
        refused(&fewer, "2026-11-29", "is not among its sources");

        let no_thermal = String::from_utf8(whole())
            .unwrap()
            .replace(
                "thermal/c_H_in_H2O.arrow/thermal.arrow",
                "neutron/H1.arrow/x",
            )
            .replace("thermal/index.json", "neutron/H1.arrow/y");
        refused(
            no_thermal.as_bytes(),
            "2026-11-29",
            "has no thermal to carry",
        );

        let recipe = recipe::recipe("endf-b8.1").unwrap();
        let err = plan(
            recipe,
            recipe.parts,
            Path::new("manifest.json"),
            &whole(),
            "2026-11-29",
            &pinned(),
        )
        .unwrap_err();
        assert!(err.contains("nothing is carried"), "{err}");
    }

    #[test]
    fn release_ids_are_ordered_naturally() {
        assert!(order("2026-11-29") > order("2026-11-13"));
        assert!(order("2026-10-01.10") > order("2026-10-01.9"));
        assert!(order("2026-10-01.1") > order("2026-10-01"));
        assert_eq!(order("2026-10-01"), order("2026-10-01"));
    }
}
