//! Curated material collections.
//!
//! A collection is a read-only, name-keyed table of published material
//! compositions that resolves to an ordinary [`Material`]. Everything
//! downstream (transport, transmutation, mixing) is therefore unchanged: a
//! collection is a lookup, not a new material type.
//!
//! [`pnnl::PNNL`] is the PNNL Compendium of Material Composition Data for
//! Radiation Transport Modeling (PNNL-15870, Rev. 2); [`fusion::FUSION`] holds
//! the common fusion materials at their specified compositions, impurities
//! included. Both are bundled in the binary.

pub mod fusion;
pub mod pnnl;

use crate::material::Material;
use std::sync::OnceLock;

/// Every bundled collection, in the order `collections()` lists them.
pub fn all() -> [&'static Collection; 2] {
    [&pnnl::PNNL, &fusion::FUSION]
}

/// A bundled, name-keyed table of published compositions.
pub struct Collection {
    /// The attribute name it is reached by, e.g. `"pnnl"`.
    pub key: &'static str,
    /// Short citation for the collection as a whole.
    pub citation: &'static str,
    /// Where the collection's source can be read.
    pub url: &'static str,
    /// `"atom"` or `"mass"`: what the table's fractions are.
    fraction: &'static str,
    data: &'static str,
    entries: OnceLock<Vec<CollectionEntry>>,
}

impl Collection {
    const fn new(
        key: &'static str,
        citation: &'static str,
        url: &'static str,
        fraction: &'static str,
        data: &'static str,
    ) -> Self {
        Collection {
            key,
            citation,
            url,
            fraction,
            data,
            entries: OnceLock::new(),
        }
    }

    /// Every entry, in source order. Parsed once, on first use.
    pub fn entries(&self) -> &[CollectionEntry] {
        self.entries
            .get_or_init(|| parse_table(self.data, self.fraction))
    }

    /// The entry with exactly this name.
    pub fn entry(&self, name: &str) -> Option<&CollectionEntry> {
        self.entries().iter().find(|e| e.name == name)
    }

    /// Every material name, in source order.
    pub fn names(&self) -> Vec<&'static str> {
        self.entries().iter().map(|e| e.name).collect()
    }

    /// Names containing `query`, compared case-insensitively.
    pub fn search(&self, query: &str) -> Vec<&'static str> {
        let needle = query.to_lowercase();
        self.entries()
            .iter()
            .filter(|e| e.name.to_lowercase().contains(&needle))
            .map(|e| e.name)
            .collect()
    }

    /// The named entry, or a message listing near matches, so a
    /// misremembered name fails with something actionable.
    pub fn lookup(&self, name: &str) -> Result<&CollectionEntry, String> {
        self.entry(name)
            .ok_or_else(|| self.unknown_name_error(name))
    }

    /// Build a [`Material`] for the named entry.
    pub fn material(&self, name: &str) -> Result<Material, String> {
        self.lookup(name)?.to_material()
    }

    /// The names sharing the most words with `name` are its near matches, so
    /// "Steel 316" suggests "Steel, Stainless 316".
    fn unknown_name_error(&self, name: &str) -> String {
        let query = name.to_lowercase();
        let words: Vec<&str> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 2)
            .collect();
        let shared = |entry: &CollectionEntry| {
            let entry = entry.name.to_lowercase();
            words.iter().filter(|w| entry.contains(**w)).count()
        };
        let most = self.entries().iter().map(shared).max().unwrap_or(0);
        let hits: Vec<String> = self
            .entries()
            .iter()
            .filter(|e| most > 0 && shared(e) == most)
            .take(5)
            .map(|e| format!("'{}'", e.name))
            .collect();
        if hits.is_empty() {
            format!(
                "no material named '{name}' in the {} collection ({} entries); \
                 use search() to find one",
                self.key,
                self.entries().len()
            )
        } else {
            format!(
                "no material named '{name}' in the {} collection; did you mean: {}",
                self.key,
                hits.join(", ")
            )
        }
    }
}

/// One entry in a curated collection.
///
/// `composition` keys are element symbols (`"Fe"`) or nuclide names
/// (`"U235"`), and the values are atom or mass fractions, as `fraction` says. Element symbols are
/// expanded with yamc's own natural abundances when the entry is turned into
/// a [`Material`]; nuclide names are used as given.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionEntry {
    /// Name exactly as printed in the source document.
    pub name: &'static str,
    /// The source document's own entry number, for citation.
    pub number: u32,
    /// Mass density in g/cm3.
    pub density: f64,
    /// Chemical formula where the source states one.
    pub formula: Option<&'static str>,
    /// `(element symbol or nuclide name, fraction)`, in source order.
    pub composition: Vec<(&'static str, f64)>,
    /// `"atom"` or `"mass"`: what the composition's fractions are.
    pub fraction: &'static str,
    /// The entry's own source, where it differs from the collection's.
    pub source: Option<&'static str>,
}

impl CollectionEntry {
    /// Build a [`Material`] from this entry.
    ///
    /// The material carries the entry's name and density; everything else
    /// (id, volume, temperature, transmutable) is left at the `Material`
    /// default for the caller to set.
    pub fn to_material(&self) -> Result<Material, String> {
        self.to_material_at_density(self.density, "g/cm3")
    }

    /// Build a [`Material`] from this entry at `density` in `units` (any
    /// [`Material::new`] unit: `"g/cm3"`, `"g/cc"`, `"kg/m3"` or
    /// `"atom/barn-cm"`) in place of the reference density, e.g. for a
    /// porous or void-diluted form of the material.
    pub fn to_material_at_density(&self, density: f64, units: &str) -> Result<Material, String> {
        use std::collections::HashMap;
        use yamc_nuclide::composition;

        let mut nuclides: HashMap<String, f64> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for (key, fraction) in &self.composition {
            // A key with no digits is an element symbol; expand it with
            // yamc's abundances so the collection never pins the source
            // document's abundance vintage. Anything else is a nuclide.
            let expanded = if key.chars().any(|c| c.is_ascii_digit()) {
                composition::validate_nuclide_name(key)?;
                HashMap::from([(key.to_string(), *fraction)])
            } else {
                composition::expand_element(key, *fraction, self.fraction)?
            };
            let mut names: Vec<&String> = expanded.keys().collect();
            names.sort();
            for n in names {
                if !order.contains(n) {
                    order.push(n.clone());
                }
            }
            composition::merge_nuclides(&mut nuclides, &expanded);
        }

        let mut material = Material::new(nuclides, self.fraction, units, Some(density))?;
        material.nuclide_input_order = Some(order);
        material.name = Some(self.name.to_string());
        Ok(material)
    }

    /// Mass density of `material` over this entry's reference density. Above
    /// 1 the material is denser than the published one, which no void fraction
    /// or porosity can make it.
    pub fn density_ratio(&self, material: &Material) -> Result<f64, String> {
        Ok(material.get_mass_density()? / self.density)
    }
}

/// Parse the bundled pipe-delimited table format.
///
/// `number|name|density|formula|<key> <fraction> <key> <fraction> ...[|source]`
/// with `#` comment lines. Panics on a malformed line: the input is a
/// generated file compiled into the binary, so a failure here is a build
/// defect, not user input.
fn parse_table(data: &'static str, fraction: &'static str) -> Vec<CollectionEntry> {
    data.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|line| {
            let mut fields = line.splitn(6, '|');
            let mut next = |what: &str| {
                fields
                    .next()
                    .unwrap_or_else(|| panic!("collection row missing {what}: {line}"))
            };
            let number = next("number")
                .parse()
                .unwrap_or_else(|e| panic!("bad number in {line}: {e}"));
            let name = next("name");
            let density = next("density")
                .parse()
                .unwrap_or_else(|e| panic!("bad density in {line}: {e}"));
            let formula = next("formula");
            let mut parts = next("composition").split_whitespace();
            let mut composition = Vec::new();
            while let Some(key) = parts.next() {
                let value = parts
                    .next()
                    .unwrap_or_else(|| panic!("odd composition field count in {line}"));
                composition.push((
                    key,
                    value
                        .parse()
                        .unwrap_or_else(|e| panic!("bad fraction in {line}: {e}")),
                ));
            }
            CollectionEntry {
                name,
                number,
                density,
                formula: (!formula.is_empty()).then_some(formula),
                composition,
                fraction,
                source: fields.next(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_have_no_stray_spaces() {
        for collection in all() {
            for e in collection.entries() {
                let words: Vec<_> = e.name.split_whitespace().collect();
                assert_eq!(e.name, words.join(" "), "entry {}", e.number);
            }
        }
    }
}
