//! Resonance self-shielding of the collapse.
//!
//! [`compute_multigroup_reaction_rates`](crate::compute_multigroup_reaction_rates)
//! folds the caller's spectrum against the pointwise cross section as if that
//! spectrum were the flux *inside* the material. What a caller usually has is
//! the flux in the surrounding field. Inside a lump the two differ wherever the
//! total cross section is large: the flux is depressed across a resonance, so
//! the true reaction rate is below what the unshielded fold reports.
//!
//! What is corrected here is the shape of the flux **inside** each group. The
//! group totals the caller supplied are preserved exactly, because they are the
//! measurement or the transport result and this has no business rescaling them.
//! So the correction is a per-group, per-reaction weighting, and a nuclide with
//! no resonances in a group comes back with the number it had before.
//!
//! # The escape term has to be given, not guessed
//!
//! Both methods need to know how easily a neutron leaves the lump, which is
//! geometry, and a [`Material`] has none. So [`Shielding`] takes a mean chord
//! length `4V/S` -- twice the thickness for a thin slab, `4R/3` for a sphere --
//! and no shape is ever inferred. Absent means no shielding at all and a result
//! bit-identical to a run without this module, which is the same "absent is not
//! zero" rule the uncertainty work uses: a run that did not shield must say so
//! rather than quietly look like one that did.
//!
//! # One method, checked against an exact reference
//!
//! The flux inside the lump solves
//!
//! ```text
//! (Sigma_t(u) + Sigma_e) phi(u) = int_{u-du}^{u} Sigma_s(u') phi(u')
//!                                 e^{-(u-u')} / (1-alpha) du'  +  Sigma_e
//! ```
//!
//! marched down in lethargy, so the in-scattering source is the collision
//! density the march has already found above each point: inside a resonance
//! that flux is depressed, and the source with it. It makes no assumption about
//! resonances being narrow.
//!
//! The reference solves the same equation exactly. W186 at the density of
//! tungsten metal, mixed with H-1, whose flat scattering and wide collision
//! window make it the escape term, transported by yamc as an infinite medium.
//! At a background of 16 b per W186 atom (a 1 cm chord of the metal) the
//! `(n,gamma)` group factor is 0.079 here and 0.074 there over 15 to 25 eV, and
//! 0.108 and 0.109 over 100 to 300 eV. From 1.6 to 1600 b the two agree within
//! 2% to 11% over 15 to 25 eV, and within 0.5% to 4.4% over 100 to 300 eV, the
//! gap growing as the lump gets denser.
//!
//! The march runs on a uniform lethargy grid joined with every point of the
//! data, so a resonance narrower than the uniform step is still resolved where
//! it is (#120), and the window integral is carried from point to point, so
//! the extra points cost one step each.
//!
//! The narrow-resonance approximation, which takes the source at its
//! asymptotic `1/E` form, is not offered. Whether it holds depends on the
//! field and the composition, which a caller cannot judge up front, and this
//! solve needs no such judgement. Nor does a foil measurement settle shielding
//! here: W186(n,gamma) in FNG-tung measures above the dilute calculation, so any
//! shielding correction, right or wrong, moves the calculation away from it.
//!
//! It costs nothing to ship: `reactions.arrow` already carries MT=1 and MT=2,
//! so this adds no bytes to what is downloaded.

use std::collections::HashMap;

use yamc_materials::material::Material;
use yamc_nuclide::reaction::Reaction;

/// Total cross section, the mixture denominator of the flux depression.
const MT_TOTAL: i32 = 1;
/// Elastic scattering, the in-scattering source of the slowing-down solve.
///
/// Named here rather than at the call site so the two MTs this module needs are
/// stated together; [`crate::multigroup`] looks the reaction up with it.
pub const MT_ELASTIC: i32 = 2;

/// Lethargy steps per collision window on the base grid.
///
/// The march grid is this uniform grid joined with every energy point of the
/// shielded nuclide's own data, so each of its resonances is resolved by its
/// own points wherever it is, however narrow (#120). The base grid only has to
/// carry the flux between them, where 24 points per window is within 0.1% of
/// finer ones.
const STEPS_PER_WINDOW: usize = 24;
/// Windows of asymptotic flux before the march is trusted.
const BURN_IN_WINDOWS: usize = 3;
/// Below this the resolved resonances are gone and shielding with them.
const TOP_ENERGY_EV: f64 = 2.0e7;
const BOTTOM_ENERGY_EV: f64 = 1.0e-5;

/// The form of the lump, for turning a volume into a mean chord.
///
/// The chord is `4V/S`, so the shape decides how much surface a given volume
/// hides behind. A sphere is the extreme: it has the least surface for its
/// volume, so it gives the longest chord and the most shielding of any shape.
/// Assuming one is therefore not a neutral default but an upper bound, which is
/// why the shape is asked for rather than picked.
///
/// Each variant carries exactly the dimension a volume cannot supply, and no
/// more, so nothing is ever specified twice and there is no disagreement to
/// police. A sphere and a cube are fixed by their volume alone; a foil needs its
/// thickness, and a cylinder or a wire its radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// Fixed by volume: `r = (3V/4pi)^(1/3)`, chord `4r/3`.
    Sphere,
    /// Fixed by volume: `a = V^(1/3)`, chord `2a/3`.
    Cube,
    /// A slab of this thickness in cm. Chord `2t`, whatever its area, which is
    /// why a thin foil's shielding does not depend on the volume at all.
    Foil { thickness_cm: f64 },
    /// A cylinder of this radius in cm; the height follows from the volume.
    Cylinder { radius_cm: f64 },
    /// A cylinder long enough for its ends not to matter. Chord `2r`.
    Wire { radius_cm: f64 },
}

impl Shape {
    /// The mean chord in cm, or why the volume was needed and missing.
    ///
    /// `Foil` and `Wire` never consult the volume, so they work on a material
    /// that has none; the others say which quantity they wanted rather than
    /// failing generically.
    pub fn chord_cm(&self, volume_cm3: Option<f64>) -> Result<f64, String> {
        let volume = || -> Result<f64, String> {
            match volume_cm3 {
                Some(v) if v > 0.0 && v.is_finite() => Ok(v),
                Some(v) => Err(format!(
                    "self-shielding with this shape needs a positive volume, got {v} cm^3"
                )),
                None => Err(concat!(
                    "self-shielding with this shape needs the material's volume in cm^3, ",
                    "which sets its size. Give Material(..., volume=...), or use a shape ",
                    "that carries its own dimension (a foil's thickness or a wire's radius).",
                )
                .to_string()),
            }
        };
        match *self {
            Shape::Sphere => {
                let radius = (3.0 * volume()? / (4.0 * std::f64::consts::PI)).cbrt();
                Ok(4.0 * radius / 3.0)
            }
            Shape::Cube => Ok(2.0 * volume()?.cbrt() / 3.0),
            Shape::Foil { thickness_cm } => Ok(2.0 * thickness_cm),
            Shape::Cylinder { radius_cm } => {
                let height = volume()? / (std::f64::consts::PI * radius_cm * radius_cm);
                // 4V/S for a closed cylinder, which tends to 2r as it lengthens.
                Ok(2.0 * radius_cm * height / (radius_cm + height))
            }
            Shape::Wire { radius_cm } => Ok(2.0 * radius_cm),
        }
    }
}

/// A request to self-shield the collapse.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy)]
pub struct Shielding {
    /// Mean chord length `4V/S`, in cm. Twice the thickness for a thin slab.
    pub chord_cm: f64,
}

impl Shielding {
    pub fn new(chord_cm: f64) -> Result<Self, String> {
        if !chord_cm.is_finite() || chord_cm <= 0.0 {
            return Err(format!(
                "chord must be a positive length in cm, got {chord_cm}. \
                 It is the mean chord 4V/S: twice the thickness for a thin slab, \
                 4R/3 for a sphere. Omit it entirely to run unshielded."
            ));
        }
        Ok(Self { chord_cm })
    }

    /// Macroscopic escape cross section `1/chord`, in 1/cm.
    fn escape(&self) -> f64 {
        1.0 / self.chord_cm
    }
}

/// What the shielding did, for the run to report rather than imply.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Default, PartialEq)]
pub struct ShieldingInfo {
    pub method: Option<String>,
    pub chord_cm: Option<f64>,
    /// Nuclides whose rates were weighted by a shielded flux.
    pub shielded: Vec<String>,
    /// Nuclides skipped because the data needed was not there, with the reason.
    pub not_shielded: HashMap<String, String>,
    /// Smallest per-reaction factor applied, so a run states its own strength.
    pub strongest_factor: Option<f64>,
    /// Nuclides a dilute run did not shield that look like they needed it,
    /// with the strongest suppression each could have seen.
    ///
    /// Populated only when no chord was given, the case where a run would
    /// otherwise over-predict silently. This turns the silence into
    /// a statement without inventing the geometry that would be needed to act
    /// on it.
    pub would_shield: HashMap<String, f64>,
}

impl ShieldingInfo {
    /// Fold another spectrum's report into this one.
    ///
    /// A schedule may name more than one spectrum, and each is collapsed
    /// separately. Assigning the report of each over the last would name only
    /// the second one's nuclides and silently halve the report.
    ///
    /// Every field folds the way it is built: the two maps are keyed by nuclide
    /// and take the strongest claim, `shielded` is a set of names in first-seen
    /// order, and `strongest_factor` is a minimum. `method` and `chord_cm` are
    /// one value for the whole run, so the first non-empty one wins.
    pub fn merge(&mut self, other: ShieldingInfo) {
        self.method = self.method.take().or(other.method);
        self.chord_cm = self.chord_cm.or(other.chord_cm);
        for name in other.shielded {
            if !self.shielded.contains(&name) {
                self.shielded.push(name);
            }
        }
        for (name, reason) in other.not_shielded {
            self.not_shielded.entry(name).or_insert(reason);
        }
        for (name, bound) in other.would_shield {
            let entry = self.would_shield.entry(name).or_insert(bound);
            if bound < *entry {
                *entry = bound;
            }
        }
        if let Some(factor) = other.strongest_factor {
            self.strongest_factor =
                Some(self.strongest_factor.map_or(factor, |f: f64| f.min(factor)));
        }
    }
}

/// An indicator of how much a nuclide's own resonances could suppress a reaction.
///
/// Cheap enough to run on every dilute transmutation, because it reads only the
/// reaction already loaded: this cross section is treated as its own absorber,
/// and no total, no elastic and no geometry are touched. The weight is
/// `1 / (1 + N * sigma_x(E))`, so a cross section flat across a group returns 1
/// to rounding and only real structure moves it.
///
/// **This is an indicator, not the correction and not a strict bound.** The unit
/// background in the denominator stands in for a geometry the dilute run does
/// not have, so the number scales with how strongly a nuclide's own resonances
/// could bite without predicting what a given lump would actually see. It reads
/// low for a strong resonance absorber and 1 for a smooth one, which is what a
/// warning needs; it is not a factor to correct anything by.
///
/// On the FNS position-3 spectrum it orders the foils the way the physics does
/// -- Al silent, Fe56 0.96, Rh103 0.91, Au197 0.82, Ta181 0.58 -- and lands at
/// 0.54 for Re187, whose measured shielded factor at a 0.3 cm chord is 0.546.
/// That agreement is a coincidence of this spectrum, not a promise.
pub fn strongest_possible_suppression(
    reaction: &Reaction,
    number_density: f64,
    boundaries: &[f64],
    flux: &[f64],
) -> f64 {
    if number_density <= 0.0 {
        return 1.0;
    }
    let mut shielded = 0.0;
    let mut dilute = 0.0;
    for (g, &phi) in flux.iter().enumerate() {
        if phi <= 0.0 || g + 1 >= boundaries.len() {
            continue;
        }
        let (lo, hi) = (boundaries[g], boundaries[g + 1]);
        let terms = crate::multigroup::walk_group(reaction, lo, hi, None, Some(number_density));
        if let Some((s, d)) = terms.bound_contribution(phi) {
            shielded += s;
            dilute += d;
        }
    }
    if dilute > 0.0 {
        (shielded / dilute).min(1.0)
    } else {
        1.0
    }
}

/// The flux shape inside the lump, on its own lethargy grid.
///
/// Held as `(energy descending, phi per unit lethargy)`. Group averaging reads
/// it by interpolation, so the march grid and the data grid stay independent.
pub struct FluxShape {
    energy: Vec<f64>,
    phi: Vec<f64>,
}

impl FluxShape {
    /// The shape's own points, `(energy descending, phi)`.
    pub(crate) fn points(&self) -> (&[f64], &[f64]) {
        (&self.energy, &self.phi)
    }

    /// Flux per unit lethargy at `e`, by linear interpolation in log energy.
    pub(crate) fn at(&self, e: f64) -> f64 {
        if self.energy.is_empty() {
            return 1.0;
        }
        // `energy` descends, so the first index at or below `e` brackets it.
        let n = self.energy.len();
        if e >= self.energy[0] {
            return self.phi[0];
        }
        if e <= self.energy[n - 1] {
            return self.phi[n - 1];
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.energy[mid] >= e {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (e0, e1) = (self.energy[lo], self.energy[hi]);
        let (p0, p1) = (self.phi[lo], self.phi[hi]);
        if e0 <= e1 {
            return p0;
        }
        let t = (e0.ln() - e.ln()) / (e0.ln() - e1.ln());
        p0 + t * (p1 - p0)
    }
}

impl FluxShape {
    /// [`FluxShape::at`] for a walk up in energy, as a group's points are.
    pub(crate) fn rising(&self) -> RisingShape<'_> {
        RisingShape {
            shape: self,
            bracket: None,
        }
    }
}

/// [`FluxShape::at`] at energies that rise, the same value in the same bits.
///
/// The shape's energies strictly fall, so the pair bracketing `e` (the last
/// point at or above it and the next one) is unique, and it is the pair the
/// search in [`FluxShape::at`] settles on. It is found once and then moved,
/// rather than searched for at every point, and the logarithms of its ends,
/// which depend only on the pair, are kept with it.
pub(crate) struct RisingShape<'a> {
    shape: &'a FluxShape,
    /// The bracket's lower index and `ln` of its two energies.
    bracket: Option<(usize, f64, f64)>,
}

impl RisingShape<'_> {
    pub(crate) fn at(&mut self, e: f64) -> f64 {
        let (energy, phi) = (&self.shape.energy, &self.shape.phi);
        let n = energy.len();
        // The ends, as `FluxShape::at` answers them.
        if n == 0 || e >= energy[0] || e <= energy[n - 1] || e.is_nan() {
            return self.shape.at(e);
        }
        let mut lo = match self.bracket {
            Some((lo, _, _)) => lo,
            None => {
                // The search `FluxShape::at` makes, once.
                let (mut lo, mut hi) = (0usize, n - 1);
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if energy[mid] >= e {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            }
        };
        // The last point at or above `e`: up while this one is below it, then
        // down while the next one is not.
        while energy[lo] < e {
            lo -= 1;
        }
        while energy[lo + 1] >= e {
            lo += 1;
        }
        let (e0, e1) = (energy[lo], energy[lo + 1]);
        let (p0, p1) = (phi[lo], phi[lo + 1]);
        if e0 <= e1 {
            return p0;
        }
        let (ln0, ln1) = match self.bracket {
            Some((b, ln0, ln1)) if b == lo => (ln0, ln1),
            _ => (e0.ln(), e1.ln()),
        };
        self.bracket = Some((lo, ln0, ln1));
        let t = (ln0 - e.ln()) / (ln0 - ln1);
        p0 + t * (p1 - p0)
    }
}

#[cfg(test)]
impl FluxShape {
    /// A shape stated point by point, `energy` descending, for tests that need
    /// a known shape rather than one solved for from a material.
    pub(crate) fn from_points(energy: Vec<f64>, phi: Vec<f64>) -> Self {
        Self { energy, phi }
    }
}

/// Mixture total cross section, sampled on demand.
///
/// The flux depression is driven by everything in the material, not by the
/// nuclide whose reaction is being collapsed, so a foil of one element and the
/// same element diluted in a matrix shield differently. `sigma_0 = 0` for a
/// mono-isotopic pure element is the reason the composition term cannot ship
/// without the escape term: on its own it is the infinite medium.
pub struct MixtureTotal<'a> {
    entries: Vec<(f64, &'a Reaction)>,
}

impl<'a> MixtureTotal<'a> {
    /// Macroscopic total at `e`, in 1/cm, with densities in atoms/barn-cm.
    ///
    /// The definition [`DescendingMixture::at`] must match bit for bit, kept
    /// for the test that holds it to it; the solve walks the grid instead.
    #[cfg(test)]
    fn at(&self, e: f64) -> f64 {
        self.entries
            .iter()
            .map(|(density, reaction)| density * reaction.cross_section_at(e).unwrap_or(0.0))
            .sum()
    }
}

impl MixtureTotal<'_> {
    /// [`MixtureTotal::at`] for a walk down in energy: each entry keeps its
    /// place on its grid between calls, so a step costs a move of a point or
    /// two rather than a search of the whole grid.
    fn descending(&self) -> DescendingMixture<'_> {
        DescendingMixture {
            entries: self
                .entries
                .iter()
                .map(|(density, reaction)| (*density, Descending::new(reaction)))
                .collect(),
        }
    }
}

/// [`MixtureTotal::at`] at energies that only fall, the same sum in the same
/// order of the same values.
struct DescendingMixture<'a> {
    entries: Vec<(f64, Descending<'a>)>,
}

impl DescendingMixture<'_> {
    fn at(&mut self, e: f64) -> f64 {
        self.entries
            .iter_mut()
            .map(|(density, reaction)| *density * reaction.at(e))
            .sum()
    }
}

/// `reaction.cross_section_at(e).unwrap_or(0.0)` for energies that only fall.
///
/// The bracketing pair the search finds is the last grid point below `e` and
/// the first above it, and that pair only moves down as `e` does, so it is
/// tracked rather than searched for, and the same interpolation is applied to
/// it. Whatever the search handles that is not a strict interior point (the
/// grid's ends, an energy exactly on a grid point, where a repeated energy
/// leaves the search free to return either copy, and a NaN) is handed to the
/// search itself, so the value is the same bits either way.
struct Descending<'a> {
    reaction: &'a Reaction,
    /// The first grid index whose energy lies above the last `e` asked for.
    above: usize,
}

impl<'a> Descending<'a> {
    fn new(reaction: &'a Reaction) -> Self {
        Self {
            reaction,
            above: reaction.energy.len().saturating_sub(1),
        }
    }

    fn at(&mut self, e: f64) -> f64 {
        let energy = &self.reaction.energy;
        let n = energy.len();
        let interior =
            n >= 2 && self.reaction.cross_section.len() == n && e > energy[0] && e < energy[n - 1];
        if !interior {
            return self.reaction.cross_section_at(e).unwrap_or(0.0);
        }
        let mut above = self.above.min(n - 1);
        if energy[above] <= e {
            // Energies are meant to fall; one that did not is still answered
            // exactly, and the walk starts again from the top.
            above = n - 1;
        }
        while energy[above - 1] > e {
            above -= 1;
        }
        if energy[above - 1] == e {
            return self.reaction.cross_section_at(e).unwrap_or(0.0);
        }
        self.above = above;
        let (e0, e1) = (energy[above - 1], energy[above]);
        let (xs0, xs1) = (
            self.reaction.cross_section[above - 1],
            self.reaction.cross_section[above],
        );
        let t = (e - e0) / (e1 - e0);
        xs0 + t * (xs1 - xs0)
    }
}

/// Gather the material's total cross sections at `temperature`, the one the
/// collapse reads every nuclide at; nothing when there is none.
pub fn mixture_total<'a>(
    material: &'a Material,
    densities: &HashMap<String, f64>,
    temperature: Option<&str>,
) -> MixtureTotal<'a> {
    let Some(temperature) = temperature else {
        return MixtureTotal {
            entries: Vec::new(),
        };
    };
    // In name order, so the sum in `MixtureTotal::at` is the same bits every
    // time it is built: the covariance fold rebuilds it to recover the
    // collapse's shape, and a hash map's order differs between two maps.
    let mut names: Vec<&String> = densities.keys().collect();
    names.sort();
    let mut entries = Vec::new();
    for name in names {
        let density = densities[name];
        if density <= 0.0 {
            continue;
        }
        let Some(nuclide_data) = material.nuclide_data.get(name) else {
            continue;
        };
        let Some(reactions) = nuclide_data.reactions_for_temp(temperature) else {
            continue;
        };
        if let Some(total) = reactions.get(&MT_TOTAL) {
            entries.push((density, total.as_ref()));
        }
    }
    MixtureTotal { entries }
}

/// `alpha = ((A-1)/(A+1))^2`, the fraction of energy a neutron keeps at most.
fn alpha_of(mass_number: f64) -> f64 {
    if mass_number <= 1.0 {
        return 0.0;
    }
    let r = (mass_number - 1.0) / (mass_number + 1.0);
    r * r
}

/// Solve for the flux shape inside the lump.
///
/// `elastic` is the shielded nuclide's own MT=2, which is the in-scattering
/// source that fills its resonance dips. A mixture's other scatterers also
/// contribute, and leaving them out under-fills the dips, so this is
/// conservative in the direction of over-shielding rather than under.
pub fn flux_shape(
    mixture: &MixtureTotal<'_>,
    elastic: Option<&Reaction>,
    elastic_density: f64,
    mass_number: f64,
    shielding: &Shielding,
) -> FluxShape {
    let alpha = alpha_of(mass_number);
    let window = if alpha > 0.0 { (1.0 / alpha).ln() } else { 5.0 };
    let step = window / STEPS_PER_WINDOW as f64;
    march(
        mixture,
        elastic,
        elastic_density,
        window,
        march_grid(elastic, step),
        shielding.escape(),
    )
}

/// The march's energies, falling from [`TOP_ENERGY_EV`] to
/// [`BOTTOM_ENERGY_EV`]: a uniform lethargy grid of `step`, joined with every
/// point of `own`, the shielded nuclide's elastic, between the two.
///
/// The nuclide's points are where its cross sections change shape, so each
/// of its resonances, however narrow, is sampled at its peak and on both
/// sides. On a uniform grid alone, one narrower than a step can fall between
/// two points and leave no dip in the flux, or have one land on its peak and
/// the dip drawn two steps wide (#120). The other nuclides' points are left
/// out: their resonances shield this nuclide only where the two overlap, and
/// each adds as many points again, for every shielded nuclide at every step.
fn march_grid(own: Option<&Reaction>, step: f64) -> Vec<f64> {
    let span = (TOP_ENERGY_EV / BOTTOM_ENERGY_EV).ln();
    let base = (span / step).ceil() as usize + 1;
    let data = own
        .into_iter()
        .flat_map(|reaction| reaction.energy.iter().copied())
        .filter(|&e| e > BOTTOM_ENERGY_EV && e < TOP_ENERGY_EV);
    let mut energy: Vec<f64> = (0..base)
        .map(|i| TOP_ENERGY_EV * (-(i as f64) * step).exp())
        .chain(data)
        .collect();
    energy.sort_unstable_by(|a, b| b.total_cmp(a));
    // A repeated energy, as ENDF spells a step discontinuity, is one point of
    // the march.
    energy.dedup_by(|later, kept| *later >= *kept * (1.0 - 1.0e-12));
    energy
}

/// March the slowing-down equation down `energy`, a falling grid starting at
/// [`TOP_ENERGY_EV`], with `escape` the macroscopic escape cross section.
///
/// The in-scattering source at lethargy `u` is the collision density over the
/// window behind it, `int_{u-W}^{u} f(u') e^{-(u-u')} du'` normalised to 1
/// over the window, with `f = Sigma_s phi` linear in lethargy between points.
/// It is integrated exactly on each piece, whatever the spacing, and carried
/// from one point to the next: decayed by `e^{-h}` over the step `h`, the
/// newest piece added and the piece that left the window taken off. So a
/// point costs the same however many points the window holds, and a grid as
/// fine as the data costs no more per point than a uniform one.
///
/// The newest piece holds the point being solved for, whose weight is moved
/// to the left side, so the solve is implicit in it. Exact integration keeps
/// a flat pure scatterer at a flat flux on any grid.
fn march(
    mixture: &MixtureTotal<'_>,
    elastic: Option<&Reaction>,
    elastic_density: f64,
    window: f64,
    energy: Vec<f64>,
    escape: f64,
) -> FluxShape {
    let n = energy.len();
    let mut total = Vec::with_capacity(n);
    let mut scatter = Vec::with_capacity(n);
    // The grid falls in energy, so every lookup walks down its data rather
    // than searching it.
    let mut mixture_down = mixture.descending();
    let mut elastic_down = elastic.map(Descending::new);
    for &e in &energy {
        total.push(mixture_down.at(e) + escape);
        scatter.push(elastic_density * elastic_down.as_mut().map_or(0.0, |r| r.at(e)));
    }
    let lethargy: Vec<f64> = energy.iter().map(|e| (TOP_ENERGY_EV / e).ln()).collect();
    // Per segment ending at each point: `e^{-h}` and the weights of its ends.
    // The window's far end passes over the same segments, so they serve twice.
    let decay: Vec<f64> = lethargy.windows(2).map(|w| (w[0] - w[1]).exp()).collect();
    let weights: Vec<(f64, f64)> = lethargy
        .windows(2)
        .map(|w| piece_weights(w[1] - w[0]))
        .collect();

    // `e^{-(u-u')}` integrates to `1 - e^{-W}` over the window, which is
    // `1 - alpha` for elastic scattering: dividing by it is neutron
    // conservation.
    let norm = -1.0 / (-window).exp_m1();
    let grid = Segments {
        lethargy: &lethargy,
        weights: &weights,
        window,
        edge: (-window).exp(),
    };
    let burn = BURN_IN_WINDOWS as f64 * window;
    let mut phi = vec![1.0; n];
    // The collision density `Sigma_s phi` at each point.
    let mut density = vec![0.0; n];
    if let Some(first) = scatter.first() {
        density[0] = *first;
    }
    // The window integral at the last point solved.
    let mut carried = 0.0;
    // The segment holding the window's far end.
    let mut tail = 0usize;
    for i in 1..n {
        let (near, own) = weights[i - 1];
        let mut source = carried * decay[i - 1] + near * density[i - 1];
        let far = lethargy[i] - window;
        if far > 0.0 {
            let from = (lethargy[i - 1] - window).max(0.0);
            source -= window_piece(&grid, &density, &mut tail, from, far);
        }
        // Above the burn-in the flux is the asymptotic one the field arrives
        // with; below it the march has a full window behind every point.
        phi[i] = if lethargy[i] < burn {
            1.0
        } else {
            let denominator = total[i] - scatter[i] * own * norm;
            if denominator > 0.0 {
                (source * norm + escape) / denominator
            } else {
                phi[i - 1]
            }
        };
        density[i] = scatter[i] * phi[i];
        carried = source + own * density[i];
    }
    FluxShape { energy, phi }
}

/// The weights of the two ends of a piece of lethargy width `d` in
/// `int f(u') e^{-(c-u')} du'` over it, for `f` linear across it and `c` the
/// piece's near end: `(far end, near end)`. Both tend to `d/2`, the trapezoid,
/// as the piece narrows; a short series stands in for the closed form there,
/// where it would lose its digits to cancellation.
fn piece_weights(d: f64) -> (f64, f64) {
    if d < 1.0e-4 {
        let far = d * (0.5 - d * (1.0 / 3.0 - d / 8.0));
        let near = d * (0.5 - d * (1.0 / 6.0 - d / 24.0));
        return (far, near);
    }
    let decay = (-d).exp();
    let far = (1.0 - decay * (1.0 + d)) / d;
    (far, -(-d).exp_m1() - far)
}

/// The march grid's segments, as the window's far end crosses them.
struct Segments<'a> {
    lethargy: &'a [f64],
    /// Each whole segment's end weights, from [`piece_weights`].
    weights: &'a [(f64, f64)],
    window: f64,
    /// `e^{-window}`.
    edge: f64,
}

/// `int_{from}^{to} f(u') e^{-(c-u')} du'` for `f` linear between the grid's
/// points and `c = to + window`, walking on from the segment `tail`, which is
/// left at the segment holding `to` for the next call. Only a piece cut by
/// `from` or `to` needs weights of its own.
fn window_piece(grid: &Segments<'_>, density: &[f64], tail: &mut usize, from: f64, to: f64) -> f64 {
    let (lethargy, window) = (grid.lethargy, grid.window);
    let mut sum = 0.0;
    let mut j = *tail;
    while lethargy[j + 1] <= from {
        j += 1;
    }
    let mut x0 = from;
    loop {
        let (u0, u1) = (lethargy[j], lethargy[j + 1]);
        let x1 = to.min(u1);
        if x1 > x0 {
            let at = |x: f64| density[j] + (density[j + 1] - density[j]) * (x - u0) / (u1 - u0);
            let (far, near) = if x0 == u0 && x1 == u1 {
                grid.weights[j]
            } else {
                piece_weights(x1 - x0)
            };
            // `e^{-(c - x1)}`, which at the far end is `e^{-W}` itself.
            let reach = if x1 == to {
                grid.edge
            } else {
                (x1 - to - window).exp()
            };
            sum += reach * (far * at(x0) + near * at(x1));
        }
        if u1 >= to {
            break;
        }
        x0 = u1;
        j += 1;
    }
    *tail = j;
    sum
}

/// Group-averaged cross section under a shielded flux shape.
///
/// The dilute form is the same integral with `phi = 1`, so the ratio of the two
/// is the shielding factor, and a group with no structure returns its
/// unshielded value to rounding.
pub fn shielded_group_averaged_xs(
    reaction: &Reaction,
    shape: &FluxShape,
    e_lo: f64,
    e_hi: f64,
) -> f64 {
    if e_lo >= e_hi {
        return 0.0;
    }
    crate::multigroup::walk_group(reaction, e_lo, e_hi, Some(shape), None).shielded()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thin_lump_is_not_shielded() {
        // Escape swamps any cross section, so the flux shape goes flat and the
        // group average returns to its dilute value.
        let shielding = Shielding::new(1.0e-8).unwrap();
        assert!(shielding.escape() > 1.0e7);
    }

    #[test]
    fn a_chord_must_be_a_positive_length() {
        assert!(Shielding::new(0.0).is_err());
        assert!(Shielding::new(-1.0).is_err());
        assert!(Shielding::new(f64::NAN).is_err());
        assert!(Shielding::new(0.1).is_ok());
    }

    #[test]
    fn a_sphere_and_a_cube_are_fixed_by_their_volume() {
        // 4/3 pi r^3 = 1 cm^3 -> r = 0.6204, chord 4r/3.
        let chord = Shape::Sphere.chord_cm(Some(1.0)).unwrap();
        assert!((chord - 4.0 * 0.62035 / 3.0).abs() < 1e-4, "{chord}");
        // a = 1 cm, chord 2a/3.
        assert!((Shape::Cube.chord_cm(Some(1.0)).unwrap() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn a_sphere_hides_the_most_material_of_any_shape() {
        // Least surface for a given volume, so the longest chord. A cube of the
        // same volume must come out shorter.
        let sphere = Shape::Sphere.chord_cm(Some(8.0)).unwrap();
        let cube = Shape::Cube.chord_cm(Some(8.0)).unwrap();
        assert!(sphere > cube, "sphere {sphere} should exceed cube {cube}");
    }

    #[test]
    fn a_foil_and_a_wire_need_no_volume() {
        assert_eq!(Shape::Foil { thickness_cm: 0.01 }.chord_cm(None), Ok(0.02));
        assert_eq!(Shape::Wire { radius_cm: 0.05 }.chord_cm(None), Ok(0.1));
    }

    #[test]
    fn the_shapes_that_need_a_volume_say_so() {
        for shape in [
            Shape::Sphere,
            Shape::Cube,
            Shape::Cylinder { radius_cm: 1.0 },
        ] {
            let err = shape.chord_cm(None).unwrap_err();
            assert!(err.contains("volume"), "{err}");
        }
        assert!(Shape::Sphere.chord_cm(Some(0.0)).is_err());
    }

    #[test]
    fn a_long_cylinder_tends_to_a_wire() {
        // Same radius, volume large enough that the ends stop mattering.
        let radius = 0.05;
        let long = Shape::Cylinder { radius_cm: radius }
            .chord_cm(Some(100.0))
            .unwrap();
        let wire = Shape::Wire { radius_cm: radius }.chord_cm(None).unwrap();
        assert!((long - wire).abs() < 0.01 * wire, "{long} vs {wire}");
    }

    #[test]
    fn the_piece_weights_are_the_exact_integral() {
        // f = a + b t on [c - d, c], weighted by e^{-(c - t)}.
        for d in [1.0e-7, 3.0e-5, 1.0e-4, 2.0e-3, 0.07, 1.5] {
            let (far, near) = piece_weights(d);
            let (a, b) = (1.3, -0.4);
            // f at the far end is a + b (c - d), at the near end a + b c; c = 0.
            let got = far * (a - b * d) + near * a;
            let exact = a * -(-d).exp_m1() + b * ((-d).exp() * (1.0 + d) - 1.0);
            // The closed form loses digits to cancellation on a narrow piece,
            // which is why the weights use a series there.
            assert!(
                (got - exact).abs() <= 1e-9 * exact.abs(),
                "d = {d}: {got} vs {exact}"
            );
            assert!(near > far, "d = {d}: the near end weighs more");
        }
    }

    /// A grid with what real evaluations carry: a step discontinuity spelled
    /// as a repeated energy, a threshold, and uneven spacing.
    fn stepped(threshold_idx: usize) -> Reaction {
        Reaction {
            cross_section: vec![0.0, 2.0, 5.0, 9.0, 3.0, 3.5, 1.0, 7.0].into(),
            threshold_idx,
            energy: vec![1.0e-3, 0.5, 2.0, 2.0, 30.0, 1.0e3, 2.5e5, 1.0e7].into(),
            mt_number: MT_TOTAL,
            q_value: 0.0,
            products: vec![].into(),
            scatter_in_cm: false,
            redundant: false,
        }
    }

    /// Falling energies, the grid points themselves among them, both ends,
    /// beyond both ends, a repeat and a NaN.
    fn falling_energies() -> Vec<f64> {
        let mut out: Vec<f64> = (0..4000)
            .map(|i| 2.0e7 * (-(i as f64) * 0.0075).exp())
            .collect();
        out.extend([1.0e7, 1.0e3, 30.0, 30.0, 2.0, 2.0, 1.5, 0.5, 1.0e-3, 1.0e-4]);
        out.sort_by(|a, b| b.total_cmp(a));
        out.push(f64::NAN);
        out.push(5.0);
        out.push(1.0e6);
        out
    }

    #[test]
    fn a_descending_lookup_is_the_search_bit_for_bit() {
        for threshold in [0, 1] {
            let reaction = stepped(threshold);
            let mut down = Descending::new(&reaction);
            for e in falling_energies() {
                let expected = reaction.cross_section_at(e).unwrap_or(0.0);
                let got = down.at(e);
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "e = {e}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn a_descending_mixture_is_the_mixture_bit_for_bit() {
        let (a, b) = (stepped(0), stepped(1));
        let mixture = MixtureTotal {
            entries: vec![(0.03, &a), (1.7e-5, &b)],
        };
        let mut down = mixture.descending();
        for e in falling_energies() {
            assert_eq!(down.at(e).to_bits(), mixture.at(e).to_bits(), "e = {e}");
        }
    }

    #[test]
    fn a_rising_shape_is_the_shape_bit_for_bit() {
        let energy: Vec<f64> = (0..3000)
            .map(|i| 2.0e7 * (-(i as f64) * 0.01).exp())
            .collect();
        let phi: Vec<f64> = (0..3000)
            .map(|i| 1.0 + 0.5 * (i as f64 * 0.37).sin())
            .collect();
        let shape = FluxShape::from_points(energy.clone(), phi);
        let mut queries: Vec<f64> = energy.clone();
        queries.extend((0..5000).map(|i| 1.0e-6 * (i as f64 * 0.0065).exp()));
        queries.extend([3.0e7, 1.0e-9]);
        queries.sort_by(|a, b| a.total_cmp(b));
        // Rising, as a group's points are, then a few out of order.
        queries.extend([1.0e5, 1.0, 2.0e7, f64::NAN, 3.3e3]);
        let mut rising = shape.rising();
        for e in queries {
            assert_eq!(rising.at(e).to_bits(), shape.at(e).to_bits(), "e = {e}");
        }
    }

    fn flat(mt: i32, value: f64) -> Reaction {
        Reaction {
            cross_section: vec![value, value].into(),
            threshold_idx: 0,
            energy: vec![BOTTOM_ENERGY_EV, TOP_ENERGY_EV].into(),
            mt_number: mt,
            q_value: 0.0,
            products: vec![].into(),
            scatter_in_cm: false,
            redundant: false,
        }
    }

    #[test]
    fn a_flat_pure_scatterer_keeps_a_flat_flux_at_any_chord() {
        let (total, elastic) = (flat(MT_TOTAL, 10.0), flat(MT_ELASTIC, 10.0));
        for mass in [9.0, 56.0, 184.0] {
            for chord in [0.01, 1.0, 10.0, 100.0] {
                let mixture = MixtureTotal {
                    entries: vec![(0.06, &total)],
                };
                let shape = flux_shape(
                    &mixture,
                    Some(&elastic),
                    0.06,
                    mass,
                    &Shielding::new(chord).unwrap(),
                );
                let (_, phi) = shape.points();
                let worst = phi.iter().map(|p| (p - 1.0).abs()).fold(0.0, f64::max);
                assert!(
                    worst < 1e-9,
                    "A = {mass}, chord {chord} cm: flux off 1 by {worst}"
                );
            }
        }
    }

    #[test]
    fn a_flat_pure_scatterer_stays_flat_on_an_uneven_grid() {
        // A grid of data points crowding one stretch, as a resolved resonance
        // region's do: exact integration keeps the flux flat across it.
        let energy: Vec<f64> = (0..2000)
            .map(|i| 1.0e3 * (1.0 + 1.0e-4 * (i as f64).powi(2) / 2000.0))
            .chain([BOTTOM_ENERGY_EV, TOP_ENERGY_EV])
            .collect();
        let mut grid = energy.clone();
        grid.sort_by(f64::total_cmp);
        let total = Reaction {
            cross_section: vec![10.0; grid.len()].into(),
            energy: grid.clone().into(),
            ..flat(MT_TOTAL, 10.0)
        };
        let elastic = Reaction {
            mt_number: MT_ELASTIC,
            ..total.clone()
        };
        for mass in [2.0, 56.0, 184.0] {
            let mixture = MixtureTotal {
                entries: vec![(0.06, &total)],
            };
            let shape = flux_shape(
                &mixture,
                Some(&elastic),
                0.06,
                mass,
                &Shielding::new(1.0).unwrap(),
            );
            let (points, phi) = shape.points();
            assert!(points.len() > 2000, "the data's points are on the grid");
            let worst = phi.iter().map(|p| (p - 1.0).abs()).fold(0.0, f64::max);
            assert!(worst < 1e-9, "A = {mass}: flux off 1 by {worst}");
        }
    }

    /// One narrow capture resonance in a scatterer, as its evaluation would
    /// tabulate it: points across its peak, and none for a long way either
    /// side.
    fn resonance(mt: i32, peak: f64, width: f64, height: f64, floor: f64) -> Reaction {
        let mut energy = vec![BOTTOM_ENERGY_EV, peak * 0.5];
        energy.extend((-20..=20).map(|k| peak + width * k as f64 / 4.0));
        for far in [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0] {
            energy.extend([peak - far * width, peak + far * width]);
        }
        energy.extend([peak * 2.0, TOP_ENERGY_EV]);
        energy.sort_by(f64::total_cmp);
        let cross_section = energy
            .iter()
            .map(|e| {
                let x = 2.0 * (e - peak) / width;
                floor + height / (1.0 + x * x)
            })
            .collect::<Vec<_>>();
        Reaction {
            cross_section: cross_section.into(),
            energy: energy.into(),
            ..flat(mt, 0.0)
        }
    }

    /// The flux shape's capture-weighted average over `[lo, hi]` against the
    /// flat flux's, by the same walk the collapse makes.
    fn factor(capture: &Reaction, shape: &FluxShape, lo: f64, hi: f64) -> f64 {
        let shielded = shielded_group_averaged_xs(capture, shape, lo, hi);
        let flat = FluxShape::from_points(vec![TOP_ENERGY_EV, BOTTOM_ENERGY_EV], vec![1.0, 1.0]);
        shielded / shielded_group_averaged_xs(capture, &flat, lo, hi)
    }

    /// A resonance far narrower than a base step dips the flux, and the
    /// group factor is the one a march fine everywhere finds (#120).
    #[test]
    fn a_resonance_narrower_than_a_step_is_resolved_by_its_own_points() {
        // A light nucleus, whose window and so whose base step are wide: the
        // step at A = 56 is about 0.003 in lethargy, 90 eV at 30 keV.
        let (peak, width) = (27_400.0, 1.5);
        let capture = resonance(102, peak, width, 400.0, 0.01);
        let total = resonance(MT_TOTAL, peak, width, 1500.0, 11.0);
        let elastic = resonance(MT_ELASTIC, peak, width, 1100.0, 11.0);
        let mixture = MixtureTotal {
            entries: vec![(0.0849, &total)],
        };
        let shielding = Shielding::new(1.0).unwrap();
        let alpha = alpha_of(56.0);
        let window = (1.0 / alpha).ln();
        let solve = |steps: f64| {
            march(
                &mixture,
                Some(&elastic),
                0.0849,
                window,
                march_grid(Some(&elastic), window / steps),
                shielding.escape(),
            )
        };
        let shape = solve(STEPS_PER_WINDOW as f64);
        assert!(
            shape.at(peak) < 0.2,
            "no dip at the peak: {}",
            shape.at(peak)
        );
        let (lo, hi) = (2.0e4, 3.5e4);
        let coarse = factor(&capture, &shape, lo, hi);
        let fine = factor(&capture, &solve(1536.0), lo, hi);
        assert!(coarse < 0.5, "the resonance is shielded: {coarse}");
        assert!(
            (coarse / fine - 1.0).abs() < 0.005,
            "24 steps {coarse} against 1536 steps {fine}"
        );
        // The uniform grid alone, as the march was before. Where its points
        // fall decides the answer: one between them and the flux has no dip,
        // one near the peak and the dip is drawn as wide as two steps. Here
        // it is the second, 26% too shielded.
        let uniform = march(
            &mixture,
            Some(&elastic),
            0.0849,
            window,
            march_grid(None, window / STEPS_PER_WINDOW as f64),
            shielding.escape(),
        );
        let missed = factor(&capture, &uniform, lo, hi);
        assert!(
            (missed / fine - 1.0).abs() > 0.1,
            "a uniform grid gets it wrong: {missed} against {fine}"
        );
    }

    #[test]
    fn alpha_is_the_heavy_nucleus_limit() {
        assert!(alpha_of(197.0) > 0.97);
        assert!(alpha_of(1.0) == 0.0);
        assert!(alpha_of(12.0) < alpha_of(56.0));
    }
}
