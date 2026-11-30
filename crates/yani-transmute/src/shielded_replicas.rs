//! Uncertainty replicas of a self-shielded collapse, each with its own flux
//! shape.
//!
//! A shielded collapse weights each group average by the flux shape inside
//! the lump ([`crate::self_shielding`]), solved from the mixture's total cross
//! section and each nuclide's own elastic. A perturbed cross section moves
//! that shape: a larger capture deepens its own flux dip and so takes back
//! part of its own increase, and the elastic and total uncertainty reach the
//! rates only through it. A replica that perturbs the rates at a fixed shape
//! misses both, and overstates a strongly shielded capture's spread:
//! ENDF/B-VIII.1 Th232 capture in a 0.1 mm foil under `1/E` over its resolved
//! range reads 1.64% at the nominal shape and 1.04% with the shape re-solved
//! (`th232_rows_narrow_under_shielding` in `tests/shielded_replicas.rs`).
//!
//! So on a run that asks for both self-shielding and the cross-section
//! source, every replica does what the evaluation's draw does to the lump:
//!
//! 1. each nuclide of the material loaded whole ([`WholeNuclides`]) has every
//!    partial perturbed point by point from its covariance cells, elastic
//!    (MT 2) among them, as transport applies a draw
//!    ([`crate::xs_perturbation::perturbed_reactions`]), its field widened to
//!    those partials ([`crate::covariance_fold::cell_fields_widened`]);
//! 2. its total (MT 1) and every other sum is moved by exactly what its parts
//!    moved, `σ_1' = σ_1 + Σ_r δσ_r`, never by its own covariance blocks,
//!    since it is derived from the partials;
//! 3. where the replica samples the nuclide's resonance parameters, their
//!    broadened change ([`TransportResonance`]) is added to the partials
//!    before the sums are moved, so a resonance the draw makes stronger
//!    deepens its own dip too. The change is computed on a thinned grid and
//!    interpolated, a compromise on accuracy for speed whose cost and error
//!    [`TransportResonance::thinned`] states;
//! 4. the change is carried onto the reactions the collapse holds
//!    ([`crate::xs_perturbation::moved_reactions`]), and the collapse is run
//!    again on the perturbed composition. Every nuclide's flux shape is
//!    re-solved, since one nuclide's total moves the mixture total every
//!    shape is solved against.
//!
//! Each rate then moves by its re-collapse over the same collapse of the
//! nominal data, which a zero draw leaves at exactly one.
//!
//! # What composes on top
//!
//! - **The flux draw** is applied first, on the nominal collapse's per-group
//!   terms, and the re-collapse's ratio multiplies the result, as the
//!   rate-level draw did. The two are independent; what this leaves out is
//!   the product of a flux draw and a shape change, second order in both.
//! - **Short-range (`lb = 8`) blocks** have no pointwise draw: their variance
//!   is a property of the width they are averaged over, and noise with no
//!   correlation inside an interval has none at a point. Their draw stays the
//!   rate-level one, cut at the spectrum's group boundaries and read under
//!   the nominal shape, added to the re-collapse's ratio
//!   ([`crate::covariance_sample::Sampler::perturb_with`]'s `carried`). It
//!   does not enter the total a shape is solved from.
//! - **A nuclide not loaded whole** (a product the material starts without,
//!   or one whose whole data could not be loaded) takes the shapes the
//!   perturbed mixture gives, and its own draw at the
//!   rate level on top. Its own cross sections enter the mixture total at
//!   nominal, which is listed in
//!   [`crate::uncertainty::Info::shielding_rate_level`] where it is in some
//!   collapse's mixture.
//! - **MF=40, the decay data and the fission yields** read the rates and the
//!   chain exactly as they read the rate-level draw's.
//! - **The damage energy** reads the same draw of the same widened field, at
//!   the nominal shape.
//!
//! NC-derived (LTY=0) and lumped covariance are applied as transport applies
//! them: a partial whose covariance a derivation states moves by
//! `Σ c_i δσ_i` over the derivation's range, and a lump's relative change is
//! its components'. The sigma report and first-order attribution keep reading
//! the evaluation at the nominal shape, so for a shielded nuclide they are
//! first order with the collapse held, and attribution's linearity check
//! measures the shape's response along with the nonlinearity.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use yamc_materials::Material;
use yamc_nuclide::Nuclide;
use yani::{ChainNuclide, ReactionRates};

use crate::branching_rule::Lists;
use crate::covariance_fold::{transport_field_over, CellField, TransportField, WholeNuclides};
use crate::covariance_sample::{Draw, RateShifts};
use crate::material_transmute::{collapse_and_fold_unchecked, MultigroupSpectrum};
use crate::resonance_rates::{ThinnedGrid, TransportResonance, THINNED_STEP};
use crate::self_shielding::Shielding;
use crate::xs_perturbation::{
    moved_reactions, perturbed_reactions, same_grid, unplaceable, ResonanceChange, Rows,
};

/// One nuclide a shielded replica perturbs point by point.
struct Pointwise {
    /// Its whole data, at the material's temperature.
    whole: Arc<Nuclide>,
    t_whole: usize,
    /// Its partials and how each reads the draw's cells: the cells of its
    /// widened draw field, without the matrices or projections, or no field
    /// where only its resonance parameters are drawn.
    transport: TransportField,
    /// The nuclide as the collapse holds it, its lookup tables dropped since
    /// no collapse reads them.
    held: Nuclide,
    t_held: usize,
    /// Points on the shared grid.
    n: usize,
    /// Where its resonance parameters are drawn and can be applied point by
    /// point, the label of its temperature, and the thinned grid each
    /// replica's change is computed on, made once
    /// ([`TransportResonance::thinned`], a compromise on accuracy for speed
    /// documented there).
    resonance: Option<(TransportResonance, String, ThinnedGrid)>,
}

/// One replica's perturbed nuclides, ready to stand in for the nominal ones
/// in every collapse.
pub(crate) struct Moved {
    nuclides: BTreeMap<String, Arc<Nuclide>>,
    /// Grid values the draw took below zero, floored.
    pub(crate) floored: usize,
}

/// Every shielded collapse of one material's replicas, re-solved per draw.
pub(crate) struct ShieldedReplicas<'a> {
    seed: u64,
    shielding: &'a Shielding,
    chain: &'a Arc<HashMap<String, ChainNuclide>>,
    lists: &'a Lists<'a>,
    spectra: &'a [MultigroupSpectrum],
    /// Per collapse, the composition it was shielded at, with no cached
    /// lookup, which each replica copies and perturbs.
    bases: Vec<Material>,
    /// Per collapse, its rates re-collapsed from the nominal data: what a
    /// replica's are divided by, so a zero draw is exactly the nominal.
    nominal: Vec<ReactionRates>,
    nuclides: BTreeMap<String, Pointwise>,
    rate_level: BTreeMap<String, String>,
    recollapses: AtomicUsize,
    nanos: AtomicU64,
}

impl<'a> ShieldedReplicas<'a> {
    /// Prepare `initial`'s shielded collapses, one per `composition` and
    /// `spectra`, for replicas drawn from `seed`.
    ///
    /// A nuclide of `initial`'s data loaded whole at its temperature is
    /// perturbed point by point from its draw field, `draw_field(name)`: the
    /// field the replicas' sampler draws it from, widened to its partials.
    /// Its resonance parameters are applied point by point where `sampled`
    /// names it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<'f>(
        initial: &Material,
        composition: &[&Material],
        spectra: &'a [MultigroupSpectrum],
        chain: &'a Arc<HashMap<String, ChainNuclide>>,
        lists: &'a Lists<'a>,
        shielding: &'a Shielding,
        whole: &WholeNuclides,
        draw_field: &'f dyn Fn(&str) -> Option<&'f CellField>,
        sampled: &BTreeSet<String>,
        seed: u64,
    ) -> Result<Self, String> {
        let label = crate::temperature_of(initial).unwrap_or_default();
        let mut nuclides = BTreeMap::new();
        let mut rate_level = BTreeMap::new();
        for (name, held) in &initial.nuclide_data {
            let Some(w) = whole.get(&(name.clone(), label.clone())) else {
                continue;
            };
            let field = draw_field(name);
            match pointwise(name, held, w, &label, field, sampled.contains(name)) {
                Ok(Some((p, note))) => {
                    if let Some(note) = note {
                        rate_level.insert(name.clone(), note);
                    }
                    nuclides.insert(name.clone(), p);
                }
                Ok(None) => {}
                Err(reason) => {
                    rate_level.insert(name.clone(), reason);
                }
            }
        }
        // A nuclide with a draw field in some collapse's mixture that is not
        // perturbed point by point enters every shape at nominal.
        for m in composition {
            let densities = m.get_atoms_per_barn_cm().unwrap_or_default();
            for (name, &density) in &densities {
                if density > 0.0
                    && !nuclides.contains_key(name)
                    && !rate_level.contains_key(name)
                    && draw_field(name).is_some()
                {
                    let why = if initial.nuclides.get(name).is_some_and(|n| *n > 0.0) {
                        "its whole data could not be loaded"
                    } else {
                        "not loaded whole, as the material starts without it"
                    };
                    rate_level.insert(
                        name.clone(),
                        format!(
                            "{why}, so its own cross sections enter the mixture total at \
                             nominal and its rates take the draw at the rate level"
                        ),
                    );
                }
            }
        }
        let bases: Vec<Material> = composition
            .iter()
            .map(|m| {
                let mut m = (*m).clone();
                m.invalidate_xs_cache();
                m
            })
            .collect();
        let nominal = bases
            .iter()
            .zip(spectra)
            .map(|(m, s)| {
                collapse_and_fold_unchecked(m, s, chain, lists, Some(shielding), None)
                    .map(|(collapse, ..)| collapse.0)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(ShieldedReplicas {
            seed,
            shielding,
            chain,
            lists,
            spectra,
            bases,
            nominal,
            nuclides,
            rate_level,
            recollapses: AtomicUsize::new(0),
            nanos: AtomicU64::new(0),
        })
    }

    /// The nuclides perturbed point by point.
    pub(crate) fn pointwise(&self) -> BTreeSet<String> {
        self.nuclides.keys().cloned().collect()
    }

    /// The nuclides whose draw this route carries in its rates: those
    /// perturbed point by point from a field. A nuclide drawn only through
    /// its resonance parameters has no field to carry.
    pub(crate) fn carried(&self) -> BTreeSet<String> {
        self.nuclides
            .iter()
            .filter(|(_, p)| p.transport.field.is_some())
            .map(|(n, _)| n.clone())
            .collect()
    }

    /// `shifts` without the nuclides whose resonance parameters this route
    /// applies point by point.
    pub(crate) fn remaining_shifts(&self, shifts: &RateShifts) -> RateShifts {
        shifts
            .iter()
            .filter(|(n, _)| self.nuclides.get(*n).is_none_or(|p| p.resonance.is_none()))
            .map(|(n, k)| (n.clone(), k.clone()))
            .collect()
    }

    /// Nuclides of a shielded collapse whose own cross sections are not
    /// perturbed point by point, with why.
    pub(crate) fn rate_level(&self) -> &BTreeMap<String, String> {
        &self.rate_level
    }

    /// Collapses re-solved, and the seconds spent perturbing and re-solving,
    /// summed over the threads that did it.
    pub(crate) fn effort(&self) -> (usize, f64) {
        (
            self.recollapses.load(Ordering::Relaxed),
            self.nanos.load(Ordering::Relaxed) as f64 * 1.0e-9,
        )
    }

    /// Replica `replica`'s draw applied to every nuclide perturbed point by
    /// point.
    pub(crate) fn perturb(&self, draw: &Draw, replica: u64) -> Result<Moved, String> {
        self.timed(|| {
            let mut out = Moved {
                nuclides: BTreeMap::new(),
                floored: 0,
            };
            let none = unfielded();
            for (name, p) in &self.nuclides {
                // A field the draw has no cells for moves nothing.
                let (transport, relative, absolute) =
                    match draw.relative(name).zip(draw.absolute(name)) {
                        Some((r, a)) if p.transport.field.is_some() => (&p.transport, r, a),
                        _ => (&none, &[][..], &[][..]),
                    };
                if transport.field.is_none() && p.resonance.is_none() {
                    continue;
                }
                // Computed on the thinned grid and interpolated onto the
                // whole one: a compromise on accuracy for speed, see
                // `TransportResonance::thinned`.
                let change = match &p.resonance {
                    Some((r, label, thinned)) => Some(ResonanceChange {
                        temperature: label.clone(),
                        by_mt: r.changes_on(self.seed, replica, thinned)?,
                    }),
                    None => None,
                };
                let Some((after, floored)) = perturbed_reactions(
                    &p.whole,
                    p.t_whole,
                    transport,
                    relative,
                    absolute,
                    change.as_ref(),
                    Rows::CrossSections,
                )?
                else {
                    continue;
                };
                out.floored += floored;
                let Some((moved, floored)) = moved_reactions(
                    name,
                    &p.held.reactions[p.t_held],
                    &p.whole.reactions[p.t_whole],
                    &after,
                    p.n,
                )?
                else {
                    continue;
                };
                out.floored += floored;
                let mut held = p.held.clone();
                held.reactions[p.t_held] = moved;
                out.nuclides.insert(name.clone(), Arc::new(held));
            }
            Ok(out)
        })
    }

    /// `rates`, the flux draw's of collapse `idx`, moved by what `moved` does
    /// to that collapse: each rate times its re-collapse over the nominal
    /// re-collapse, every nuclide's shape re-solved.
    pub(crate) fn apply(
        &self,
        idx: usize,
        moved: &Moved,
        rates: &ReactionRates,
    ) -> Result<ReactionRates, String> {
        let exact = self.timed(|| {
            let mut m = self.bases[idx].clone();
            for (name, nuclide) in &moved.nuclides {
                if let Some(slot) = m.nuclide_data.get_mut(name) {
                    *slot = Arc::clone(nuclide);
                }
            }
            collapse_and_fold_unchecked(
                &m,
                &self.spectra[idx],
                self.chain,
                self.lists,
                Some(self.shielding),
                None,
            )
            .map(|(collapse, ..)| collapse.0)
        })?;
        self.recollapses.fetch_add(1, Ordering::Relaxed);
        Ok(ratio_applied(rates, &self.nominal[idx], &exact))
    }

    fn timed<T>(&self, f: impl FnOnce() -> T) -> T {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let started = std::time::Instant::now();
            let out = f();
            let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.nanos.fetch_add(nanos, Ordering::Relaxed);
            out
        }
        #[cfg(target_arch = "wasm32")]
        {
            f()
        }
    }
}

/// `rates` with each rate multiplied by its `exact` over its `nominal`: the
/// re-collapse's relative change carried onto rates the flux draw has moved.
/// A rate with no nominal to divide by takes the re-collapse's value.
fn ratio_applied(
    rates: &ReactionRates,
    nominal: &ReactionRates,
    exact: &ReactionRates,
) -> ReactionRates {
    let mut out = rates.clone();
    for (name, kinds) in exact {
        let entry = out.entry(name.clone()).or_default();
        for (kind, &x) in kinds {
            let base = nominal
                .get(name)
                .and_then(|k| k.get(kind))
                .copied()
                .unwrap_or(0.0);
            match entry.get_mut(kind) {
                Some(rate) if base != 0.0 => *rate *= x / base,
                Some(rate) => *rate = x,
                None if x != 0.0 => {
                    entry.insert(kind.clone(), x);
                }
                None => {}
            }
        }
    }
    out.retain(|_, kinds| !kinds.is_empty());
    out
}

/// `name`'s point-by-point perturbation, with a note on what of it stays at
/// the rate level, or `None` where nothing of it is drawn, or why it cannot
/// be perturbed point by point.
fn pointwise(
    name: &str,
    held: &Nuclide,
    whole: &Arc<Nuclide>,
    label: &str,
    field: Option<&CellField>,
    resonance_sampled: bool,
) -> Result<Option<(Pointwise, Option<String>)>, String> {
    let (Some(t_held), Some(t_whole)) = (held.get_temp_idx(label), whole.get_temp_idx(label))
    else {
        return Err(format!(
            "its whole data holds no reactions at {label} K, so its cross sections enter \
             the mixture total at nominal and its rates take the draw at the rate level"
        ));
    };
    let grid = same_grid(held, whole, label)?;
    let n = grid.len();
    // The covariance the run holds for the nuclide, as its draw field read
    // it, against the whole load's partials.
    let blocks = held.covariance.as_ref().or(whole.covariance.as_ref());
    let read = |blocks: &[yamc_nuclide::covariance::CovarianceBlock]| {
        transport_field_over(name, whole, blocks, label, &[], resonance_sampled)
    };
    let transport = match (field, blocks) {
        (Some(f), Some(blocks)) => match read(blocks) {
            Some(t) => TransportField {
                reads: t.reads,
                derived: t.derived,
                field: Some(CellField {
                    relative_cells: f.relative_cells.clone(),
                    relative: Vec::new(),
                    absolute_cells: f.absolute_cells.clone(),
                    absolute: Vec::new(),
                    short: Vec::new(),
                    projections: Vec::new(),
                    damage: Vec::new(),
                }),
            },
            None => unfielded(),
        },
        _ => unfielded(),
    };
    let mut note = None;
    let resonance = match held.resonance_parameters.as_ref() {
        Some(data) if resonance_sampled => {
            let prepared =
                TransportResonance::new(name, data, label).and_then(|r| {
                    match unplaceable(whole, label, &r.reactions()) {
                        Some(reason) => Err(reason),
                        None => Ok(r),
                    }
                });
            match prepared {
                Ok(r) => {
                    let thinned = r.thinned(grid.as_slice(), THINNED_STEP);
                    Some((r, label.to_string(), thinned))
                }
                Err(reason) => {
                    note = Some(format!(
                        "its resonance parameters cannot be applied point by point ({reason}), \
                         so they move its rates at the rate level and its flux shape stays at \
                         their nominal values"
                    ));
                    None
                }
            }
        }
        _ => None,
    };
    if transport.field.is_none() && resonance.is_none() {
        return Ok(None);
    }
    let mut held = held.clone();
    held.fast_xs = Vec::new();
    held.urr_data = Vec::new();
    Ok(Some((
        Pointwise {
            whole: Arc::clone(whole),
            t_whole,
            transport,
            held,
            t_held,
            n,
            resonance,
        },
        note,
    )))
}

/// A field-less [`TransportField`]: nothing of the nuclide's MF=33 is drawn.
fn unfielded() -> TransportField {
    TransportField {
        reads: BTreeMap::new(),
        derived: BTreeMap::new(),
        field: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rates(entries: &[(&str, &str, f64)]) -> ReactionRates {
        let mut out: ReactionRates = HashMap::new();
        for (n, k, v) in entries {
            out.entry(n.to_string())
                .or_default()
                .insert(k.to_string(), *v);
        }
        out
    }

    /// A rate moves by its re-collapse's ratio, whatever the flux draw made
    /// of it, and an unmoved re-collapse leaves it bit for bit.
    #[test]
    fn a_rate_moves_by_its_recollapse_over_the_nominal() {
        let nominal = rates(&[("Au197", "(n,gamma)", 2.0), ("Au198", "(n,gamma)", 4.0)]);
        let exact = rates(&[("Au197", "(n,gamma)", 1.5), ("Au198", "(n,gamma)", 4.0)]);
        let flux = rates(&[("Au197", "(n,gamma)", 2.2), ("Au198", "(n,gamma)", 3.0)]);
        let out = ratio_applied(&flux, &nominal, &exact);
        assert_eq!(out["Au197"]["(n,gamma)"], 2.2 * (1.5 / 2.0));
        assert_eq!(out["Au198"]["(n,gamma)"], 3.0);
    }

    /// A rate the nominal collapse gave as zero, or not at all, takes the
    /// re-collapse's value.
    #[test]
    fn a_rate_from_nothing_takes_the_recollapse() {
        let nominal = rates(&[("X", "a", 0.0)]);
        let exact = rates(&[("X", "a", 0.5), ("X", "b", 0.25)]);
        let flux = rates(&[("X", "a", 0.0)]);
        let out = ratio_applied(&flux, &nominal, &exact);
        assert_eq!(out["X"]["a"], 0.5);
        assert_eq!(out["X"]["b"], 0.25);
    }
}
