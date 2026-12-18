//! The nominal isomeric-branching rule: the branching evaluation gives the
//! split, the transport cross-section library gives the total.
//!
//! One production formula serves every final state `s` of a parent's reaction
//! MT: `production_s = collapse of p_s(E)`, taken in the same walk, under the
//! same within-group weight and the same shielded flux shape as the transport
//! total `R_MT` (on the coupled path, scored at the same collisions). What
//! `p_s(E)` is depends on how the evaluation represents the list, which the
//! converter records per state (`BranchState::list_complete`) and nothing here
//! infers:
//!
//! * a complete MF=10 list (its ground state listed): a pointwise share,
//!   `p_s = sigma_s(E) / sum_s' sigma_s'(E) * sigma_MT(E)`;
//! * a complete MF=9 list: `p_s = y_s(E) / sum_s' y_s'(E) * sigma_MT(E)`;
//! * an MF=9 list of isomers only: `p_s = y_s(E) * sigma_MT(E)`, the LMF=9
//!   definition, the ground state taking the rest;
//! * an MF=10 list of isomers only, and every `(n,n')` MF=10 list: the partial
//!   itself, `p_s = sigma_s(E)`, an absolute production (ENDF-102 10.3.1), the
//!   ground state taking the rest of `sigma_MT` (for `(n,n')` the ground is
//!   the parent, so nothing is left to take).
//!
//! Beyond a curve's last tabulated point the fraction is held, not the value:
//! a share list's partials are held flat, which holds their ratio; an absolute
//! partial goes on as `sigma_s(E_l) / sigma_MT(E_l) * sigma_MT(E)`. Where a
//! share list's listed values are all zero under a live total (below every
//! threshold of the list, or past a list that ends in zeros) the nearest
//! defined split is held. Either is an extrapolation of the evaluation, and
//! the rate it carries is reported.
//!
//! An MF=9 list that splits its reaction evenly from the bottom of its grid,
//! where its own split above says otherwise, gives a placeholder there and not
//! a value: JEFF-4.0 has Ta181 (n,gamma) 1/2 to Ta182 and 1/2 to its 16-minute
//! isomer up to thermal, and 2.4e-5 to the isomer from 1 keV. The rule holds
//! the evaluation's own split below it (see [`even_split_end`]), records that
//! on the channel ([`Placeholder`]), and the solve warns naming the library
//! (`TransmutationResults::placeholder_summary`). The data is read as
//! published; nothing is changed in it.
//!
//! Where the rule meets a value it cannot represent (absolute partials above
//! the transport total, isomer yields summing above one, a negative partial)
//! the excess is clipped at that energy and its folded rate is reported; see
//! [`BRANCHING_RATE_TOLERANCE`] for when that, or a held fraction, stops a run.
//!
//! # MT=5
//!
//! `(n,X)`, MT=5, goes through the same rule with two lists. Its residuals,
//! the MF=6 MT=5 multiplicities the reactions subsection carries (see
//! [`yani::reactions::ANYTHING`]), are a complete MF=9-like list: shares of the
//! MT=5 total of the transport library, `y_r(E) / sum_r' y_r'(E) * sigma_5(E)`,
//! with the isomeric state of each residual its own curve, from MF=6's LIP.
//! Its light particles are a list of their own (`ListRule::particles`),
//! each `m_p(E) * sigma_5(E)`, a multiplicity rather than a share. Both are
//! folded in the walk that collapses MT=5, so a residual's share, a particle's
//! multiplicity and the total see one spectrum under one weight. A
//! multiplicity above what the target's nucleons allow is clipped and
//! reported like a negative one; ENDF/B-VIII.1's Cr50 to Cr54 have residual
//! "multiplicities" up to 1e9 where MT=5 vanishes. Because every MT=5
//! evaluation sits in the network of every irradiation, what MT=5 clips or
//! holds is refused by its share of the material's removal rather than of
//! one parent's (`refuse_clipped_or_held`), as every list's is. Where the chain does not
//! model MT=5's residuals at all, the rate is reported, and a warning above the
//! tolerance is returned by `unmodelled_mt5_warning`; the solve continues.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use yamc_nuclide::reaction::Reaction;
use yani::{BranchCurve, BranchQuantity};

/// Material-weighted removal-share threshold for branching diagnostics.
///
/// Clipped impossible production and held fractions outside a list's range
/// still refuse a solve above this threshold (`refuse_clipped_or_held`).
/// Missing MT=5 residuals only warn (`unmodelled_mt5_warning`); the solve
/// continues with the missing production reported, not fabricated.
///
/// Every parent's contribution is weighted by its material density. This
/// rate fraction is not a bound on inventory, activity or decay-heat error.
/// The separate above-evaluation guard uses the same numerical threshold
/// ([`crate::multigroup::ABOVE_EVALUATION_TOLERANCE`]) and remains a refusal.
pub const BRANCHING_RATE_TOLERANCE: f64 = 1.0e-3;

/// The reaction kind whose ground state is the parent itself.
pub(crate) const INELASTIC: &str = "(n,n')";
/// The transport MT of `(n,n')`, the total its partials are shares of.
pub(crate) const MT_INELASTIC: i32 = 4;
/// MT=5, `(n,anything)`: the transport total of the `(n,X)` kind.
pub(crate) const MT_ANYTHING: i32 = 5;
/// The chain's name for MT=5 (see [`yani::reactions::ANYTHING`]).
pub(crate) const ANYTHING: &str = yani::reactions::ANYTHING;

/// Relative tolerance on a yield for it to count as an even split: the seven
/// figures an ENDF float carries.
const EVEN_SPLIT_TOLERANCE: f64 = 1e-5;

/// The factor, either way, by which some state's share of the evaluation's
/// own split must differ from an even one for the even split below it to be
/// read as a placeholder (see [`even_split_end`]).
const EVEN_SPLIT_DEPARTURE: f64 = 2.0;

/// An MF=9 list's even split at the bottom of its grid, which the
/// evaluation's own split above contradicts: a placeholder for a split the
/// evaluation does not give (see [`even_split_end`]). The rule holds that own
/// split below it instead.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct Placeholder {
    /// The library the list is from: what its branching source's
    /// `provenance.json` names, else the source's name.
    pub library: String,
    /// The MT of the evaluation's MF=9 section that gives the list.
    pub mt: i32,
    /// The first and last energies the list splits the reaction evenly at, in
    /// eV.
    pub even_from: f64,
    pub even_to: f64,
    /// The energy of the evaluation's own split that is held below it, in eV.
    pub held_from: f64,
    /// Each listed state's share in that split, `(target, share)`, in the
    /// list's order.
    pub held: Vec<(String, f64)>,
    /// The reaction's rate over the material's neutron removal rate, each
    /// nuclide weighed by its density as [`refuse_clipped_or_held`] weighs
    /// it: how much of the material's removal the held split shares out. Zero
    /// where the run weighed no composition.
    pub material_share: f64,
}

/// Where an MF=9 list splits its reaction evenly from the bottom of its grid
/// as a stand-in for a split the evaluation does not have: the index of the
/// first point the evaluation splits otherwise, whose split is held below it.
///
/// JEFF-4.0 gives Ta181 (n,gamma) 0.5 to Ta182 and 0.5 to its 520 keV,
/// 16-minute isomer at 1e-5 and 0.0253 eV, and the isomer 2.4e-5 from 1 keV,
/// where TALYS takes over. Lin-lin between them carries the half across the
/// resonances that make most of a capture rate: an FNS tantalum foil sent 37%
/// of its captures to the isomer and came out at three times the measured
/// decay heat. TENDL-2017 gives the isomer 4.9e-5 at thermal, and TENDL holds
/// its first computed split flat below it wherever it has no thermal value,
/// which is what is done here. JEFF-4.0 does the same to W182, W184, Lu177 and
/// Tc98 (n,gamma).
///
/// From the first point each curve must be its even share, one part per
/// evaluated state summed into it of one part per state the list names; the
/// curves must share a grid and the states an MT and number two or more; and
/// the split at the first point that is not even must move some curve's share
/// by more than [`EVEN_SPLIT_DEPARTURE`] from even. A list that is even
/// throughout, or whose own split lies near even, is left as it is, and so is
/// one that is even only in yield values whose split stays even (JEFF-4.0
/// Pu239 (n,na), 1e-10 each at 1 keV, below its threshold).
fn even_split_end(curves: &[&BranchCurve]) -> Option<usize> {
    let grid = &curves.first()?.energy;
    let mut states = curves.iter().flat_map(|c| c.states.iter());
    let mt = states.next()?.mt;
    let n: usize = curves.iter().map(|c| c.states.len()).sum();
    if n < 2 || !states.all(|s| s.mt == mt) || curves.iter().any(|c| c.energy != *grid) {
        return None;
    }
    // A value over its curve's even share.
    let ratio = |c: &BranchCurve, v: f64| v * n as f64 / c.states.len() as f64;
    let even = |j: usize| {
        curves
            .iter()
            .all(|c| (ratio(c, c.values[j]) - 1.0).abs() <= EVEN_SPLIT_TOLERANCE)
    };
    let k = (0..grid.len()).find(|&j| !even(j))?;
    let sum: f64 = curves.iter().map(|c| c.values[k]).sum();
    let departs = sum > 0.0
        && curves.iter().any(|c| {
            let r = ratio(c, c.values[k] / sum);
            r <= 1.0 / EVEN_SPLIT_DEPARTURE || r >= EVEN_SPLIT_DEPARTURE
        });
    (k > 0 && departs).then_some(k)
}

/// `c` with its values below point `k` set to the value at `k`.
fn held_below(c: &BranchCurve, k: usize) -> BranchCurve {
    let mut held = c.clone();
    let value = held.values[k];
    held.values[..k].fill(value);
    held
}

/// What a list's shares are taken over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denominator {
    /// The sum of the listed values at each energy: a complete list, whose
    /// states are all of the reaction.
    ListedSum,
    /// The transport total: a list of isomers only, whose ground state is the
    /// remainder, and every `(n,n')` partial.
    TransportTotal,
}

/// One parent's list for one reaction kind, as the converter recorded it.
pub(crate) struct ListRule<'a> {
    pub(crate) parent: String,
    pub(crate) kind: String,
    /// The transport MT whose cross section is the list's total.
    pub(crate) mt: Option<i32>,
    /// MF=9 yields rather than MF=10 partial cross sections.
    pub(crate) yields: bool,
    /// The list names the product's ground state.
    pub(crate) complete: bool,
    pub(crate) denominator: Denominator,
    /// The listed curves, in the order the branching table holds them:
    /// borrowed from the table on the multigroup path, owned by the tally.
    pub(crate) curves: Vec<Cow<'a, BranchCurve>>,
    /// Whether each curve makes a product: every curve but the `(n,n')`
    /// ground self row, which leaves the parent as it was.
    pub(crate) produces: Vec<bool>,
    /// MF=9 curves passed over because the same reaction has MF=10 partials.
    pub(crate) passed_over: Vec<Cow<'a, BranchCurve>>,
    /// The union of the curves' grids, ascending and deduplicated.
    pub(crate) nodes: Vec<f64>,
    /// The lowest first energy and the lowest last energy over the curves.
    first: f64,
    last: f64,
    /// Where the listed values most exceed the evaluation's own total
    /// (`mf3_cross_section`), for a list whose values are not normalised:
    /// `(energy [eV], ratio)`. `None` when nowhere above it, or unstated.
    pub(crate) own_total_excess: Option<(f64, f64)>,
    /// Whether the curves are light particles an `(n,X)` reaction emits:
    /// multiplicities times the transport total, neither a split nor bounded
    /// by one in sum (see [`ListRule::particles`]).
    pub(crate) emits: bool,
    /// The most of each curve's product one reaction can make, infinite where
    /// nothing bounds it. For `(n,X)`, the nucleons of the target and the
    /// neutron allow at most `floor((A + 1) / A_product)` of a product, and a
    /// multiplicity above that is clipped like any other impossible value.
    pub(crate) bounds: Vec<f64>,
    /// The branching source the curves came from, or `None` for a list no
    /// branching source supplied: the `(n,X)` multiplicities, which come from
    /// the reactions subsection.
    pub(crate) source: Option<ListSource>,
    /// The even split `curves` hold the evaluation's own split over, when the
    /// list gives one (see [`even_split_end`]).
    pub(crate) placeholder: Option<Placeholder>,
}

/// Which branching source a list's curves came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ListSource {
    /// Its place in the run's order of sources.
    pub(crate) index: usize,
    /// What the run named it: a library keyword or a path.
    pub(crate) name: String,
    /// The library it holds: what its `provenance.json` names, else its name.
    pub(crate) library: String,
}

impl ListSource {
    /// The source `branch` took `parent`'s `kind` channel from, if any.
    pub(crate) fn of(branch: &yani::BranchTable, parent: &str, kind: &str) -> Option<Self> {
        let index = branch.source_index(parent, kind)?;
        let source = &branch.sources()[index];
        Some(ListSource {
            index,
            name: source.name.clone(),
            library: source
                .library
                .clone()
                .unwrap_or_else(|| source.name.clone()),
        })
    }
}

/// The most of `product` one neutron reaction on `parent` can make, by
/// nucleon count: infinite where either name does not parse.
fn nucleon_bound(parent: &str, product: &str) -> f64 {
    let mass = |name: &str| endf::data::zam(name).ok().map(|(_, a, _)| a as f64);
    match (mass(parent), mass(product)) {
        (Some(a), Some(a_p)) if a_p > 0.0 => ((a + 1.0) / a_p).floor(),
        _ => f64::INFINITY,
    }
}

/// What one energy point of a list gives.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Point {
    /// The factor a share list's values are multiplied by for their
    /// production (see [`Bound::point`]); one for an absolute list.
    pub(crate) factor: f64,
    /// The production removed because it could not be represented [barns].
    pub(crate) clipped: f64,
    /// Whether any value at this energy was held beyond its tabulated range.
    pub(crate) extrapolated: bool,
    /// Whether a share list's split here is the one held from a node, whose
    /// two factors need not meet a neighbour's.
    pub(crate) held: bool,
}

/// Well formed: a grid and values of one length, non-empty. A curve that is
/// not would panic in [`curve_interp`].
pub(crate) fn well_formed(c: &BranchCurve) -> bool {
    !c.energy.is_empty() && c.energy.len() == c.values.len()
}

impl<'a> ListRule<'a> {
    /// The list for `(parent, kind)`, or `None` when it has no usable curve.
    ///
    /// Refuses a list whose curves carry no converter facts, since what a
    /// partial means cannot be read from it, and a list whose states disagree
    /// on whether the ground state is listed, which the converter never
    /// writes.
    pub(crate) fn new(
        parent: &str,
        kind: &str,
        curves: &'a [BranchCurve],
    ) -> Result<Option<ListRule<'a>>, String> {
        let partials: Vec<&BranchCurve> = curves
            .iter()
            .filter(|c| well_formed(c) && c.quantity == BranchQuantity::CrossSection)
            .collect();
        let yields: Vec<&BranchCurve> = curves
            .iter()
            .filter(|c| well_formed(c) && c.quantity == BranchQuantity::Yield)
            .collect();
        let (chosen, passed_over, is_yield) = if partials.is_empty() {
            (yields, Vec::new(), true)
        } else {
            (partials, yields, false)
        };
        if chosen.is_empty() {
            return Ok(None);
        }
        let mut complete: Option<bool> = None;
        for c in &chosen {
            if c.states.is_empty() {
                return Err(format!(
                    "the isomeric branching for {parent} {kind} (target {}) carries no list \
                     facts, which every row the converter writes states: whether each list \
                     names its ground state. What a partial means (a share of the reaction or \
                     an absolute production) is read from those facts and is not guessed, so \
                     this file cannot be used. Re-convert the branching subsection with this \
                     version (yani.convert_branching), or fetch a republished one.",
                    c.target
                ));
            }
            for s in c.states.iter() {
                match complete {
                    None => complete = Some(s.list_complete),
                    Some(prev) if prev != s.list_complete => {
                        return Err(format!(
                            "the isomeric branching for {parent} {kind} mixes states whose \
                             list names its ground state with states whose list does not \
                             (at {}, MT={} LFS={}). The converter writes one list per MT and \
                             file, so this file was not written by it.",
                            c.target, s.mt, s.lfs
                        ));
                    }
                    _ => {}
                }
            }
        }
        let complete = complete.unwrap_or(false);
        let held = if is_yield && kind != ANYTHING {
            even_split_end(&chosen)
        } else {
            None
        };
        let placeholder = held.map(|k| {
            let sum: f64 = chosen.iter().map(|c| c.values[k]).sum();
            Placeholder {
                library: String::new(),
                mt: chosen[0].states[0].mt,
                even_from: chosen[0].energy[0],
                even_to: chosen[0].energy[k - 1],
                held_from: chosen[0].energy[k],
                held: chosen
                    .iter()
                    .map(|c| (c.target.clone(), c.values[k] / sum))
                    .collect(),
                material_share: 0.0,
            }
        });
        let inelastic = kind == INELASTIC;
        let mt = if inelastic {
            Some(MT_INELASTIC)
        } else {
            crate::reaction_type_to_mt(kind)
        };
        let denominator = if (inelastic && !is_yield) || !complete {
            Denominator::TransportTotal
        } else {
            Denominator::ListedSum
        };
        let produces: Vec<bool> = chosen
            .iter()
            .map(|c| !(inelastic && c.target == parent))
            .collect();
        // An absolute partial goes on past its last point as a share of the
        // total, which is a step where the total is zero there; one ulp up
        // is where the step lands, so the walk sees it rather than a slope
        // across the next segment.
        let absolute = !is_yield && denominator == Denominator::TransportTotal;
        let mut nodes: Vec<f64> = chosen
            .iter()
            .flat_map(|c| {
                let past = absolute.then(|| c.energy[c.energy.len() - 1].next_up());
                c.energy.iter().copied().chain(past)
            })
            .collect();
        nodes.sort_by(f64::total_cmp);
        nodes.dedup();
        let first = chosen
            .iter()
            .map(|c| c.energy[0])
            .fold(f64::INFINITY, f64::min);
        let last = chosen
            .iter()
            .map(|c| c.energy[c.energy.len() - 1])
            .fold(f64::INFINITY, f64::min);
        let bounds = chosen
            .iter()
            .map(|c| {
                if kind == ANYTHING {
                    nucleon_bound(parent, &c.target)
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let mut rule = ListRule {
            parent: parent.to_string(),
            kind: kind.to_string(),
            mt,
            yields: is_yield,
            complete,
            denominator,
            curves: chosen
                .into_iter()
                .map(|c| match held {
                    Some(k) => Cow::Owned(held_below(c, k)),
                    None => Cow::Borrowed(c),
                })
                .collect(),
            produces,
            passed_over: passed_over.into_iter().map(Cow::Borrowed).collect(),
            nodes,
            first,
            last,
            own_total_excess: None,
            emits: false,
            bounds,
            source: None,
            placeholder,
        };
        rule.own_total_excess = rule.excess_over_own_total();
        Ok(Some(rule))
    }

    /// The light particles an `(n,X)` reaction emits, from `curves`' MF=6
    /// multiplicities ([`BranchQuantity::Multiplicity`]), or `None` when it
    /// lists none.
    ///
    /// Each particle's production is `m(E) * sigma_5(E)`, folded in the same
    /// walk as the MT=5 total, which is the MF=9 rule for an isomer-only
    /// list without its bound on the sum: several particles of several kinds
    /// leave one reaction, so the multiplicities are not shares of it. A
    /// negative multiplicity, or one above [`nucleon_bound`], is impossible and
    /// is clipped and reported as any other list's would be. Beyond a curve's
    /// last point it is held flat, as a yield is, and that production is
    /// reported as held.
    pub(crate) fn particles(
        parent: &str,
        kind: &str,
        curves: &'a [BranchCurve],
    ) -> Option<ListRule<'a>> {
        let chosen: Vec<&BranchCurve> = curves
            .iter()
            .filter(|c| well_formed(c) && c.quantity == BranchQuantity::Multiplicity)
            .collect();
        if chosen.is_empty() {
            return None;
        }
        let mut nodes: Vec<f64> = chosen
            .iter()
            .flat_map(|c| c.energy.iter().copied())
            .collect();
        nodes.sort_by(f64::total_cmp);
        nodes.dedup();
        let first = chosen
            .iter()
            .map(|c| c.energy[0])
            .fold(f64::INFINITY, f64::min);
        let last = chosen
            .iter()
            .map(|c| c.energy[c.energy.len() - 1])
            .fold(f64::INFINITY, f64::min);
        Some(ListRule {
            parent: parent.to_string(),
            kind: kind.to_string(),
            mt: crate::reaction_type_to_mt(kind),
            yields: true,
            complete: false,
            denominator: Denominator::TransportTotal,
            bounds: chosen
                .iter()
                .map(|c| nucleon_bound(parent, &c.target))
                .collect(),
            produces: vec![true; chosen.len()],
            curves: chosen.into_iter().map(Cow::Borrowed).collect(),
            passed_over: Vec::new(),
            nodes,
            first,
            last,
            own_total_excess: None,
            emits: true,
            source: None,
            placeholder: None,
        })
    }

    /// Every list `curves` makes for `(parent, kind)`: the one of
    /// [`ListRule::new`], and for `(n,X)` its light particles as well, in
    /// that order, each recording `source` as where its curves came from.
    pub(crate) fn all(
        parent: &str,
        kind: &str,
        curves: &'a [BranchCurve],
        source: Option<ListSource>,
    ) -> Result<Vec<ListRule<'a>>, String> {
        let mut out: Vec<ListRule<'a>> = ListRule::new(parent, kind, curves)?.into_iter().collect();
        if kind == ANYTHING {
            out.extend(ListRule::particles(parent, kind, curves));
        }
        for rule in &mut out {
            if let (Some(p), Some(s)) = (&mut rule.placeholder, &source) {
                p.library = s.library.clone();
            }
            rule.source = source.clone();
        }
        Ok(out)
    }

    /// The key a list's diagnostics are kept under: its kind, and for the
    /// particles of an `(n,X)` reaction a key of their own, since that kind
    /// has two lists.
    pub(crate) fn label(&self) -> String {
        if self.emits {
            format!("{} particles", self.kind)
        } else {
            self.kind.clone()
        }
    }

    /// Whether the listed values are absolute productions rather than shares.
    pub(crate) fn is_absolute(&self) -> bool {
        !self.yields && self.denominator == Denominator::TransportTotal
    }

    /// Whether the chain's ground state takes the rest of the reaction.
    pub(crate) fn has_remainder(&self) -> bool {
        self.denominator == Denominator::TransportTotal
    }

    /// Where the values that are not normalised most exceed the evaluation's
    /// own total: the producing partials over `mf3_cross_section`, or the
    /// isomer yields over one. Only for lists whose values stand as they are,
    /// since a normalised list cannot exceed anything.
    fn excess_over_own_total(&self) -> Option<(f64, f64)> {
        // Multiplicities are not bounded by one in sum, so there is no own
        // total for them to exceed; each is bounded on its own (`bounds`).
        if self.denominator != Denominator::TransportTotal || self.emits {
            return None;
        }
        let mut worst: Option<(f64, f64)> = None;
        let mut consider = |e: f64, ratio: f64| {
            if ratio > 1.0 && worst.is_none_or(|(_, r)| ratio > r) {
                worst = Some((e, ratio));
            }
        };
        if self.yields {
            for &e in &self.nodes {
                let sum: f64 = self
                    .curves
                    .iter()
                    .zip(&self.produces)
                    .filter(|(_, p)| **p)
                    .map(|(c, _)| curve_interp(&c.energy, &c.values, e))
                    .sum();
                consider(e, sum);
            }
            return worst;
        }
        // The own MF=3 is stated on each curve's nodes; all states of one list
        // share the MT, so any producing curve's first state carries it.
        for (c, _) in self.curves.iter().zip(&self.produces).filter(|(_, p)| **p) {
            let Some(mf3) = c.states.first().and_then(|s| s.mf3_cross_section.as_ref()) else {
                continue;
            };
            for (k, &e) in c.energy.iter().enumerate() {
                let Some(Some(total)) = mf3.get(k).copied() else {
                    continue;
                };
                let sum: f64 = self
                    .curves
                    .iter()
                    .zip(&self.produces)
                    .filter(|(_, p)| **p)
                    .map(|(c, _)| curve_interp(&c.energy, &c.values, e))
                    .sum();
                if total > 0.0 {
                    consider(e, sum / total);
                } else if sum > 0.0 {
                    consider(e, f64::INFINITY);
                }
            }
        }
        worst
    }

    /// The same list, owning its curves, for a holder that outlives the
    /// branching table it was read from.
    pub(crate) fn into_owned(self) -> ListRule<'static> {
        let own = |v: Vec<Cow<'a, BranchCurve>>| -> Vec<Cow<'static, BranchCurve>> {
            v.into_iter().map(|c| Cow::Owned(c.into_owned())).collect()
        };
        ListRule {
            parent: self.parent,
            kind: self.kind,
            mt: self.mt,
            yields: self.yields,
            complete: self.complete,
            denominator: self.denominator,
            curves: own(self.curves),
            produces: self.produces,
            passed_over: own(self.passed_over),
            nodes: self.nodes,
            first: self.first,
            last: self.last,
            own_total_excess: self.own_total_excess,
            emits: self.emits,
            bounds: self.bounds,
            source: self.source,
            placeholder: self.placeholder,
        }
    }

    /// Each curve's share of the transport total at its last point, which an
    /// absolute partial keeps above that point: `None` for a share list, and
    /// where there is no total to share (the partial is then held flat, as a
    /// curve is); zero where the total is zero there, which ends the partial.
    pub(crate) fn tails(&self, total: Option<&Reaction>) -> Vec<Option<f64>> {
        self.curves
            .iter()
            .map(|c| {
                let total = total?;
                if !self.is_absolute() {
                    return None;
                }
                let (&e_last, &v_last) = (c.energy.last()?, c.values.last()?);
                match total.cross_section_at(e_last) {
                    Some(t) if t > 0.0 => Some(v_last / t),
                    _ => Some(0.0),
                }
            })
            .collect()
    }
}

/// A [`ListRule`] with its transport total and its [`ListRule::tails`] for it.
pub(crate) struct Bound<'r, 'a> {
    pub(crate) rule: &'r ListRule<'a>,
    pub(crate) total: Option<&'r Reaction>,
    pub(crate) tail: &'r [Option<f64>],
}

impl Bound<'_, '_> {
    /// The transport total at `e` [barns], zero where there is none.
    pub(crate) fn total_at(&self, e: f64) -> f64 {
        self.total
            .and_then(|r| r.cross_section_at(e))
            .unwrap_or(0.0)
    }

    /// The list's values at `e`, into `out` (one per curve), given the
    /// transport total `t` there.
    ///
    /// For an absolute list `out[s]` is the production itself, in barns. For a
    /// share list the production is `out[s] * factor`, split into the two
    /// factors the evaluation and the library tabulate as linear, so a walk
    /// can integrate their product exactly on each segment: for MF=10 the
    /// partial `sigma_s` and the ratio `sigma_MT / sum sigma`, for MF=9 the
    /// fraction `y_s` (over `sum y` in a complete list) and `sigma_MT`. The
    /// curve that makes no product (the `(n,n')` ground self row) reads zero.
    pub(crate) fn point(&self, e: f64, t: f64, out: &mut [f64]) -> Point {
        let rule = self.rule;
        let mut point = Point {
            factor: 1.0,
            ..Default::default()
        };
        if rule.is_absolute() {
            let mut sum = 0.0;
            for (k, c) in rule.curves.iter().enumerate() {
                if !rule.produces[k] {
                    out[k] = 0.0;
                    continue;
                }
                let e_last = c.energy[c.energy.len() - 1];
                let mut v = if e <= e_last {
                    curve_interp(&c.energy, &c.values, e)
                } else {
                    point.extrapolated = true;
                    match self.tail.get(k).copied().flatten() {
                        Some(share) => share * t,
                        None => c.values[c.values.len() - 1],
                    }
                };
                if v < 0.0 {
                    point.clipped += -v;
                    v = 0.0;
                }
                out[k] = v;
                sum += v;
            }
            // Only a known total bounds the partials: with none there is
            // nothing to be above.
            if self.total.is_some() && sum > t {
                point.clipped += sum - t;
                let scale = if sum > 0.0 { t.max(0.0) / sum } else { 0.0 };
                for v in out.iter_mut() {
                    *v *= scale;
                }
            }
            return point;
        }

        // A yield is a fraction, held at both ends of its range; a partial is
        // zero below its first point, where a share list is covered by the
        // held split below.
        // What is held only matters where there is a total to share out.
        let live = t > 0.0;
        let (mut sum, mut negative, mut over) = (0.0, 0.0, 0.0);
        for (k, c) in rule.curves.iter().enumerate() {
            let mut v = if rule.yields && e < c.energy[0] {
                // A yield starting at zero starts at its threshold, and
                // holding the zero below it says nothing the tape does not.
                point.extrapolated |= live && c.values[0] != 0.0;
                c.values[0]
            } else {
                curve_interp(&c.energy, &c.values, e)
            };
            if e > c.energy[c.energy.len() - 1] {
                point.extrapolated |= live;
            }
            let counted = rule.produces[k] || rule.denominator == Denominator::ListedSum;
            if v < 0.0 {
                if counted {
                    negative -= v;
                }
                v = 0.0;
            }
            // More of a product than the nucleons allow is as impossible as a
            // negative amount, and is taken at the bound.
            let bound = rule.bounds.get(k).copied().unwrap_or(f64::INFINITY);
            if v > bound {
                if counted {
                    over += v - bound;
                }
                v = bound;
            }
            out[k] = v;
            if counted {
                sum += v;
            }
        }
        // A negative value is impossible and is taken as zero, and a value
        // above its bound as the bound. What either would have moved is its
        // share of the total: of the listed values' sum for a normalised
        // list, of the whole for a yield standing as it is.
        let moved = negative + over;
        if moved > 0.0 {
            point.clipped += match rule.denominator {
                Denominator::ListedSum => moved / (sum + moved) * t,
                Denominator::TransportTotal => moved * t,
            };
        }
        match rule.denominator {
            Denominator::ListedSum => {
                if sum > 0.0 {
                    if rule.yields {
                        for v in out.iter_mut() {
                            *v /= sum;
                        }
                        point.factor = t;
                    } else {
                        point.factor = t / sum;
                    }
                } else {
                    // No split here: hold the nearest one. Only where there is
                    // a total to share out is that an extrapolation of the
                    // evaluation; below a common threshold it is only what
                    // the walk needs to integrate up to the next node.
                    point.extrapolated |= live;
                    point.held = true;
                    let (held, node) = self.held_split(e, out);
                    point.factor = if rule.yields {
                        t
                    } else if held <= 0.0 {
                        out.iter_mut().for_each(|v| *v = 0.0);
                        t
                    } else if live {
                        // The held fractions as partials of the sum they were
                        // held from, so the factors meet those of the node.
                        for v in out.iter_mut() {
                            *v *= held;
                        }
                        t / held
                    } else {
                        // The partials are zero here, and the ratio of the
                        // total to them is taken where they are not, which is
                        // its limit at a threshold they share with the total.
                        out.iter_mut().for_each(|v| *v = 0.0);
                        self.total_at(node) / held
                    };
                }
            }
            Denominator::TransportTotal => {
                if sum > 1.0 && !rule.emits {
                    point.clipped += (sum - 1.0) * t;
                    for v in out.iter_mut() {
                        *v /= sum;
                    }
                }
                point.factor = t;
            }
        }
        for (k, v) in out.iter_mut().enumerate() {
            if !rule.produces[k] {
                *v = 0.0;
            }
        }
        point
    }

    /// The split at the nearest node below `e` where the listed values sum to
    /// something, else the nearest above, into `out`, returning that sum and
    /// the node; all zero where no node sums to anything.
    fn held_split(&self, e: f64, out: &mut [f64]) -> (f64, f64) {
        let rule = self.rule;
        let nodes = &rule.nodes;
        let at = nodes.partition_point(|&x| x <= e);
        let sum_at = |x: f64, out: &mut [f64]| -> f64 {
            let mut sum = 0.0;
            for (k, c) in rule.curves.iter().enumerate() {
                let v = curve_interp(&c.energy, &c.values, x).max(0.0);
                out[k] = v;
                sum += v;
            }
            sum
        };
        let below = (0..at).rev();
        let above = at..nodes.len();
        for i in below.chain(above) {
            let sum = sum_at(nodes[i], out);
            if sum > 0.0 {
                for v in out.iter_mut() {
                    *v /= sum;
                }
                return (sum, nodes[i]);
            }
        }
        out.iter_mut().for_each(|v| *v = 0.0);
        (0.0, e)
    }
}

/// Linear interpolation of `(energy, values)` at `e`: zero below the first grid
/// point (threshold), flat above the last. Shared with the transmutation tally,
/// which evaluates branching curves at the collision energy.
pub(crate) fn curve_interp(energy: &[f64], values: &[f64], e: f64) -> f64 {
    if e <= energy[0] {
        // At/just below threshold the value is the first point only if e ==
        // energy[0]; below the grid the curve is zero.
        return if e < energy[0] { 0.0 } else { values[0] };
    }
    let last = energy.len() - 1;
    if e >= energy[last] {
        return values[last];
    }
    // Binary search for the bracketing interval.
    let idx = match energy.binary_search_by(|x| x.partial_cmp(&e).unwrap()) {
        Ok(i) => return values[i],
        Err(i) => i, // energy[i-1] < e < energy[i]
    };
    let (e0, e1) = (energy[idx - 1], energy[idx]);
    let (v0, v1) = (values[idx - 1], values[idx]);
    if e1 == e0 {
        return v0;
    }
    v0 + (v1 - v0) * (e - e0) / (e1 - e0)
}

/// Every list of a branching table for the parents a solve can drive, built
/// once and refused as a whole on the first list that cannot be read.
pub(crate) type Lists<'a> = HashMap<String, Vec<ListRule<'a>>>;

/// Build the lists of `branch` whose parent is in `chain`, sorted by kind so
/// every walk over them is in one order.
pub(crate) fn build_lists<'a>(
    chain: &HashMap<String, yani::ChainNuclide>,
    branch: &'a yani::BranchTable,
) -> Result<Lists<'a>, String> {
    let mut out: Lists<'a> = HashMap::new();
    for (parent, kinds) in branch.curves() {
        if !chain.contains_key(parent) {
            continue;
        }
        let mut names: Vec<&String> = kinds.keys().collect();
        names.sort();
        let mut rules = Vec::new();
        for kind in names {
            rules.extend(ListRule::all(
                parent,
                kind,
                &kinds[kind],
                ListSource::of(branch, parent, kind),
            )?);
        }
        if !rules.is_empty() {
            out.insert(parent.clone(), rules);
        }
    }
    Ok(out)
}

/// What one list produced under one spectrum. The fields are in the units
/// they were folded in; `to_rate` times any of them is a rate on the footing
/// of the reaction rates (per atom), and a share is the ratio of two.
#[derive(Clone, Debug, Default)]
pub(crate) struct ListRates {
    /// Per curve, in [`ListRule::curves`] order.
    pub(crate) production: Vec<f64>,
    /// The factor from these sums to rates.
    pub(crate) to_rate: f64,
    /// The transport total over the same walk; zero with no total.
    pub(crate) total: f64,
    pub(crate) clipped: f64,
    pub(crate) extrapolated: f64,
    /// Whether the parent had a transport cross section for the MT.
    pub(crate) has_total: bool,
}

/// One state a channel produces, as the report gives it.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct BranchingState {
    /// The chain nuclide the state was booked to.
    pub target: String,
    /// The evaluated levels summed into it (LFS), in the order they were summed.
    pub lfs: Vec<i32>,
    /// How each level was matched to `target` (see `yani::BranchState`).
    pub level_route: Vec<String>,
    /// Each level's energy less the booked state's, in eV, where both are
    /// stated.
    pub level_energy_difference: Vec<Option<f64>>,
    /// Its share of the reaction's rate under this run's spectrum.
    pub share: f64,
}

/// One reaction's isomeric branching as the rule applied it.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct BranchingChannel {
    pub parent: String,
    pub reaction: String,
    /// The MT the evaluation listed the states under.
    pub mt: Option<i32>,
    /// 9 for yields, 10 for partial cross sections.
    pub file: i32,
    /// `"share"` (the values split the transport total) or `"absolute"` (each
    /// value is a production, the ground state taking the rest).
    pub representation: String,
    /// Whether the list names the product's ground state.
    pub complete: bool,
    /// Where `complete` came from: always the converter's `list_complete`,
    /// since nothing is inferred at run time.
    pub completeness_source: String,
    /// What the shares are taken over: `"sum of the listed partials"`, `"sum
    /// of the listed yields"` or `"transport total"`.
    pub denominator: String,
    pub states: Vec<BranchingState>,
    /// The reaction's rate over the parent's neutron removal rate.
    pub removal_share: f64,
    /// Production clipped as impossible, over the parent's removal rate.
    pub clipped_share: f64,
    /// Production resting on a fraction held outside the list's tabulated
    /// range, over the parent's removal rate.
    pub extrapolated_share: f64,
    /// Where the listed values most exceed the evaluation's own total
    /// (partials over its MF=3, isomer yields over one), for a list whose
    /// values are not normalised: `(energy [eV], ratio)`.
    #[serde(with = "crate::serde_remote::non_finite_pair")]
    pub own_total_excess: Option<(f64, f64)>,
    /// The parent evaluation's MF=1 normalisation block, when it names one.
    pub normalisation: Option<String>,
    /// The branching source the split came from, as the run named it (an
    /// entry of `transmutation_branch_ratios`: a library keyword or a path).
    /// `None` for an `(n,X)` channel, whose products come from the reactions
    /// subsection rather than from a branching source.
    pub source: Option<String>,
    /// The library the reaction's total came from: the parent's transport
    /// cross sections, by the keyword they were loaded with, else the library
    /// their data names (as its keyword). `None` where the run does not say.
    pub cross_section_library: Option<String>,
    /// The even split at the bottom of an MF=9 list that the rule read as a
    /// placeholder and held the evaluation's own split over, when it did.
    pub placeholder: Option<Placeholder>,
}

/// A branching channel, or part of one, that carries no production in the
/// solve, and how much of the parent's removal it would have carried.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct DroppedChannel {
    pub parent: String,
    pub reaction: String,
    /// The state, when only one state of the channel is dropped.
    pub target: Option<String>,
    pub reason: String,
    /// Its folded rate over the parent's removal rate, where that can be
    /// folded (it cannot without the parent's transport cross sections).
    pub removal_share: Option<f64>,
}

/// MT=5's share of one parent's neutron removal rate, where the chain does
/// not model where its residuals go.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct UnmodelledRate {
    pub nuclide: String,
    /// `R_5 / R_removal`, with `R_5` counted in the removal whether or not the
    /// chain charges it.
    pub share: f64,
    /// Why: the chain carries no `(n,X)` reaction for the parent (the reaction
    /// library has no MT=5 products for it, or none at all), or it carries one
    /// whose evaluation gives light particles and no residual.
    pub reason: String,
}

/// What the isomeric-branching rule did over one step's spectrum, and what it
/// could not do.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq)]
pub struct BranchingReport {
    pub channels: Vec<BranchingChannel>,
    pub dropped: Vec<DroppedChannel>,
    /// Parents with a non-zero MT=5 rate, largest share first.
    pub unmodelled_mt5: Vec<UnmodelledRate>,
    /// The branching sources the channels' splits came from, in the run's
    /// order of sources: one entry when a single source supplied them all.
    pub sources: Vec<String>,
    /// Whether the run mixes libraries in its isomeric branching: its
    /// channels' splits come from more than one library, or a split comes
    /// from a library other than the one its reaction's total came from.
    /// A source is compared by the library its `provenance.json` names, else
    /// by its name; a total whose library the run does not know is not
    /// counted.
    pub mixed: bool,
}

impl BranchingReport {
    /// Whether the report says nothing at all.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty() && self.dropped.is_empty() && self.unmodelled_mt5.is_empty()
    }
}

/// The list a reported channel was resolved from: its parent's first list of
/// its kind that is not emitted particles.
fn list_of<'l, 'a>(lists: &'l Lists<'a>, channel: &BranchingChannel) -> Option<&'l ListRule<'a>> {
    lists
        .get(&channel.parent)?
        .iter()
        .find(|r| r.kind == channel.reaction && !r.emits)
}

/// The branching sources `channels` took their splits from, in the run's
/// order of sources.
pub(crate) fn sources_used(channels: &[BranchingChannel], lists: &Lists<'_>) -> Vec<String> {
    let mut used: Vec<&ListSource> = channels
        .iter()
        .filter_map(|c| list_of(lists, c)?.source.as_ref())
        .collect();
    used.sort_by_key(|s| s.index);
    used.dedup_by_key(|s| s.index);
    used.into_iter().map(|s| s.name.clone()).collect()
}

/// Name each channel's cross-section library and say whether the run mixes
/// libraries (see [`BranchingReport::mixed`]).
///
/// `library_of(parent)` is where the parent's transport cross sections came
/// from, `None` where the caller does not know.
pub(crate) fn mark_mixing(
    report: &mut BranchingReport,
    lists: &Lists<'_>,
    library_of: &dyn Fn(&str) -> Option<String>,
) {
    use yamc_nuclide::storage::url_cache::library_keyword;
    let mut splits: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut across = false;
    for channel in &mut report.channels {
        channel.cross_section_library =
            library_of(&channel.parent).map(|l| library_keyword(&l).to_string());
        let Some(source) = list_of(lists, channel).and_then(|r| r.source.as_ref()) else {
            continue;
        };
        let split = library_keyword(&source.library);
        splits.insert(split.to_string());
        if let Some(total) = &channel.cross_section_library {
            across |= library_keyword(total) != split;
        }
    }
    report.mixed = across || splits.len() > 1;
}

/// A parent's neutron removal rate: every reaction rate the chain drives on
/// it, `(n,n')` to its isomers included.
pub(crate) fn removal_rate(rates: &yani::ReactionRates, parent: &str) -> f64 {
    rates
        .get(parent)
        .map(|kinds| kinds.values().filter(|r| r.is_finite()).sum())
        .unwrap_or(0.0)
}

/// Why a parent's MT=5 residuals are not modelled, or `None` when they are:
/// the chain carries `(n,X)` for it, and none of its rows is the one with no
/// target that says the evaluation gives no residual.
fn unmodelled_reason(
    nuclide: Option<&yani::ChainNuclide>,
    carries_anything: bool,
) -> Option<&'static str> {
    let rows: Vec<&yani::ChainReaction> = nuclide
        .map(|n| n.reactions.iter().filter(|r| r.kind == ANYTHING).collect())
        .unwrap_or_default();
    if rows.is_empty() {
        return Some(if carries_anything {
            "the chain carries no (n,X) reaction for it: the reaction library has no MT=5 \
             for it where the cross-section library does"
        } else {
            "the chain carries no (n,X) reaction at all: its reactions library gives no \
             MT=5 products"
        });
    }
    rows.iter().any(|r| r.target.is_none()).then_some(
        "its evaluation gives MT=5's light particles but not its residuals, so the \
         parent is removed at the MT=5 rate and the residuals are not made",
    )
}

/// MT=5's share of each parent's neutron removal rate, largest first, for
/// every parent whose MT=5 residuals the chain does not model.
///
/// MT=5 is `(n,anything)`. Where the reactions subsection carries it, as
/// `(n,X)` rows read from MF=6 MT=5, its residuals and light particles are
/// folded like any other list and nothing here is listed for it. What is
/// left is listed: a parent the chain has no `(n,X)` reaction for, whose MT=5
/// removes atoms the inventory never sees (every parent, on a reactions
/// library that gives no MT=5 products), and a parent whose
/// evaluation gives the light particles and no residual (95 ENDF/B-VIII.1
/// evaluations, Fe58 and the Zr isotopes among them), whose MT=5 removes the
/// parent and makes its gas but no residual nucleus.
///
/// The key is kept rather than removed now that MT=5 is modelled, because
/// both cases are real and a run on them should say so; on a reactions
/// subsection that carries `(n,X)` it lists only those. Whether the run
/// warns is [`unmodelled_mt5_warning`]'s decision, the same whichever the
/// reason: the inventory is short by the same atoms (#126).
///
/// `mt5` is each parent's MT=5 rate on the same footing as `rates`.
pub(crate) fn measure_unmodelled_mt5(
    chain: &HashMap<String, yani::ChainNuclide>,
    rates: &yani::ReactionRates,
    mt5: &HashMap<String, f64>,
) -> Vec<UnmodelledRate> {
    let carries_anything = chain
        .values()
        .any(|n| n.reactions.iter().any(|r| r.kind == ANYTHING));
    let mut out: Vec<UnmodelledRate> = mt5
        .iter()
        .filter(|(_, r)| **r > 0.0)
        .filter_map(|(nuclide, &r5)| {
            let reason = unmodelled_reason(chain.get(nuclide), carries_anything)?;
            Some(UnmodelledRate {
                nuclide: nuclide.clone(),
                share: r5 / (removal_without_anything(rates, nuclide) + r5),
                reason: reason.to_string(),
            })
        })
        .collect();
    out.sort_by(|a, b| {
        b.share
            .total_cmp(&a.share)
            .then_with(|| a.nuclide.cmp(&b.nuclide))
    });
    out
}

/// A parent's removal rate without its `(n,X)` rate, which the share above
/// counts once whether or not the chain charges it.
fn removal_without_anything(rates: &yani::ReactionRates, parent: &str) -> f64 {
    rates
        .get(parent)
        .map(|kinds| {
            kinds
                .iter()
                .filter(|(k, r)| k.as_str() != ANYTHING && r.is_finite())
                .map(|(_, r)| r)
                .sum()
        })
        .unwrap_or(0.0)
}

/// Warn when too much of the material's neutron removal rests on
/// MT=5 residuals the chain does not model.
///
/// What is weighed is the material's own composition, `densities` (atoms per
/// barn-cm, those the rates were taken for): the removal those nuclides'
/// unmodelled MT=5 carries, `sum N_i R_5,i`, over the removal of the whole
/// composition, `sum N_i (R_removal,i + R_5,i)`, warned above
/// [`BRANCHING_RATE_TOLERANCE`]. Not each parent's share on its own, which
/// every other guard here uses, because a chain parent here can be a product
/// present at a trace: ENDF/B-VIII.1 gives no MT=5 residuals for Al26_m1, V49
/// or Ca41, whose MT=5 is half their removal under a D-T spectrum, and they
/// are in the network of every iron irradiation at densities far below
/// anything their residuals could matter for. A per-parent test would
/// warn for every such run for nuclides that are not in the material; this
/// one warns for a material whose own nuclides lose that much (ENDF/B-VIII.1
/// zirconium, whose MT=5 is 0.6% of its removal at 14 MeV), and lets natural
/// iron through, whose Fe58 loses 1.5% of its own removal but is 0.28% of
/// the atoms. Every parent's share is still reported.
///
/// With no densities (a statistical replica, or a caller that gave none) it
/// emits no warning. A reactions library that gives no MT=5 products at all
/// is weighed like any other: its MT=5 removes the same atoms the inventory
/// never sees. `library` names where a nuclide's cross sections came from,
/// for the message.
pub(crate) fn unmodelled_mt5_warning(
    unmodelled: &[UnmodelledRate],
    rates: &yani::ReactionRates,
    mt5: &HashMap<String, f64>,
    densities: &HashMap<String, f64>,
    library: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    let mut names: Vec<&String> = densities.keys().collect();
    names.sort();
    let whole: f64 = names
        .iter()
        .map(|n| {
            densities[*n]
                * (removal_without_anything(rates, n) + mt5.get(*n).copied().unwrap_or(0.0))
        })
        .sum();
    if whole <= 0.0 {
        return None;
    }
    let mut lost: Vec<(f64, &UnmodelledRate)> = unmodelled
        .iter()
        .filter_map(|u| {
            let n = densities.get(&u.nuclide).copied().unwrap_or(0.0);
            let r5 = mt5.get(&u.nuclide).copied().unwrap_or(0.0);
            (n * r5 > 0.0).then(|| (n * r5 / whole, u))
        })
        .collect();
    let total: f64 = lost.iter().map(|(share, _)| share).sum();
    if total <= BRANCHING_RATE_TOLERANCE {
        return None;
    }
    lost.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.nuclide.cmp(&b.1.nuclide))
    });
    let named: Vec<String> = lost
        .iter()
        .map(|(share, u)| {
            let from = library(&u.nuclide)
                .map(|l| format!(" ({l})"))
                .unwrap_or_default();
            format!(
                "{}{from}: {:.3}% of the material's removal, {:.2}% of its own; {}",
                u.nuclide,
                100.0 * share,
                100.0 * u.share,
                u.reason
            )
        })
        .collect();
    Some(format!(
        "yani: warning: continuing with an incomplete inventory. {:.3}% of this \
         material's neutron removal rate is MT=5 (n,anything) whose residual nuclei \
         the chain does not model, above the {:.1}% MT=5 warning threshold: {}. \
         Parent removal and listed light-particle production are retained, but missing \
         residual nuclei are not produced. This fraction does not bound the error in \
         activity or decay heat. No residual products are invented and no libraries \
         are substituted. Re-converting a source evaluation with no residual products cannot \
         recover them. Use compatible neutron cross-section and reaction data whose \
         evaluations model MT=5 residual production. Changing only the reaction data \
         changes the residual-production model rather than repairing the original \
         evaluation; retain all library provenance and inspect the branching report.",
        100.0 * total,
        100.0 * BRANCHING_RATE_TOLERANCE,
        named.join("; ")
    ))
}

/// What a share of a parent's own removal rate is of the material's whole
/// neutron removal rate, `share -> N_p share R_p / sum_i N_i R_i` over the
/// composition `densities` (atoms per barn-cm): zero for a parent the material
/// holds none of, and for a material that removes nothing.
fn material_share<'a>(
    rates: &'a yani::ReactionRates,
    densities: &'a HashMap<String, f64>,
) -> impl Fn(&str, f64) -> f64 + 'a {
    let mut names: Vec<&String> = densities.keys().collect();
    names.sort();
    let whole: f64 = names
        .iter()
        .map(|n| densities[*n] * removal_rate(rates, n))
        .sum();
    move |parent, share| {
        if whole <= 0.0 {
            return 0.0;
        }
        let n = densities.get(parent).copied().unwrap_or(0.0);
        n * share * removal_rate(rates, parent) / whole
    }
}

/// Weigh each channel whose split was held over a placeholder against the
/// material it was folded for (see [`Placeholder::material_share`]).
pub(crate) fn weigh_placeholders(
    channels: &mut [BranchingChannel],
    rates: &yani::ReactionRates,
    densities: &HashMap<String, f64>,
) {
    let weigh = material_share(rates, densities);
    for c in channels {
        let share = weigh(&c.parent, c.removal_share);
        if let Some(p) = &mut c.placeholder {
            p.material_share = share;
        }
    }
}

impl crate::results::TransmutationResults {
    /// One message naming the placeholders in the branching data whose splits
    /// this result holds in their place (see [`Placeholder`]), or `None` when
    /// there were none: per library and reaction, the even split, the split
    /// held over it, and the largest share of a material's neutron removal
    /// the reaction carried. One under [`BRANCHING_RATE_TOLERANCE`] of every
    /// material's removal is left out unless `all` is set; every one is in
    /// the branching report.
    pub fn placeholder_summary(&self, all: bool) -> Option<String> {
        let mut ids: Vec<&u32> = self.branching_report.keys().collect();
        ids.sort();
        let mut worst: BTreeMap<(&str, &str, &str), (f64, u32, &Placeholder)> = BTreeMap::new();
        for id in ids {
            let channels = self.branching_report[id].iter().flat_map(|r| &r.channels);
            for (c, p) in channels.filter_map(|c| Some((c, c.placeholder.as_ref()?))) {
                let key = (p.library.as_str(), c.parent.as_str(), c.reaction.as_str());
                let entry = worst.entry(key).or_insert((p.material_share, *id, p));
                if p.material_share > entry.0 {
                    *entry = (p.material_share, *id, p);
                }
            }
        }
        let mut lines: Vec<(f64, String)> = worst
            .into_iter()
            .filter(|(_, (share, _, _))| all || *share >= BRANCHING_RATE_TOLERANCE)
            .map(|((library, parent, reaction), (share, id, p))| {
                let states: Vec<&str> = p.held.iter().map(|(t, _)| t.as_str()).collect();
                let held: Vec<String> =
                    p.held.iter().map(|(t, s)| format!("{t} {s:.4e}")).collect();
                let line = format!(
                    "  {library} {parent} {reaction}, MF=9 MT={}: split evenly between {} from \
                     {:.4e} to {:.4e} eV, against {} at {:.4e} eV; the reaction is {:.3}% of \
                     material {id}'s neutron removal",
                    p.mt,
                    states.join(" and "),
                    p.even_from,
                    p.even_to,
                    held.join(", "),
                    p.held_from,
                    100.0 * share
                );
                (share, line)
            })
            .collect();
        if lines.is_empty() {
            return None;
        }
        lines.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let lines: Vec<String> = lines.into_iter().map(|(_, l)| l).collect();
        Some(format!(
            "the isomeric branching data gives a placeholder for {} reaction{}: an even split \
             between its states at the bottom of the grid, which the evaluation's own split \
             above contradicts. The evaluation needs fixing; until it is, the split above is \
             held below it, and each channel's \"placeholder\" in \
             results.get_branching_report says where\n{}",
            lines.len(),
            if lines.len() == 1 { "" } else { "s" },
            lines.join("\n")
        ))
    }
}

/// Refuse a run where too much of the material's neutron removal rests on
/// production a branching list clipped as impossible or held beyond the
/// evaluation's range.
///
/// Weighed by the material, as [`unmodelled_mt5_warning`] is and for the same
/// reason: each channel's clipped and held production, as the report gives it
/// (shares of its parent's removal), times the parent's density, over the
/// removal of the whole composition, refused above
/// [`BRANCHING_RATE_TOLERANCE`] for either. A parent of the network can be a
/// product the material holds at a trace, and a test of each parent's own
/// share refuses every irradiation whose network reaches one bad list: with
/// MT=5 carried, ENDF/B-VIII.1's Cr50 `(n,X)` (residual "multiplicities" in the
/// hundreds) and Ir194_m1 `(n,n')` reach every one of the 132 FNS foils, at
/// 0.2% to 1% of their own removal and nothing of the foils'. A material made
/// of such a parent is refused as before, since there the two measures agree.
/// With no densities (a statistical replica, re-drawn from a nominal already
/// guarded, or a caller that gave none) it refuses nothing.
pub(crate) fn refuse_clipped_or_held(
    channels: &[BranchingChannel],
    rates: &yani::ReactionRates,
    densities: &HashMap<String, f64>,
    library: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    let weigh = material_share(rates, densities);
    let weight = |c: &BranchingChannel, share: f64| weigh(&c.parent, share);
    let clipped: f64 = channels.iter().map(|c| weight(c, c.clipped_share)).sum();
    let held: f64 = channels
        .iter()
        .map(|c| weight(c, c.extrapolated_share))
        .sum();
    if clipped <= BRANCHING_RATE_TOLERANCE && held <= BRANCHING_RATE_TOLERANCE {
        return Ok(());
    }
    let mut named: Vec<(f64, String)> = Vec::new();
    for c in channels {
        let from = library(&c.parent)
            .map(|l| format!(" ({l})"))
            .unwrap_or_default();
        let (wc, wh) = (weight(c, c.clipped_share), weight(c, c.extrapolated_share));
        if clipped > BRANCHING_RATE_TOLERANCE && wc > 0.0 {
            let excess = match c.own_total_excess {
                Some((e, ratio)) if ratio.is_finite() => format!(
                    " (the listed values reach {ratio:.4} times the evaluation's own total, at \
                     {e:.4e} eV)"
                ),
                Some((e, _)) => format!(
                    " (the listed values are non-zero where the evaluation's own total is \
                     zero, at {e:.4e} eV)"
                ),
                None => String::new(),
            };
            named.push((
                wc,
                format!(
                    "{} {}{from}: {:.3}% of the material's removal, {:.3}% of {}'s, is \
                     production the evaluation gives above the reaction's transport total, as a \
                     negative value, or as more of a product than the target's nucleons \
                     allow{excess}",
                    c.parent,
                    c.reaction,
                    100.0 * wc,
                    100.0 * c.clipped_share,
                    c.parent
                ),
            ));
        }
        if held > BRANCHING_RATE_TOLERANCE && wh > 0.0 {
            named.push((
                wh,
                format!(
                    "{} {}{from}: {:.3}% of the material's removal, {:.3}% of {}'s, lies where \
                     the evaluation tabulates no split, and would rest on a fraction held from \
                     the edge of its range",
                    c.parent,
                    c.reaction,
                    100.0 * wh,
                    100.0 * c.extrapolated_share,
                    c.parent
                ),
            ));
        }
    }
    named.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Err(format!(
        "the branching cannot be applied to this spectrum without resting more than {:.1}% of \
         the material's neutron removal rate on values the evaluation does not give \
         ({:.3}% clipped, {:.3}% held): {}. Nothing is clipped or extrapolated silently: use an \
         evaluation that covers this spectrum consistently with the cross-section library, or \
         leave the branching overlay out for these nuclides.",
        100.0 * BRANCHING_RATE_TOLERANCE,
        100.0 * clipped,
        100.0 * held,
        named
            .iter()
            .map(|(_, s)| s.as_str())
            .collect::<Vec<_>>()
            .join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use yani::BranchState;

    #[test]
    fn curve_interp_threshold_and_flat() {
        let e = [1.0e6, 2.0e6, 3.0e6];
        let v = [0.0, 4.0, 8.0];
        assert_eq!(curve_interp(&e, &v, 5.0e5), 0.0); // below threshold
        assert_eq!(curve_interp(&e, &v, 1.0e6), 0.0); // at first point
        assert_eq!(curve_interp(&e, &v, 1.5e6), 2.0); // linear midpoint
        assert_eq!(curve_interp(&e, &v, 3.0e6), 8.0); // last point
        assert_eq!(curve_interp(&e, &v, 9.0e6), 8.0); // flat above range
    }

    fn curve(
        target: &str,
        quantity: BranchQuantity,
        e: &[f64],
        v: &[f64],
        complete: bool,
    ) -> BranchCurve {
        BranchCurve {
            target: target.to_string(),
            quantity,
            energy: e.to_vec(),
            values: v.to_vec(),
            states: std::sync::Arc::from(vec![BranchState {
                mt: 102,
                lfs: if target.contains("_m") { 1 } else { 0 },
                lmf: None,
                list_complete: complete,
                level_route: "energy".to_string(),
                level_energy: 0.0,
                level_energy_difference: None,
                match_energy: None,
                mf3_cross_section: None,
            }]),
            normalisation: None,
        }
    }

    fn point(curves: &[BranchCurve], kind: &str, e: f64, t: f64) -> (Vec<f64>, Point) {
        let rule = ListRule::new("X", kind, curves).unwrap().unwrap();
        let bound = Bound {
            rule: &rule,
            total: None,
            tail: &[],
        };
        let mut out = vec![0.0; curves.len()];
        let p = bound.point(e, t, &mut out);
        (out, p)
    }

    /// Isomer yields summing above one cannot all be made: they are scaled
    /// to one at that energy and the excess, times the total, is clipped.
    #[test]
    fn isomer_yields_above_one_are_clipped_and_measured() {
        let curves = [
            curve(
                "X_m1",
                BranchQuantity::Yield,
                &[1.0, 10.0],
                &[0.8, 0.8],
                false,
            ),
            curve(
                "X_m2",
                BranchQuantity::Yield,
                &[1.0, 10.0],
                &[0.4, 0.4],
                false,
            ),
        ];
        let (out, p) = point(&curves, "(n,gamma)", 5.0, 2.0);
        assert!((out[0] - 0.8 / 1.2).abs() < 1e-15 && (out[1] - 0.4 / 1.2).abs() < 1e-15);
        assert!((p.clipped - 0.2 * 2.0).abs() < 1e-15, "{}", p.clipped);
        assert_eq!(p.factor, 2.0);
        assert!(!p.extrapolated);
    }

    /// A yield that starts at zero starts at its threshold: holding that zero
    /// below it is not an extrapolation, where holding a non-zero first value
    /// is.
    #[test]
    fn a_yield_threshold_is_not_an_extrapolation() {
        let curves = [
            curve(
                "X",
                BranchQuantity::Yield,
                &[1.0e-5, 10.0],
                &[1.0, 1.0],
                true,
            ),
            curve(
                "X_m1",
                BranchQuantity::Yield,
                &[2.0, 10.0],
                &[0.0, 0.5],
                true,
            ),
        ];
        let (_, p) = point(&curves, "(n,gamma)", 1.0, 3.0);
        assert!(!p.extrapolated);
        let (_, p) = point(&curves, "(n,gamma)", 1.0e-6, 3.0);
        assert!(p.extrapolated);
    }

    /// A complete list's split is held from the nearest node where its
    /// values sum to something, and that is flagged where there is a total
    /// to share out, not at a threshold the total shares.
    #[test]
    fn a_complete_list_holds_its_split_where_it_gives_none() {
        let curves = [
            curve(
                "X",
                BranchQuantity::CrossSection,
                &[2.0, 4.0],
                &[1.0, 3.0],
                true,
            ),
            curve(
                "X_m1",
                BranchQuantity::CrossSection,
                &[2.0, 4.0],
                &[3.0, 1.0],
                true,
            ),
        ];
        // Below the list, under a live total: the split at 2 eV, 1:3, as
        // partials of the sum it was held from.
        let (out, p) = point(&curves, "(n,2n)", 1.0, 8.0);
        assert!(p.extrapolated);
        assert_eq!((out[0] * p.factor, out[1] * p.factor), (2.0, 6.0));
        // Below the list with no total there: nothing is held, and the factor
        // is the ratio at the node, so a walk integrates up to it cleanly.
        let (out, p) = point(&curves, "(n,2n)", 1.0, 0.0);
        assert!(!p.extrapolated);
        assert_eq!(out, vec![0.0, 0.0]);
        // Above it, the partials are held flat, which holds their ratio.
        let (out, p) = point(&curves, "(n,2n)", 9.0, 8.0);
        assert!(p.extrapolated);
        assert_eq!((out[0] * p.factor, out[1] * p.factor), (6.0, 2.0));
    }

    /// `(n,n')` partials are absolute whatever the list, and the ground self
    /// row makes nothing; a complete `(n,n')` MF=9 list is normalised over
    /// every listed state, the self row included, which then makes nothing.
    #[test]
    fn inelastic_lists_leave_the_ground_self_row_out() {
        let partials = [
            curve(
                "X",
                BranchQuantity::CrossSection,
                &[1.0, 10.0],
                &[5.0, 5.0],
                true,
            ),
            curve(
                "X_m1",
                BranchQuantity::CrossSection,
                &[1.0, 10.0],
                &[0.5, 0.5],
                true,
            ),
        ];
        let rule = ListRule::new("X", "(n,n')", &partials).unwrap().unwrap();
        assert!(rule.is_absolute());
        assert_eq!(rule.produces, vec![false, true]);
        let (out, _) = point(&partials, "(n,n')", 5.0, 1.0);
        assert_eq!(out, vec![0.0, 0.5]);

        let yields = [
            curve("X", BranchQuantity::Yield, &[1.0, 10.0], &[0.6, 0.6], true),
            curve(
                "X_m1",
                BranchQuantity::Yield,
                &[1.0, 10.0],
                &[0.2, 0.2],
                true,
            ),
        ];
        let (out, p) = point(&yields, "(n,n')", 5.0, 3.0);
        assert!((out[1] - 0.25).abs() < 1e-15 && out[0] == 0.0);
        assert_eq!(p.factor, 3.0);
    }

    /// MT=5 is reported as its share of the parent's removal, the MT=5 rate
    /// counted in that removal.
    fn parent_with(rows: Vec<(&str, Option<&str>)>) -> HashMap<String, yani::ChainNuclide> {
        let reactions = rows
            .into_iter()
            .map(|(kind, target)| yani::ChainReaction {
                kind: kind.to_string(),
                target: target.map(str::to_string),
                branching: 0.0,
                q_value: None,
                branching_uncertainty: None,
                evaluated_branching: None,
                multiplicity: None,
            })
            .collect::<Vec<_>>();
        HashMap::from([(
            "Fe58".to_string(),
            yani::ChainNuclide {
                name: "Fe58".to_string(),
                half_life: None,
                half_life_uncertainty: None,
                decay_energy: 0.0,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
                reactions: reactions.into(),
                decays: Vec::new(),
                fission_yields: None,
                sources: Default::default(),
            },
        )])
    }

    /// A parent whose `(n,X)` gives its residuals is not listed; one whose
    /// `(n,X)` says no residual is given is, with that reason, its MT=5 rate
    /// counted once in its removal.
    #[test]
    fn only_mt5_without_residuals_is_listed() {
        let rates: yani::ReactionRates = HashMap::from([(
            "Fe58".to_string(),
            HashMap::from([("(n,p)".to_string(), 3.0), (ANYTHING.to_string(), 1.0)]),
        )]);
        let mt5 = HashMap::from([("Fe58".to_string(), 1.0)]);
        let modelled = parent_with(vec![(ANYTHING, Some("Mn57")), (ANYTHING, Some("H1"))]);
        assert!(measure_unmodelled_mt5(&modelled, &rates, &mt5).is_empty());
        let missing = parent_with(vec![(ANYTHING, Some("H1")), (ANYTHING, None)]);
        let report = measure_unmodelled_mt5(&missing, &rates, &mt5);
        assert_eq!(report[0].nuclide, "Fe58");
        assert!((report[0].share - 0.25).abs() < 1e-15);
        assert!(report[0].reason.contains("not its residuals"), "{report:?}");
    }

    /// The guard weighs by the material: a parent losing a quarter of its own
    /// removal refuses a material made of it, and passes one in which it is a
    /// trace, as natural iron's Fe58 is on ENDF/B-VIII.1.
    #[test]
    fn unmodelled_mt5_warns_by_its_share_of_the_material() {
        let rates: yani::ReactionRates = HashMap::from([
            (
                "Fe58".to_string(),
                HashMap::from([("(n,p)".to_string(), 3.0)]),
            ),
            (
                "Fe56".to_string(),
                HashMap::from([("(n,p)".to_string(), 4.0)]),
            ),
        ]);
        let mt5 = HashMap::from([("Fe58".to_string(), 1.0)]);
        let chain = parent_with(vec![(ANYTHING, Some("H1")), (ANYTHING, None)]);
        let report = measure_unmodelled_mt5(&chain, &rates, &mt5);
        let library = |_: &str| Some("endf-b8.1".to_string());
        let pure = HashMap::from([("Fe58".to_string(), 1.0)]);
        let err = unmodelled_mt5_warning(&report, &rates, &mt5, &pure, &library).unwrap();
        assert!(err.contains("Fe58 (endf-b8.1): 25.000%"), "{err}");
        assert!(
            err.contains("continuing with an incomplete inventory"),
            "{err}"
        );
        assert!(err.contains("does not bound the error"), "{err}");
        assert!(err.contains("cannot recover them"), "{err}");
        assert!(
            err.contains("neutron cross-section and reaction data"),
            "{err}"
        );
        assert!(err.contains("Changing only the reaction data"), "{err}");
        let natural = HashMap::from([("Fe58".to_string(), 3.0e-4), ("Fe56".to_string(), 1.0)]);
        assert!(unmodelled_mt5_warning(&report, &rates, &mt5, &natural, &library).is_none());
        assert!(unmodelled_mt5_warning(&report, &rates, &mt5, &HashMap::new(), &library).is_none());
        // A reactions library that gives no MT=5 products anywhere loses the
        // same atoms, and warns the same way.
        let none = measure_unmodelled_mt5(&HashMap::new(), &rates, &mt5);
        assert!(none[0].reason.contains("no MT=5 products"));
        let err = unmodelled_mt5_warning(&none, &rates, &mt5, &pure, &library).unwrap();
        assert!(err.contains("Fe58 (endf-b8.1): 25.000%"), "{err}");
        assert!(unmodelled_mt5_warning(&none, &rates, &mt5, &natural, &library).is_none());
    }

    #[test]
    fn tm_and_zr_source_gaps_warn_above_tolerance() {
        let template = parent_with(vec![(ANYTHING, Some("H1")), (ANYTHING, None)])
            .remove("Fe58")
            .unwrap();
        for parent in ["Tm169", "Zr90", "Zr91", "Zr92", "Zr94", "Zr96"] {
            let mut nuclide = template.clone();
            nuclide.name = parent.to_string();
            let chain = HashMap::from([(parent.to_string(), nuclide)]);
            let rates = HashMap::from([(
                parent.to_string(),
                HashMap::from([("(n,p)".to_string(), 99.0)]),
            )]);
            let mt5 = HashMap::from([(parent.to_string(), 1.0)]);
            let densities = HashMap::from([(parent.to_string(), 1.0)]);
            let report = measure_unmodelled_mt5(&chain, &rates, &mt5);
            let error = unmodelled_mt5_warning(&report, &rates, &mt5, &densities, &|_| {
                Some("endf-b8.1".to_string())
            })
            .unwrap();
            assert!(error.contains("1.000%"), "{parent}: {error}");
            assert!(
                error.contains("above the 0.1% MT=5 warning threshold"),
                "{parent}: {error}"
            );
            assert!(error.contains("cannot recover them"), "{parent}: {error}");
            assert!(error.contains("library provenance"), "{parent}: {error}");
        }
    }

    #[test]
    fn mt5_is_reported_as_a_share_of_the_removal() {
        let rates: yani::ReactionRates = HashMap::from([(
            "Fe54".to_string(),
            HashMap::from([("(n,p)".to_string(), 1.0)]),
        )]);
        let mt5 = HashMap::from([("Fe54".to_string(), 1.5), ("Fe56".to_string(), 0.0)]);
        let report = measure_unmodelled_mt5(&HashMap::new(), &rates, &mt5);
        assert_eq!(report.len(), 1);
        assert_eq!(report[0].nuclide, "Fe54");
        assert!((report[0].share - 0.6).abs() < 1e-15);
    }

    /// JEFF-4.0's Ta181 (n,gamma) as its MF=9 list gives it: Ta182 and its
    /// 520 keV isomer at 0.5 each up to thermal, then TALYS's own split from
    /// 1 keV.
    fn ta181_jeff40() -> [BranchCurve; 2] {
        let e = [1.0e-5, 0.0253, 1000.0, 2000.0];
        [
            curve(
                "Ta182",
                BranchQuantity::Yield,
                &e,
                &[0.5, 0.5, 0.9999762, 0.9999736],
                true,
            ),
            curve(
                "Ta182_m2",
                BranchQuantity::Yield,
                &e,
                &[0.5, 0.5, 2.361595e-5, 2.578456e-5],
                true,
            ),
        ]
    }

    /// The even split under JEFF-4.0's Ta181 (n,gamma) is held at the
    /// evaluation's own split at 1 keV, so the isomer takes 2.4e-5 of the
    /// thermal and resonance captures rather than half of them, and the list
    /// says where. Lu177's own split, 0.077 to the isomer at 1 eV, is 6.5
    /// times from even.
    #[test]
    fn an_even_split_under_the_evaluations_own_is_held_at_it() {
        let curves = ta181_jeff40();
        let rule = ListRule::new("Ta181", "(n,gamma)", &curves)
            .unwrap()
            .unwrap();
        let p = rule.placeholder.as_ref().expect("a placeholder");
        assert_eq!(
            (p.even_from, p.even_to, p.held_from),
            (1.0e-5, 0.0253, 1000.0)
        );
        assert_eq!(p.held[1].0, "Ta182_m2");
        assert!((p.held[1].1 - 2.361595e-5 / (0.9999762 + 2.361595e-5)).abs() < 1e-18);
        assert_eq!(
            rule.curves[1].values,
            [2.361595e-5, 2.361595e-5, 2.361595e-5, 2.578456e-5]
        );
        assert_eq!(
            rule.curves[0].values,
            [0.9999762, 0.9999762, 0.9999762, 0.9999736]
        );
        assert_eq!(rule.curves[1].energy, curves[1].energy);
        let (out, _) = point(&curves, "(n,gamma)", 0.0253, 1.0);
        assert_eq!(out[1], 2.361595e-5 / (0.9999762 + 2.361595e-5));

        let e = [1.0e-5, 0.0253, 0.2982, 1.0];
        let lu177 = [
            curve(
                "Lu178",
                BranchQuantity::Yield,
                &e,
                &[0.5, 0.5, 0.5, 0.9233],
                true,
            ),
            curve(
                "Lu178_m1",
                BranchQuantity::Yield,
                &e,
                &[0.5, 0.5, 0.5, 0.07671],
                true,
            ),
        ];
        assert_eq!(even_split_end(&[&lu177[0], &lu177[1]]), Some(3));
    }

    /// Two of three states booked to one curve count as two parts of an even
    /// split: 2/3 and 1/3 is TENDL's three-state 1/3 each.
    #[test]
    fn a_curve_summing_two_states_is_two_parts_of_an_even_split() {
        let e = [1.0e-5, 0.0253, 1000.0];
        let mut ground = curve(
            "X1",
            BranchQuantity::Yield,
            &e,
            &[2.0 / 3.0, 2.0 / 3.0, 0.99],
            true,
        );
        let mut states = ground.states.to_vec();
        states.push(BranchState {
            lfs: 1,
            ..states[0].clone()
        });
        ground.states = std::sync::Arc::from(states);
        let isomer = curve(
            "X1_m1",
            BranchQuantity::Yield,
            &e,
            &[1.0 / 3.0, 1.0 / 3.0, 0.01],
            true,
        );
        assert_eq!(even_split_end(&[&ground, &isomer]), Some(2));
    }

    /// An even split is kept where nothing in the list contradicts it: its own
    /// split above lies near even, it is even throughout, its values leave
    /// even while its split does not (JEFF-4.0's Pu239 (n,na), 1e-10 each
    /// below threshold), it is uneven from the first point (TENDL-2017's
    /// Ta181), it has one state, its states do not share a grid or an MT, or
    /// its values are MF=10 partials.
    #[test]
    fn an_even_split_nothing_contradicts_is_kept() {
        let e = [1.0e-5, 0.0253, 1000.0];
        let pair = |a: f64, b: f64| {
            [
                curve("X1", BranchQuantity::Yield, &e, &[0.5, 0.5, a], true),
                curve("X1_m1", BranchQuantity::Yield, &e, &[0.5, 0.5, b], true),
            ]
        };
        for (a, b) in [(0.6, 0.4), (0.5, 0.5), (1e-10, 1e-10)] {
            let [g, m] = pair(a, b);
            assert_eq!(even_split_end(&[&g, &m]), None, "{a} and {b}");
        }
        let tendl = [
            curve(
                "Ta182",
                BranchQuantity::Yield,
                &e,
                &[0.6321571, 0.6321579, 0.6321552],
                true,
            ),
            curve(
                "Ta182_m1",
                BranchQuantity::Yield,
                &e,
                &[0.3677965, 0.3677959, 0.3677953],
                true,
            ),
            curve(
                "Ta182_m2",
                BranchQuantity::Yield,
                &e,
                &[4.892836e-5, 4.892826e-5, 4.892827e-5],
                true,
            ),
        ];
        assert_eq!(even_split_end(&[&tendl[0], &tendl[1], &tendl[2]]), None);

        let [ground, isomer] = ta181_jeff40();
        assert_eq!(even_split_end(&[&isomer]), None);
        let mut regridded = isomer.clone();
        regridded.energy[2] = 950.0;
        assert_eq!(even_split_end(&[&ground, &regridded]), None);
        let mut other_mt = isomer.clone();
        other_mt.states = std::sync::Arc::from(vec![BranchState {
            mt: 103,
            ..isomer.states[0].clone()
        }]);
        assert_eq!(even_split_end(&[&ground, &other_mt]), None);

        let partials: Vec<BranchCurve> = ta181_jeff40()
            .into_iter()
            .map(|c| BranchCurve {
                quantity: BranchQuantity::CrossSection,
                ..c
            })
            .collect();
        let rule = ListRule::new("Ta181", "(n,gamma)", &partials)
            .unwrap()
            .unwrap();
        assert!(rule.placeholder.is_none());
        assert_eq!(rule.curves[1].values[0], 0.5);
    }
}
