//! Variance-reduction technique configuration.
//!
//! [`crate::model::Model::variance_reduction`] holds a list of technique
//! settings; an empty list (the default) is fully analog transport.
//! Techniques compose rather than compete: each hooks a different part of
//! transport (survival biasing at collisions, weight windows at
//! crossings, source biasing at birth), so the list may mix them. Order
//! carries no meaning. Multiplicity is validated per technique at run
//! start: at most one [`SurvivalBiasing`] entry; future weight windows
//! may legitimately have several entries (per particle type / energy
//! range).

use crate::options::TrackingMode;
use yamc_particle::ParticleType;
use yamc_tallies::RegularRectangularMesh;

thread_local! {
    /// Whether [`WeightWindowBounds`]' bounds and lobes serialize as the
    /// digest of their raw bytes (see `digesting_arrays`).
    static DIGEST_ARRAYS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the bounds and direction lobes of every
/// [`WeightWindowBounds`] it serializes written as the SHA-256 hex digest of
/// their raw bytes rather than as numbers: what a fingerprint needs, at the
/// cost of one pass over the bytes. A million-voxel mesh's bounds written as
/// numbers (or built into a `serde_json::Value`, one per bound) cost a
/// fingerprint on the order of a second and hundreds of MB, on every run.
pub(crate) fn digesting_arrays<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIGEST_ARRAYS.with(|d| d.set(self.0));
        }
    }
    let _restore = Restore(DIGEST_ARRAYS.with(|d| d.replace(true)));
    f()
}

/// Serializes a model's sources, a recorded one as the digest of its
/// particles inside `digesting_arrays`.
pub(crate) fn serialize_sources<S: serde::Serializer>(
    sources: &[yamc_source::source::ParticleSource],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let digesting = DIGEST_ARRAYS.with(std::cell::Cell::get);
    let mut seq = serializer.serialize_seq(Some(sources.len()))?;
    for source in sources {
        match source.recorded() {
            Some(r) if digesting => seq.serialize_element(&serde_json::json!({
                "recorded": digest_f64s(crate::surface_source::flatten(r)),
                "source_particles": r.source_particles(),
                "replays": r.replays(),
            }))?,
            _ => seq.serialize_element(source)?,
        }
    }
    seq.end()
}

/// Skip observation-only data before building the fingerprint's JSON tree.
pub(crate) fn skip_in_fingerprint<T>(_: &T) -> bool {
    DIGEST_ARRAYS.with(std::cell::Cell::get)
}

/// Lowercase hex of `bytes`.
pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes
        .iter()
        .fold(String::with_capacity(2 * bytes.len()), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// The SHA-256 hex digest of `values` as little-endian bytes.
pub(crate) fn digest_f64s(values: impl IntoIterator<Item = f64>) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 8192];
    let mut n = 0;
    for x in values {
        buffer[n..n + 8].copy_from_slice(&x.to_le_bytes());
        n += 8;
        if n == buffer.len() {
            hash.update(buffer);
            n = 0;
        }
    }
    hash.update(&buffer[..n]);
    hex(&hash.finalize())
}

/// Serializes bounds as numbers, or as their digest inside
/// `digesting_arrays`.
fn f64s_or_digest<S: serde::Serializer>(values: &[f64], s: S) -> Result<S::Ok, S::Error> {
    if DIGEST_ARRAYS.with(std::cell::Cell::get) {
        s.serialize_str(&digest_f64s(values.iter().copied()))
    } else {
        serde::Serialize::serialize(values, s)
    }
}

/// Serializes direction lobes as they are, or as their digest inside
/// `digesting_arrays`: per bin a 0 without a lobe, else a 1 and the lobe's
/// mean, concentration, scale and share, after the number of bins.
fn lobes_or_digest<S: serde::Serializer>(
    lobes: &Option<Vec<Option<DirectionLobe>>>,
    s: S,
) -> Result<S::Ok, S::Error> {
    match lobes {
        Some(lobes) if DIGEST_ARRAYS.with(std::cell::Cell::get) => {
            let values = std::iter::once(lobes.len() as f64).chain(lobes.iter().flat_map(|l| {
                let (tag, [x, y, z], k, scale, share) = match l {
                    Some(l) => (1.0, l.mean, l.concentration, l.scale, l.share),
                    None => (0.0, [0.0; 3], 0.0, 0.0, 0.0),
                };
                [tag, x, y, z, k, scale, share]
            }));
            s.serialize_str(&digest_f64s(values))
        }
        _ => serde::Serialize::serialize(lobes, s),
    }
}

/// Survival biasing (implicit capture) with weight-cutoff Russian
/// roulette.
///
/// Absorption is never sampled as a terminal event; every collision
/// multiplies the particle weight by the scattering probability
/// `sigma_s / sigma_t` and the particle always scatters. A particle whose
/// weight drops below `weight_cutoff` survives roulette with probability
/// `weight / weight_survive` (continuing at `weight_survive`) or is
/// killed, conserving weight in expectation. Defaults match the standard
/// `survival_biasing` setting (cutoff `weight` 0.25, `weight_avg` 1.0).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurvivalBiasing {
    /// Russian-roulette trigger weight: a particle below it plays
    /// roulette. Default: 0.25.
    #[serde(default = "default_weight_cutoff")]
    pub weight_cutoff: f64,
    /// Weight assigned to roulette survivors. Default: 1.0.
    #[serde(default = "default_weight_survive")]
    pub weight_survive: f64,
}

impl Default for SurvivalBiasing {
    fn default() -> Self {
        Self {
            weight_cutoff: default_weight_cutoff(),
            weight_survive: default_weight_survive(),
        }
    }
}

/// Serde defaults (plain `#[serde(default)]` would give 0.0, an invalid
/// configuration).
fn default_weight_cutoff() -> f64 {
    0.25
}

fn default_weight_survive() -> f64 {
    1.0
}

impl SurvivalBiasing {
    /// Validate the weight parameters. `weight_survive` below
    /// `weight_cutoff` would hand every roulette survivor a weight that
    /// immediately re-triggers roulette, so it is rejected up front.
    pub fn validate(&self) -> Result<(), String> {
        if self.weight_cutoff <= 0.0 {
            return Err(format!(
                "SurvivalBiasing requires weight_cutoff > 0 (got {})",
                self.weight_cutoff
            ));
        }
        if self.weight_survive < self.weight_cutoff {
            return Err(format!(
                "SurvivalBiasing requires weight_survive >= weight_cutoff (got weight_survive {} < weight_cutoff {})",
                self.weight_survive, self.weight_cutoff
            ));
        }
        Ok(())
    }
}

/// Default roulette survivor factor (survivor weight = factor * lower).
fn default_survival_factor() -> f64 {
    3.0
}

/// Default maximum copies produced in one split event.
fn default_max_split() -> u32 {
    10
}

/// Default absolute weight floor, below which a particle plays roulette.
fn default_weight_floor() -> f64 {
    1e-38
}

/// Default upper/lower window ratio.
fn default_ratio() -> f64 {
    5.0
}

/// DeGVR auto-N slope (mean free paths): above the floor [`DEGVR_N_MIN`],
/// `N = tau / DEGVR_TAU_TARGET` (continuous), so the reduced-density fiducial
/// pass is at most this many mean free paths thick at the source energy.
///
/// `N` trades generation cost against window quality. The histories the
/// fiducial pass needs grow as about `exp(1.2 * span)`, `span` being the
/// e-folds its flux falls across the mesh at density / `N`, so a smaller `N`
/// costs steeply more generation. A larger `N` multiplies the two passes'
/// errors by `N - 2` and `N - 1` in the extrapolated window and makes it
/// shallower at depth; production slows, and in thick concrete it stopped
/// reaching the deep region from about `N = tau / 3`.
pub(crate) const DEGVR_TAU_TARGET: f64 = 7.0;
/// Floor of the auto `N`.
///
/// `examples/python/degvr_density_reduction_study.py` costed generation plus a
/// production run to a 5% geometric-mean error over the lowest-flux quarter of
/// the mesh, in analog-history equivalents, for ten 1D shield cases (six
/// materials, neutron and photon sources, optical depths 10 to 33) and five 3D
/// models. The best `N` was 4 to 5.66 in 22 of the 30 models it could score and
/// did not grow with depth as `tau / 7` does. `max(5, tau / 7)` cost 1.18 times
/// the best `N` of each model on average (1.7 at worst) and `max(2, tau / 7)`
/// 1.39 (3.0). The gain came from the 3D models and the slabs at optical depths
/// of 10.5 and 21.5, where `max(2, tau / 7)` gave `N` of 2 to 3.2; at 32.5
/// `max(5, tau / 7)` cost 8% more. A floor of 4 did as well in the slabs but
/// worse in 3D (1.41 against 1.19).
///
/// The floor assumes the default per-pass relative error of 10%, which the
/// extrapolation multiplies by up to `N - 1`. Part of the small-`N` production
/// penalty in 3D is splitting within each history, so revisit the floor if the
/// split control changes. The slope sets `N` above an optical depth of 35,
/// deeper than the study went.
pub(crate) const DEGVR_N_MIN: f64 = 5.0;

/// Default per-pass stop for DeGVR generation: each pass runs until 95% of the
/// window mesh's scored voxels (per energy group) reach this relative error.
/// The window only needs the flux to within its `ratio` (5), and the
/// extrapolation `G = F (H / F)^(N - 1)` scales each pass's log-flux error by
/// about `N - 1`, so a voxel error of 10% keeps the extrapolated flux within
/// a factor of about 2 for `N` up to 5.
pub const DEGVR_RELATIVE_ERROR: f64 = 0.1;

/// Fallback representative photon energy (eV) for the DeGVR auto-N ray-trace
/// when the photons are produced by neutrons (coupled secondary photons or N1S
/// decay photons) rather than emitted by a photon source: the auto ray-trace
/// integrates the photon attenuation at this energy, not at the driving neutron
/// energy (14 MeV attenuation is nothing like ~MeV-gamma attenuation). 1 MeV is
/// a typical secondary / decay gamma energy, near the photon attenuation minimum
/// for most materials, so the estimate is conservative (thin fiducial), which is
/// what photon windows prefer. Override per-problem via
/// [`WeightWindowGeneratorDeGVR::photon_energy`]. Deriving it from the material's
/// photon-production spectrum is a documented future refinement; auto-N only sets
/// generation efficiency, never bias.
pub(crate) const DEGVR_PHOTON_REP_ENERGY_EV: f64 = 1.0e6;

/// How much of the geometry's bounding box a weight window's mesh covers; see
/// [`WeightWindowBounds::coverage_of`].
#[derive(Debug, Clone, PartialEq)]
pub struct WindowCoverage {
    pub particle: ParticleType,
    /// Fraction of the bounding box's volume inside the mesh.
    pub fraction: f64,
    /// The axes on which the mesh stops short of the bounding box.
    pub short_on: Vec<&'static str>,
}

/// A mesh-based weight-window map: per (energy group, voxel) lower/upper
/// target-weight bounds for a single particle type.
///
/// Applied at collisions: a particle with weight above `upper` is split
/// into equal-weight copies (capped by `max_split`); one at or below
/// `lower` plays Russian roulette (survivor weight `survival_factor *
/// lower`); one below `weight_floor` plays roulette with the floor as its
/// survivor weight. A negative `lower` entry
/// is the "no window" sentinel, so that region is skipped. Bounds are
/// stored flat, indexed `group * num_voxels + voxel`. Multiple
/// `WeightWindowBounds` entries may coexist in the variance-reduction
/// list (for example one per particle type).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightWindowBounds {
    /// Spatial mesh over which the windows are defined.
    pub mesh: RegularRectangularMesh,
    /// Particle type these windows apply to.
    pub particle: ParticleType,
    /// Energy group edges in eV, strictly ascending. `None` is a single
    /// group spanning all energies.
    pub energy_bins: Option<Vec<f64>>,
    /// Lower window bound per `(group, voxel)`, flat index
    /// `group * num_voxels + voxel`. A negative value is the "no window"
    /// sentinel.
    #[serde(serialize_with = "f64s_or_digest")]
    pub lower_bounds: Vec<f64>,
    /// Upper window bound per `(group, voxel)`, same layout as
    /// `lower_bounds`.
    #[serde(serialize_with = "f64s_or_digest")]
    pub upper_bounds: Vec<f64>,
    /// Roulette survivor weight is `survival_factor * lower`. Default 3.
    #[serde(default = "default_survival_factor")]
    pub survival_factor: f64,
    /// Maximum number of copies produced in one split event. Default 10.
    #[serde(default = "default_max_split")]
    pub max_split: u32,
    /// Absolute weight floor; a particle below it plays roulette with the floor
    /// as its survivor weight. Default 1e-38.
    #[serde(default = "default_weight_floor")]
    pub weight_floor: f64,
    /// Where the windows are checked: at collisions, and as particles cross
    /// window voxel faces between collisions. `None` is the default, which
    /// depends on the tracking (see [`Self::checks_for`]): collisions and
    /// entry under surface tracking, collisions only under delta tracking.
    #[serde(default)]
    pub checks: Option<WindowChecks>,
    /// At a voxel crossing, act only when the weight is more than this
    /// factor outside the window: above `crossing_factor * upper` or at or
    /// below `lower / crossing_factor`. 1 acts whenever it is outside; a
    /// larger factor leaves the small corrections to the next collision and
    /// stops flights only where the windows have moved far. Default
    /// [`DEFAULT_CROSSING_FACTOR`].
    #[serde(default = "default_crossing_factor")]
    pub crossing_factor: f64,
    /// Whether the window at a point is blended between voxel centres
    /// rather than taken from the voxel the point is in: the logarithms of
    /// the bounds of the eight voxels whose centres surround the point,
    /// weighted trilinearly (see [`Self::bounds_near`]). Windows that fall
    /// steeply from voxel to voxel then fall smoothly instead of in steps at
    /// the faces. Default false.
    #[serde(default)]
    pub interpolated: bool,
    /// Whether scatters are aimed at the tally regions the scattered
    /// particle can reach uncollided, kept from several physical draws by
    /// their importance with the weight corrected, so every score's
    /// expectation is unchanged (see `transport::scatter_aim`): with photon
    /// windows a photon's coherent and incoherent scatters and the photons
    /// born evenly over directions (prompt photons, a positron's two
    /// annihilation photons), with neutron windows a neutron's elastic
    /// scatters. It catches the particle a duct wall scatters into the
    /// duct's narrow streaming cone, which windows alone leave to arrive
    /// unsplit and far above them. Default true.
    #[serde(default = "default_scatter_aim")]
    pub scatter_aim: bool,
    /// Windows that depend on where a particle heads: per `(group, voxel)`
    /// bin, the lobe of its importance over directions, or `None` where it
    /// has none (see [`DirectionLobe`]). A particle heading into a bin's lobe
    /// is worth more than the average there and meets a lower bound lowered
    /// by [`DirectionLobe::window_factor`], so it is not rouletted up to a
    /// weight far above what its path is worth; one heading away meets a
    /// window raised by it; and a photon born there heads into the lobe more
    /// often, its weight lowered to match. `None`: one window for every
    /// direction.
    #[serde(default, serialize_with = "lobes_or_digest")]
    pub direction_lobes: Option<Vec<Option<DirectionLobe>>>,
}

/// The least share of a bin's importance a direction lobe may carry (see
/// [`DirectionLobe::share`]): below it the lobe would change the windows by
/// less than a fifth either way, and the bin gets none.
pub const LOBE_MIN_SHARE: f64 = 0.1;

/// The most share of a bin's importance a direction lobe may carry (see
/// [`DirectionLobe::share`]). The rest, spread evenly over directions,
/// bounds a photon's weight when its emission is biased into the lobe:
/// `1 / (1 - share)`, at most tenfold.
pub const LOBE_MAX_SHARE: f64 = 0.9;

/// The most a direction lobe raises a window (see
/// [`DirectionLobe::window_factor`]). With the share fitted per bin,
/// raises bounded only by `1 / (1 - share)`, up to tenfold, gained at most
/// 4% of the figure of merit on two of seven benchmark figures and lost 2%
/// to 14% on the other five, against the same lobes raising at most
/// twofold, and their figures of merit varied more from one generation of
/// windows to the next.
pub const LOBE_MAX_RAISE: f64 = 2.0;

/// The most concentrated a lobe may be.
pub const LOBE_MAX_CONCENTRATION: f64 = 1000.0;

/// Lobes less concentrated than this are no lobe: nearly even over
/// directions, they would change the windows by less than a factor of
/// about `1 + share`.
pub const LOBE_MIN_CONCENTRATION: f64 = 1.0;

/// How a window bin's importance depends on direction: a von Mises-Fisher
/// lobe about `mean` with concentration `concentration`, carrying `share`
/// of the importance, the rest even over directions.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DirectionLobe {
    /// The direction the importance peaks in, a unit vector.
    pub mean: [f64; 3],
    /// How narrow the lobe is: its density falls by `e` from the peak at
    /// an angle of about `sqrt(2 / concentration)` radians.
    pub concentration: f64,
    /// The importance averaged over the directions particles enter the bin
    /// with, over its average over all directions: the window over all
    /// directions is the first's, so a direction's window is it times
    /// `scale / importance(direction)`.
    pub scale: f64,
    /// The share of the bin's importance, averaged over all directions,
    /// that the lobe carries, between [`LOBE_MIN_SHARE`] and
    /// [`LOBE_MAX_SHARE`]: the importance toward `u` is
    /// `(1 - share) + share * g(u)` of that average, `g` the lobe's density
    /// relative to an even one.
    pub share: f64,
}

impl DirectionLobe {
    /// The lobe's density at unit `direction`, relative to an even density
    /// over the sphere (averages 1 over it).
    #[inline]
    pub fn density(&self, direction: [f64; 3]) -> f64 {
        let k = self.concentration;
        let c =
            self.mean[0] * direction[0] + self.mean[1] * direction[1] + self.mean[2] * direction[2];
        2.0 * k * (k * (c - 1.0)).exp() / (1.0 - (-2.0 * k).exp())
    }

    /// The importance toward unit `direction` over its average over all
    /// directions: `(1 - share) + share * density`.
    #[inline]
    pub fn importance(&self, direction: [f64; 3]) -> f64 {
        (1.0 - self.share) + self.share * self.density(direction)
    }

    /// The factor on the bin's window for a particle heading in unit
    /// `direction`: `scale / importance`, at most `1 / (1 - share)`, the
    /// importance behind the lobe over its average over all directions,
    /// and at most [`LOBE_MAX_RAISE`]. The model alone would raise it by up
    /// to `scale / (1 - share)`, and where the particles entering a bin all
    /// head one way (near a point source, along a duct) the scale is large
    /// and the model's importance in the other directions an extrapolation
    /// from the few particles heading there.
    #[inline]
    pub fn window_factor(&self, direction: [f64; 3]) -> f64 {
        (self.scale / self.importance(direction))
            .min((1.0 / (1.0 - self.share)).min(LOBE_MAX_RAISE))
    }

    /// A direction drawn in proportion to [`Self::importance`]: from the
    /// lobe with probability `share`, else evenly. An evenly emitted
    /// particle given it has its weight divided by the importance there.
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> [f64; 3] {
        use rand::RngExt;
        let phi = rng.random::<f64>() * std::f64::consts::TAU;
        let cosine = if rng.random::<f64>() < self.share {
            let k = self.concentration;
            let xi: f64 = rng.random();
            (1.0 + (xi + (1.0 - xi) * (-2.0 * k).exp()).ln() / k).clamp(-1.0, 1.0)
        } else {
            2.0 * rng.random::<f64>() - 1.0
        };
        let [x, y, z] = self.mean;
        yamc_physics::neutron::interaction::rotate_direction_fast(x, y, z, cosine, phi)
    }

    /// The lobe of an importance estimated over a bin's entries, from the
    /// sums over them (see `yamc_tallies::importance::DirectionTally`) of
    /// their score times their direction, their score, their weight times
    /// their direction, their weight, and their score times their
    /// direction's outer product (xx, yy, zz, xy, xz, yz). `None` where the
    /// importance is nearly even over directions.
    ///
    /// The scores' directions are the weights' weighted by the importance.
    /// The weights' are taken as a von Mises-Fisher distribution, fitted to
    /// their mean; with the importance `(1 - a) + a g`, `g` a lobe of
    /// concentration `k` about `mu`, the scores' are then a mixture of the
    /// weights' and a von Mises-Fisher distribution whose natural parameter
    /// is the weights' plus `k mu`. Its first and second moments are fitted
    /// to the scores'. The first alone cannot tell the share `a` from the
    /// concentration (a wide lobe carrying all of the importance and a
    /// narrow one carrying part of it move the mean alike); the second
    /// can.
    pub fn fit(sums: &[f64; yamc_tallies::importance::DIRECTION_SUMS]) -> Option<Self> {
        let (score, weight) = (sums[3], sums[7]);
        if !(score > 0.0 && weight > 0.0) {
            return None;
        }
        // The moments on a grid: the sums' last bits depend on the order the
        // threads added them in, and the search below can end at another lobe
        // for a difference that small.
        let moment =
            |i: usize, of: f64| (sums[i] / of * WINDOW_GRID_STEPS).round() / WINDOW_GRID_STEPS;
        let eta_w = vmf_natural([4, 5, 6].map(|i| moment(i, weight)));
        let m_s = [0, 1, 2].map(|i| moment(i, score));
        let mm_s = [8, 9, 10, 11, 12, 13].map(|i| moment(i, score));
        // The importance as the ratio of two von Mises-Fisher distributions,
        // all lobe: its concentration and mean start the fit.
        let ratio = sub(vmf_natural(m_s), eta_w);
        let k0 = norm(ratio);
        if k0 < LOBE_MIN_CONCENTRATION {
            return None;
        }
        let (m_w, mm_w) = vmf_moments(eta_w);
        // For a lobe of concentration k about mu, the scores' share from it
        // that best fits their moments, and what is left over (moments
        // weighted as the entries of the full matrices).
        let weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        let stack = |m: [f64; 3], mm: [f64; 6]| {
            [m[0], m[1], m[2], mm[0], mm[1], mm[2], mm[3], mm[4], mm[5]]
        };
        let observed = stack(m_s, mm_s);
        let even = stack(m_w, mm_w);
        let mixture = |k: f64, mu: [f64; 3]| -> (f64, f64) {
            let (m3, mm3) = vmf_moments(add(eta_w, scaled(mu, k)));
            let lobe = stack(m3, mm3);
            let (mut rd, mut dd) = (0.0, 0.0);
            for i in 0..9 {
                let d = lobe[i] - even[i];
                rd += weights[i] * (observed[i] - even[i]) * d;
                dd += weights[i] * d * d;
            }
            let b = if dd > 0.0 {
                (rd / dd).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let loss = (0..9)
                .map(|i| {
                    let r = observed[i] - even[i] - b * (lobe[i] - even[i]);
                    weights[i] * r * r
                })
                .sum();
            (b, loss)
        };
        let unit = |x: &[f64; 3]| -> (f64, [f64; 3]) {
            let k = x[0].exp().clamp(1e-3, LOBE_MAX_CONCENTRATION);
            let (st, ct) = x[1].sin_cos();
            let (sp, cp) = x[2].sin_cos();
            (k, [st * cp, st * sp, ct])
        };
        let mu0 = scaled(ratio, 1.0 / k0);
        let start = |k: f64| [k.ln(), mu0[2].clamp(-1.0, 1.0).acos(), mu0[1].atan2(mu0[0])];
        let best = [k0, 3.0 * k0, 10.0 * k0]
            .into_iter()
            .filter_map(|k| nelder_mead(start(k), 0.5, 300, |x| mixture(unit(x).0, unit(x).1).1))
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        let (k, mean) = unit(&best.0);
        let (b, _) = mixture(k, mean);
        if k < LOBE_MIN_CONCENTRATION {
            return None;
        }
        let kappa = k.min(LOBE_MAX_CONCENTRATION);
        // The lobe's density averaged over the entering directions:
        // 4 pi C(k_w) C(k) / C(|eta_w + k mu|), C(k) = k / (4 pi sinh k).
        let entering =
            ((4.0 * std::f64::consts::PI).ln() + vmf_ln_c(norm(eta_w)) + vmf_ln_c(kappa)
                - vmf_ln_c(norm(add(eta_w, scaled(mean, kappa)))))
            .exp();
        // The scores' share b from the lobe is the importance's share a
        // weighted by the lobe's density over the entering directions:
        // b = a E / ((1 - a) + a E).
        let share = b / (b + entering * (1.0 - b));
        if share.is_nan() || share < LOBE_MIN_SHARE {
            return None;
        }
        let share = share.min(LOBE_MAX_SHARE);
        Some(Self {
            mean,
            concentration: kappa,
            scale: (1.0 - share) + share * entering,
            share,
        })
    }
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scaled(a: [f64; 3], f: f64) -> [f64; 3] {
    [a[0] * f, a[1] * f, a[2] * f]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// `coth(k) - 1/k`: a von Mises-Fisher distribution's mean resultant length
/// in 3D at concentration `k`.
fn vmf_mean_length(k: f64) -> f64 {
    if k < 1e-4 {
        k / 3.0
    } else {
        1.0 / k.tanh() - 1.0 / k
    }
}

/// The natural parameter (concentration times mean direction) of the von
/// Mises-Fisher distribution in 3D whose mean direction vector is `m`: from
/// Banerjee et al.'s (2005) approximation, refined by Newton's method.
fn vmf_natural(m: [f64; 3]) -> [f64; 3] {
    let r = norm(m);
    if r <= 1e-12 {
        return [0.0; 3];
    }
    let rr = r.min(0.999);
    let mut k = rr * (3.0 - rr * rr) / (1.0 - rr * rr);
    if k > 1e-3 {
        for _ in 0..4 {
            let slope = 1.0 / (k * k) - 1.0 / k.sinh().powi(2);
            if slope <= 0.0 {
                break;
            }
            k = (k - (vmf_mean_length(k) - rr) / slope).max(1e-3);
        }
    }
    scaled(m, k / r)
}

/// The mean direction and the mean outer product of the direction (xx, yy,
/// zz, xy, xz, yz) of the von Mises-Fisher distribution in 3D with natural
/// parameter `eta`: `A n` and `(A / k) I + (1 - 3 A / k) n n^T`, with
/// `k = |eta|`, `n = eta / k` and `A` its mean resultant length.
fn vmf_moments(eta: [f64; 3]) -> ([f64; 3], [f64; 6]) {
    let k = norm(eta);
    if k < 1e-6 {
        let third = 1.0 / 3.0;
        return ([0.0; 3], [third, third, third, 0.0, 0.0, 0.0]);
    }
    let n = scaled(eta, 1.0 / k);
    let a = vmf_mean_length(k);
    let (c, d) = (a / k, 1.0 - 3.0 * a / k);
    (
        scaled(n, a),
        [
            c + d * n[0] * n[0],
            c + d * n[1] * n[1],
            c + d * n[2] * n[2],
            d * n[0] * n[1],
            d * n[0] * n[2],
            d * n[1] * n[2],
        ],
    )
}

/// The log of a von Mises-Fisher distribution's normalisation in 3D,
/// `C(k) = k / (4 pi sinh k)`.
fn vmf_ln_c(k: f64) -> f64 {
    let four_pi = 4.0 * std::f64::consts::PI;
    if k < 1e-9 {
        -four_pi.ln()
    } else {
        k.ln() - four_pi.ln() - (k + (-(-2.0 * k).exp()).ln_1p() - std::f64::consts::LN_2)
    }
}

/// The minimum of `f` near `x0` by Nelder and Mead's simplex search, from a
/// simplex of side `step`, over at most `iterations` steps: the point and
/// `f` there.
fn nelder_mead<const N: usize>(
    x0: [f64; N],
    step: f64,
    iterations: usize,
    f: impl Fn(&[f64; N]) -> f64,
) -> Option<([f64; N], f64)> {
    let mut points: Vec<([f64; N], f64)> = (0..=N)
        .map(|i| {
            let mut p = x0;
            if i > 0 {
                p[i - 1] += step;
            }
            (p, f(&p))
        })
        .collect();
    let toward = |a: &[f64; N], b: &[f64; N], t: f64| -> [f64; N] {
        std::array::from_fn(|j| a[j] + t * (b[j] - a[j]))
    };
    for _ in 0..iterations {
        points.sort_by(|a, b| a.1.total_cmp(&b.1));
        if (points[N].1 - points[0].1).abs() <= 1e-15 * points[0].1.abs().max(1e-300) {
            break;
        }
        let centroid: [f64; N] =
            std::array::from_fn(|j| points[..N].iter().map(|p| p.0[j]).sum::<f64>() / N as f64);
        let worst = points[N];
        let reflected = toward(&centroid, &worst.0, -1.0);
        let fr = f(&reflected);
        if fr < points[0].1 {
            let expanded = toward(&centroid, &worst.0, -2.0);
            let fe = f(&expanded);
            points[N] = if fe < fr {
                (expanded, fe)
            } else {
                (reflected, fr)
            };
        } else if fr < points[N - 1].1 {
            points[N] = (reflected, fr);
        } else {
            let contracted = toward(&centroid, &worst.0, 0.5);
            let fc = f(&contracted);
            if fc < worst.1 {
                points[N] = (contracted, fc);
            } else {
                let best = points[0].0;
                for p in points.iter_mut().skip(1) {
                    p.0 = toward(&best, &p.0, 0.5);
                    p.1 = f(&p.0);
                }
            }
        }
    }
    points
        .into_iter()
        .filter(|p| p.1.is_finite())
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// The default [`WeightWindowBounds::crossing_factor`]. Over the benchmark
/// suite under `tools/vr_suite` (solid shields, offset and dogleg ducts, for
/// neutrons and photons), entry checks at a factor of 3 gained most against
/// collision-only checks, and lost least where crossings cost more than they
/// save (a neutron dogleg): a factor of 1 stops too many flights, 10 leaves
/// too much of the correction to the next collision.
pub const DEFAULT_CROSSING_FACTOR: f64 = 3.0;

/// Steps per e-fold of the grid generated windows are snapped to (see
/// [`WeightWindowBounds::snap_to_grid`]): 2^20, so a window moves by at most
/// 5e-7 of itself, and windows a few last bits apart (about 1e-16 of
/// themselves) land on the same step but once in billions.
pub const WINDOW_GRID_STEPS: f64 = 1_048_576.0;

/// `x` snapped to the nearest of a grid of [`WINDOW_GRID_STEPS`] steps per
/// e-fold; a value that is not positive and finite (a "no window" sentinel)
/// as it is.
pub fn snapped_to_grid(x: f64) -> f64 {
    if !(x > 0.0 && x.is_finite()) {
        return x;
    }
    let snapped = ((x.ln() * WINDOW_GRID_STEPS).round() / WINDOW_GRID_STEPS).exp();
    if snapped > 0.0 && snapped.is_finite() {
        snapped
    } else {
        x
    }
}

/// Where a weight window is checked.
///
/// At collisions only, a particle that crosses several voxels in one flight
/// (through a duct, a void or thin material) reaches the last of them with the
/// weight it had at its last collision, however far the windows fell on the
/// way. Checking as it crosses voxel faces corrects that, at the cost of
/// stopping the flight there: flights are memoryless, so the rest of the
/// flight is sampled afresh from the face and the result stays unbiased.
///
/// In a void cell a crossing check never splits: the copies would fly the one
/// path together, scoring alike, until they reached material, so they would
/// cost their tracking and lower no variance. Nor does a check at a voxel face
/// on a cell surface, which may lead into a void. Instead a particle starting
/// a flight in material on the surface it has just crossed is checked there,
/// where its copies' flights part (see [`WeightWindowBounds::crossing_acts`]).
/// Roulette at crossings in a void stays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WindowChecks {
    /// At collisions.
    #[serde(default)]
    pub collision: bool,
    /// As a particle enters a window voxel, against the window of the voxel it
    /// enters.
    #[serde(default)]
    pub entry: bool,
    /// As a particle leaves a window voxel, against the window of the voxel it
    /// leaves.
    #[serde(default)]
    pub exit: bool,
}

fn default_crossing_factor() -> f64 {
    DEFAULT_CROSSING_FACTOR
}

fn default_scatter_aim() -> bool {
    true
}

/// One particle's scatter aiming from a model's last run (`None` when no
/// target was worth aiming at), by the key it was worked out for.
type KeptAim = std::sync::Mutex<
    Option<(
        u64,
        Option<std::sync::Arc<crate::transport::scatter_aim::ScatterAimSetup>>,
    )>,
>;

/// What scatter aiming worked out for a model's last run, photons then
/// neutrons (the targets, the total cross sections and which window bins
/// see a target), reused by the model's next run while those still fit. A
/// copy of the model starts without it.
#[derive(Default)]
pub struct ScatterAimCache(pub(crate) [KeptAim; 2]);

impl Clone for ScatterAimCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for ScatterAimCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScatterAimCache")
    }
}

impl WindowChecks {
    /// At collisions only: the default under delta tracking, which has no
    /// flight from face to face to stop at.
    pub const COLLISIONS: Self = Self {
        collision: true,
        entry: false,
        exit: false,
    };

    /// At collisions and as particles enter a voxel: the default under
    /// surface tracking.
    pub const COLLISIONS_AND_ENTRY: Self = Self {
        collision: true,
        entry: true,
        exit: false,
    };

    /// Whether the windows are checked at voxel crossings at all.
    pub fn at_crossings(&self) -> bool {
        self.entry || self.exit
    }

    /// Refuse settings that cannot work.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.collision || self.entry || self.exit) {
            return Err(
                "weight-window checks must include at least one of collision, entry and exit"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// A window check along a flight, at a voxel face or between two where the
/// windows fall steeply; see [`WeightWindowBounds::next_crossing_check`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingCheck {
    /// Distance along the flight to the check.
    pub distance: f64,
    /// The bin of the voxel left, `None` when the flight enters the mesh here.
    /// A check between faces has the bin the flight is in here when the
    /// windows check at exits only, else `None`.
    pub left: Option<usize>,
    /// The bin of the voxel entered, `None` when the flight leaves the mesh here.
    /// A check between faces has the bin the flight is in here when the
    /// windows check at entries, else `None`.
    pub entered: Option<usize>,
}

/// Halvings of a steep stretch of flight when looking for where a check
/// between faces acts (see [`WeightWindowBounds::check_between_faces`]):
/// 2^-24 of the stretch, far finer than the windows change on.
const BETWEEN_FACES_HALVINGS: u32 = 24;

/// How far past acting a check between faces is placed, relative to the
/// window, so it still acts where the particle lands after the floating-point
/// move there.
const BETWEEN_FACES_MARGIN: f64 = 1.0 + 1e-9;

impl WeightWindowBounds {
    /// The checks in force under `tracking`: [`Self::checks`] when set, else
    /// collisions and entry under surface tracking and collisions only under
    /// delta (Woodcock or hybrid) tracking, which has no flight from face to
    /// face to stop at.
    #[inline]
    pub fn checks_for(&self, tracking: TrackingMode) -> WindowChecks {
        self.checks.unwrap_or(match tracking {
            TrackingMode::Surface => WindowChecks::COLLISIONS_AND_ENTRY,
            TrackingMode::Woodcock | TrackingMode::Hybrid => WindowChecks::COLLISIONS,
        })
    }

    /// Whether the windows are checked at collisions: every default is.
    #[inline]
    pub fn checks_collisions(&self) -> bool {
        self.checks.is_none_or(|c| c.collision)
    }

    /// A SHA-256 hex digest of everything that decides what the windows do:
    /// the mesh, particle, energy bins, bounds, direction lobes and settings.
    /// A run records the fingerprint of each particle's windows in its
    /// provenance, so its results can be traced to the windows behind them;
    /// saving the windows to Arrow and loading them back keeps it. The
    /// bounds and lobes enter as the digest of their raw bytes (see
    /// `digesting_arrays`), so it costs a pass over them rather than
    /// writing every number as text.
    pub fn fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        struct Hashing(Sha256);
        impl std::io::Write for Hashing {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.update(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut hashing = Hashing(Sha256::new());
        digesting_arrays(|| serde_json::to_writer(&mut hashing, self))
            .expect("weight windows are plain data and serialize to JSON");
        hex(&hashing.0.finalize())
    }

    /// Whether a crossing check of `bin`'s window at `position`, for a
    /// particle heading in `direction` (see [`Self::bounds_toward`]), would
    /// act on `weight`: the weight is more than
    /// [`Self::crossing_factor`] outside the window, or below the weight
    /// floor. Without `split` (a flight through a void, see [`WindowChecks`])
    /// only a weight that would play roulette counts. False for a bin without
    /// a window.
    #[inline]
    pub fn crossing_acts(
        &self,
        bin: usize,
        position: [f64; 3],
        direction: [f64; 3],
        weight: f64,
        split: bool,
    ) -> bool {
        match self.bounds_toward(bin, position, direction) {
            Some((lower, upper)) => {
                let f = self.crossing_factor;
                (split && weight > upper * f) || weight <= lower / f || weight < self.weight_floor
            }
            None => false,
        }
    }

    /// The first voxel face, within `max_distance` along the flight from
    /// `position` in `direction`, where checking the windows (as
    /// [`Self::checks_for`] surface tracking asks: the window of the voxel
    /// entered, of the voxel left, or both) would act on a particle of
    /// `energy` and `weight`, splitting it only with `split` (see
    /// [`Self::crossing_acts`]). `None` when the windows check only at
    /// collisions, the energy is outside the energy bins, or no face within
    /// the distance needs a check.
    ///
    /// With [`Self::interpolated`] windows and `split`, a flight is also
    /// checked between two faces where the windows fall too steeply for one
    /// check at the far face to follow (see [`Self::check_between_faces`]).
    /// Where such a check falls depends on the ray alone, not on
    /// `max_distance`: the walk looks on to the face beyond it to judge the
    /// last stretch. Stopping there only when the check comes first keeps the
    /// flight memoryless, so the result stays unbiased.
    pub fn next_crossing_check(
        &self,
        position: [f64; 3],
        direction: [f64; 3],
        energy: f64,
        weight: f64,
        max_distance: f64,
        split: bool,
    ) -> Option<CrossingCheck> {
        let c = self.checks_for(TrackingMode::Surface);
        if !c.at_crossings() {
            return None;
        }
        let between = split && self.interpolated;
        // The stretch of flight up to the next face: where it starts, and
        // the bin it is in (`None` outside the mesh, or when no check is made
        // between faces).
        let mut start = 0.0;
        let mut bin = if between {
            self.locate(position, energy)
        } else {
            None
        };
        let walk_to = if between { f64::INFINITY } else { max_distance };
        let mut found = None;
        self.walk_faces(position, direction, energy, walk_to, |face| {
            if let Some(b) = bin
                && let Some(distance) =
                    self.check_between_faces(b, position, direction, weight, start, face.distance)
            {
                if distance < max_distance {
                    found = Some(CrossingCheck {
                        distance,
                        left: (!c.entry).then_some(b),
                        entered: c.entry.then_some(b),
                    });
                }
                return false;
            }
            if face.distance >= max_distance {
                return false;
            }
            let at = [0, 1, 2].map(|i| position[i] + direction[i] * face.distance);
            let exit_acts = c.exit
                && face
                    .left
                    .is_some_and(|b| self.crossing_acts(b, at, direction, weight, split));
            let entry_acts = c.entry
                && face
                    .entered
                    .is_some_and(|b| self.crossing_acts(b, at, direction, weight, split));
            if exit_acts || entry_acts {
                found = Some(face);
                false
            } else {
                start = face.distance;
                bin = face.entered.filter(|_| between);
                true
            }
        });
        found
    }

    /// Where, between `start` and `end` along the flight from `position` in
    /// `direction`, both within bin `bin`, a particle of `weight` is checked
    /// before the face at `end`, if anywhere: only where the interpolated
    /// upper bound falls by more than `max_split` over the stretch, so that one
    /// check at the far face could not split the particle down to its window.
    /// There it is checked where it first comes to be `crossing_factor` above
    /// the window, as a check at a face would act; already that far above at
    /// `start` (an earlier check could split it only `max_split` ways), where
    /// the window has fallen by another `crossing_factor`. Its copies, flown
    /// on from there, are checked again further on the same way, so the
    /// weight follows the window down the stretch. A particle that never
    /// comes that far above it within the stretch is not checked in it.
    pub fn check_between_faces(
        &self,
        bin: usize,
        position: [f64; 3],
        direction: [f64; 3],
        weight: f64,
        start: f64,
        end: f64,
    ) -> Option<f64> {
        let upper_at = |t: f64| {
            let at = [0, 1, 2].map(|i| position[i] + direction[i] * t);
            self.bounds_toward(bin, at, direction)
                .map(|(_, upper)| upper)
        };
        let upper_start = upper_at(start)?;
        let upper_end = upper_at(end)?;
        if upper_start <= upper_end * self.max_split as f64 {
            return None;
        }
        let f = self.crossing_factor;
        let heavy_at_start = weight > upper_start * f;
        let acts = |upper: f64| {
            if heavy_at_start {
                upper * f * BETWEEN_FACES_MARGIN < upper_start
            } else {
                weight > upper * f * BETWEEN_FACES_MARGIN
            }
        };
        if !acts(upper_end) {
            return None;
        }
        let (mut before, mut after) = (start, end);
        for _ in 0..BETWEEN_FACES_HALVINGS {
            let mid = 0.5 * (before + after);
            if upper_at(mid).is_some_and(acts) {
                after = mid;
            } else {
                before = mid;
            }
        }
        Some(after)
    }

    /// Visit, in order, every window-voxel face a flight crosses within
    /// `max_distance` of `position` in `direction`, for a particle of
    /// `energy`: entering the mesh, between voxels, and leaving it. `visit`
    /// returns whether to go on. Nothing is visited when the energy is outside
    /// the energy bins or the flight misses the mesh.
    ///
    /// The walk is the Amanatides-Woo voxel traversal. A position on a face
    /// belongs to the voxel the flight is heading into, so a flight restarted
    /// on the face it stopped at does not find that face again.
    pub fn walk_faces(
        &self,
        position: [f64; 3],
        direction: [f64; 3],
        energy: f64,
        max_distance: f64,
        mut visit: impl FnMut(CrossingCheck) -> bool,
    ) {
        const PARALLEL: f64 = 1e-14;
        const ON_FACE: f64 = 1e-9;
        let Some(group) = self.group(energy) else {
            return;
        };
        let base = group * self.num_voxels();
        let ll = self.mesh.lower_left();
        let ur = self.mesh.upper_right();
        let shape = self.mesh.shape();
        let width = self.mesh.width();

        // Where the flight is inside the mesh's box.
        let (mut t_in, mut t_out) = (0.0f64, f64::INFINITY);
        for i in 0..3 {
            if direction[i].abs() < PARALLEL {
                if position[i] < ll[i] || position[i] > ur[i] {
                    return;
                }
            } else {
                let t1 = (ll[i] - position[i]) / direction[i];
                let t2 = (ur[i] - position[i]) / direction[i];
                t_in = t_in.max(t1.min(t2));
                t_out = t_out.min(t1.max(t2));
            }
        }
        if t_in >= t_out || t_out <= 0.0 || t_in >= max_distance {
            return;
        }

        // The voxel at the start of the walk, a face counting toward the
        // direction of travel.
        let mut idx = [0usize; 3];
        for i in 0..3 {
            let u = (position[i] + direction[i] * t_in - ll[i]) / width[i];
            let nearest = u.round();
            let k = if (u - nearest).abs() < ON_FACE {
                if direction[i] < -PARALLEL {
                    nearest - 1.0
                } else {
                    nearest
                }
            } else {
                u.floor()
            };
            idx[i] = (k.max(0.0) as usize).min(shape[i] - 1);
        }
        let bin_of = |idx: &[usize; 3]| base + idx[0] + shape[0] * (idx[1] + shape[1] * idx[2]);

        if t_in > ON_FACE
            && !visit(CrossingCheck {
                distance: t_in,
                left: None,
                entered: Some(bin_of(&idx)),
            })
        {
            return;
        }

        let mut t_next = [f64::INFINITY; 3];
        let mut t_delta = [f64::INFINITY; 3];
        for i in 0..3 {
            if direction[i] > PARALLEL {
                t_next[i] = (ll[i] + (idx[i] + 1) as f64 * width[i] - position[i]) / direction[i];
                t_delta[i] = width[i] / direction[i];
            } else if direction[i] < -PARALLEL {
                t_next[i] = (ll[i] + idx[i] as f64 * width[i] - position[i]) / direction[i];
                t_delta[i] = -width[i] / direction[i];
            }
        }
        loop {
            let a = if t_next[0] <= t_next[1] && t_next[0] <= t_next[2] {
                0
            } else if t_next[1] <= t_next[2] {
                1
            } else {
                2
            };
            let t = t_next[a];
            if t >= max_distance || !t.is_finite() {
                return;
            }
            let left = bin_of(&idx);
            let leaves_mesh = if direction[a] > 0.0 {
                idx[a] + 1 == shape[a]
            } else {
                idx[a] == 0
            };
            if leaves_mesh {
                visit(CrossingCheck {
                    distance: t,
                    left: Some(left),
                    entered: None,
                });
                return;
            }
            if direction[a] > 0.0 {
                idx[a] += 1;
            } else {
                idx[a] -= 1;
            }
            if !visit(CrossingCheck {
                distance: t,
                left: Some(left),
                entered: Some(bin_of(&idx)),
            }) {
                return;
            }
            t_next[a] += t_delta[a];
        }
    }

    /// Number of energy groups (`energy_bins.len() - 1`, or 1 when there
    /// is no energy binning).
    pub fn n_groups(&self) -> usize {
        self.energy_bins
            .as_ref()
            .map(|b| b.len().saturating_sub(1))
            .unwrap_or(1)
            .max(1)
    }

    /// Number of spatial voxels in the window mesh.
    pub fn num_voxels(&self) -> usize {
        self.mesh.num_voxels()
    }

    /// Energy group index for `energy`, or `None` if outside the binning
    /// (the region is then treated as having no window). Convention
    /// matches tallies: `[e0, e1], (e1, e2], ...`.
    fn group(&self, energy: f64) -> Option<usize> {
        match &self.energy_bins {
            None => Some(0),
            Some(bins) => {
                if bins.len() < 2 {
                    return Some(0);
                }
                if energy < bins[0] || energy > bins[bins.len() - 1] {
                    return None;
                }
                let g = bins.partition_point(|&e| e <= energy).max(1);
                Some((g - 1).min(bins.len() - 2))
            }
        }
    }

    /// Lower/upper window bounds for a particle at `position` with
    /// `energy`, or `None` when there is no window (outside the mesh,
    /// outside the energy binning, or a sentinel voxel).
    pub fn window(&self, position: [f64; 3], energy: f64) -> Option<(f64, f64)> {
        self.bounds_near(self.locate(position, energy)?, position)
    }

    /// The flat bin (`group * num_voxels + voxel`) a particle at `position`
    /// with `energy` falls in, or `None` outside the mesh or the energy
    /// binning. A bin can still have no window (see [`Self::bounds_at`]).
    pub fn locate(&self, position: [f64; 3], energy: f64) -> Option<usize> {
        let voxel = self.mesh.get_bin(position)?;
        let group = self.group(energy)?;
        Some(group * self.num_voxels() + voxel)
    }

    /// Lower/upper bounds of flat bin `bin`, or `None` for a sentinel voxel
    /// (a negative lower bound) or a bin out of range.
    pub fn bounds_at(&self, bin: usize) -> Option<(f64, f64)> {
        let lower = *self.lower_bounds.get(bin)?;
        if lower < 0.0 {
            return None;
        }
        Some((lower, self.upper_bounds[bin]))
    }

    /// The window a particle at `position` in flat bin `bin` heading in
    /// `direction` is checked against: [`Self::bounds_near`], with the bin's
    /// direction lobe (see [`Self::direction_lobes`]) lowering the lower
    /// bound toward the lobe and raising both bounds away from it, by
    /// [`DirectionLobe::window_factor`].
    ///
    /// Toward the lobe the upper bound stays: the lobe stops roulette there
    /// but does not split more. Copies split from a particle head the same
    /// way until their next collision, and the lobe points where the score
    /// is reached with the fewest collisions, along a duct with none. There
    /// the copies reach the tally together and cost the time of many
    /// particles for the variance of one: lowering both bounds halved the
    /// figure of merit on the straight duct of the benchmark suite (38
    /// against 87 on the same windows), the particles per history tripling.
    #[inline]
    pub fn bounds_toward(
        &self,
        bin: usize,
        position: [f64; 3],
        direction: [f64; 3],
    ) -> Option<(f64, f64)> {
        let (lower, upper) = self.bounds_near(bin, position)?;
        match self.lobe(bin) {
            Some(lobe) => {
                let a = lobe.window_factor(direction);
                Some((lower * a, upper * a.max(1.0)))
            }
            None => Some((lower, upper)),
        }
    }

    /// Bin `bin`'s direction lobe, if it has one (see
    /// [`Self::direction_lobes`]).
    #[inline]
    pub fn lobe(&self, bin: usize) -> Option<&DirectionLobe> {
        self.direction_lobes.as_ref()?.get(bin)?.as_ref()
    }

    /// The window a particle at `position`, in flat bin `bin` (as
    /// [`Self::locate`] gives it), averaged over the directions it may head
    /// in (see [`Self::bounds_toward`]): `bin`'s own bounds,
    /// or with [`Self::interpolated`] the bounds blended between the centres
    /// of the eight voxels around `position`, in the same energy group. Each
    /// bound's logarithm is weighted trilinearly by how near `position` is
    /// to each centre, so windows falling by a constant factor per voxel
    /// fall smoothly. A neighbour without a window drops out of the blend
    /// (the others' weights rescaled); beyond the outermost centres along an
    /// axis the window stays that of the outermost voxel. `None` when `bin`
    /// has no window.
    #[inline]
    pub fn bounds_near(&self, bin: usize, position: [f64; 3]) -> Option<(f64, f64)> {
        let own = self.bounds_at(bin)?;
        if !self.interpolated || own.0 <= 0.0 {
            return Some(own);
        }
        let nv = self.num_voxels();
        let base = bin - bin % nv;
        let shape = self.mesh.shape();
        let ll = self.mesh.lower_left();
        let width = self.mesh.width();
        // Per axis, the lower of the two voxel centres around the position
        // and how far toward the upper one it is (0 at or beyond the ends).
        let mut lo = [0usize; 3];
        let mut t = [0.0f64; 3];
        for a in 0..3 {
            let u = (position[a] - ll[a]) / width[a] - 0.5;
            if u.is_nan() || u <= 0.0 || shape[a] < 2 {
                continue;
            }
            let k = u.floor();
            if k as usize >= shape[a] - 1 {
                lo[a] = shape[a] - 1;
            } else {
                lo[a] = k as usize;
                t[a] = u - k;
            }
        }
        let (mut sum_lower, mut sum_upper, mut sum_weight) = (0.0, 0.0, 0.0);
        for corner in 0..8usize {
            let mut idx = lo;
            let mut weight = 1.0;
            for a in 0..3 {
                if (corner >> a) & 1 == 1 {
                    weight *= t[a];
                    idx[a] += 1;
                } else {
                    weight *= 1.0 - t[a];
                }
            }
            if weight <= 0.0 {
                continue;
            }
            let b = base + (idx[2] * shape[1] + idx[1]) * shape[0] + idx[0];
            if let Some((lower, upper)) = self.bounds_at(b)
                && lower > 0.0
            {
                sum_lower += weight * lower.ln();
                sum_upper += weight * upper.ln();
                sum_weight += weight;
            }
        }
        if sum_weight <= 0.0 {
            return Some(own);
        }
        Some((
            (sum_lower / sum_weight).exp(),
            (sum_upper / sum_weight).exp(),
        ))
    }

    /// Bring every window far from the median of its neighbours back
    /// towards it, and return how many were lowered and how many raised.
    /// A window more than `ratio` above the median is lowered to the median
    /// times `ratio`; one more than `ratio` cubed below it is raised to the
    /// median over `ratio` cubed. The neighbours are the windowed voxels
    /// sharing a face with it in the same energy group, and a voxel with
    /// fewer than three of them is left alone. The upper bound keeps its
    /// ratio to the lower.
    ///
    /// A window far above all its neighbours is an importance far below
    /// theirs, which a single voxel of a smooth importance does not have: it
    /// is almost always a bin credited a few small scores by chance. Such a
    /// window roulettes the particles entering it to a weight that the
    /// windows around it then cannot split back down, so those few survivors
    /// score heavily and rarely wherever they go.
    ///
    /// Troughs are given more room. A window well below its neighbours is
    /// often real (a duct one voxel wide is more important than the shield
    /// around it), and it costs splitting rather than heavy scores. A window
    /// `ratio` cubed below them is not: it is a flux-based window where a
    /// single light particle crossed during generation, and a particle
    /// entering it splits until its history's copy budget is spent.
    ///
    /// The windows where `births` of this window's particle start are left
    /// as they are. Every source particle enters them, so their importance
    /// is never a chance, and the windows are scaled to them (see
    /// [`Self::normalise_at_births`]): raising one would lower every other
    /// window against the source. A point source's voxel is often a deep
    /// trough, as particles leave it in every direction while each
    /// neighbour sees only those heading its way, most of them away from
    /// what is scored.
    pub fn clamp_isolated_windows(
        &mut self,
        ratio: f64,
        births: &[yamc_particle::Particle],
    ) -> (usize, usize) {
        const MIN_NEIGHBOURS: usize = 3;
        const SWEEPS: usize = 3;
        const TROUGH_POWER: f64 = 3.0;
        let [nx, ny, nz] = self.mesh.shape();
        let nv = self.num_voxels();
        let above = ratio.ln();
        let below = TROUGH_POWER * above;
        let mut lowered = vec![false; self.lower_bounds.len()];
        let mut raised = vec![false; self.lower_bounds.len()];
        let mut kept = vec![false; self.lower_bounds.len()];
        for b in births.iter().filter(|b| b.particle_type == self.particle) {
            if let Some(bin) = self.locate(b.position, b.energy) {
                kept[bin] = true;
            }
        }
        let mut around = Vec::with_capacity(6);
        for _ in 0..SWEEPS {
            let logs: Vec<f64> = self
                .lower_bounds
                .iter()
                .map(|&l| if l > 0.0 { l.ln() } else { f64::NAN })
                .collect();
            let mut changed = false;
            for g in 0..self.n_groups() {
                let base = g * nv;
                let at = |x: usize, y: usize, z: usize| logs[base + x + nx * (y + ny * z)];
                for iz in 0..nz {
                    for iy in 0..ny {
                        for ix in 0..nx {
                            let b = base + ix + nx * (iy + ny * iz);
                            if logs[b].is_nan() || kept[b] {
                                continue;
                            }
                            around.clear();
                            let faces = [
                                (ix > 0).then(|| at(ix - 1, iy, iz)),
                                (ix + 1 < nx).then(|| at(ix + 1, iy, iz)),
                                (iy > 0).then(|| at(ix, iy - 1, iz)),
                                (iy + 1 < ny).then(|| at(ix, iy + 1, iz)),
                                (iz > 0).then(|| at(ix, iy, iz - 1)),
                                (iz + 1 < nz).then(|| at(ix, iy, iz + 1)),
                            ];
                            around.extend(faces.into_iter().flatten().filter(|n| !n.is_nan()));
                            if around.len() < MIN_NEIGHBOURS {
                                continue;
                            }
                            around.sort_by(f64::total_cmp);
                            let m = around.len();
                            let median = if m % 2 == 1 {
                                around[m / 2]
                            } else {
                                0.5 * (around[m / 2 - 1] + around[m / 2])
                            };
                            let target = if logs[b] > median + above * (1.0 + 1e-12) {
                                lowered[b] = true;
                                median + above
                            } else if logs[b] < median - below * (1.0 + 1e-12) {
                                raised[b] = true;
                                median - below
                            } else {
                                continue;
                            };
                            let new = target.exp();
                            let r = self.upper_bounds[b] / self.lower_bounds[b];
                            self.lower_bounds[b] = new;
                            self.upper_bounds[b] = new * r;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let count = |v: &[bool]| v.iter().filter(|&&x| x).count();
        (count(&lowered), count(&raised))
    }

    /// Scale every window by one factor so the source particles among
    /// `births` (those of this window's particle that fall in a window) start
    /// at their window's survival weight on average: the geometric mean over
    /// them of `survival_factor * lower / weight` becomes 1, so a source
    /// particle is neither split nor rouletted at its first collision.
    /// Returns the factor, or `None` when no birth falls in a window, which
    /// leaves the windows as they were.
    ///
    /// Generated windows are scaled to the flux peak first, which puts a
    /// point source in a void at its survival weight already (a factor of
    /// 1). A source spread over voxels of different flux (a plasma, a source
    /// inside a shield) is born above the windows everywhere but at the
    /// peak, and split at once; this centres it.
    pub fn normalise_at_births(&mut self, births: &[yamc_particle::Particle]) -> Option<f64> {
        let mut sum_ln = 0.0;
        let mut n = 0usize;
        for b in births
            .iter()
            .filter(|b| b.particle_type == self.particle && b.weight > 0.0)
        {
            let Some((lower, _)) = self
                .locate(b.position, b.energy)
                .and_then(|i| self.bounds_near(i, b.position))
            else {
                continue;
            };
            if lower > 0.0 {
                sum_ln += (self.survival_factor * lower / b.weight).ln();
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let factor = (-sum_ln / n as f64).exp();
        if !(factor.is_finite() && factor > 0.0) {
            return None;
        }
        self.scale(factor);
        Some(factor)
    }

    /// Every window multiplied by `factor`.
    pub(crate) fn scale(&mut self, factor: f64) {
        for (lower, upper) in self
            .lower_bounds
            .iter_mut()
            .zip(self.upper_bounds.iter_mut())
        {
            if *lower >= 0.0 {
                *lower *= factor;
                *upper *= factor;
            }
        }
    }

    /// These windows carried to a model of `ratio` times their model's
    /// densities: every lower bound `l` below 1 becomes `l` to the power
    /// `ratio`, its upper bound keeping its ratio to it, and every other bin
    /// keeps its window (or its lack of one). Importances fall about as the
    /// exponential of the optical depth, which grows in proportion to
    /// density, so the log of a window does too: measured from the source
    /// particles' windows (near 1 on a generation's scale, see
    /// [`Self::normalise_at_births`]), the log of every window below them
    /// stretches by `ratio`. A window above them is where particles are worth
    /// less than at birth because they leak, not because a shield stands
    /// between them and the source; stretched, a lower bound of 400 at 47%
    /// of a 5 m aluminium rod's density became one of 4e5 at its full
    /// density, on the rod's surface beside the source, and the few
    /// particles that survived its roulette there carried weights that left
    /// the source region's flux with a 50% relative error. Direction lobes
    /// are dropped: they are not
    /// carried. Used by a density ramp (see
    /// `Model::generate_weight_windows_on_adapted_mesh`).
    pub fn carried_to_density(&self, ratio: f64) -> WeightWindowBounds {
        let mut out = self.clone();
        for (lower, upper) in out.lower_bounds.iter_mut().zip(out.upper_bounds.iter_mut()) {
            if *lower > 0.0 && *lower < 1.0 {
                let carried = lower.powf(ratio);
                *upper *= carried / *lower;
                *lower = carried;
            }
        }
        out.direction_lobes = None;
        out
    }

    /// Snap every bound, and each direction lobe's concentration and scale,
    /// to the grid of [`snapped_to_grid`], and each lobe's direction to
    /// components in steps of 1 / [`WINDOW_GRID_STEPS`], made unit again.
    /// Generated windows come
    /// from sums whose last bits depend on the order the threads (or MPI
    /// ranks) added them in, which differs from call to call; on the grid,
    /// windows a few last bits apart are the same windows, so a generation
    /// with a fixed seed returns the same windows on every call and on any
    /// number of threads. Sentinels stay as they are.
    pub fn snap_to_grid(&mut self) {
        for bound in self
            .lower_bounds
            .iter_mut()
            .chain(self.upper_bounds.iter_mut())
        {
            *bound = snapped_to_grid(*bound);
        }
        for lobe in self.direction_lobes.iter_mut().flatten().flatten() {
            lobe.concentration = snapped_to_grid(lobe.concentration);
            lobe.scale = snapped_to_grid(lobe.scale);
            lobe.share = snapped_to_grid(lobe.share);
            let mean = lobe
                .mean
                .map(|c| (c * WINDOW_GRID_STEPS).round() / WINDOW_GRID_STEPS);
            let norm = mean.iter().map(|c| c * c).sum::<f64>().sqrt();
            if norm > 0.0 && norm.is_finite() {
                lobe.mean = mean.map(|c| c / norm);
            }
        }
    }

    /// How much of `geometry` this mesh covers: the fraction, and the axes it
    /// falls short on (none when it covers the whole thing).
    ///
    /// A window mesh smaller than the geometry is legal and unbiased: a
    /// particle outside it simply gets no window and behaves analog. The
    /// problem is that it is silent, and the symptom (the window "did not
    /// help") looks nothing like the cause. Checked once against the geometry
    /// bounds rather than counted per collision, so it costs nothing on the
    /// transport path and still names a mis-sized mesh before the run rather
    /// than after it.
    ///
    /// The fraction is by volume of the geometry's bounding box, which
    /// overstates coverage for a geometry that does not fill its own box. It is
    /// a prompt to look, not a metric.
    pub fn coverage_of(&self, geometry: &yamc_geo::BoundingBox) -> WindowCoverage {
        let mesh_lo = self.mesh.lower_left();
        let mesh_hi = self.mesh.upper_right();
        let mut short = Vec::new();
        let mut covered = 1.0f64;
        for (axis, name) in ["x", "y", "z"].iter().enumerate().map(|(i, n)| (i, *n)) {
            let geo_lo = geometry.lower_left[axis];
            let geo_hi = geometry.upper_right[axis];
            let span = geo_hi - geo_lo;
            if span <= 0.0 {
                continue;
            }
            let overlap = (mesh_hi[axis].min(geo_hi) - mesh_lo[axis].max(geo_lo)).max(0.0);
            covered *= (overlap / span).min(1.0);
            if mesh_lo[axis] > geo_lo || mesh_hi[axis] < geo_hi {
                short.push(name);
            }
        }
        WindowCoverage {
            particle: self.particle,
            fraction: covered,
            short_on: short,
        }
    }

    /// Validate bound-array sizes and parameter ranges.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(checks) = self.checks {
            checks.validate()?;
        }
        if !(self.crossing_factor >= 1.0 && self.crossing_factor.is_finite()) {
            return Err(format!(
                "crossing_factor must be finite and at least 1, got {}",
                self.crossing_factor
            ));
        }
        let n_v = self.num_voxels();
        let n_g = self.n_groups();
        let expected = n_v
            .checked_mul(n_g)
            .ok_or_else(|| "WeightWindowBounds size overflow".to_string())?;
        if self.lower_bounds.len() != expected || self.upper_bounds.len() != expected {
            return Err(format!(
                "WeightWindowBounds expects {expected} bounds (n_groups {n_g} x num_voxels {n_v}); got lower {} upper {}",
                self.lower_bounds.len(),
                self.upper_bounds.len()
            ));
        }
        if let Some(lobes) = &self.direction_lobes {
            if lobes.len() != expected {
                return Err(format!(
                    "WeightWindowBounds expects {expected} direction lobes (one per bin); got {}",
                    lobes.len()
                ));
            }
            for lobe in lobes.iter().flatten() {
                let norm = lobe.mean.iter().map(|m| m * m).sum::<f64>().sqrt();
                if !((norm - 1.0).abs() < 1e-6
                    && lobe.concentration > 0.0
                    && lobe.concentration.is_finite()
                    && lobe.scale > 0.0
                    && lobe.scale.is_finite()
                    && lobe.share > 0.0
                    && lobe.share < 1.0)
                {
                    return Err(format!(
                        "a direction lobe needs a unit mean, a finite, positive concentration and scale, and a share between 0 and 1, got {lobe:?}"
                    ));
                }
            }
        }
        if let Some(bins) = &self.energy_bins {
            if bins.len() < 2 {
                return Err("energy_bins requires at least 2 edges".to_string());
            }
            if bins.windows(2).any(|w| w[1] <= w[0]) {
                return Err("energy_bins must be strictly ascending".to_string());
            }
        }
        if self.survival_factor <= 1.0 {
            return Err(format!(
                "WeightWindowBounds requires survival_factor > 1 (got {})",
                self.survival_factor
            ));
        }
        if self.max_split < 1 {
            return Err("WeightWindowBounds requires max_split >= 1".to_string());
        }
        if !(self.weight_floor > 0.0 && self.weight_floor <= 1.0) {
            return Err(format!(
                "WeightWindowBounds requires 0 < weight_floor <= 1 (got {})",
                self.weight_floor
            ));
        }
        for (i, (&lo, &hi)) in self.lower_bounds.iter().zip(&self.upper_bounds).enumerate() {
            // A NaN window would otherwise pass and act as no window at all.
            if !lo.is_finite() || !hi.is_finite() {
                return Err(format!(
                    "WeightWindowBounds bounds must be finite: lower {lo}, upper {hi} at index {i}"
                ));
            }
            // A zero-width window splits and roulettes the same particle in turn.
            if lo >= 0.0 && hi <= lo {
                let hint = if lo == 0.0 {
                    "; a voxel without a window takes a negative lower bound"
                } else {
                    ""
                };
                return Err(format!(
                    "WeightWindowBounds upper {hi} must be above lower {lo} at index {i}{hint}"
                ));
            }
        }
        Ok(())
    }
}

/// Configuration for generating weight windows with the DeGVR method
/// (Density-extrapolation Global Variance Reduction, Pan et al. 2023).
///
/// DeGVR builds an importance map for a deep-penetration problem without an
/// iterative bootstrap. It reduces all material densities so particles reach
/// the whole mesh, runs a low-density "fiducial" fixed-source pass (density
/// original / `density_reduction`) and a half-reduction "asymptotic" pass
/// (density original / (`density_reduction` / 2), using the fiducial
/// windows), then extrapolates the two flux fields back to the original
/// density per voxel and energy group (`G = F * (H / F)^(N - 1)`, with
/// `N = density_reduction`) to obtain the approximate flux the final windows
/// are built from. Passed to [`crate::model::Model::generate_weight_windows`],
/// which returns one [`WeightWindowBounds`] per requested particle type (in
/// `particles` order).
///
/// Requesting several particles (`particles = [Neutron, Photon]`) builds all
/// the windows from a *single* coupled pair of reduced-density passes: the
/// fiducial pass tallies one flux mesh per particle, and the asymptotic pass
/// applies every fiducial window at once. This is how a coupled neutron ->
/// secondary-photon (or N1S decay-photon) problem gets a neutron window and a
/// photon window from one generation, ready to apply together in production.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightWindowGeneratorDeGVR {
    /// Mesh the windows are generated on.
    pub mesh: RegularRectangularMesh,
    /// Energy group edges (eV), strictly ascending. `None` = a single group.
    pub energy_bins: Option<Vec<f64>>,
    /// Particle types to generate windows for (at least one, no duplicates).
    /// One [`WeightWindowBounds`] is produced per entry, in this order.
    pub particles: Vec<ParticleType>,
    /// Representative photon energy (eV) for the auto-N optical-depth ray-trace
    /// of a photon window. `None` (the default) means auto: the source energy
    /// when photons are emitted directly by a photon source, else a typical
    /// secondary / decay gamma energy (1 MeV). Only
    /// affects the auto `density_reduction` estimate, never bias; ignored when
    /// `density_reduction` is set or no photon window is requested.
    #[serde(default)]
    pub photon_energy: Option<f64>,
    /// Density-reduction factor `N`: the fiducial run uses `density / N` and
    /// the asymptotic run uses `density / (N / 2)`. `None` (the default) means
    /// auto: `N` is computed from a particle-free optical-depth ray-trace of the
    /// problem (source to deepest voxel), taking the max over requested
    /// particles so the fiducial is thin enough to seed every field. An explicit
    /// value overrides the auto estimate.
    #[serde(default)]
    pub density_reduction: Option<f64>,
    /// Upper/lower ratio of the generated windows. Default 5.
    #[serde(default = "default_ratio")]
    pub ratio: f64,
    /// Roulette survivor factor of the generated windows. Default 3.
    #[serde(default = "default_survival_factor")]
    pub survival_factor: f64,
    /// Maximum split of the generated windows. Default 10.
    #[serde(default = "default_max_split")]
    pub max_split: u32,
    /// Absolute weight floor of the generated windows. Default 1e-38.
    #[serde(default = "default_weight_floor")]
    pub weight_floor: f64,
    /// Choose the energy groups during generation instead of taking
    /// `energy_bins` (which must then be `None`). Both passes score each
    /// particle's flux in [`Self::fine_energy_bins`]; after the extrapolation,
    /// adjacent groups whose windows agree within `ratio` everywhere are
    /// merged ([`Self::merge_energy_groups`]), and the returned windows use
    /// the merged groups, which can differ per particle.
    #[serde(default)]
    pub auto_energy_groups: bool,
    /// Ids of the cells the windows should serve. Empty (the default) makes
    /// global windows, which spread the effort to reach every voxel evenly.
    /// With targets, generation instead finds the corridor of voxels that
    /// carries particles from the source to the targets, and raises the
    /// windows outside it so the effort goes along it (see
    /// `Model::generate_weight_windows`).
    #[serde(default)]
    pub targets: Vec<u32>,
    /// Build global windows from forward importances rather than from the
    /// extrapolated flux: after the two passes, one more at full density,
    /// under the flux-based windows of one group, credits every track's
    /// contribution to every voxel's flux, weighted by the inverse of that
    /// voxel's extrapolated flux (FW-CADIS's global objective), to the window
    /// bins it and its ancestors entered; each bin's window is the inverse of
    /// its importance (see `Model::generate_weight_windows`). Default false.
    #[serde(default)]
    pub importance: bool,
}

/// How many times a voxel's own log ratio counts in the smoothing of
/// [`WeightWindowGeneratorDeGVR::extrapolate_smoothed`], against once for each
/// of its 26 neighbours: as much as all of them together. Over the benchmark
/// suite in `tools/vr_suite`, a voxel counting once gained most on average
/// (1.18x) but cost 21% on 40 cm voxels, where the neighbours' average spans
/// a shield's face; counting 26 times it gained 1.10x and cost nothing in any
/// case.
pub const SMOOTHING_OWN_WEIGHT: f64 = 26.0;

/// The smallest variance of a voxel's log ratio the smoothing of
/// [`WeightWindowGeneratorDeGVR::extrapolate_smoothed`] weights it by: a voxel
/// the passes resolved to 0.1% does not outweigh its neighbours a
/// million-fold.
pub const SMOOTHING_MIN_VARIANCE: f64 = 1.0e-6;

/// The most a local generation's corridor mask raises a window: far enough
/// that a particle wandering off the corridor is almost surely rouletted,
/// short of making its rare survivors carry absurd weights.
pub const LOCAL_MASK_CAP: f64 = 1.0e4;

/// Fine groups per decade the fiducial pass of an automatic grouping scores.
pub const AUTO_GROUPS_PER_DECADE: usize = 2;

/// The most two passes' fluxes in a bin may differ, as a ratio, and still be
/// the same flux. Where only particles that have not collided go (a void beside
/// a shield), both passes fly the same tracks and score the same flux but for
/// its last bits, which depend on the order the threads added it in.
const SAME_FLUX: f64 = 1.0 + 1e-9;

/// A group's windows in a voxel take the shape of its own extrapolated flux
/// only below this relative error of it, and the single-group windows above.
/// The extrapolation raises each group's ratio of the two passes' flux to the
/// power `N - 1`, so a few percent of noise in a group few histories reach
/// becomes a window off by orders of magnitude: on a coupled steel and
/// concrete shield, generated in 40 s on 4 threads, adjacent photon
/// groups' windows sat up to 1e10 times apart, and the importance pass
/// run under them split nearly every history to the budget. The flux of
/// every group summed is resolved further than any one group's.
pub const GROUP_WINDOW_MAX_RELATIVE_ERROR: f64 = 1.0;

/// A fine group's window in a voxel takes part in merging only below this
/// relative error of its extrapolated flux: one that few histories reached
/// says nothing about the window's shape, and its noise would keep apart
/// groups that agree.
pub const AUTO_GROUPS_MAX_RELATIVE_ERROR: f64 = 0.3;

/// Energy-dependent windows' field (see
/// [`WeightWindowGeneratorDeGVR::aligned_field`]), flat over (group, voxel).
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedField {
    /// The flux the windows are built from.
    pub flux: Vec<f64>,
    /// Whether a bin takes its group's own shape, rather than the
    /// single-group windows.
    pub own: Vec<bool>,
    /// The relative error of each bin's flux.
    pub relative_error: Vec<f64>,
}

impl WeightWindowGeneratorDeGVR {
    /// The fine energy groups (eV) an automatic grouping scores `particle`'s
    /// fiducial flux in: [`AUTO_GROUPS_PER_DECADE`] log-spaced groups per
    /// decade from 1e-5 eV (neutrons) or 1 eV (photons) up to 1 GeV, so every
    /// energy a particle can have falls in a group, as a window has no bound
    /// outside its groups. Groups nothing reaches are merged away.
    pub fn fine_energy_bins(particle: ParticleType) -> Vec<f64> {
        let low_decade: i32 = match particle {
            ParticleType::Neutron => -5,
            ParticleType::Photon => 0,
        };
        let high_decade: i32 = 9;
        let per = AUTO_GROUPS_PER_DECADE as i32;
        (low_decade * per..=high_decade * per)
            .map(|k| 10f64.powf(f64::from(k) / f64::from(per)))
            .collect()
    }

    /// The groups windows from forward importances (`importance`) with an
    /// automatic grouping estimate `particle`'s importance in, before merging
    /// those that agree: about one group per decade or two, from 1e-5 eV
    /// (neutrons; 1 eV for photons) to 1 GeV. The fine groups of
    /// [`Self::fine_energy_bins`] leave too few scores in each bin for an
    /// importance; over the benchmark suite in `tools/vr_suite`, importances in
    /// these groups gained 3.6x on one group of flux-based windows, and
    /// merged from the fine groups as little as 1.0x.
    pub fn importance_energy_bins(particle: ParticleType) -> Vec<f64> {
        match particle {
            ParticleType::Neutron => vec![1e-5, 1.0, 1e3, 1e5, 1e6, 1e7, 1e9],
            ParticleType::Photon => vec![1.0, 3e4, 1e5, 3e5, 1e6, 1e9],
        }
    }

    /// `bins` with every edge of `kept` that falls strictly inside them
    /// added: the automatic groups get the energy edges of the model's
    /// tallies, so a tally's threshold (fast flux above 1 MeV, say) is a
    /// group edge its windows can follow.
    pub fn with_kept_edges(mut bins: Vec<f64>, kept: &[f64]) -> Vec<f64> {
        let (Some(&low), Some(&high)) = (bins.first(), bins.last()) else {
            return bins;
        };
        for &e in kept {
            if e > low && e < high && !Self::is_kept(e, &bins) {
                bins.push(e);
            }
        }
        bins.sort_by(f64::total_cmp);
        bins
    }

    /// Whether `edge` is one of `kept`, to rounding.
    pub fn is_kept(edge: f64, kept: &[f64]) -> bool {
        kept.iter()
            .any(|&k| (k - edge).abs() <= 1e-9 * k.abs().max(edge.abs()))
    }

    /// This generator with explicit `energy_bins` and no automatic grouping.
    pub fn with_energy_bins(&self, energy_bins: Option<Vec<f64>>) -> Self {
        Self {
            energy_bins,
            auto_energy_groups: false,
            targets: Vec::new(),
            importance: false,
            ..self.clone()
        }
    }

    /// Merge adjacent groups of an aligned field (see
    /// [`Self::aligned_field`]) over the groups `bins` edges, returning the
    /// edges of the merged groups (always starting at `bins[0]` and ending
    /// at the last edge, so the merged groups cover what the fine ones did).
    ///
    /// Groups are joined from the lowest energy up while, in every voxel
    /// where each takes its own shape (rather than the single-group window)
    /// with a relative error below [`AUTO_GROUPS_MAX_RELATIVE_ERROR`], the
    /// largest and smallest window of the joined groups are within `ratio`
    /// of each other: one window for them all is then within a window width
    /// of each group's own. A group whose own shape is nowhere reliable
    /// takes the single-group window everywhere and joins its neighbours.
    /// No group is joined across an edge of `kept`.
    pub fn merge_energy_groups(
        &self,
        bins: &[f64],
        aligned: &AlignedField,
        kept: &[f64],
    ) -> Vec<f64> {
        let nv = self.mesh.num_voxels();
        let ng = bins.len().saturating_sub(1);
        let mut edges = vec![bins[0]];
        let mut lo = vec![f64::INFINITY; nv];
        let mut hi = vec![0.0_f64; nv];
        for (g, &edge) in bins.iter().enumerate().take(ng) {
            let base = g * nv;
            let reliable = |v: usize| {
                let r = aligned.relative_error[base + v];
                aligned.own[base + v]
                    && aligned.flux[base + v] > 0.0
                    && r.is_finite()
                    && r < AUTO_GROUPS_MAX_RELATIVE_ERROR
            };
            let w = |v: usize| aligned.flux[base + v];
            // A kept edge (a tally's) always starts a group.
            let fits = !(g > 0 && Self::is_kept(edge, kept))
                && (0..nv).all(|v| {
                    !reliable(v) || hi[v] == 0.0 || hi[v].max(w(v)) <= self.ratio * lo[v].min(w(v))
                });
            if !fits {
                edges.push(edge);
                lo.fill(f64::INFINITY);
                hi.fill(0.0);
            }
            for v in (0..nv).filter(|&v| reliable(v)) {
                lo[v] = lo[v].min(w(v));
                hi[v] = hi[v].max(w(v));
            }
        }
        edges.push(bins[ng]);
        edges
    }

    /// Energy-dependent windows' field, from the passes' fluxes over this
    /// generator's groups (fiducial `fiducial`, asymptotic `asymptotic` and
    /// their relative errors, flat over (group, voxel)) and the single-group
    /// extrapolated flux `single` (per voxel, the groups' fluxes summed
    /// before extrapolating) with its relative error.
    ///
    /// Each group's windows are its own extrapolated flux where the
    /// extrapolation is in its attenuation regime, the asymptotic flux no
    /// higher than the fiducial one, and resolved, its relative error below
    /// [`GROUP_WINDOW_MAX_RELATIVE_ERROR`]; elsewhere they are the
    /// single-group windows. Particles slowed down by collisions (thermal
    /// and epithermal neutrons, at about 4 to 20 times the fiducial flux in
    /// the asymptotic pass) grow with density rather than fall, and raising
    /// that growth to the power `N - 1` makes nonsense of their shape; a
    /// group few histories reached says nothing about its shape. Each
    /// group's own shape is scaled to agree, on a flux-weighted log average
    /// over the voxels it is used in, with the single-group windows, so a
    /// particle changing group is not split or rouletted on average: groups
    /// scaled each to its own peak sat ten to a hundred times apart deep in
    /// a shield, and every neutron slowing down there was rouletted.
    #[allow(clippy::too_many_arguments)]
    pub fn aligned_field(
        &self,
        fiducial: &[f64],
        asymptotic: &[f64],
        fiducial_error: &[f64],
        asymptotic_error: &[f64],
        n: f64,
        single: &[f64],
        single_error: &[f64],
    ) -> AlignedField {
        let nv = self.mesh.num_voxels();
        let ng = self.n_groups();
        let g_all = self.extrapolate(fiducial, asymptotic, n);
        let e_all = Self::extrapolation_relative_error(&g_all, fiducial_error, asymptotic_error, n);
        let mut flux = vec![0.0; ng * nv];
        let mut own = vec![false; ng * nv];
        let mut relative_error = vec![f64::NAN; ng * nv];
        for g in 0..ng {
            let base = g * nv;
            let uses_own = |v: usize| {
                g_all[base + v] > 0.0
                    && single[v] > 0.0
                    && asymptotic[base + v] <= SAME_FLUX * fiducial[base + v]
                    && e_all[base + v] < GROUP_WINDOW_MAX_RELATIVE_ERROR
            };
            let (mut sum_w, mut sum) = (0.0, 0.0);
            for v in (0..nv).filter(|&v| uses_own(v)) {
                let x = g_all[base + v];
                sum_w += x;
                sum += x * (single[v].ln() - x.ln());
            }
            let k = if sum_w > 0.0 {
                (sum / sum_w).exp()
            } else {
                1.0
            };
            for v in 0..nv {
                if sum_w > 0.0 && uses_own(v) {
                    flux[base + v] = k * g_all[base + v];
                    own[base + v] = true;
                    relative_error[base + v] = e_all[base + v];
                } else {
                    flux[base + v] = single[v];
                    relative_error[base + v] = single_error[v];
                }
            }
        }
        AlignedField {
            flux,
            own,
            relative_error,
        }
    }

    /// Sum a fine flux field (flat over (group, voxel) for the groups `bins`
    /// edges) into the groups `merged` edges, which must be a subset of
    /// `bins` with the same end points.
    pub fn collapse_groups(&self, bins: &[f64], flux: &[f64], merged: &[f64]) -> Vec<f64> {
        let nv = self.mesh.num_voxels();
        let mut out = vec![0.0; (merged.len() - 1) * nv];
        let mut m = 0;
        for g in 0..bins.len() - 1 {
            while m + 2 < merged.len() && bins[g] >= merged[m + 1] {
                m += 1;
            }
            for v in 0..nv {
                out[m * nv + v] += flux[g * nv + v];
            }
        }
        out
    }

    /// Number of energy groups (`energy_bins.len() - 1`, or 1 when there is
    /// no energy binning).
    pub fn n_groups(&self) -> usize {
        self.energy_bins
            .as_ref()
            .map(|b| b.len().saturating_sub(1))
            .unwrap_or(1)
            .max(1)
    }

    /// Auto density-reduction factor from an estimated optical depth `tau`:
    /// `N = max(DEGVR_N_MIN, tau / DEGVR_TAU_TARGET)`. `N` is continuous: the
    /// density scaling (`density / N`, `density / (N/2)`) and the extrapolation
    /// exponent (`N - 1`) are all smooth in `N`, so there is no reason to round
    /// to an integer. An explicit `density_reduction` may go down to 2, which
    /// puts the asymptotic pass at full density.
    pub fn n_from_tau(tau: f64) -> f64 {
        (tau / DEGVR_TAU_TARGET).max(DEGVR_N_MIN)
    }

    /// Validate the generator parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.particles.is_empty() {
            return Err(
                "WeightWindowGeneratorDeGVR requires at least one particle type".to_string(),
            );
        }
        if !self.targets.is_empty() {
            if self.particles.len() > 1
                && self.particles[..] != [ParticleType::Neutron, ParticleType::Photon]
            {
                return Err(
                    "targets= makes windows for one particle, or for a coupled run's neutrons \
                     and photons: give particle= \"neutron\", \"photon\" or \
                     [\"neutron\", \"photon\"]"
                        .to_string(),
                );
            }
            if self.auto_energy_groups {
                return Err(
                    "targets= does not yet choose energy groups: give energy_bins".to_string(),
                );
            }
            if self.importance {
                return Err(
                    "importance= makes global windows; targets= makes local ones, a coupled \
                     run's from forward importances already"
                        .to_string(),
                );
            }
        }
        for (i, p) in self.particles.iter().enumerate() {
            if self.particles[..i].contains(p) {
                return Err(format!(
                    "WeightWindowGeneratorDeGVR particles must be unique (got {p:?} twice)"
                ));
            }
        }
        if let Some(e) = self.photon_energy
            && !(e > 0.0 && e.is_finite())
        {
            return Err(format!(
                "WeightWindowGeneratorDeGVR requires photon_energy > 0 (got {e})"
            ));
        }
        if let Some(n) = self.density_reduction
            && n < 2.0
        {
            return Err(format!(
                "WeightWindowGeneratorDeGVR requires density_reduction >= 2 (got {n})"
            ));
        }
        if self.ratio <= 1.0 {
            return Err(format!(
                "WeightWindowGeneratorDeGVR requires ratio > 1 (got {})",
                self.ratio
            ));
        }
        if self.survival_factor <= 1.0 {
            return Err(format!(
                "WeightWindowGeneratorDeGVR requires survival_factor > 1 (got {})",
                self.survival_factor
            ));
        }
        if self.max_split < 1 {
            return Err("WeightWindowGeneratorDeGVR requires max_split >= 1".to_string());
        }
        if !(self.weight_floor > 0.0 && self.weight_floor <= 1.0) {
            return Err(format!(
                "WeightWindowGeneratorDeGVR requires 0 < weight_floor <= 1 (got {})",
                self.weight_floor
            ));
        }
        if let Some(bins) = &self.energy_bins {
            if self.auto_energy_groups {
                return Err(
                    "energy_bins='auto' chooses the groups, so no group edges can be given too"
                        .to_string(),
                );
            }
            if bins.len() < 2 {
                return Err("energy_bins requires at least 2 edges".to_string());
            }
            if bins.windows(2).any(|w| w[1] <= w[0]) {
                return Err("energy_bins must be strictly ascending".to_string());
            }
        }
        Ok(())
    }

    /// Build a [`WeightWindowBounds`] from a per-(group, voxel) flux field
    /// (flat, indexed `group * num_voxels + voxel`). Normalized per energy
    /// group so the peak-flux voxel gets a survival weight of 1.0 (matching a
    /// unit source birth weight, since source biasing is not applied): `lower
    /// = flux / (survival_factor * group_max)`, `upper = ratio * lower`. A
    /// voxel with non-positive/non-finite flux, or in an all-zero group, gets
    /// the negative "no window" sentinel. `particle` is the particle type the
    /// returned window applies to (one of `self.particles`). Generation then
    /// scales the windows to the source with
    /// [`WeightWindowBounds::normalise_at_births`].
    pub fn build_bounds(&self, flux: &[f64], particle: ParticleType) -> WeightWindowBounds {
        let nv = self.mesh.num_voxels();
        let ng = self.n_groups();
        let mut lower = vec![-1.0; ng * nv];
        let mut upper = vec![-1.0; ng * nv];
        for g in 0..ng {
            let base = g * nv;
            let group_max = flux[base..base + nv]
                .iter()
                .copied()
                .filter(|f| f.is_finite())
                .fold(0.0_f64, f64::max);
            if group_max <= 0.0 {
                continue;
            }
            let scale = 1.0 / (self.survival_factor * group_max);
            for v in 0..nv {
                let f = flux[base + v];
                if f > 0.0 && f.is_finite() {
                    let lo = f * scale;
                    lower[base + v] = lo;
                    upper[base + v] = self.ratio * lo;
                }
            }
        }
        WeightWindowBounds {
            mesh: self.mesh.clone(),
            particle,
            energy_bins: self.energy_bins.clone(),
            lower_bounds: lower,
            upper_bounds: upper,
            survival_factor: self.survival_factor,
            max_split: self.max_split,
            weight_floor: self.weight_floor,
            checks: None,
            crossing_factor: DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        }
    }

    /// [`Self::build_bounds`] with every group scaled to one `peak` flux
    /// rather than each to its own: the windows of an aligned field (see
    /// [`Self::aligned_field`]), whose groups share the single-group
    /// windows' scale.
    pub fn build_bounds_at_peak(
        &self,
        flux: &[f64],
        peak: f64,
        particle: ParticleType,
    ) -> WeightWindowBounds {
        let mut w = self.build_bounds(flux, particle);
        if !(peak > 0.0 && peak.is_finite()) {
            return w;
        }
        for (b, (lower, upper)) in w
            .lower_bounds
            .iter_mut()
            .zip(w.upper_bounds.iter_mut())
            .enumerate()
        {
            let f = flux[b];
            if *lower >= 0.0 && f > 0.0 && f.is_finite() {
                *lower = f / (self.survival_factor * peak);
                *upper = self.ratio * *lower;
            }
        }
        w
    }

    /// Relative error of each extrapolated bin of [`Self::extrapolate`], from
    /// the relative errors `fiducial` and `asymptotic` of the two passes'
    /// fields: `ln G = (2 - N) ln F + (N - 1) ln H`, so to first order
    /// `r_G = sqrt(((N - 2) r_F)^2 + ((N - 1) r_H)^2)`. The extrapolation
    /// multiplies the passes' noise by about N, which is why a voxel the
    /// passes resolved to 5% can carry a window uncertain by half. NaN where
    /// the field is 0 (no window).
    pub fn extrapolation_relative_error(
        extrapolated: &[f64],
        fiducial: &[f64],
        asymptotic: &[f64],
        n: f64,
    ) -> Vec<f64> {
        extrapolated
            .iter()
            .zip(fiducial.iter().zip(asymptotic))
            .map(|(&g, (&rf, &rh))| {
                if g > 0.0 {
                    (((n - 2.0) * rf).powi(2) + ((n - 1.0) * rh).powi(2)).sqrt()
                } else {
                    f64::NAN
                }
            })
            .collect()
    }

    /// [`Self::collapse_groups`] for the relative errors `relative_error` of
    /// the fine field `flux`: the relative error of each merged group's sum,
    /// the fine groups' errors added in quadrature, weighted by their flux.
    /// NaN where the merged flux is 0.
    pub fn collapse_relative_errors(
        &self,
        bins: &[f64],
        flux: &[f64],
        relative_error: &[f64],
        merged: &[f64],
    ) -> Vec<f64> {
        let nv = self.mesh.num_voxels();
        let n_out = (merged.len() - 1) * nv;
        let (mut sum, mut var) = (vec![0.0; n_out], vec![0.0; n_out]);
        let mut m = 0;
        for g in 0..bins.len() - 1 {
            while m + 2 < merged.len() && bins[g] >= merged[m + 1] {
                m += 1;
            }
            for v in 0..nv {
                let (f, r) = (flux[g * nv + v], relative_error[g * nv + v]);
                if f > 0.0 {
                    sum[m * nv + v] += f;
                    var[m * nv + v] += (f * r).powi(2);
                }
            }
        }
        sum.iter()
            .zip(&var)
            .map(|(&s, &v)| if s > 0.0 { v.sqrt() / s } else { f64::NAN })
            .collect()
    }

    /// The corridor mask of local generation, per voxel: 1 inside the
    /// corridor, and outside it the square of the shortfall, how many times
    /// the voxel's contributon falls short of the corridor's smallest, capped
    /// at [`LOCAL_MASK_CAP`]. The contributon of a voxel is its forward flux
    /// (summed over the `ng` groups of `forward`) times its reverse flux
    /// (`reverse`, summed likewise); the corridor is the fewest voxels that
    /// hold half the total. Returns the mask, the corridor's voxel count and
    /// the count of voxels both fluxes scored.
    pub fn corridor_mask(
        forward: &[f64],
        reverse: &[f64],
        ng: usize,
        nv: usize,
    ) -> (Vec<f64>, usize, usize) {
        let sum_groups = |flux: &[f64], v: usize| -> f64 {
            (0..ng)
                .map(|g| flux.get(g * nv + v).copied().unwrap_or(0.0).max(0.0))
                .sum()
        };
        let contributon: Vec<f64> = (0..nv)
            .map(|v| sum_groups(forward, v) * sum_groups(reverse, v))
            .collect();
        let total: f64 = contributon.iter().sum();
        let scored = contributon.iter().filter(|&&c| c > 0.0).count();
        if total.is_nan() || total <= 0.0 {
            // Nothing joins the source to the targets yet: no mask.
            return (vec![1.0; nv], 0, scored);
        }
        let mut order: Vec<usize> = (0..nv).filter(|&v| contributon[v] > 0.0).collect();
        order.sort_by(|&a, &b| contributon[b].total_cmp(&contributon[a]));
        let mut held = 0.0;
        let mut corridor = 0;
        let mut threshold = 0.0;
        for &v in &order {
            held += contributon[v];
            corridor += 1;
            threshold = contributon[v];
            if held >= 0.5 * total {
                break;
            }
        }
        let mask = contributon
            .iter()
            .map(|&c| {
                if c >= threshold {
                    1.0
                } else if c > 0.0 {
                    ((threshold / c).powi(2)).min(LOCAL_MASK_CAP)
                } else {
                    LOCAL_MASK_CAP
                }
            })
            .collect();
        (mask, corridor, scored)
    }

    /// [`Self::extrapolate`] with each voxel's log ratio `ln(H / F)`
    /// smoothed before it is raised to the power `N - 1`, and the relative
    /// error of the result.
    ///
    /// A voxel's ratio is replaced, group by group, by the average of the
    /// ratios of itself and its 26 neighbours, each weighted by the inverse of
    /// its variance (`r_F^2 + r_H^2`, from the passes' relative errors), the
    /// voxel's own counting [`SMOOTHING_OWN_WEIGHT`] times: a voxel few
    /// histories reached takes its neighbours' ratio rather than its own
    /// noise, raised `N - 1`-fold, while a resolved one keeps its own, as it
    /// must at a shield's face, where the ratio steps. The extrapolation multiplies the
    /// passes' noise by about `N`; the window of a voxel the passes resolved
    /// stays almost as it was. The error is
    /// `sqrt(r_F^2 + (N - 1)^2 / sum of the weights)`. A voxel without both
    /// fluxes gets 0 (no window) and a NaN error.
    pub fn extrapolate_smoothed(
        &self,
        fiducial: &[f64],
        asymptotic: &[f64],
        fiducial_error: &[f64],
        asymptotic_error: &[f64],
        n: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let [nx, ny, nz] = self.mesh.shape();
        let nv = nx * ny * nz;
        let len = fiducial.len();
        let usable = |b: usize| {
            let (f, h) = (fiducial[b], asymptotic[b]);
            f > 0.0 && h > 0.0 && f.is_finite() && h.is_finite()
        };
        let ln_ratio: Vec<f64> = (0..len)
            .map(|b| {
                if usable(b) {
                    (asymptotic[b] / fiducial[b]).ln()
                } else {
                    0.0
                }
            })
            .collect();
        let weight: Vec<f64> = (0..len)
            .map(|b| {
                if !usable(b) {
                    return 0.0;
                }
                let rf = fiducial_error.get(b).copied().unwrap_or(f64::NAN);
                let rh = asymptotic_error.get(b).copied().unwrap_or(f64::NAN);
                let var = rf * rf + rh * rh;
                if var.is_finite() {
                    1.0 / var.max(SMOOTHING_MIN_VARIANCE)
                } else {
                    0.0
                }
            })
            .collect();
        let mut flux = vec![0.0; len];
        let mut error = vec![f64::NAN; len];
        for b in 0..len {
            if !usable(b) {
                continue;
            }
            let (base, v) = (b - b % nv, b % nv);
            let (ix, iy, iz) = (v % nx, (v / nx) % ny, v / (nx * ny));
            let (mut sum, mut sum_w) = (0.0, 0.0);
            for z in iz.saturating_sub(1)..=(iz + 1).min(nz - 1) {
                for y in iy.saturating_sub(1)..=(iy + 1).min(ny - 1) {
                    for x in ix.saturating_sub(1)..=(ix + 1).min(nx - 1) {
                        let u = base + (z * ny + y) * nx + x;
                        sum += weight[u] * ln_ratio[u];
                        sum_w += weight[u];
                    }
                }
            }
            // The voxel itself was in the sum once.
            let extra = (SMOOTHING_OWN_WEIGHT - 1.0) * weight[b];
            sum += extra * ln_ratio[b];
            sum_w += extra;
            let l = if sum_w > 0.0 {
                sum / sum_w
            } else {
                ln_ratio[b]
            };
            let g = (fiducial[b].ln() + (n - 1.0) * l).exp();
            if g.is_finite() && g > 0.0 {
                flux[b] = g;
                let rf = fiducial_error.get(b).copied().unwrap_or(f64::NAN);
                error[b] = if sum_w > 0.0 {
                    (rf * rf + (n - 1.0) * (n - 1.0) / sum_w).sqrt()
                } else {
                    f64::NAN
                };
            }
        }
        (flux, error)
    }

    /// Extrapolate the original-density flux from the DeGVR fiducial field `F`
    /// (density / N) and asymptotic field `H` (density / (N / 2)), per bin:
    /// `G = F * (H / F)^(N - 1)`, evaluated in log space. A bin with
    /// non-positive/non-finite `F`, `H`, or result is set to 0 (which yields a
    /// sentinel window in [`Self::build_bounds`], so the region is skipped rather
    /// than triggering a degenerate zero-width window).
    pub fn extrapolate(&self, fiducial: &[f64], asymptotic: &[f64], n: f64) -> Vec<f64> {
        fiducial
            .iter()
            .zip(asymptotic)
            .map(|(&f, &h)| {
                if f > 0.0 && h > 0.0 && f.is_finite() && h.is_finite() {
                    let ln_g = f.ln() + (n - 1.0) * (h.ln() - f.ln());
                    let g = ln_g.exp();
                    if g.is_finite() {
                        g
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// One variance-reduction technique's configuration. Future techniques
/// (weight windows, source biasing) are added as further variants.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum VarianceReduction {
    /// Survival biasing (implicit capture) + weight-cutoff Russian
    /// roulette.
    SurvivalBiasing(SurvivalBiasing),
    /// Mesh-based weight windows (split above `upper`, roulette below
    /// `lower`). Several entries are legal (for example per particle
    /// type).
    WeightWindowBounds(Box<WeightWindowBounds>),
    /// Weight windows made for a shutdown dose schedule
    /// ([`crate::shutdown_dose_windows::DoseWindows`]). Only
    /// [`crate::shutdown_dose::simulate_decay_photons`] runs under them: a
    /// decay photon's weight counts against them for its radionuclide's time
    /// corrections over the schedule, which no other run knows. Other runs
    /// refuse a model that carries them.
    DoseWindows(Box<crate::shutdown_dose_windows::DoseWindows>),
}

/// A `Vec<f64>` with infinite entries, as JSON can hold it: each infinite
/// entry as null.
pub(crate) mod infinite_as_null {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(values: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let held: Vec<Option<f64>> = values.iter().map(|&v| v.is_finite().then_some(v)).collect();
        held.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        read(d, f64::INFINITY)
    }

    pub(super) fn read<'de, D: Deserializer<'de>>(d: D, null: f64) -> Result<Vec<f64>, D::Error> {
        let held = Vec::<Option<f64>>::deserialize(d)?;
        Ok(held.into_iter().map(|v| v.unwrap_or(null)).collect())
    }
}

/// As [`infinite_as_null`], for the NaN standard deviations of one history.
pub(crate) mod nan_as_null {
    pub use super::infinite_as_null::serialize;

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        super::infinite_as_null::read(d, f64::NAN)
    }
}

/// How saved windows were made: the DeGVR report, and which of its particle
/// fields the windows are.
pub type Generation = (crate::model::DeGVRReport, usize);

/// The schema metadata key holding everything about saved windows but their
/// bounds, as JSON.
const SAVED_WINDOWS_KEY: &str = "yamc.weight_windows";

/// The Arrow column holding the generation's per-bin window relative errors.
const WINDOW_ERROR_COLUMN: &str = "window_relative_error";

/// Everything about saved windows but their bounds.
#[derive(serde::Serialize, serde::Deserialize)]
struct SavedWindows {
    mesh: RegularRectangularMesh,
    particle: ParticleType,
    energy_bins: Option<Vec<f64>>,
    survival_factor: f64,
    max_split: u32,
    weight_floor: f64,
    generation: Option<Generation>,
    #[serde(default)]
    checks: Option<WindowChecks>,
    #[serde(default = "default_crossing_factor")]
    crossing_factor: f64,
    #[serde(default)]
    interpolated: bool,
    #[serde(default = "default_scatter_aim")]
    scatter_aim: bool,
}

/// The Arrow columns holding direction-dependent windows' lobes (see
/// [`WeightWindowBounds::direction_lobes`]): a bin without one has a
/// concentration of 0.
const LOBE_COLUMNS: [&str; 6] = [
    "lobe_mean_x",
    "lobe_mean_y",
    "lobe_mean_z",
    "lobe_concentration",
    "lobe_scale",
    "lobe_share",
];

impl WeightWindowBounds {
    /// The windows, and how they were made, as an Arrow IPC file: one row per
    /// `(group, voxel)` with its `lower_bound` and `upper_bound`, in the
    /// windows' own order, and the rest as JSON in the schema metadata.
    pub fn to_arrow_bytes(&self, generation: Option<&Generation>) -> Result<Vec<u8>, String> {
        use arrow_array::{ArrayRef, Float64Array, RecordBatch};
        use arrow_schema::{DataType, Field, Schema};
        let saved = SavedWindows {
            mesh: self.mesh.clone(),
            particle: self.particle,
            energy_bins: self.energy_bins.clone(),
            survival_factor: self.survival_factor,
            max_split: self.max_split,
            weight_floor: self.weight_floor,
            generation: generation.cloned(),
            checks: self.checks,
            crossing_factor: self.crossing_factor,
            interpolated: self.interpolated,
            scatter_aim: self.scatter_aim,
        };
        let json = serde_json::to_string(&saved).map_err(|e| e.to_string())?;
        // The generation's per-bin window errors for these windows, as a
        // column of their own: an array the size of the bounds has no place in
        // the JSON metadata.
        let window_error = generation
            .and_then(|(report, i)| report.window_relative_error.get(*i))
            .filter(|e| e.len() == self.lower_bounds.len());
        let mut fields = vec![
            Field::new("lower_bound", DataType::Float64, false),
            Field::new("upper_bound", DataType::Float64, false),
        ];
        let mut columns: Vec<ArrayRef> = vec![
            std::sync::Arc::new(Float64Array::from(self.lower_bounds.clone())),
            std::sync::Arc::new(Float64Array::from(self.upper_bounds.clone())),
        ];
        if let Some(e) = window_error {
            fields.push(Field::new(WINDOW_ERROR_COLUMN, DataType::Float64, false));
            columns.push(std::sync::Arc::new(Float64Array::from(e.clone())));
        }
        if let Some(lobes) = &self.direction_lobes {
            let column = |f: &dyn Fn(&DirectionLobe) -> f64| -> Vec<f64> {
                lobes.iter().map(|l| l.as_ref().map_or(0.0, f)).collect()
            };
            let values = [
                column(&|l| l.mean[0]),
                column(&|l| l.mean[1]),
                column(&|l| l.mean[2]),
                column(&|l| l.concentration),
                column(&|l| l.scale),
                column(&|l| l.share),
            ];
            for (name, v) in LOBE_COLUMNS.iter().zip(values) {
                fields.push(Field::new(*name, DataType::Float64, false));
                columns.push(std::sync::Arc::new(Float64Array::from(v)));
            }
        }
        let schema = std::sync::Arc::new(Schema::new_with_metadata(
            fields,
            std::collections::HashMap::from([(SAVED_WINDOWS_KEY.to_string(), json)]),
        ));
        let batch = RecordBatch::try_new(schema.clone(), columns).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        let mut writer = arrow_ipc::writer::FileWriter::try_new(&mut bytes, &schema)
            .map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
        drop(writer);
        Ok(bytes)
    }

    /// Read windows [`Self::to_arrow_bytes`] wrote, and how they were made.
    pub fn from_arrow_bytes(bytes: &[u8]) -> Result<(Self, Option<Generation>), String> {
        use arrow_array::{Array, Float64Array};
        let reader = arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(bytes), None)
            .map_err(|e| format!("not an Arrow IPC file: {e}"))?;
        let json = reader
            .schema()
            .metadata()
            .get(SAVED_WINDOWS_KEY)
            .cloned()
            .ok_or("the Arrow file holds no weight windows")?;
        let saved: SavedWindows =
            serde_json::from_str(&json).map_err(|e| format!("unreadable weight windows: {e}"))?;
        let (mut lower_bounds, mut upper_bounds) = (Vec::new(), Vec::new());
        let mut window_error: Option<Vec<f64>> = None;
        let mut lobe_columns: Option<[Vec<f64>; 6]> = None;
        let mut lobe_found = [false; LOBE_COLUMNS.len()];
        for batch in reader {
            let batch = batch.map_err(|e| e.to_string())?;
            for (d, name) in LOBE_COLUMNS.iter().enumerate() {
                if let Some(column) = batch
                    .column_by_name(name)
                    .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                {
                    lobe_found[d] = true;
                    lobe_columns.get_or_insert_with(Default::default)[d]
                        .extend(column.values().iter().take(column.len()));
                }
            }
            if let Some(column) = batch
                .column_by_name(WINDOW_ERROR_COLUMN)
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
            {
                window_error
                    .get_or_insert_with(Vec::new)
                    .extend(column.values().iter().take(column.len()));
            }
            for (name, out) in [
                ("lower_bound", &mut lower_bounds),
                ("upper_bound", &mut upper_bounds),
            ] {
                let column = batch
                    .column_by_name(name)
                    .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                    .ok_or_else(|| format!("the weight windows have no {name} column"))?;
                out.extend(column.values().iter().take(column.len()));
            }
        }
        if let (Some(_), Some(d)) = (&lobe_columns, lobe_found.iter().position(|&f| !f)) {
            return Err(format!(
                "the weight windows' direction lobes have no {} column: they were written before \
                 lobes carried their share of the importance; generate the windows again",
                LOBE_COLUMNS[d]
            ));
        }
        let windows = Self {
            mesh: saved.mesh,
            particle: saved.particle,
            energy_bins: saved.energy_bins,
            lower_bounds,
            upper_bounds,
            survival_factor: saved.survival_factor,
            max_split: saved.max_split,
            weight_floor: saved.weight_floor,
            checks: saved.checks,
            crossing_factor: saved.crossing_factor,
            interpolated: saved.interpolated,
            scatter_aim: saved.scatter_aim,
            direction_lobes: lobe_columns.map(|c| {
                let n = c.iter().map(Vec::len).min().unwrap_or(0);
                (0..n)
                    .map(|b| {
                        (c[3][b] > 0.0).then(|| DirectionLobe {
                            mean: [c[0][b], c[1][b], c[2][b]],
                            concentration: c[3][b],
                            scale: c[4][b],
                            share: c[5][b],
                        })
                    })
                    .collect()
            }),
        };
        windows.validate()?;
        let mut generation = saved.generation;
        if let (Some((report, i)), Some(e)) = (generation.as_mut(), window_error) {
            // Only this particle's errors were saved; the others stay empty.
            report.window_relative_error = vec![Vec::new(); *i + 1];
            report.window_relative_error[*i] = e;
        }
        Ok((windows, generation))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DirectionLobe, WeightWindowBounds, WeightWindowGeneratorDeGVR, AUTO_GROUPS_PER_DECADE,
        GROUP_WINDOW_MAX_RELATIVE_ERROR, LOBE_MAX_RAISE, LOBE_MAX_SHARE,
    };
    use yamc_particle::ParticleType;
    use yamc_tallies::RegularRectangularMesh;

    fn mesh_2x1x2() -> RegularRectangularMesh {
        // 4 voxels: nx=2, ny=1, nz=2 over [0,2] x [0,1] x [0,2].
        RegularRectangularMesh::try_new([0.0, 0.0, 0.0], [2.0, 1.0, 2.0], [2, 1, 2]).unwrap()
    }

    fn wwb(lower: Vec<f64>, upper: Vec<f64>, energy_bins: Option<Vec<f64>>) -> WeightWindowBounds {
        WeightWindowBounds {
            mesh: mesh_2x1x2(),
            particle: ParticleType::Neutron,
            energy_bins,
            lower_bounds: lower,
            upper_bounds: upper,
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        }
    }

    #[test]
    fn a_fingerprint_changes_with_anything_that_changes_what_the_windows_do() {
        let base = wwb(vec![0.1; 4], vec![0.5; 4], None);
        let fp = base.fingerprint();
        assert_eq!(fp.len(), 64);
        assert_eq!(base.clone().fingerprint(), fp);
        let mut bound = base.clone();
        bound.lower_bounds[2] = 0.2;
        let mut setting = base.clone();
        setting.max_split = 5;
        let mut particle = base.clone();
        particle.particle = ParticleType::Photon;
        let grouped = wwb(vec![0.1; 8], vec![0.5; 8], Some(vec![1e-5, 1e5, 2e7]));
        let mut lobed = base.clone();
        lobed.direction_lobes = Some(vec![
            Some(super::DirectionLobe {
                mean: [0.0, 0.0, 1.0],
                concentration: 10.0,
                scale: 2.0,
                share: 0.5,
            }),
            None,
            None,
            None,
        ]);
        for other in [bound, setting, particle, grouped, lobed] {
            assert_ne!(other.fingerprint(), fp);
        }
    }

    #[test]
    fn a_fingerprint_sees_every_bound_and_lobe_of_a_large_set() {
        // 3,000 bounds span three of the digest's 8 KiB buffers; a change in
        // the middle, in the last bound, or in one lobe's scale must show.
        let mesh = RegularRectangularMesh::try_new([0.0; 3], [1.0; 3], [10, 10, 30]).unwrap();
        let base = WeightWindowBounds {
            mesh,
            lower_bounds: (0..3000).map(|i| 1e-3 * (1.0 + i as f64)).collect(),
            upper_bounds: (0..3000).map(|i| 5e-3 * (1.0 + i as f64)).collect(),
            direction_lobes: Some(
                (0..3000)
                    .map(|i| {
                        (i % 7 == 0).then_some(super::DirectionLobe {
                            mean: [0.0, 0.0, 1.0],
                            concentration: 4.0,
                            scale: 1.5,
                            share: 0.7,
                        })
                    })
                    .collect(),
            ),
            ..wwb(vec![0.1; 4], vec![0.5; 4], None)
        };
        let fp = base.fingerprint();
        let mut middle = base.clone();
        middle.lower_bounds[1500] *= 1.0 + 1e-15;
        let mut last = base.clone();
        last.upper_bounds[2999] = 20.0;
        let mut lobe = base.clone();
        lobe.direction_lobes.as_mut().unwrap()[2996]
            .as_mut()
            .unwrap()
            .scale = 1.6;
        let mut unlobed = base.clone();
        unlobed.direction_lobes.as_mut().unwrap()[2996] = None;
        for other in [middle, last, lobe, unlobed] {
            assert_ne!(other.fingerprint(), fp);
        }
        // Outside a fingerprint the windows still serialize their numbers.
        let json = serde_json::to_string(&base).unwrap();
        let back: WeightWindowBounds = serde_json::from_str(&json).unwrap();
        assert_eq!(back, base);
        assert_eq!(back.fingerprint(), fp);
    }

    #[test]
    fn windows_a_few_last_bits_apart_snap_to_the_same_windows() {
        // Generated windows differ in their last bits with the order the
        // threads summed them in; snapped, they are one set of windows.
        let lobe = |mean: [f64; 3], concentration: f64, scale: f64| super::DirectionLobe {
            mean,
            concentration,
            scale,
            share: 0.5,
        };
        let mut a = WeightWindowBounds {
            direction_lobes: Some(vec![
                Some(lobe([0.48, 0.64, 0.6], 37.3, 2.71)),
                None,
                Some(lobe([1.0, 0.0, 0.0], 1000.0, 0.5)),
                None,
            ]),
            ..wwb(
                vec![0.37, -1.0, 2.9e-12, 1.0],
                vec![1.85, -1.0, 1.45e-11, 5.0],
                None,
            )
        };
        let mut b = a.clone();
        let nudge = |x: &mut f64| *x *= 1.0 + 3.0 * f64::EPSILON;
        b.lower_bounds
            .iter_mut()
            .filter(|x| **x > 0.0)
            .for_each(nudge);
        b.upper_bounds
            .iter_mut()
            .filter(|x| **x > 0.0)
            .for_each(nudge);
        for l in b.direction_lobes.iter_mut().flatten().flatten() {
            nudge(&mut l.concentration);
            nudge(&mut l.scale);
            l.mean = l.mean.map(|c| c * (1.0 - 2.0 * f64::EPSILON));
        }
        assert_ne!(a.fingerprint(), b.fingerprint());
        a.snap_to_grid();
        b.snap_to_grid();
        assert_eq!(a.fingerprint(), b.fingerprint());
        // The sentinel stays, and nothing moves by more than half a step.
        assert_eq!(a.lower_bounds[1], -1.0);
        for (snapped, raw) in a.lower_bounds.iter().zip([0.37, -1.0, 2.9e-12, 1.0]) {
            if raw > 0.0 {
                assert!((snapped / raw).ln().abs() <= 0.5 / super::WINDOW_GRID_STEPS + 1e-15);
            }
        }
        let first = a.direction_lobes.as_ref().unwrap()[0].as_ref().unwrap();
        let norm: f64 = first.mean.iter().map(|c| c * c).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-15);
        assert!((first.mean[2] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn validate_refuses_non_finite_and_zero_width_windows() {
        // A NaN or infinite bound, and a window whose upper bound is not above
        // its lower one, are refused; the -1 sentinel and a zero lower bound
        // are not.
        let nan = wwb(vec![f64::NAN, 0.1, 0.1, 0.1], vec![0.5; 4], None);
        assert!(nan.validate().unwrap_err().contains("finite"));
        let inf = wwb(vec![0.1; 4], vec![f64::INFINITY, 0.5, 0.5, 0.5], None);
        assert!(inf.validate().unwrap_err().contains("finite"));
        let flat = wwb(vec![0.1; 4], vec![0.5, 0.1, 0.5, 0.5], None);
        assert!(flat.validate().unwrap_err().contains("above"));
        let sentinel = wwb(vec![-1.0, 0.0, 0.1, 0.1], vec![-1.0, 0.5, 0.5, 0.5], None);
        assert!(sentinel.validate().is_ok());
    }

    #[test]
    fn clamp_isolated_windows_lowers_peaks_and_raises_deep_troughs() {
        // A 3x3x3 block of windows at 1 with a peak at 1e4 in the centre, a
        // deep trough at 1e-4 in the middle of one face and a shallow one at
        // 1e-2 in the middle of the opposite face. With a ratio of 10 the
        // peak comes down to 10 and the deep trough rises to 1e-3 (each
        // keeping its upper-to-lower ratio of 5), the shallow trough stays,
        // and a sentinel voxel is left out.
        let mesh = RegularRectangularMesh::try_new([0.0; 3], [3.0; 3], [3, 3, 3]).unwrap();
        let mut lower = vec![1.0; 27];
        let centre = 1 + 3 * (1 + 3);
        let deep = 1 + 3; // (1, 1, 0)
        let shallow = 1 + 3 * (1 + 3 * 2); // (1, 1, 2)
        lower[centre] = 1e4;
        lower[deep] = 1e-4;
        lower[shallow] = 1e-2;
        lower[0] = -1.0;
        let upper: Vec<f64> = lower
            .iter()
            .map(|&l| if l > 0.0 { 5.0 * l } else { -1.0 })
            .collect();
        let mut w = WeightWindowBounds {
            mesh,
            lower_bounds: lower,
            upper_bounds: upper,
            ..wwb(vec![], vec![], None)
        };
        assert_eq!(w.clamp_isolated_windows(10.0, &[]), (1, 1));
        assert!((w.lower_bounds[centre] - 10.0).abs() < 1e-9);
        assert!((w.upper_bounds[centre] - 50.0).abs() < 1e-9);
        assert!((w.lower_bounds[deep] - 1e-3).abs() < 1e-15);
        assert!((w.upper_bounds[deep] - 5e-3).abs() < 1e-15);
        assert_eq!(w.lower_bounds[shallow], 1e-2);
        assert_eq!(w.lower_bounds[0], -1.0);
        assert!(w.validate().is_ok());
        // Windows within those limits of their neighbours are not touched.
        assert_eq!(w.clamp_isolated_windows(10.0, &[]), (0, 0));
    }

    #[test]
    fn clamp_isolated_windows_keeps_the_windows_births_start_in() {
        // The same block with the deep trough where a neutron source sits:
        // the trough stays, while a photon born there (another particle's
        // windows) and the peak are no reason to keep anything else.
        let mesh = RegularRectangularMesh::try_new([0.0; 3], [3.0; 3], [3, 3, 3]).unwrap();
        let mut lower = vec![1.0; 27];
        let centre = 1 + 3 * (1 + 3);
        let deep = 1 + 3; // (1, 1, 0)
        lower[centre] = 1e4;
        lower[deep] = 1e-4;
        let upper: Vec<f64> = lower.iter().map(|&l| 5.0 * l).collect();
        let mut w = WeightWindowBounds {
            mesh,
            lower_bounds: lower,
            upper_bounds: upper,
            ..wwb(vec![], vec![], None)
        };
        let born = |position: [f64; 3], particle_type| {
            let mut p = yamc_particle::Particle::new(position, [1.0, 0.0, 0.0], 1e6);
            p.particle_type = particle_type;
            p
        };
        let source = born([1.5, 1.5, 0.5], ParticleType::Neutron);
        let photon = born([1.5, 1.5, 1.5], ParticleType::Photon);
        assert_eq!(w.clamp_isolated_windows(10.0, &[source, photon]), (1, 0));
        assert_eq!(w.lower_bounds[deep], 1e-4);
        assert!((w.lower_bounds[centre] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn validate_accepts_correct_sizes() {
        let w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        assert!(w.validate().is_ok());
        assert_eq!(w.num_voxels(), 4);
        assert_eq!(w.n_groups(), 1);
    }

    #[test]
    fn validate_rejects_wrong_length() {
        assert!(wwb(vec![0.1; 3], vec![0.5; 3], None).validate().is_err());
    }

    #[test]
    fn validate_rejects_bad_params() {
        let mut w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        w.survival_factor = 1.0; // must be > 1
        assert!(w.validate().is_err());

        let mut w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        w.weight_floor = 0.0; // must be in (0, 1]
        assert!(w.validate().is_err());

        let mut w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        w.weight_floor = 2.0;
        assert!(w.validate().is_err());

        // upper < lower on a non-sentinel voxel
        assert!(wwb(vec![0.5; 4], vec![0.1; 4], None).validate().is_err());
    }

    #[test]
    fn validate_energy_bins_must_ascend() {
        // 2 groups -> 8 bounds.
        let w = wwb(vec![0.1; 8], vec![0.5; 8], Some(vec![0.0, 1e6, 2e6]));
        assert!(w.validate().is_ok());
        assert_eq!(w.n_groups(), 2);
        assert!(wwb(vec![0.1; 8], vec![0.5; 8], Some(vec![0.0, 2e6, 1e6]))
            .validate()
            .is_err());
    }

    #[test]
    fn coverage_is_silent_when_the_mesh_covers_the_geometry() {
        let w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        let lo = w.mesh.lower_left();
        let hi = w.mesh.upper_right();
        // Exactly coincident, and strictly inside, both count as covered.
        let exact = yamc_geo::BoundingBox::new(lo, hi);
        let full = w.coverage_of(&exact);
        assert!(full.short_on.is_empty() && full.fraction == 1.0);
        let inside = yamc_geo::BoundingBox::new(
            [lo[0] + 0.1, lo[1] + 0.1, lo[2] + 0.1],
            [hi[0] - 0.1, hi[1] - 0.1, hi[2] - 0.1],
        );
        let full = w.coverage_of(&inside);
        assert!(full.short_on.is_empty() && full.fraction == 1.0);
    }

    #[test]
    fn coverage_names_the_axes_a_short_mesh_falls_off() {
        let w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        let lo = w.mesh.lower_left();
        let hi = w.mesh.upper_right();
        // Geometry twice the mesh on x alone: short on x, and half covered.
        let span_x = hi[0] - lo[0];
        let geometry = yamc_geo::BoundingBox::new(lo, [lo[0] + 2.0 * span_x, hi[1], hi[2]]);
        let coverage = w.coverage_of(&geometry);
        let (covered, short) = (coverage.fraction, coverage.short_on);
        assert_eq!(short, vec!["x"]);
        assert!(
            (covered - 0.5).abs() < 1e-12,
            "half the box on one axis is half the volume, got {covered}"
        );
    }

    #[test]
    fn window_lookup_and_sentinel() {
        let lower = vec![0.1, 0.2, 0.3, 0.4];
        let upper = vec![0.5, 1.0, 1.5, 2.0];
        let w = wwb(lower.clone(), upper.clone(), None);
        let v = w.mesh.get_bin([0.5, 0.5, 0.5]).unwrap();
        assert_eq!(w.window([0.5, 0.5, 0.5], 1.0), Some((lower[v], upper[v])));
        // outside the mesh -> no window
        assert_eq!(w.window([5.0, 0.5, 0.5], 1.0), None);
        // sentinel (negative lower) -> no window
        let vs = w.mesh.get_bin([1.5, 0.5, 0.5]).unwrap();
        let mut lower2 = lower.clone();
        lower2[vs] = -1.0;
        let w2 = wwb(lower2, upper, None);
        assert_eq!(w2.window([1.5, 0.5, 0.5], 1.0), None);
    }

    #[test]
    fn window_selects_energy_group() {
        // 2 groups [0,1e6],(1e6,2e6]; voxel 0 at index g*4+0.
        let mut lower = vec![0.1; 8];
        lower[0] = 0.11; // group 0, voxel 0
        lower[4] = 0.44; // group 1, voxel 0
        let w = wwb(lower, vec![9.0; 8], Some(vec![0.0, 1e6, 2e6]));
        assert_eq!(w.mesh.get_bin([0.5, 0.5, 0.5]).unwrap(), 0);
        assert_eq!(w.window([0.5, 0.5, 0.5], 5e5).map(|(lo, _)| lo), Some(0.11));
        assert_eq!(
            w.window([0.5, 0.5, 0.5], 1.5e6).map(|(lo, _)| lo),
            Some(0.44)
        );
        // energy outside the binning -> no window
        assert_eq!(w.window([0.5, 0.5, 0.5], 3e6), None);
    }

    #[test]
    fn fine_energy_bins_cover_every_energy_at_two_per_decade() {
        let neutron = WeightWindowGeneratorDeGVR::fine_energy_bins(ParticleType::Neutron);
        assert_eq!(neutron.len(), 14 * AUTO_GROUPS_PER_DECADE + 1);
        assert!(
            (neutron[0] - 1e-5).abs() < 1e-18 && (neutron[neutron.len() - 1] - 1e9).abs() < 1e-3
        );
        assert!(neutron.windows(2).all(|w| w[1] > w[0]));
        let photon = WeightWindowGeneratorDeGVR::fine_energy_bins(ParticleType::Photon);
        assert_eq!(photon.len(), 9 * AUTO_GROUPS_PER_DECADE + 1);
        assert!((photon[0] - 1.0).abs() < 1e-12);
    }

    fn field(flux: &[f64], relative_error: &[f64]) -> super::AlignedField {
        super::AlignedField {
            flux: flux.to_vec(),
            own: flux.iter().map(|&x| x > 0.0).collect(),
            relative_error: relative_error.to_vec(),
        }
    }

    #[test]
    fn groups_merge_while_their_windows_agree_within_the_ratio() {
        // Four voxels, five groups of aligned windows. Groups 0 and 1 agree;
        // group 2 is 2.5x off them in voxel 2, still within ratio 5 of both;
        // group 3 falls 50x faster, so it starts a new group; group 4 has no
        // shape of its own and joins it.
        let generator = degvr(3.0, 5.0, 4.0);
        let bins = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        #[rustfmt::skip]
        let flux = [
            8.0, 4.0, 2.0, 1.0,
            8.0, 4.0, 2.0, 1.0,
            8.0, 4.0, 5.0, 1.0,
            8.0, 4.0, 0.04, 0.02,
            0.0, 0.0, 0.0, 0.0,
        ];
        let rel = [0.05; 20];
        let merged = generator.merge_energy_groups(&bins, &field(&flux, &rel), &[]);
        assert_eq!(merged, [1.0, 4.0, 6.0]);
        let collapsed = generator.collapse_groups(&bins, &flux, &merged);
        assert_eq!(collapsed, [24.0, 12.0, 9.0, 3.0, 8.0, 4.0, 0.04, 0.02]);
        // A stricter ratio splits group 2 off too; groups 0 and 1 agree, so
        // they still merge.
        assert_eq!(
            degvr(3.0, 1.5, 4.0).merge_energy_groups(&bins, &field(&flux, &rel), &[]),
            [1.0, 3.0, 4.0, 6.0]
        );
    }

    #[test]
    fn groups_never_merge_across_a_tally_edge() {
        // Three groups whose windows agree everywhere merge into one, unless
        // a tally has an edge between them: a fast-flux tally above 3 keeps
        // its threshold as a group edge.
        let generator = degvr(3.0, 5.0, 4.0);
        let bins = [1.0, 2.0, 3.0, 4.0];
        let flux = [8.0, 4.0, 2.0, 1.0, 8.0, 4.0, 2.0, 1.0, 8.0, 4.0, 2.0, 1.0];
        let rel = [0.05; 12];
        assert_eq!(
            generator.merge_energy_groups(&bins, &field(&flux, &rel), &[]),
            [1.0, 4.0]
        );
        assert_eq!(
            generator.merge_energy_groups(&bins, &field(&flux, &rel), &[3.0, 100.0]),
            [1.0, 3.0, 4.0]
        );
        // The automatic groups get the edge in the first place, once.
        assert_eq!(
            WeightWindowGeneratorDeGVR::with_kept_edges(
                vec![1.0, 10.0, 100.0],
                &[0.5, 3.0, 10.0, 1e3]
            ),
            [1.0, 3.0, 10.0, 100.0]
        );
    }

    #[test]
    fn noisy_windows_and_borrowed_ones_do_not_keep_groups_apart() {
        // Group 1 disagrees only in a voxel few histories reached, or one
        // where it takes the single-group window rather than its own.
        let generator = degvr(3.0, 5.0, 4.0);
        let bins = [1.0, 2.0, 3.0];
        let flux = [8.0, 4.0, 2.0, 1.0, 8.0, 4.0, 2.0, 100.0];
        let mut rel = [0.05; 8];
        rel[7] = 0.9;
        assert_eq!(
            generator.merge_energy_groups(&bins, &field(&flux, &rel), &[]),
            [1.0, 3.0]
        );
        rel[7] = 0.05;
        assert_eq!(
            generator.merge_energy_groups(&bins, &field(&flux, &rel), &[]),
            [1.0, 2.0, 3.0]
        );
        let mut borrowed = field(&flux, &rel);
        borrowed.own[7] = false;
        assert_eq!(
            generator.merge_energy_groups(&bins, &borrowed, &[]),
            [1.0, 3.0]
        );
    }

    #[test]
    fn groups_align_to_the_single_group_windows() {
        // Two voxels, two groups. Group 0 attenuates (the asymptotic flux
        // below the fiducial) with the single group's shape at a tenth of its
        // level; group 1 grows with density in voxel 0 (slowed down by
        // collisions) and attenuates in voxel 1.
        let generator = WeightWindowGeneratorDeGVR {
            mesh: RegularRectangularMesh::try_new([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1]).unwrap(),
            energy_bins: Some(vec![1.0, 2.0, 3.0]),
            ..degvr(3.0, 5.0, 2.0)
        };
        let fiducial = [1.0, 0.5, 1.0, 1.0];
        let asymptotic = [0.1, 0.01, 3.0, 0.5];
        let rel = [0.1; 4];
        // N = 2: the extrapolation is the asymptotic flux.
        let single = [1.0, 0.1];
        let a =
            generator.aligned_field(&fiducial, &asymptotic, &rel, &rel, 2.0, &single, &[0.2; 2]);
        // Group 0 takes its own shape, scaled up to the single group's.
        assert!(a.own[0] && a.own[1]);
        assert!((a.flux[0] - 1.0).abs() < 1e-12 && (a.flux[1] - 0.1).abs() < 1e-12);
        // Group 1 borrows the single-group window where it grows, and keeps
        // its own (scaled to agree where it is used) where it attenuates.
        assert!(!a.own[2] && a.own[3]);
        assert_eq!(a.flux[2], 1.0);
        assert!((a.flux[3] - 0.1).abs() < 1e-12);
        assert_eq!(a.relative_error[2], 0.2);
        // All groups share the single group's peak.
        let w = generator.build_bounds_at_peak(&a.flux, 1.0, ParticleType::Neutron);
        assert!((w.lower_bounds[0] - 1.0 / 3.0).abs() < 1e-12);
        assert!((w.lower_bounds[2] - 1.0 / 3.0).abs() < 1e-12);
        assert!((w.lower_bounds[3] - 0.1 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_group_with_the_same_flux_in_both_passes_does_not_turn_on_its_last_bits() {
        // Voxel 0 of the one group only sees particles that have not
        // collided, so both passes score the same flux there, whichever way
        // the last bit falls.
        let generator = WeightWindowGeneratorDeGVR {
            mesh: RegularRectangularMesh::try_new([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1]).unwrap(),
            energy_bins: Some(vec![1.0, 2.0]),
            ..degvr(3.0, 5.0, 2.0)
        };
        let (fiducial, single, rel) = ([0.7, 0.5], [2.0, 0.1], [0.1; 2]);
        let field = |same: f64| {
            generator.aligned_field(&fiducial, &[same, 0.01], &rel, &rel, 2.0, &single, &rel)
        };
        let equal = field(0.7);
        assert_eq!(equal.own, [true, true]);
        for other in [0.7_f64.next_up(), 0.7_f64.next_down()] {
            let a = field(other);
            assert_eq!(a.own, equal.own);
            for (x, y) in a.flux.iter().zip(&equal.flux) {
                assert!((x / y - 1.0).abs() < 1e-12, "{x:e} against {y:e}");
            }
        }
        // A flux that does grow with density still borrows.
        assert_eq!(field(0.7001).own, [false, true]);
    }

    #[test]
    fn groups_borrow_the_single_group_windows_where_their_own_are_unresolved() {
        // Two voxels, two groups, both attenuating everywhere. Group 1's flux
        // in voxel 1 is too noisy to shape its windows: its relative error
        // is above `GROUP_WINDOW_MAX_RELATIVE_ERROR`.
        let generator = WeightWindowGeneratorDeGVR {
            mesh: RegularRectangularMesh::try_new([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1]).unwrap(),
            energy_bins: Some(vec![1.0, 2.0, 3.0]),
            ..degvr(3.0, 5.0, 2.0)
        };
        let fiducial = [1.0, 0.5, 1.0, 1.0];
        let asymptotic = [0.1, 0.01, 0.5, 0.0005];
        let fiducial_error = [0.1; 4];
        let mut asymptotic_error = [0.1; 4];
        asymptotic_error[3] = 2.0 * GROUP_WINDOW_MAX_RELATIVE_ERROR;
        // N = 2: the extrapolation is the asymptotic flux, its relative error
        // the asymptotic pass's.
        let single = [1.0, 0.1];
        let a = generator.aligned_field(
            &fiducial,
            &asymptotic,
            &fiducial_error,
            &asymptotic_error,
            2.0,
            &single,
            &[0.2; 2],
        );
        assert!(a.own[2] && !a.own[3]);
        assert_eq!(a.flux[3], 0.1);
        assert_eq!(a.relative_error[3], 0.2);
        // The noisy bin does not pull the group's scale either: voxel 0
        // alone aligns it to the single group.
        assert!((a.flux[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn auto_groups_refuse_explicit_edges() {
        let mut generator = degvr(3.0, 5.0, 4.0);
        generator.auto_energy_groups = true;
        assert!(generator.validate().is_ok());
        generator.energy_bins = Some(vec![1.0, 2.0]);
        assert!(generator.validate().unwrap_err().contains("auto"));
    }

    fn degvr(survival_factor: f64, ratio: f64, n: f64) -> WeightWindowGeneratorDeGVR {
        WeightWindowGeneratorDeGVR {
            mesh: mesh_2x1x2(),
            energy_bins: None,
            particles: vec![ParticleType::Neutron],
            photon_energy: None,
            density_reduction: Some(n),
            ratio,
            survival_factor,
            max_split: 10,
            weight_floor: 1e-38,
            auto_energy_groups: false,
            targets: Vec::new(),
            importance: false,
        }
    }

    /// Four voxels along x, windows falling tenfold per voxel.
    fn falling_row(checks: super::WindowChecks, crossing_factor: f64) -> WeightWindowBounds {
        let lower = vec![0.5, 0.05, 0.005, 0.0005];
        WeightWindowBounds {
            mesh: RegularRectangularMesh::try_new([0.0; 3], [4.0, 1.0, 1.0], [4, 1, 1]).unwrap(),
            particle: ParticleType::Neutron,
            energy_bins: None,
            upper_bounds: lower.iter().map(|l| l * 5.0).collect(),
            lower_bounds: lower,
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: Some(checks),
            crossing_factor,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        }
    }

    #[test]
    fn windows_carried_to_a_denser_model_stretch_their_logs() {
        let mut w = falling_row(super::WindowChecks::COLLISIONS, 3.0);
        w.lower_bounds[3] = -1.0;
        w.upper_bounds[3] = -1.0;
        w.lower_bounds[1] = 40.0;
        w.upper_bounds[1] = 200.0;
        w.direction_lobes = Some(vec![None; 4]);
        let carried = w.carried_to_density(2.0);
        let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-12;
        assert!(close(carried.lower_bounds[0], 0.25));
        assert!(close(carried.lower_bounds[2], 0.005f64.powi(2)));
        // A window above the source particles' is kept.
        assert_eq!(carried.lower_bounds[1], 40.0);
        for (l, u) in carried.lower_bounds[..3]
            .iter()
            .zip(&carried.upper_bounds[..3])
        {
            assert!(close(u / l, 5.0));
        }
        // A bin without a window keeps none, and lobes are not carried.
        assert_eq!(carried.lower_bounds[3], -1.0);
        assert!(carried.direction_lobes.is_none());
        // Carried back, the windows they came from.
        let back = carried.carried_to_density(0.5);
        for (a, b) in back.lower_bounds[..3].iter().zip(&w.lower_bounds[..3]) {
            assert!(close(*a, *b));
        }
    }

    #[test]
    fn interpolated_windows_blend_between_voxel_centres() {
        use super::WindowChecks;
        let mut w = falling_row(WindowChecks::COLLISIONS, 3.0);
        let lower_at = |w: &WeightWindowBounds, x: f64| {
            let p = [x, 0.5, 0.5];
            w.bounds_near(w.locate(p, 1.0).unwrap(), p).unwrap().0
        };
        // Without interpolation, a voxel's window holds to its faces.
        assert_eq!(lower_at(&w, 1.9), 0.05);
        w.interpolated = true;
        let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-12;
        // At a centre, the voxel's own window; halfway between two centres
        // (on the face), their geometric mean; a constant factor per voxel
        // gives a constant factor per unit length.
        assert!(close(lower_at(&w, 1.5), 0.05));
        assert!(close(lower_at(&w, 2.0), (0.05f64 * 0.005).sqrt()));
        assert!(close(lower_at(&w, 1.75), 0.05 * 10f64.powf(-0.25)));
        // Beyond the outermost centres, the outermost window.
        assert!(close(lower_at(&w, 0.2), 0.5));
        assert!(close(lower_at(&w, 3.9), 0.0005));
        // The upper bound blends the same way.
        let p = [2.0, 0.5, 0.5];
        let (lower, upper) = w.bounds_near(w.locate(p, 1.0).unwrap(), p).unwrap();
        assert!(close(upper / lower, 5.0));
        // A neighbour without a window drops out of the blend.
        w.lower_bounds[2] = -1.0;
        assert!(close(lower_at(&w, 1.8), 0.05));
        // Both sides of a face see one window, so a crossing check there sees
        // no step to act on.
        w.lower_bounds[2] = 0.005;
        let face = [3.0, 0.5, 0.5];
        assert_eq!(w.bounds_near(2, face), w.bounds_near(3, face));
    }

    #[test]
    fn crossing_checks_find_the_first_face_that_acts() {
        use super::{CrossingCheck, WindowChecks};
        let entry = WindowChecks {
            entry: true,
            ..WindowChecks::COLLISIONS
        };
        let ww = falling_row(entry, 1.0);
        let at = |pos: f64, dir: f64, w: f64, max: f64, ww: &WeightWindowBounds| {
            ww.next_crossing_check([pos, 0.5, 0.5], [dir, 0.0, 0.0], 1e6, w, max, true)
        };
        // Weight 1 is in voxel 0's window and above voxel 1's: the check is at x = 1.
        assert_eq!(
            at(0.5, 1.0, 1.0, 10.0, &ww),
            Some(CrossingCheck {
                distance: 0.5,
                left: Some(0),
                entered: Some(1)
            })
        );
        // Not within the flight.
        assert_eq!(at(0.5, 1.0, 1.0, 0.4, &ww), None);
        // Restarted on the face it stopped at, it looks on to the next face.
        assert_eq!(
            at(1.0, 1.0, 0.2, 10.0, &ww).map(|c| c.entered),
            Some(Some(2))
        );
        // Collisions only: no crossing checks.
        assert_eq!(
            at(
                0.5,
                1.0,
                1.0,
                10.0,
                &falling_row(WindowChecks::COLLISIONS, 1.0)
            ),
            None
        );
        // A crossing factor of 10 lets a weight up to ten times above a window
        // through: voxel 1 (upper 0.25) passes, voxel 2 (upper 0.025) acts.
        let lax = falling_row(entry, 10.0);
        assert_eq!(at(0.5, 1.0, 1.0, 10.0, &lax).map(|c| c.distance), Some(1.5));
        // Exit checks the voxel left: weight 1 is in voxel 0's window, so the
        // first exit that acts is leaving voxel 1, at x = 2.
        let exit = falling_row(
            WindowChecks {
                exit: true,
                ..WindowChecks::COLLISIONS
            },
            1.0,
        );
        assert_eq!(
            at(0.5, 1.0, 1.0, 10.0, &exit),
            Some(CrossingCheck {
                distance: 1.5,
                left: Some(1),
                entered: Some(2)
            })
        );
        // On a face moving back, the particle is in voxel 0, and leaving the
        // mesh through x = 0 is an exit from voxel 0 (weight 0.1 is below it).
        assert_eq!(
            at(1.0, -1.0, 0.1, 10.0, &exit),
            Some(CrossingCheck {
                distance: 1.0,
                left: Some(0),
                entered: None
            })
        );
        // Entering the mesh from outside: voxel 0's window holds weight 1, so
        // the first entry that acts is voxel 1, one voxel further.
        assert_eq!(
            at(-1.0, 1.0, 1.0, 10.0, &ww),
            Some(CrossingCheck {
                distance: 2.0,
                left: Some(0),
                entered: Some(1)
            })
        );
        assert_eq!(
            at(-1.0, 1.0, 10.0, 10.0, &ww),
            Some(CrossingCheck {
                distance: 1.0,
                left: None,
                entered: Some(0)
            })
        );
        // A flight that misses the mesh never checks.
        assert_eq!(
            ww.next_crossing_check([0.5, 5.0, 0.5], [1.0, 0.0, 0.0], 1e6, 1.0, 10.0, true),
            None
        );
    }

    #[test]
    fn steep_interpolated_windows_are_checked_between_faces() {
        use super::{CrossingCheck, WindowChecks};
        // Windows falling a thousandfold per unit voxel, blended between
        // voxel centres: from a centre to the next face the upper bound falls
        // about 32 times, more than one check (max_split 10) can follow.
        let mut ww = falling_row(WindowChecks::COLLISIONS_AND_ENTRY, 3.0);
        ww.lower_bounds = vec![1.0, 1e-3, 1e-6, 1e-9];
        ww.upper_bounds = ww.lower_bounds.iter().map(|l| l * 5.0).collect();
        ww.interpolated = true;
        let at = |ww: &WeightWindowBounds, x: f64, w: f64, max: f64, split: bool| {
            ww.next_crossing_check([x, 0.5, 0.5], [1.0, 0.0, 0.0], 1e6, w, max, split)
        };
        // From voxel 1's centre, at the top of its window (upper 5e-3), the
        // weight is three times the window where it has fallen threefold:
        // ln 3 / ln 1000 of a voxel on, before the face at x = 2.
        let first = (3f64.ln() / 1000f64.ln(), 1e-6);
        let check = at(&ww, 1.5, 5e-3, 10.0, true).unwrap();
        assert!((check.distance - first.0).abs() < first.1, "{check:?}");
        assert_eq!((check.left, check.entered), (None, Some(1)));
        // There the check acts.
        let x = 1.5 + check.distance;
        assert!(ww.crossing_acts(1, [x, 0.5, 0.5], [1.0, 0.0, 0.0], 5e-3, true));
        // Where it falls does not depend on how far the flight goes, so
        // stopping there only when the collision comes later keeps flights
        // memoryless.
        for max in [0.2, 0.5, 3.0] {
            assert_eq!(at(&ww, 1.5, 5e-3, max, true), Some(check));
        }
        assert_eq!(at(&ww, 1.5, 5e-3, 0.1, true), None);
        // A particle already three times above it (a check before split it
        // only max_split ways) is checked again where the window has fallen
        // threefold more, whatever its weight.
        let heavy = at(&ww, 1.5, 1.0, 10.0, true).unwrap();
        assert!((heavy.distance - first.0).abs() < first.1, "{heavy:?}");
        // With exit checks only, the check names the voxel as the one left.
        let mut exit = ww.clone();
        exit.checks = Some(WindowChecks {
            exit: true,
            ..WindowChecks::COLLISIONS
        });
        let e = at(&exit, 1.5, 5e-3, 10.0, true).unwrap();
        assert_eq!((e.left, e.entered), (Some(1), None));
        // Without splits (a void) only faces are checked, and a heavy
        // particle is not rouletted.
        assert_eq!(at(&ww, 1.5, 5e-3, 10.0, false), None);
        // Without interpolation the window steps at the face, where the
        // check stays.
        let mut stepped = ww.clone();
        stepped.interpolated = false;
        assert_eq!(
            at(&stepped, 1.5, 5e-3, 10.0, true),
            Some(CrossingCheck {
                distance: 0.5,
                left: Some(1),
                entered: Some(2)
            })
        );
        // Windows falling tenfold per voxel fall no more than max_split over
        // a stretch, so the checks stay at the faces.
        let mut gentle = falling_row(WindowChecks::COLLISIONS_AND_ENTRY, 3.0);
        gentle.interpolated = true;
        assert_eq!(
            at(&gentle, 0.5, 1.0, 10.0, true),
            Some(CrossingCheck {
                distance: 1.5,
                left: Some(1),
                entered: Some(2)
            })
        );
    }

    #[test]
    fn crossing_checks_in_a_void_only_roulette() {
        use super::WindowChecks;
        let entry = WindowChecks {
            entry: true,
            ..WindowChecks::COLLISIONS
        };
        let ww = falling_row(entry, 1.0);
        let at = |pos: f64, dir: f64, w: f64, split: bool| {
            ww.next_crossing_check([pos, 0.5, 0.5], [dir, 0.0, 0.0], 1e6, w, 10.0, split)
                .map(|c| c.distance)
        };
        // Weight 1 heading down the falling windows: every face would split
        // it, and without splits none acts.
        assert_eq!(at(0.5, 1.0, 1.0, true), Some(0.5));
        assert_eq!(at(0.5, 1.0, 1.0, false), None);
        // Weight 1e-4 heading back up them is rouletted either way, entering
        // voxel 2 (lower 0.005) at x = 3.
        assert_eq!(at(3.5, -1.0, 1e-4, true), Some(0.5));
        assert_eq!(at(3.5, -1.0, 1e-4, false), Some(0.5));
        assert!(!ww.crossing_acts(1, [1.5, 0.5, 0.5], [1.0, 0.0, 0.0], 1.0, false));
        assert!(ww.crossing_acts(1, [1.5, 0.5, 0.5], [1.0, 0.0, 0.0], 1.0, true));
        assert!(ww.crossing_acts(1, [1.5, 0.5, 0.5], [1.0, 0.0, 0.0], 1e-3, false));
    }

    /// The corridor is the fewest voxels holding half the contributon; outside
    /// it windows rise by the square of the shortfall, capped, and unscored
    /// voxels get the cap.
    #[test]
    fn corridor_mask_holds_half_the_contributon() {
        // Two groups of four voxels; contributon per voxel 8, 4, 2, 0.
        let forward = [2.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0];
        let reverse = [2.0, 2.0, 1.0, 0.0];
        let (mask, corridor, scored) =
            WeightWindowGeneratorDeGVR::corridor_mask(&forward, &reverse, 2, 4);
        assert_eq!((corridor, scored), (1, 3));
        assert_eq!(mask[0], 1.0);
        assert!((mask[1] - 4.0).abs() < 1e-12); // (8 / 4)^2
        assert!((mask[2] - 16.0).abs() < 1e-12); // (8 / 2)^2
        assert_eq!(mask[3], super::LOCAL_MASK_CAP);
        // Nothing joins source and target: no mask.
        let (none, corridor, _) =
            WeightWindowGeneratorDeGVR::corridor_mask(&[1.0; 4], &[0.0; 4], 1, 4);
        assert_eq!((none, corridor), (vec![1.0; 4], 0));
    }

    /// The extrapolated error grows about N-fold over the passes' errors, and
    /// merged groups add their errors in quadrature, weighted by their flux.
    #[test]
    fn extrapolation_error_and_its_collapse() {
        let e = WeightWindowGeneratorDeGVR::extrapolation_relative_error(
            &[1.0, 0.0],
            &[0.1, 0.1],
            &[0.1, 0.1],
            5.0,
        );
        assert!((e[0] - 0.5).abs() < 1e-12); // sqrt(0.3^2 + 0.4^2)
        assert!(e[1].is_nan());
        // Four voxels, three fine groups merged into two.
        let generator = degvr(3.0, 5.0, 5.0);
        let bins = [1.0, 10.0, 100.0, 1000.0];
        let merged = [1.0, 100.0, 1000.0];
        let flux = [[3.0; 4], [1.0; 4], [0.0; 4]].concat();
        let rel = [[0.1; 4], [0.3; 4], [f64::NAN; 4]].concat();
        let c = generator.collapse_relative_errors(&bins, &flux, &rel, &merged);
        assert!((c[0] - (0.09f64 + 0.09).sqrt() / 4.0).abs() < 1e-12);
        assert!(c[4].is_nan());
    }

    #[test]
    fn degvr_build_bounds_normalizes_and_sentinels() {
        let generator = degvr(3.0, 5.0, 32.0);
        // 4 voxels, single group; voxel 1 is the peak, voxel 3 unscored.
        let flux = vec![2.0, 8.0, 4.0, 0.0];
        let wwb = generator.build_bounds(&flux, ParticleType::Neutron);
        assert!(wwb.validate().is_ok());
        // peak voxel (flux 8): survival weight 1.0 -> lower = 1 / survival_factor
        assert!((wwb.lower_bounds[1] - 1.0 / 3.0).abs() < 1e-12);
        assert!((wwb.upper_bounds[1] - 5.0 / 3.0).abs() < 1e-12);
        // proportional elsewhere (voxel 0 is a quarter of the peak flux)
        assert!((wwb.lower_bounds[0] - (2.0 / 8.0) / 3.0).abs() < 1e-12);
        // unscored voxel -> sentinel
        assert!(wwb.lower_bounds[3] < 0.0);
    }

    #[test]
    fn smoothing_takes_a_noisy_voxel_to_its_neighbours_ratio() {
        // Four voxels in a row; the asymptotic flux is half the fiducial in
        // each but the third, where few histories went and it reads five times.
        let generator = WeightWindowGeneratorDeGVR {
            mesh: RegularRectangularMesh::try_new([0.0; 3], [4.0, 1.0, 1.0], [4, 1, 1]).unwrap(),
            ..degvr(3.0, 5.0, 5.0)
        };
        let fiducial = [1.0, 1.0, 1.0, 0.0];
        let asymptotic = [0.5, 0.5, 5.0, 0.5];
        let rf = [0.01, 0.01, 0.01, f64::NAN];
        let rh = [0.01, 0.01, 1.0, 0.01];
        let (g, e) = generator.extrapolate_smoothed(&fiducial, &asymptotic, &rf, &rh, 5.0);
        let plain = generator.extrapolate(&fiducial, &asymptotic, 5.0);
        // Where the ratio is the same throughout, smoothing leaves it.
        assert!((g[0] - plain[0]).abs() < 1e-12 && (g[0] - 0.0625).abs() < 1e-12);
        // The noisy voxel would get 5^4 = 625; smoothed, it is near its
        // neighbours.
        assert!((plain[2] - 625.0).abs() < 1e-9);
        assert!(g[2] < 0.07, "{}", g[2]);
        // Its error comes from the weights, small since its neighbours are
        // well resolved.
        assert!(e[2] < 0.1, "{}", e[2]);
        // A voxel without both fluxes stays without a window.
        assert_eq!(g[3], 0.0);
        assert!(e[3].is_nan());
    }

    #[test]
    fn windows_scale_to_the_source_births() {
        // Four voxels in a row along x, one centimetre each.
        let generator = WeightWindowGeneratorDeGVR {
            mesh: RegularRectangularMesh::try_new([0.0; 3], [4.0, 1.0, 1.0], [4, 1, 1]).unwrap(),
            ..degvr(3.0, 5.0, 32.0)
        };
        // Voxel 1 is the peak; a source spread evenly over voxels 0 and 2
        // (a quarter and half the peak flux) is born below its windows.
        let mut ww = generator.build_bounds(&[2.0, 8.0, 4.0, 0.0], ParticleType::Neutron);
        let born = |x: f64, particle_type| {
            let mut p = yamc_particle::Particle::new([x, 0.5, 0.5], [1.0, 0.0, 0.0], 1e6);
            p.particle_type = particle_type;
            p
        };
        let births = vec![
            born(0.5, ParticleType::Neutron),
            born(2.5, ParticleType::Neutron),
            // Not this window's particle, and outside the mesh: ignored.
            born(1.5, ParticleType::Photon),
            born(9.5, ParticleType::Neutron),
        ];
        let factor = ww.normalise_at_births(&births).unwrap();
        // Survival weights 1/4 and 1/2 before: geometric mean 1/sqrt(8).
        assert!((factor - 8f64.sqrt()).abs() < 1e-12);
        let survival = |v: usize| 3.0 * ww.lower_bounds[v];
        assert!((survival(0) * survival(2) - 1.0).abs() < 1e-12);
        assert!((ww.upper_bounds[1] / ww.lower_bounds[1] - 5.0).abs() < 1e-12);
        // The sentinel stays one.
        assert!(ww.lower_bounds[3] < 0.0);
        // A point source at the peak changes nothing.
        let mut at_peak = generator.build_bounds(&[2.0, 8.0, 4.0, 0.0], ParticleType::Neutron);
        let f = at_peak.normalise_at_births(&[born(1.5, ParticleType::Neutron)]);
        assert!((f.unwrap() - 1.0).abs() < 1e-12);
        // No birth in a window: left alone.
        assert_eq!(
            ww.normalise_at_births(&[born(3.5, ParticleType::Neutron)]),
            None
        );
    }

    #[test]
    fn degvr_extrapolate_matches_closed_form() {
        let f = vec![1.0, 0.5, 0.25];
        let h = vec![1.0, 0.25, 0.0625];
        // N = 2: asymptotic is already at original density, so G == H.
        let g = degvr(3.0, 5.0, 2.0).extrapolate(&f, &h, 2.0);
        for (gi, hi) in g.iter().zip(&h) {
            assert!((gi - hi).abs() < 1e-12, "N=2 should give G == H");
        }
        // N = 3: G = F * (H / F)^2.
        let g3 = degvr(3.0, 5.0, 3.0).extrapolate(&f, &h, 3.0);
        for i in 0..f.len() {
            let expected = f[i] * (h[i] / f[i]).powi(2);
            assert!((g3[i] - expected).abs() < 1e-9);
        }
        // non-positive inputs -> 0 (sentinel downstream)
        assert_eq!(
            degvr(3.0, 5.0, 2.0).extrapolate(&[0.0, 1.0], &[1.0, 0.0], 2.0),
            vec![0.0, 0.0]
        );
    }

    #[test]
    fn degvr_n_from_tau_scales_and_clamps() {
        use super::{WeightWindowGeneratorDeGVR, DEGVR_N_MIN, DEGVR_TAU_TARGET};
        // A deep problem scales with tau.
        assert_eq!(
            WeightWindowGeneratorDeGVR::n_from_tau(20.0 * DEGVR_TAU_TARGET),
            20.0
        );
        // Shallower problems sit on the floor.
        assert_eq!(
            WeightWindowGeneratorDeGVR::n_from_tau(3.0 * DEGVR_TAU_TARGET),
            DEGVR_N_MIN
        );
        assert_eq!(WeightWindowGeneratorDeGVR::n_from_tau(0.1), DEGVR_N_MIN);
        // N is continuous, not rounded: a fractional multiple stays fractional.
        assert!(
            (WeightWindowGeneratorDeGVR::n_from_tau(9.5 * DEGVR_TAU_TARGET) - 9.5).abs() < 1e-12
        );
    }

    #[test]
    fn degvr_validate_particles_list() {
        // A valid multi-particle generator (neutron + photon) passes.
        let mut generator = degvr(3.0, 5.0, 4.0);
        generator.particles = vec![ParticleType::Neutron, ParticleType::Photon];
        assert!(generator.validate().is_ok());

        // Empty particle list is rejected.
        generator.particles = vec![];
        assert!(generator.validate().is_err());

        // Duplicate particle types are rejected.
        generator.particles = vec![ParticleType::Photon, ParticleType::Photon];
        assert!(generator.validate().is_err());

        // A non-positive photon_energy override is rejected.
        generator.particles = vec![ParticleType::Photon];
        generator.photon_energy = Some(0.0);
        assert!(generator.validate().is_err());
        generator.photon_energy = Some(2.5e6);
        assert!(generator.validate().is_ok());
    }

    #[test]
    fn degvr_build_bounds_stamps_requested_particle() {
        // build_bounds tags the window with the particle passed in, letting one
        // generator emit a window per requested particle type.
        let generator = degvr(3.0, 5.0, 4.0);
        let flux = vec![2.0, 8.0, 4.0, 1.0];
        let n = generator.build_bounds(&flux, ParticleType::Neutron);
        let p = generator.build_bounds(&flux, ParticleType::Photon);
        assert_eq!(n.particle, ParticleType::Neutron);
        assert_eq!(p.particle, ParticleType::Photon);
        // Same flux field -> identical bounds regardless of the tag.
        assert_eq!(n.lower_bounds, p.lower_bounds);
    }

    #[test]
    fn degvr_serde_round_trips_particles_and_photon_energy() {
        let mut generator = degvr(3.0, 5.0, 4.0);
        generator.particles = vec![ParticleType::Neutron, ParticleType::Photon];
        generator.photon_energy = Some(1.5e6);
        let json = serde_json::to_string(&generator).unwrap();
        let back: WeightWindowGeneratorDeGVR = serde_json::from_str(&json).unwrap();
        assert_eq!(back, generator);
        assert_eq!(
            back.particles,
            vec![ParticleType::Neutron, ParticleType::Photon]
        );
        assert_eq!(back.photon_energy, Some(1.5e6));
    }

    /// Sums over entries for [`DirectionLobe::fit`]: `n` directions even
    /// over the sphere, each entering with weight `entering(d)` and scoring
    /// that times `importance(d)`.
    /// The sums a bin's entries leave in a direction tally (see
    /// [`DirectionLobe::fit`]), for `n` directions drawn evenly, each
    /// entering with weight `entering(d)` and scoring that times
    /// `importance(d)`.
    fn lobe_sums(
        n: usize,
        entering: impl Fn([f64; 3]) -> f64,
        importance: impl Fn([f64; 3]) -> f64,
    ) -> [f64; yamc_tallies::importance::DIRECTION_SUMS] {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut sums = [0.0; yamc_tallies::importance::DIRECTION_SUMS];
        for _ in 0..n {
            let mu: f64 = 2.0 * rng.random::<f64>() - 1.0;
            let phi = std::f64::consts::TAU * rng.random::<f64>();
            let r = (1.0 - mu * mu).sqrt();
            let d = [r * phi.cos(), r * phi.sin(), mu];
            let weight = entering(d);
            let score = weight * importance(d);
            for a in 0..3 {
                sums[a] += score * d[a];
                sums[4 + a] += weight * d[a];
            }
            sums[3] += score;
            sums[7] += weight;
            for (i, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
                .into_iter()
                .enumerate()
            {
                sums[8 + i] += score * d[a] * d[b];
            }
        }
        sums
    }

    /// An importance of `share` lobe of concentration `k` about `peak`, the
    /// rest even, over its average over directions.
    fn lobed(share: f64, k: f64, peak: [f64; 3]) -> impl Fn([f64; 3]) -> f64 {
        move |d| {
            let g = 2.0 * k * (k * (dot(peak, d) - 1.0)).exp() / (1.0 - (-2.0 * k).exp());
            (1.0 - share) + share * g
        }
    }

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[test]
    fn a_lobe_does_not_turn_on_the_last_bits_of_its_sums() {
        for (n, share) in [(1_000, 0.4), (4_000, 0.6), (16_000, 0.9)] {
            let sums = lobe_sums(n, |_| 1.0, lobed(share, 20.0, [0.6, 0.0, 0.8]));
            let lobe = DirectionLobe::fit(&sums);
            assert!(lobe.is_some());
            for k in 1..8 {
                let mut other = sums;
                for (i, x) in other.iter_mut().enumerate() {
                    *x *= 1.0 + f64::EPSILON * ((i * k) % 5) as f64;
                }
                assert_eq!(DirectionLobe::fit(&other), lobe, "{n} entries, change {k}");
            }
        }
    }

    #[test]
    fn a_lobe_points_where_the_importance_peaks_whichever_way_particles_enter() {
        let peak = [1.0 / 2f64.sqrt(), 1.0 / 2f64.sqrt(), 0.0];
        let importance = lobed(0.6, 5.0, peak);
        // Entering evenly.
        let lobe = DirectionLobe::fit(&lobe_sums(400_000, |_| 1.0, &importance)).expect("a lobe");
        assert!(dot(lobe.mean, peak) > 0.999, "{lobe:?}");
        assert!((lobe.concentration / 5.0 - 1.0).abs() < 0.05, "{lobe:?}");
        assert!((lobe.share - 0.6).abs() < 0.03, "{lobe:?}");
        // Averaged over even entries, the importance is its average.
        assert!((lobe.scale - 1.0).abs() < 0.02, "{lobe:?}");
        // Entering mostly along +z: the lobe is the importance's, not the
        // entries', and its average over the entries is below its average
        // over all directions, since they head away from it.
        let lobe = DirectionLobe::fit(&lobe_sums(
            400_000,
            |d| (3.0 * (d[2] - 1.0)).exp(),
            &importance,
        ))
        .expect("a lobe");
        assert!(dot(lobe.mean, peak) > 0.995, "{lobe:?}");
        assert!((lobe.concentration / 5.0 - 1.0).abs() < 0.1, "{lobe:?}");
        assert!((lobe.share - 0.6).abs() < 0.05, "{lobe:?}");
        // 1 - a + a 4 pi C(3) C(5) / C(|3 z + 5 peak|), C(k) = k / (4 pi sinh k).
        let k3 = 34f64.sqrt();
        let entering = 15.0 / k3 * k3.sinh() / (3f64.sinh() * 5f64.sinh());
        let expected = 1.0 - 0.6 + 0.6 * entering;
        assert!(expected < 0.8);
        assert!(
            (lobe.scale / expected - 1.0).abs() < 0.05,
            "{lobe:?} {expected}"
        );
    }

    /// Importances whose scores head about the same way on average, a wide
    /// lobe carrying nearly all of it and a narrow one carrying under half,
    /// are told apart by the scores' second moment.
    #[test]
    fn a_lobe_share_is_told_apart_from_its_concentration() {
        let z = [0.0, 0.0, 1.0];
        for (share, k) in [(0.9, 3.0), (0.4, 15.0), (0.5, 8.0)] {
            let lobe = DirectionLobe::fit(&lobe_sums(400_000, |_| 1.0, lobed(share, k, z)))
                .expect("a lobe");
            assert!(dot(lobe.mean, z) > 0.999, "{share} {k}: {lobe:?}");
            assert!((lobe.share - share).abs() < 0.04, "{share} {k}: {lobe:?}");
            assert!(
                (lobe.concentration / k - 1.0).abs() < 0.1,
                "{share} {k}: {lobe:?}"
            );
        }
        // All lobe: the share stops at its most.
        let lobe =
            DirectionLobe::fit(&lobe_sums(400_000, |_| 1.0, lobed(1.0, 6.0, z))).expect("a lobe");
        assert_eq!(lobe.share, LOBE_MAX_SHARE);
    }

    /// Windows saved with lobes but no share are refused, naming the missing
    /// column, not read with lobes it would have to make up.
    #[test]
    fn lobes_saved_without_a_share_are_refused() {
        use arrow_array::RecordBatch;
        let mut w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        w.direction_lobes = Some(vec![
            Some(DirectionLobe {
                mean: [0.0, 0.0, 1.0],
                concentration: 10.0,
                scale: 2.0,
                share: 0.5,
            }),
            None,
            None,
            None,
        ]);
        let bytes = w.to_arrow_bytes(None).unwrap();
        assert!(WeightWindowBounds::from_arrow_bytes(&bytes).is_ok());
        // The same file without the lobe_share column.
        let reader =
            arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(&bytes), None).unwrap();
        let schema = reader.schema();
        let keep: Vec<usize> = (0..schema.fields().len())
            .filter(|&i| schema.field(i).name() != "lobe_share")
            .collect();
        let schema = std::sync::Arc::new(schema.project(&keep).unwrap());
        let mut old = Vec::new();
        let mut writer = arrow_ipc::writer::FileWriter::try_new(&mut old, &schema).unwrap();
        for batch in reader {
            let batch: RecordBatch = batch.unwrap().project(&keep).unwrap();
            writer.write(&batch).unwrap();
        }
        writer.finish().unwrap();
        drop(writer);
        let err = WeightWindowBounds::from_arrow_bytes(&old).unwrap_err();
        assert!(err.contains("no lobe_share column"), "{err}");
    }

    #[test]
    fn an_importance_even_over_directions_gets_no_lobe() {
        let sums = lobe_sums(100_000, |d| 1.0 + 0.5 * d[0], |_| 2.0);
        assert_eq!(DirectionLobe::fit(&sums), None);
        let mut sums = [0.0; yamc_tallies::importance::DIRECTION_SUMS];
        sums[7] = 1.0;
        assert_eq!(DirectionLobe::fit(&sums), None);
        // A lobe carrying a twentieth of the importance is none.
        let sums = lobe_sums(400_000, |_| 1.0, lobed(0.05, 10.0, [0.0, 0.0, 1.0]));
        assert_eq!(DirectionLobe::fit(&sums), None);
    }

    #[test]
    fn directions_drawn_from_a_lobe_weighted_by_its_inverse_importance_are_unbiased() {
        use rand::SeedableRng;
        let lobe = DirectionLobe {
            mean: [0.0, 0.6, 0.8],
            concentration: 20.0,
            scale: 1.0,
            share: 0.7,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let n = 400_000;
        let (mut weight, mut cone, mut in_lobe) = (0.0, 0.0, 0usize);
        for _ in 0..n {
            let d = lobe.sample(&mut rng);
            assert!((dot(d, d) - 1.0).abs() < 1e-9);
            let w = 1.0 / lobe.importance(d);
            assert!(w <= 1.0 / (1.0 - lobe.share) + 1e-12);
            weight += w;
            if dot(d, lobe.mean) > 0.9 {
                cone += w;
                in_lobe += 1;
            }
        }
        // The weights average 1, and those in a cone add to its solid angle
        // over the sphere's, (1 - 0.9) / 2.
        assert!((weight / n as f64 - 1.0).abs() < 0.01);
        assert!((cone / n as f64 / 0.05 - 1.0).abs() < 0.02);
        // The draws in the cone: the share from the lobe, of which
        // 1 - e^(-k (1 - 0.9)) over 1 - e^(-2k) fall in it, and the rest
        // even, of which 0.05.
        let k = lobe.concentration;
        let expected = lobe.share * (1.0 - (-k * 0.1).exp()) / (1.0 - (-2.0 * k).exp())
            + (1.0 - lobe.share) * 0.05;
        assert!((in_lobe as f64 / n as f64 - expected).abs() < 0.005);
        // A window toward the lobe is lower, away from it higher, bounded.
        assert!(lobe.window_factor(lobe.mean) < 0.1);
        let away = lobe.window_factor([0.0, -0.6, -0.8]);
        assert!(away > 1.0 && away <= LOBE_MAX_RAISE);
    }

    #[test]
    fn a_lobe_stops_roulette_toward_it_without_splitting_more() {
        // A bin with a narrow lobe along +z: toward it only the lower bound
        // drops (copies split there would stream on together), away from it
        // both bounds rise; a bin without a lobe keeps its window.
        let lobe = DirectionLobe {
            mean: [0.0, 0.0, 1.0],
            concentration: 50.0,
            scale: 3.0,
            share: 0.5,
        };
        let mut w = wwb(vec![0.1; 4], vec![0.5; 4], None);
        w.direction_lobes = Some(vec![Some(lobe), None, None, None]);
        let at = [0.5, 0.5, 0.5];
        let toward = lobe.window_factor([0.0, 0.0, 1.0]);
        assert!(toward < 0.1);
        let (lower, upper) = w.bounds_toward(0, at, [0.0, 0.0, 1.0]).unwrap();
        assert!((lower - 0.1 * toward).abs() < 1e-15);
        assert_eq!(upper, 0.5);
        let (lower, upper) = w.bounds_toward(0, at, [0.0, 0.0, -1.0]).unwrap();
        assert_eq!((lower, upper), (0.1 * LOBE_MAX_RAISE, 0.5 * LOBE_MAX_RAISE));
        assert_eq!(
            w.bounds_toward(1, [1.5, 0.5, 0.5], [0.0, 0.0, 1.0]),
            Some((0.1, 0.5))
        );
        // A weight five times the bin's upper bound, heading into the lobe,
        // is not split at a crossing; one far below the lower bound heading
        // away is rouletted.
        w.crossing_factor = 1.0;
        assert!(!w.crossing_acts(0, at, [0.0, 0.0, 1.0], 0.4, true));
        assert!(w.crossing_acts(0, at, [0.0, 0.0, 1.0], 0.6, true));
        assert!(w.crossing_acts(0, at, [0.0, 0.0, -1.0], 0.15, true));
    }

    #[test]
    fn a_lobe_raises_a_window_at_most_twofold_and_as_its_even_share_allows() {
        // A lobe carrying under half the importance raises a window no
        // further than the importance behind it over its average,
        // 1 / (1 - share).
        let weak = DirectionLobe {
            mean: [0.0, 0.0, 1.0],
            concentration: 15.0,
            scale: 6.5,
            share: 0.2,
        };
        assert_eq!(weak.window_factor([0.0, 0.0, -1.0]), 1.25);
        // A bin whose entering particles head along its lobe (the bin by a
        // point source): the model's importance off the lobe is a 26th of
        // their average, and the window there rises only twofold.
        let lobe = DirectionLobe {
            mean: [0.0, 0.0, 1.0],
            concentration: 15.0,
            scale: 6.5,
            share: 0.75,
        };
        assert_eq!(lobe.window_factor([1.0, 0.0, 0.0]), LOBE_MAX_RAISE);
        assert_eq!(lobe.window_factor([0.0, 0.0, -1.0]), LOBE_MAX_RAISE);
        let toward = lobe.window_factor([0.0, 0.0, 1.0]);
        assert!((toward - 6.5 / lobe.importance([0.0, 0.0, 1.0])).abs() < 1e-12);
        assert!(toward < 1.0);
    }
}
