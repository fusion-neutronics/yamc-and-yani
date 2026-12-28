//! Scatter aiming: scatters steered toward the tally regions a scattered
//! particle could reach uncollided.
//!
//! Weight windows see one voxel at a time. A particle scattered in a duct
//! wall into the narrow cone that streams up the duct crosses void voxels
//! whose windows (where checks never split, see `WindowChecks`) do not know
//! where it is heading, and reaches the tally unsplit, its weight thousands
//! of times the window there: one such history can carry a run's variance.
//! Scatter aiming draws several outcomes (cosine, azimuth, energy) of a
//! photon's coherent or incoherent scatter, or of a neutron's elastic
//! scatter, from the physical sampler ([`CANDIDATES`], or
//! [`CANDIDATES_WITH_TOWARD`] beside the draws toward the targets below, or
//! [`CANDIDATES_WITHOUT_TOWARD`] for a neutron scatter with no such draw),
//! keeps one with a probability that grows with its importance, and
//! multiplies the weight by the candidates' mean importance over the kept
//! one's (defensively mixed, see [`pick`]). For any importance this leaves
//! the expectation of every score unchanged: the kept outcome with its
//! factor averages to the mean over the candidates, each drawn physically.
//!
//! A candidate's importance is the larger of the inverse of its window
//! toward its direction and its streaming importance: the expected
//! uncollided track length in a target along its ray, over the target's
//! mean chord, times the inverse window at the target. Targets are the
//! cells of the cell tallies and the boxes of the mesh tallies that score
//! the particle. A particle kept for its streaming importance is not
//! rouletted until its next collision, so it reaches the target with the
//! weight the factor gave it instead of being rouletted on the way. Above
//! its window it splits as any particle does, so one crossing material is
//! not carried to the target whole.
//!
//! The physical draws find a streaming direction only as often as the
//! physics sends a particle there, and when one does, the factor it keeps
//! is about `(1 + DEFENSIVE) / CANDIDATES`: a particle scattering into a
//! narrow duct still arrives heavy, about eight times lighter and as many
//! times as often.
//! An incoherent scatter therefore also draws [`TOWARD`] outcomes heading
//! into the targets' boxes, at even points of a box or evenly over the
//! solid angle it fills (see [`EVEN_OVER_BOX`]). Each stands for its physical
//! density over its density of being drawn so; the physical draws heading
//! into a box stand for nothing, so every direction is covered exactly
//! once and the expectation is unchanged. The physical density needs the
//! scatter's acceptance probability, which the physical draws' trial
//! counts estimate without bias. The streaming direction is then drawn
//! every time, with the small weight its physical density gives it.
//! Prompt photons emitted evenly draw toward the targets the same way, and
//! so does the axis of a positron's two annihilation photons (see
//! [`ScatterAim::resample_pair`]).
//! A coherent scatter's density is sharply forward at high energy, and an
//! even draw over a box seldom lands in the peak but would carry a large
//! share when it does, so its outcomes are weighed by the balance
//! heuristic instead (see [`Toward::balanced`]). So are a neutron's elastic
//! scatter's off a nuclide at rest (above the free-gas range, not bound by
//! a thermal scattering table), whose lab density is exact and at high
//! energy as sharply forward. Hydrogen's scatters, whose target moves, and
//! every scatter in the free-gas range keep the physical draws alone.
//! Inelastic neutron scatters are not aimed.
//!
//! A scatter aims only in a window bin from which an uncollided ray, at
//! the middle energy of the bin's group, carries some target's streaming
//! importance to at least [`SIGHT_GAIN`] times the bin's own: elsewhere the
//! windows alone guide the particle. In a run, a photon's bin also aims
//! when one of the 26 voxels around its own does, at the same group, so a
//! voxel that touches a duct only along an edge aims (see
//! [`ScatterAimSetup::in_sight`]). Which bins see a target is worked out
//! for every bin before transport starts, on the run's threads, by the
//! rays of the voxels that lines cast through the targets find may see one
//! (see [`ScatterAimSetup::sight_of`]).
//!
//! Nor is a target aimed at whose score comes mostly from the source's own
//! particles arriving uncollided, as through a duct the source sees down
//! (see [`DIRECT_SHARE`]): scattered particles arriving lighter cannot
//! lower a variance the source's arrivals carry.

use crate::geometry::backend::{GeometryKind, OnSurface};
use crate::geometry::neighbor_lists::NeighborLists;
use crate::variance_reduction::WeightWindowBounds;
use rand::RngExt;
use yamc_particle::particle::{Particle, ParticleType};
use yamc_physics::neutron::interaction::rotate_direction_fast;
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::Tally;
use yamc_tallies::RegularRectangularMesh;

/// Outcomes drawn from the physical sampler per aimed scatter whose
/// outcomes are weighed by the balance heuristic (see [`Toward::balanced`]):
/// a coherent scatter, a neutron's elastic scatter off a nuclide at rest,
/// beside its [`TOWARD`] the targets. Sixteen and thirty-two did worse than eight on the photon benchmark
/// cases: more draws find a rare streaming direction more often, but cost
/// more everywhere. With two, too few coherent scatters down a duct are found
/// without the draw toward the targets, and runs behind the coupled offset duct
/// go heavy; with it, two do no better than eight overall.
pub(crate) const CANDIDATES: usize = 8;
/// Outcomes drawn from the physical sampler per aimed scatter that also
/// draws [`TOWARD`] the targets (an incoherent scatter, a photon emitted
/// evenly). The draws toward the targets cover the directions into them
/// exactly, so the physical draws only cover the rest, where the windows'
/// importance varies slowly. On the benchmark cases two gave a figure of
/// merit 10% to 30% above eight's through a slab and a dogleg duct and 20%
/// to 80% above it behind an offset duct. Coherent scatters keep
/// [`CANDIDATES`].
pub(crate) const CANDIDATES_WITH_TOWARD: usize = 2;
const _: () = assert!(CANDIDATES_WITH_TOWARD <= CANDIDATES);
/// Outcomes drawn from the physical sampler per aimed neutron scatter with
/// no draw toward the targets: off hydrogen, whose target moves, or in the
/// free-gas range, or bound by a thermal scattering table. Each is traced
/// toward the targets, and with nothing drawn toward them the choice among
/// them rarely matters much, so fewer draws cost less for about the same
/// variance. Against eight, four cut the CPU of a run by 2% to 21%
/// on the neutron benchmark cases (water, concrete, offset and dogleg
/// ducts), the most in water, where most scatters are off hydrogen, and
/// moved the figure of merit by +25% to -4%. Two cut the CPU by 3% to 31%
/// but lost up to a quarter of the figure of merit behind the offset duct.
pub(crate) const CANDIDATES_WITHOUT_TOWARD: usize = 4;
const _: () = assert!(CANDIDATES_WITHOUT_TOWARD <= CANDIDATES);
/// Outcomes drawn toward the targets per aimed scatter whose angular
/// density is known (see [`ScatterAim::resample`]).
pub(crate) const TOWARD: usize = 1;
/// Share of the outcomes drawn toward a target that head evenly over the
/// solid angle its box fills; the rest head at even points of the box. A
/// ray grazing the box's edge crosses almost none of it, so even points
/// seldom lie on it, and alone they stood for the physical density over a
/// density falling to nothing at the edge: behind 90 cm of concrete, one
/// photon scattered toward a detector's edge was given a factor of 8.7e4
/// and carried a run. The even share keeps the box density at least this
/// share over the box's solid angle wherever a ray crosses the box.
pub(crate) const EVEN_OVER_BOX: f64 = 0.5;
/// Targets whose solid angles an aimed scatter keeps once worked out: it
/// needs one where it draws toward a box and again for the density of the
/// direction drawn. Beyond these, each is worked out when needed.
const SOLID_ANGLES_KEPT: usize = 4;
/// Share of the selection spread evenly over the candidates (see [`pick`]).
pub(crate) const DEFENSIVE: f64 = 0.3;
/// How many times a bin's own importance (the inverse of its lower bound)
/// some target's streaming importance must reach from the bin's voxel for
/// the bin to aim. Aiming costs several draws and ray traces per scatter,
/// and where the gain is small the windows guide the particle as well:
/// aiming neutron elastic scatters wherever a target was in sight (within
/// five mean free paths) cost a third of the figure of merit through a
/// slab, and ten won most of it back while raising it behind an offset
/// duct. For photons, against that in-sight rule, it raised the figure of
/// merit by a third behind an offset duct and by two thirds or more behind
/// steel and water layers (coupled), and moved it within a sixth either way
/// on the other photon shields.
const SIGHT_GAIN: f64 = 10.0;
/// Points tried in a voxel when judging whether a target is in sight of it.
/// Down a duct a target is seen only from inside the duct and from the wall
/// within a mean free path or so of it, and the duct's mouth can fill a small
/// corner of a voxel: behind an offset duct, eight points missed it in most
/// such voxels, their scatters went unaimed, and a photon scattered down the
/// duct there arrived rouletted up to the voxel's window, one history
/// carrying a run.
const SIGHT_POINTS: usize = 64;
/// Points tried in the targets' boxes for each point in a voxel.
const SIGHT_TARGET_POINTS: usize = 16;
/// Lines cast through each target to find the voxels that may see it
/// (see [`ScatterAimSetup::sight_of`]): only a voxel a line saw a target
/// from, or one next to such a voxel, tries its own [`SIGHT_POINTS`] times
/// [`SIGHT_TARGET_POINTS`] rays. Most voxels see nothing, and every voxel
/// tracing rays of its own was most of what aiming cost to set up: one
/// line serves every voxel it crosses. Lines alone also see through
/// slivers of a voxel that its points miss (on one window set each behind
/// the suite's neutron offset and dogleg ducts, `tools/vr_suite`, aiming in
/// those voxels too gave figures of merit 11% and 8% lower), and they miss
/// voxels down a duct, few lines from the target reaching its mouth (four
/// times as many lines still missed 0.6% to 2.5% of those behind the
/// offset ducts). Behind the
/// suite's photon, neutron and coupled ducts and slabs, and on its
/// quarter-density tokamak behind a bioshield under default and 1 m
/// windows, the voxels seeing a target were those seen when every voxel
/// traced its own rays, but for one or two of the 140 to 8,600 in a case
/// and up to 13 more.
const SIGHT_LINES: usize = 32_768;
/// Seeds the draws of [`SIGHT_LINES`].
const LINE_SEED: u64 = 0xBAC4_CA57_5EED_0000;
/// Energy (eV) at which sight is judged for window sets without energy
/// groups: photons, neutrons.
const SIGHT_ENERGY: [f64; 2] = [1.0e5, 1.0e6];
/// Optical depth past which a ray's track no longer counts.
const TRACE_TAU: f64 = 25.0;
/// How much [`can_beat`]'s bound is raised before it is compared, so
/// rounding in the lengths summed later cannot make a trace stop where
/// following the ray on would have let streaming win.
const BEAT_MARGIN: f64 = 1.01;
/// Most targets taken from the tallies; more mean a tally spread over the
/// model, with nowhere in particular to aim.
const MAX_TARGETS: usize = 32;
/// A target box larger than this share of the geometry's box is too broad
/// to aim at.
const MAX_TARGET_SHARE: f64 = 0.25;
/// A bin aims only at a target at least this many times as important.
const MIN_GAIN: f64 = 2.0;
/// Most cell crossings a ray is followed through.
const MAX_SEGMENTS: usize = 128;
/// A target is not aimed at when the source's own particles, emitted
/// evenly and arriving uncollided, carry at least this share of the
/// source's importance (the inverse of its windows) there. Through a
/// straight duct the source sees down, nine tenths of the score and nearly
/// all its variance came from source neutrons streaming straight to the
/// detector: aiming the scatters cut the rest of the variance by more than
/// half, but that rest was 2% of it, and the aim cost two thirds more time.
/// With several targets, each is taken to hold an even share of the
/// source's importance.
const DIRECT_SHARE: f64 = 0.5;
/// Source particles whose direct arrivals at the targets are estimated.
pub(crate) const DIRECT_BIRTHS: usize = 64;
/// Points tried in a target per source particle.
const DIRECT_POINTS: usize = 16;
/// Total cross section tables: points on a log grid over
/// [`SIGMA_LO`, `SIGMA_HI`] eV, photons then neutrons.
const SIGMA_N: usize = 512;
const SIGMA_LO: [f64; 2] = [1.0e3, 1.0e-5];
const SIGMA_HI: [f64; 2] = [1.0e8, 2.0e7];

/// The index of `particle` in the per-particle tables above and in
/// [`crate::variance_reduction::ScatterAimCache`].
fn kind(particle: ParticleType) -> usize {
    match particle {
        ParticleType::Photon => 0,
        ParticleType::Neutron => 1,
    }
}

/// `m`'s total macroscopic cross section for `particle` at `energy` (eV).
fn total_xs(m: &yamc_materials::material::Material, particle: ParticleType, energy: f64) -> f64 {
    match particle {
        ParticleType::Photon => m.calculate_photon_xs(energy).total,
        ParticleType::Neutron => m.lookup_xs_by_mt(1, energy),
    }
}

/// Picks one of the candidates from a uniform `u` in [0, 1), candidate
/// `j` standing for the share `worth[j]` of the expectation: in proportion
/// to `worth_j (I_j + DEFENSIVE * mean)`, `mean` the worth-weighted mean
/// importance, so a candidate of low importance is still kept now and then.
/// Returns its index and the weight factor `worth_j / q_j`, with q_j the
/// chance of keeping j: `sum_j worth_j (1 + DEFENSIVE) mean / (I_j +
/// DEFENSIVE mean)`, so `sum_j q_j factor_j f_j = sum_j worth_j f_j` for
/// every `f`: unbiased. A candidate of worth 0 is never kept. With every
/// worth `1 / n` the factor is at most `(1 + DEFENSIVE) / DEFENSIVE`.
/// Without any positive importance it keeps one in proportion to worth,
/// with factor the total worth; without any worth, the first with factor 0.
pub(crate) fn pick(worth: &[f64], importance: &[f64], u: f64) -> (usize, f64) {
    let n = worth.len();
    let total_worth: f64 = worth.iter().sum();
    if n == 0 || !(total_worth > 0.0 && total_worth.is_finite()) {
        return (0, 0.0);
    }
    let last = (0..n).rev().find(|&j| worth[j] > 0.0).unwrap_or(n - 1);
    let weighted: f64 = worth.iter().zip(importance).map(|(w, i)| w * i).sum();
    if !(weighted > 0.0 && weighted.is_finite()) {
        let x = u * total_worth;
        let mut cum = 0.0;
        for (j, &w) in worth.iter().enumerate() {
            cum += w;
            if x < cum {
                return (j, total_worth);
            }
        }
        return (last, total_worth);
    }
    let mean = weighted / total_worth;
    let total = weighted * (1.0 + DEFENSIVE);
    let x = u * total;
    let mut cum = 0.0;
    let mut j = last;
    for (i, (&w, &imp)) in worth.iter().zip(importance).enumerate() {
        cum += w * (imp + DEFENSIVE * mean);
        if x < cum {
            j = i;
            break;
        }
    }
    (j, total / (importance[j] + DEFENSIVE * mean))
}

/// The azimuth `phi` with `rotate_direction_fast(u, mu, phi)` = `dir`, for
/// `mu` the cosine between the unit vectors `u` and `dir`.
fn azimuth_of(u: [f64; 3], mu: f64, dir: [f64; 3]) -> f64 {
    let [ux, uy, uz] = u;
    let v = [0, 1, 2].map(|a| dir[a] - mu * u[a]);
    // The frames rotate_direction_fast builds about u.
    let b = (1.0 - uz * uz).max(0.0).sqrt();
    let (e1, e2) = if b > 1e-10 {
        ([ux * uz / b, uy * uz / b, -b], [-uy / b, ux / b, 0.0])
    } else {
        let by = (1.0 - uy * uy).max(0.0).sqrt();
        if by > 1e-10 {
            ([uz / by, 0.0, -ux / by], [-ux * uy / by, by, -uy * uz / by])
        } else {
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        }
    };
    let c = v[0] * e1[0] + v[1] * e1[1] + v[2] * e1[2];
    let s = v[0] * e2[0] + v[1] * e2[1] + v[2] * e2[2];
    s.atan2(c)
}

/// A scatter's cosine density, for outcomes drawn toward the targets.
pub(crate) struct Toward<'f> {
    /// The density in the cosine of one trial of the physical sampler's
    /// rejection loop times the chance the trial is kept, and the energy
    /// (eV) a particle leaving at that cosine has. Balanced, the cosine's
    /// density itself.
    pub(crate) trial_density: &'f dyn Fn(f64) -> (f64, f64),
    /// Whether the outcomes are weighed by the balance heuristic: each, a
    /// physical draw or one toward the boxes, stands for its physical
    /// density over the mixture of the two (the physical density times the
    /// number of physical draws plus the box density times [`TOWARD`]), so
    /// none stands for more than one physical draw's share. For a sharply
    /// forward density (coherent scattering at high energy), where a draw
    /// toward a box that lands in the peak would otherwise stand for a
    /// large share. Otherwise the physical draws heading into a box stand
    /// for nothing and the draws toward the boxes for their physical
    /// density over their box density.
    pub(crate) balanced: bool,
}

/// Draws the candidates of an aimed scatter or emission at `pos` of a
/// particle heading `u`, and keeps one (see [`ScatterAim::resample`]).
/// `importance(dir, energy)` is a candidate's importance and which photons
/// streaming set it for (bit 0 the one heading `dir`, bit 1 a pair's other,
/// heading `-dir`). With `pair` the candidates are the axes of two photons
/// emitted back to back (see [`ScatterAim::resample_pair`]).
#[allow(clippy::too_many_arguments)]
fn choose<R: rand::Rng + ?Sized>(
    targets: &[Target],
    pos: [f64; 3],
    u: [f64; 3],
    offset: f64,
    pair: bool,
    rng: &mut R,
    mut draw: impl FnMut(&mut R) -> (f64, f64, u32),
    toward: Option<&Toward>,
    mut importance: impl FnMut([f64; 3], f64) -> (f64, u8),
) -> Aimed {
    const N: usize = CANDIDATES + TOWARD;
    let c = match toward {
        Some(t) if t.balanced => CANDIDATES,
        Some(_) => CANDIDATES_WITH_TOWARD,
        None => CANDIDATES_WITHOUT_TOWARD,
    };
    let [ux, uy, uz] = u;
    // Toward the targets only from outside every box.
    let toward = toward.filter(|_| {
        !targets.is_empty()
            && !targets
                .iter()
                .any(|t| (0..3).all(|a| pos[a] >= t.lo[a] && pos[a] <= t.hi[a]))
    });
    let n = if toward.is_some() { c + TOWARD } else { c };
    let hits = |dir: [f64; 3], t: &Target| {
        ray_box(pos, dir, t.lo, t.hi).filter(|&(enter, leave)| leave > enter)
    };
    let back = |d: [f64; 3]| [-d[0], -d[1], -d[2]];
    // Whether the photon heading `dir`, or a pair's other, heads into a box.
    let into_box = |dir: [f64; 3]| {
        targets
            .iter()
            .any(|t| hits(dir, t).is_some() || (pair && hits(back(dir), t).is_some()))
    };
    let mut drawn = [(0.0f64, 0.0f64, 0.0f64, 0u8); N];
    let mut worth = [1.0 / c as f64; N];
    let mut imp = [0.0f64; N];
    let mut trials = 0u64;
    let balanced = toward.is_some_and(|t| t.balanced);
    // Balanced, the physical draws heading into a box, weighed below.
    let mut boxed = [None::<[f64; 3]>; N];
    for k in 0..c {
        let (mu, energy, t) = draw(rng);
        trials += u64::from(t);
        let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
        let dir = rotate_direction_fast(ux, uy, uz, mu, phi + offset);
        drawn[k] = (mu, phi, energy, 0);
        // The directions into a box are left to the outcomes drawn toward
        // the boxes, or shared with them by the balance heuristic.
        if toward.is_some() && into_box(dir) {
            worth[k] = 0.0;
            if !balanced {
                continue;
            }
            boxed[k] = Some(dir);
        }
        let (i, streams) = importance(dir, energy);
        drawn[k].3 = streams;
        imp[k] = i;
    }
    if let Some(toward) = toward {
        // The cosine's density is the trial density over the acceptance
        // probability, whose inverse the trial count of each physical draw
        // estimates without bias, independently of the cosine it kept.
        let mean_trials = trials as f64 / c as f64;
        let nt = targets.len() as f64;
        // The solid angle each of the first few targets' boxes fills, worked
        // out once per scatter (0 until then).
        let solid: [std::cell::Cell<f64>; SOLID_ANGLES_KEPT] = Default::default();
        let solid_angle = |k: usize| match solid.get(k) {
            Some(kept) if kept.get() > 0.0 => kept.get(),
            Some(kept) => {
                let omega = targets[k].solid_angle(pos);
                kept.set(omega);
                omega
            }
            None => targets[k].solid_angle(pos),
        };
        // A direction's density per unit solid angle of being drawn toward
        // the boxes: over each box the ray crosses, the volume of the cone
        // of its crossing over the box's (an even point), and one over the
        // solid angle the box fills (an even direction).
        let cone = |dir: [f64; 3]| {
            targets
                .iter()
                .enumerate()
                .filter_map(|(k, t)| {
                    hits(dir, t).map(|(enter, leave)| {
                        (1.0 - EVEN_OVER_BOX) * (leave.powi(3) - enter.powi(3)) / (3.0 * t.volume())
                            + EVEN_OVER_BOX / solid_angle(k)
                    })
                })
                .sum::<f64>()
                / nt
        };
        // A pair's axis, its score the same either way round, counts as
        // drawn at the mean of the densities of its two directions: that
        // density covers every axis along which either photon heads into a
        // box, the ones the physical draws leave.
        let box_of = |dir: [f64; 3]| {
            if pair {
                0.5 * (cone(dir) + cone(back(dir)))
            } else {
                cone(dir)
            }
        };
        // The balance heuristic's weight of an outcome of physical density
        // `p` and box density `g` (both per unit solid angle): at most one
        // physical draw's share, however sharp the physical peak.
        let balance = |p: f64, g: f64| {
            let mix = c as f64 * p + TOWARD as f64 * g;
            if mix > 0.0 {
                p / mix
            } else {
                0.0
            }
        };
        if balanced {
            for k in 0..c {
                if let Some(dir) = boxed[k] {
                    let p = (toward.trial_density)(drawn[k].0).0 / std::f64::consts::TAU;
                    worth[k] = balance(p, box_of(dir));
                }
            }
        }
        for k in c..c + TOWARD {
            worth[k] = 0.0;
            // An evenly chosen target, and a direction even over the solid
            // angle its box fills or toward an even point in the box.
            let chosen = ((rng.random::<f64>() * nt) as usize).min(targets.len() - 1);
            let t = &targets[chosen];
            let dir = if rng.random::<f64>() < EVEN_OVER_BOX {
                t.even_direction(pos, solid_angle(chosen), rng)
            } else {
                let q = [0, 1, 2].map(|a| t.lo[a] + rng.random::<f64>() * (t.hi[a] - t.lo[a]));
                let d = [q[0] - pos[0], q[1] - pos[1], q[2] - pos[2]];
                let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if norm.is_nan() || norm <= 0.0 {
                    continue;
                }
                [d[0] / norm, d[1] / norm, d[2] / norm]
            };
            let box_density = box_of(dir);
            let mu = (ux * dir[0] + uy * dir[1] + uz * dir[2]).clamp(-1.0, 1.0);
            let (trial_density, energy) = (toward.trial_density)(mu);
            if box_density.is_nan()
                || box_density <= 0.0
                || trial_density.is_nan()
                || trial_density <= 0.0
            {
                continue;
            }
            worth[k] = if balanced {
                balance(trial_density / std::f64::consts::TAU, box_density)
            } else {
                let density = trial_density * mean_trials / std::f64::consts::TAU;
                density / (box_density * TOWARD as f64)
            };
            let (i, streams) = importance(dir, energy);
            drawn[k] = (mu, azimuth_of(u, mu, dir) - offset, energy, streams);
            imp[k] = i;
        }
    }
    let (j, factor) = pick(&worth[..n], &imp[..n], rng.random::<f64>());
    let (mu, phi, energy, streams) = drawn[j];
    Aimed {
        mu,
        phi,
        energy,
        factor,
        streams: streams & 1 != 0,
        streams_back: streams & 2 != 0,
    }
}

/// A region scatters are aimed at.
struct Target {
    /// The tally cell (its index), or `None` for a box (a mesh tally's).
    cell: Option<usize>,
    lo: [f64; 3],
    hi: [f64; 3],
    /// A point inside, where the target's window is read.
    point: [f64; 3],
    /// The mean distance from `point` to the target's edge over directions:
    /// a ray from inside travels about this far in it.
    chord: f64,
}

/// The aim's view of one window set.
struct WindowAim {
    /// The window set's address, to find it from the transport context.
    address: usize,
    /// Per target and energy group (`t * groups + g`): one over the chord
    /// times the lower bound at the target's point, 0 without a window.
    scale: Vec<f64>,
    /// Per group, the importance (inverse lower bound) of the most
    /// important target.
    best: Vec<f64>,
    /// Per bin (`g * voxels + voxel`), whether a target is in sight of it
    /// (see [`ScatterAimSetup::sight_of`]).
    sight: Vec<bool>,
    /// Per bin, whether a target is in sight of its voxel or one of the 26
    /// around it, at the same group (see [`ScatterAimSetup::in_sight`]).
    near: Vec<bool>,
}

/// What a run's scatter aiming of one particle needs: its targets, total
/// cross sections per cell, and per window set the targets' windows and
/// which bins see them.
pub(crate) struct ScatterAimSetup {
    particle: ParticleType,
    targets: Vec<Target>,
    /// Per cell index, the row of `sigma` for its material (`u32::MAX`
    /// for a void cell).
    cell_sigma: Vec<u32>,
    /// Per material, the particle's total macroscopic cross section on the
    /// log grid.
    sigma: Vec<Vec<f64>>,
    windows: Vec<WindowAim>,
}

/// The voxels of a mesh of `shape` (x fastest) within one step of `voxel`
/// along each axis, `voxel` among them: 27 inside the mesh, fewer at its
/// faces, edges and corners.
fn around(shape: [usize; 3], voxel: usize) -> impl Iterator<Item = usize> {
    let idx = [
        voxel % shape[0],
        (voxel / shape[0]) % shape[1],
        voxel / (shape[0] * shape[1]),
    ];
    let span = move |a: usize| idx[a].saturating_sub(1)..=(idx[a] + 1).min(shape[a] - 1);
    span(2).flat_map(move |k| {
        span(1).flat_map(move |j| span(0).map(move |i| i + shape[0] * (j + shape[1] * k)))
    })
}

/// The distances along a ray from `pos` heading `dir` at which it enters
/// and leaves the box `[lo, hi]`, from 0 on, or `None` when it misses.
fn ray_box(pos: [f64; 3], dir: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0_f64, f64::INFINITY);
    for a in 0..3 {
        if dir[a].abs() < 1e-300 {
            if pos[a] < lo[a] || pos[a] > hi[a] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[a];
            let (mut ta, mut tb) = ((lo[a] - pos[a]) * inv, (hi[a] - pos[a]) * inv);
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

fn cross(x: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ]
}

fn unit(x: [f64; 3]) -> [f64; 3] {
    let n = dot(x, x).sqrt();
    x.map(|v| v / n)
}

/// The solid angle of the triangle with corners `a`, `b`, `c` (relative to
/// the point it is seen from), by Van Oosterom and Strackee's formula.
fn triangle_solid_angle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let (la, lb, lc) = (dot(a, a).sqrt(), dot(b, b).sqrt(), dot(c, c).sqrt());
    let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
    2.0 * dot(a, cross(b, c)).abs().atan2(den)
}

/// A direction even over the spherical triangle the corners `a`, `b`, `c`
/// (relative to the point it is seen from) project to, from two uniforms:
/// Arvo's inversion ("Stratified sampling of spherical triangles", 1995).
/// `u1` sets the area cut off from the corner `a`'s side, `u2` the point
/// along the arc from `b`.
fn even_in_triangle(a: [f64; 3], b: [f64; 3], c: [f64; 3], u1: f64, u2: f64) -> [f64; 3] {
    let (a, b, c) = (unit(a), unit(b), unit(c));
    // The angle at a corner, between the arcs to the other two.
    let angle = |p: [f64; 3], q: [f64; 3], r: [f64; 3]| {
        let (n1, n2) = (cross(p, q), cross(p, r));
        dot(cross(n1, n2), p).abs().atan2(dot(n1, n2))
    };
    let alpha = angle(a, b, c);
    let area = alpha + angle(b, c, a) + angle(c, a, b) - std::f64::consts::PI;
    let cut = u1 * area;
    let (s, t) = (cut - alpha).sin_cos();
    let (sin_alpha, cos_alpha) = alpha.sin_cos();
    let cos_c = dot(a, b);
    let (u, v) = (t - cos_alpha, s + sin_alpha * cos_c);
    let q = (((v * t - u * s) * cos_alpha - v) / ((v * s + u * t) * sin_alpha)).clamp(-1.0, 1.0);
    let off_a = unit([0, 1, 2].map(|i| c[i] - dot(c, a) * a[i]));
    let c_cut = [0, 1, 2].map(|i| q * a[i] + (1.0 - q * q).max(0.0).sqrt() * off_a[i]);
    let z = (1.0 - u2 * (1.0 - dot(c_cut, b))).clamp(-1.0, 1.0);
    let off_b = [0, 1, 2].map(|i| c_cut[i] - dot(c_cut, b) * b[i]);
    let off_b = unit(off_b);
    [0, 1, 2].map(|i| z * b[i] + (1.0 - z * z).max(0.0).sqrt() * off_b[i])
}

/// Adds to `lengths` the expected uncollided track length in each of
/// `active`'s targets along a stretch starting `s` along the ray, at
/// optical depth `tau` where it starts, with total cross section `sigma`.
/// `within(target, enter, leave)` gives the part of the stretch in the
/// target, if any.
fn gather(
    active: &[(usize, f64, f64)],
    lengths: &mut [f64],
    tau: f64,
    sigma: f64,
    s: f64,
    within: impl Fn(usize, f64, f64) -> Option<(f64, f64)>,
) {
    for (k, &(t, enter, leave)) in active.iter().enumerate() {
        let Some((u0, u1)) = within(t, enter, leave) else {
            continue;
        };
        if u1 <= u0 {
            continue;
        }
        let len = u1 - u0;
        let through = if sigma * len > 1e-9 {
            (1.0 - (-sigma * len).exp()) / sigma
        } else {
            len
        };
        lengths[k] += (-(tau + sigma * (u0 - s))).exp() * through;
    }
}

/// Whether some target of `active` could still score above `value`, its
/// length times its scale, once the ray has reached `end` at optical depth
/// `tau`: the length gathered so far plus the rest of its box's chord,
/// uncollided at most `exp(-tau)`. [`BEAT_MARGIN`] covers rounding in the
/// lengths still to come. When it is false, following the ray on cannot
/// make any target beat `value`.
fn can_beat(
    active: &[(usize, f64, f64)],
    scales: &[f64],
    lengths: &[f64],
    tau: f64,
    end: f64,
    value: f64,
) -> bool {
    let left = (-tau).exp();
    active
        .iter()
        .zip(scales)
        .zip(lengths)
        .any(|((&(_, enter, leave), &scale), &length)| {
            (length + left * (leave - end.max(enter)).max(0.0)) * scale * BEAT_MARGIN > value
        })
}

/// A ray [`walk`] follows: told each stretch it crosses, and asked before
/// each boundary search how far on anything can still count.
trait Ray {
    /// How far past `s` along the ray, starting a stretch in `cell`,
    /// anything can still count: the walk stops at a boundary at or beyond
    /// it, without its stretch. Searching a free-form surface for a
    /// crossing costs in proportion to the distance searched, so a ray
    /// whose optical depth will rule it out soon stops searching there.
    fn reach(&self, _cell: usize, _s: f64) -> f64 {
        f64::INFINITY
    }

    /// A stretch of length `d` in `cell` starting `s` along the ray; false
    /// stops the walk.
    fn stretch(&mut self, cell: usize, s: f64, d: f64) -> bool;

    /// The walk stops in `cell`, `d` past `s`, at its [`reach`](Self::reach)
    /// short of the cell's far boundary.
    fn cut(&mut self, _cell: usize, _s: f64, _d: f64) {}
}

impl<S: Fn(usize, f64) -> f64> Ray for &mut BackwardRay<'_, S> {
    fn reach(&self, cell: usize, s: f64) -> f64 {
        (**self).reach(cell, s)
    }

    fn stretch(&mut self, cell: usize, s: f64, d: f64) -> bool {
        (**self).stretch(cell, s, d)
    }

    fn cut(&mut self, cell: usize, s: f64, d: f64) {
        (**self).cut(cell, s, d);
    }
}

impl<F: FnMut(usize, f64, f64) -> bool> Ray for F {
    fn stretch(&mut self, cell: usize, s: f64, d: f64) -> bool {
        self(cell, s, d)
    }
}

/// Walks `ray` from `start` heading `dir` cell by cell (configuration
/// `config`), telling it each stretch it crosses, until it says stop, the
/// next boundary is beyond its [`Ray::reach`] (telling it so, see
/// [`Ray::cut`]), the ray leaves the geometry
/// or [`MAX_SEGMENTS`] stretches. With `neighbours`, the cell beyond each
/// crossing is looked for first among those found beyond earlier
/// crossings out of the same cell.
fn walk(
    geometry: &GeometryKind,
    config: usize,
    start: [f64; 3],
    dir: [f64; 3],
    mut neighbours: Option<&mut NeighborLists>,
    mut ray: impl Ray,
) {
    const NUDGE: f64 = 1e-8;
    let mut pos = start;
    let mut s = 0.0;
    let mut on_surface = None;
    let Some(mut cell) = geometry.find_cell_index_along_in((pos[0], pos[1], pos[2]), dir, config)
    else {
        return;
    };
    for _ in 0..MAX_SEGMENTS {
        let reach = ray.reach(cell, s);
        let hit = geometry.closest_boundary_within(cell, pos, dir, on_surface, reach, config);
        let d = match &hit {
            Some(h) if h.distance.is_finite() && h.distance < reach => h.distance,
            _ => {
                if reach.is_finite() {
                    ray.cut(cell, s, reach);
                }
                return;
            }
        };
        on_surface = hit.and_then(|h| h.surface_id).map(|surface_id| OnSurface {
            surface_id,
            offset: NUDGE,
        });
        if !ray.stretch(cell, s, d) {
            return;
        }
        s += d + NUDGE;
        pos = [0, 1, 2].map(|a| pos[a] + dir[a] * (d + NUDGE));
        let point = (pos[0], pos[1], pos[2]);
        cell = match match neighbours.as_deref_mut() {
            Some(lists) => geometry.locate_cell(lists, point, cell, config),
            None => geometry.find_cell_index_in(point, config),
        } {
            Some(c) => c,
            None => return,
        };
    }
}

/// One ray of [`ScatterAimSetup::see_from`] toward a target, with each
/// group's state along it: still traced, optical depth so far, expected
/// uncollided length gathered in the target.
struct SightRay<'a, S: Fn(usize, f64) -> f64> {
    /// Total cross section in a cell at an energy.
    sigma: S,
    /// The target's cell, for a cell target.
    target_cell: Option<usize>,
    /// Where the ray enters and leaves the target's box.
    enter: f64,
    leave: f64,
    /// Per group: the energy judged at, the streaming importance to reach,
    /// the target's scale.
    energy: &'a [f64],
    need: &'a [f64],
    scale: &'a [f64],
    act: &'a mut [bool],
    tau: &'a mut [f64],
    len: &'a mut [f64],
}

impl<S: Fn(usize, f64) -> f64> Ray for SightRay<'_, S> {
    /// Before the target's box nothing is gathered, so a group is ruled
    /// out once its optical depth reaches the smaller of [`TRACE_TAU`] and
    /// where even the box's whole chord, uncollided, could not reach what
    /// it needs: the stretch's own cross section says how far that is. A
    /// ray that could reach the box is not stopped.
    fn reach(&self, cell: usize, s: f64) -> f64 {
        if s >= self.enter {
            return f64::INFINITY;
        }
        let chord = self.leave - self.enter;
        let mut reach = 0.0_f64;
        for g in 0..self.act.len() {
            if !self.act[g] {
                continue;
            }
            let sigma = (self.sigma)(cell, self.energy[g]);
            if sigma <= 0.0 {
                return f64::INFINITY;
            }
            let ruled_out = (chord * self.scale[g] * BEAT_MARGIN / self.need[g])
                .ln()
                .min(TRACE_TAU);
            reach = reach.max((ruled_out - self.tau[g]) / sigma);
        }
        // Rounding in the optical depths summed along the stretch.
        let reach = reach * (1.0 + 1e-9) + 1e-9;
        if s + reach >= self.enter {
            f64::INFINITY
        } else {
            reach
        }
    }

    fn stretch(&mut self, cell: usize, s: f64, d: f64) -> bool {
        let end = s + d;
        let span = match self.target_cell {
            Some(c) if c == cell => Some((s, end)),
            Some(_) => None,
            None => Some((s.max(self.enter), end.min(self.leave))),
        };
        let mut go = false;
        for g in 0..self.act.len() {
            if !self.act[g] {
                continue;
            }
            let sigma = (self.sigma)(cell, self.energy[g]);
            if let Some((u0, u1)) = span
                && u1 > u0
            {
                let l = u1 - u0;
                let through = if sigma * l > 1e-9 {
                    (1.0 - (-sigma * l).exp()) / sigma
                } else {
                    l
                };
                self.len[g] += (-(self.tau[g] + sigma * (u0 - s))).exp() * through;
            }
            self.tau[g] += sigma * d;
            let sc = self.scale[g];
            let reached = self.len[g] * sc >= self.need[g];
            // What the rest of the box could still add.
            let can = (self.len[g]
                + (-self.tau[g]).exp() * (self.leave - end.max(self.enter)).max(0.0))
                * sc
                * BEAT_MARGIN
                > self.need[g];
            if reached || self.tau[g] > TRACE_TAU || end >= self.leave || !can {
                self.act[g] = false;
            } else {
                go = true;
            }
        }
        go
    }
}

/// A ray of [`ScatterAimSetup::see_from`] followed backward: out from the
/// point it aims at in the target's box, heading for the voxel. The optical
/// depth between two points is the same either way, so it finds what a
/// [`SightRay`] would. Which is cheaper depends on where the voxel is. In a
/// shield a ray followed from the voxel stops almost at once. In a cell
/// bounded by free-form surfaces it searches them for a crossing first, and
/// most rays from there see nothing because of a shield near the target,
/// where one followed backward stops before it meets those surfaces. On the
/// full-density tokamak (`tools/vr_suite`), following the rays of such cells
/// backward cut the setup's CPU time for photons from 478 s to about 173 s;
/// following every ray so made the neutrons' ten times longer.
struct BackwardRay<'a, S: Fn(usize, f64) -> f64> {
    /// Total cross section in a cell at an energy.
    sigma: S,
    /// The target's cell, for a cell target.
    target_cell: Option<usize>,
    /// How far back the ray leaves the target's box, and how far back the
    /// point in the voxel is (no nearer).
    skip: f64,
    far: f64,
    /// Per group: the energy judged at, the streaming importance to reach,
    /// the target's scale.
    energy: &'a [f64],
    need: &'a [f64],
    scale: &'a [f64],
    /// Per group: whether the target can still be in sight, the optical
    /// depth between the box and here, and the expected uncollided length in
    /// the target of a particle entering the box where the ray leaves it (so
    /// far, inside the box).
    act: &'a mut [bool],
    tau: &'a mut [f64],
    len: &'a mut [f64],
    /// Whether the ray got back to the voxel's point.
    arrived: bool,
}

impl<S: Fn(usize, f64) -> f64> BackwardRay<'_, S> {
    /// Puts a stretch of length `l` in `cell`, inside the box, before what
    /// `len` holds: a particle crosses it first.
    fn precede(&mut self, cell: usize, l: f64) {
        for g in 0..self.act.len() {
            if !self.act[g] {
                continue;
            }
            let sigma = (self.sigma)(cell, self.energy[g]);
            let kept = (-sigma * l).exp();
            let through = if self.target_cell.is_some_and(|c| c != cell) {
                0.0
            } else if sigma * l > 1e-9 {
                (1.0 - kept) / sigma
            } else {
                l
            };
            self.len[g] = through + kept * self.len[g];
        }
    }

    /// The optical depth past the box at which group `g` no longer sees the
    /// target.
    fn limit(&self, g: usize) -> f64 {
        (self.len[g] * self.scale[g] / self.need[g])
            .ln()
            .min(TRACE_TAU)
    }

    /// Per group, whether the target is in sight, once the walk is over.
    fn sees(&self, g: usize) -> bool {
        self.arrived && self.act[g]
    }
}

impl<S: Fn(usize, f64) -> f64> Ray for BackwardRay<'_, S> {
    /// Never past the voxel's point; past the box, no further than where the
    /// stretch's own cross section rules every group out.
    fn reach(&self, cell: usize, s: f64) -> f64 {
        let left = self.far - s;
        if s < self.skip {
            return left;
        }
        let mut reach = 0.0_f64;
        for g in (0..self.act.len()).filter(|&g| self.act[g]) {
            let sigma = (self.sigma)(cell, self.energy[g]);
            if sigma <= 0.0 {
                return left;
            }
            reach = reach.max((self.limit(g) - self.tau[g]) / sigma);
        }
        // Rounding in the optical depths summed along the stretch.
        (reach * (1.0 + 1e-9) + 1e-9).min(left)
    }

    fn stretch(&mut self, cell: usize, s: f64, d: f64) -> bool {
        let end = (s + d).min(self.far);
        let inside = end.min(self.skip) - s;
        if inside > 0.0 {
            self.precede(cell, inside);
        }
        if end < self.skip {
            return true;
        }
        let past = (end - s.max(self.skip)).max(0.0);
        for g in 0..self.act.len() {
            if self.act[g] {
                self.tau[g] += (self.sigma)(cell, self.energy[g]) * past;
                // Written so that a length of zero rules the group out.
                self.act[g] = self.tau[g] <= self.limit(g);
            }
        }
        self.arrived = end >= self.far - 1e-9;
        !self.arrived && self.act.contains(&true)
    }

    fn cut(&mut self, cell: usize, s: f64, d: f64) {
        self.stretch(cell, s, d);
    }
}

/// One half of a line of [`ScatterAimSetup::cast_line`], out from a
/// target's box along `dir` from `origin`, a point in the box, with each
/// group's state along it: still traced, its optical depth past the box.
struct LineRay<'a, S: Fn(usize, f64) -> f64> {
    /// Total cross section in a cell at an energy.
    sigma: S,
    mesh: &'a RegularRectangularMesh,
    origin: [f64; 3],
    dir: [f64; 3],
    /// Where the half leaves the box, along `dir`.
    skip: f64,
    /// Per group: the energy judged at; the streaming importance a ray
    /// entering the box where the half leaves it carries (its expected
    /// uncollided length in the target times the target's scale); the
    /// optical depth past the box at which no bin's need can still be met.
    energy: &'a [f64],
    carry: &'a [f64],
    limit: &'a [f64],
    act: &'a mut [bool],
    tau: &'a mut [f64],
    /// Per bin, the most any line has carried to it.
    carried: &'a mut [f64],
    /// The voxels a stretch crosses, each with where it enters them.
    crossed: &'a mut Vec<(usize, f64)>,
}

impl<S: Fn(usize, f64) -> f64> LineRay<'_, S> {
    /// Credits each voxel the stretch crosses past the box with what a ray
    /// from where the half enters the voxel, back along the line, carries;
    /// false once no group can credit anything further on.
    fn credit(&mut self, cell: usize, s: f64, d: f64) -> bool {
        let end = s + d;
        if end <= self.skip {
            return true;
        }
        let from = s.max(self.skip);
        let at = |x: f64| [0, 1, 2].map(|i| self.origin[i] + self.dir[i] * x);
        self.crossed.clear();
        self.crossed.extend(
            self.mesh
                .bins_crossed_iter(at(from), at(end), self.dir)
                .map(|c| (c.bin, c.start_fraction * (end - from))),
        );
        let nv = self.mesh.num_voxels();
        let mut go = false;
        for g in 0..self.act.len() {
            if !self.act[g] {
                continue;
            }
            let sigma = (self.sigma)(cell, self.energy[g]);
            for &(voxel, x) in self.crossed.iter() {
                let value = (-(self.tau[g] + sigma * x)).exp() * self.carry[g];
                let slot = &mut self.carried[g * nv + voxel];
                *slot = slot.max(value);
            }
            self.tau[g] += sigma * (end - from);
            if self.tau[g] > self.limit[g] {
                self.act[g] = false;
            } else {
                go = true;
            }
        }
        go
    }
}

impl<S: Fn(usize, f64) -> f64> Ray for LineRay<'_, S> {
    /// Inside the box nothing is credited. Past it, a group is ruled out at
    /// its [`limit`](Self::limit): the stretch's own cross section says how
    /// far that is.
    fn reach(&self, cell: usize, s: f64) -> f64 {
        if s < self.skip {
            return f64::INFINITY;
        }
        let mut reach = 0.0_f64;
        for g in 0..self.act.len() {
            if !self.act[g] {
                continue;
            }
            let sigma = (self.sigma)(cell, self.energy[g]);
            if sigma <= 0.0 {
                return f64::INFINITY;
            }
            reach = reach.max((self.limit[g] - self.tau[g]) / sigma);
        }
        // Rounding in the optical depths summed along the stretch.
        reach * (1.0 + 1e-9) + 1e-9
    }

    fn stretch(&mut self, cell: usize, s: f64, d: f64) -> bool {
        self.credit(cell, s, d)
    }

    /// The voxels short of the reach are still credited: some bin may need
    /// less than the rest of the cell could carry to.
    fn cut(&mut self, cell: usize, s: f64, d: f64) {
        self.credit(cell, s, d);
    }
}

/// Unit directions spread evenly over the sphere (a Fibonacci lattice).
fn spread_directions(n: usize) -> impl Iterator<Item = [f64; 3]> {
    (0..n).map(move |k| {
        let z = 1.0 - (2 * k + 1) as f64 / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = k as f64 * 2.399_963_229_728_653;
        [r * phi.cos(), r * phi.sin(), z]
    })
}

/// A deterministic stream of uniforms in [0, 1) from `seed`.
fn uniforms(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

impl Target {
    fn from_cell(geometry: &GeometryKind, cell: usize) -> Option<Self> {
        // A mesh geometry's cells have no region: their boxes are not
        // finite, so they give no target.
        let bbox = geometry.cells().get(cell)?.region.bounding_box();
        if !bbox.is_finite() {
            return None;
        }
        let (lo, hi) = (bbox.lower_left, bbox.upper_right);
        let inside = |p: [f64; 3]| geometry.find_cell_index((p[0], p[1], p[2])) == Some(cell);
        let mut next = uniforms(cell as u64);
        let centre = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
        let point = std::iter::once(centre)
            .chain((0..1024).map(|_| [0, 1, 2].map(|a| lo[a] + next() * (hi[a] - lo[a]))))
            .find(|&p| inside(p))?;
        let n = 256;
        let mut sum = 0.0;
        for dir in spread_directions(n) {
            walk(geometry, 0, point, dir, None, |c: usize, _: f64, d: f64| {
                if c == cell {
                    sum += d;
                    true
                } else {
                    false
                }
            });
        }
        let chord = sum / n as f64;
        (chord > 0.0).then_some(Self {
            cell: Some(cell),
            lo,
            hi,
            point,
            chord,
        })
    }

    fn from_box(lo: [f64; 3], hi: [f64; 3]) -> Option<Self> {
        if (0..3).any(|a| !lo[a].is_finite() || !hi[a].is_finite() || hi[a] <= lo[a]) {
            return None;
        }
        let point = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
        let n = 256;
        let chord = spread_directions(n)
            .filter_map(|d| ray_box(point, d, lo, hi).map(|(_, t1)| t1))
            .sum::<f64>()
            / n as f64;
        Some(Self {
            cell: None,
            lo,
            hi,
            point,
            chord,
        })
    }

    fn volume(&self) -> f64 {
        (0..3).map(|a| self.hi[a] - self.lo[a]).product()
    }

    /// The triangles, as seen from `pos` outside the box, that its faces
    /// facing `pos` split into: corners relative to `pos`. Their projections
    /// onto the unit sphere tile the solid angle the box fills.
    fn facing_triangles(&self, pos: [f64; 3]) -> impl Iterator<Item = [[f64; 3]; 3]> + '_ {
        (0..3).flat_map(move |a| {
            let plane = if pos[a] < self.lo[a] {
                Some(self.lo[a])
            } else if pos[a] > self.hi[a] {
                Some(self.hi[a])
            } else {
                None
            };
            plane.into_iter().flat_map(move |plane| {
                let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                let corner = |i: usize, j: usize| {
                    let mut x = [0.0; 3];
                    x[a] = plane - pos[a];
                    x[b] = [self.lo[b], self.hi[b]][i] - pos[b];
                    x[c] = [self.lo[c], self.hi[c]][j] - pos[c];
                    x
                };
                [
                    [corner(0, 0), corner(1, 0), corner(1, 1)],
                    [corner(0, 0), corner(1, 1), corner(0, 1)],
                ]
            })
        })
    }

    /// The solid angle the box fills seen from `pos` outside it.
    fn solid_angle(&self, pos: [f64; 3]) -> f64 {
        self.facing_triangles(pos)
            .map(|[a, b, c]| triangle_solid_angle(a, b, c))
            .sum()
    }

    /// A direction from `pos` outside the box, even over the solid angle
    /// the box fills (`solid_angle`, from [`Self::solid_angle`]): one of
    /// [`Self::facing_triangles`] chosen in proportion to its solid angle,
    /// and a direction even over it.
    fn even_direction<R: rand::Rng + ?Sized>(
        &self,
        pos: [f64; 3],
        solid_angle: f64,
        rng: &mut R,
    ) -> [f64; 3] {
        let x = rng.random::<f64>() * solid_angle;
        let mut cum = 0.0;
        let mut chosen = None;
        for [a, b, c] in self.facing_triangles(pos) {
            chosen = Some([a, b, c]);
            cum += triangle_solid_angle(a, b, c);
            if x < cum {
                break;
            }
        }
        let [a, b, c] = chosen.expect("a box seen from outside has a face facing the point");
        even_in_triangle(a, b, c, rng.random(), rng.random())
    }
}

/// Whether `tally` can score `particle`: none of its particle filters rules
/// it out.
fn scores(tally: &Tally, particle: ParticleType) -> bool {
    tally.filters.iter().all(|f| match f {
        Filter::ParticleType(p) => p.matches(particle),
        _ => true,
    })
}

/// The targets `tallies` give `particle`: the cells of the cell tallies,
/// else the boxes of the mesh tallies, that can score it. A tally binned by
/// material or surface, or with neither cells nor a mesh, gives none.
fn targets_from(
    geometry: &GeometryKind,
    tallies: &[&Tally],
    particle: ParticleType,
) -> Vec<Target> {
    let cells = geometry.cells();
    let mut targets: Vec<Target> = Vec::new();
    let mut seen_cells = std::collections::HashSet::new();
    for tally in tallies.iter().filter(|t| scores(t, particle)) {
        if tally
            .filters
            .iter()
            .any(|f| matches!(f, Filter::Material(_) | Filter::Surface(_)))
        {
            continue;
        }
        if let Some(cf) = tally.get_cell_filter() {
            for id in &cf.cell_ids {
                let Some(index) = cells.iter().position(|c| c.cell_id == Some(*id)) else {
                    continue;
                };
                if seen_cells.insert(index)
                    && let Some(t) = Target::from_cell(geometry, index)
                {
                    targets.push(t);
                }
            }
        } else if let Some(mf) = tally.get_mesh_filter() {
            let b = mf.bounding_box();
            if let Some(t) = Target::from_box([b[0], b[1], b[2]], [b[3], b[4], b[5]])
                && !targets
                    .iter()
                    .any(|o| o.cell.is_none() && o.lo == t.lo && o.hi == t.hi)
            {
                targets.push(t);
            }
        }
    }
    let world = geometry.bounding_box();
    let world_volume: f64 = (0..3)
        .map(|a| world.upper_right[a] - world.lower_left[a])
        .product();
    if world_volume.is_finite() && world_volume > 0.0 {
        targets.retain(|t| t.volume() <= MAX_TARGET_SHARE * world_volume);
    }
    if targets.len() > MAX_TARGETS {
        targets.clear();
    }
    targets
}

impl ScatterAimSetup {
    /// The aim of `particle`'s scatters for a run over `geometry` scoring
    /// `tallies` from a source that `births` sample, for its window sets
    /// among `windows` that ask for it (see
    /// [`WeightWindowBounds::scatter_aim`]), or `None` when none does or
    /// the tallies give no target worth aiming at: `cache`'s, kept from the
    /// model's last run, while it still fits, else worked out afresh and
    /// kept there.
    pub(crate) fn for_run<'w>(
        cache: &crate::variance_reduction::ScatterAimCache,
        geometry: &GeometryKind,
        tallies: &[&Tally],
        windows: impl IntoIterator<Item = &'w WeightWindowBounds>,
        particle: ParticleType,
        births: &[Particle],
    ) -> Option<std::sync::Arc<Self>> {
        let mut aimed_windows: Vec<&WeightWindowBounds> = Vec::new();
        for ww in windows {
            if ww.particle == particle
                && ww.scatter_aim
                && !aimed_windows.iter().any(|w| std::ptr::eq(*w, ww))
            {
                aimed_windows.push(ww);
            }
        }
        if aimed_windows.is_empty() {
            return None;
        }
        let targets = targets_from(geometry, tallies, particle);
        if targets.is_empty() {
            return None;
        }

        // Each cell's material, as a row of the cross-section tables; a run
        // prepares fresh copies of the materials, so they are told apart by
        // address within the run only.
        let mut materials: Vec<&std::sync::Arc<yamc_materials::material::Material>> = Vec::new();
        let cell_sigma: Vec<u32> = geometry
            .cells()
            .iter()
            .map(|cell| {
                let Some(m) = geometry.material_for(cell) else {
                    return u32::MAX;
                };
                match materials.iter().position(|k| std::sync::Arc::ptr_eq(k, m)) {
                    Some(row) => row as u32,
                    None => {
                        materials.push(m);
                        (materials.len() - 1) as u32
                    }
                }
            })
            .collect();

        let births: Vec<&Particle> = births
            .iter()
            .filter(|b| b.particle_type == particle)
            .take(DIRECT_BIRTHS)
            .collect();

        // The last run's setup fits while the targets, the cells' materials
        // (by their cross sections at a few energies, so a changed density
        // or composition tells), the windows (each by address and content)
        // and the source's births are the same. One that no longer fit could
        // only aim less well: any importance leaves every result unbiased.
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for t in &targets {
                t.cell.hash(&mut h);
                for x in t.lo.iter().chain(&t.hi) {
                    x.to_bits().hash(&mut h);
                }
            }
            cell_sigma.hash(&mut h);
            for m in &materials {
                for e in [1e-2, 1e2, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7] {
                    total_xs(m, particle, e).to_bits().hash(&mut h);
                }
            }
            for ww in &aimed_windows {
                (*ww as *const WeightWindowBounds as usize).hash(&mut h);
                ww.mesh.shape().hash(&mut h);
                for x in ww.mesh.lower_left().iter().chain(&ww.mesh.width()) {
                    x.to_bits().hash(&mut h);
                }
                for x in ww.energy_bins.iter().flatten().chain(&ww.lower_bounds) {
                    x.to_bits().hash(&mut h);
                }
            }
            for b in &births {
                for x in b.position.iter().chain([&b.energy]) {
                    x.to_bits().hash(&mut h);
                }
            }
            h.finish()
        };
        let mut kept = cache.0[kind(particle)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((k, setup)) = kept.as_ref()
            && *k == key
        {
            return setup.clone();
        }
        let setup = Self::build(
            geometry,
            particle,
            targets,
            cell_sigma,
            &materials,
            &aimed_windows,
            &births,
        )
        .map(std::sync::Arc::new);
        *kept = Some((key, setup.clone()));
        setup
    }

    fn build(
        geometry: &GeometryKind,
        particle: ParticleType,
        targets: Vec<Target>,
        cell_sigma: Vec<u32>,
        materials: &[&std::sync::Arc<yamc_materials::material::Material>],
        aimed_windows: &[&WeightWindowBounds],
        births: &[&Particle],
    ) -> Option<Self> {
        // Total cross sections per material, for optical depths.
        let (lo, hi) = (SIGMA_LO[kind(particle)], SIGMA_HI[kind(particle)]);
        let step = (hi / lo).ln() / (SIGMA_N - 1) as f64;
        let sigma: Vec<Vec<f64>> = materials
            .iter()
            .map(|m| {
                (0..SIGMA_N)
                    .map(|i| total_xs(m, particle, lo * (step * i as f64).exp()))
                    .collect()
            })
            .collect();
        let mut setup = Self {
            particle,
            targets,
            cell_sigma,
            sigma,
            windows: Vec::new(),
        };
        let mut aimed = setup
            .aimed_targets(geometry, aimed_windows, births)
            .into_iter();
        setup.targets.retain(|_| aimed.next() == Some(true));
        if setup.targets.is_empty() {
            return None;
        }
        let targets = &setup.targets;

        let windows = aimed_windows
            .iter()
            .map(|ww| {
                let nv = ww.num_voxels();
                let groups = ww.n_groups();
                let mut scale = vec![0.0; targets.len() * groups];
                let mut best = vec![0.0f64; groups];
                for (t, target) in targets.iter().enumerate() {
                    let Some(voxel) = ww.mesh.get_bin(target.point) else {
                        continue;
                    };
                    for g in 0..groups {
                        if let Some((lower, _)) = ww.bounds_near(g * nv + voxel, target.point)
                            && lower > 0.0
                        {
                            scale[t * groups + g] = 1.0 / (target.chord * lower);
                            best[g] = best[g].max(1.0 / lower);
                        }
                    }
                }
                let (sight, near) = setup.sight_of(ww, geometry, &scale, &best);
                WindowAim {
                    address: *ww as *const WeightWindowBounds as usize,
                    scale,
                    best,
                    sight,
                    near,
                }
            })
            .collect();
        setup.windows = windows;
        Some(setup)
    }

    /// Per target, whether scatters are aimed at it: not when, in every
    /// window set of `aimed_windows`, the source's particles (`births`,
    /// taken as emitted evenly) arriving uncollided carry at least
    /// [`DIRECT_SHARE`] of the source's importance there. The importance
    /// they carry is their expected uncollided track length in the target
    /// times its scale (see [`WindowAim::scale`]), the source's the inverse
    /// of the lower bound where it is born, and a target's share of the
    /// latter is taken to be even among the targets.
    fn aimed_targets(
        &self,
        geometry: &GeometryKind,
        aimed_windows: &[&WeightWindowBounds],
        births: &[&Particle],
    ) -> Vec<bool> {
        let n = self.targets.len();
        if births.is_empty() {
            return vec![true; n];
        }
        let mut aimed = vec![false; n];
        for ww in aimed_windows {
            let nv = ww.num_voxels();
            let mut own = 0.0;
            let mut direct = vec![0.0f64; n];
            let mut next = uniforms(0x5EED_D12E);
            for b in births {
                let Some(bin) = ww.locate(b.position, b.energy) else {
                    continue;
                };
                let Some((lower, _)) = ww.bounds_near(bin, b.position) else {
                    continue;
                };
                if lower.is_nan() || lower <= 0.0 {
                    continue;
                }
                own += 1.0 / lower;
                let g = bin / nv;
                for (t, target) in self.targets.iter().enumerate() {
                    let Some(lower_there) = ww
                        .mesh
                        .get_bin(target.point)
                        .and_then(|v| ww.bounds_near(g * nv + v, target.point))
                        .map(|b| b.0)
                    else {
                        continue;
                    };
                    if lower_there.is_nan() || lower_there <= 0.0 {
                        continue;
                    }
                    // The expected uncollided track length in the target:
                    // its box's volume times the mean, over even points of
                    // the box, of the uncollided flux there.
                    let mut flux = 0.0;
                    for _ in 0..DIRECT_POINTS {
                        let q = [0, 1, 2]
                            .map(|a| target.lo[a] + next() * (target.hi[a] - target.lo[a]));
                        if target.cell.is_some_and(|c| {
                            geometry.find_cell_index((q[0], q[1], q[2])) != Some(c)
                        }) {
                            continue;
                        }
                        let d = [0, 1, 2].map(|a| q[a] - b.position[a]);
                        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if r <= 0.0 {
                            continue;
                        }
                        let dir = d.map(|x| x / r);
                        let (mut tau, mut reached) = (0.0, false);
                        walk(
                            geometry,
                            0,
                            b.position,
                            dir,
                            None,
                            |cell: usize, s: f64, len: f64| {
                                tau += self.sigma_at(cell, b.energy) * len.min(r - s).max(0.0);
                                reached = s + len >= r;
                                !reached && tau <= TRACE_TAU
                            },
                        );
                        if reached && tau <= TRACE_TAU {
                            flux += (-tau).exp() / (4.0 * std::f64::consts::PI * r * r);
                        }
                    }
                    direct[t] += target.volume() * flux
                        / DIRECT_POINTS as f64
                        / (target.chord * lower_there);
                }
            }
            // A source born outside these windows tells nothing.
            for t in 0..n {
                aimed[t] |= own <= 0.0 || direct[t] * (n as f64) < DIRECT_SHARE * own;
            }
        }
        aimed
    }

    /// The particle's total macroscopic cross section in `cell` at
    /// `energy`.
    #[inline]
    fn sigma_at(&self, cell: usize, energy: f64) -> f64 {
        let Some(&row) = self.cell_sigma.get(cell) else {
            return 0.0;
        };
        if row == u32::MAX {
            return 0.0;
        }
        let t = &self.sigma[row as usize];
        let (lo, hi) = (SIGMA_LO[kind(self.particle)], SIGMA_HI[kind(self.particle)]);
        let step = (hi / lo).ln() / (SIGMA_N - 1) as f64;
        let x = ((energy.clamp(lo, hi) / lo).ln() / step).min((SIGMA_N - 1) as f64 - 1e-9);
        let i = x as usize;
        let f = x - i as f64;
        t[i] * (1.0 - f) + t[i + 1] * f
    }

    /// The expected uncollided track length along the ray from `pos`
    /// heading `dir` at `energy` in each of `active`'s targets (index, and
    /// where the ray enters and leaves its box), added to `lengths`,
    /// following the ray no further than optical depth `max_tau` or the
    /// farthest box exit.
    ///
    /// With `beat` = (`value`, `scales`), the ray is also left once no
    /// target's length times its scale can exceed `value` any more: the
    /// length so far plus the rest of its box's chord, uncollided at most
    /// `exp(-tau)`. Whether some target beats `value` is then the same as
    /// if the ray were followed on.
    #[allow(clippy::too_many_arguments)]
    fn track(
        &self,
        geometry: &GeometryKind,
        config: usize,
        pos: [f64; 3],
        dir: [f64; 3],
        energy: f64,
        max_tau: f64,
        beat: Option<(f64, &[f64])>,
        active: &[(usize, f64, f64)],
        lengths: &mut [f64],
    ) {
        let reach = active.iter().map(|a| a.2).fold(0.0, f64::max);
        let mut tau = 0.0;
        walk(
            geometry,
            config,
            pos,
            dir,
            None,
            |cell: usize, s: f64, d: f64| {
                let sigma = self.sigma_at(cell, energy);
                gather(
                    active,
                    lengths,
                    tau,
                    sigma,
                    s,
                    |t, enter, leave| match self.targets[t].cell {
                        Some(c) if c == cell => Some((s, s + d)),
                        Some(_) => None,
                        None => Some((s.max(enter), (s + d).min(leave))),
                    },
                );
                tau += sigma * d;
                let end = s + d;
                tau <= max_tau
                    && end < reach
                    && beat.is_none_or(|(value, scales)| {
                        can_beat(active, scales, lengths, tau, end, value)
                    })
            },
        );
    }

    /// Whether bin `bin` of `wa`'s window set aims: a neutron's when its
    /// voxel sees a target (see [`sight_of`](Self::sight_of)), a photon's,
    /// with `from_neighbours`, when its voxel or one of the 26 around it
    /// does, at the same group.
    ///
    /// A voxel that touches a photon duct only along an edge can have no
    /// point that sees the detector, so a photon scattered there into the
    /// duct went unaimed and arrived far above the windows, one history
    /// carrying a run; the voxel beside it, across the edge, sees down the
    /// duct. On default windows behind an offset duct in 90 cm of
    /// concrete this raised the photon figure of merit by a third to nearly
    /// double on three window sets of four, where 9 to 56 runs of 1,000 had
    /// held half the variance and now more than 100 did. Behind the coupled
    /// offset duct one set of four had half its variance in one run; this
    /// raised its figure of merit ninefold and left the others within 3%.
    /// Through slabs, where it only adds aiming, it moved the figure of
    /// merit by -16% to +3%. For neutrons it cost a fifth to two fifths
    /// through concrete and behind an offset duct, so their voxels judge
    /// sight alone, and so do photons' in a weight window generation's
    /// passes: there it doubled the generation's CPU on one tungsten slab
    /// of four and left the coupled duct's windows a fifth worse.
    fn in_sight(&self, wa: &WindowAim, bin: usize, from_neighbours: bool) -> bool {
        let table = if self.particle == ParticleType::Photon && from_neighbours {
            &wa.near
        } else {
            &wa.sight
        };
        table.get(bin).copied().unwrap_or(false)
    }

    /// The energy (eV) sight is judged at for group `g` of `ww`: the
    /// middle of the group, or [`SIGHT_ENERGY`] without groups.
    fn sight_energy(&self, ww: &WeightWindowBounds, g: usize) -> f64 {
        match ww.energy_bins.as_ref() {
            Some(b) if g + 1 < b.len() => (b[g].max(1e-5) * b[g + 1]).sqrt(),
            _ => SIGHT_ENERGY[kind(self.particle)],
        }
    }

    /// Which bins of window set `ww` (its targets' `scale`s and its `best`
    /// importances per group as in [`WindowAim`]) see a target, and which
    /// have a voxel that does among the 27 around and including their own,
    /// at the same group. A bin sees a target when, from a point in its
    /// voxel, an uncollided ray toward a point in the target's box, at the
    /// middle energy of the bin's group, carries the target's streaming
    /// importance (the expected uncollided length in it times its scale) to
    /// at least [`SIGHT_GAIN`] times the bin's own.
    ///
    /// First [`SIGHT_LINES`] lines through each target credit every voxel
    /// they cross with the importance a ray from there back along the line
    /// carries ([`cast_line`](Self::cast_line)). Then each voxel that a
    /// line saw a target from, or that lies next to one, decides with its
    /// own rays ([`see_from`](Self::see_from)) for the groups the lines saw
    /// so; every other bin sees none. Worked out up front, in parallel, and
    /// the same whichever thread works out what.
    fn sight_of(
        &self,
        ww: &WeightWindowBounds,
        geometry: &GeometryKind,
        scale: &[f64],
        best: &[f64],
    ) -> (Vec<bool>, Vec<bool>) {
        use rayon::prelude::*;
        let nv = ww.num_voxels();
        let groups = best.len();
        let energy: Vec<f64> = (0..groups).map(|g| self.sight_energy(ww, g)).collect();
        // The streaming importance each bin needs to see: none it could
        // reach where its window cannot gain from a target.
        let need: Vec<f64> = (0..nv * groups)
            .map(|bin| {
                let lower = ww.bounds_at(bin).map_or(-1.0, |b| b.0);
                if lower.is_nan() || lower <= 0.0 || best[bin / nv] * lower < MIN_GAIN {
                    f64::INFINITY
                } else {
                    SIGHT_GAIN / lower
                }
            })
            .collect();
        let least: Vec<f64> = (0..groups)
            .map(|g| {
                need[g * nv..(g + 1) * nv]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let lines: Vec<(usize, usize)> = (0..self.targets.len())
            .flat_map(|t| (0..SIGHT_LINES).map(move |k| (t, k)))
            .collect();
        let carried = lines
            .par_iter()
            .fold(
                || {
                    (
                        vec![0.0f64; nv * groups],
                        NeighborLists::new(geometry.cells().len()),
                    )
                },
                |(mut carried, mut neighbours), &(t, k)| {
                    self.cast_line(
                        ww,
                        geometry,
                        &mut neighbours,
                        (t, k),
                        &energy,
                        &least,
                        &scale[t * groups..(t + 1) * groups],
                        &mut carried,
                    );
                    (carried, neighbours)
                },
            )
            .map(|(carried, _)| carried)
            .reduce(
                || vec![0.0f64; nv * groups],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = x.max(y);
                    }
                    a
                },
            );
        // A voxel tries its own rays for each group a line saw it or a
        // voxel around it from.
        let lines_see: Vec<bool> = carried.iter().zip(&need).map(|(c, n)| c >= n).collect();
        let shape = ww.mesh.shape();
        let candidates: Vec<(usize, Vec<bool>)> = (0..nv)
            .into_par_iter()
            .filter_map(|voxel| {
                let wanted: Vec<bool> = (0..groups)
                    .map(|g| {
                        need[g * nv + voxel].is_finite()
                            && around(shape, voxel).any(|v| lines_see[g * nv + v])
                    })
                    .collect();
                wanted.contains(&true).then_some((voxel, wanted))
            })
            .collect();
        let seen: Vec<(usize, Vec<bool>)> = candidates
            .par_iter()
            .map(|(voxel, wanted)| {
                let need: Vec<f64> = (0..groups).map(|g| need[g * nv + voxel]).collect();
                let seen = self.see_from(ww, geometry, scale, &energy, &need, *voxel, wanted);
                (*voxel, seen)
            })
            .collect();
        let mut sight = vec![false; nv * groups];
        for (voxel, seen) in seen {
            for (g, &s) in seen.iter().enumerate() {
                sight[g * nv + voxel] = s;
            }
        }
        let near = (0..nv * groups)
            .into_par_iter()
            .map(|bin| around(shape, bin % nv).any(|v| sight[(bin / nv) * nv + v]))
            .collect();
        (sight, near)
    }

    /// Line `line` (target, number) of [`sight_of`](Self::sight_of): from a
    /// point drawn in the target's box, in a direction drawn over the
    /// sphere. Each voxel the line crosses is credited (`carried`, per bin,
    /// the most so far) with the streaming importance a ray from where the
    /// line enters it, heading back along the line through the box, would
    /// carry; inside the box, with the more of the two a ray heading either
    /// way from the voxel's far side would.
    #[allow(clippy::too_many_arguments)]
    fn cast_line(
        &self,
        ww: &WeightWindowBounds,
        geometry: &GeometryKind,
        neighbours: &mut NeighborLists,
        (t, k): (usize, usize),
        energy: &[f64],
        least: &[f64],
        scale: &[f64],
        carried: &mut [f64],
    ) {
        let groups = energy.len();
        let nv = ww.num_voxels();
        let target = &self.targets[t];
        let mut next = uniforms(((t as u64) << 32) ^ k as u64 ^ LINE_SEED);
        let q = [0, 1, 2].map(|a| target.lo[a] + next() * (target.hi[a] - target.lo[a]));
        let z = 1.0 - 2.0 * next();
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = std::f64::consts::TAU * next();
        let u = [r * phi.cos(), r * phi.sin(), z];
        let v = u.map(|x| -x);
        let (Some((_, b)), Some((_, a))) = (
            ray_box(q, u, target.lo, target.hi),
            ray_box(q, v, target.lo, target.hi),
        ) else {
            return;
        };
        // The line's stretches in the box, at `x` from `-a` to `b` along u.
        let mut inside: Vec<(usize, f64, f64)> = Vec::new();
        for (dir, sign, end) in [(v, -1.0, a), (u, 1.0, b)] {
            walk(
                geometry,
                0,
                q,
                dir,
                Some(&mut *neighbours),
                |cell: usize, s: f64, d: f64| {
                    let e = (s + d).min(end);
                    if e > s {
                        inside.push(if sign > 0.0 {
                            (cell, s, e)
                        } else {
                            (cell, -e, -s)
                        });
                    }
                    s + d < end
                },
            );
        }
        inside.sort_by(|p, q| p.1.total_cmp(&q.1));
        let in_target = |cell: usize| target.cell.is_none_or(|c| c == cell);
        // The expected uncollided length in the target of a ray along the
        // line from `x` to `-a` (`back`) or to `b`, at group `g`.
        let gathered = |g: usize, x: f64, back: bool| -> f64 {
            let mut tau = 0.0_f64;
            let mut len = 0.0_f64;
            let mut add = |&(cell, x0, x1): &(usize, f64, f64)| {
                let (y0, y1) = if back {
                    (x0, x1.min(x))
                } else {
                    (x0.max(x), x1)
                };
                if y1 <= y0 {
                    return;
                }
                let sigma = self.sigma_at(cell, energy[g]);
                let l = y1 - y0;
                if in_target(cell) {
                    let through = if sigma * l > 1e-9 {
                        (1.0 - (-sigma * l).exp()) / sigma
                    } else {
                        l
                    };
                    len += (-tau).exp() * through;
                }
                tau += sigma * l;
            };
            if back {
                inside.iter().rev().for_each(&mut add);
            } else {
                inside.iter().for_each(&mut add);
            }
            len
        };
        if let (Some(&(_, lo, _)), Some(&(_, _, hi))) = (inside.first(), inside.last()) {
            let at = |x: f64| [0, 1, 2].map(|i| q[i] + u[i] * x);
            let span = hi - lo;
            for c in ww.mesh.bins_crossed_iter(at(lo), at(hi), u) {
                let x0 = lo + c.start_fraction * span;
                let x1 = x0 + c.length_fraction * span;
                for g in 0..groups {
                    let value = gathered(g, x1, true).max(gathered(g, x0, false)) * scale[g];
                    let slot = &mut carried[g * nv + c.bin];
                    *slot = slot.max(value);
                }
            }
        }
        let mut act = vec![false; groups];
        let mut tau = vec![0.0f64; groups];
        let mut crossed = Vec::new();
        // Out along u a ray heading back enters the box at `b`; out along
        // v, at `-a`.
        for (dir, skip, enter, back) in [(u, b, b, true), (v, a, -a, false)] {
            let carry: Vec<f64> = (0..groups)
                .map(|g| gathered(g, enter, back) * scale[g])
                .collect();
            let limit: Vec<f64> = (0..groups)
                .map(|g| (carry[g] * BEAT_MARGIN / least[g]).ln().min(TRACE_TAU))
                .collect();
            for g in 0..groups {
                act[g] = least[g].is_finite() && carry[g] > 0.0 && limit[g] >= 0.0;
                tau[g] = 0.0;
            }
            if !act.contains(&true) {
                continue;
            }
            walk(
                geometry,
                0,
                q,
                dir,
                Some(&mut *neighbours),
                LineRay {
                    sigma: |cell, energy| self.sigma_at(cell, energy),
                    mesh: &ww.mesh,
                    origin: q,
                    dir,
                    skip,
                    energy,
                    carry: &carry,
                    limit: &limit,
                    act: &mut act,
                    tau: &mut tau,
                    carried,
                    crossed: &mut crossed,
                },
            );
        }
    }

    /// Which of `voxel`'s `wanted` groups see a target (each needing its
    /// `need`, see [`sight_of`](Self::sight_of)) along the voxel's own
    /// rays: from [`SIGHT_POINTS`] points in it, each toward
    /// [`SIGHT_TARGET_POINTS`] points in the targets' boxes, drawn from
    /// the voxel alone. One geometry walk per ray for all the groups still
    /// open, each with its own optical depth: from the voxel, or backward
    /// from the target where the point lies in a cell with free-form
    /// surfaces (see [`BackwardRay`]).
    #[allow(clippy::too_many_arguments)]
    fn see_from(
        &self,
        ww: &WeightWindowBounds,
        geometry: &GeometryKind,
        scale: &[f64],
        energy: &[f64],
        need: &[f64],
        voxel: usize,
        wanted: &[bool],
    ) -> Vec<bool> {
        let groups = energy.len();
        let mut open = wanted.to_vec();
        let mut seen = vec![false; groups];
        let shape = ww.mesh.shape();
        let idx = [
            voxel % shape[0],
            (voxel / shape[0]) % shape[1],
            voxel / (shape[0] * shape[1]),
        ];
        let ll = ww.mesh.lower_left();
        let w = ww.mesh.width();
        let mut next = uniforms(voxel as u64);
        let mut neighbours = NeighborLists::new(geometry.cells().len());
        // Per group along one ray: still traced, its optical depth, its
        // expected uncollided length in the target.
        let mut act = vec![false; groups];
        let mut tau = vec![0.0f64; groups];
        let mut len = vec![0.0f64; groups];
        let mut beyond: Vec<(usize, f64)> = Vec::new();
        'search: for _ in 0..SIGHT_POINTS {
            let p = [0, 1, 2].map(|a| ll[a] + (idx[a] as f64 + next()) * w[a]);
            let backward = geometry
                .find_cell_index_in((p[0], p[1], p[2]), 0)
                .is_some_and(|c| geometry.cells()[c].has_free_form);
            for k in 0..SIGHT_TARGET_POINTS {
                if !open.contains(&true) {
                    break 'search;
                }
                let t = k % self.targets.len();
                let target = &self.targets[t];
                let q = [0, 1, 2].map(|a| target.lo[a] + next() * (target.hi[a] - target.lo[a]));
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if n <= 0.0 {
                    // The point is in the target.
                    for g in 0..groups {
                        seen[g] |= open[g];
                    }
                    break 'search;
                }
                let dir = [d[0] / n, d[1] / n, d[2] / n];
                let Some((enter, leave)) = ray_box(p, dir, target.lo, target.hi) else {
                    continue;
                };
                let scale = &scale[t * groups..(t + 1) * groups];
                // Only groups the whole crossing, uncollided, could satisfy.
                let mut any = false;
                for g in 0..groups {
                    act[g] = open[g] && scale[g] > 0.0 && (leave - enter) * scale[g] >= need[g];
                    any |= act[g];
                    tau[g] = 0.0;
                    len[g] = 0.0;
                }
                if !any {
                    continue;
                }
                if backward {
                    // Backward from the point aimed at: first what lies beyond
                    // it in the box, which the particle crosses last.
                    beyond.clear();
                    let rest = leave - n;
                    if rest > 0.0 {
                        walk(
                            geometry,
                            0,
                            q,
                            dir,
                            Some(&mut neighbours),
                            |cell: usize, s: f64, d: f64| {
                                beyond.push((cell, d.min(rest - s)));
                                s + d < rest
                            },
                        );
                    }
                    let mut ray = BackwardRay {
                        sigma: |cell, energy| self.sigma_at(cell, energy),
                        target_cell: target.cell,
                        skip: n - enter,
                        far: n,
                        energy,
                        need,
                        scale,
                        act: &mut act,
                        tau: &mut tau,
                        len: &mut len,
                        arrived: false,
                    };
                    for &(cell, l) in beyond.iter().rev() {
                        if l > 0.0 {
                            ray.precede(cell, l);
                        }
                    }
                    walk(
                        geometry,
                        0,
                        q,
                        dir.map(|x| -x),
                        Some(&mut neighbours),
                        &mut ray,
                    );
                    for g in 0..groups {
                        if ray.sees(g) {
                            seen[g] = true;
                            open[g] = false;
                        }
                    }
                    continue;
                }
                let traced = act.clone();
                walk(
                    geometry,
                    0,
                    p,
                    dir,
                    Some(&mut neighbours),
                    SightRay {
                        sigma: |cell, energy| self.sigma_at(cell, energy),
                        target_cell: target.cell,
                        enter,
                        leave,
                        energy,
                        need,
                        scale,
                        act: &mut act,
                        tau: &mut tau,
                        len: &mut len,
                    },
                );
                for g in 0..groups {
                    if traced[g] && len[g] * scale[g] >= need[g] {
                        seen[g] = true;
                        open[g] = false;
                    }
                }
            }
        }
        seen
    }

    /// The aim for the scatter of `particle` (of this setup's kind) about
    /// to collide, when its window set (among `windows`) asks for one and
    /// its bin aims (see [`in_sight`](Self::in_sight), with
    /// `from_neighbours`).
    pub(crate) fn for_collision<'a>(
        &'a self,
        windows: &[&'a WeightWindowBounds],
        geometry: &'a GeometryKind,
        particle: &Particle,
        from_neighbours: bool,
    ) -> Option<ScatterAim<'a>> {
        let ww = *windows
            .iter()
            .find(|w| w.particle == self.particle && w.scatter_aim)?;
        let address = ww as *const WeightWindowBounds as usize;
        let wa = self.windows.iter().find(|w| w.address == address)?;
        let bin = ww.locate(particle.position, particle.energy)?;
        let nv = ww.num_voxels();
        let lower = ww.bounds_at(bin)?.0;
        if lower.is_nan() || lower <= 0.0 || wa.best[bin / nv] * lower < MIN_GAIN {
            return None;
        }
        if !self.in_sight(wa, bin, from_neighbours) {
            return None;
        }
        Some(ScatterAim {
            setup: self,
            wa,
            ww,
            geometry,
            config: particle.configuration as usize,
        })
    }
}

/// The aim of one scatter (see the module docs).
pub(crate) struct ScatterAim<'a> {
    setup: &'a ScatterAimSetup,
    wa: &'a WindowAim,
    ww: &'a WeightWindowBounds,
    geometry: &'a GeometryKind,
    config: usize,
}

/// The outcome a [`ScatterAim`] kept.
pub(crate) struct Aimed {
    pub(crate) mu: f64,
    /// The azimuth drawn with it (the particle heads at azimuth + offset).
    pub(crate) phi: f64,
    /// Its energy (eV) as `draw` gave it.
    pub(crate) energy: f64,
    /// What the weight is multiplied by.
    pub(crate) factor: f64,
    /// Whether its streaming importance chose it: the particle is then not
    /// rouletted until its next collision.
    pub(crate) streams: bool,
    /// For a pair (see [`ScatterAim::resample_pair`]), the same for the
    /// photon heading the other way.
    pub(crate) streams_back: bool,
}

impl ScatterAim<'_> {
    /// The importance of leaving `pos` heading `dir` at `energy`: the
    /// larger of the inverse window toward `dir` and the streaming
    /// importance, and whether streaming set it. `None` without a window.
    fn importance(&self, pos: [f64; 3], dir: [f64; 3], energy: f64) -> Option<(f64, bool)> {
        let ww = self.ww;
        let bin = ww.locate(pos, energy)?;
        let windowed = ww
            .bounds_toward(bin, pos, dir)
            .and_then(|(lower, _)| (lower > 0.0).then_some(1.0 / lower))?;
        let groups = self.wa.best.len();
        let g = bin / ww.num_voxels();
        // Targets whose box the ray crosses and whose whole crossing could
        // beat the window: the uncollided length in a target is at most
        // its box's chord.
        let mut active = [(0usize, 0.0f64, 0.0f64); MAX_TARGETS];
        let mut scales = [0.0f64; MAX_TARGETS];
        let mut n = 0;
        for (t, target) in self.setup.targets.iter().enumerate() {
            let scale = self.wa.scale[t * groups + g];
            if scale <= 0.0 {
                continue;
            }
            let Some((enter, leave)) = ray_box(pos, dir, target.lo, target.hi) else {
                continue;
            };
            if (leave - enter) * scale <= windowed {
                continue;
            }
            active[n] = (t, enter, leave);
            scales[n] = scale;
            n += 1;
        }
        if n == 0 {
            return Some((windowed, false));
        }
        let mut lengths = [0.0f64; MAX_TARGETS];
        self.setup.track(
            self.geometry,
            self.config,
            pos,
            dir,
            energy,
            TRACE_TAU,
            Some((windowed, &scales[..n])),
            &active[..n],
            &mut lengths[..n],
        );
        let streamed = (0..n).map(|k| lengths[k] * scales[k]).fold(0.0, f64::max);
        Some(if streamed > windowed {
            (streamed, true)
        } else {
            (windowed, false)
        })
    }

    /// Draws (cosine, outgoing energy, trial count) triples from the
    /// physical sampler `draw`, [`CANDIDATES_WITH_TOWARD`] of them, or
    /// [`CANDIDATES`] if `toward` is balanced, or
    /// [`CANDIDATES_WITHOUT_TOWARD`] if it is `None`, each with an even
    /// azimuth (the particle heading at azimuth + `offset`), and keeps one
    /// (see [`pick`]).
    ///
    /// With `toward`, from outside the targets' boxes it also draws
    /// [`TOWARD`] outcomes
    /// heading into the boxes (of evenly chosen targets), at even points of
    /// a box or evenly over the solid angle it fills (see [`EVEN_OVER_BOX`]).
    /// Each stands for its physical density over its density of being drawn
    /// so, over [`TOWARD`], and the physical draws heading into a box stand
    /// for nothing: each direction is covered once, so the expectation is
    /// unchanged. A streaming direction too narrow for the physical draws
    /// to find is then found every time, with the small weight its physical
    /// density gives it. Balanced, every outcome stands for its physical
    /// density over the two ways of drawing it combined (see
    /// [`Toward::balanced`]).
    pub(crate) fn resample<R: rand::Rng + ?Sized>(
        &self,
        particle: &Particle,
        offset: f64,
        rng: &mut R,
        draw: impl FnMut(&mut R) -> (f64, f64, u32),
        toward: Option<&Toward>,
    ) -> Aimed {
        let pos = particle.position;
        let mut fallback = None;
        choose(
            &self.setup.targets,
            pos,
            particle.direction,
            offset,
            false,
            rng,
            draw,
            toward,
            |dir, energy| {
                // A candidate without a window (its energy outside the
                // bins) takes the importance of the particle before the
                // scatter.
                let (i, streams) = self.importance(pos, dir, energy).unwrap_or_else(|| {
                    let i = *fallback.get_or_insert_with(|| {
                        self.importance(pos, particle.direction, particle.energy)
                            .map_or(1.0, |(i, _)| i)
                    });
                    (i, false)
                });
                (i, u8::from(streams))
            },
        )
    }

    /// Aims the two photons of a positron's annihilation, `particle` and
    /// one heading the other way, born together with the same energy and
    /// weight: draws the axis they share as [`resample`](Self::resample)
    /// draws an even emission's direction ([`CANDIDATES_WITH_TOWARD`] even
    /// axes and [`TOWARD`] toward the targets), a candidate's importance the
    /// sum of its two photons', and keeps one. The kept axis is `particle`'s
    /// direction (rotated from it by the cosine and azimuth returned), its
    /// factor multiplies both weights, and `streams_back` says whether the
    /// other photon streams.
    ///
    /// The pair's score is the same with the two swapped, so an axis drawn
    /// toward the targets counts as drawn at the mean of its two
    /// directions' densities, and an even axis along which either photon
    /// heads into a target's box stands for nothing: each axis is covered
    /// once.
    pub(crate) fn resample_pair<R: rand::Rng + ?Sized>(
        &self,
        particle: &Particle,
        rng: &mut R,
    ) -> Aimed {
        let pos = particle.position;
        let energy = particle.energy;
        let mut fallback = None;
        let mut one = |dir: [f64; 3]| {
            self.importance(pos, dir, energy).unwrap_or_else(|| {
                let i = *fallback.get_or_insert_with(|| {
                    self.importance(pos, particle.direction, energy)
                        .map_or(1.0, |(i, _)| i)
                });
                (i, false)
            })
        };
        // Even emission: the cosine's density is 1/2, drawn in one trial.
        let trial_density = |_mu: f64| (0.5, energy);
        choose(
            &self.setup.targets,
            pos,
            particle.direction,
            0.0,
            true,
            rng,
            |rng| (rng.random_range(-1.0..1.0), energy, 1),
            Some(&Toward {
                trial_density: &trial_density,
                balanced: false,
            }),
            |dir, _| {
                let (i, streams) = one(dir);
                let (i_back, streams_back) = one([-dir[0], -dir[1], -dir[2]]);
                (i + i_back, u8::from(streams) | u8::from(streams_back) << 1)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kept candidate's factor times any function of it averages, over
    /// the uniform the pick is made from, to the worth-weighted sum of the
    /// function over the candidates, however lopsided their importances,
    /// and a candidate of worth 0 is never kept.
    #[test]
    fn pick_is_unbiased() {
        let even = [0.125; 8];
        let cases: [(&[f64], &[f64]); 9] = [
            (&even, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            (&even, &[1e-9, 1e-9, 1e-9, 1e4, 1e-9, 1e-9, 1e-9, 1e-9]),
            (&even, &[0.0, 0.0, 3.0, 0.0, 7.0, 0.0, 0.0, 0.0]),
            (&even, &[0.0; 8]),
            (&even, &[1e300, 1e-300, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            (
                &[0.0, 0.25, 0.25, 0.0, 0.25, 0.25, 0.0, 3e-3],
                &[0.5, 0.5, 0.4, 0.5, 0.6, 0.5, 0.5, 1.25e5],
            ),
            (&[0.2, 0.2, 0.0, 0.2, 0.2, 0.2, 0.0, 0.7], &[0.0; 8]),
            (
                &[1e-6, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.1],
                &[1e9, 1.0, 0.0, 2.0, 5.0, 5.0, 5.0, 1e-9],
            ),
            (
                &[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                &[1.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 1e3],
            ),
        ];
        let f = [3.0, -1.0, 0.5, 7.0, 2.0, -4.0, 11.0, 0.25];
        let steps = 2_000_000;
        for (worth, imp) in cases {
            let want: f64 = worth.iter().zip(f).map(|(w, f)| w * f).sum();
            let mut got = 0.0;
            for k in 0..steps {
                let (j, factor) = pick(worth, imp, (k as f64 + 0.5) / steps as f64);
                assert!(worth[j] > 0.0, "kept a candidate of worth 0");
                got += factor * f[j];
            }
            got /= steps as f64;
            assert!(
                (got - want).abs() < 1e-4 * (1.0 + want.abs()),
                "{worth:?} {imp:?}: {got} vs {want}"
            );
        }
        assert_eq!(pick(&[0.0; 4], &[1.0; 4], 0.5), (0, 0.0));
    }

    #[test]
    fn azimuth_of_inverts_the_rotation() {
        let mut next = uniforms(7);
        let mut dirs: Vec<[f64; 3]> = vec![[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
        for _ in 0..200 {
            let z: f64 = 2.0 * next() - 1.0;
            let r = (1.0 - z * z).sqrt();
            let p = std::f64::consts::TAU * next();
            dirs.push([r * p.cos(), r * p.sin(), z]);
        }
        for (i, &u) in dirs.iter().enumerate() {
            for &d in dirs.iter().skip(i + 1).take(20) {
                let mu = (u[0] * d[0] + u[1] * d[1] + u[2] * d[2]).clamp(-1.0, 1.0);
                if mu.abs() > 1.0 - 1e-9 {
                    continue;
                }
                let back = rotate_direction_fast(u[0], u[1], u[2], mu, azimuth_of(u, mu, d));
                for a in 0..3 {
                    assert!((back[a] - d[a]).abs() < 1e-9, "{u:?} {d:?} {back:?}");
                }
            }
        }
    }

    /// The kept outcome's factor times `f` of its direction, averaged over
    /// `samples` aimed draws with an outcome toward `target`, and the plain
    /// physical mean of `f`, each with its standard error, and how many
    /// aimed draws kept a direction into the box.
    #[allow(clippy::type_complexity)]
    fn aimed_and_physical(
        draw: impl Fn(&mut rand::rngs::StdRng) -> (f64, f64, u32) + Copy,
        trial_density: &dyn Fn(f64) -> (f64, f64),
        balanced: bool,
        offset: f64,
        samples: usize,
    ) -> ((f64, f64), (f64, f64), usize) {
        use rand::SeedableRng;
        let target = Target {
            cell: None,
            lo: [2.0, -1.0, 8.0],
            hi: [4.0, 1.0, 10.0],
            point: [3.0, 0.0, 9.0],
            chord: 1.0,
        };
        let pos = [0.0, 0.0, 0.0];
        let n = (0.3f64 * 0.3 + 0.2 * 0.2 + 0.9 * 0.9).sqrt();
        let u = [0.3 / n, -0.2 / n, 0.9 / n];
        let in_box =
            |dir: [f64; 3]| ray_box(pos, dir, target.lo, target.hi).is_some_and(|(e, l)| l > e);
        let f = |dir: [f64; 3]| {
            if in_box(dir) {
                200.0 * (1.0 + dir[0])
            } else {
                1.0 + dir[2]
            }
        };
        let toward = Toward {
            trial_density,
            balanced,
        };
        let mean_err = |sum: f64, sq: f64, n: usize| {
            let m = sum / n as f64;
            (m, ((sq / n as f64 - m * m) / n as f64).sqrt())
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let (mut sum, mut sq, mut kept_in_box) = (0.0, 0.0, 0);
        for _ in 0..samples {
            let aimed = choose(
                std::slice::from_ref(&target),
                pos,
                u,
                offset,
                false,
                &mut rng,
                draw,
                Some(&toward),
                |dir, _| (if in_box(dir) { 1e3 } else { 1.0 }, 0),
            );
            let dir = rotate_direction_fast(u[0], u[1], u[2], aimed.mu, aimed.phi + offset);
            kept_in_box += usize::from(in_box(dir));
            let x = aimed.factor * f(dir);
            sum += x;
            sq += x * x;
        }
        let aimed = mean_err(sum, sq, samples);
        let (mut sum, mut sq) = (0.0, 0.0);
        let physical = 10 * samples;
        for _ in 0..physical {
            let (mu, _, _) = draw(&mut rng);
            let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            let x = f(rotate_direction_fast(u[0], u[1], u[2], mu, phi));
            sum += x;
            sq += x * x;
        }
        (aimed, mean_err(sum, sq, physical), kept_in_box)
    }

    /// An aimed scatter or emission with an outcome drawn toward a box
    /// target leaves the expectation of any function of the outgoing
    /// direction unchanged: against direct physical sampling, for a
    /// function large in the box's narrow cone and an importance that
    /// favours it, both for a Klein-Nishina sampler with a rejection step
    /// of unknown acceptance (the photon heading at azimuth + pi) and for
    /// even emission.
    #[test]
    fn outcomes_toward_a_target_leave_expectations_unchanged() {
        use yamc_element::photon::{klein_nishina, klein_nishina_density};
        let alpha = 0.3;
        let accept = |mu: f64| 0.2 + 0.8 * (0.5 * (1.0 + mu)).powi(3);
        let compton = move |rng: &mut rand::rngs::StdRng| {
            let mut trials = 0;
            loop {
                trials += 1;
                let (alpha_out, mu) = klein_nishina(alpha, rng);
                if rng.random::<f64>() < accept(mu) {
                    return (mu, alpha_out, trials);
                }
            }
        };
        let compton_density = move |mu: f64| (klein_nishina_density(alpha, mu) * accept(mu), 0.0);
        let even = |rng: &mut rand::rngs::StdRng| (rng.random_range(-1.0..1.0), 0.0, 1);
        let even_density = |_mu: f64| (0.5, 0.0);
        // Sharply forward, as coherent scattering is at high energy: density
        // k e^(k (mu - 1)) / (1 - e^(-2k)), drawn by inverting its
        // distribution.
        let k = 30.0f64;
        let peaked = move |rng: &mut rand::rngs::StdRng| {
            let x: f64 = rng.random();
            let mu = 1.0 + (x + (1.0 - x) * (-2.0 * k).exp()).ln() / k;
            (mu.clamp(-1.0, 1.0), 0.0, 1)
        };
        let peaked_density =
            move |mu: f64| (k * (k * (mu - 1.0)).exp() / (1.0 - (-2.0 * k).exp()), 0.0);
        let samples = 200_000;
        for (name, result) in [
            (
                "compton",
                aimed_and_physical(
                    compton,
                    &compton_density,
                    false,
                    std::f64::consts::PI,
                    samples,
                ),
            ),
            (
                "even",
                aimed_and_physical(even, &even_density, false, 0.0, samples),
            ),
            (
                "even, balanced",
                aimed_and_physical(even, &even_density, true, 0.0, samples),
            ),
            (
                "peaked, balanced",
                aimed_and_physical(peaked, &peaked_density, true, 0.0, samples),
            ),
        ] {
            let ((aimed, aimed_err), (physical, physical_err), kept_in_box) = result;
            let sigma = aimed_err.hypot(physical_err);
            assert!(
                sigma < 0.01 * physical,
                "{name}: {aimed_err} {physical_err}"
            );
            assert!(
                (aimed - physical).abs() < 4.0 * sigma,
                "{name}: aimed {aimed} +- {aimed_err}, physical {physical} +- {physical_err}"
            );
            // The box's cone is kept far more often than physically.
            assert!(kept_in_box > samples / 2, "{name}: {kept_in_box}");
        }
    }

    /// A scatter draws [`CANDIDATES_WITH_TOWARD`] physical outcomes beside
    /// one toward the targets, [`CANDIDATES`] when the two are balanced,
    /// and [`CANDIDATES_WITHOUT_TOWARD`] with none toward the targets.
    #[test]
    fn a_scatter_draws_as_many_physical_outcomes_as_its_kind_needs() {
        use rand::SeedableRng;
        let target = Target {
            cell: None,
            lo: [2.0, -1.0, 8.0],
            hi: [4.0, 1.0, 10.0],
            point: [3.0, 0.0, 9.0],
            chord: 1.0,
        };
        let density = |_mu: f64| (0.5, 0.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        for (toward, expected) in [
            (
                Some(Toward {
                    trial_density: &density,
                    balanced: false,
                }),
                CANDIDATES_WITH_TOWARD,
            ),
            (
                Some(Toward {
                    trial_density: &density,
                    balanced: true,
                }),
                CANDIDATES,
            ),
            (None, CANDIDATES_WITHOUT_TOWARD),
        ] {
            let mut drawn = 0;
            choose(
                std::slice::from_ref(&target),
                [0.0; 3],
                [0.0, 0.0, 1.0],
                0.0,
                false,
                &mut rng,
                |rng: &mut rand::rngs::StdRng| {
                    drawn += 1;
                    (rng.random_range(-1.0..1.0), 0.0, 1)
                },
                toward.as_ref(),
                |_, _| (1.0, 0),
            );
            assert_eq!(drawn, expected);
        }
    }

    /// An aimed annihilation pair leaves the expectation of its score
    /// unchanged: the score of two photons heading back to back along an
    /// axis, each scoring much more in a box's narrow cone, against even
    /// axes drawn directly, with an importance favouring the cone, and the
    /// axes along which either photon heads into the box kept far more often
    /// than physically.
    #[test]
    fn an_aimed_pair_leaves_its_expectation_unchanged() {
        use rand::SeedableRng;
        let target = Target {
            cell: None,
            lo: [2.0, -1.0, 8.0],
            hi: [4.0, 1.0, 10.0],
            point: [3.0, 0.0, 9.0],
            chord: 1.0,
        };
        let pos = [0.0, 0.0, 0.0];
        let u = [0.0, 0.6, 0.8];
        let in_box =
            |dir: [f64; 3]| ray_box(pos, dir, target.lo, target.hi).is_some_and(|(e, l)| l > e);
        let back = |d: [f64; 3]| [-d[0], -d[1], -d[2]];
        // What one photon heading `dir` scores.
        let h = |dir: [f64; 3]| {
            if in_box(dir) {
                200.0 * (1.0 + dir[0])
            } else {
                1.0 + dir[2]
            }
        };
        let pair = |dir: [f64; 3]| h(dir) + h(back(dir));
        let trial_density = |_mu: f64| (0.5, 0.0);
        let toward = Toward {
            trial_density: &trial_density,
            balanced: false,
        };
        let mean_err = |sum: f64, sq: f64, n: usize| {
            let m = sum / n as f64;
            (m, ((sq / n as f64 - m * m) / n as f64).sqrt())
        };
        let samples = 200_000;
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let (mut sum, mut sq, mut kept_in_box) = (0.0, 0.0, 0);
        for _ in 0..samples {
            let aimed = choose(
                std::slice::from_ref(&target),
                pos,
                u,
                0.0,
                true,
                &mut rng,
                |rng| (rng.random_range(-1.0..1.0), 0.0, 1),
                Some(&toward),
                |dir, _| {
                    let i = |d| if in_box(d) { 1e3 } else { 1.0 };
                    (i(dir) + i(back(dir)), u8::from(in_box(dir)))
                },
            );
            let dir = rotate_direction_fast(u[0], u[1], u[2], aimed.mu, aimed.phi);
            assert_eq!(aimed.streams, in_box(dir));
            assert!(!aimed.streams_back);
            kept_in_box += usize::from(in_box(dir) || in_box(back(dir)));
            let x = aimed.factor * pair(dir);
            sum += x;
            sq += x * x;
        }
        let (aimed, aimed_err) = mean_err(sum, sq, samples);
        let (mut sum, mut sq) = (0.0, 0.0);
        let physical = 10 * samples;
        for _ in 0..physical {
            let mu: f64 = rng.random_range(-1.0..1.0);
            let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            let x = pair(rotate_direction_fast(u[0], u[1], u[2], mu, phi));
            sum += x;
            sq += x * x;
        }
        let (physical, physical_err) = mean_err(sum, sq, physical);
        let sigma = aimed_err.hypot(physical_err);
        assert!(sigma < 0.01 * physical, "{aimed_err} {physical_err}");
        assert!(
            (aimed - physical).abs() < 4.0 * sigma,
            "aimed {aimed} +- {aimed_err}, physical {physical} +- {physical_err}"
        );
        assert!(kept_in_box > samples / 2, "{kept_in_box}");
    }

    /// Wherever `can_beat` says no target can beat the window any more, the
    /// ray followed to the end leaves no target beating it either, so a
    /// trace stopped there gives the same verdict: random rays of void and
    /// absorbing stretches through up to three boxes, scales and windows
    /// over many decades.
    #[test]
    fn a_stopped_trace_cannot_have_beaten_the_window() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let mut stops = 0;
        let mut close = 0;
        for _ in 0..20_000 {
            let n = rng.random_range(1..=3);
            let active: Vec<(usize, f64, f64)> = (0..n)
                .map(|t| {
                    let enter = rng.random_range(0.0..30.0);
                    (t, enter, enter + rng.random_range(0.1..10.0))
                })
                .collect();
            let scales: Vec<f64> = (0..n)
                .map(|_| 10f64.powf(rng.random_range(-1.0..6.0)))
                .collect();
            let value = 10f64.powf(rng.random_range(-2.0..4.0));
            let mut lengths = vec![0.0; n];
            let (mut tau, mut s) = (0.0, 0.0);
            let mut stopped = false;
            for _ in 0..40 {
                let d = rng.random_range(0.01..2.0);
                let sigma = if rng.random_bool(0.3) {
                    0.0
                } else {
                    10f64.powf(rng.random_range(-3.0..1.0))
                };
                gather(&active, &mut lengths, tau, sigma, s, |_, enter, leave| {
                    Some((s.max(enter), (s + d).min(leave)))
                });
                tau += sigma * d;
                s += d;
                stopped |= !can_beat(&active, &scales, &lengths, tau, s, value);
            }
            let best = lengths
                .iter()
                .zip(&scales)
                .map(|(l, k)| l * k)
                .fold(0.0, f64::max);
            if stopped {
                stops += 1;
                assert!(best <= value, "stopped, but {best} beats {value}");
                close += usize::from(best > 0.5 * value);
            }
        }
        assert!(stops > 2_000 && close > 20, "{stops} stops, {close} close");
    }

    /// A sight ray's reach never cuts short a ray that could still see the
    /// target: following every ray it stopped on to the end, through random
    /// stretches of void and absorbing material before, in and past a
    /// target box, with up to three groups needing streaming importances
    /// over many decades, finds none that reaches what it needs.
    #[test]
    fn a_sight_ray_stopped_at_its_reach_could_not_have_seen() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        let (mut cut, mut close) = (0, 0);
        for _ in 0..20_000 {
            let groups = rng.random_range(1..=3);
            let enter = rng.random_range(0.0..40.0);
            let leave = enter + rng.random_range(0.1..20.0);
            let energy: Vec<f64> = (0..groups).map(|g| g as f64).collect();
            let scale: Vec<f64> = (0..groups)
                .map(|_| 10f64.powf(rng.random_range(-1.0..6.0)))
                .collect();
            let need: Vec<f64> = (0..groups)
                .map(|g| (leave - enter) * scale[g] * 10f64.powf(rng.random_range(-12.0..0.0)))
                .collect();
            // Per stretch and group, its cross section: stretch k is cell k.
            let table: Vec<Vec<f64>> = (0..60)
                .map(|_| {
                    (0..groups)
                        .map(|_| {
                            if rng.random_bool(0.3) {
                                0.0
                            } else {
                                10f64.powf(rng.random_range(-3.0..0.5))
                            }
                        })
                        .collect()
                })
                .collect();
            let lengths: Vec<f64> = (0..60).map(|_| rng.random_range(0.01..3.0)).collect();
            let (mut act, mut tau, mut len) =
                (vec![true; groups], vec![0.0; groups], vec![0.0; groups]);
            let mut ray = SightRay {
                sigma: |cell: usize, energy: f64| table[cell][energy as usize],
                target_cell: None,
                enter,
                leave,
                energy: &energy,
                need: &need,
                scale: &scale,
                act: &mut act,
                tau: &mut tau,
                len: &mut len,
            };
            let mut s = 0.0;
            let mut stopped_at_reach = false;
            for (cell, &d) in lengths.iter().enumerate() {
                if !stopped_at_reach && d >= ray.reach(cell, s) {
                    stopped_at_reach = true;
                }
                if !ray.stretch(cell, s, d) {
                    break;
                }
                s += d;
            }
            if stopped_at_reach {
                cut += 1;
                for g in 0..groups {
                    let got = len[g] * scale[g];
                    assert!(
                        got < need[g],
                        "cut short, but group {g} reached {got} of {}",
                        need[g]
                    );
                    close += usize::from(got > 1e-3 * need[g]);
                }
            }
        }
        assert!(cut > 1_000 && close > 20, "{cut} cut short, {close} close");
    }

    /// A sight ray followed backward from the target finds what the ray
    /// itself, followed from the voxel, would carry: through random stretches
    /// of void and absorbing material before, in and past a target, a box or
    /// a cell, with up to three groups needing streaming importances over many
    /// decades, each group sees the target exactly when its expected
    /// uncollided length there times its scale is what it needs, however
    /// early the ray stopped.
    #[test]
    fn a_sight_ray_followed_backward_sees_what_the_ray_would() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        let (mut early, mut in_sight, mut inside_box) = (0, 0, 0);
        for _ in 0..20_000 {
            let groups = rng.random_range(1..=3);
            // The voxel's point is at 0; the ray aims at `n`, in the box.
            let enter = if rng.random_bool(0.1) {
                0.0
            } else {
                rng.random_range(0.0..40.0)
            };
            let leave = enter + rng.random_range(0.1..20.0);
            let n = rng.random_range(enter..leave);
            let energy: Vec<f64> = (0..groups).map(|g| g as f64).collect();
            let scale: Vec<f64> = (0..groups)
                .map(|_| 10f64.powf(rng.random_range(-1.0..6.0)))
                .collect();
            let need: Vec<f64> = (0..groups)
                .map(|g| (leave - enter) * scale[g] * 10f64.powf(rng.random_range(-9.0..0.0)))
                .collect();
            // Stretch k is cell k, its cross section per group, from
            // `edge[k]` to `edge[k + 1]`.
            let table: Vec<Vec<f64>> = (0..80)
                .map(|_| {
                    (0..groups)
                        .map(|_| {
                            if rng.random_bool(0.5) {
                                0.0
                            } else {
                                10f64.powf(rng.random_range(-3.0..0.5))
                            }
                        })
                        .collect()
                })
                .collect();
            let mut edge = vec![0.0];
            while *edge.last().unwrap() < leave {
                edge.push(edge.last().unwrap() + rng.random_range(0.8..3.0));
            }
            let at = |x: f64| edge.iter().rposition(|&e| e <= x).unwrap();
            // A box target, or the cell the ray aims at.
            let target_cell = rng.random_bool(0.5).then(|| at(n));

            let (mut act, mut tau, mut len) =
                (vec![true; groups], vec![0.0; groups], vec![0.0; groups]);
            let mut ray = BackwardRay {
                sigma: |cell: usize, energy: f64| table[cell][energy as usize],
                target_cell,
                skip: n - enter,
                far: n,
                energy: &energy,
                need: &need,
                scale: &scale,
                act: &mut act,
                tau: &mut tau,
                len: &mut len,
                arrived: false,
            };
            for k in (at(n)..edge.len() - 1).rev() {
                let l = edge[k + 1].min(leave) - edge[k].max(n);
                if l > 0.0 {
                    ray.precede(k, l);
                }
            }
            // Walk as `walk` does: a boundary at or past the reach stops it.
            let mut s = 0.0;
            for k in (0..=at(n)).rev() {
                let d = n - s - edge[k];
                let reach = ray.reach(k, s);
                if d >= reach {
                    ray.cut(k, s, reach);
                    break;
                }
                if !ray.stretch(k, s, d) {
                    break;
                }
                s += d;
            }
            early += usize::from(!ray.arrived);
            inside_box += usize::from(enter == 0.0 && ray.arrived);

            for g in 0..groups {
                // Forward from the voxel's point.
                let (mut depth, mut before_box, mut length) = (0.0_f64, 0.0_f64, 0.0_f64);
                for k in 0..edge.len() - 1 {
                    let sigma = table[k][g];
                    let (a, b) = (edge[k].max(enter), edge[k + 1].min(leave));
                    if b > a && target_cell.is_none_or(|c| c == k) {
                        let l = b - a;
                        let through = if sigma * l > 1e-9 {
                            (1.0 - (-sigma * l).exp()) / sigma
                        } else {
                            l
                        };
                        length += (-(depth + sigma * (a - edge[k]))).exp() * through;
                    }
                    before_box += sigma * (edge[k + 1].min(enter) - edge[k]).max(0.0);
                    depth += sigma * (edge[k + 1] - edge[k]);
                }
                let ratio = length * scale[g] / need[g];
                if (ratio - 1.0).abs() < 1e-6 || (before_box - TRACE_TAU).abs() < 1e-6 {
                    continue;
                }
                let truth = ratio > 1.0 && before_box < TRACE_TAU;
                assert_eq!(ray.sees(g), truth, "group {g}: {ratio} of its need");
                in_sight += usize::from(truth);
            }
        }
        assert!(
            early > 1_000 && in_sight > 1_000 && inside_box > 100,
            "{early} stopped early, {in_sight} in sight, {inside_box} from inside the box"
        );
    }

    /// The voxels around one are itself and those a step away along each
    /// axis: 27 inside a mesh, 8 at a corner, 12 on an edge, 18 on a face,
    /// and none outside the mesh.
    #[test]
    fn a_line_credits_every_voxel_it_could_still_see_from() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(23);
        // A row of 1 cm voxels along x; the line leaves the box at x = skip.
        let mesh = RegularRectangularMesh::new([0.0, 0.0, 0.0], [200.0, 1.0, 1.0], [200, 1, 1]);
        let (mut cut, mut past_last_boundary) = (0, 0);
        for _ in 0..5_000 {
            let groups = rng.random_range(1..=3);
            let skip = rng.random_range(0.0..20.0);
            let energy: Vec<f64> = (0..groups).map(|g| g as f64).collect();
            let carry: Vec<f64> = (0..groups)
                .map(|_| 10f64.powf(rng.random_range(-2.0..4.0)))
                .collect();
            let least: Vec<f64> = (0..groups)
                .map(|g| carry[g] * 10f64.powf(rng.random_range(-8.0..-0.5)))
                .collect();
            let limit: Vec<f64> = (0..groups)
                .map(|g| (carry[g] * BEAT_MARGIN / least[g]).ln().min(TRACE_TAU))
                .collect();
            // Stretch k is cell k, its cross section per group.
            let table: Vec<Vec<f64>> = (0..40)
                .map(|_| {
                    (0..groups)
                        .map(|_| {
                            if rng.random_bool(0.3) {
                                0.0
                            } else {
                                10f64.powf(rng.random_range(-2.0..0.5))
                            }
                        })
                        .collect()
                })
                .collect();
            let lengths: Vec<f64> = (0..40).map(|_| rng.random_range(0.5..8.0)).collect();
            let (mut act, mut tau) = (vec![true; groups], vec![0.0; groups]);
            let mut carried = vec![0.0; 200 * groups];
            let mut crossed = Vec::new();
            let mut ray = LineRay {
                sigma: |cell: usize, energy: f64| table[cell][energy as usize],
                mesh: &mesh,
                origin: [0.0, 0.5, 0.5],
                dir: [1.0, 0.0, 0.0],
                skip,
                energy: &energy,
                carry: &carry,
                limit: &limit,
                act: &mut act,
                tau: &mut tau,
                carried: &mut carried,
                crossed: &mut crossed,
            };
            // Walk as `walk` does: a boundary at or past the reach stops it.
            let mut s = 0.0;
            let mut stop = None;
            for (cell, &d) in lengths.iter().enumerate() {
                let reach = ray.reach(cell, s);
                if d >= reach {
                    ray.cut(cell, s, reach);
                    stop = Some(s + reach);
                    break;
                }
                if !ray.stretch(cell, s, d) {
                    break;
                }
                s += d;
            }
            cut += usize::from(stop.is_some());
            // Each voxel whose own entry the line could carry enough to
            // was credited exactly that.
            for g in 0..groups {
                let (mut x, mut depth) = (0.0, 0.0);
                for (cell, &d) in lengths.iter().enumerate() {
                    let sigma = table[cell][g];
                    for voxel in 0..200 {
                        // Where the line, past the box, first enters the voxel.
                        let entry = (voxel as f64).max(skip);
                        if entry < x || entry >= x + d || entry >= (voxel + 1) as f64 {
                            continue;
                        }
                        let truth =
                            (-(depth + sigma * (entry - x.max(skip)).max(0.0))).exp() * carry[g];
                        if entry > skip && truth >= least[g] {
                            let got = carried[g * 200 + voxel];
                            assert!(
                                (got - truth).abs() <= 1e-9 * truth,
                                "voxel {voxel} group {g}: credited {got}, carries {truth}"
                            );
                            past_last_boundary += usize::from(
                                stop.is_some_and(|e| entry > x && e > entry && x + d > e),
                            );
                        }
                    }
                    if x + d > skip {
                        depth += sigma * (x + d - x.max(skip));
                    }
                    x += d;
                    if x >= 200.0 {
                        break;
                    }
                }
            }
        }
        assert!(
            cut > 500 && past_last_boundary > 50,
            "{cut} cut short, {past_last_boundary} credited past the last boundary"
        );
    }

    #[test]
    fn the_voxels_around_one_are_those_a_step_away_on_each_axis() {
        let shape = [4, 3, 5];
        let at = |i: usize, j: usize, k: usize| i + 4 * (j + 3 * k);
        for (voxel, count) in [
            (at(1, 1, 2), 27),
            (at(0, 0, 0), 8),
            (at(3, 2, 4), 8),
            (at(1, 0, 0), 12),
            (at(1, 1, 0), 18),
        ] {
            let v: Vec<usize> = around(shape, voxel).collect();
            assert_eq!(v.len(), count, "{voxel}");
            assert!(v.contains(&voxel));
            for &w in &v {
                let (a, b) = (
                    [w % 4, (w / 4) % 3, w / 12],
                    [voxel % 4, (voxel / 4) % 3, voxel / 12],
                );
                assert!((0..3).all(|x| a[x].abs_diff(b[x]) <= 1), "{voxel} {w}");
            }
        }
    }

    #[test]
    fn ray_box_enters_and_leaves() {
        let (t0, t1) = ray_box([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], [-1.0; 3], [1.0; 3]).unwrap();
        assert!((t0 - 4.0).abs() < 1e-12 && (t1 - 6.0).abs() < 1e-12);
        assert!(ray_box([0.0, 0.0, -5.0], [0.0, 0.0, -1.0], [-1.0; 3], [1.0; 3]).is_none());
        assert!(ray_box([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0; 3], [1.0; 3]).is_none());
        let (t0, t1) = ray_box([0.0; 3], [1.0, 0.0, 0.0], [-1.0; 3], [1.0; 3]).unwrap();
        assert!(t0 == 0.0 && (t1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn box_target_chord_is_the_mean_distance_to_the_edge() {
        // From a cube's centre the mean distance to its faces over
        // directions lies between the inscribed and circumscribed radii.
        let t = Target::from_box([-1.0; 3], [1.0; 3]).unwrap();
        assert!(t.chord > 1.0 && t.chord < 3f64.sqrt(), "{}", t.chord);
        assert!(Target::from_box([0.0; 3], [0.0, 1.0, 1.0]).is_none());
    }

    /// The solid angle a box fills: a unit square face on its axis one unit
    /// away (4 asin(1/5)), and from near a corner, where three faces face
    /// the point, the share of even directions that hit the box.
    #[test]
    fn box_solid_angle_matches_a_square_and_even_directions() {
        use rand::SeedableRng;
        let t = Target::from_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]).unwrap();
        let on_axis = t.solid_angle([0.0, 0.0, -1.0]);
        assert!((on_axis - 4.0 * 0.2f64.asin()).abs() < 1e-12, "{on_axis}");
        let pos = [0.9, -0.8, 1.3];
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let n = 400_000;
        let hit = (0..n)
            .filter(|_| {
                let mu: f64 = rng.random_range(-1.0..1.0);
                let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
                let dir = rotate_direction_fast(0.0, 0.0, 1.0, mu, phi);
                ray_box(pos, dir, t.lo, t.hi).is_some_and(|(e, l)| l > e)
            })
            .count();
        let share = hit as f64 / n as f64;
        let sigma = (share * (1.0 - share) / n as f64).sqrt();
        let expected = t.solid_angle(pos) / (4.0 * std::f64::consts::PI);
        assert!((share - expected).abs() < 4.0 * sigma, "{share} {expected}");
    }

    /// Directions drawn even over the solid angle a box fills all head into
    /// it, and into any part of it as often as that part's share of the
    /// solid angle: here the box's eighth nearest the point and a far one,
    /// seen from a point three faces face.
    #[test]
    fn even_directions_cover_a_box_evenly() {
        use rand::SeedableRng;
        let (lo, hi) = ([2.0, -1.0, 8.0], [4.0, 1.0, 10.0]);
        let t = Target::from_box(lo, hi).unwrap();
        let pos = [0.0, 0.0, 0.0];
        let mid = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
        let parts = [
            Target::from_box(lo, mid).unwrap(),
            Target::from_box([mid[0], lo[1], lo[2]], [hi[0], mid[1], mid[2]]).unwrap(),
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let n = 400_000;
        let mut counts = [0usize; 2];
        for _ in 0..n {
            let dir = t.even_direction(pos, t.solid_angle(pos), &mut rng);
            assert!(
                ray_box(pos, dir, lo, hi).is_some_and(|(e, l)| l > e),
                "{dir:?}"
            );
            for (count, part) in counts.iter_mut().zip(&parts) {
                *count +=
                    usize::from(ray_box(pos, dir, part.lo, part.hi).is_some_and(|(e, l)| l > e));
            }
        }
        for (count, part) in counts.iter().zip(&parts) {
            let share = *count as f64 / n as f64;
            let expected = part.solid_angle(pos) / t.solid_angle(pos);
            let sigma = (expected * (1.0 - expected) / n as f64).sqrt();
            assert!((share - expected).abs() < 4.0 * sigma, "{share} {expected}");
        }
    }

    /// Aiming an even emission at a box near its edges keeps the factor
    /// bounded: an outcome drawn toward the box stands for at most the
    /// solid angle the box fills over 4 pi, over [`EVEN_OVER_BOX`], so with
    /// every importance equal the factor is at most two. With even points
    /// of the box alone, a ray grazing an edge crosses almost none of it
    /// and the factor has no bound.
    #[test]
    fn a_draw_toward_a_box_edge_has_a_bounded_factor() {
        use rand::SeedableRng;
        let target = Target::from_box([-1.0, -1.0, 4.0], [1.0, 1.0, 6.0]).unwrap();
        let even = |rng: &mut rand::rngs::StdRng| (rng.random_range(-1.0..1.0), 0.0, 1);
        let even_density = |_mu: f64| (0.5, 0.0);
        let toward = Toward {
            trial_density: &even_density,
            balanced: false,
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let mut most = 0.0f64;
        for k in 0..200_000 {
            // Points level with the box's near face and off its side, from
            // which its edges are seen at every angle.
            let pos = [1.0 + (k % 7) as f64 * 0.3, 0.2, 3.5 + (k % 5) as f64 * 0.25];
            let aimed = choose(
                std::slice::from_ref(&target),
                pos,
                [0.0, 0.0, 1.0],
                0.0,
                false,
                &mut rng,
                even,
                Some(&toward),
                |_, _| (1.0, 0),
            );
            most = most.max(aimed.factor);
        }
        assert!(most <= 2.0 + 1e-9, "{most}");
    }
}
