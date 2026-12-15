//! Replica weights of the elastic CM angular distribution's covariance
//! (MF=34), checked against reruns.
//!
//! Fe56 scatters elastically by an isotropic CM table here, and carries one
//! absolute MF=34 block on `a_1`. Replica `k` then scatters by
//! `p'(c) = 1/2 + 3/2 Δa_1,k c`, which a lin-lin table holds exactly, so a
//! rerun with that table is the replica's run. Its flux must match the
//! nominal run's histories weighted by `p'(c) / p(c)` at every elastic
//! collision.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use endf::mf::covariance::NiSubsection;
use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportDataUncertainty, TransportSettings, Verbose};
use yamc_materials::Material;
use yamc_nuclide::covariance::AngularCovarianceBlock;
use yamc_nuclide::reaction_product::ElasticAngleFlat;
use yamc_nuclide::LoadScope;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::Score;
use yamc_tallies::tally::Tally;
use yamc_tallies::Estimator;
use yani_transmute::covariance_fold::angular_field;
use yani_transmute::covariance_sample::Sampler;

const SEED: u64 = 5;
const REPLICAS: usize = 4;
/// The standard deviation of `a_1` the block states.
const SIGMA: f64 = 0.1;

/// A CM table of `1/2 + 3/2 a_1 c` at every energy.
fn table(a1: f64) -> ElasticAngleFlat {
    let (lo, hi) = (0.5 - 1.5 * a1, 0.5 + 1.5 * a1);
    ElasticAngleFlat {
        energy_grid: vec![1.0e-5, 2.0e7],
        n_mu: vec![2, 2],
        interp: vec![yamc_physics::gpu::flat::elastic_mu_cm::ANGLE_INTERP_LINLIN; 2],
        mu: vec![-1.0, 1.0, -1.0, 1.0],
        cdf: vec![0.0, 1.0, 0.0, 1.0],
        pdf: vec![lo, hi, lo, hi],
        mu_offset: vec![0, 2],
    }
}

fn block() -> AngularCovarianceBlock {
    AngularCovarianceBlock {
        mt: 2,
        subsection_idx: 0,
        pair_idx: 0,
        block_idx: 0,
        mat1: 0,
        mt1: 2,
        ltt: 1,
        nl: 1,
        nl1: 1,
        l: 1,
        l1: 1,
        lct: 2,
        mat: 0,
        block: NiSubsection {
            lb: 0,
            np: 2,
            ek: vec![1.0e-5, 2.0e7],
            fk: vec![SIGMA * SIGMA, 0.0],
            ..Default::default()
        },
    }
}

/// Fe56 scattering by `table(a1)`, with the MF=34 block where `covariance`.
fn iron(a1: f64, covariance: bool) -> Option<Material> {
    let path = yamc_test_cache::nuclide("Fe56")?;
    let mut m = Material::new(
        HashMap::from([("Fe56".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.87),
    )
    .expect("material");
    m.set_material_id(1);
    m.set_temperature("294");
    m.read_nuclear_data(&HashMap::from([("Fe56".to_string(), path)]), None)
        .expect("read Fe56");
    let mut nuclide = (*m.nuclide_data["Fe56"]).clone();
    nuclide.elastic_flat_cache = table(a1).into();
    nuclide.angular_covariance = covariance.then(|| Arc::new(vec![block()]));
    // Every axis held, so loading the covariance re-reads nothing.
    nuclide.load_scope = LoadScope::full()
        .with_covariance(true)
        .with_angular_covariance(true)
        .with_fission_covariance(true)
        .with_resonance_parameters(true);
    m.nuclide_data.insert("Fe56".to_string(), Arc::new(nuclide));
    Some(m)
}

/// The flux in a 4 cm sphere of `material` about a 1 MeV point source.
fn run(material: Material, particles: usize, seed: u64, replicas: bool) -> Arc<Tally> {
    let sphere = Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 4.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
    let cell = Cell::new(Some(1), region, Some("c".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(material)]).expect("geometry");
    let mut t = Tally::new();
    t.filters.push(Filter::Cell(CellFilter::from_id(1)));
    t.scores = vec!["flux".parse::<Score>().expect("score")];
    t.estimator = Estimator::TrackLength;
    t.reset_accumulation();
    let tally = Arc::new(t);
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![1.0e6], vec![1.0]).unwrap()),
        strength: 1.0,
    });
    let mut model = Model::new(geometry, vec![source], vec![Arc::clone(&tally)]);
    model.verbose = Verbose::silent();
    model
        .simulate_transport(&TransportSettings {
            total_particles: Some(particles),
            seed,
            threads: Some(1),
            data_uncertainty: replicas.then_some(TransportDataUncertainty {
                seed: SEED,
                replicas: REPLICAS,
            }),
            ..Default::default()
        })
        .expect("transport");
    tally
}

fn mean_and_error(t: &Tally) -> (f64, f64) {
    (t.get_mean()[0], t.get_standard_deviation()[0])
}

/// Replica `k`'s mean and its standard error, from a replica run.
fn replica(t: &Arc<Tally>, k: usize) -> (f64, f64) {
    let sums = t.get_replica_sums().expect("replica sums");
    let h = t.finalize().n_histories as f64;
    let (s1, s2) = (sums.sums[k], sums.sums[sums.replicas + k]);
    let var = (s2 - s1 * s1 / h) / (h - 1.0);
    (s1 / h, (var / h).sqrt())
}

#[test]
fn elastic_angle_replicas_match_reruns_with_the_drawn_table() {
    let Some(nominal) = iron(0.0, true) else {
        eprintln!("skipping: the Fe56 fixture is not fetched");
        return;
    };
    let key = "Fe56 MF=34".to_string();
    let field = angular_field(&[block()], 2).expect("the block expands");
    let sampler = Sampler::new(&BTreeMap::from([(key.clone(), field)]), &[]);
    let particles = 20_000;
    let weighted = run(nominal, particles, 3, true);
    let base = mean_and_error(&weighted);
    let mut moved = false;
    for k in 0..REPLICAS {
        let shift = sampler
            .draw(SEED, k as u64)
            .absolute(&key)
            .expect("absolute cell")[0];
        // Inside the range where the table stays non-negative, so the floor
        // never acts and the rerun's table is the replica's density.
        assert!(shift.abs() < 1.0 / 3.0, "draw {shift}");
        let rerun = run(
            iron(shift, false).expect("fixture"),
            particles,
            101 + k as u64,
            false,
        );
        let (want, want_err) = mean_and_error(&rerun);
        let (got, got_err) = replica(&weighted, k);
        let z = (got - want) / got_err.hypot(want_err);
        eprintln!("replica {k}: Δa_1 {shift:+.4}, weighted {got:.5e} rerun {want:.5e} (z {z:+.2})");
        assert!(z.abs() < 4.0, "replica {k} is {z:.2} sigma from its rerun");
        moved |= ((want - base.0) / want_err.hypot(base.1)).abs() > 4.0;
    }
    assert!(
        moved,
        "no draw moved the flux beyond noise, so nothing was tested"
    );
}
