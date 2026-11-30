//! Cost of `Surface::evaluate`, per surface kind.
//!
//! `evaluate` is the sign test of cell finding (`FlatRegion::contains`), so
//! its per-call cost multiplies into every cell search. Each kind is timed on
//! points spread through a 20 cm cube, so a sign test sees both sides.
//!
//! Run with:
//!     cargo bench -p yamc-geo --bench surface_evaluate
//!
//! Each sample evaluates `CALLS` points; divide criterion's time by it for
//! the per-call cost.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use yamc_geo::Surface;

const CALLS: usize = 256;

fn cases() -> Vec<(&'static str, Surface)> {
    let s = 1.0 / 3.0_f64.sqrt();
    vec![
        ("plane_x", Surface::x_plane(1.5, None, None)),
        (
            "plane_oblique",
            Surface::new_plane(s, s, s, 0.7, None, None),
        ),
        (
            "sphere",
            Surface::new_sphere(0.1, -0.2, 0.3, 4.0, None, None),
        ),
        (
            "cylinder",
            Surface::new_cylinder([0.0, 0.0, 1.0], [0.1, -0.2, 0.0], 2.0, None, None),
        ),
        (
            "ztorus",
            Surface::new_ztorus(0.0, 0.0, 0.0, 5.0, 1.5, 1.5, None, None),
        ),
        ("cone", Surface::z_cone(0.1, -0.2, 0.3, 0.25, None, None)),
        (
            "quadric",
            Surface::new_quadric(
                1.0, 2.0, -0.5, 0.1, 0.2, 0.3, -1.0, 0.5, 0.2, -4.0, None, None,
            ),
        ),
    ]
}

fn points() -> Vec<(f64, f64, f64)> {
    (0..CALLS)
        .map(|i| {
            let f = i as f64;
            (
                10.0 * (0.37 * f).sin(),
                10.0 * (0.61 * f + 1.0).cos(),
                10.0 * (0.23 * f + 2.0).sin(),
            )
        })
        .collect()
}

fn bench_evaluate(c: &mut Criterion) {
    let pts = points();
    let mut group = c.benchmark_group("surface_evaluate");
    for (name, surface) in cases() {
        group.bench_with_input(BenchmarkId::from_parameter(name), &surface, |b, s| {
            b.iter(|| {
                let mut acc = 0.0;
                for &p in &pts {
                    acc += black_box(s).evaluate(black_box(p));
                }
                acc
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_evaluate);
criterion_main!(benches);
