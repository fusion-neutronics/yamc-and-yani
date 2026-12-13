//! Capture photons the evaluation gives as MF=6 LAW=2, restored to the one
//! line they are.
//!
//! A LAW=2 photon is a single primary line: the evaluation's AWP plus
//! `awr/(awr+1)` of the incident energy, with yield 1 where the yield says so.
//! NJOY's ACER does not write it that way. CONVR rewrites each incident
//! energy's record as a line at the shifted energy, and ACELPP then shifts it
//! back to build a union of lines across incident energies, two lines being
//! one if they agree to 4e-6. Above 100 MeV the 11-character fields of CONVR's
//! tape hold the shifted energy to 100 eV, so an evaluation that goes that
//! high gets a second line in the union, up to 50 eV away. With two lines in
//! the union and one in each record, ACELPP matches the record's line to the
//! union's comparing the shifted energy against the unshifted one, to 4e-9.
//! From the incident energy where the shift exceeds that (0.0253 eV for H1),
//! nothing matches and every probability is written as zero.
//! `tools/make_law2_photon_endf.py` reproduces it with NJOY 2016.80.
//!
//! H1 in JENDL-5 and JEFF-4.0 is the case that showed it: zero probability
//! from 0.0253 eV up, so `heating-local` lost 2.22 MeV per capture while
//! transport, falling through to the first line, emitted the right photon by
//! accident. The evaluation is unambiguous, so the photon's energy
//! distribution is taken from it rather than from ACER. The yield ACER wrote
//! is kept: it does not go through the union.
//!
//! # The angular distribution
//!
//! CONVR keeps none of LAW=2's angular distribution ("discrete anisotropic
//! photon treated as simple primary photon"), so ACER writes the photon
//! isotropic. H1's is not: JENDL-5, ENDF/B-VIII.1 and FENDL-3.2d all give a
//! P2 coefficient of -0.15 at 1 MeV and about -0.19 from 14 MeV, a photon
//! emitted about twenty times more often across the neutron's path than
//! along it, and ENDF/B-VIII.1's He3 one of -0.16 at 14 MeV. So the angular
//! distribution is taken from the evaluation too, as a table per incident
//! energy the evaluation gives, linear in the cosine to [`ANGLE_TOLERANCE`].
//!
//! It is written in the laboratory frame, where transport samples a photon's
//! cosine. With LCT=2 the evaluation gives it in the centre of mass, which
//! moves at `beta` = 0.086 for a 14 MeV neutron on hydrogen, and a photon's
//! cosine there becomes `(mu + beta) / (1 + beta mu)` in the laboratory. Any
//! other LCT is the laboratory frame for a photon, as GROUPR reads it (LCT=3
//! puts only ZAP 1 to 2004 in the centre of mass). The photon's energy stays
//! the one line at every cosine: the Doppler shift that goes with the
//! aberration (up to 9% at 14 MeV, about 0.4% on average) is not carried, as
//! no ACE law gives a line an energy that depends on its angle, and NJOY does
//! not either.

use std::error::Error;

use endf::angle_energy::AngleEnergy;
use endf::function::Legendre;
use endf::mf::mf4::{AngleAtEnergy, AngleDistribution};
use endf::mf::mf5::EnergyDistribution;
use endf::mf::mf6::{DiscreteTwoBody, DiscreteTwoBodySubsection, Distribution};
use endf::univariate::{Interpolation, Tabular};
use endf::{IncidentNeutron, Material};

/// ACE's primary flag for a line whose energy rises with the incident energy.
const PRIMARY: i64 = 2;

/// The neutron's rest energy in eV (CODATA 2018), for the speed of the centre
/// of mass.
const NEUTRON_REST_ENERGY: f64 = 939.565_420_52e6;

/// How far the tabulated cosine density may stray from the evaluation's
/// between its points, as a fraction of its largest value.
const ANGLE_TOLERANCE: f64 = 1e-3;

/// Replace each MF=6 LAW=2 photon's ACER tables with the line it is.
///
/// Refuses a reaction where that line cannot be matched to one photon product,
/// rather than leave ACER's tables in place to be published.
pub fn restore(data: &mut IncidentNeutron, material: &Material) -> Result<(), Box<dyn Error>> {
    for (mf, mt) in material.sections() {
        let Some(mf6) = (mf == 6).then(|| material.mf6(mt)).flatten() else {
            continue;
        };
        let photons: Vec<_> = mf6.products.iter().filter(|p| p.zap == 0).collect();
        let Some(line) = photons.iter().find(|p| p.law == 2) else {
            continue;
        };
        let Some(rx) = data.reactions.get_mut(&mt) else {
            continue;
        };
        let mut products = rx.products.iter_mut().filter(|p| p.name == "photon");
        let (Some(product), None, 1) = (products.next(), products.next(), photons.len()) else {
            return Err(format!(
                "MT {mt} gives a photon as MF=6 LAW=2 among {} photon subsections, \
                 which ACER does not convert correctly and which cannot be matched \
                 to one photon product to restore",
                photons.len()
            )
            .into());
        };
        let energy = EnergyDistribution::DiscretePhoton {
            primary_flag: PRIMARY,
            energy: line.awp,
            atomic_weight_ratio: mf6.awr,
        };
        let Distribution::DiscreteTwoBody(law2) = &line.distribution else {
            return Err(format!("MT {mt}'s LAW=2 photon carries no LAW=2 records").into());
        };
        let angle = lab_angle(law2, mf6.lct == 2, mf6.awr, mt)?;
        for dist in &mut product.distribution {
            match dist {
                AngleEnergy::Uncorrelated(u) => {
                    u.energy = Some(energy.clone());
                    u.angle = Some(angle.clone());
                }
                _ => {
                    return Err(format!(
                        "MT {mt}'s photon is not an uncorrelated distribution in the ACE table"
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

/// LAW=2's angular distribution in the laboratory frame: a table per incident
/// energy it gives. `centre_of_mass` when the records are in the centre of
/// mass of a neutron and a target of `awr` neutron masses.
fn lab_angle(
    law2: &DiscreteTwoBody,
    centre_of_mass: bool,
    awr: f64,
    mt: i32,
) -> Result<AngleDistribution, Box<dyn Error>> {
    let mut mu = Vec::with_capacity(law2.energy.len());
    for (&e, records) in law2.energy.iter().zip(&law2.distribution) {
        let (density, knots) =
            density(records).map_err(|why| format!("MT {mt}'s LAW=2 photon at {e:e} eV {why}"))?;
        let beta = if centre_of_mass {
            centre_of_mass_speed(e, awr)
        } else {
            0.0
        };
        let to_lab = |m: f64| (m + beta) / (1.0 + beta * m);
        let lab = |m: f64| {
            let d = 1.0 - beta * m;
            density((m - beta) / d) * (1.0 - beta * beta) / (d * d)
        };
        let knots: Vec<f64> = knots.into_iter().map(to_lab).collect();
        let table = tabulate(lab, &knots).ok_or_else(|| {
            format!("MT {mt}'s LAW=2 photon at {e:e} eV has an angular density nowhere positive")
        })?;
        mu.push(AngleAtEnergy::Tabular(table));
    }
    Ok(AngleDistribution {
        energy: law2.energy.clone(),
        mu,
    })
}

/// A cosine density.
type Density = Box<dyn Fn(f64) -> f64>;

/// The cosine density one incident energy's LAW=2 record gives, in its own
/// frame, and the cosines it is tabulated at (none for Legendre
/// coefficients).
fn density(records: &DiscreteTwoBodySubsection) -> Result<(Density, Vec<f64>), String> {
    match records.lang {
        // f(mu) = sum over l of (2l + 1)/2 a_l P_l(mu), with a_0 = 1.
        0 => {
            let coefficients: Vec<f64> = std::iter::once(1.0)
                .chain(records.a_l.iter().copied())
                .enumerate()
                .map(|(l, a)| (2 * l + 1) as f64 / 2.0 * a)
                .collect();
            let series = Legendre::new(coefficients);
            Ok((Box::new(move |m| series.eval(m)), Vec::new()))
        }
        // Pairs of cosine and density, linear (12) or with the density's
        // logarithm linear (14) in between.
        lang @ (12 | 14) => {
            let (x, y): (Vec<f64>, Vec<f64>) = records
                .a_l
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[m, f]| (m, f))
                .unzip();
            if x.len() < 2 {
                return Err(format!(
                    "tabulates its angular distribution (LANG={lang}) at fewer than two cosines"
                ));
            }
            let knots = x.clone();
            Ok((
                Box::new(move |m| {
                    let i = x.partition_point(|&xi| xi <= m).clamp(1, x.len() - 1);
                    let (x0, x1, y0, y1) = (x[i - 1], x[i], y[i - 1], y[i]);
                    let t = if x1 > x0 { (m - x0) / (x1 - x0) } else { 0.0 };
                    if lang == 14 && y0 > 0.0 && y1 > 0.0 {
                        y0 * (y1 / y0).powf(t)
                    } else {
                        y0 + t * (y1 - y0)
                    }
                }),
                knots,
            ))
        }
        lang => Err(format!(
            "gives its angular distribution with LANG={lang}, which is neither \
             Legendre (0) nor tabulated (12, 14)"
        )),
    }
}

/// The speed of the centre of mass, as a fraction of light's, for a neutron
/// of kinetic energy `e` (eV) on a target at rest of `awr` neutron masses.
fn centre_of_mass_speed(e: f64, awr: f64) -> f64 {
    let m = NEUTRON_REST_ENERGY;
    (e * (e + 2.0 * m)).sqrt() / (e + m + awr * m)
}

/// The density `f` over the cosine, as a normalised table linear in between
/// its points, which include `knots` and are added until a midpoint strays no
/// more than [`ANGLE_TOLERANCE`] of the peak. A negative density, which a
/// truncated Legendre series can give, is taken as zero. `None` when it is
/// nowhere positive.
fn tabulate(f: impl Fn(f64) -> f64, knots: &[f64]) -> Option<Tabular> {
    let density = |m: f64| f(m).max(0.0);
    let mut x: Vec<f64> = (0..=16)
        .map(|i| -1.0 + i as f64 / 8.0)
        .chain(knots.iter().map(|k| k.clamp(-1.0, 1.0)))
        .collect();
    x.sort_by(f64::total_cmp);
    x.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    let mut y: Vec<f64> = x.iter().map(|&m| density(m)).collect();
    let peak = y.iter().copied().fold(0.0, f64::max);
    if peak <= 0.0 {
        return None;
    }
    let mut i = 0;
    while i + 1 < x.len() {
        let mid = 0.5 * (x[i] + x[i + 1]);
        let at_mid = density(mid);
        let straying = (at_mid - 0.5 * (y[i] + y[i + 1])).abs() > ANGLE_TOLERANCE * peak;
        if straying && x[i + 1] - x[i] > 1e-6 {
            x.insert(i + 1, mid);
            y.insert(i + 1, at_mid);
        } else {
            i += 1;
        }
    }
    let mut c = Vec::with_capacity(x.len());
    c.push(0.0);
    for i in 1..x.len() {
        c.push(c[i - 1] + 0.5 * (y[i - 1] + y[i]) * (x[i] - x[i - 1]));
    }
    let total = *c.last()?;
    if total <= 0.0 {
        return None;
    }
    let p = y.iter().map(|v| v / total).collect();
    let mut c: Vec<f64> = c.iter().map(|v| v / total).collect();
    *c.last_mut()? = 1.0;
    Some(Tabular::with_cdf(x, p, Interpolation::LinearLinear, c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use endf::angle_energy::UncorrelatedAngleEnergy;
    use endf::product::Product;
    use endf::reaction::Reaction;
    use endf::univariate::{Discrete, Univariate};

    /// One ENDF line: six 11-character fields, then MAT 125, MF 6 and MT.
    fn line(fields: [&str; 6], mt: i32) -> String {
        let body: String = fields.iter().map(|f| format!("{f:>11}")).collect();
        format!("{body} 125 6{mt:>3}    1\n")
    }

    /// H1's MT 102 as JENDL-5 gives it: a LAW=2 photon at 2.2233 MeV.
    fn h1_capture() -> Material {
        let z = "0";
        // The tape identification line comes first.
        let mut text = format!("{:66}   1 0  0    0\n", "");
        text += &line(["1001.0", "0.9992", z, "1", "1", z], 102);
        text += &line([z, "2223300.0", z, "2", "1", "2"], 102);
        text += &line(["2", "2", "", "", "", ""], 102);
        text += &line(["1.0e-5", "1.0", "2.0e7", "1.0", "", ""], 102);
        text += &line([z, z, z, z, "1", "2"], 102);
        text += &line(["2", "2", "", "", "", ""], 102);
        for e in ["1.0e-5", "2.0e7"] {
            text += &line([z, e, z, z, "1", "1"], 102);
            text += &line([z, "", "", "", "", ""], 102);
        }
        text += &line(["", "", "", "", "", ""], 0);
        text +=
            "                                                                     0 0  0    0\n";
        Material::from_str(&text).unwrap()
    }

    /// What ACER wrote for it: two lines, both with zero probability.
    fn acer_photon() -> Product {
        let table = Univariate::Discrete(Discrete::new(vec![2223252.0, 2223300.0], vec![0.0; 2]));
        let mut photon = Product::new("photon");
        photon.distribution = vec![AngleEnergy::Uncorrelated(UncorrelatedAngleEnergy {
            angle: None,
            energy: Some(EnergyDistribution::ContinuousTabular {
                breakpoints: vec![2],
                interpolation: vec![2],
                energy: vec![1.0e-5, 2.0e7],
                energy_out: vec![table.clone(), table],
            }),
        })];
        photon
    }

    #[test]
    fn a_law_2_photon_becomes_its_primary_line() {
        let mut data = IncidentNeutron::new(1, 1, 0);
        let mut rx = Reaction::new(102);
        rx.products.push(acer_photon());
        data.reactions.insert(102, rx);

        restore(&mut data, &h1_capture()).unwrap();

        let AngleEnergy::Uncorrelated(u) = &data.reactions[&102].products[0].distribution[0] else {
            panic!("uncorrelated");
        };
        assert_eq!(
            u.energy,
            Some(EnergyDistribution::DiscretePhoton {
                primary_flag: 2,
                energy: 2223300.0,
                atomic_weight_ratio: 0.9992,
            })
        );
        // Its angular distribution from the evaluation too: isotropic here,
        // at the two incident energies the records give.
        let angle = u
            .angle
            .as_ref()
            .expect("the evaluation's angular distribution");
        assert_eq!(angle.energy, vec![1.0e-5, 2.0e7]);
        assert!(mean_cosine(table(angle, 1)).abs() < 1e-12);
    }

    /// LAW=2 records with the Legendre coefficients `a_l` at each energy.
    fn law2(energies: &[f64], a_l: &[f64]) -> DiscreteTwoBody {
        let records = DiscreteTwoBodySubsection {
            lang: 0,
            nw: a_l.len() as i64,
            nl: a_l.len() as i64,
            a_l: a_l.to_vec(),
        };
        DiscreteTwoBody {
            ne: energies.len() as i64,
            energy: energies.to_vec(),
            distribution: vec![records; energies.len()],
            ..Default::default()
        }
    }

    fn table(angle: &AngleDistribution, i: usize) -> &Tabular {
        let AngleAtEnergy::Tabular(t) = &angle.mu[i] else {
            panic!("a tabular cosine distribution");
        };
        t
    }

    /// A table's density at `m`, linear in between its points.
    fn at(t: &Tabular, m: f64) -> f64 {
        let i = t.x.partition_point(|&x| x <= m).clamp(1, t.x.len() - 1);
        let f = (m - t.x[i - 1]) / (t.x[i] - t.x[i - 1]);
        t.p[i - 1] + f * (t.p[i] - t.p[i - 1])
    }

    /// A table's mean cosine, exact for a density linear in between points.
    fn mean_cosine(t: &Tabular) -> f64 {
        t.x.windows(2)
            .zip(t.p.windows(2))
            .map(|(x, p)| {
                (x[1] - x[0]) / 6.0 * (p[0] * (2.0 * x[0] + x[1]) + p[1] * (x[0] + 2.0 * x[1]))
            })
            .sum()
    }

    #[test]
    fn a_laboratory_frame_legendre_series_is_tabulated_as_given() {
        let a2 = -0.19;
        let angle = lab_angle(&law2(&[1.4e7], &[0.0, a2]), false, 0.9991673, 102).unwrap();
        let t = table(&angle, 0);
        assert_eq!(t.c.as_ref().and_then(|c| c.last()), Some(&1.0));
        let peak = 0.5 * (1.0 + 2.5 * -a2);
        for k in 0..=40 {
            let m = -1.0 + k as f64 / 20.0;
            let want = 0.5 * (1.0 + 5.0 * a2 * (3.0 * m * m - 1.0) / 2.0);
            assert!(
                (at(t, m) - want).abs() < 2.0 * ANGLE_TOLERANCE * peak,
                "density {} at mu {m}, not {want}",
                at(t, m)
            );
        }
        // Across the neutron's path over twenty times as often as along it.
        assert!(at(t, 0.0) > 20.0 * at(t, 1.0));
    }

    #[test]
    fn a_centre_of_mass_distribution_is_aberrated_into_the_laboratory() {
        let awr = 0.9991673;
        let angle = lab_angle(&law2(&[1e-5, 1.4e7], &[]), true, awr, 102).unwrap();
        // At 1e-5 eV the centre of mass moves at 7e-8 of light's speed, so
        // the frames agree to about that.
        assert!(mean_cosine(table(&angle, 0)).abs() < 1e-7);
        // Isotropic in a centre of mass moving at beta, the mean laboratory
        // cosine is 1/beta - (1 - beta^2)/(2 beta^2) ln((1 + beta)/(1 - beta)).
        let beta = centre_of_mass_speed(1.4e7, awr);
        assert!((beta - 0.0860).abs() < 1e-4, "beta {beta}");
        let want = 1.0 / beta
            - (1.0 - beta * beta) / (2.0 * beta * beta) * ((1.0 + beta) / (1.0 - beta)).ln();
        let got = mean_cosine(table(&angle, 1));
        assert!((got - want).abs() < 1e-5, "mean cosine {got}, not {want}");
    }

    #[test]
    fn a_tabulated_distribution_is_kept_and_an_unknown_lang_refused() {
        let mut records = law2(&[1e6], &[]);
        records.distribution[0] = DiscreteTwoBodySubsection {
            lang: 12,
            nw: 6,
            nl: 3,
            a_l: vec![-1.0, 0.25, 0.0, 0.5, 1.0, 0.75],
        };
        let angle = lab_angle(&records, false, 1.0, 102).unwrap();
        for (m, want) in [(-1.0, 0.25), (-0.5, 0.375), (0.0, 0.5), (1.0, 0.75)] {
            assert!((at(table(&angle, 0), m) - want).abs() < 1e-12);
        }
        records.distribution[0].lang = 1;
        let err = lab_angle(&records, false, 1.0, 102)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("MT 102's LAW=2 photon at 1e6 eV") && err.contains("LANG=1"),
            "{err}"
        );
    }

    #[test]
    fn a_law_2_photon_with_no_single_product_is_refused() {
        let mut data = IncidentNeutron::new(1, 1, 0);
        let mut rx = Reaction::new(102);
        rx.products.extend([acer_photon(), acer_photon()]);
        data.reactions.insert(102, rx);
        assert!(restore(&mut data, &h1_capture()).is_err());
    }

    #[test]
    fn acer_tables_with_zero_probability_are_refused() {
        let dist = &acer_photon().distribution[0];
        let err = crate::distributions::check_cdfs(102, "photon", dist).unwrap_err();
        assert!(err.to_string().contains("CDF ending at 0"), "{err}");
    }
}
