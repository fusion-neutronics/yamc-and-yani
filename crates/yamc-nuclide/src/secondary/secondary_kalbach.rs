//! Kalbach-Mann correlated angle-energy sampling.
//!
//! Based on:
//! - Kalbach, C. (1988). "Systematics of continuum angular distributions:
//!   Extensions to higher energies", Phys. Rev. C 37, 2350-2370.

use super::tables::{Bracket, Landing, Table};
use crate::sampling::kalbach_mann_cosine;
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Interpolation {
    Histogram,
    LinLin,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KalbachMann {
    pub energy: Vec<f64>, // incident energy grid
    pub distributions: Vec<KMTable>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KMTable {
    pub interpolation: Interpolation,
    pub n_discrete: usize,
    pub e_out: Vec<f64>,
    pub p: Vec<f64>,
    pub c: Vec<f64>,
    pub r: Vec<f64>,
    pub a: Vec<f64>,
}

impl KMTable {
    /// Normalize the PDF and CDF by the integral (last CDF value).
    pub fn normalize(&mut self) {
        crate::reaction_product::tabulated::normalize_table(&mut self.p, &mut self.c);
    }

    fn spectrum(&self) -> Table<'_> {
        Table {
            x: &self.e_out,
            p: &self.p,
            c: &self.c,
            linear: matches!(self.interpolation, Interpolation::LinLin),
            n_lines: self.n_discrete,
        }
    }

    /// `r` or `a` where the spectrum landed, interpolated as the density is.
    fn along(&self, parameter: &[f64], landing: Landing) -> f64 {
        let low = parameter[landing.lower];
        match self.interpolation {
            Interpolation::LinLin if !landing.is_line => {
                low + landing.fraction * (parameter[landing.lower + 1] - low)
            }
            _ => low,
        }
    }
}

impl KalbachMann {
    /// Sample outgoing energy and angle from Kalbach-Mann distribution.
    pub fn sample<R: Rng>(&self, e_in: f64, rng: &mut R) -> (f64, f64) {
        let n_energy = self.energy.len();
        if n_energy < 2 {
            return (e_in, 2.0 * rng.random::<f64>() - 1.0);
        }

        let bracket = Bracket::of(&self.energy, e_in);
        let chosen = bracket.pick(rng.random::<f64>());
        let table = &self.distributions[chosen];
        let landing = table.spectrum().at(rng.random::<f64>());
        let e_out = if landing.is_line {
            landing.x
        } else {
            bracket.on_unit_base(landing.x, chosen, |i| self.distributions[i].spectrum())
        };
        let (km_r, km_a) = (
            table.along(&table.r, landing),
            table.along(&table.a, landing),
        );

        let mu = kalbach_mann_cosine(km_r, km_a, rng.random(), rng.random());

        (e_out, mu)
    }
}
