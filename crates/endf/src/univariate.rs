//! The distributions of one quantity, an energy or a cosine, that the readers
//! return. They hold what the file gives and nothing worked out from it.

use crate::error::{Error, Result};

/// How a [`Tabular`] density goes from one of its points to the next. The numbers
/// are the ones ENDF-6 gives the laws (INT, ENDF-102 table 0.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    Histogram = 1,
    #[default]
    LinearLinear = 2,
    /// Straight in the density and the logarithm of the quantity.
    LinearLog = 3,
    /// Straight in the logarithm of the density and the quantity.
    LogLinear = 4,
    LogLog = 5,
}

impl Interpolation {
    const ALL: [Interpolation; 5] = [
        Interpolation::Histogram,
        Interpolation::LinearLinear,
        Interpolation::LinearLog,
        Interpolation::LogLinear,
        Interpolation::LogLog,
    ];

    /// The law with an ENDF-6 number.
    pub fn from_endf_code(code: i32) -> Result<Interpolation> {
        let law = Self::ALL.into_iter().find(|law| law.endf_code() == code);
        law.ok_or_else(|| Error::BadInterpolation {
            name: code.to_string(),
        })
    }

    /// The law's ENDF-6 number.
    pub fn endf_code(self) -> i32 {
        self as i32
    }
}

/// Values that each have a probability.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Discrete {
    pub x: Vec<f64>,
    pub p: Vec<f64>,
    /// The running sum of the probabilities, where the file has one: an ACE table
    /// does. It is the file's own, whose rounding differs from that of `p`.
    pub c: Option<Vec<f64>>,
}

impl Discrete {
    /// Without a running sum.
    pub fn new(x: Vec<f64>, p: Vec<f64>) -> Discrete {
        Discrete { x, p, c: None }
    }
}

/// A probability density at a number of points.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Tabular {
    pub x: Vec<f64>,
    pub p: Vec<f64>,
    pub interpolation: Interpolation,
    /// The probability of a value below each point, where the file has it. See
    /// [`Discrete::c`].
    pub c: Option<Vec<f64>>,
}

impl Tabular {
    /// Without the probabilities below each point.
    pub fn new(x: Vec<f64>, p: Vec<f64>, interpolation: Interpolation) -> Tabular {
        Tabular {
            x,
            p,
            interpolation,
            c: None,
        }
    }

    /// With the probability `c` of a value below each point.
    pub fn with_cdf(
        x: Vec<f64>,
        p: Vec<f64>,
        interpolation: Interpolation,
        c: Vec<f64>,
    ) -> Tabular {
        Tabular {
            c: Some(c),
            ..Tabular::new(x, p, interpolation)
        }
    }
}

/// Every value from `a` to `b` alike.
#[derive(Debug, Clone, PartialEq)]
pub struct Uniform {
    pub a: f64,
    pub b: f64,
}

impl Uniform {
    pub fn new(a: f64, b: f64) -> Uniform {
        Uniform { a, b }
    }
}

/// Any one of the distributions.
#[derive(Debug, Clone, PartialEq)]
pub enum Univariate {
    Discrete(Discrete),
    Tabular(Tabular),
    Uniform(Uniform),
    Mixture(Mixture),
}

/// One of several distributions, each with a probability to be the one used.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mixture {
    pub probability: Vec<f64>,
    pub distribution: Vec<Univariate>,
}

impl Mixture {
    pub fn new(probability: Vec<f64>, distribution: Vec<Univariate>) -> Mixture {
        Mixture {
            probability,
            distribution,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_law_has_its_endf_number() {
        for (code, law) in (1..).zip(Interpolation::ALL) {
            assert_eq!(law.endf_code(), code);
            assert_eq!(Interpolation::from_endf_code(code).unwrap(), law);
        }
        // 6 is for the penetrability of a charged particle, and 0 is none.
        assert!(Interpolation::from_endf_code(6).is_err());
        assert!(Interpolation::from_endf_code(0).is_err());
    }
}
