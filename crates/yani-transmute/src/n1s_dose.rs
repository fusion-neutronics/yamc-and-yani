//! A N1S shutdown dose rate: decay photon tallies, one per irradiation
//! campaign, corrected to the times of a schedule and summed.
//!
//! The time-correction factors come from `yani_decay`, and their nuclear-data
//! uncertainty from [`crate::n1s_uncertainty`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use yani::ChainNuclide;

use crate::n1s_uncertainty::{time_correction_factor_ensemble, ReplicaTcfs, TcfEnsemble};
use crate::uncertainty::{DataUncertainty, SpreadAccumulator};

/// One flat row of tally bins per requested schedule step.
pub type Rows = Vec<Vec<f64>>;

/// One campaign's decay photon tally, and when it ran.
#[derive(Debug, Clone)]
pub struct CampaignTally {
    /// The emitters the tally is binned by.
    pub nuclides: Vec<String>,
    pub n_scores: usize,
    /// Slowest to fastest: score, emitter, energy and mesh.
    pub mean: Vec<f64>,
    pub standard_deviation: Vec<f64>,
    /// The campaign's own rate in each schedule step, zero in the others'.
    pub source_rates: Vec<f64>,
}

impl CampaignTally {
    fn corrected(
        &self,
        tcf: &HashMap<String, Vec<f64>>,
        steps: &[usize],
        sum_nuclides: bool,
    ) -> Result<yani_decay::CorrectedSteps, String> {
        yani_decay::apply_time_correction(
            &self.mean,
            &self.standard_deviation,
            &self.nuclides,
            self.n_scores,
            tcf,
            steps,
            sum_nuclides,
        )
    }
}

/// The dose over every campaign, per requested step and tally bin.
#[derive(Debug, Clone)]
pub struct TimeCorrectedDose {
    pub mean: Rows,
    /// From the transport's statistics, the campaigns being independent runs.
    pub standard_deviation: Rows,
    /// The mean by emitter. Empty when no tally has any.
    pub by_nuclide: BTreeMap<String, Rows>,
    pub data: Option<DoseDataUncertainty>,
}

/// The nuclear-data uncertainty of a [`TimeCorrectedDose`].
#[derive(Debug, Clone)]
pub struct DoseDataUncertainty {
    pub standard_deviation: Rows,
    /// The standard error of `standard_deviation`, not a number where the
    /// replicas do not give one.
    pub standard_error: Rows,
    /// With each emitter's photon spectra sharing one normalisation deviate:
    /// see [`TcfEnsemble::replicas_correlated`].
    pub standard_deviation_correlated: Rows,
    /// With the transport's statistics, in quadrature.
    pub total: Rows,
    pub total_correlated: Rows,
    pub ensemble: TcfEnsemble,
}

/// Correct each campaign's tally to the time-correction factors' `steps` (1 is
/// the end of the first schedule step) and sum them. A `request` adds the
/// nuclear-data uncertainty.
pub fn time_corrected_dose(
    campaigns: &[CampaignTally],
    timesteps: &[f64],
    steps: &[usize],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    request: Option<&DataUncertainty>,
) -> Result<TimeCorrectedDose, String> {
    let mut mean: Rows = Vec::new();
    let mut variance: Rows = Vec::new();
    let mut by_nuclide: BTreeMap<String, Rows> = BTreeMap::new();
    for campaign in campaigns {
        let nuclides = &campaign.nuclides;
        let tcf = yani_decay::time_correction_factors(
            nuclides,
            timesteps,
            &campaign.source_rates,
            chain,
        )?;
        let (means, mut squares) = campaign.corrected(&tcf, steps, true)?;
        squares.iter_mut().flatten().for_each(|s| *s *= *s);
        if mean.is_empty() {
            (mean, variance) = (means, squares);
        } else {
            if means.iter().zip(&mean).any(|(a, b)| a.len() != b.len()) {
                return Err(
                    "per-source tally results have mismatched bin counts; all runs must use the \
                     same tally shape and parent_nuclides"
                        .to_string(),
                );
            }
            add(&mut mean, &means);
            add(&mut variance, &squares);
        }

        // Without emitters the dose is zero and has nothing to break down.
        if nuclides.is_empty() {
            continue;
        }
        let (per_nuclide, _) = campaign.corrected(&tcf, steps, false)?;
        for (r, row) in per_nuclide.iter().enumerate() {
            let stride = row.len() / nuclides.len();
            for (p, name) in nuclides.iter().enumerate() {
                let entry = by_nuclide
                    .entry(name.clone())
                    .or_insert_with(|| vec![vec![0.0; stride]; steps.len()]);
                for (total, v) in entry[r].iter_mut().zip(&row[p * stride..(p + 1) * stride]) {
                    *total += v;
                }
            }
        }
    }
    let standard_deviation = map_bins(&variance, |v| v.sqrt());

    let data = request
        .map(|request| {
            data_uncertainty(
                campaigns,
                timesteps,
                steps,
                chain,
                request,
                &standard_deviation,
            )
        })
        .transpose()?;
    Ok(TimeCorrectedDose {
        mean,
        standard_deviation,
        by_nuclide,
        data,
    })
}

/// Each replica's time-correction factors applied to the same tallies, and the
/// spread taken per bin.
fn data_uncertainty(
    campaigns: &[CampaignTally],
    timesteps: &[f64],
    steps: &[usize],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    request: &DataUncertainty,
    statistical: &Rows,
) -> Result<DoseDataUncertainty, String> {
    // Every campaign's emitters: runs of different materials can differ in them.
    let mut emitters: Vec<String> = Vec::new();
    for name in campaigns.iter().flat_map(|c| &c.nuclides) {
        if !emitters.contains(name) {
            emitters.push(name.clone());
        }
    }
    let rates: Vec<Vec<f64>> = campaigns.iter().map(|c| c.source_rates.clone()).collect();
    let ensemble = time_correction_factor_ensemble(&emitters, timesteps, &rates, chain, request)?;

    let (standard_deviation, standard_error) =
        spread(campaigns, steps, &ensemble.replicas, statistical)?;
    let standard_deviation_correlated = if ensemble.replicas_correlated == ensemble.replicas {
        standard_deviation.clone()
    } else {
        spread(campaigns, steps, &ensemble.replicas_correlated, statistical)?.0
    };
    let total = |data: &Rows| -> Rows {
        let mut total = data.clone();
        for (t, s) in total.iter_mut().flatten().zip(statistical.iter().flatten()) {
            *t = (*t * *t + s * s).sqrt();
        }
        total
    };
    Ok(DoseDataUncertainty {
        total: total(&standard_deviation),
        total_correlated: total(&standard_deviation_correlated),
        standard_deviation,
        standard_error,
        standard_deviation_correlated,
        ensemble,
    })
}

/// The standard deviation over `replicas` of each bin's dose and the standard
/// error of that, in rows shaped as `like`. Running moments, so the replicas'
/// doses are never all held at once.
fn spread(
    campaigns: &[CampaignTally],
    steps: &[usize],
    replicas: &[ReplicaTcfs],
    like: &Rows,
) -> Result<(Rows, Rows), String> {
    let mut moments: Vec<Vec<SpreadAccumulator>> = like
        .iter()
        .map(|r| vec![SpreadAccumulator::default(); r.len()])
        .collect();
    for tcfs in replicas {
        let mut dose = map_bins(like, |_| 0.0);
        for (campaign, tcf) in campaigns.iter().zip(tcfs) {
            add(&mut dose, &campaign.corrected(tcf, steps, true)?.0);
        }
        for (m, x) in moments.iter_mut().flatten().zip(dose.iter().flatten()) {
            m.update(*x);
        }
    }
    Ok((
        map_bins(&moments, SpreadAccumulator::standard_deviation),
        map_bins(&moments, |m| {
            m.standard_deviation_standard_error().unwrap_or(f64::NAN)
        }),
    ))
}

fn map_bins<T>(rows: &[Vec<T>], f: impl Fn(&T) -> f64) -> Rows {
    rows.iter()
        .map(|row| row.iter().map(&f).collect())
        .collect()
}

fn add(total: &mut Rows, rows: &Rows) {
    for (t, v) in total.iter_mut().flatten().zip(rows.iter().flatten()) {
        *t += v;
    }
}
