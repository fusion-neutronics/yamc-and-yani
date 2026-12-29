//! What a data-uncertainty run reports to a caller, as nested maps and lists.
//!
//! [`Info`] derives the form the results file stores, whose maps keyed by
//! tuples are lists of pairs. A report keys them by one readable string
//! (`"W186 (n,p)"`), so it survives JSON and a glance, and names what the
//! stored form leaves to be worked out, such as a channel's evaluated sigma.

use std::collections::{BTreeMap, BTreeSet};

use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};

use crate::covariance_sample::{FieldRepair, Repair};
use crate::nearest_correlation::CorrelationRepair;
use crate::resonance_rates::ResonanceMethod;
use crate::resonance_sampling::{NotedParameter, SamplerReport};
use crate::uncertainty::{FluxResponseReport, Info, NoisyOutput, Output, Unconverged};

/// Writes every field of a struct into a map, each through `view` where one is
/// given. The struct is taken apart without `..`, so a field added to it does
/// not compile until it is reported.
macro_rules! fields {
    ($map:ident, $value:expr => $type:ident { $($field:ident $(as $view:expr)?),* $(,)? }) => {
        let $type { $($field),* } = $value;
        $($map.serialize_entry(stringify!($field), &fields!(@ $field $(, $view)?))?;)*
    };
    (@ $field:ident) => { $field };
    (@ $field:ident, $view:expr) => { $view($field) };
}

/// Every entry of an [`Info`], and `has_gaps`.
pub struct InfoReport<'a>(pub &'a Info);

impl Serialize for InfoReport<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        fields!(map, self.0 => Info {
            samples,
            converged,
            convergence,
            hit_cap,
            stopped_early,
            flux_response as |f: &FluxResponseReport| f.name(),
            unconverged as UnconvergedReport,
            noise_removed,
            noisy as |rows| Each(rows, noisy_entry),
            perturbed,
            no_covariance_data,
            skipped_cross_material,
            applied_cross_material,
            skipped_other_file,
            // The two kinds in MT order.
            mirrored_disagree as Joined,
            skipped_nc,
            unsupported_layouts,
            malformed_blocks,
            rate_fraction_covered as Joined,
            rate_fraction_covered_total,
            partials_above_rate as Joined,
            partials_below_rate as Joined,
            derived_opposing_uncorrelated as opposing_pairs,
            lumped_covariance_not_assignable as Joined,
            covariance_repaired,
            covariance_source,
            covariance_warnings,
            covariance_repairs as |repairs| Each(repairs, repair_entry),
            covariance_repaired_reactions,
            covariance_repaired_outside_bound,
            worst_sigma_change,
            rate_weighted_sigma_change,
            sigma_at_least_one as Joined,
            sigma_at_least_ten as Joined,
            sigma_at_least_one_outside_bound as Joined,
            rates_sampled,
            rates_floored,
            cross_section_points_floored,
            shielding_recollapses,
            shielding_recollapse_seconds,
            shielding_pointwise,
            shielding_rate_level,
            spectra_with_flux_sigma,
            spectra_without_flux_sigma,
            flux_rates_without_terms as joined_set,
            flux_lognormal_not_carried,
            cross_material_adjusted,
            lognormal_not_carried,
            resonance_parameters as ResonanceReport,
            flux_bins_sampled,
            half_lives_perturbed,
            no_half_life_uncertainty,
            half_life_uncertainty_not_carried,
            half_lives_sampled,
            decay_branchings_perturbed,
            no_decay_branching_uncertainty,
            decay_branchings_too_wide,
            decay_branchings_partly_held,
            decay_branchings_sigma_adjusted,
            decay_branchings_floored,
            decay_branchings_sampled,
            decay_energies_perturbed,
            no_decay_energy_uncertainty,
            decay_energy_uncertainty_not_carried,
            decay_photon_lines_perturbed,
            no_decay_photon_line_uncertainty,
            decay_photon_line_uncertainty_not_carried,
            decay_photon_spectra_folded,
            fission_yields_perturbed,
            no_fission_yield_uncertainty,
            fission_yield_uncertainty_not_carried,
            fission_yields_mapping_mismatch,
            isomer_branchings_perturbed as joined_set,
            no_isomer_branching_uncertainty as joined_set,
            isomer_branching_blocks_not_used,
            isomer_branching_covariance_repaired,
            isomer_branching_lognormal_not_carried,
            isomer_production_sigma as Joined,
            isomer_branchings_sampled,
            isomer_branchings_clipped as Joined,
            damage_energy,
            statistical_rates,
            statistical_floored,
            statistical_sampled,
            not_perturbed,
            composition_ranges,
            composition_balance,
            sources,
        });
        // How many replicas the transport carried when it tallied them itself.
        let replicas = match self.0.flux_response {
            FluxResponseReport::ReplicaWeights { replicas } => Some(replicas),
            _ => None,
        };
        map.serialize_entry("transport_replicas", &replicas)?;
        map.serialize_entry("has_gaps", &self.0.has_gaps())?;
        map.end()
    }
}

/// The sigmas that missed the convergence target, each with the `campaign` too
/// where it is of a time-correction factor.
pub struct UnconvergedReport<'a>(pub &'a [Unconverged]);

impl Serialize for UnconvergedReport<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Entry<'a> {
            output: &'static str,
            nuclide: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            campaign: Option<usize>,
            step: usize,
            relative_standard_error: Option<f64>,
        }
        serializer.collect_seq(self.0.iter().map(|u| Entry {
            output: u.output.name(),
            nuclide: u.output.nuclide(),
            campaign: match u.output {
                Output::TimeCorrectionFactor { campaign, .. } => Some(campaign),
                _ => None,
            },
            step: u.step,
            relative_standard_error: u.relative_standard_error,
        }))
    }
}

/// How each nuclide's resonance-parameter covariance was used: the `method`,
/// the `reason` it fell back to the first-order rows (`None` where the
/// parameters were sampled), and each sampled range's report.
pub struct ResonanceReport<'a>(pub &'a BTreeMap<String, ResonanceMethod>);

impl Serialize for ResonanceReport<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Entry<'a> {
            method: &'static str,
            largest_correlation_change: f64,
            correlation_frobenius_change: f64,
            reason: Option<&'a str>,
            ranges: Vec<Range<'a>>,
        }
        serializer.collect_map(self.0.iter().map(|(nuclide, method)| {
            let (largest, frobenius) = method.correlation_change();
            let (reason, ranges) = match method {
                ResonanceMethod::Sampled { ranges } => {
                    (None, ranges.iter().map(Range::new).collect())
                }
                ResonanceMethod::FirstOrder { reason } => (Some(reason.as_str()), Vec::new()),
            };
            let entry = Entry {
                method: method.name(),
                largest_correlation_change: largest,
                correlation_frobenius_change: frobenius,
                reason,
                ranges,
            };
            (nuclide, entry)
        }))
    }
}

#[derive(Serialize)]
struct Range<'a> {
    isotope: usize,
    range: usize,
    gaussian: usize,
    lognormal: usize,
    held: usize,
    zero_mean_widths: Vec<Noted>,
    negative_mean_widths: Vec<Noted>,
    zero_variance_with_covariance: usize,
    stated_repair: &'a Option<CorrelationRepair>,
    unattainable_pairs: usize,
    transformed_repair: &'a Option<CorrelationRepair>,
    largest_correlation_change: f64,
    correlation_frobenius_change: f64,
}

impl<'a> Range<'a> {
    fn new(r: &'a SamplerReport) -> Self {
        Range {
            isotope: r.isotope,
            range: r.range,
            gaussian: r.gaussian,
            lognormal: r.lognormal,
            held: r.held,
            zero_mean_widths: r.zero_mean_widths.iter().map(Noted::new).collect(),
            negative_mean_widths: r.negative_mean_widths.iter().map(Noted::new).collect(),
            zero_variance_with_covariance: r.zero_variance_with_covariance,
            stated_repair: &r.stated_repair,
            unattainable_pairs: r.unattainable_pairs,
            transformed_repair: &r.transformed_repair,
            largest_correlation_change: r.correlation_change,
            correlation_frobenius_change: r.correlation_frobenius_change,
        }
    }
}

#[derive(Serialize)]
struct Noted {
    index: usize,
    location: String,
    quantity: String,
    value: f64,
    sigma: f64,
}

impl Noted {
    fn new(p: &NotedParameter) -> Self {
        Noted {
            index: p.index,
            location: format!("{:?}", p.location),
            quantity: format!("{:?}", p.quantity),
            value: p.value,
            sigma: p.sigma,
        }
    }
}

fn noisy_entry(n: &NoisyOutput) -> impl Serialize + '_ {
    #[derive(Serialize)]
    struct Entry<'a> {
        output: &'static str,
        nuclide: Option<&'a str>,
        step: usize,
        replica_spread: f64,
        noise: f64,
        standard_deviation: f64,
    }
    Entry {
        output: n.output.name(),
        nuclide: n.output.nuclide(),
        step: n.step,
        replica_spread: n.replica_spread,
        noise: n.noise,
        standard_deviation: n.standard_deviation,
    }
}

/// A repair with its channels by kind, each the evaluated variance and the
/// evaluated and sampled relative sigmas, so the change reads off one entry. A
/// negative stated variance has no sigma.
fn repair_entry(r: &Repair) -> impl Serialize + '_ {
    #[derive(Serialize)]
    struct Channel {
        evaluated_variance: f64,
        evaluated_sigma: Option<f64>,
        sampled_sigma: f64,
    }
    #[derive(Serialize)]
    struct Entry<'a> {
        nuclide: &'a str,
        spectrum: usize,
        #[serde(flatten)]
        field: &'a FieldRepair,
        channels: BTreeMap<&'a str, Channel>,
    }
    let channels = r.channels.iter().map(|c| {
        let channel = Channel {
            evaluated_variance: c.evaluated_variance,
            evaluated_sigma: c.evaluated_sigma(),
            sampled_sigma: c.sampled,
        };
        (c.kind.as_str(), channel)
    });
    Entry {
        nuclide: &r.nuclide,
        spectrum: r.spectrum,
        field: &r.field,
        channels: channels.collect(),
    }
}

/// Each channel's pairs of kinds as lists.
fn opposing_pairs(
    channels: &BTreeMap<(String, String), BTreeSet<(String, String)>>,
) -> BTreeMap<String, Vec<Vec<&str>>> {
    channels
        .iter()
        .map(|(channel, pairs)| {
            let pairs = pairs.iter().map(|(a, b)| vec![a.as_str(), b]).collect();
            (channel.join(), pairs)
        })
        .collect()
}

/// A list of `view` of every item.
struct Each<'a, T, F>(&'a [T], F);

impl<'a, T, R: Serialize + 'a, F: Fn(&'a T) -> R> Serialize for Each<'a, T, F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut list = serializer.serialize_seq(Some(self.0.len()))?;
        for item in self.0 {
            list.serialize_element(&(self.1)(item))?;
        }
        list.end()
    }
}

/// A key of several parts as one string.
trait Join {
    fn join(&self) -> String;
}

impl Join for (String, String) {
    fn join(&self) -> String {
        format!("{} {}", self.0, self.1)
    }
}

impl Join for (String, String, String) {
    fn join(&self) -> String {
        format!("{} {} {}", self.0, self.1, self.2)
    }
}

/// A nuclide and an MT.
impl Join for (String, i32) {
    fn join(&self) -> String {
        format!("{} MT{}", self.0, self.1)
    }
}

/// A map with its keys joined.
struct Joined<'a, K, V>(&'a BTreeMap<K, V>);

impl<K: Join, V: Serialize> Serialize for Joined<'_, K, V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(key, value)| (key.join(), value)))
    }
}

fn joined_set<K: Join>(set: &BTreeSet<K>) -> Vec<String> {
    set.iter().map(Join::join).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{json, to_value};

    use super::*;
    use crate::covariance_sample::ChannelSigma;

    fn pair(a: &str, b: &str) -> (String, String) {
        (a.to_string(), b.to_string())
    }

    #[test]
    fn a_key_of_several_parts_is_one_string() {
        let info = Info {
            sigma_at_least_one: [(pair("W186", "(n,p)"), 12.0)].into(),
            mirrored_disagree: [(("O16".into(), "(n,a)".into(), "(n,p)".into()), 0.5)].into(),
            lumped_covariance_not_assignable: [(
                ("W180".into(), 852),
                ["(n,2n)".to_string()].into(),
            )]
            .into(),
            derived_opposing_uncorrelated: [(
                pair("H2", "(n,2n)"),
                [pair("(n,total)", "(n,gamma)")].into(),
            )]
            .into(),
            isomer_branchings_perturbed: [pair("Co59", "(n,gamma)")].into(),
            ..Default::default()
        };
        let report = to_value(InfoReport(&info)).unwrap();
        assert_eq!(report["sigma_at_least_one"], json!({"W186 (n,p)": 12.0}));
        assert_eq!(report["mirrored_disagree"], json!({"O16 (n,a) (n,p)": 0.5}));
        assert_eq!(
            report["lumped_covariance_not_assignable"],
            json!({"W180 MT852": ["(n,2n)"]})
        );
        assert_eq!(
            report["derived_opposing_uncorrelated"],
            json!({"H2 (n,2n)": [["(n,total)", "(n,gamma)"]]})
        );
        assert_eq!(
            report["isomer_branchings_perturbed"],
            json!(["Co59 (n,gamma)"])
        );
        assert_eq!(report["has_gaps"], true);
    }

    #[test]
    fn a_repair_gives_each_channel_by_kind() {
        let channel = |kind: &str, evaluated_variance, sampled| ChannelSigma {
            kind: kind.into(),
            evaluated_variance,
            sampled,
        };
        let info = Info {
            covariance_repairs: vec![Repair {
                nuclide: "W182".into(),
                spectrum: 1,
                field: FieldRepair {
                    lambda_min: -1e-4,
                    largest_correlation_change: 2e-4,
                    correlation_frobenius_change: 3e-4,
                    cells: 4,
                    held_cells: 1,
                    converged: true,
                },
                channels: vec![
                    channel("(n,2n)", 0.25, 0.75),
                    channel("(n,a)", -0.001, 0.02),
                ],
            }],
            ..Default::default()
        };
        let report = to_value(InfoReport(&info)).unwrap();
        assert_eq!(
            report["covariance_repairs"],
            json!([{
                "nuclide": "W182",
                "spectrum": 1,
                "lambda_min": -1e-4,
                "largest_correlation_change": 2e-4,
                "correlation_frobenius_change": 3e-4,
                "cells": 4,
                "held_cells": 1,
                "converged": true,
                "channels": {
                    "(n,2n)": {
                        "evaluated_variance": 0.25, "evaluated_sigma": 0.5, "sampled_sigma": 0.75
                    },
                    // A negative variance has no sigma, rather than one of zero.
                    "(n,a)": {
                        "evaluated_variance": -0.001, "evaluated_sigma": null, "sampled_sigma": 0.02
                    },
                },
            }])
        );
    }

    #[test]
    fn a_resonance_method_gives_its_ranges_or_its_reason() {
        let repair = CorrelationRepair {
            lambda_min: -1e-3,
            frobenius_change: 2e-3,
            max_change: 1e-3,
            parameters: 9,
            iterations: 4,
            converged: true,
        };
        let range = SamplerReport {
            isotope: 0,
            range: 0,
            gaussian: 3,
            lognormal: 5,
            held: 1,
            zero_mean_widths: Vec::new(),
            negative_mean_widths: Vec::new(),
            zero_variance_with_covariance: 0,
            stated_repair: Some(repair),
            unattainable_pairs: 0,
            transformed_repair: None,
            correlation_change: 1e-3,
            correlation_frobenius_change: 2e-3,
        };
        let methods = [
            (
                "W186".to_string(),
                ResonanceMethod::Sampled {
                    ranges: vec![range],
                },
            ),
            (
                "La138".to_string(),
                ResonanceMethod::FirstOrder {
                    reason: "MF=32 does not match MF=2".into(),
                },
            ),
        ]
        .into();
        let report = to_value(ResonanceReport(&methods)).unwrap();
        let sampled = &report["W186"];
        assert_eq!(sampled["method"], "parameters sampled");
        assert!(sampled["reason"].is_null());
        assert_eq!(sampled["largest_correlation_change"], 1e-3);
        assert_eq!(sampled["correlation_frobenius_change"], 2e-3);
        let range = &sampled["ranges"][0];
        assert_eq!(range["lognormal"], 5);
        assert_eq!(range["stated_repair"]["iterations"], 4);
        assert!(range["transformed_repair"].is_null());
        assert_eq!(
            report["La138"],
            json!({
                "method": "first-order rows",
                "largest_correlation_change": 0.0,
                "correlation_frobenius_change": 0.0,
                "reason": "MF=32 does not match MF=2",
                "ranges": [],
            })
        );
    }

    #[test]
    fn only_a_time_correction_factor_has_a_campaign() {
        let missed = |output| Unconverged {
            output,
            step: 2,
            relative_standard_error: Some(0.25),
        };
        let factor = Output::TimeCorrectionFactor {
            campaign: 1,
            emitter: "Co60".into(),
        };
        let report = [missed(Output::Activity), missed(factor)];
        assert_eq!(
            to_value(UnconvergedReport(&report)).unwrap(),
            json!([
                {"output": "activity", "nuclide": null, "step": 2, "relative_standard_error": 0.25},
                {"output": "time_correction_factor", "nuclide": "Co60", "campaign": 1, "step": 2,
                 "relative_standard_error": 0.25},
            ])
        );
    }

    #[test]
    fn the_flux_response_gives_the_replicas_the_transport_carried() {
        let mut info = Info::default();
        let report = to_value(InfoReport(&info)).unwrap();
        assert_eq!(report["flux_response"], "supplied");
        assert!(report["transport_replicas"].is_null());
        info.flux_response = FluxResponseReport::ReplicaWeights { replicas: 64 };
        let report = to_value(InfoReport(&info)).unwrap();
        assert_eq!(report["flux_response"], "replica_weights");
        assert_eq!(report["transport_replicas"], 64);
    }
}
