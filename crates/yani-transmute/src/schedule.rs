//! Core irradiation/cooling timeline for transmutation.
//!
//! A [`Schedule`] is the numeric `(rate, dt)` timeline that drives a
//! transmutation calculation: each step is either an irradiation pulse (a
//! source rate held for a duration) or a decay-only cooldown. The Python
//! `PulseSchedule` wrapper builds one of these and adds the per-pulse neutron
//! source objects it needs for decay-photon shutdown-dose identity grouping;
//! all of the timeline logic (duration units, derivation, validation) lives
//! here in the core.

/// Convert a duration of `value` in `unit` to seconds.
///
/// The time units the unit parser knows, the same ones tally and material
/// units use: `s` with SI prefixes (`ms`, `us`, `ns`), `min`, `h`, `d`, and
/// `a` for a year (annum, 365.25 days). `value` must be non-negative.
pub fn duration_to_seconds(value: f64, unit: &str) -> Result<f64, String> {
    if !value.is_finite() || value < 0.0 {
        return Err("duration value must be a finite, non-negative number".to_string());
    }
    let per_unit = yamc_units::convert(unit, "s")
        .map_err(|e| format!("unknown duration unit {unit:?}: {e}"))?;
    Ok(value * per_unit)
}

/// Validate a source strength or standalone flux magnitude before the solve.
pub fn check_pulse_rate(rate: f64) -> Result<(), String> {
    if !rate.is_finite() || rate < 0.0 {
        return Err(format!("rate must be non-negative and finite, got {rate}"));
    }
    Ok(())
}

/// One step of an irradiation/cooling timeline.
#[derive(Clone, Debug)]
pub struct ScheduleStep {
    /// Source strength in n/s for a transport schedule, or a dimensionless flux
    /// multiplier for standalone `Material::transmute`. `0.0` for a decay-only
    /// step (a cooldown, or a pulse with rate 0).
    pub rate: f64,
    /// Step duration in seconds.
    pub dt: f64,
    /// `true` for an irradiation pulse, `false` for a cooldown. A sourceless
    /// pulse is still a pulse; used for display/diagnostics only.
    pub is_pulse: bool,
}

/// An irradiation/cooling timeline: the validated `(rate, dt)` steps that drive
/// a transmutation calculation.
#[derive(Clone, Debug)]
pub struct Schedule {
    steps: Vec<ScheduleStep>,
}

impl Schedule {
    /// Build a schedule, requiring at least one step.
    pub fn new(steps: Vec<ScheduleStep>) -> Result<Self, String> {
        if steps.is_empty() {
            return Err("schedule must have at least one step".to_string());
        }
        for (i, step) in steps.iter().enumerate() {
            check_pulse_rate(step.rate).map_err(|e| format!("step {i}: {e}"))?;
        }
        Ok(Self { steps })
    }

    /// Number of steps.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the schedule has no steps (always `false` for a constructed
    /// `Schedule`; present for lint completeness).
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The steps in order.
    pub fn steps(&self) -> &[ScheduleStep] {
        &self.steps
    }

    /// Per-step durations (seconds), in order.
    pub fn timesteps(&self) -> Vec<f64> {
        self.steps.iter().map(|s| s.dt).collect()
    }

    /// Per-step rates, in order.
    pub fn source_rates(&self) -> Vec<f64> {
        self.steps.iter().map(|s| s.rate).collect()
    }

    /// Number of irradiation pulses (steps with `is_pulse == true`).
    pub fn pulse_count(&self) -> usize {
        self.steps.iter().filter(|s| s.is_pulse).count()
    }

    /// Elapsed time (seconds) at the end of each step, i.e. the running sum of
    /// step durations.
    /// The whole timeline \[s\]: every step, pulses and cooldowns.
    pub fn duration(&self) -> f64 {
        self.steps.iter().map(|s| s.dt).sum()
    }

    /// Each pulse's rate times its duration, summed: n/cm^2 for a flux
    /// magnitude rate, n for a source strength. A pulse of this over
    /// [`Self::duration`] is the train's time average.
    pub fn fluence(&self) -> f64 {
        self.steps
            .iter()
            .filter(|s| s.is_pulse)
            .map(|s| s.rate * s.dt)
            .sum()
    }

    pub fn cumulative_times(&self) -> Vec<f64> {
        let mut acc = 0.0;
        self.steps
            .iter()
            .map(|s| {
                acc += s.dt;
                acc
            })
            .collect()
    }
}

/// The durations of cooling steps that end at `times` \[s\] after shutdown:
/// the first from shutdown to `times[0]`, each next one the gap to its time,
/// so the steps' cumulative times are `times` exactly.
pub fn cooldown_durations(times: &[f64]) -> Result<Vec<f64>, String> {
    if times.is_empty() {
        return Err("give at least one time after shutdown".to_string());
    }
    let mut previous = 0.0;
    times
        .iter()
        .map(|&t| {
            if !t.is_finite() || t <= previous {
                return Err(format!(
                    "times after shutdown must be finite and increase from 0, but {t} s \
                     follows {previous} s"
                ));
            }
            let dt = t - previous;
            previous = t;
            Ok(dt)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooling_steps_end_at_the_times_given() {
        let (min, h, d) = (60.0, 3600.0, 86400.0);
        let dts = cooldown_durations(&[min, h, d]).unwrap();
        assert_eq!(dts, [min, h - min, d - h]);
        assert!(cooldown_durations(&[h, min])
            .unwrap_err()
            .contains("increase"));
        assert!(cooldown_durations(&[0.0]).is_err());
        assert!(cooldown_durations(&[]).is_err());
    }

    #[test]
    fn a_trains_duration_and_fluence_count_what_they_should() {
        let pulse = |rate, dt| ScheduleStep {
            rate,
            dt,
            is_pulse: true,
        };
        let pause = |dt| ScheduleStep {
            rate: 0.0,
            dt,
            is_pulse: false,
        };
        let s = Schedule::new(vec![pulse(2.0, 10.0), pause(5.0), pulse(4.0, 10.0)]).unwrap();
        assert_eq!(s.duration(), 25.0);
        assert_eq!(s.fluence(), 60.0);
    }

    #[test]
    fn duration_units() {
        assert_eq!(duration_to_seconds(1.0, "h").unwrap(), 3600.0);
        assert_eq!(duration_to_seconds(2.0, "d").unwrap(), 2.0 * 86400.0);
        assert_eq!(duration_to_seconds(1.0, "a").unwrap(), 365.25 * 86400.0);
        assert_eq!(duration_to_seconds(30.0, "s").unwrap(), 30.0);
    }

    #[test]
    fn duration_rejects_unknown_unit_and_negative() {
        assert!(duration_to_seconds(1.0, "fortnight").is_err());
        assert!(duration_to_seconds(-1.0, "s").is_err());
    }

    #[test]
    fn duration_rejects_non_finite() {
        assert!(duration_to_seconds(f64::NAN, "s").is_err());
        assert!(duration_to_seconds(f64::INFINITY, "s").is_err());
    }

    #[test]
    fn schedule_derivations() {
        let sched = Schedule::new(vec![
            ScheduleStep {
                rate: 1e20,
                dt: 3600.0,
                is_pulse: true,
            },
            ScheduleStep {
                rate: 0.0,
                dt: 7200.0,
                is_pulse: false,
            },
        ])
        .unwrap();
        assert_eq!(sched.len(), 2);
        assert_eq!(sched.timesteps(), vec![3600.0, 7200.0]);
        assert_eq!(sched.source_rates(), vec![1e20, 0.0]);
        assert_eq!(sched.cumulative_times(), vec![3600.0, 10800.0]);
        assert_eq!(sched.pulse_count(), 1);
    }

    #[test]
    fn empty_schedule_rejected() {
        assert!(Schedule::new(vec![]).is_err());
    }
}
