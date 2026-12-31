//! MT 301's fission term, from the HEATR tape.
//!
//! NJOY's HEATR takes the fission heating as the fragment energy alone. The
//! evaluation's own fission energy release (MF=1/MT=458) says how much goes
//! to fragments and betas, so for a fissile nuclide the fission term of the
//! heating row is replaced by that, using the fission KERMA (MT 318) HEATR
//! writes to its tape beside the total. The ACE table carries the total but
//! not MT 318, which is why the tape is kept.
//!
//! MT 901, heating-local, is not written: the loader builds it from MT 301
//! and the photon products (`yamc_nuclide::heating_local`), integrating each
//! photon spectrum exactly. A second, local-photon HEATR run is not needed
//! for it; the tape that run wrote integrated each spectrum with a trapezoid
//! on `E p(E)`, 2.1 MeV per W184 thermal capture where the photon data gives
//! 5.4.

use std::error::Error;

use endf::{FissionEnergyRelease, IncidentNeutron, Material};

/// Evaluate an MF=3 section's cross section at each energy, zero outside the
/// range the section covers.
///
/// Absent section means zero, which is the right answer for a channel the
/// evaluation does not have rather than an error: MT 318 is only there for a
/// fissile nuclide.
///
/// The range check is the part that matters. `Tabulated1D::eval` CLAMPS below
/// the first abscissa, returning `y[0]`, which is right for a cross section
/// tabulated from the bottom of the grid and wrong for a threshold reaction
/// that starts partway up it. HEATR writes MT 318, the fission KERMA, only
/// over the fission range: for Pa233 that is 248 points starting at 105.8 eV
/// with a nonzero first value, while MT 301 spans all 14,325 points from
/// 1e-5 eV. Clamping subtracted that first value at all 14,077 points below
/// the threshold, where the fission cross section is identically zero and
/// there is no fission KERMA to correct.
///
/// Two nuclides in ENDF/B-VIII.1 are affected, not the 42 an earlier count
/// here claimed. That count came from the EVALUATION's MF=3 MT 18, whose
/// leading zeros are an artefact of resonance-range fission living in MF=2
/// parameters; after RECONR reconstructs them sigma_f is nonzero from 1e-5 eV
/// and MT 318 spans the whole grid, leaving nothing for the clamp to act on.
/// Of the 88 cached evaluations carrying MT 18, exactly Pa233 (105.79 eV) and
/// Th232 (3994.41 eV) have a fission threshold above the bottom of the grid.
///
/// Only Pa233 was visible: its MT 301 dips to 20.9 eV-barn below the
/// threshold, so a 2.2e-6 offset is a 1.2e-7 relative error. Th232's MT 318
/// starts exactly on the MT 18 threshold point where sigma_f is still zero, so
/// its `y[0]` is 1e-14 and the offset is unmeasurable.
fn file3_xs(material: &Material, mt: i32, energies: &[f64]) -> Vec<f64> {
    let Some(section) = material.mf3(mt) else {
        return vec![0.0; energies.len()];
    };
    let sigma = &section.sigma;
    let (Some(&first), Some(&last)) = (sigma.x.first(), sigma.x.last()) else {
        return vec![0.0; energies.len()];
    };
    // The bound is a RELATIVE one, not an exact comparison.
    //
    // The energies come from the ACE table and the section from the HEATR
    // tape, parsed from different text, so the same grid point can differ in
    // the last bit: Cl35's first energy is 1e-5 on both sides and compares as
    // strictly less. An exact test zeroed the whole first point of the local
    // KERMA, 1.9e10 eV-barn, turning a fix into a worse defect than the one it
    // replaced.
    //
    // 1e-9 separates the two cases cleanly. A rounding difference is an ulp;
    // Pa233's MT 318 starts seven decades above the bottom of the grid. Note
    // the direction of the mistake to avoid: a tolerance as wide as 1e-5
    // RELATIVE would swallow real grid points. This has to be tight enough
    // not to.
    const SAME_POINT: f64 = 1e-9;
    let below = |e: f64| e < first - first.abs() * SAME_POINT;
    let above = |e: f64| e > last + last.abs() * SAME_POINT;
    energies
        .iter()
        .map(|&e| {
            if below(e) || above(e) {
                0.0
            } else {
                sigma.eval(e)
            }
        })
        .collect()
}

/// The fission energy release of an evaluation, or `None` where it has none.
///
/// Read from the ORIGINAL evaluation and with the fission neutron yield. Two
/// separate things, each of which silently loses the whole heating correction:
///
/// The material. MT 458 is an evaluated quantity that a HEATR PENDF tape does
/// not carry, so reading it from a tape finds nothing for every fissile
/// nuclide there is. Measured on U235 that put MT 301 3.7% and MT 901 6.7%
/// below the published values, with MT 18 itself agreeing, so nothing pointed
/// at the heating.
///
/// The yield. An evaluation that gives one coefficient per component takes its
/// prompt neutron term from the Sher-Beck formula, which needs nu-bar. U235
/// and Pu239 use the tabulated form and do not care, which is what makes this
/// worth stating: 25 of the 79 fissile evaluations in ENDF/B-VIII.1 do care,
/// and they are the minor actinides (Np237, the Pu and Am isotopes above 240,
/// every Cm) rather than anything a first test would reach for.
///
/// Neither failure is swallowed with `.ok()`. Doing that made "this evaluation
/// is fissile and its release could not be built" indistinguishable from "this
/// evaluation is not fissile".
pub fn fission_energy_release(
    evaluation: &Material,
) -> Result<Option<FissionEnergyRelease>, Box<dyn Error>> {
    if evaluation.mf1_mt458().is_none() {
        return Ok(None);
    }
    let nu = evaluation.mf1_mt452(452).map(|section| &section.nu);
    Ok(Some(
        FissionEnergyRelease::from_material(evaluation, nu).map_err(|e| {
            format!(
                "the evaluation has a fission energy release (MF=1 MT=458) but it \
             could not be read ({e}); it drives the heating correction and the \
             fission photon scaling, and both would be silently absent"
            )
        })?,
    ))
}

/// Correct the energy that fission leaves in place in the heating number, MT 301.
///
/// A fission leaves the kinetic energy of its fragments (EFR) and the energy of
/// their beta particles (EB) where it happens. The evaluation gives both, per
/// fission, in MF=1 MT=458. NJOY puts in its own estimate instead, and writes it
/// to its tape as MT 318. So each heating number gets the difference: the
/// evaluation's energy times the fission cross section, less MT 318.
///
/// `heatr` is the tape NJOY wrote, one material per temperature in the same
/// order as [`IncidentNeutron::temperatures`]. Does nothing for an evaluation
/// with no fission energy release.
pub fn correct_fission_heating(
    data: &mut IncidentNeutron,
    evaluation: &Material,
    heatr: &endf::njoy::Tape,
) -> Result<(), Box<dyn Error>> {
    let Some(release) = fission_energy_release(evaluation)? else {
        return Ok(());
    };
    let temperatures = data.temperatures();

    // The tape holds one material per temperature, in the order NJOY wrote
    // them, which is the order the temperatures were asked for.
    let tapes = endf::materials_from_str(&endf::njoy::tape_text(heatr))?;
    if tapes.len() != temperatures.len() {
        return Err(format!(
            "the HEATR tape holds {} materials for {} temperatures; they are \
             matched positionally, so a mismatch would silently pair a KERMA with \
             the wrong temperature",
            tapes.len(),
            temperatures.len()
        )
        .into());
    }

    let Some(fission) = data.reactions.get(&18).map(|rx| rx.xs.clone()) else {
        return Ok(());
    };
    let Some(heating) = data.reactions.get_mut(&301) else {
        return Ok(());
    };
    let left_in_place = |e: f64| release.fragments.eval(e) + release.betas.eval(e);
    for (temperature, tape) in temperatures.iter().zip(&tapes) {
        let (Some(heating), Some(fission)) =
            (heating.xs.get_mut(temperature), fission.get(temperature))
        else {
            continue;
        };
        let estimate = file3_xs(tape, 318, &heating.x);
        for ((y, &e), njoy) in heating.y.iter_mut().zip(&heating.x).zip(estimate) {
            *y = *y - njoy + left_in_place(e) * fission.eval(e);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Am-244: small, fissile, and with a fission energy release.
    const AM244: &[u8] = include_bytes!("../../endf/fixtures/n-095_Am_244.endf.xz");

    /// After the correction, a fission adds the evaluation's EFR + EB to the
    /// heating number in place of what NJOY had put in for it, at every energy
    /// and temperature, and nothing else moves.
    #[test]
    fn a_fission_heats_by_its_fragments_and_betas() {
        let text = yamc_test_cache::unxz_text(AM244);
        let evaluation = Material::from_str(&text).unwrap();
        let tape = endf::njoy::tape_from_str(&text);
        let tapes = endf::njoy::neutron_ace(&tape, &evaluation, &[293.6, 900.0], 1).unwrap();
        let mut before: Option<IncidentNeutron> = None;
        for ace in &tapes.ace {
            for table in endf::ace::tables_from_str(&endf::njoy::tape_text(ace)).unwrap() {
                match &mut before {
                    None => before = Some(IncidentNeutron::from_ace(&table).unwrap()),
                    Some(data) => data.add_temperature_from_ace(&table).unwrap(),
                }
            }
        }
        let before = before.unwrap();
        let mut after = before.clone();
        correct_fission_heating(&mut after, &evaluation, &tapes.heatr).unwrap();

        let release = fission_energy_release(&evaluation).unwrap().unwrap();
        let njoy = endf::materials_from_str(&endf::njoy::tape_text(&tapes.heatr)).unwrap();
        assert_eq!(after.temperatures().len(), 2);
        for (temperature, njoy) in after.temperatures().iter().zip(&njoy) {
            let of = |data: &IncidentNeutron, mt: i32| data.reactions[&mt].xs[temperature].clone();
            let (old, new, fission) = (of(&before, 301), of(&after, 301), of(&before, 18));
            assert_eq!(old.x, new.x);
            let mt318 = file3_xs(njoy, 318, &new.x);
            for (i, &e) in new.x.iter().enumerate() {
                let left = release.fragments.eval(e) + release.betas.eval(e);
                let expected = left * fission.eval(e);
                let got = new.y[i] - (old.y[i] - mt318[i]);
                assert!((got - expected).abs() < 1e-9 * new.y[i].abs(), "{e} eV");
            }
            // MT 458 gives EFR = 1.805606e8 eV and EB = 5.250745e6 eV, the
            // second with a small slope in energy.
            let thermal = release.fragments.eval(0.0253) + release.betas.eval(0.0253);
            assert!(
                (thermal - (1.805606e8 + 5.250745e6)).abs() < 1.0,
                "{thermal}"
            );
            assert_ne!(old.y, new.y);
        }
        for (mt, reaction) in &before.reactions {
            if *mt != 301 {
                assert_eq!(reaction.xs.len(), after.reactions[mt].xs.len());
                for (temperature, xs) in &reaction.xs {
                    assert_eq!(xs.y, after.reactions[mt].xs[temperature].y, "MT {mt}");
                }
            }
        }
    }
}
