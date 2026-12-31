//! Running NJOY's modules on an evaluation.
//!
//! NJOY turns an evaluation into the processed forms a transport code reads:
//! pointwise cross sections at each temperature (a PENDF tape) and an ACE
//! table. Its modules run in this process, one call each, with rustjoy, a Rust
//! port of NJOY2016 that writes the same tapes byte for byte ([`ENGINE`]), so
//! there is no NJOY to install, find or check. The tapes stay in memory: each
//! call takes the ones it reads and returns the one it writes. Running needs
//! the `njoy` feature.

use std::path::Path;

use rustjoy::tape::Mode;
pub use rustjoy::tape::Tape;

use crate::error::{Error, Result};

/// The library each NLIB value names.
pub const LIBRARY: [(i64, &str); 19] = [
    (0, "ENDF/B"),
    (1, "ENDF/A"),
    (2, "JEFF"),
    (3, "EFF"),
    (4, "ENDF/B High Energy"),
    (5, "CENDL"),
    (6, "JENDL"),
    (17, "TENDL"),
    (18, "ROSFOND"),
    (21, "SG-23"),
    (31, "INDL/V"),
    (32, "INDL/A"),
    (33, "FENDL"),
    (34, "IRDF"),
    (35, "BROND"),
    (36, "INGDB-90"),
    (37, "FENDL/A"),
    (38, "IAEA/PD"),
    (41, "BROND"),
];

/// The library an NLIB value names, or `"Unknown"`.
pub fn library_name(nlib: i64) -> &'static str {
    LIBRARY
        .iter()
        .find(|&&(k, _)| k == nlib)
        .map_or("Unknown", |&(_, name)| name)
}

/// What runs NJOY's modules, as a release's provenance records it: rustjoy, a
/// Rust port of NJOY2016 that writes the same tapes as NJOY2016 2016.80 (LANL
/// commit ab27c64) byte for byte, at the commit the workspace locks. The
/// commit follows the version, as rustjoy keeps its last release's version
/// until the next one. Tests keep this in step with `Cargo.lock` and with
/// rustjoy's version constants.
pub const ENGINE: &str = "rustjoy 0.7.0+10d56585, NJOY2016 2016.80";

/// An evaluation file as the tape NJOY reads.
pub fn read_tape(path: &Path) -> Result<Tape> {
    Ok(Tape::from_file(path, Mode::Text)?)
}

/// The text of an evaluation as the tape NJOY reads.
pub fn tape_from_str(text: &str) -> Tape {
    Tape::from_bytes(Mode::Text, text.as_bytes())
}

/// The text of a tape NJOY wrote.
pub fn tape_text(tape: &Tape) -> String {
    crate::material::text_from_bytes(tape.to_bytes())
}

#[cfg(feature = "njoy")]
pub use run::{neutron_ace, thermal_ace, NeutronTapes, ThermalRun, ThermalTapes};

/// The module calls, which need the whole of rustjoy.
#[cfg(feature = "njoy")]
mod run {
    use rustjoy::api::{
        acer_fast, acer_thermal, broadr, gaspr, heatr, purr, reconr, thermr, AcerFast, AcerOpts,
        AcerOutput, AcerThermal, BroadrOpts, HeatrOpts, PurrOpts, ReconrOpts, ThermrOpts,
    };
    use rustjoy::deck::{NjoyError, Options};

    use super::{library_name, Mode, Tape};
    use crate::error::{Error, Result};
    use crate::material::Material;
    use crate::ThermalScattering;

    /// The fractional tolerance RECONR, BROADR and THERMR work to.
    const TOLERANCE: f64 = 0.001;
    /// Room temperature, for a run that names no temperature.
    const ROOM_TEMPERATURE: f64 = 293.6;
    /// HEATR's partial KERMAs and damage, on top of the total (MT 301):
    /// elastic, fission, disappearance and damage energy.
    const PARTIAL_KERMAS: [i32; 4] = [302, 318, 402, 444];
    /// PURR's probability bins and resonance ladders, and the background cross
    /// section (barns) that stands for infinite dilution.
    const PROBABILITY_BINS: i32 = 20;
    const LADDERS: i32 = 64;
    const INFINITE_DILUTION: f64 = 1e10;
    /// Equiprobable cosines per outgoing energy (THERMR), and bins for
    /// incoherent elastic scattering (ACER).
    const THERMAL_COSINES: i32 = 16;
    const THERMAL_ELASTIC_BINS: i32 = 64;
    /// The MTs THERMR writes the free-gas law, the bound law and the bound
    /// law's elastic part under. A mixed law's incoherent part takes the next.
    const FREE_GAS_MT: i32 = 221;
    const BOUND_MT: i32 = 222;
    const BOUND_ELASTIC_MT: i32 = 223;
    /// ACER's tabulated weights for outgoing energies.
    const TABULATED_WEIGHTS: i32 = 2;

    /// What processing an incident-neutron evaluation gives.
    #[derive(Debug, Clone)]
    pub struct NeutronTapes {
        /// RECONR's pointwise cross sections at 0 K. Every later tape is
        /// broadened, so this is the only one with the 0 K energy grid.
        pub pendf: Tape,
        /// HEATR's tape, one material per temperature. The fission KERMA
        /// (MT 318) is on it and not in the ACE tables.
        pub heatr: Tape,
        /// ACER's table at each temperature, in the order asked for. ACER does
        /// not record an isomeric state in the ZAID.
        pub ace: Vec<Tape>,
    }

    /// Process an incident-neutron evaluation into ACE tables: reconstruct the
    /// resonances, broaden, add heating, gas production and unresolved
    /// probability tables, and write one table per temperature (kelvin; room
    /// temperature when there are none).
    ///
    /// `evaluation` is the tape `material` was read from. `threads` is how many
    /// threads rustjoy may run work ahead on; the tapes are the same for any
    /// number.
    ///
    /// NJOY gets the evaluation with its short tables and incomplete fission
    /// partials put right (`njoy_input`), as it would lose data to them.
    ///
    /// An error in a module, where NJOY2016 stops with status 77 (or 2 for a
    /// Fortran run-time error), is [`Error::Njoy`] with its message and the
    /// module's terminal output up to it. A panic inside rustjoy is a bug there
    /// and goes on to the caller.
    pub fn neutron_ace(
        evaluation: &Tape,
        material: &Material,
        temperatures: &[f64],
        threads: usize,
    ) -> Result<NeutronTapes> {
        let options = options(threads);
        let evaluation = &*crate::njoy_input::completed(evaluation, material);
        let mat = material.mat;
        let title = title(material)?;
        let room = [ROOM_TEMPERATURE];
        let temperatures = if temperatures.is_empty() {
            &room
        } else {
            temperatures
        };

        let pendf = pointwise(evaluation, material, &options)?;
        let broadened = broadr(
            evaluation,
            &pendf,
            &BroadrOpts::new(mat, temperatures, TOLERANCE),
            &options,
        )
        .map_err(stopped)?
        .tape;
        // One run, with the photons carrying their energy away: the KERMA a
        // coupled run needs. The KERMA with the photons deposited locally is
        // built from it and the photon data when a nuclide is loaded, which
        // integrates each photon spectrum exactly where a local-photon run's
        // tape does not.
        let heatr = heatr(
            evaluation,
            &broadened,
            &HeatrOpts::new(mat, &PARTIAL_KERMAS),
            &options,
        )
        .map_err(stopped)?
        .tape;
        drop(broadened);
        let gases = gaspr(evaluation, &heatr, &options).map_err(stopped)?.tape;
        let tables = purr(
            evaluation,
            &gases,
            &PurrOpts::new(
                mat,
                temperatures,
                &[INFINITE_DILUTION],
                PROBABILITY_BINS,
                LADDERS,
            ),
            &options,
        )
        .map_err(stopped)?
        .tape;
        drop(gases);

        let ace = temperatures
            .iter()
            .enumerate()
            .map(|(i, &temperature)| {
                let table = AcerFast {
                    mat,
                    temp: Some(temperature),
                    // Law 61, detailed photons, and elastic and capture
                    // smoothed at low energy: ACER's own defaults, spelled out.
                    newfor: Some(1),
                    iopp: Some(1),
                    ismooth: Some(1),
                    ..Default::default()
                };
                let comment = format!("{title} at {temperature:?}");
                acer_fast(
                    evaluation,
                    &tables,
                    None,
                    &table,
                    &acer_options(i, comment),
                    &options,
                )
                .map(|out: AcerOutput| out.ace)
                .map_err(stopped)
            })
            .collect::<Result<_>>()?;
        Ok(NeutronTapes { pendf, heatr, ace })
    }

    /// A thermal scattering law to process, and the table to make of it.
    #[derive(Debug, Clone, Copy)]
    pub struct ThermalRun<'a> {
        /// The incident-neutron evaluation of the principal atom, which THERMR
        /// adds the thermal data to, and its tape.
        pub neutron: &'a Material,
        pub neutron_tape: &'a Tape,
        /// The thermal scattering law, its evaluation and its tape.
        pub law: &'a ThermalScattering,
        pub thermal: &'a Material,
        pub thermal_tape: &'a Tape,
        /// Temperatures in kelvin, from those the law has.
        pub temperatures: &'a [f64],
        /// The name ACER writes, one to six characters.
        pub table_name: &'a str,
        /// The ZA values of the nuclides the table applies to, one to sixteen.
        pub zaids: &'a [i64],
        /// The number of atom types in a mixed moderator.
        pub nmix: u32,
        /// Threads rustjoy may use. The tapes do not depend on it.
        pub threads: usize,
    }

    /// What processing a thermal scattering law gives.
    #[derive(Debug, Clone)]
    pub struct ThermalTapes {
        /// The tape the bound THERMR writes, which holds the elastic part on
        /// THERMR's own grids (see [`super::read_thermr_incoherent`]).
        pub pendf: Tape,
        /// ACER's thermal table at each temperature, in the order asked for.
        pub ace: Vec<Tape>,
    }

    /// Process a thermal scattering law into ACE tables, one per temperature.
    ///
    /// THERMR runs twice: for the free-gas cross section of the principal atom
    /// (MT 221), then for the bound law (MT 222, with elastic from MT 223 when
    /// the evaluation has MF=7 MT=2). Errors are those of [`neutron_ace`].
    pub fn thermal_ace(run: &ThermalRun) -> Result<ThermalTapes> {
        let title = title(run.thermal)?;
        if run.thermal.mf1_mt451().is_none_or(|m| m.nsub != 12) {
            return Err(Error::Unsupported {
                what: "a thermal scattering law whose NSUB is not 12",
            });
        }
        if run.table_name.is_empty() || run.table_name.len() > 6 {
            return Err(Error::Unsupported {
                what: "a thermal table name that is empty or longer than six characters",
            });
        }
        if run.zaids.is_empty() || run.zaids.len() > 16 {
            return Err(Error::Unsupported {
                what: "a thermal table with no ZA values, or more than the sixteen ACER takes",
            });
        }
        let options = options(run.threads);
        let mat = run.neutron.mat;
        // ACER's elastic type is LTHR - 1: coherent, incoherent or mixed.
        let (has_elastic, elastic_mt, elastic_type) = match &run.law.elastic {
            Some(elastic) => (1, BOUND_ELASTIC_MT, elastic.lthr() as i32 - 1),
            None => (0, 0, 0),
        };

        let pendf = pointwise(run.neutron_tape, run.neutron, &options)?;
        let broadened = broadr(
            run.neutron_tape,
            &pendf,
            &BroadrOpts::new(mat, run.temperatures, TOLERANCE),
            &options,
        )
        .map_err(stopped)?
        .tape;
        drop(pendf);
        let free_gas = ThermrOpts {
            mat,
            nbin: THERMAL_COSINES,
            temperatures: run.temperatures.to_vec(),
            iinc: 1,
            iform: Some(0),
            natom: Some(1),
            mtref: FREE_GAS_MT,
            iprint: 1,
            tol: TOLERANCE,
            emax: run.law.energy_max,
            ..Default::default()
        };
        let bound = ThermrOpts {
            mat_thermal: run.thermal.mat,
            iinc: 2,
            icoh: has_elastic,
            natom: Some(run.law.principal_count.round() as i32),
            mtref: BOUND_MT,
            ..free_gas.clone()
        };
        let free = thermr(None, &broadened, &free_gas, &options)
            .map_err(stopped)?
            .tape;
        drop(broadened);
        let pendf = thermr(Some(run.thermal_tape), &free, &bound, &options)
            .map_err(stopped)?
            .tape;
        drop(free);

        let mut table = AcerThermal {
            mat,
            temp: None,
            tname: Some(run.table_name.to_string()),
            iza: run.zaids.iter().map(|&za| za as i32).collect(),
            mti: BOUND_MT,
            nbint: THERMAL_ELASTIC_BINS,
            mte: elastic_mt,
            ielas: elastic_type,
            nmix: Some(run.nmix as i32),
            emax: Some(run.law.energy_max),
            iwt: Some(TABULATED_WEIGHTS),
        };
        let mut ace = Vec::with_capacity(run.temperatures.len());
        for (i, &temperature) in run.temperatures.iter().enumerate() {
            table.temp = Some(temperature);
            let comment = format!("{title} processed by NJOY");
            let out = acer_thermal(&pendf, &table, &acer_options(i, comment), &options)
                .map_err(stopped)?;
            ace.push(out.ace);
        }
        Ok(ThermalTapes { pendf, ace })
    }

    fn options(threads: usize) -> Options {
        Options {
            threads: threads.max(1),
        }
    }

    /// The options of the `i`th ACER run: a table with the suffix `.01`,
    /// `.02` and so on, and a short listing.
    fn acer_options(i: usize, comment: String) -> AcerOpts {
        AcerOpts {
            iprint: Some(0),
            suff: Some((i + 1) as f64 / 100.0),
            hk: comment,
            ..Default::default()
        }
    }

    /// The library and target an evaluation names, which labels its tapes:
    /// `ENDF/B-8.1: 95-Am-244`.
    fn title(material: &Material) -> Result<String> {
        let metadata = material.mf1_mt451().ok_or(Error::Unsupported {
            what: "an evaluation with no MF=1 MT=451 to process",
        })?;
        Ok(format!(
            "{}-{}.{}: {}",
            library_name(metadata.nlib),
            metadata.nver,
            metadata.lrel,
            metadata.zsymam.as_deref().unwrap_or_default().trim()
        ))
    }

    /// RECONR: the pointwise cross sections at 0 K.
    fn pointwise(evaluation: &Tape, material: &Material, options: &Options) -> Result<Tape> {
        let title = title(material)?;
        let reconstruction = ReconrOpts {
            label: format!("{title}, pointwise"),
            cards: vec![title, "Processed by NJOY".to_string()],
            // The tapes after this one take its mode, and text is what the
            // readers here take. A binary tape would also carry more digits
            // between the modules, and so change the tables.
            output: Mode::Text,
            ..ReconrOpts::new(material.mat, TOLERANCE)
        };
        Ok(reconr(evaluation, &reconstruction, options)
            .map_err(stopped)?
            .tape)
    }

    fn stopped(e: NjoyError) -> Error {
        Error::Njoy {
            what: format!(
                "{} (status {})\n{}",
                e.message.trim(),
                e.exit_code,
                String::from_utf8_lossy(&e.terminal)
            ),
        }
    }
}

/// The grids of the incoherent elastic cross section on a PENDF tape from
/// the bound THERMR, at one temperature.
///
/// THERMR (thermr.f90 `iel`) evaluates the cross section at the incident
/// energies of its own fixed grid (`calcem`'s, which it lists in MF=6),
/// puts it on the tape's energy grid (MF=3) by three-point Lagrange
/// interpolation in those values, and ACER reads it from MF=3 by linear
/// interpolation at each MF=6 energy up to `emax`. So these two grids are
/// what it takes to say what NJOY writes for a given closed form.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermrIncoherentGrid {
    /// The temperature in Kelvin (MF=6's TAB2).
    pub temperature: f64,
    /// THERMR's incident energies in eV (MF=6), which run one past `emax`.
    pub calcem_energy: Vec<f64>,
    /// The energies of MF=3 in eV.
    pub pendf_energy: Vec<f64>,
}

/// The MT the bound THERMR writes the incoherent elastic part under, when
/// the law has one: 223 when it is the only elastic part, 224 beside a
/// coherent part in 223 (the MTs [`thermal_ace`] has THERMR write).
pub fn thermr_incoherent_mt(law: &crate::ThermalScattering) -> Option<i32> {
    match law.elastic.as_ref()? {
        crate::ThermalElastic::Coherent(_) => None,
        crate::ThermalElastic::Incoherent(_) => Some(223),
        crate::ThermalElastic::Mixed { .. } => Some(224),
    }
}

/// Read the incoherent elastic grids, one per temperature in the order of
/// the tape, from a PENDF tape the bound THERMR wrote (MF=3 and MF=6 under
/// `mt`). Reads the tape record by record: it can be hundreds of MB.
pub fn read_thermr_incoherent(pendf: &Tape, mt: i32) -> Result<Vec<ThermrIncoherentGrid>> {
    let bad = |what: String| Error::InvalidArgument {
        what: format!("THERMR's tape: {what}"),
    };
    // The lines of each MF=3 and MF=6 section under `mt`, in tape order.
    let mut sections: Vec<(i32, Vec<String>)> = Vec::new();
    let mut open = false;
    for record in pendf.records.iter() {
        let line = std::str::from_utf8(record).map_err(|e| bad(e.to_string()))?;
        let control =
            |a: usize, b: usize| line.get(a..b).and_then(|s| s.trim().parse::<i32>().ok());
        let (mf, this_mt) = (control(70, 72), control(72, 75));
        if this_mt == Some(mt) && matches!(mf, Some(3) | Some(6)) {
            if !open {
                sections.push((mf.unwrap_or(0), Vec::new()));
                open = true;
            }
            if let Some((_, lines)) = sections.last_mut() {
                lines.push(line.to_string());
            }
        } else {
            open = false;
        }
    }
    let fields = |line: &str| -> [f64; 6] {
        std::array::from_fn(|i| {
            crate::records::float_endf(line.get(11 * i..11 * (i + 1)).unwrap_or(""))
        })
    };
    let int = |x: f64| x.round() as usize;
    let mut pendf = Vec::new();
    let mut calcem = Vec::new();
    for (mf, lines) in &sections {
        let field = |i: usize| -> Result<[f64; 6]> {
            lines
                .get(i)
                .map(|l| fields(l))
                .ok_or_else(|| bad(format!("MF={mf} MT={mt} is cut short")))
        };
        if *mf == 3 {
            // HEAD, then TAB1: NR interpolation pairs and NP (E, sigma) pairs.
            let tab1 = field(1)?;
            let (nr, np) = (int(tab1[4]), int(tab1[5]));
            let first = 2 + (2 * nr).div_ceil(6);
            let interpolation = field(2)?;
            if nr != 1 || int(interpolation[1]) != 2 {
                return Err(bad(format!("MF=3 MT={mt} is not linear-linear throughout")));
            }
            let mut values = Vec::with_capacity(2 * np);
            for i in first..first + (2 * np).div_ceil(6) {
                values.extend(field(i)?);
            }
            values.truncate(2 * np);
            pendf.push(values.iter().step_by(2).copied().collect::<Vec<_>>());
        } else {
            // HEAD, a TAB1 of two points, then a TAB2 (temperature, NE) and
            // NE LIST records whose C2 is the incident energy.
            let tab1 = field(1)?;
            let mut i = 2 + (2 * int(tab1[4])).div_ceil(6) + (2 * int(tab1[5])).div_ceil(6);
            let tab2 = field(i)?;
            let (temperature, nr, ne) = (tab2[0], int(tab2[4]), int(tab2[5]));
            i += 1 + (2 * nr).div_ceil(6);
            let mut energy = Vec::with_capacity(ne);
            for _ in 0..ne {
                let list = field(i)?;
                energy.push(list[1]);
                i += 1 + int(list[4]).div_ceil(6);
            }
            calcem.push((temperature, energy));
        }
    }
    if pendf.len() != calcem.len() {
        return Err(bad(format!(
            "{} MF=3 and {} MF=6 sections under MT={mt}",
            pendf.len(),
            calcem.len()
        )));
    }
    Ok(calcem
        .into_iter()
        .zip(pendf)
        .map(
            |((temperature, calcem_energy), pendf_energy)| ThermrIncoherentGrid {
                temperature,
                calcem_energy,
                pendf_energy,
            },
        )
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One line of an ENDF tape: six fields and the control columns.
    fn endf_line(fields: [f64; 6], ints: &[usize], mf: i32, mt: i32) -> String {
        let mut text = String::new();
        for (i, f) in fields.iter().enumerate() {
            if ints.contains(&i) {
                text.push_str(&format!("{:>11}", *f as i64));
            } else {
                text.push_str(&format!("{f:>11.5E}"));
            }
        }
        format!("{text}{:>4}{mf:>2}{mt:>3}{:>5}\n", 125, 1)
    }

    #[test]
    fn thermr_incoherent_grids_are_read_per_temperature() {
        let mut tape = String::new();
        for (temperature, shift) in [(20.0, 0.0), (77.0, 0.25)] {
            tape.push_str(&endf_line(
                [1001.0, 0.99, 0., 0., 0., 0.],
                &[2, 3, 4, 5],
                1,
                451,
            ));
            // Another MT of MF=3 first, which is not read.
            tape.push_str(&endf_line(
                [1001.0, 0.99, 0., 0., 0., 0.],
                &[2, 3, 4, 5],
                3,
                223,
            ));
            tape.push_str(&endf_line([0., 0., 0., 0., 1., 1.], &[2, 3, 4, 5], 3, 223));
            tape.push_str(&endf_line(
                [1., 2., 0., 0., 0., 0.],
                &[0, 1, 2, 3, 4, 5],
                3,
                223,
            ));
            tape.push_str(&endf_line([9.0, 9.0, 0., 0., 0., 0.], &[], 3, 223));
            // MF=3 MT=224: four points, one interpolation region.
            tape.push_str(&endf_line(
                [1001.0, 0.99, 0., 0., 0., 0.],
                &[2, 3, 4, 5],
                3,
                224,
            ));
            tape.push_str(&endf_line([0., 0., 0., 0., 1., 4.], &[2, 3, 4, 5], 3, 224));
            tape.push_str(&endf_line(
                [4., 2., 0., 0., 0., 0.],
                &[0, 1, 2, 3, 4, 5],
                3,
                224,
            ));
            tape.push_str(&endf_line(
                [1e-5, 5.0, 1.0 + shift, 4.0, 1.5, 3.0],
                &[],
                3,
                224,
            ));
            tape.push_str(&endf_line([2.0, 2.0, 0., 0., 0., 0.], &[], 3, 224));
            tape.push_str(&endf_line([0.; 6], &[0, 1, 2, 3, 4, 5], 3, 0));
            // MF=6 MT=224: HEAD, a TAB1 of two points, a TAB2 and one LIST
            // per incident energy (C2), each with two cosines here.
            tape.push_str(&endf_line(
                [1001.0, 0.99, 0., 6., 0., 0.],
                &[2, 3, 4, 5],
                6,
                224,
            ));
            tape.push_str(&endf_line([1., 1., -2., 1., 1., 2.], &[2, 3, 4, 5], 6, 224));
            tape.push_str(&endf_line(
                [2., 2., 0., 0., 0., 0.],
                &[0, 1, 2, 3, 4, 5],
                6,
                224,
            ));
            tape.push_str(&endf_line([1e-5, 1., 5.0, 1., 0., 0.], &[], 6, 224));
            tape.push_str(&endf_line(
                [temperature, 0., 3., 0., 1., 3.],
                &[2, 3, 4, 5],
                6,
                224,
            ));
            tape.push_str(&endf_line(
                [3., 2., 0., 0., 0., 0.],
                &[0, 1, 2, 3, 4, 5],
                6,
                224,
            ));
            for e in [1e-5, 1.0, 7.0] {
                tape.push_str(&endf_line([0., e, 0., 0., 4., 4.], &[2, 3, 4, 5], 6, 224));
                tape.push_str(&endf_line([e, 1., -0.5, 0.5, 0., 0.], &[], 6, 224));
            }
            tape.push_str(&endf_line([0.; 6], &[0, 1, 2, 3, 4, 5], 6, 0));
        }
        let tape = tape_from_str(&tape);
        let grids = read_thermr_incoherent(&tape, 224).unwrap();
        assert_eq!(grids.len(), 2);
        assert_eq!(grids[0].temperature, 20.0);
        assert_eq!(grids[1].temperature, 77.0);
        assert_eq!(grids[0].calcem_energy, [1e-5, 1.0, 7.0]);
        assert_eq!(grids[0].pendf_energy, [1e-5, 1.0, 1.5, 2.0]);
        assert_eq!(grids[1].pendf_energy, [1e-5, 1.25, 1.5, 2.0]);
        // Nothing under an MT that is not on the tape.
        assert!(read_thermr_incoherent(&tape, 225).unwrap().is_empty());
    }

    #[test]
    fn names_the_libraries_nlib_numbers() {
        assert_eq!(library_name(0), "ENDF/B");
        assert_eq!(library_name(2), "JEFF");
        assert_eq!(library_name(17), "TENDL");
        assert_eq!(library_name(99), "Unknown");
    }

    #[cfg(feature = "njoy")]
    #[test]
    fn the_engine_has_rustjoys_versions() {
        let (engine, njoy) = ENGINE.split_once(", ").unwrap();
        let (version, _commit) = engine.split_once('+').unwrap();
        assert_eq!(version, format!("rustjoy {}", rustjoy::VERSION));
        assert_eq!(njoy, format!("NJOY2016 {}", rustjoy::NJOY_VERSION));
    }

    #[test]
    fn the_engine_names_the_rustjoy_the_workspace_locks() {
        let lock =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"))
                .expect("the workspace's Cargo.lock");
        let block = lock
            .split("[[package]]")
            // Line by line, as a Windows checkout ends the file's lines in CRLF.
            .find(|b| b.lines().any(|l| l == "name = \"rustjoy\""))
            .expect("rustjoy is locked");
        let field = |name: &str| {
            block
                .lines()
                .find_map(|l| l.strip_prefix(&format!("{name} = \"")))
                .map(|v| v.trim_end_matches('"').to_string())
                .unwrap()
        };
        // The version alone does not name a git source, so the commit has to.
        let source = field("source");
        let (repository, commit) = source.split_once('#').expect("a git source");
        assert!(
            repository.starts_with("git+https://github.com/nuclidahq/rustjoy?rev="),
            "{source}"
        );
        let expected = format!("rustjoy {}+{}, ", field("version"), &commit[..8]);
        assert!(
            ENGINE.starts_with(&expected),
            "ENGINE says {ENGINE:?}, but Cargo.lock has {expected}"
        );
    }
}

#[cfg(all(test, feature = "njoy"))]
mod run_tests {
    use super::*;
    use crate::material::{materials_from_str, Material};
    use crate::{tables_from_str, Table, ThermalScattering};

    const AM244: &[u8] = include_bytes!("../fixtures/n-095_Am_244.endf.xz");
    /// Solid methane: incoherent elastic, and four H as the principal atoms.
    const CH4: &[u8] = include_bytes!("../fixtures/tsl-s-CH4.endf.xz");
    /// Coherent elastic and one principal atom.
    const SIO2: &[u8] = include_bytes!("../fixtures/tsl-SiO2-beta.endf.xz");

    fn evaluation(fixture: &[u8]) -> (Material, Tape) {
        let text = crate::testdata::text(fixture);
        (Material::from_str(&text).unwrap(), tape_from_str(&text))
    }

    fn table(ace: &Tape) -> Table {
        let mut tables = tables_from_str(&tape_text(ace), None).unwrap();
        assert_eq!(tables.len(), 1, "one table to a tape");
        tables.remove(0)
    }

    /// A table's temperature in kelvin.
    fn kelvin(table: &Table) -> f64 {
        table.kt * crate::EV_PER_MEV / crate::K_BOLTZMANN
    }

    /// The MF=3 reactions of each material on a tape.
    fn reactions(tape: &Tape, mts: &[i32]) -> Vec<Vec<i32>> {
        materials_from_str(&tape_text(tape))
            .unwrap()
            .iter()
            .map(|m| {
                mts.iter()
                    .copied()
                    .filter(|&mt| m.mf3(mt).is_some())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_neutron_evaluation_gives_a_table_per_temperature() {
        let (material, tape) = evaluation(AM244);
        let out = neutron_ace(&tape, &material, &[293.6, 900.0], 1).unwrap();

        // RECONR's tape is the evaluation at 0 K, once, and is text.
        let mts = [1, 2, 18, 102, 301, 302, 318, 402, 444];
        assert_eq!(reactions(&out.pendf, &mts), [[1, 2, 18, 102]]);
        assert!(tape_text(&out.pendf)
            .lines()
            .next()
            .unwrap()
            .starts_with("ENDF/B-8.0: 95-Am-244, pointwise"));
        // HEATR's has each temperature, with the KERMAs and the damage.
        assert_eq!(reactions(&out.heatr, &mts), [mts, mts]);

        assert_eq!(out.ace.len(), 2);
        for (ace, (name, temperature)) in out
            .ace
            .iter()
            .zip([("95244.01c", 293.6), ("95244.02c", 900.0)])
        {
            let table = table(ace);
            assert_eq!(table.name, name);
            assert!((kelvin(&table) - temperature).abs() < 0.01);
            let nuclide =
                crate::IncidentNeutron::from_ace(&table, crate::MetastableScheme::Nndc).unwrap();
            assert!(nuclide.reactions.contains_key(&301));
            assert!(nuclide.reactions.contains_key(&444));
        }
    }

    #[test]
    fn no_temperature_means_room_temperature() {
        let (material, tape) = evaluation(AM244);
        let out = neutron_ace(&tape, &material, &[], 1).unwrap();
        assert_eq!(out.ace.len(), 1);
        assert!((kelvin(&table(&out.ace[0])) - 293.6).abs() < 0.01);
    }

    #[test]
    fn an_error_in_a_module_says_what_njoy_said() {
        // The material is not on the tape, which RECONR finds out.
        let (material, _) = evaluation(AM244);
        let (_, other) = evaluation(CH4);
        let err = neutron_ace(&other, &material, &[293.6], 1).unwrap_err();
        assert!(matches!(err, Error::Njoy { .. }), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains("reconr") && message.contains("status 77"),
            "{message}"
        );
    }

    /// Run a law on Am-244's cross sections: what THERMR and ACER are asked
    /// for depends on the law alone, and that evaluation is small.
    fn thermal(
        fixture: &[u8],
        temperatures: &[f64],
        table_name: &str,
        zaids: &[i64],
    ) -> Result<ThermalTapes> {
        let (neutron, neutron_tape) = evaluation(AM244);
        let (thermal, thermal_tape) = evaluation(fixture);
        let law = ThermalScattering::from_endf(&thermal).unwrap();
        thermal_ace(&ThermalRun {
            neutron: &neutron,
            neutron_tape: &neutron_tape,
            law: &law,
            thermal: &thermal,
            thermal_tape: &thermal_tape,
            temperatures,
            table_name,
            zaids,
            nmix: 1,
            threads: 1,
        })
    }

    #[test]
    fn a_thermal_law_gives_a_table_per_temperature() {
        let (material, _) = evaluation(SIO2);
        let law = ThermalScattering::from_endf(&material).unwrap();
        let temperatures = &law.temperatures[..2];
        let out = thermal(SIO2, temperatures, "sio2-b", &[8016, 14028]).unwrap();
        // The free gas, the bound law and its coherent elastic part, at each
        // temperature.
        assert_eq!(
            reactions(&out.pendf, &[221, 222, 223, 224]),
            [[221, 222, 223], [221, 222, 223]]
        );
        assert_eq!(out.ace.len(), 2);
        for (i, ace) in out.ace.iter().enumerate() {
            let table = table(ace);
            assert_eq!(table.name, format!("sio2-b.0{}t", i + 1));
            assert!((kelvin(&table) - temperatures[i]).abs() < 0.01);
            let read = crate::ThermalAce::from_ace(&table).unwrap();
            assert_eq!(read.zaids, [8016, 14028]);
            let top = read.inelastic_energy.last().unwrap();
            assert!(*top <= law.energy_max * 1.0001, "{top}");
        }
    }

    #[test]
    fn an_incoherent_elastic_part_goes_to_the_table() {
        let out = thermal(CH4, &[22.0], "sch4", &[1001]).unwrap();
        assert_eq!(
            reactions(&out.pendf, &[221, 222, 223, 224]),
            [[221, 222, 223]]
        );
        let grids = read_thermr_incoherent(&out.pendf, 223).unwrap();
        assert_eq!(grids.len(), 1);
        assert_eq!(grids[0].temperature, 22.0);
        assert_eq!(table(&out.ace[0]).name, "sch4.01t");
    }

    #[test]
    fn a_thermal_run_refuses_a_bad_table_name_or_no_zaids() {
        assert!(thermal(CH4, &[22.0], "", &[1001]).is_err());
        assert!(thermal(CH4, &[22.0], "toolongname", &[1001]).is_err());
        assert!(thermal(CH4, &[22.0], "sch4", &[]).is_err());
        assert!(thermal(CH4, &[22.0], "sch4", &[1001; 17]).is_err());
    }
}
