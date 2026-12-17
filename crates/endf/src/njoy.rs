//! Driving NJOY: writing its input deck and running it.
//!
//! NJOY turns an evaluation into the processed forms a transport code reads:
//! a pointwise ENDF file, or an ACE table at a given temperature. It takes its
//! instructions as an input deck and refers to files by unit number, so the
//! work here is composing the deck and staging the tapes. The deck runs in
//! this process with rustjoy, a Rust port of NJOY2016 that writes the same
//! tapes byte for byte ([`ENGINE`]), so there is no NJOY to install, find or
//! check. Running needs the `njoy` feature; composing a deck does not.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::material::Material;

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

/// Where each NJOY module's output tape should go.
///
/// `None` means the module is not run at all; `Some(None)` runs it and writes
/// its tape under `output_dir` with the module's own name; `Some(Some(path))`
/// runs it and writes the tape there.
pub type ModuleOutput = Option<Option<PathBuf>>;

/// What to ask NJOY for.
#[derive(Debug, Clone)]
pub struct AceOptions {
    /// Temperatures in kelvin. Empty means room temperature alone.
    pub temperatures: Vec<f64>,
    /// Fractional tolerance for reconstruction and broadening.
    pub error: f64,
    pub pendf: ModuleOutput,
    pub broadr: ModuleOutput,
    pub heatr: ModuleOutput,
    pub gaspr: ModuleOutput,
    pub purr: ModuleOutput,
    pub acer: ModuleOutput,
    /// Where the ACE file goes. Defaults to `output_dir/ace`.
    pub ace: Option<PathBuf>,
    /// Where the xsdir goes. Defaults to sitting beside the ACE file.
    pub xsdir: Option<PathBuf>,
    /// Where the tapes go by default.
    pub output_dir: PathBuf,
    /// Whether ACER thins and smooths the elastic and capture cross sections
    /// at low energy.
    pub smoothing: bool,
    /// Threads rustjoy may use (see [`run`]). The tapes do not depend on it.
    pub threads: usize,
    /// Where to keep a copy of the input deck, for a person to read.
    pub input_filename: Option<PathBuf>,
}

impl Default for AceOptions {
    /// Every module on, room temperature, output in the current directory:
    /// the same defaults the Python package has.
    fn default() -> Self {
        AceOptions {
            temperatures: Vec::new(),
            error: 0.001,
            pendf: None,
            broadr: Some(None),
            heatr: Some(None),
            gaspr: Some(None),
            purr: Some(None),
            acer: Some(None),
            ace: None,
            xsdir: None,
            output_dir: PathBuf::from("."),
            smoothing: true,
            threads: all_cpus(),
            input_filename: None,
        }
    }
}

impl AceOptions {
    /// The options for a pointwise ENDF file: every module but `reconr` off.
    pub fn pendf_only(pendf: impl Into<PathBuf>) -> AceOptions {
        AceOptions {
            pendf: Some(Some(pendf.into())),
            broadr: None,
            heatr: None,
            gaspr: None,
            purr: None,
            acer: None,
            ..Default::default()
        }
    }
}

/// The input deck, and where its tapes come from and go.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Deck {
    /// The commands, as NJOY reads them on standard input.
    pub commands: String,
    /// Input files, by the unit number NJOY calls them.
    pub tapein: BTreeMap<i32, PathBuf>,
    /// Output files, likewise.
    pub tapeout: BTreeMap<i32, PathBuf>,
    /// The temperatures ACER was asked for, in the order it writes them.
    pub temperatures: Vec<f64>,
    /// Whether the target is metastable, which ACER does not record in the
    /// ZAID it writes.
    pub isomeric_state: i64,
}

/// Compose the NJOY input deck for an evaluation.
///
/// Separated from running it so the deck can be inspected, written out or
/// tested without running it.
pub fn ace_deck(filename: &Path, material: &Material, options: &AceOptions) -> Result<Deck> {
    let metadata = material.mf1_mt451().ok_or(Error::Unsupported {
        what: "an evaluation with no MF=1 MT=451 to process",
    })?;
    let mat = material.mat;
    // ZSYMAM stays as the file wrote it, padding and all, and NJOY takes it
    // that way.
    let zsymam = metadata.zsymam.clone().unwrap_or_default();
    let library = format!(
        "{}-{}.{}",
        library_name(metadata.nlib),
        metadata.nver,
        metadata.lrel
    );

    let temperatures = if options.temperatures.is_empty() {
        vec![293.6]
    } else {
        options.temperatures.clone()
    };
    let temps = temperatures
        .iter()
        .map(|t| crate::data::python_float_str(*t))
        .collect::<Vec<_>>()
        .join(" ");
    let error = options.error;

    let out = &options.output_dir;
    // `Some(None)` means the module runs and names its own tape.
    let named = |module: &ModuleOutput, default: &str| -> Option<PathBuf> {
        module
            .as_ref()
            .map(|path| path.clone().unwrap_or_else(|| out.join(default)))
    };

    // NJOY refers to files by unit number, and each module reads the tape the
    // one before it wrote, so the numbers thread through in sequence.
    let (nendf, npendf) = (20, 21);
    let mut deck = Deck {
        tapein: BTreeMap::from([(nendf, filename.to_path_buf())]),
        temperatures: temperatures.clone(),
        isomeric_state: metadata.liso,
        ..Default::default()
    };

    if let Some(path) = named(&options.pendf, "pendf") {
        deck.tapeout.insert(npendf, path);
    }

    deck.commands.push_str(&format!(
        "
reconr / %%%%%%%%%%%%%%%%%%% Reconstruct XS for neutrons %%%%%%%%%%%%%%%%%%%%%%%
{nendf} {npendf}
'{library} PENDF for {zsymam}'/
{mat} 2/
{error}/ err
'{library}: {zsymam}'/
'Processed by NJOY'/
0/
"
    ));
    let mut nlast = npendf;

    if let Some(path) = named(&options.broadr, "broadr") {
        let nbroadr = nlast + 1;
        deck.tapeout.insert(nbroadr, path);
        let num_temp = temperatures.len();
        deck.commands.push_str(&format!(
            "
broadr / %%%%%%%%%%%%%%%%%%%%%%% Doppler broaden XS %%%%%%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {npendf} {nbroadr}
{mat} {num_temp} 0 0 0. /
{error}/ errthn
{temps}
0/
"
        ));
        nlast = nbroadr;
    }

    if let Some(path) = named(&options.heatr, "heatr") {
        // One run, with the photons carrying their energy away: the KERMA a
        // coupled run needs. The KERMA with the photons deposited locally is
        // built from it and the photon data when a nuclide is loaded, which
        // integrates each photon spectrum exactly where a local-photon run's
        // tape does not.
        let nheatr_in = nlast;
        let nheatr = nheatr_in + 1;
        deck.tapeout.insert(nheatr, path);
        deck.commands.push_str(&format!(
            "
heatr / %%%%%%%%%%%%%%%%%%%%%%%%% Add heating kerma %%%%%%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {nheatr_in} {nheatr} /
{mat} 4 0 0 0 /
302 318 402 444 /
"
        ));
        nlast = nheatr;
    }

    if let Some(path) = named(&options.gaspr, "gaspr") {
        let ngaspr_in = nlast;
        let ngaspr = ngaspr_in + 1;
        deck.tapeout.insert(ngaspr, path);
        deck.commands.push_str(&format!(
            "
gaspr / %%%%%%%%%%%%%%%%%%%%%%%%% Add gas production %%%%%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {ngaspr_in} {ngaspr} /
"
        ));
        nlast = ngaspr;
    }

    if let Some(path) = named(&options.purr, "purr") {
        let npurr_in = nlast;
        let npurr = npurr_in + 1;
        deck.tapeout.insert(npurr, path);
        let num_temp = temperatures.len();
        deck.commands.push_str(&format!(
            "
purr / %%%%%%%%%%%%%%%%%%%%%%%% Add probability tables %%%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {npurr_in} {npurr} /
{mat} {num_temp} 1 20 64 /
{temps}
1.e10
0/
"
        ));
        nlast = npurr;
    }

    if options.acer.is_some() {
        let nacer_in = nlast;
        let ismooth = i32::from(options.smoothing);
        for (i, &temperature) in temperatures.iter().enumerate() {
            // One ACER run per temperature, each writing its own ACE and
            // xsdir tape.
            let nace = nacer_in + 1 + 2 * i as i32;
            let ndir = nace + 1;
            let ext = format!("{:02}", i + 1);
            let t = crate::data::python_float_str(temperature);
            deck.commands.push_str(&format!(
                "
acer / %%%%%%%%%%%%%%%%%%%%%%%% Write out in ACE format %%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {nacer_in} 0 {nace} {ndir}
1 0 1 .{ext} /
'{library}: {zsymam} at {t}'/
{mat} {t}
1 1 {ismooth}/
/
"
            ));
            deck.tapeout
                .insert(nace, out.join(format!("ace_{temperature:.1}")));
            deck.tapeout
                .insert(ndir, out.join(format!("xsdir_{temperature:.1}")));
        }
    }

    deck.commands.push_str("stop\n");
    Ok(deck)
}

/// What runs the decks, as a release's provenance records it: rustjoy, a
/// Rust port of NJOY2016 that writes the same tapes as NJOY2016 2016.80 (LANL
/// commit ab27c64) byte for byte, at the commit the workspace locks. Tests
/// keep this in step with `Cargo.lock` and with rustjoy's version constants.
pub const ENGINE: &str = "rustjoy 0.5.0 (5fc0b11), NJOY2016 2016.80";

/// How many threads a deck runs with unless told otherwise: one per CPU.
fn all_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Run the deck with rustjoy, in this process and in memory.
///
/// The input tapes are read from their files and the tapes in
/// [`Deck::tapeout`] are written to theirs. Nothing else touches the disk:
/// there is no NJOY executable to find, no working directory to make and no
/// scratch tape to fill a small temporary disk with. `threads` is how many
/// threads rustjoy may run work ahead on; the tapes are the same for any
/// number. Returns the terminal output, which holds each module's timing.
///
/// An error in a module, where NJOY2016 stops with status 77 (or 2 for a
/// Fortran run-time error), is [`Error::Njoy`] with its message and the
/// terminal output up to it, and no tape is written. A panic inside rustjoy
/// is a bug there and goes on to the caller.
#[cfg(feature = "njoy")]
pub fn run(deck: &Deck, threads: usize, input_filename: Option<&Path>) -> Result<String> {
    use rustjoy::deck::{DeckState, Options};
    use rustjoy::fio::{Exit, Io, Kind};
    use rustjoy::tape::{Mode, Tape, TapeStore};
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

    if let Some(path) = input_filename {
        std::fs::write(path, &deck.commands)?;
    }
    let mut store = TapeStore::new();
    for (unit, filename) in &deck.tapein {
        let bytes = std::fs::read(filename)?;
        store.insert(&format!("tape{unit}"), Tape::from_bytes(Mode::Text, &bytes));
    }
    let mut io = Io::new(deck.commands.as_bytes().to_vec(), store);
    io.term = Some(Vec::new());
    let mut state = DeckState::new(
        io,
        &Options {
            threads: threads.max(1),
        },
    );

    // The modules share one DeckState up to `stop`, as they share NJOY2016's
    // memory: some keep state from one call to the next. Reading past the end
    // of the deck, or an error in a module, unwinds with an Exit.
    let ran = catch_unwind(AssertUnwindSafe(|| -> std::result::Result<(), Exit> {
        loop {
            let card = state.ctx.io.input.read(&[Kind::Char(6)]);
            let module = card[0].as_ref().map_or_else(String::new, |v| v.chars());
            match module.trim_end() {
                "stop" => return Ok(()),
                name => state.run_module(name)?,
            }
        }
    }));
    let ran = match ran {
        Ok(ran) => ran,
        Err(panic) => match panic.downcast::<Exit>() {
            Ok(exit) => Err(*exit),
            Err(panic) => resume_unwind(panic),
        },
    };
    state.ctx.io.flush_all();
    let log =
        String::from_utf8_lossy(state.ctx.io.term.as_deref().unwrap_or_default()).into_owned();
    if let Err(exit) = ran {
        return Err(Error::Njoy {
            what: format!("{} (status {})\n{log}", exit.reason.trim(), exit.code),
        });
    }

    let written: BTreeMap<&str, &Tape> = state
        .ctx
        .io
        .tapes
        .changes()
        .filter_map(|(name, tape)| tape.map(|tape| (name, tape)))
        .collect();
    for (unit, filename) in &deck.tapeout {
        if let Some(tape) = written.get(format!("tape{unit}").as_str()) {
            if let Some(parent) = filename.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(filename, tape.to_bytes())?;
        }
    }
    Ok(log)
}

/// Generate an ACE file from an evaluation, running NJOY to do it.
///
/// The per-temperature ACE tapes are concatenated into one file and one xsdir,
/// as the Python package does.
#[cfg(feature = "njoy")]
pub fn make_ace(filename: &Path, material: &Material, options: &AceOptions) -> Result<()> {
    if !options.output_dir.is_dir() {
        return Err(Error::Unsupported {
            what: "an output directory that is not a directory",
        });
    }
    let deck = ace_deck(filename, material, options)?;
    run(&deck, options.threads, options.input_filename.as_deref())?;

    if options.acer.is_none() {
        return Ok(());
    }
    let ace = match (&options.ace, &options.acer) {
        (Some(path), _) => path.clone(),
        (None, Some(Some(path))) => path.clone(),
        _ => options.output_dir.join("ace"),
    };
    let xsdir = options.xsdir.clone().unwrap_or_else(|| {
        ace.parent()
            .unwrap_or(Path::new("."))
            .join("xsdir")
            .to_path_buf()
    });

    let mut ace_text = String::new();
    let mut xsdir_text = String::new();
    for &temperature in &deck.temperatures {
        let per_temperature = options.output_dir.join(format!("ace_{temperature:.1}"));
        let text = std::fs::read_to_string(&per_temperature)?;
        ace_text.push_str(&metastable_zaid(&text, deck.isomeric_state));
        xsdir_text.push_str(&std::fs::read_to_string(
            options.output_dir.join(format!("xsdir_{temperature:.1}")),
        )?);
    }
    std::fs::write(&ace, ace_text)?;
    std::fs::write(&xsdir, xsdir_text)?;

    for &temperature in &deck.temperatures {
        let _ = std::fs::remove_file(options.output_dir.join(format!("ace_{temperature:.1}")));
        let _ = std::fs::remove_file(options.output_dir.join(format!("xsdir_{temperature:.1}")));
    }
    Ok(())
}

/// What to ask NJOY for when processing a thermal scattering law.
///
/// The cards follow the NJOY2016 manual (LA-UR-17-20093): THERMR runs twice,
/// once for the free-gas cross section of the principal atom (MT 221) and once
/// for the bound law read from the thermal tape (MT 222, with elastic in
/// MT 223 when the evaluation has MF=7 MT=2), and ACER writes one thermal
/// table (`iopt=2`) per temperature.
#[derive(Debug, Clone)]
pub struct ThermalAceOptions {
    /// Temperatures in Kelvin. Empty means every temperature of the
    /// evaluation's MF=7 MT=4.
    pub temperatures: Vec<f64>,
    /// Fractional tolerance for reconstruction, broadening and THERMR.
    pub error: f64,
    /// Equiprobable cosines per outgoing energy (THERMR `nbin`).
    pub nbin: u32,
    /// Bins for incoherent elastic scattering (ACER `nbint`).
    pub nbint: u32,
    /// ACER's weighting option: 0 variable, 1 constant, 2 tabulated.
    pub iwt: i32,
    /// The thermal ZAID name ACER writes, six characters at most.
    pub table_name: String,
    /// The ZA values of the nuclides the table applies to (ACER card 8a).
    pub zaids: Vec<i64>,
    /// The number of atom types in a mixed moderator (ACER `nmix`).
    pub nmix: u32,
    /// Where the concatenated ACE file goes. Defaults to `output_dir/ace`.
    pub ace: Option<PathBuf>,
    /// Where the xsdir goes. Defaults to sitting beside the ACE file.
    pub xsdir: Option<PathBuf>,
    pub output_dir: PathBuf,
    /// Threads rustjoy may use (see [`run`]). The tapes do not depend on it.
    pub threads: usize,
    /// Where to keep a copy of the input deck, for a person to read.
    pub input_filename: Option<PathBuf>,
    /// Where to keep the PENDF tape the bound THERMR writes, which holds the
    /// elastic part on THERMR's own grids (see [`read_thermr_incoherent`]).
    /// Not kept by default: it runs to hundreds of MB.
    pub pendf: Option<PathBuf>,
}

impl Default for ThermalAceOptions {
    fn default() -> Self {
        ThermalAceOptions {
            temperatures: Vec::new(),
            error: 0.001,
            nbin: 16,
            nbint: 64,
            iwt: 2,
            table_name: String::new(),
            zaids: Vec::new(),
            nmix: 1,
            ace: None,
            xsdir: None,
            output_dir: PathBuf::from("."),
            threads: all_cpus(),
            input_filename: None,
            pendf: None,
        }
    }
}

/// The temperatures, in Kelvin, of a thermal scattering law's MF=7 MT=4.
pub fn thermal_temperatures(thermal: &Material) -> Result<Vec<f64>> {
    Ok(crate::ThermalScattering::from_endf(thermal)?.temperatures)
}

/// Compose the NJOY input deck for a thermal scattering law.
///
/// `neutron` is the incident-neutron evaluation of the principal atom, which
/// THERMR adds the thermal data to; `thermal` is the thermal scattering law.
pub fn thermal_ace_deck(
    neutron_file: &Path,
    neutron: &Material,
    thermal_file: &Path,
    thermal: &Material,
    options: &ThermalAceOptions,
) -> Result<Deck> {
    let n_meta = neutron.mf1_mt451().ok_or(Error::Unsupported {
        what: "a neutron evaluation with no MF=1 MT=451 to process",
    })?;
    let t_meta = thermal.mf1_mt451().ok_or(Error::Unsupported {
        what: "a thermal scattering law with no MF=1 MT=451 to process",
    })?;
    if t_meta.nsub != 12 {
        return Err(Error::Unsupported {
            what: "a thermal scattering law whose NSUB is not 12",
        });
    }
    if options.table_name.is_empty() || options.table_name.len() > 6 {
        return Err(Error::Unsupported {
            what: "a thermal table name that is empty or longer than six characters",
        });
    }
    if options.zaids.is_empty() || options.zaids.len() > 16 {
        return Err(Error::Unsupported {
            what: "a thermal table with no ZA values, or more than the sixteen ACER takes",
        });
    }
    let law = crate::ThermalScattering::from_endf(thermal)?;
    let mat = neutron.mat;
    let mat_thermal = thermal.mat;
    let zsymam = n_meta.zsymam.clone().unwrap_or_default();
    let zsymam_thermal = t_meta.zsymam.clone().unwrap_or_default();
    let zsymam_thermal = zsymam_thermal.trim();
    let library = format!(
        "{}-{}.{}",
        library_name(n_meta.nlib),
        n_meta.nver,
        n_meta.lrel
    );
    let library_thermal = format!(
        "{}-{}.{}",
        library_name(t_meta.nlib),
        t_meta.nver,
        t_meta.lrel
    );

    let temperatures = if options.temperatures.is_empty() {
        law.temperatures.clone()
    } else {
        options.temperatures.clone()
    };
    let temps = temperatures
        .iter()
        .map(|t| crate::data::python_float_str(*t))
        .collect::<Vec<_>>()
        .join(" ");
    let num_temp = temperatures.len();
    let error = options.error;
    let energy_max = crate::data::python_float_str(law.energy_max);
    let natom = law.principal_count.round() as i64;
    // Elastic, when the evaluation has it: ACER's ielas is LTHR - 1
    // (0 coherent, 1 incoherent, 2 mixed).
    let (icoh, mt_elastic, ielas) = match &law.elastic {
        Some(e) => (1, 223, e.lthr() - 1),
        None => (0, 0, 0),
    };
    let nbin = options.nbin;
    let nbint = options.nbint;
    let iwt = options.iwt;
    let nmix = options.nmix;
    let tname = &options.table_name;
    let nza = options.zaids.len();
    let zaids = options
        .zaids
        .iter()
        .map(|z| z.to_string())
        .collect::<Vec<_>>()
        .join(" ");

    let (nendf, nthermal, npendf) = (20, 21, 22);
    let nbroadr = npendf + 1;
    let nfree = nbroadr + 1;
    let nbound = nfree + 1;
    let mut deck = Deck {
        tapein: BTreeMap::from([
            (nendf, neutron_file.to_path_buf()),
            (nthermal, thermal_file.to_path_buf()),
        ]),
        temperatures: temperatures.clone(),
        isomeric_state: 0,
        ..Default::default()
    };
    deck.commands.push_str(&format!(
        "
reconr / %%%%%%%%%%%%%%%%%%% Reconstruct XS for neutrons %%%%%%%%%%%%%%%%%%%%%%%
{nendf} {npendf}
'{library} PENDF for {zsymam}'/
{mat} 2/
{error}/ err
'{library}: {zsymam}'/
'Processed by NJOY'/
0/

broadr / %%%%%%%%%%%%%%%%%%%%%%% Doppler broaden XS %%%%%%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {npendf} {nbroadr}
{mat} {num_temp} 0 0 0. /
{error}/ errthn
{temps}
0/

thermr / %%%%%%%%%%%%%%%% Add thermal scattering data (free gas) %%%%%%%%%%%%%%%
0 {nbroadr} {nfree}
0 {mat} {nbin} {num_temp} 1 0 0 1 221 1/
{temps}
{error} {energy_max}

thermr / %%%%%%%%%%%%%%%% Add thermal scattering data (bound) %%%%%%%%%%%%%%%%%%
{nthermal} {nfree} {nbound}
{mat_thermal} {mat} {nbin} {num_temp} 2 {icoh} 0 {natom} 222 1/
{temps}
{error} {energy_max}
"
    ));
    for (i, &temperature) in temperatures.iter().enumerate() {
        let nace = nbound + 1 + 2 * i as i32;
        let ndir = nace + 1;
        let ext = format!("{:02}", i + 1);
        let t = crate::data::python_float_str(temperature);
        deck.commands.push_str(&format!(
            "
acer / %%%%%%%%%%%%%%%%%%%%%%%% Write out in ACE format %%%%%%%%%%%%%%%%%%%%%%%%
{nendf} {nbound} 0 {nace} {ndir}
2 0 1 .{ext}/
'{library_thermal}: {zsymam_thermal} processed by NJOY'/
{mat} {t} '{tname}' {nza} /
{zaids} /
222 {nbint} {mt_elastic} {ielas} {nmix} {energy_max} {iwt}/
"
        ));
        deck.tapeout.insert(
            nace,
            options.output_dir.join(format!("ace_{temperature:.1}")),
        );
        deck.tapeout.insert(
            ndir,
            options.output_dir.join(format!("xsdir_{temperature:.1}")),
        );
    }
    deck.commands.push_str("stop\n");
    if let Some(pendf) = &options.pendf {
        deck.tapeout.insert(nbound, pendf.clone());
    }
    Ok(deck)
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
/// coherent part in 223 (the MTs the deck of [`thermal_ace_deck`] asks for).
pub fn thermr_incoherent_mt(law: &crate::ThermalScattering) -> Option<i32> {
    match law.elastic.as_ref()? {
        crate::ThermalElastic::Coherent(_) => None,
        crate::ThermalElastic::Incoherent(_) => Some(223),
        crate::ThermalElastic::Mixed { .. } => Some(224),
    }
}

/// Read the incoherent elastic grids, one per temperature in the order of
/// the tape, from a PENDF tape the bound THERMR wrote (MF=3 and MF=6 under
/// `mt`). Reads the tape line by line: it can be hundreds of MB.
pub fn read_thermr_incoherent(path: &Path, mt: i32) -> Result<Vec<ThermrIncoherentGrid>> {
    use std::io::BufRead;
    let bad = |what: String| Error::InvalidArgument {
        what: format!("{}: {what}", path.display()),
    };
    // The lines of each MF=3 and MF=6 section under `mt`, in tape order.
    let mut sections: Vec<(i32, Vec<String>)> = Vec::new();
    let mut open = false;
    for line in std::io::BufReader::new(std::fs::File::open(path)?).lines() {
        let line = line?;
        let control =
            |a: usize, b: usize| line.get(a..b).and_then(|s| s.trim().parse::<i32>().ok());
        let (mf, this_mt) = (control(70, 72), control(72, 75));
        if this_mt == Some(mt) && matches!(mf, Some(3) | Some(6)) {
            if !open {
                sections.push((mf.unwrap_or(0), Vec::new()));
                open = true;
            }
            if let Some((_, lines)) = sections.last_mut() {
                lines.push(line);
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

/// Generate a thermal scattering ACE file, running NJOY to do it.
///
/// One table per temperature, concatenated into one ACE file and one xsdir.
#[cfg(feature = "njoy")]
pub fn make_ace_thermal(
    neutron_file: &Path,
    neutron: &Material,
    thermal_file: &Path,
    thermal: &Material,
    options: &ThermalAceOptions,
) -> Result<PathBuf> {
    if !options.output_dir.is_dir() {
        return Err(Error::Unsupported {
            what: "an output directory that is not a directory",
        });
    }
    let deck = thermal_ace_deck(neutron_file, neutron, thermal_file, thermal, options)?;
    run(&deck, options.threads, options.input_filename.as_deref())?;
    let ace = options
        .ace
        .clone()
        .unwrap_or_else(|| options.output_dir.join("ace"));
    let xsdir = options
        .xsdir
        .clone()
        .unwrap_or_else(|| ace.parent().unwrap_or(Path::new(".")).join("xsdir"));
    let mut ace_text = String::new();
    let mut xsdir_text = String::new();
    for &temperature in &deck.temperatures {
        let a = options.output_dir.join(format!("ace_{temperature:.1}"));
        let d = options.output_dir.join(format!("xsdir_{temperature:.1}"));
        ace_text.push_str(&std::fs::read_to_string(&a)?);
        xsdir_text.push_str(&std::fs::read_to_string(&d)?);
        let _ = std::fs::remove_file(a);
        let _ = std::fs::remove_file(d);
    }
    std::fs::write(&ace, ace_text)?;
    std::fs::write(&xsdir, xsdir_text)?;
    Ok(ace)
}

/// Mark a metastable target in the ZAID an ACE table opens with.
///
/// ACER does not record the isomeric state, so 400 is added to the mass
/// number the way MCNP libraries do. A first digit above two would carry, so
/// those are left alone, the same guard the Python package has.
#[cfg(feature = "njoy")]
fn metastable_zaid(text: &str, isomeric_state: i64) -> String {
    if isomeric_state == 0 {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let Some(digit) = bytes.get(3).and_then(|b| (*b as char).to_digit(10)) else {
        return text.to_string();
    };
    if digit > 2 {
        return text.to_string();
    }
    format!("{}{}{}", &text[..3], digit + 4, &text[4..])
}

/// A working directory for one evaluation's tapes, made inside a directory
/// the caller names and removed when dropped.
///
/// The caller names it so it can sit beside the output, not in the system
/// temporary directory: one evaluation's tapes run to hundreds of MB, and
/// `/tmp` is often a small tmpfs or under a per-user quota. The name starts with a dot, so
/// `ls` and shell globs pass it by, and ends in a number, so nothing that
/// looks for `*.arrow` folders takes it for a nuclide. It carries a label,
/// the process id and a counter, so conversions running at the same time, in
/// this process or another, each get their own. A name that is already taken
/// is skipped, never reused, so a directory that another process made is
/// never written into or deleted.
///
/// Dropping it removes it: on success, on an early return and on a panic.
/// Only a process that is killed leaves one behind.
///
/// Hand-rolled to save a dependency.
#[derive(Debug)]
pub struct Scratch {
    path: PathBuf,
}

impl Scratch {
    /// Make a fresh directory inside `parent`, which must exist. `label` goes
    /// into the name, so a directory left by a killed process says what it
    /// was for.
    pub fn new_in(parent: &Path, label: &str) -> Result<Scratch> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        Scratch::numbered_by(parent, label, &COUNTER)
    }

    /// [`Scratch::new_in`] with the counter passed in, so a test knows which
    /// names it will try.
    fn numbered_by(parent: &Path, label: &str, counter: &AtomicU64) -> Result<Scratch> {
        // Absolute, so the tapes land in the same place whatever the current
        // directory is when they are written.
        let parent = std::path::absolute(parent).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!(
                    "could not make NJOY's working directory in {}: {e}",
                    parent.display()
                ),
            )
        })?;
        let pid = std::process::id();
        for _ in 0..64 {
            let n = counter.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".njoy-{label}-{pid}-{n}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Scratch { path }),
                // Left by an earlier process that had the same id.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(std::io::Error::new(
                        e.kind(),
                        format!(
                            "could not make NJOY's working directory {}: {e}",
                            path.display()
                        ),
                    )
                    .into());
                }
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "64 names for NJOY's working directory in {} were taken \
                 (.njoy-{label}-{pid}-*). Killed runs leave these behind; \
                 remove the ones no running process is using",
                parent.display()
            ),
        )
        .into())
    }

    /// The directory, as an absolute path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // There is no one to tell from a destructor. A directory that cannot
        // be removed stays, under a name that says what made it.
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AM244: &[u8] = include_bytes!("../fixtures/n-095_Am_244.endf.xz");
    /// The deck the Python `make_ace` composes for the same evaluation and the
    /// same options, captured with its `run` stubbed out.
    const REFERENCE_DECK: &[u8] = include_bytes!("../tests/reference/njoy-deck.txt.xz");

    const CH4: &[u8] = include_bytes!("../fixtures/tsl-s-CH4.endf.xz");
    const SIO2: &[u8] = include_bytes!("../fixtures/tsl-SiO2-beta.endf.xz");

    fn thermal_deck(tsl: &[u8], options: &ThermalAceOptions) -> Result<Deck> {
        let neutron = Material::from_str(&crate::testdata::text(AM244)).unwrap();
        let thermal = Material::from_str(&crate::testdata::text(tsl)).unwrap();
        thermal_ace_deck(
            Path::new("n.endf"),
            &neutron,
            Path::new("t.endf"),
            &thermal,
            options,
        )
    }

    fn options(name: &str, zaids: &[i64]) -> ThermalAceOptions {
        ThermalAceOptions {
            table_name: name.to_string(),
            zaids: zaids.to_vec(),
            output_dir: PathBuf::from("out"),
            ..Default::default()
        }
    }

    #[test]
    fn the_bound_pendf_is_kept_only_when_asked_for() {
        let mut o = options("sio2-b", &[8016, 14028]);
        let deck = thermal_deck(SIO2, &o).unwrap();
        assert!(!deck.tapeout.contains_key(&25));
        o.pendf = Some(PathBuf::from("bound.pendf"));
        let deck = thermal_deck(SIO2, &o).unwrap();
        // tape25 is what the bound THERMR writes and ACER reads.
        assert!(deck.commands.contains("\n21 24 25\n"));
        assert_eq!(deck.tapeout[&25], PathBuf::from("bound.pendf"));
    }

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
        let dir = std::env::temp_dir().join(format!("endf-thermr-grid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pendf");
        std::fs::write(&path, &tape).unwrap();
        let grids = read_thermr_incoherent(&path, 224).unwrap();
        assert_eq!(grids.len(), 2);
        assert_eq!(grids[0].temperature, 20.0);
        assert_eq!(grids[1].temperature, 77.0);
        assert_eq!(grids[0].calcem_energy, [1e-5, 1.0, 7.0]);
        assert_eq!(grids[0].pendf_energy, [1e-5, 1.0, 1.5, 2.0]);
        assert_eq!(grids[1].pendf_energy, [1e-5, 1.25, 1.5, 2.0]);
        // Nothing under an MT that is not on the tape.
        assert!(read_thermr_incoherent(&path, 225).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn thermal_deck_runs_thermr_twice_and_acer_per_temperature() {
        let deck = thermal_deck(SIO2, &options("sio2-b", &[8016, 14028])).unwrap();
        let neutron = Material::from_str(&crate::testdata::text(AM244)).unwrap();
        let thermal = Material::from_str(&crate::testdata::text(SIO2)).unwrap();
        let law = crate::ThermalScattering::from_endf(&thermal).unwrap();
        let (mat, mat_t) = (neutron.mat, thermal.mat);
        let emax = crate::data::python_float_str(law.energy_max);
        let lines: Vec<&str> = deck.commands.lines().collect();
        let after = |head: &str, n: usize| -> Vec<&str> {
            let at = lines.iter().position(|l| l.starts_with(head)).unwrap();
            lines[at + 1..at + 1 + n].to_vec()
        };
        // Free gas first, from the broadened tape; then the bound law from
        // the thermal tape (unit 21), coherent elastic on (SiO2 is LTHR=1).
        let free = after(
            "thermr / %%%%%%%%%%%%%%%% Add thermal scattering data (free",
            2,
        );
        assert_eq!(
            free,
            vec!["0 23 24", &format!("0 {mat} 16 2 1 0 0 1 221 1/")]
        );
        let bound = after(
            "thermr / %%%%%%%%%%%%%%%% Add thermal scattering data (bound",
            4,
        );
        assert_eq!(bound[0], "21 24 25");
        assert_eq!(bound[1], format!("{mat_t} {mat} 16 2 2 1 0 1 222 1/"));
        assert_eq!(bound[3], format!("0.001 {emax}"));
        // Two temperatures, two ACER runs with iopt=2, elastic in MT 223 as
        // coherent (ielas 0).
        let acers: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, l)| l.starts_with("acer"))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(acers.len(), 2);
        assert_eq!(lines[acers[0] + 1], "20 25 0 26 27");
        assert_eq!(lines[acers[0] + 2], "2 0 1 .01/");
        assert_eq!(lines[acers[0] + 5], "8016 14028 /");
        assert_eq!(lines[acers[0] + 6], format!("222 64 223 0 1 {emax} 2/"));
        assert_eq!(lines[acers[1] + 1], "20 25 0 28 29");
        assert_eq!(deck.tapein[&21], PathBuf::from("t.endf"));
        assert_eq!(deck.temperatures, law.temperatures);
    }

    #[test]
    fn thermal_deck_with_incoherent_elastic_and_four_principal_atoms() {
        // CH4 (solid): incoherent elastic (icoh 1, ielas 1), and the four H
        // of the molecule are the principal atoms (natom = M0 = 4).
        let deck = thermal_deck(CH4, &options("sch4", &[1001])).unwrap();
        assert!(deck.commands.contains(" 2 1 0 4 222 1/"));
        assert!(deck.commands.contains("222 64 223 1 1 "));
    }

    #[test]
    fn thermal_deck_refuses_a_bad_table_name_or_no_zaids() {
        assert!(thermal_deck(CH4, &options("", &[1001])).is_err());
        assert!(thermal_deck(CH4, &options("toolongname", &[1001])).is_err());
        assert!(thermal_deck(CH4, &options("sch4", &[])).is_err());
        let neutron = Material::from_str(&crate::testdata::text(AM244)).unwrap();
        // A neutron evaluation given as the thermal one is refused.
        assert!(thermal_ace_deck(
            Path::new("n"),
            &neutron,
            Path::new("t"),
            &neutron,
            &options("x", &[1001])
        )
        .is_err());
    }

    fn am244() -> Material {
        Material::from_str(&crate::testdata::text(AM244)).unwrap()
    }

    /// The Python package's deck, less its first HEATR run (the one with
    /// the photons deposited locally), which this deck does not run.
    #[test]
    fn composes_the_reference_deck() {
        let options = AceOptions {
            temperatures: vec![293.6, 900.0],
            ..Default::default()
        };
        let deck = ace_deck(Path::new("tests/n-095_Am_244.endf.xz"), &am244(), &options).unwrap();
        assert_eq!(deck.commands, crate::testdata::text(REFERENCE_DECK));
    }

    #[test]
    fn the_tapes_thread_through_in_sequence() {
        let options = AceOptions {
            temperatures: vec![293.6, 900.0],
            ..Default::default()
        };
        let deck = ace_deck(Path::new("in.endf"), &am244(), &options).unwrap();

        // One input, on unit 20.
        assert_eq!(
            deck.tapein.keys().copied().collect::<Vec<_>>(),
            [20],
            "the evaluation goes in on tape20"
        );
        // reconr writes 21 but pendf is off, so 21 is not kept. Then broadr,
        // heatr, gaspr, purr, and an ACE and xsdir per temperature.
        assert_eq!(
            deck.tapeout.keys().copied().collect::<Vec<_>>(),
            [22, 23, 24, 25, 26, 27, 28, 29]
        );
        assert!(deck.tapeout[&23].ends_with("heatr"));
        assert!(deck.tapeout[&26].ends_with("ace_293.6"));
        assert!(deck.tapeout[&27].ends_with("xsdir_293.6"));
        assert!(deck.tapeout[&28].ends_with("ace_900.0"));
        assert_eq!(deck.temperatures, [293.6, 900.0]);
    }

    #[test]
    fn turning_a_module_off_closes_the_gap_it_leaves() {
        let options = AceOptions {
            heatr: None,
            gaspr: None,
            ..Default::default()
        };
        let deck = ace_deck(Path::new("in.endf"), &am244(), &options).unwrap();
        assert!(!deck.commands.contains("heatr"));
        assert!(!deck.commands.contains("gaspr"));
        // purr now reads broadr's tape directly, and the numbering has no hole.
        assert!(deck.commands.contains("20 22 23 /"));
        assert_eq!(
            deck.tapeout.keys().copied().collect::<Vec<_>>(),
            [22, 23, 24, 25]
        );
    }

    #[test]
    fn a_pointwise_run_is_reconr_alone() {
        let options = AceOptions::pendf_only("out.pendf");
        let deck = ace_deck(Path::new("in.endf"), &am244(), &options).unwrap();
        assert!(deck.commands.contains("reconr"));
        for module in ["broadr", "heatr", "gaspr", "purr", "acer"] {
            assert!(!deck.commands.contains(module), "{module} should be off");
        }
        assert_eq!(deck.tapeout[&21], PathBuf::from("out.pendf"));
        assert!(deck.commands.ends_with("stop\n"));
    }

    #[test]
    fn smoothing_shows_up_in_the_acer_card() {
        let on = ace_deck(Path::new("f"), &am244(), &AceOptions::default()).unwrap();
        assert!(on.commands.contains("1 1 1/"));
        let off = ace_deck(
            Path::new("f"),
            &am244(),
            &AceOptions {
                smoothing: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(off.commands.contains("1 1 0/"));
    }

    #[cfg(feature = "njoy")]
    #[test]
    fn a_metastable_target_is_marked_in_the_zaid() {
        // ACER writes no isomeric state, so 400 goes onto the mass number.
        // The header right-justifies the ZAID in ten columns, so the mass
        // number's first digit is the fourth character.
        assert_eq!(&metastable_zaid(" 95242.00c rest", 1)[..6], " 95642");
        // The ground state is left alone.
        assert_eq!(&metastable_zaid(" 95242.00c rest", 0)[..6], " 95242");
        // A first digit above two would carry, so it is left alone.
        assert_eq!(&metastable_zaid(" 95942.00c rest", 1)[..6], " 95942");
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
        let prefix = format!("rustjoy {} (", rustjoy::VERSION);
        let suffix = format!("), NJOY2016 {}", rustjoy::NJOY_VERSION);
        assert!(
            ENGINE.starts_with(&prefix) && ENGINE.ends_with(&suffix),
            "ENGINE says {ENGINE:?}, but rustjoy says {prefix}...{suffix}"
        );
    }

    #[test]
    fn the_engine_names_the_rustjoy_the_workspace_locks() {
        let lock =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"))
                .expect("the workspace's Cargo.lock");
        let block = lock
            .split("[[package]]")
            .find(|b| b.contains("\nname = \"rustjoy\"\n"))
            .expect("rustjoy is locked");
        let field = |name: &str| {
            block
                .lines()
                .find_map(|l| l.strip_prefix(&format!("{name} = \"")))
                .map(|v| v.trim_end_matches('"').to_string())
                .unwrap()
        };
        let version = field("version");
        let source = field("source");
        let commit = source.rsplit('#').next().unwrap();
        let expected = format!("rustjoy {version} ({})", &commit[..7]);
        assert!(
            ENGINE.starts_with(&expected),
            "ENGINE says {ENGINE:?}, but Cargo.lock has {expected}"
        );
    }

    /// A fresh directory for one test, under the system temporary directory.
    fn fresh_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("endf-njoy-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// What a directory holds, sorted.
    fn entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[cfg(feature = "njoy")]
    #[test]
    fn a_pointwise_run_writes_its_tape_and_nothing_else() {
        let root = fresh_dir("pendf");
        let evaluation = root.join("in.endf");
        std::fs::write(&evaluation, crate::testdata::text(AM244)).unwrap();
        let out = root.join("out");
        std::fs::create_dir(&out).unwrap();
        let options = AceOptions {
            output_dir: out.clone(),
            threads: 1,
            ..AceOptions::pendf_only(out.join("pendf"))
        };
        make_ace(&evaluation, &am244(), &options).unwrap();

        assert_eq!(entries(&out), ["pendf"]);
        let pendf = std::fs::read_to_string(out.join("pendf")).unwrap();
        let label = pendf.lines().next().unwrap();
        assert!(label.contains("PENDF for  95-Am-244"), "{label}");
        // RECONR's total cross section, MF=3 MT=1, follows its MF=1 and MF=2.
        assert!(pendf.lines().any(|l| l.get(70..75) == Some(" 3  1")));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(feature = "njoy")]
    #[test]
    fn an_error_in_a_module_names_it_and_writes_no_tape() {
        let root = fresh_dir("error");
        let evaluation = root.join("in.endf");
        std::fs::write(&evaluation, crate::testdata::text(AM244)).unwrap();
        // Am-244 is material 9852, not 1234.
        let deck = Deck {
            commands: "reconr\n20 21\n'x'/\n1234 0/\n0.001/\n0/\nstop\n".to_string(),
            tapein: BTreeMap::from([(20, evaluation)]),
            tapeout: BTreeMap::from([(21, root.join("pendf"))]),
            ..Default::default()
        };
        let err = run(&deck, 1, None).unwrap_err();
        assert!(matches!(err, Error::Njoy { .. }), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains("1234") && message.contains("status 77"),
            "{message}"
        );
        assert!(!root.join("pendf").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_scratch_directory_is_hidden_its_own_and_gone_once_dropped() {
        let root = fresh_dir("scratch");
        let a = Scratch::new_in(&root, "Fe56").unwrap();
        let b = Scratch::new_in(&root, "Fe56").unwrap();
        assert_ne!(a.path(), b.path(), "two conversions shared a directory");
        for scratch in [&a, &b] {
            assert!(scratch.path().is_dir());
            assert!(scratch.path().is_absolute());
            assert_eq!(scratch.path().parent(), Some(root.as_path()));
            let name = scratch.path().file_name().unwrap().to_string_lossy();
            assert!(name.starts_with(".njoy-Fe56-"), "{name}");
        }

        // Dropped with a tape in it, it goes, and takes nothing else with it.
        std::fs::write(a.path().join("tape20"), "evaluation").unwrap();
        let b_name = b.path().file_name().unwrap().to_string_lossy().into_owned();
        drop(a);
        assert_eq!(entries(&root), [b_name]);
        drop(b);
        assert_eq!(entries(&root), Vec::<String>::new());

        // A parent that does not exist is an error that names the path.
        let err = Scratch::new_in(&root.join("absent"), "x")
            .unwrap_err()
            .to_string();
        assert!(err.contains("absent"), "{err}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_name_already_taken_is_skipped_and_left_alone() {
        let root = fresh_dir("taken");
        let pid = std::process::id();
        let name = |n: u64| root.join(format!(".njoy-x-{pid}-{n}"));
        // What a killed run that had this process id would leave.
        std::fs::create_dir(name(0)).unwrap();
        std::fs::write(name(0).join("tape20"), "left by a killed run").unwrap();

        let fresh = Scratch::numbered_by(&root, "x", &AtomicU64::new(0)).unwrap();
        assert_eq!(fresh.path(), name(1));
        drop(fresh);
        assert_eq!(
            std::fs::read_to_string(name(0).join("tape20")).unwrap(),
            "left by a killed run"
        );

        // With every name it would try taken, it says so rather than reuse one.
        for n in 1..64 {
            std::fs::create_dir(name(n)).unwrap();
        }
        let err = Scratch::numbered_by(&root, "x", &AtomicU64::new(0))
            .unwrap_err()
            .to_string();
        assert!(err.contains("were taken"), "{err}");
        assert_eq!(entries(&root).len(), 64);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
