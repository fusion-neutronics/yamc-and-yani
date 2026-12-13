//! Set each nuclide's fission photon products against its own fission energy
//! release (MF=1/MT=458), as the loader does before it warns (issue #45).
//! Give a library keyword and the nuclides to scan:
//!
//!   cargo run -p yamc-nuclide --features download-tls --release \
//!       --example fission_photon_scan -- endf-b8.1 U235 Th232 U240
//!
//! Prints one Markdown table row per nuclide: the prompt photon energy per
//! fission the products carry against the release's, in MeV, at thermal and
//! at 1, 2, 6 and 14 MeV, with the photon energy per fission lumped on
//! nonelastic where there is any, and the difference no lumping explains;
//! then the incident energy up to 20 MeV where the products fall furthest
//! short (as the loader judges it) and what the fission channels' photons do
//! to the photon energy a coupled run emits per fission. A nuclide that does not fission, has no release or fails to
//! load says so in its row.

use std::collections::HashMap;

use yamc_nuclide::heating_local::{
    energy_label, fission_photon_gap, fission_photon_gap_at, FissionPhotonGap,
};
use yamc_nuclide::nuclide::get_or_load_nuclide;
use yamc_nuclide::LoadScope;

/// Incident energies of the table's columns, eV.
const ENERGIES: [(f64, &str); 5] = [
    (0.0253, "0.0253 eV"),
    (1.0e6, "1 MeV"),
    (2.0e6, "2 MeV"),
    (6.0e6, "6 MeV"),
    (14.0e6, "14 MeV"),
];

fn cell(gap: Option<FissionPhotonGap>) -> String {
    match gap {
        Some(g) if g.on_sums > 0.0 => format!(
            "{:.2} (+{:.2} lumped) / {:.2} ({:+.0}%)",
            g.from_products / 1e6,
            g.on_sums / 1e6,
            g.prompt / 1e6,
            100.0 * g.unexplained()
        ),
        Some(g) => format!(
            "{:.2} / {:.2} ({:+.0}%)",
            g.from_products / 1e6,
            g.prompt / 1e6,
            100.0 * g.unexplained()
        ),
        None => "-".to_string(),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(library) = args.next() else {
        eprintln!("usage: fission_photon_scan LIBRARY NUCLIDE...");
        std::process::exit(2);
    };
    let columns: Vec<&str> = ENERGIES.iter().map(|(_, label)| *label).collect();
    println!(
        "| nuclide | {} | furthest short (products / release prompt, emitted - release) |",
        columns.join(" | ")
    );
    println!("|---|{}---|", "---|".repeat(columns.len()));
    for name in args {
        let sources = HashMap::from([(name.clone(), library.clone())]);
        let nuclide = match get_or_load_nuclide(&name, &sources, &LoadScope::full()) {
            Ok(n) => n,
            Err(e) => {
                println!("| {name} | failed to load: {e} |");
                continue;
            }
        };
        let blank = || " | ".repeat(columns.len());
        if !nuclide.fissionable {
            println!("| {name} | not fissionable{} |", blank());
            continue;
        }
        let Some(release) = nuclide.fission_photon_release.as_ref() else {
            println!("| {name} | no MF=1/MT=458{} |", blank());
            continue;
        };
        let (Some(reactions), Some(temperature), Some(awr)) = (
            nuclide.reactions.first(),
            nuclide.loaded_temperatures.first(),
            nuclide.atomic_weight_ratio,
        ) else {
            println!("| {name} | no reactions loaded{} |", blank());
            continue;
        };
        let Some(grid) = nuclide.energy.as_ref().and_then(|e| e.get(temperature)) else {
            println!("| {name} | no energy grid{} |", blank());
            continue;
        };
        let grid = grid.as_slice();
        let cells: Vec<String> = ENERGIES
            .iter()
            .map(|&(e, _)| cell(fission_photon_gap_at(reactions, grid, awr, release, e)))
            .collect();
        let worst = match fission_photon_gap(reactions, grid, awr, release) {
            Some(g) => format!(
                "{}: {}, {:+.1} MeV",
                energy_label(g.energy),
                cell(Some(g)),
                g.emitted_minus_release() / 1e6
            ),
            None => "-".to_string(),
        };
        println!("| {name} | {} | {worst} |", cells.join(" | "));
    }
}
