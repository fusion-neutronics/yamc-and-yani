//! Set each nuclide's radiative capture photon products against the energy a
//! capture releases, as the loader does before it warns (issue #46). Give a
//! library keyword and the nuclides to scan:
//!
//!   cargo run -p yamc-nuclide --features download-tls --release \
//!       --example capture_photon_scan -- endf-b8.1 Kr86 Ca42 Fe56
//!
//! Each nuclide is loaded at 294 K only. Prints one Markdown table row per
//! nuclide: the photon energy per capture the products carry against the
//! energy a capture releases (its Q value plus the neutron's centre-of-mass
//! energy), in MeV, at thermal, 1 eV, 1 keV and 100 keV, with the photon
//! energy per capture lumped on nonelastic where there is any, and the
//! difference no lumping explains; then the incident energy below the first
//! inelastic threshold where the products fall furthest short (as the loader
//! judges it) and what that does to the photon energy a coupled run emits per
//! capture. A nuclide that does not capture, has no positive capture Q value
//! or fails to load says so in its row.

use std::collections::{HashMap, HashSet};

use yamc_nuclide::heating_local::{
    capture_photon_gap, capture_photon_gap_at, energy_label, CapturePhotonGap,
};
use yamc_nuclide::nuclide::get_or_load_nuclide;
use yamc_nuclide::LoadScope;

/// Incident energies of the table's columns, eV.
const ENERGIES: [(f64, &str); 4] = [
    (0.0253, "0.0253 eV"),
    (1.0, "1 eV"),
    (1.0e3, "1 keV"),
    (1.0e5, "100 keV"),
];

fn cell(gap: Option<CapturePhotonGap>) -> String {
    match gap {
        Some(g) if g.on_sums > 0.0 => format!(
            "{:.2} (+{:.2} lumped) / {:.2} ({:+.0}%)",
            g.from_products / 1e6,
            g.on_sums / 1e6,
            g.available / 1e6,
            100.0 * g.unexplained()
        ),
        Some(g) => format!(
            "{:.2} / {:.2} ({:+.0}%)",
            g.from_products / 1e6,
            g.available / 1e6,
            100.0 * g.unexplained()
        ),
        None => "-".to_string(),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(library) = args.next() else {
        eprintln!("usage: capture_photon_scan LIBRARY NUCLIDE...");
        std::process::exit(2);
    };
    let scope = LoadScope::full().with_temperatures(Some(HashSet::from(["294".to_string()])));
    let columns: Vec<&str> = ENERGIES.iter().map(|(_, label)| *label).collect();
    println!(
        "| nuclide | {} | furthest short below inelastic (products / released, emitted - released) |",
        columns.join(" | ")
    );
    println!("|---|{}---|", "---|".repeat(columns.len()));
    for name in args {
        let sources = HashMap::from([(name.clone(), library.clone())]);
        let blank = || " | ".repeat(columns.len());
        let nuclide = match get_or_load_nuclide(&name, &sources, &scope) {
            Ok(n) => n,
            Err(e) => {
                println!("| {name} | failed to load: {e}{} |", blank());
                continue;
            }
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
        match reactions.get(&102) {
            None => {
                println!("| {name} | no capture (MT 102){} |", blank());
                continue;
            }
            Some(r) if r.q_value.is_nan() || r.q_value <= 0.0 => {
                println!("| {name} | capture Q value {} eV{} |", r.q_value, blank());
                continue;
            }
            Some(_) => {}
        }
        let grid = grid.as_slice();
        let cells: Vec<String> = ENERGIES
            .iter()
            .map(|&(e, _)| cell(capture_photon_gap_at(reactions, grid, awr, e)))
            .collect();
        let worst = match capture_photon_gap(reactions, grid, awr) {
            Some(g) => format!(
                "{}: {}, {:+.2} MeV",
                energy_label(g.energy),
                cell(Some(g)),
                g.emitted_minus_available() / 1e6
            ),
            None => "-".to_string(),
        };
        println!("| {name} | {} | {worst} |", cells.join(" | "));
    }
}
