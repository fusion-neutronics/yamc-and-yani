//! Inspecting a photon directory must not install its grids process-wide.
//!
//! `read_photon_interaction_from_arrow` publishes two process-wide,
//! first-write-wins grids, of electron and photon energies for thick-target
//! bremsstrahlung. That is right for a simulation, where one library is loaded and
//! every element shares them, and wrong for a caller holding a candidate conversion
//! up for inspection: the first read in the process decides them, so validating a
//! directory would hand its grids to every later element load. One with different
//! values changes every sample and says nothing.
//!
//! `yamc.read_element_from_arrow` is exactly that caller, so it
//! goes through `inspect_photon_interaction_from_arrow` instead.
//!
//! One test, not two: the grids are process-global and first-write-wins, so the
//! order of two tests in one binary would decide the result of both.

use yamc_element::photon::ttb_e_grid;
use yamc_element::photon_arrow::{
    inspect_photon_interaction_from_arrow, read_photon_interaction_from_arrow,
};

#[test]
fn inspecting_leaves_the_shared_grids_to_the_real_load() {
    let Some(dir) = yamc_test_cache::element("Fe") else {
        eprintln!("skip -- no endf-b8.1 Fe fixture; run scripts/fetch_test_fixtures.py");
        return;
    };
    let dir = std::path::Path::new(&dir);

    // Nothing has loaded an element yet in this binary, so the grid is unset.
    assert!(
        ttb_e_grid().is_empty(),
        "a shared grid was already published; this test must run first in its binary"
    );

    // An inspection reads everything and publishes nothing.
    let inspected =
        inspect_photon_interaction_from_arrow(dir).expect("the Fe fixture reads for inspection");
    assert!(
        !inspected.dcs.is_empty(),
        "the inspection read no bremsstrahlung data, so it would not have had a grid to \
         publish and this test proves nothing"
    );
    assert!(
        ttb_e_grid().is_empty(),
        "inspecting a directory published the shared electron energy grid"
    );

    // An ordinary load still does publish it, which is what transport needs.
    let loaded = read_photon_interaction_from_arrow(dir).expect("the Fe fixture reads normally");
    assert!(
        !ttb_e_grid().is_empty(),
        "an ordinary load stopped publishing the shared electron energy grid"
    );

    // And the two reads produce the same data: suppressing publication changes
    // what the process remembers, not what the caller is handed.
    assert_eq!(inspected.name, loaded.name);
    assert_eq!(inspected.atomic_number, loaded.atomic_number);
    assert_eq!(inspected.energy.len(), loaded.energy.len());
    assert_eq!(inspected.shells.len(), loaded.shells.len());
    assert_eq!(inspected.compton.points(), loaded.compton.points());
    assert_eq!(inspected.dcs, loaded.dcs);
}
