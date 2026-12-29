use super::*;
use yamc_gpu::common::particle_bank::PTYPE_PHOTON;

#[test]
fn a_chunk_fits_its_tally_memory_and_no_more() {
    assert_eq!(launch_chunk_size(0), MAX_LAUNCH_HISTORIES);
    assert_eq!(launch_chunk_size(1), MAX_LAUNCH_HISTORIES);
    assert_eq!(launch_chunk_size(LAUNCH_TALLY_WORDS / 32), 32);
    assert_eq!(launch_chunk_size(usize::MAX), 1);
}

/// A bank of one record per `(ptype, source index)`, record `i` tagged `i + 1`
/// in its energy and `1001 + i` in its seed.
fn bank(records: &[(u32, u32)]) -> Bank {
    let mut bank = Bank::default();
    for (i, &(ptype, source)) in records.iter().enumerate() {
        let tag = i as u32 + 1;
        bank.f64s
            .extend((0..BANK_F64_STRIDE).map(|k| f64::from(tag) + k as f64 * 0.001));
        bank.u32s
            .extend_from_slice(&[ptype, 7, 1000 + tag, 2][..BANK_U32_STRIDE]);
        bank.source.push(source);
    }
    bank
}

#[test]
fn only_the_neutron_records_are_relaunched_in_order() {
    let neutrons = bank(&[
        (PTYPE_PHOTON, 10),
        (PTYPE_NEUTRON, 11),
        (PTYPE_PHOTON, 12),
        (PTYPE_NEUTRON, 13),
    ])
    .neutrons();
    assert_eq!(neutrons.source, [11, 13]);
    let energies: Vec<f64> = neutrons
        .f64s
        .iter()
        .step_by(BANK_F64_STRIDE)
        .copied()
        .collect();
    assert_eq!(energies, [2.0, 4.0]);
    let words: Vec<&[u32]> = neutrons.u32s.chunks(BANK_U32_STRIDE).collect();
    assert!(words.iter().all(|w| w[0] == PTYPE_NEUTRON));
    assert_eq!([words[0][2], words[1][2]], [1002, 1004]);
}

/// Each banked record is relaunched exactly once, with its own seed and at its
/// banked weight, fractional or not. Splitting a record into `round(w)`
/// unit-weight copies is a Russian-roulette step the CPU never takes, and it
/// inflates the GPU's per-history variance under survival biasing.
#[test]
fn banked_records_relaunch_once_at_their_weight() {
    let mut bank = bank(&[(PTYPE_NEUTRON, 5), (PTYPE_NEUTRON, 6), (PTYPE_NEUTRON, 7)]);
    // A fractional survival-biased progeny, a fractional (n,xn) yield above 1
    // and a unit weight.
    for (record, weight) in bank
        .f64s
        .chunks_mut(BANK_F64_STRIDE)
        .zip([0.37, 1.981, 1.0])
    {
        record[7] = weight;
    }
    let f = bank.f64s.clone();
    let (first, sources) = bank.take_first(2);
    assert_eq!(first.seeds, [1001, 1002]);
    assert_eq!(first.weights, [0.37, 1.981]);
    assert_eq!(first.energies, [f[0], f[BANK_F64_STRIDE]]);
    assert_eq!(first.positions[..3], f[1..4]);
    assert_eq!(
        first.directions[3..],
        f[BANK_F64_STRIDE + 4..BANK_F64_STRIDE + 7]
    );
    assert_eq!(sources, [5, 6]);

    let (rest, sources) = bank.take_first(1);
    assert_eq!(
        (rest.seeds, rest.weights, sources),
        (vec![1003], vec![1.0], vec![7])
    );
    assert_eq!(bank.len(), 0);
}
