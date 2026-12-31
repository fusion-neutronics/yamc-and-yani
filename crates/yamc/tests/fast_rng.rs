mod tests {
    use yamc::util::fast_rng::*;

    #[test]
    fn test_fast_rng_deterministic() {
        let mut rng1 = FastRng::new(12345);
        let mut rng2 = FastRng::new(12345);

        for _ in 0..100 {
            assert_eq!(rng1.random(), rng2.random());
        }
    }

    /// The published sequence for this seed.
    #[test]
    fn the_sequence_is_splitmix64s() {
        let mut state = 1234567;
        let first: [u64; 5] = std::array::from_fn(|_| yamc_rng::splitmix64(&mut state));
        assert_eq!(
            first,
            [
                6457827717110365317,
                3203168211198807973,
                9817491932198370423,
                4593380528125082431,
                16408922859458223821
            ]
        );
    }

    /// Seeds one step of SplitMix64 apart, which would be the same sequence
    /// shifted by one if the seed were the state, have none of their first
    /// numbers in common. Neither do neighbouring seeds.
    #[test]
    fn no_spacing_of_seeds_gives_a_shifted_sequence() {
        use rand::Rng;
        for step in [1, 152_917, 0x9E37_79B9_7F4A_7C15] {
            let mut seen = std::collections::HashSet::new();
            for i in 0..100u64 {
                let mut rng = FastRng::new(7u64.wrapping_add(i.wrapping_mul(step)));
                for _ in 0..100 {
                    assert!(seen.insert(rng.next_u64()), "seeds {step:#x} apart");
                }
            }
        }
    }

    /// Drawn directly, through `rand`, and as bytes, the numbers are the same.
    #[test]
    fn every_way_of_drawing_gives_the_same_bits() {
        use rand::{Rng, RngExt};
        let (mut a, mut b, mut c) = (FastRng::new(7), FastRng::new(7), FastRng::new(7));
        let mut bytes = [0u8; 20];
        c.fill_bytes(&mut bytes);
        for i in 0..2 {
            let bits = b.next_u64();
            assert_eq!(bytes[8 * i..8 * (i + 1)], bits.to_le_bytes());
            assert_eq!(a.random(), (bits >> 11) as f64 / (1u64 << 53) as f64);
        }
        assert_eq!(bytes[16..], b.next_u64().to_le_bytes()[..4]);
        let (mut a, mut b) = (FastRng::new(9), FastRng::new(9));
        assert_eq!(a.random(), RngExt::random::<f64>(&mut b));
    }

    #[test]
    fn test_fast_rng_range() {
        let mut rng = FastRng::new(42);

        for _ in 0..10000 {
            let val = rng.random();
            assert!(
                (0.0..1.0).contains(&val),
                "Value {} out of range [0, 1)",
                val
            );
        }
    }

    #[test]
    fn test_fast_rng_as_rand_rng() {
        // Test that FastRng works with rand's Rng/RngExt traits
        use rand::RngExt;
        let mut rng = FastRng::new(12345);

        let _: f64 = RngExt::random(&mut rng);
        let _: u32 = RngExt::random(&mut rng);
        let _: bool = RngExt::random(&mut rng);
    }

    #[test]
    fn test_fast_rng_reseed() {
        let mut rng = FastRng::new(12345);
        let first_val = rng.random();

        // Generate more values
        for _ in 0..100 {
            rng.random();
        }

        // Reseed and verify we get the same sequence
        rng.reseed(12345);
        assert_eq!(rng.random(), first_val);
    }
}
