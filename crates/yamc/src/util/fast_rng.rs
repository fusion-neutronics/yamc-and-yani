//! The CPU's random numbers where nothing on the GPU has to match them:
//! source births, secondary particles, volume and overlap checks.
//!
//! SplitMix64 ([`yamc_rng::splitmix64`]), whose state is one `u64`, so a
//! generator for each history costs nothing to make.

use core::convert::Infallible;
use rand::{rand_core::TryRng, SeedableRng};
use yamc_rng::splitmix64;

/// A SplitMix64 generator.
#[derive(Clone, Copy, Debug)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    /// A generator that starts where the mixed `seed` points. SplitMix64 only
    /// adds a constant to its state, so seeds that far apart, used as they are,
    /// would give one sequence shifted by a number.
    #[inline]
    pub fn new(mut seed: u64) -> Self {
        Self {
            state: splitmix64(&mut seed),
        }
    }

    /// Start again from a seed, as a generator made with [`FastRng::new`].
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    /// A uniform number in [0, 1): one of the 2^53 multiples of 2^-53, the
    /// same number `rand` makes of the next 64 bits.
    #[inline(always)]
    pub fn random(&mut self) -> f64 {
        const STEP: f64 = 1.0 / (1u64 << 53) as f64;
        (splitmix64(&mut self.state) >> 11) as f64 * STEP
    }
}

impl SeedableRng for FastRng {
    type Seed = [u8; 8];

    fn from_seed(seed: Self::Seed) -> Self {
        Self::new(u64::from_le_bytes(seed))
    }
}

impl TryRng for FastRng {
    type Error = Infallible;

    #[inline(always)]
    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        Ok((splitmix64(&mut self.state) >> 32) as u32)
    }

    #[inline(always)]
    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        Ok(splitmix64(&mut self.state))
    }

    #[inline]
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dest.chunks_mut(8) {
            let bytes = splitmix64(&mut self.state).to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        Ok(())
    }
}
