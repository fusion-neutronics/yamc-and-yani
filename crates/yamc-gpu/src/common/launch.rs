//! What launching either transport kernel takes besides its own data tables:
//! typed device buffers, the geometry and tally uploads, the per-history
//! outputs and their read-back, and the dispatch loop.

use std::marker::PhantomData;
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use bytemuck::Pod;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::dispatch_slices::{DispatchSlices, PausedLayout, PausedState, Relay};
use super::geometry::bvh_cell_finding::build_and_flatten_bvh;
use super::geometry::cell_surfaces::cell_surface_lists;
use super::lost_particles::{LostParticleResult, LOST_F64_STRIDE, LOST_RECORD_CAPACITY};
use super::tallies::{unpack_sum_sq, TalliesPack, TallyVarianceMode, PER_HISTORY_WORDS};
use crate::neutron::transport::{per_history_spill_cap, unpack_tally_outputs};
use crate::neutron::transport_inputs::GeometryInputs;
use crate::{Client, GpuContext};

/// A device buffer and how many elements it holds, which it declares to the
/// kernel it is given to: the kernels are checked launches, whose indexing is
/// clamped to the declared length (measured free on the transport kernel).
#[derive(Clone)]
pub(crate) struct Buffer {
    handle: Handle,
    len: usize,
}

impl Buffer {
    /// Upload `data`, or one zero in its place when it is empty: a device
    /// buffer cannot be, and a kernel reads no element of a table that has none.
    pub(crate) fn of<T: Pod>(client: &Client, data: &[T]) -> Self {
        if data.is_empty() {
            return Self::zeroed::<T>(client, 1);
        }
        Buffer {
            handle: client.create_from_slice(bytemuck::cast_slice(data)),
            len: data.len(),
        }
    }

    pub(crate) fn zeroed<T: Pod>(client: &Client, len: usize) -> Self {
        Self::of(client, &vec![T::zeroed(); len.max(1)])
    }

    /// Room for `len` elements the kernel writes before it reads them.
    pub(crate) fn uninit<T>(client: &Client, len: usize) -> Self {
        let len = len.max(1);
        Buffer {
            handle: client.empty(len * std::mem::size_of::<T>()),
            len,
        }
    }

    pub(crate) fn read<T: Pod>(&self, client: &Client) -> Vec<T> {
        let bytes = client.read_one(self.handle.clone()).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    }

    /// This buffer as a kernel's argument.
    #[allow(unsafe_code)]
    pub(crate) fn arg(&self) -> BufferArg {
        // SAFETY: every constructor allocates `len` elements behind `handle`,
        // and a checked kernel's indexing stays within that length.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }
}

/// The [`Buffer`]s of a table struct `T`, in the order of its fields.
pub(crate) struct Uploaded<T> {
    buffers: Vec<Buffer>,
    table: PhantomData<T>,
}

impl<T> Uploaded<T> {
    pub(crate) fn new(buffers: Vec<Buffer>) -> Self {
        Uploaded {
            buffers,
            table: PhantomData,
        }
    }

    pub(crate) fn buffers(&self) -> &[Buffer] {
        &self.buffers
    }
}

/// Declare a struct of read-only tables a kernel takes as one argument. Beside
/// each field is the host table it is uploaded from, an expression in the
/// arguments: `$name::upload(client, ..).args()` is the kernel's argument.
macro_rules! kernel_tables {
    ($(#[$attr:meta])* pub struct $name:ident($($arg:ident: $ty:ty),* $(,)?) {
        $($field:ident: [$elem:ty] = $table:expr),* $(,)?
    }) => {
        $(#[$attr])*
        #[derive(CubeType, CubeLaunch)]
        pub struct $name {
            $(pub $field: Box<[$elem]>),*
        }

        impl $name {
            /// How many buffers this binds.
            pub(crate) const BINDINGS: u32 = [$(stringify!($field)),*].len() as u32;

            pub(crate) fn upload(
                client: &$crate::Client,
                $($arg: $ty),*
            ) -> $crate::common::launch::Uploaded<Self> {
                $crate::common::launch::Uploaded::new(vec![
                    $($crate::common::launch::Buffer::of::<$elem>(client, &$table)),*
                ])
            }
        }

        impl $crate::common::launch::Uploaded<$name> {
            pub(crate) fn args(&self) -> <$name as LaunchArg>::RuntimeArg {
                let [$($field),*] = self.buffers() else {
                    unreachable!("a buffer for each field")
                };
                <$name as LaunchArg>::RuntimeArg::new($($field.arg()),*)
            }
        }
    };
}
pub(crate) use kernel_tables;

/// `ctx`'s client, idle and cleaned. It is shared by the whole process, and the
/// state back-to-back launches leave in it can corrupt results. Panics when the
/// adapter cannot bind the `bindings` buffers `kernel` has: past its limit a
/// driver may alias bindings or zero them without a word, and the kernel then
/// reads garbage that passes for a physics bug.
pub(crate) fn idle_client(ctx: &GpuContext, kernel: &str, bindings: u32) -> Client {
    assert!(
        ctx.max_storage_buffers_per_stage >= bindings,
        "GPU adapter supports {} storage buffers per stage, but {kernel} needs {bindings}. \
         Adapter: {:?}",
        ctx.max_storage_buffers_per_stage,
        ctx.adapter_info(),
    );
    let client = ctx.client();
    let _ = pollster::block_on(client.sync());
    let _ = client.memory_cleanup();
    client
}

kernel_tables! {
    /// Cells and surfaces, with the search structures that find them.
    pub struct Geometry(geometry: &GeometryInputs, bvh: &FlatBvh, cell_surfaces: &[u32]) {
        cell_aabbs: [f64] = geometry.cell_aabbs,
        cell_to_material: [u32] = geometry.cell_to_material,
        bvh_aabbs: [f64] = bvh.aabbs,
        bvh_meta: [u32] = bvh.meta,
        bvh_prim_indices: [u32] = bvh.prim_indices,
        bvh_unbounded: [u32] = bvh.unbounded,
        surface_types: [u32] = geometry.surface_types,
        surface_params: [f64] = geometry.surface_params,
        surface_boundaries: [u32] = geometry.surface_boundaries,
        // Flat per-cell CSG region program (see `region_eval`). Used to
        // confirm point-in-region during cell finding so nested / overlapping
        // cells resolve to the same cell the CPU picks, not just the first
        // matching AABB.
        region_program: [u32] = geometry.region_program,
        // Per-cell surface lists (see `cell_surfaces`). The boundary-distance
        // step solves only the surfaces of the particle's cell.
        cell_surfaces: [u32] = cell_surfaces,
    }
}

/// The search structures the kernels find cells through.
pub struct FlatBvh {
    aabbs: Vec<f64>,
    meta: Vec<u32>,
    prim_indices: Vec<u32>,
    unbounded: Vec<u32>,
}

impl FlatBvh {
    fn new(cell_aabbs: &[f64]) -> Self {
        let (mut aabbs, mut meta, prim_indices, unbounded) = build_and_flatten_bvh(cell_aabbs);
        // The kernels take the node count from the length of `aabbs`: one node
        // that holds no cell stands in for none.
        if aabbs.is_empty() {
            aabbs = vec![0.0; 6];
            meta = vec![0; 3];
        }
        FlatBvh {
            aabbs,
            meta,
            prim_indices,
            unbounded,
        }
    }
}

/// Upload `geometry` with its search structures.
pub(crate) fn upload_geometry(client: &Client, geometry: &GeometryInputs) -> Uploaded<Geometry> {
    let cell_surfaces = cell_surface_lists(
        &geometry.region_program,
        geometry.n_cells(),
        geometry.surface_types.len(),
    );
    Geometry::upload(
        client,
        geometry,
        &FlatBvh::new(&geometry.cell_aabbs),
        &cell_surfaces,
    )
}

kernel_tables! {
    /// What both kernels read of a [`TalliesPack`], which has the layout.
    pub struct Tallies(tallies: &TalliesPack) {
        score_kinds: [u32] = tallies.score_kinds,
        cell_to_bin: [u32] = tallies.cell_to_bin,
        edges_offsets: [u32] = tallies.edges_offsets,
        n_bins: [u32] = tallies.n_bins_per_tally,
        log_edges: [f64] = tallies.log_edges,
        out_offsets: [u32] = tallies.out_offsets,
        score_data: [u32] = tallies.score_data,
        fixed_point_scales: [f64] = tallies.fixed_point_scales,
        is_collision: [u32] = tallies.is_collision,
        n_mesh: [u32] = tallies.n_mesh_per_tally,
        mesh_kind: [u32] = tallies.mesh_kind,
        mesh_params_offsets: [u32] = tallies.mesh_params_offsets,
        mesh_params: [f64] = tallies.mesh_params,
        efunc_offsets: [u32] = tallies.efunc_offsets,
        efunc_params: [f64] = tallies.efunc_params,
        surface_to_bin: [u32] = tallies.surface_to_bin,
    }
}

/// Panic unless a surface tally's map covers the kernel's `n_surfaces`.
pub(crate) fn check_surface_map(tallies: &TalliesPack, n_surfaces: usize) {
    if tallies.has_surface_tallies() {
        assert_eq!(
            tallies.surface_to_bin.len(),
            tallies.n_tallies() as usize * n_surfaces,
            "surface_to_bin must be flat [n_tallies × n_surfaces]"
        );
    }
}

/// The result of one launch, from either kernel.
#[derive(Debug, Clone)]
pub struct LaunchResult {
    /// Per history: 1 if it reached the step cap before it ended.
    pub alive: Vec<u32>,
    pub n_steps: Vec<u32>,
    pub final_energies: Vec<f64>,
    /// Per tally, each bin's score summed over the histories, in physical
    /// units. Empty in the per-source modes, which leave `src_acc` instead.
    pub tally_outputs: Vec<Vec<f64>>,
    /// Per tally, each bin's sum of the histories' squared scores. Only for
    /// [`TallyVarianceMode::PerHistory`].
    pub tally_sum_sq: Vec<Vec<f64>>,
    /// `[histories × tallies]`: what each history scored in all of a tally's
    /// bins together, the sample the convergence targets are judged on. Only
    /// for [`TallyVarianceMode::PerHistory`].
    pub hist_tally_total: Vec<f64>,
    /// `[chunk_sources × bins]` fixed-point words: what this launch scored for
    /// each source particle. Only in the per-source modes.
    pub src_acc: Vec<u64>,
    /// Histories that ended in no cell.
    pub lost: LostParticleResult,
}

/// How each history ended.
#[derive(CubeType, CubeLaunch)]
pub struct Ends {
    // Exit diagnostics. For a history that popped in-thread (n,xn)
    // secondaries these describe the LAST transported
    // secondary, not the primary walk: `n_steps` restarts per popped
    // particle and `alive` / `final_energy` are the final
    // particle's. Do not gate lost-particle or truncation detection on
    // them for multiplying histories.
    pub alive: Box<[u32]>,
    pub n_steps: Box<[u32]>,
    pub final_energy: Box<[f64]>,
}

/// Where histories score.
#[derive(CubeType, CubeLaunch)]
pub struct Scores {
    pub tally_out: Box<[Atomic<u64>]>,
    // Per-(history, tally) total score: row
    // `pos`, one f64 per tally entry, the sum of this history's
    // per-bin totals over the tally's bins. Written by the `PerHistory`
    // history-end flush only, with a plain add (each thread owns its row, no
    // atomics); the host folds the rows into the per-history aggregate moments
    // the convergence targets are defined on. A size-1 dummy in the other
    // variance modes (the per-source paths derive the same totals host-side
    // from `src_acc`).
    pub hist_total: Box<[f64]>,
    // Batch-free per-history variance spill. Per-history
    // overflow list for a history touching MORE than `PERHIST_K` distinct
    // bins: each thread owns the slice `[pos * spill_cap ..
    // + spill_cap)` (no cross-thread access, so no atomics). `spill_bin`
    // holds the flat `tally_out` bin index, `spill_val` its running
    // per-history total. Both are size-1 dummies (never indexed) when
    // `per_history_var` is false or `spill_cap == 0`.
    pub spill_bin: Box<[u32]>,
    pub spill_val: Box<[f64]>,
    // Per-source variance (fissile). `source_idx[i]` is the
    // index (within the launch chunk of ORIGINAL source neutrons) of the source
    // neutron thread `i` descends from: identity `i` for a source launch, the
    // banked parent's index for a fission-generation launch. When
    // `per_source_var`, a history flushes its per-bin totals into
    // `src_acc[source_idx[i] * total_bins + bin]` (fixed-point sum, atomic:
    // progeny of one source can race the same slot) INSTEAD of the per-history
    // sum/sum_sq flush -- so a source's contributions accumulate across the
    // source + every generation launch before being squared at finalize.
    // `bank.source_idx[slot]` records the originating source index of each
    // banked fission progeny so the next generation inherits it (sized to the
    // bank capacity, like `bank.u32s`). `source_idx` / `src_acc` are size-1
    // dummies when `per_source_var` is false.
    pub source_idx: Box<[u32]>,
    pub src_acc: Box<[Atomic<u64>]>,
}

/// Histories that ended in no cell.
#[derive(CubeType, CubeLaunch)]
pub struct Lost {
    // Lost-particle diagnostics. `count` is a single-element
    // u64 atomic counting every history that ended in no cell; `f64s` keeps
    // the first `f64s.len() / LOST_F64_STRIDE` records for the host to turn
    // into `LostParticle` diagnostics. The host enforces `max_lost_particles`
    // from the counter, so a gap in the geometry aborts the GPU run exactly as
    // it aborts the CPU run instead of returning a quietly truncated tally.
    pub count: Box<[Atomic<u64>]>,
    pub f64s: Box<[f64]>,
}

/// Each thread's paused history, when the launch is resumable.
#[derive(CubeType, CubeLaunch)]
pub struct Paused {
    pub f64s: Box<[f64]>,
    pub u32s: Box<[u32]>,
}

/// How many buffers of a kernel are [`Ends`], [`Scores`], [`Lost`] and
/// [`Paused`].
pub(crate) const OUTPUT_BINDINGS: u32 = 3 + 6 + 2 + 2;

/// The buffers a launch writes, zeroed or left for the kernel to fill, and the
/// source index each history scores under.
pub(crate) struct OutputBuffers {
    pub(crate) alive: Buffer,
    pub(crate) n_steps: Buffer,
    pub(crate) final_energy: Buffer,
    /// `PerStep`: one word per bin. `PerHistory`: [`PER_HISTORY_WORDS`] blocks
    /// of them. Unused in the per-source modes.
    pub(crate) tally_out: Buffer,
    pub(crate) hist_total: Buffer,
    pub(crate) spill_bin: Buffer,
    pub(crate) spill_val: Buffer,
    pub(crate) source_idx: Buffer,
    pub(crate) src_acc: Buffer,
    pub(crate) lost_count: Buffer,
    pub(crate) lost_f64: Buffer,
    /// Bins a history can touch beyond the kernel's registers, the kernel's
    /// stride into `spill_*`.
    pub(crate) spill_cap: u32,
}

impl OutputBuffers {
    pub(crate) fn new(
        client: &Client,
        n: usize,
        tallies: &TalliesPack,
        max_steps: u32,
        variance: TallyVarianceMode<'_>,
    ) -> Self {
        let bins = tallies.total_out_len() as usize;
        let n_tallies = tallies.n_tallies() as usize;
        // A direct score goes straight to `src_acc`: nothing to spill.
        let spill_cap = if variance.mesh_direct() {
            0
        } else {
            per_history_spill_cap(bins, max_steps, n_tallies)
        };
        let spill_len = if variance.per_history() {
            n.saturating_mul(spill_cap)
        } else {
            1
        };
        let (tally_words, histories_totalled) = match variance {
            TallyVarianceMode::PerStep => (bins, 0),
            TallyVarianceMode::PerHistory => (bins * PER_HISTORY_WORDS, n),
            TallyVarianceMode::PerSource { .. } | TallyVarianceMode::PerSourceDirect { .. } => {
                (1, 0)
            }
        };
        let (source_words, source_idx) = match variance {
            TallyVarianceMode::PerSource {
                chunk_sources,
                total_bins,
                source_idx,
            }
            | TallyVarianceMode::PerSourceDirect {
                chunk_sources,
                total_bins,
                source_idx,
            } => (
                (chunk_sources as usize).saturating_mul(total_bins as usize),
                source_idx.map_or_else(|| (0..n as u32).collect(), <[u32]>::to_vec),
            ),
            TallyVarianceMode::PerStep | TallyVarianceMode::PerHistory => (1, vec![0]),
        };
        OutputBuffers {
            alive: Buffer::uninit::<u32>(client, n),
            n_steps: Buffer::uninit::<u32>(client, n),
            final_energy: Buffer::uninit::<f64>(client, n),
            tally_out: Buffer::zeroed::<u64>(client, tally_words),
            hist_total: Buffer::zeroed::<f64>(client, histories_totalled * n_tallies),
            // Not zeroed: the upload dominated large tallies, and the kernel
            // reads only the slots it wrote.
            spill_bin: Buffer::uninit::<u32>(client, spill_len),
            spill_val: Buffer::uninit::<f64>(client, spill_len),
            source_idx: Buffer::of(client, &source_idx),
            src_acc: Buffer::zeroed::<u64>(client, source_words),
            lost_count: Buffer::zeroed::<u64>(client, 1),
            lost_f64: Buffer::zeroed::<f64>(client, LOST_RECORD_CAPACITY * LOST_F64_STRIDE),
            spill_cap: spill_cap as u32,
        }
    }

    pub(crate) fn ends(&self) -> EndsLaunch {
        EndsLaunch::new(
            self.alive.arg(),
            self.n_steps.arg(),
            self.final_energy.arg(),
        )
    }

    pub(crate) fn scores(&self) -> ScoresLaunch {
        ScoresLaunch::new(
            self.tally_out.arg(),
            self.hist_total.arg(),
            self.spill_bin.arg(),
            self.spill_val.arg(),
            self.source_idx.arg(),
            self.src_acc.arg(),
        )
    }

    pub(crate) fn lost(&self) -> LostLaunch {
        LostLaunch::new(self.lost_count.arg(), self.lost_f64.arg())
    }

    pub(crate) fn read(
        &self,
        client: &Client,
        tallies: &TalliesPack,
        variance: TallyVarianceMode<'_>,
    ) -> LaunchResult {
        let bins = tallies.total_out_len() as usize;
        let totalled = matches!(variance, TallyVarianceMode::PerHistory);
        let mut tally_outputs = Vec::new();
        let mut tally_sum_sq = Vec::new();
        let mut src_acc = Vec::new();
        if variance.uses_src_acc() {
            src_acc = self.src_acc.read(client);
        } else {
            let words: Vec<u64> = self.tally_out.read(client);
            tally_outputs = unpack_tally_outputs(&words[..bins.max(1)], tallies);
            if totalled {
                tally_sum_sq =
                    unpack_sum_sq(&words[bins..bins * 2], &words[bins * 2..bins * 3], tallies);
            }
        }
        LaunchResult {
            alive: self.alive.read(client),
            n_steps: self.n_steps.read(client),
            final_energies: self.final_energy.read(client),
            tally_outputs,
            tally_sum_sq,
            hist_tally_total: if totalled {
                self.hist_total.read(client)
            } else {
                Vec::new()
            },
            src_acc,
            lost: LostParticleResult::from_device(
                self.lost_count.read::<u64>(client)[0],
                &self.lost_f64.read::<f64>(client),
            ),
        }
    }
}

/// The dispatches that make up one launch.
///
/// Each takes a slice of the histories, sized to finish well inside the
/// driver's watchdog ([`DispatchSlices`]). Under weight windows no slice is
/// small enough, since one history alone may fly for longer: there each is
/// limited in steps instead, and a [`Relay`] hands its paused histories to the
/// next. Every history does what it would in one dispatch, so neither changes
/// the result.
pub(crate) struct Dispatches<'a> {
    client: &'a Client,
    walk: Walk<'a>,
    layout: &'static PausedLayout,
    pub(crate) paused: PausedState,
}

enum Walk<'a> {
    Slices(DispatchSlices<'a>),
    Relay(Relay),
}

/// One dispatch, from [`Dispatches::next`] until [`Dispatches::finish`].
pub(crate) struct Dispatch {
    /// The kernel's `launch_range`.
    pub(crate) range: Buffer,
    threads: usize,
    started: Instant,
}

impl Dispatch {
    pub(crate) fn groups(&self, workgroup_size: u32) -> CubeCount {
        CubeCount::Static((self.threads as u32).div_ceil(workgroup_size), 1, 1)
    }
}

impl<'a> Dispatches<'a> {
    /// A launch of `n` histories, of the kernel whose learned slice size is
    /// `learned`. `resumable` when its histories can be paused.
    pub(crate) fn new(
        client: &'a Client,
        learned: &'a AtomicUsize,
        layout: &'static PausedLayout,
        n: usize,
        resumable: bool,
    ) -> Self {
        let (walk, threads) = if resumable {
            let relay = Relay::new(n);
            let threads = relay.threads();
            (Walk::Relay(relay), threads)
        } else {
            (Walk::Slices(DispatchSlices::new(learned, n)), 0)
        };
        Dispatches {
            client,
            walk,
            layout,
            paused: PausedState::new(client, layout, threads),
        }
    }

    /// The next dispatch to launch, or `None` when the launch is done.
    pub(crate) fn next(&mut self) -> Option<Dispatch> {
        let (range, threads) = match &mut self.walk {
            Walk::Slices(slices) => {
                let (start, end) = slices.next_range()?;
                (vec![start as u32, end as u32], end - start)
            }
            Walk::Relay(relay) => (relay.next_dispatch()?, relay.threads()),
        };
        Some(Dispatch {
            range: Buffer::of(self.client, &range),
            threads,
            started: Instant::now(),
        })
    }

    /// Wait for `dispatch` and size the next one from the time it took.
    pub(crate) fn finish(&mut self, dispatch: &Dispatch) {
        let _ = pollster::block_on(self.client.sync());
        let elapsed = dispatch.started.elapsed();
        match &mut self.walk {
            Walk::Slices(slices) => slices.record(dispatch.threads, elapsed),
            Walk::Relay(relay) => {
                relay.record(elapsed, &dispatch.range.read::<u32>(self.client));
                self.paused.share(self.client, self.layout, relay);
            }
        }
    }
}
