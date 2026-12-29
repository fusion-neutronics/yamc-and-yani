//! What launching either transport kernel takes besides its own data tables:
//! typed device buffers, the geometry and tally uploads, the per-history
//! outputs and their read-back, and the dispatch loop.

use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use bytemuck::Pod;
use cubecl::prelude::CubeCount;
use cubecl::server::Handle;

use super::dispatch_slices::{DispatchSlices, PausedLayout, PausedState, Relay};
use super::geometry::bvh_cell_finding::build_and_flatten_bvh;
use super::geometry::cell_surfaces::cell_surface_lists;
use super::lost_particles::{LostParticleResult, LOST_F64_STRIDE, LOST_RECORD_CAPACITY};
use super::tallies::{unpack_sum_sq, TalliesPack, TallyVarianceMode, PER_HISTORY_WORDS};
use crate::neutron::transport::{per_history_spill_cap, unpack_tally_outputs};
use crate::neutron::transport_inputs::GeometryInputs;
use crate::{Client, GpuContext};

/// A device buffer and how many elements it holds. `launch!` declares the
/// length to the kernel, whose indexing is checked against it.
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

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn handle(&self) -> Handle {
        self.handle.clone()
    }
}

/// Declare a struct of [`Buffer`]s and an `upload` that fills each from the host
/// table named beside it, an expression in the arguments.
macro_rules! device_tables {
    ($(#[$attr:meta])* $vis:vis struct $name:ident($($arg:ident: $ty:ty),* $(,)?) {
        $($field:ident: $table:expr),* $(,)?
    }) => {
        $(#[$attr])*
        $vis struct $name {
            $($vis $field: $crate::common::launch::Buffer),*
        }

        impl $name {
            #[allow(clippy::too_many_arguments)]
            $vis fn upload(client: &$crate::Client, $($arg: $ty),*) -> Self {
                $name {
                    $($field: $crate::common::launch::Buffer::of(client, &$table)),*
                }
            }
        }
    };
}
pub(crate) use device_tables;

/// `ctx`'s client, idle and cleaned. It is shared by the whole process, and the
/// state back-to-back launches leave in it can corrupt results. Panics when the
/// adapter cannot bind the `buffers` read-only buffers `kernel` has: a driver
/// may alias bindings past its limit without a word, and the tallies would look
/// fine and be wrong.
pub(crate) fn idle_client(ctx: &GpuContext, kernel: &str, buffers: u32) -> Client {
    assert!(
        ctx.max_storage_buffers_per_stage >= buffers,
        "GPU adapter supports {} storage buffers per stage, but {kernel} needs {buffers}. \
         Adapter: {:?}",
        ctx.max_storage_buffers_per_stage,
        ctx.adapter_info(),
    );
    let client = ctx.client();
    let _ = pollster::block_on(client.sync());
    let _ = client.memory_cleanup();
    client
}

/// A [`GeometryInputs`] on the device, with the search structures the kernels
/// find cells and surfaces through.
pub(crate) struct GeometryBuffers {
    pub(crate) cell_aabbs: Buffer,
    pub(crate) cell_to_material: Buffer,
    pub(crate) bvh_aabbs: Buffer,
    pub(crate) bvh_meta: Buffer,
    pub(crate) bvh_prim_indices: Buffer,
    pub(crate) bvh_unbounded: Buffer,
    pub(crate) surface_types: Buffer,
    pub(crate) surface_params: Buffer,
    pub(crate) surface_boundaries: Buffer,
    pub(crate) region_program: Buffer,
    pub(crate) cell_surfaces: Buffer,
}

impl GeometryBuffers {
    pub(crate) fn new(client: &Client, geometry: &GeometryInputs) -> Self {
        let (mut bvh_aabbs, mut bvh_meta, bvh_prim_indices, bvh_unbounded) =
            build_and_flatten_bvh(&geometry.cell_aabbs);
        // The kernels take the node count from `bvh_aabbs`' length: one node
        // that holds no cell stands in for none.
        if bvh_aabbs.is_empty() {
            bvh_aabbs = vec![0.0; 6];
            bvh_meta = vec![0; 3];
        }
        let cell_surfaces = cell_surface_lists(
            &geometry.region_program,
            geometry.n_cells(),
            geometry.surface_types.len(),
        );
        GeometryBuffers {
            cell_aabbs: Buffer::of(client, &geometry.cell_aabbs),
            cell_to_material: Buffer::of(client, &geometry.cell_to_material),
            bvh_aabbs: Buffer::of(client, &bvh_aabbs),
            bvh_meta: Buffer::of(client, &bvh_meta),
            bvh_prim_indices: Buffer::of(client, &bvh_prim_indices),
            bvh_unbounded: Buffer::of(client, &bvh_unbounded),
            surface_types: Buffer::of(client, &geometry.surface_types),
            surface_params: Buffer::of(client, &geometry.surface_params),
            surface_boundaries: Buffer::of(client, &geometry.surface_boundaries),
            region_program: Buffer::of(client, &geometry.region_program),
            cell_surfaces: Buffer::of(client, &cell_surfaces),
        }
    }
}

device_tables! {
    /// What both kernels read of a [`TalliesPack`].
    pub(crate) struct TallyBuffers(tallies: &TalliesPack) {
        score_kinds: tallies.score_kinds,
        cell_to_bin: tallies.cell_to_bin,
        n_cells: tallies.n_cells_per_tally,
        edges_offsets: tallies.edges_offsets,
        n_bins: tallies.n_bins_per_tally,
        log_edges: tallies.log_edges,
        out_offsets: tallies.out_offsets,
        score_data: tallies.score_data,
        fixed_point_scales: tallies.fixed_point_scales,
        is_collision: tallies.is_collision,
        n_mesh: tallies.n_mesh_per_tally,
        mesh_kind: tallies.mesh_kind,
        mesh_params_offsets: tallies.mesh_params_offsets,
        mesh_params: tallies.mesh_params,
        efunc_offsets: tallies.efunc_offsets,
        efunc_params: tallies.efunc_params,
        surface_to_bin: tallies.surface_to_bin,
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
