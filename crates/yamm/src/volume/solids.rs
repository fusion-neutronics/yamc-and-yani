//! Tet-mesh solids that share surfaces.
//!
//! A solid whose surface is refined to mesh it has to share that refinement
//! with the solids it touches, or their tets do not meet. So the surface is
//! refined for all of them at once: when one solid cannot be meshed over it,
//! or two sides of a shared surface come out differently, the shared surface
//! is refined further and the solids it changed are meshed again.

use super::conform::{boundary_faces, make_conformal, ConformStats, SolidTets};
use super::dethash::{HashMap, HashSet};
use super::types::BoundaryRecoveryStats;
use super::*;

/// A solid, as the triangles bounding it and what fills it.
#[derive(Clone, Debug)]
pub struct Solid {
    /// Indices of the triangles bounding it.
    pub surface: Vec<usize>,
    pub fill: Fill,
}

/// What fills a [`Solid`].
#[derive(Clone, Debug)]
pub enum Fill {
    /// To be meshed, with this target edge length.
    ToMesh(f64),
    /// Tets it already has.
    Meshed(Vec<[usize; 4]>),
}

/// What [`mesh_solids`] returns.
#[derive(Clone, Debug)]
pub struct SolidsOutput {
    /// The input vertices, then those added.
    pub vertices: Vec<[f64; 3]>,
    /// The surface, refined to match the tets.
    pub triangles: Vec<[usize; 3]>,
    /// The input triangle each of `triangles` is part of.
    pub parent: Vec<usize>,
    /// The tets of each solid. Their vertices are their own, apart from the
    /// surface's.
    pub tets: Vec<Vec<[usize; 4]>>,
    /// What making the solids conformal repaired.
    pub conform: ConformStats,
    /// Triangles of the surface that are not a face of the tets of every solid
    /// they bound.
    pub unmatched: usize,
}

/// The vertices the triangles `own` use, in order, and those triangles over
/// them.
pub(super) fn localise(tris: &[[usize; 3]], own: &[usize]) -> (Vec<usize>, Vec<[usize; 3]>) {
    let mut used: Vec<usize> = own.iter().flat_map(|&t| tris[t]).collect();
    used.sort_unstable();
    used.dedup();
    let at: HashMap<usize, usize> = used.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let local = own.iter().map(|&t| tris[t].map(|v| at[&v])).collect();
    (used, local)
}

/// How far the surface is refined for one solid. Mesh improvement copes with
/// most coarse surfaces, and refining every solid's costs some that were fine.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Level {
    /// Only its coarse triangles are split ([`refine_boundary`]).
    Coarse,
    /// All its long edges are split. Segments the carve fails to recover are
    /// mostly long, thin triangles (the sides of a cylinder, meshed as slivers
    /// its whole length), which the first level leaves alone.
    LongEdges,
    /// It is split until a Delaunay mesh contains it, which leaves nothing to
    /// recover.
    Conforming,
}

impl Level {
    fn next(self) -> Option<Self> {
        match self {
            Level::Coarse => Some(Level::LongEdges),
            Level::LongEdges => Some(Level::Conforming),
            Level::Conforming => None,
        }
    }
}

/// One solid meshed over its surface: `boundary ++ interior` points.
#[derive(Clone)]
struct Mesh {
    points: Vec<[f64; 3]>,
    n_boundary: usize,
    tets: Vec<[usize; 4]>,
    recovery: BoundaryRecoveryStats,
}

/// A refinement of a [`Shared`] surface, with the input triangle each of its
/// triangles is part of.
#[derive(Clone, PartialEq)]
struct Refined {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    parent: Vec<usize>,
}

/// The latest attempt at a solid: the surface it was over, and its mesh if
/// that worked.
struct Attempt {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    carve: Carve,
    mesh: Option<Mesh>,
}

/// How a solid's tets are cut from the Delaunay mesh of its points.
///
/// The clip leaves out flat tets that lie on a facet, and so can present its
/// other diagonal, which the solid beyond it does not share. The carve keeps
/// every triangle, which the clip is only better than where it fails.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Carve {
    /// If the clip's result is inexact.
    IfNeeded,
    /// Before trying the clip.
    First,
    /// Only, from points that leave the surface's triangles whole.
    Only,
}

/// Solids to mesh over one shared surface.
struct Shared<'a> {
    vertices: &'a [[f64; 3]],
    triangles: &'a [[usize; 3]],
    /// Each triangle's surface: edges are only flipped within one.
    labels: &'a [usize],
    /// Each solid's triangles and target edge length.
    solids: Vec<(&'a [usize], f64)>,
    /// Which of the solids each triangle bounds.
    bounds: Vec<Vec<usize>>,
    level: Vec<Level>,
    /// Triangles whose long edges are split whatever their solids' level, and
    /// the share of their target edge length they are split to.
    split: Vec<Option<f64>>,
    /// Whether the triangles that did not match have been split finer. Once
    /// is often enough, and more adds more tets than conforming does.
    finer: bool,
    /// Solids whose tets have to present the triangles of a shared surface as
    /// they are, not another way of cutting its flat parts.
    exact: Vec<bool>,
    attempts: Vec<Option<Attempt>>,
    /// Why each solid was first refused.
    refused: Vec<Option<MesherError>>,
    /// The last surface made to conform, with the one it was refined from and
    /// the solids it conforms on: the next goes on from it if it can.
    conformed: Option<(Refined, Vec<bool>, Refined)>,
}

impl<'a> Shared<'a> {
    fn new(
        vertices: &'a [[f64; 3]],
        triangles: &'a [[usize; 3]],
        labels: &'a [usize],
        solids: Vec<(&'a [usize], f64)>,
    ) -> Self {
        let mut bounds = vec![Vec::new(); triangles.len()];
        for (s, (own, _)) in solids.iter().enumerate() {
            for &t in *own {
                bounds[t].push(s);
            }
        }
        let n = solids.len();
        Self {
            vertices,
            triangles,
            labels,
            solids,
            bounds,
            level: vec![Level::Coarse; n],
            split: vec![None; triangles.len()],
            finer: false,
            exact: vec![false; n],
            attempts: (0..n).map(|_| None).collect(),
            refused: vec![None; n],
            conformed: None,
        }
    }

    /// Each solid's triangles in a refinement of the surface.
    fn owned(&self, parent: &[usize]) -> Vec<Vec<usize>> {
        let mut own = vec![Vec::new(); self.solids.len()];
        for (t, &p) in parent.iter().enumerate() {
            for &s in &self.bounds[p] {
                own[s].push(t);
            }
        }
        own
    }

    /// The surface with its long edges split as every solid's level asks, the
    /// finest target winning.
    fn split_long_edges(&self) -> Refined {
        let finest = |b: &Vec<usize>| {
            b.iter()
                .map(|&s| self.solids[s].1)
                .fold(f64::INFINITY, f64::min)
        };
        let targets: Vec<f64> = self
            .bounds
            .iter()
            .zip(&self.split)
            .map(|(b, share)| finest(b) * share.unwrap_or(1.0))
            .collect();
        let (vertices, triangles, parent) = refine_boundary_where(
            |t| {
                let split = self.split[t].is_some()
                    || self.bounds[t]
                        .iter()
                        .any(|&s| self.level[s] == Level::LongEdges);
                if split {
                    1.0
                } else {
                    COARSE
                }
            },
            self.vertices,
            self.triangles,
            &targets,
            self.labels,
        );
        Refined {
            vertices,
            triangles,
            parent,
        }
    }

    /// The surface refined to every solid's level, or `None` if it does not
    /// come to conform.
    fn refine(&mut self) -> Option<Refined> {
        let base = self.split_long_edges();
        let conform: Vec<bool> = self.level.iter().map(|&l| l == Level::Conforming).collect();
        if !conform.contains(&true) {
            return Some(base);
        }
        let from = match self.conformed.take() {
            Some((b, on, last)) if b == base && on.iter().zip(&conform).all(|(a, b)| a <= b) => {
                last
            }
            _ => base.clone(),
        };
        let owned = self.owned(&from.parent);
        let solids: Vec<&[usize]> = owned
            .iter()
            .zip(&conform)
            .filter_map(|(own, &c)| c.then_some(own.as_slice()))
            .collect();
        let labels: Vec<usize> = from.parent.iter().map(|&p| self.labels[p]).collect();
        let (vertices, triangles, pieces) = conforming_surface::conforming_surface(
            &from.vertices,
            &from.triangles,
            &labels,
            &solids,
        )?;
        let refined = Refined {
            vertices,
            triangles,
            parent: pieces.into_iter().map(|p| from.parent[p]).collect(),
        };
        self.conformed = Some((base, conform, refined.clone()));
        Some(refined)
    }

    /// Mesh every solid, refining the surface until they all can be. `None`
    /// when one cannot, which `refused` says why.
    fn mesh(&mut self) -> Option<Refined> {
        loop {
            let refined = self.refine()?;
            let mut again = false;
            for (s, own) in self.owned(&refined.parent).iter().enumerate() {
                let (used, triangles) = localise(&refined.triangles, own);
                let vertices: Vec<[f64; 3]> = used.iter().map(|&v| refined.vertices[v]).collect();
                let carve = match self.level[s] {
                    Level::Conforming => Carve::Only,
                    _ if self.exact[s] => Carve::First,
                    _ => Carve::IfNeeded,
                };
                let tried = self.attempts[s].as_ref().is_some_and(|a| {
                    a.carve == carve && a.vertices == vertices && a.triangles == triangles
                });
                if !tried {
                    let mesh = mesh_over(&vertices, &triangles, self.solids[s].1, carve);
                    if let Err(e) = &mesh {
                        crate::progress!("    [vol] refused at {:?}: {e}", self.level[s]);
                        self.refused[s].get_or_insert_with(|| e.clone());
                    }
                    self.attempts[s] = Some(Attempt {
                        vertices,
                        triangles,
                        carve,
                        mesh: mesh.ok(),
                    });
                }
                if self.attempts[s].as_ref().is_some_and(|a| a.mesh.is_none()) {
                    self.level[s] = self.level[s].next()?;
                    again = true;
                }
            }
            if !again {
                return Some(refined);
            }
        }
    }

    /// The meshes, once [`Self::mesh`] has made them all.
    fn meshes(&self) -> Vec<&Mesh> {
        self.attempts
            .iter()
            .map(|a| a.as_ref().and_then(|a| a.mesh.as_ref()).expect("meshed"))
            .collect()
    }

    /// Refine the surfaces whose tets do not match these triangles: first
    /// splitting the long edges that mesh improvement splits its own way on
    /// each side, and keeping both to the triangles they share, then splitting
    /// the triangles themselves finer, then until it conforms on both. False
    /// if that is all done.
    fn refine_between(&mut self, unmatched: &[usize]) -> bool {
        let between: HashSet<Vec<usize>> =
            unmatched.iter().map(|&t| self.bounds[t].clone()).collect();
        let before = self.split_long_edges().triangles.len();
        for (split, bounds) in self.split.iter_mut().zip(&self.bounds) {
            if split.is_none() && between.contains(bounds) {
                *split = Some(1.0);
            }
        }
        let mut more = self.split_long_edges().triangles.len() > before;
        for &s in between.iter().flatten() {
            more |= !self.exact[s];
            self.exact[s] = true;
        }
        let conforming = |s: &usize| self.level[*s] == Level::Conforming;
        if !more && !self.finer && !between.iter().flatten().any(conforming) {
            self.finer = true;
            for &t in &unmatched.iter().copied().collect::<HashSet<usize>>() {
                self.split[t] = self.split[t].map(|share| share / 2.0);
            }
            more = true;
        }
        if !more {
            for &s in between.iter().flatten() {
                more |= self.level[s] != Level::Conforming;
                self.level[s] = Level::Conforming;
            }
        }
        more
    }
}

/// Mesh one solid over a surface, refusing tets that do not match it.
fn mesh_over(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    target_edge_length: f64,
    carve: Carve,
) -> Result<Mesh> {
    let input = VolumeInputRef {
        boundary_vertices: vertices,
        boundary_triangles: triangles,
        target_edge_length,
    };
    let interior =
        bcc::generate_bcc_interior_points(vertices, triangles, target_edge_length, BCC_CLEARANCE);
    let mut carve_note = None;
    let mut carved = |interior: &[[f64; 3]]| {
        let points = [vertices, interior].concat();
        mesh_volume_conforming(&input, &points, vertices.len(), &mut carve_note)
    };
    let output = match carve {
        Carve::Only => {
            let interior = conforming_surface::compatible_interior(vertices, triangles, interior);
            // The surface alone is known to conform, if they do not all fit.
            let output = carved(&interior).or_else(|| carved(&[]));
            output.ok_or_else(|| {
                let note = carve_note.take().unwrap_or_default();
                MesherError::MeshingFailed(format!("the conforming carve failed ({note})"))
            })?
        }
        Carve::First => match carved(&interior) {
            Some(output) => output,
            None => mesh_volume_delaunay(&input, interior, &mut carve_note)?,
        },
        Carve::IfNeeded => mesh_volume_delaunay(&input, interior, &mut carve_note)?,
    };
    let points = output.all_vertices(vertices);

    // Every face bounding the tets must lie on the boundary. What is left when
    // the carve cannot recover it, the legacy clip or a carve over partly
    // recovered facets, has faces inside the volume or cut across facets:
    // transport meets a surface the tets do not present, and the conformal
    // repair between solids cannot close it.
    let (off, bounding) = faces_off_boundary(&points, &output.tetrahedra, triangles);
    if off > 0 {
        let cause = match carve_note {
            Some(note) => format!("The conforming carve could not recover the surface ({note})"),
            // Recovered, so the faces are those of holes: flat tets that no
            // flip could take out were dropped (see `mesh_improve`).
            None => "The conforming carve recovered the surface, but tets of no volume that \
                     could not be flipped away were dropped, leaving holes"
                .into(),
        };
        return Err(MesherError::MeshingFailed(format!(
            "{off} of the {bounding} faces bounding this solid's tets lie off its surface, so \
             its tets are not conformal with it. {cause}, and refining its surface did not \
             help. Mesh this solid surface-only, or try another target_edge_length or a finer \
             surface mesh"
        )));
    }

    // Positive orientation, checked at the one point every path goes through:
    // a silently inverted mesh is not something to discover in a transport
    // run, and this is about 15 ns a tet.
    if let Some((idx, signed)) = output.first_non_positive_tet(vertices) {
        return Err(MesherError::MeshingFailed(format!(
            "tet {idx} of {} is not positively oriented (signed volume {signed:e}). \
             Every tet yamm emits must have positive signed volume: transport reads \
             face normals off a fixed face table that only points outward for \
             positively oriented tets, and an inverted tet makes the element walk \
             pick an entry face as its exit. This is a mesher bug",
            output.tetrahedra.len()
        )));
    }

    // The tets fill their boundary. The legacy clip's volume can differ from
    // the surface's by a lot (14.5% on a W7-X solid, 16.8% on GEOUNED FWTBM1),
    // and every tally normalised over such a mesh is wrong by as much.
    let filled = crate::utils::tet_mesh_volume(&points, &output.tetrahedra);
    let enclosed = boundary_enclosed_volume(vertices, triangles);
    if (filled - enclosed).abs() > FILL_REFUSAL * enclosed {
        return Err(MesherError::MeshingFailed(format!(
            "the tets fill {filled:.6e} of the {enclosed:.6e} their boundary encloses \
             ({:+.3}%): the conforming carve could not recover this solid's boundary \
             and the fallback mesh does not fill it. Its thin or nearly coplanar \
             features are the usual cause; a different target_edge_length, or a finer \
             surface mesh there, lets the carve succeed",
            (filled - enclosed) / enclosed * 100.0
        )));
    }
    Ok(Mesh {
        points,
        n_boundary: vertices.len(),
        tets: output.tetrahedra,
        recovery: output.boundary_recovery_stats,
    })
}

/// [`mesh_volume_ref`]: one solid, bounded by the whole surface.
pub(super) fn mesh_one(input: VolumeInputRef<'_>) -> Result<VolumeOutput> {
    let (vertices, triangles) = (input.boundary_vertices, input.boundary_triangles);
    check_input(&input)?;
    let own: Vec<usize> = (0..triangles.len()).collect();
    let labels = vec![0; triangles.len()];
    let solids = vec![(own.as_slice(), input.target_edge_length)];
    let mut shared = Shared::new(vertices, triangles, &labels, solids);
    let Some(mut refined) = shared.mesh() else {
        return Err(shared.refused[0]
            .take()
            .expect("refused before given up on"));
    };
    let mesh = shared.meshes()[0];
    // The vertices the refinement added come first among the extra ones.
    let all: Vec<usize> = (0..refined.triangles.len()).collect();
    let (used, _) = localise(&refined.triangles, &all);
    let n = refined.vertices.len();
    let tetrahedra = mesh
        .tets
        .iter()
        .map(|t| t.map(|v| used.get(v).copied().unwrap_or_else(|| n + v - used.len())))
        .collect();
    let mut extra = refined.vertices.split_off(vertices.len());
    extra.extend_from_slice(&mesh.points[mesh.n_boundary..]);
    Ok(VolumeOutput {
        interior_vertices: extra,
        tetrahedra,
        boundary_recovery_stats: mesh.recovery.clone(),
    })
}

/// Mesh the solids of a surface that have no tets yet, conformally with each
/// other, with those that do, and with the surface, which is refined to match.
///
/// `labels` gives each triangle's surface: no triangle returned spans two.
/// Solids share the triangles between them by index. An error names the solid
/// it is about by its index.
pub fn mesh_solids(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    labels: &[usize],
    solids: &[Solid],
) -> std::result::Result<SolidsOutput, (usize, MesherError)> {
    let to_mesh: Vec<(usize, &[usize], f64)> = solids
        .iter()
        .enumerate()
        .filter_map(|(s, solid)| match solid.fill {
            Fill::ToMesh(target) => Some((s, solid.surface.as_slice(), target)),
            Fill::Meshed(_) => None,
        })
        .collect();
    for &(s, own, target) in &to_mesh {
        let (used, local) = localise(triangles, own);
        let boundary: Vec<[f64; 3]> = used.iter().map(|&v| vertices[v]).collect();
        check_input(&VolumeInputRef {
            boundary_vertices: &boundary,
            boundary_triangles: &local,
            target_edge_length: target,
        })
        .map_err(|e| (s, e))?;
    }

    // The tets a solid already has are cut to match triangles that are split,
    // each on its own: so no edge of those is flipped.
    let whole = beside_tets(triangles, solids);
    let first = labels.iter().max().map_or(0, |m| m + 1);
    let split_labels: Vec<usize> = labels
        .iter()
        .enumerate()
        .map(|(t, &l)| if whole[t] { first + t } else { l })
        .collect();

    let mut shared = Shared::new(
        vertices,
        triangles,
        &split_labels,
        to_mesh.iter().map(|s| (s.1, s.2)).collect(),
    );
    let mut best: Option<SolidsOutput> = None;
    while let Some(refined) = shared.mesh() {
        let (output, unmatched) = assemble(
            &refined,
            triangles,
            labels,
            &whole,
            solids,
            &shared.meshes(),
        );
        crate::progress!("    [vol] {} triangles unmatched", output.unmatched);
        if best.as_ref().is_none_or(|b| output.unmatched < b.unmatched) {
            best = Some(output);
        }
        if unmatched.is_empty() || !shared.refine_between(&unmatched) {
            break;
        }
    }
    if let Some(best) = best {
        return Ok(best);
    }

    // No one surface suits them all, so each refines its own.
    shared.level.fill(Level::Coarse);
    shared.split.fill(None);
    let refined = shared.refine().expect("nothing has to conform");
    let own_labels: Vec<usize> = refined.parent.iter().map(|&p| split_labels[p]).collect();
    let mut meshes = Vec::new();
    for (own, &(s, _, target)) in shared.owned(&refined.parent).iter().zip(&to_mesh) {
        let solid = vec![(own.as_slice(), target)];
        let mut alone = Shared::new(&refined.vertices, &refined.triangles, &own_labels, solid);
        if alone.mesh().is_none() {
            return Err((
                s,
                alone.refused[0].take().expect("refused before given up on"),
            ));
        }
        meshes.push(alone.meshes()[0].clone());
    }
    let meshes: Vec<&Mesh> = meshes.iter().collect();
    Ok(assemble(&refined, triangles, labels, &whole, solids, &meshes).0)
}

/// Which triangles bound a solid that already has tets, or share an edge with
/// one that does.
fn beside_tets(triangles: &[[usize; 3]], solids: &[Solid]) -> Vec<bool> {
    let edges = |t: [usize; 3]| {
        [0, 1, 2].map(|k| {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            (a.min(b), a.max(b))
        })
    };
    let on: HashSet<(usize, usize)> = solids
        .iter()
        .filter(|s| matches!(s.fill, Fill::Meshed(_)))
        .flat_map(|s| s.surface.iter().flat_map(|&t| edges(triangles[t])))
        .collect();
    triangles
        .iter()
        .map(|&t| edges(t).iter().any(|e| on.contains(e)))
        .collect()
}

/// Put the solids' `meshes`, one for each to be meshed, over one set of
/// vertices and make them conformal. Also returns the input triangles
/// that some solid's tets do not match. The refinement of the triangles in `whole`
/// is left to the repair, which cuts the tets already there to match.
fn assemble(
    refined: &Refined,
    triangles: &[[usize; 3]],
    labels: &[usize],
    whole: &[bool],
    solids: &[Solid],
    meshes: &[&Mesh],
) -> (SolidsOutput, Vec<usize>) {
    // The surface to match, over the input's for the triangles in `whole`.
    let mut surface = Vec::with_capacity(refined.triangles.len());
    let mut origin = Vec::with_capacity(refined.triangles.len());
    let mut pieces: Vec<Vec<usize>> = vec![Vec::new(); triangles.len()];
    for (&t, &p) in refined.triangles.iter().zip(&refined.parent) {
        if whole[p] && !pieces[p].is_empty() {
            continue;
        }
        pieces[p].push(surface.len());
        surface.push(if whole[p] { triangles[p] } else { t });
        origin.push(p);
    }

    // Tet vertices are their own, apart from the surface's, and merged among
    // the solids by exact coordinates: a shared surface meets bit for bit.
    let mut vertices = refined.vertices.clone();
    let key = |p: [f64; 3]| p.map(|x| (x + 0.0).to_bits());
    let mut at: HashMap<[u64; 3], usize> = HashMap::default();
    for solid in solids {
        if let Fill::Meshed(tets) = &solid.fill {
            for &v in tets.iter().flatten() {
                at.entry(key(vertices[v])).or_insert(v);
            }
        }
    }
    let mut meshes = meshes.iter();
    let mut tets: Vec<Vec<[usize; 4]>> = Vec::with_capacity(solids.len());
    for solid in solids {
        tets.push(match &solid.fill {
            Fill::Meshed(tets) => tets.clone(),
            Fill::ToMesh(_) => {
                let mesh = meshes.next().expect("one mesh for each solid to mesh");
                let index: Vec<usize> = mesh
                    .points
                    .iter()
                    .map(|&p| {
                        *at.entry(key(p)).or_insert_with(|| {
                            vertices.push(p);
                            vertices.len() - 1
                        })
                    })
                    .collect();
                mesh.tets.iter().map(|t| t.map(|v| index[v])).collect()
            }
        });
    }

    // Repair the triangles bounding a solid, over the tets' vertices.
    let mut order: Vec<usize> = solids
        .iter()
        .flat_map(|s| s.surface.iter().flat_map(|&t| pieces[t].iter().copied()))
        .collect();
    order.sort_unstable();
    order.dedup();
    let position: HashMap<usize, usize> = order.iter().enumerate().map(|(k, &t)| (t, k)).collect();
    let before: Vec<[usize; 3]> = order
        .iter()
        // a surface vertex no tet uses keeps its own index
        .map(|&t| surface[t].map(|v| at.get(&key(vertices[v])).copied().unwrap_or(v)))
        .collect();
    let mut solid_tets: Vec<SolidTets> = solids
        .iter()
        .zip(tets)
        .map(|(solid, tets)| {
            let own = solid.surface.iter().flat_map(|&t| &pieces[t]);
            let surface: Vec<usize> = own.map(|t| position[t]).collect();
            SolidTets { tets, surface }
        })
        .collect();
    let mut repaired = before.clone();
    let mut from: Vec<usize> = (0..order.len()).collect();
    let face: Vec<usize> = order.iter().map(|&t| labels[origin[t]]).collect();
    let conform = make_conformal(
        &vertices,
        &mut repaired,
        &mut from,
        &mut solid_tets,
        Some(&face),
    );
    // Checked against the tets themselves: the repair can leave alone what it
    // does not count as a conflict.
    let unmatched: HashSet<usize> = solid_tets
        .par_iter()
        .flat_map_iter(|s| {
            let faces: HashSet<[usize; 3]> = boundary_faces(&s.tets).into_iter().collect();
            let bare = |&&t: &&usize| {
                let mut face = repaired[t];
                face.sort_unstable();
                !faces.contains(&face)
            };
            s.surface.iter().filter(bare).copied().collect::<Vec<_>>()
        })
        .collect();

    // Back to the surface's own vertices. A corner that is one of its parent's
    // is the parent's; in a flat patch it can be another triangle's.
    let mut own_vertex: HashMap<usize, usize> = HashMap::default();
    for (tet_corners, &t) in before.iter().zip(&order) {
        for (&v, &own) in tet_corners.iter().zip(&surface[t]) {
            own_vertex.entry(v).or_insert(own);
        }
    }
    let parents = unmatched.iter().map(|&t| origin[order[from[t]]]).collect();
    let mut out: Vec<Option<[usize; 3]>> = surface.iter().copied().map(Some).collect();
    for &t in &order {
        // gone if none of its patch's new triangles fell in it
        out[t] = None;
    }
    for (tri, &p) in repaired.iter().zip(&from) {
        let t = order[p];
        let tri = tri.map(|v| match before[p].iter().position(|&c| c == v) {
            Some(k) => surface[t][k],
            None => own_vertex.get(&v).copied().unwrap_or(v),
        });
        if out[t].is_none() {
            out[t] = Some(tri);
        } else {
            out.push(Some(tri));
            origin.push(origin[t]);
        }
    }
    let (triangles, parent): (Vec<_>, Vec<_>) = out
        .into_iter()
        .zip(origin.iter().copied())
        .filter_map(|(t, p)| Some((t?, p)))
        .unzip();
    (
        SolidsOutput {
            vertices,
            triangles,
            parent,
            tets: solid_tets.into_iter().map(|s| s.tets).collect(),
            conform,
            unmatched: unmatched.len(),
        },
        parents,
    )
}

#[cfg(test)]
mod tests {
    use super::super::common::tube;
    use super::*;

    type TwoSolids = (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>, [Vec<usize>; 2]);

    /// A pipe and the fluid in it, which shares the pipe's inner wall: of the
    /// eight triangles `tube` makes each facet, the third and fourth. The wall
    /// is labelled 1, the fluid's caps 2 and 3.
    fn pipe_and_fluid(inner: f64, outer: f64, length: f64, n: usize) -> TwoSolids {
        let (mut v, mut t) = tube(inner, outer, length, n);
        let pipe: Vec<usize> = (0..t.len()).collect();
        let on_wall = |i: &usize| matches!(i % 8, 2 | 3);
        let mut labels: Vec<usize> = pipe.iter().map(|i| on_wall(i) as usize).collect();
        let mut fluid: Vec<usize> = pipe.iter().copied().filter(on_wall).collect();
        for (label, ring, z) in [(2, n, 0.0), (3, 3 * n, length)] {
            for i in 0..n {
                fluid.push(t.len());
                t.push([ring + i, ring + (i + 1) % n, v.len()]);
                labels.push(label);
            }
            v.push([0.0, 0.0, z]);
        }
        (v, t, labels, [pipe, fluid])
    }

    /// The faces only one of `tets` has.
    fn outside(tets: &[[usize; 4]]) -> HashSet<[usize; 3]> {
        conform::boundary_faces(tets).into_iter().collect()
    }

    fn assert_matched(out: &SolidsOutput, labels: &[usize], expected: [f64; 2]) {
        assert_eq!(out.unmatched, 0);
        for (tets, expected) in out.tets.iter().zip(expected) {
            let filled = total_volume(&out.vertices, tets);
            assert!((filled - expected).abs() < 1e-9 * expected, "{filled}");
        }
        let wall = out.parent.iter().filter(|&&p| labels[p] == 1).count();
        let [pipe, fluid] = [0, 1].map(|s| outside(&out.tets[s]));
        assert_eq!(pipe.intersection(&fluid).count(), wall);
    }

    fn volumes(inner: f64, outer: f64, length: f64, n: usize) -> [f64; 2] {
        let polygon = |r: f64| {
            let n = n as f64;
            0.5 * n * r * r * (2.0 * std::f64::consts::PI / n).sin() * length
        };
        [polygon(outer) - polygon(inner), polygon(inner)]
    }

    /// The pipe is refined until it can be meshed, and the fluid is meshed
    /// over the same wall.
    #[test]
    fn a_thin_pipe_and_its_fluid_share_their_refined_wall() {
        let (v, t, labels, [pipe, fluid]) = pipe_and_fluid(0.9, 1.0, 12.0, 12);
        let solids = [pipe, fluid].map(|surface| Solid {
            surface,
            fill: Fill::ToMesh(3.0),
        });
        let out = mesh_solids(&v, &t, &labels, &solids).expect("both mesh");
        assert_matched(&out, &labels, volumes(0.9, 1.0, 12.0, 12));
    }

    /// Tets already there are cut to match a wall refined for a new solid.
    #[test]
    fn a_solid_meshed_later_matches_the_tets_already_there() {
        let (v, t, labels, [pipe, fluid]) = pipe_and_fluid(0.9, 1.0, 12.0, 12);
        let alone = [Solid {
            surface: fluid.clone(),
            fill: Fill::ToMesh(3.0),
        }];
        let first = mesh_solids(&v, &t, &labels, &alone).expect("fluid meshes");
        let own = |solid: &[usize]| -> Vec<usize> {
            (0..first.parent.len())
                .filter(|&i| solid.contains(&first.parent[i]))
                .collect()
        };
        let solids = [
            Solid {
                surface: own(&pipe),
                fill: Fill::ToMesh(3.0),
            },
            Solid {
                surface: own(&fluid),
                fill: Fill::Meshed(first.tets[0].clone()),
            },
        ];
        let labels: Vec<usize> = first.parent.iter().map(|&p| labels[p]).collect();
        let out =
            mesh_solids(&first.vertices, &first.triangles, &labels, &solids).expect("pipe meshes");
        assert_matched(&out, &labels, volumes(0.9, 1.0, 12.0, 12));
    }

    /// An error is about the solid that caused it.
    #[test]
    fn a_refused_solid_is_named() {
        let (v, t, labels, [pipe, fluid]) = pipe_and_fluid(0.9, 1.0, 2.0, 12);
        let solids = [(pipe, 1.0), (fluid, 1e-6)].map(|(surface, target)| Solid {
            surface,
            fill: Fill::ToMesh(target),
        });
        let (solid, error) = mesh_solids(&v, &t, &labels, &solids).expect_err("too fine");
        assert_eq!(solid, 1, "{error}");
    }
}
