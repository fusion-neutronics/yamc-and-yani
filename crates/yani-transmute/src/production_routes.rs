//! Where a product came from: the routes from what a material started with to
//! the product, each with exactly what it contributed.
//!
//! The Bateman system is linear, so an inventory is a sum over walks through
//! the transmutation graph. Each walk is a linear chain: its positions are the
//! nuclides it passes through, each removed at that nuclide's full rate and
//! fed only by the position before it (Cetnar, Ann. Nucl. Energy 33 (2006)
//! 640). Solving that chain through every step of the schedule gives what the
//! walk contributed, burnup, branching and decay during the steps included.
//! Nothing is approximated but the solver's own rounding, so the routes of a
//! product sum to what the solve made of it, and a route's share is a share of
//! the inventory rather than of a first-order estimate.
//!
//! A loop in the graph makes the walks infinite, so the search needs a rule
//! for stopping, and a fixed depth is the wrong rule: one reaction explains
//! W185 in a tungsten foil and four are too few for what sequential charged
//! particles make. Instead every edge carries a bound on the share of its
//! parent's outflow it can take, and every node the best product of those
//! bounds over its walks to the product. A walk whose outflow times that is
//! under the cutoff cannot lead to a route above it, and is not extended. The
//! cutoff starts at 1% of what was produced and falls tenfold until the routes
//! explain 99.9% of it, so the depth follows the physics.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use yani::matrix::{decay_particle_products, light_particle_products};
use yani::{cram48_chain_link, cram48_sparse, ChainNuclide, ChainPoles, EdgeRates};

/// The share of what was produced that the routes must explain before the
/// cutoff stops falling.
const EXPLAINED: f64 = 0.999;

/// The first and last cutoff, as powers of ten of what was produced: no route
/// under a billionth of the product is listed.
const CUTOFF_EXPONENTS: std::ops::RangeInclusive<i32> = 2..=9;

/// The most chain positions solved, each counted once per step, before the
/// search stops with what it has: a few seconds at worst.
const MAX_WORK: usize = 10_000_000;

/// The longest route followed.
const MAX_LENGTH: usize = 64;

/// One way a product was made, and how much of it arrived this way.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductionRoute {
    /// `(parent, kind, target)` per step, from a nuclide the material started
    /// with to the product, visiting no nuclide twice. `kind` is the chain's
    /// own spelling: `"(n,2n)"` for a reaction and `"it"` or `"beta-"` for a
    /// decay. A light particle a reaction or decay emits has that reaction's
    /// or decay's kind, so `("U238", "alpha", "He4")`.
    pub steps: Vec<(String, String, String)>,
    /// Atoms per barn-cm of the product present at the end of the step that
    /// arrived this way, those that went round loops on the way included: an
    /// atom that went A, B, A, C to the product arrived by A, C.
    pub density: f64,
    /// `density` as a share of [`ProductionRoutes::produced`].
    pub share: f64,
    /// The share of `density` that went round at least one loop on the way.
    pub looped: f64,
}

impl ProductionRoute {
    /// The route as the published pathway tables write it, e.g.
    /// `"W186(n,2n)W185_m1(IT)W185"`.
    ///
    /// Decay kinds are upper-cased in that convention and reaction kinds are
    /// not, which is the only reason this is not `format!` at the call site.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for (i, (parent, kind, target)) in self.steps.iter().enumerate() {
            if i == 0 {
                out.push_str(parent);
            }
            if kind.starts_with('(') {
                out.push_str(kind);
            } else {
                out.push('(');
                out.push_str(&kind.to_uppercase());
                out.push(')');
            }
            out.push_str(target);
        }
        out
    }
}

/// Where one product of one material came from, at the end of one step.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductionRoutes {
    /// The routes, largest first: every one contributing at least a
    /// billionth of `produced`, down to the smallest needed to explain 99.9%
    /// of it.
    pub routes: Vec<ProductionRoute>,
    /// Atoms per barn-cm of the product present at the end of the step that
    /// the material did not start with: the inventory, less what is left of
    /// the product's initial atoms, those that left and came back included.
    pub produced: f64,
    /// The share of `produced` the routes account for. Short of one by what
    /// fission made (no route follows a fission yield), by transfers between
    /// materials, and by routes too small to list.
    pub explained: f64,
}

/// One step of the schedule, as the routes see it: its length, and what the
/// solve drove over it.
pub(crate) struct Step<'a> {
    pub dt: f64,
    /// Per parent and reaction kind, the rate into each target [1/s].
    pub edges: &'a EdgeRates,
    /// Per nuclide, the rate reactions removed it at [1/s].
    pub losses: &'a HashMap<String, f64>,
}

/// One edge of the graph: a decay, a reaction or a light particle.
struct Edge {
    kind: String,
    to: usize,
    /// Per step, the rate per atom of the parent [1/s].
    rate: Vec<f64>,
    /// The largest share of the parent's outflow the edge takes in any step.
    /// Above one only for a light particle emitted more than once.
    bound: f64,
}

/// The nuclides that can reach the product, with every edge between them.
/// Consecutive steps with the same rates are one step, which is exact.
struct Graph {
    /// Node names; the product is node 0.
    names: Vec<String>,
    /// Per node, per step, the rate it is removed at [1/s]: decay and every
    /// reaction, less any reaction back into itself.
    removal: Vec<Vec<f64>>,
    /// Per node, its edges, in node order then kind.
    out: Vec<Vec<Edge>>,
    dt: Vec<f64>,
}

impl Graph {
    fn new(
        chain: &HashMap<String, ChainNuclide>,
        initial: &HashMap<String, f64>,
        steps: &[Step<'_>],
        product: &str,
    ) -> Self {
        let mut merged: Vec<(f64, &EdgeRates, &HashMap<String, f64>)> = Vec::new();
        for s in steps.iter().filter(|s| s.dt > 0.0) {
            match merged.last_mut() {
                Some(last) if last.1 == s.edges && last.2 == s.losses => last.0 += s.dt,
                _ => merged.push((s.dt, s.edges, s.losses)),
            }
        }
        let decay_constant = |name: &str| {
            chain
                .get(name)
                .and_then(|n| n.half_life)
                .filter(|&t| t > 0.0)
                .map_or(0.0, |t| std::f64::consts::LN_2 / t)
        };

        // Every edge, by parent, as (target, kind, step, rate); a decay is in
        // every step.
        type Rated<'a> = (&'a str, &'a str, Option<usize>, f64);
        let mut edges: HashMap<&str, Vec<Rated<'_>>> = HashMap::new();
        for (name, nuc) in chain {
            let lambda = decay_constant(name);
            if lambda == 0.0 {
                continue;
            }
            for d in nuc.decays.iter().filter(|d| d.branching > 0.0) {
                let residual = d.produced_target(name).map(|t| (t, 1.0));
                for (target, count) in residual.into_iter().chain(decay_particle_products(&d.kind))
                {
                    let rate = lambda * d.branching * count;
                    edges
                        .entry(name)
                        .or_default()
                        .push((target, &d.kind, None, rate));
                }
            }
        }
        for (k, (_, rates, _)) in merged.iter().enumerate() {
            for (parent, kinds) in rates.iter() {
                let list = edges.entry(parent).or_default();
                for (kind, targets) in kinds {
                    for (target, rate) in targets {
                        if let Some(target) = target.as_deref()
                            && target != parent
                            && *rate > 0.0
                        {
                            list.push((target, kind, Some(k), *rate));
                        }
                    }
                    let total: f64 = targets.iter().map(|(_, r)| r).sum();
                    if total > 0.0 {
                        for (particle, count) in light_particle_products(kind) {
                            list.push((particle, kind, Some(k), count * total));
                        }
                    }
                }
            }
        }

        // The nuclides on a walk from the initial composition to the product:
        // those the initial nuclides reach that reach the product.
        let mut ahead: HashSet<&str> = initial
            .iter()
            .filter(|&(_, &n)| n > 0.0)
            .map(|(name, _)| name.as_str())
            .collect();
        let mut queue: VecDeque<&str> = ahead.iter().copied().collect();
        while let Some(name) = queue.pop_front() {
            for &(target, ..) in edges.get(name).into_iter().flatten() {
                if ahead.insert(target) {
                    queue.push_back(target);
                }
            }
        }
        let mut feeders: HashMap<&str, Vec<&str>> = HashMap::new();
        for (&parent, list) in edges.iter().filter(|(p, _)| ahead.contains(*p)) {
            for &(target, ..) in list {
                feeders.entry(target).or_default().push(parent);
            }
        }
        let mut behind: HashSet<&str> = HashSet::from([product]);
        let mut queue = VecDeque::from([product]);
        while let Some(name) = queue.pop_front() {
            for &parent in feeders.get(name).into_iter().flatten() {
                if behind.insert(parent) {
                    queue.push_back(parent);
                }
            }
        }
        let mut names: Vec<&str> = behind.into_iter().filter(|&n| n != product).collect();
        names.sort_unstable();
        names.insert(0, product);
        let index: HashMap<&str, usize> = names.iter().enumerate().map(|(i, &n)| (n, i)).collect();

        let mut removal = Vec::with_capacity(names.len());
        let mut out = Vec::with_capacity(names.len());
        for &name in &names {
            let lambda = decay_constant(name);
            let r: Vec<f64> = merged
                .iter()
                .map(|(_, rates, losses)| {
                    // Summed in a fixed order, so every call gives the same bits.
                    let mut own: Vec<f64> = rates
                        .get(name)
                        .into_iter()
                        .flat_map(|kinds| kinds.values().flatten())
                        .filter(|(t, _)| t.as_deref() == Some(name))
                        .map(|(_, r)| *r)
                        .collect();
                    own.sort_by(f64::total_cmp);
                    let own: f64 = own.iter().sum();
                    (lambda + losses.get(name).copied().unwrap_or(0.0) - own).max(0.0)
                })
                .collect();
            let mut grouped: BTreeMap<(usize, &str), Vec<f64>> = BTreeMap::new();
            for &(target, kind, step, rate) in edges.get(name).into_iter().flatten() {
                let Some(&to) = index.get(target) else {
                    continue;
                };
                let sum = grouped
                    .entry((to, kind))
                    .or_insert_with(|| vec![0.0; merged.len()]);
                match step {
                    Some(k) => sum[k] += rate,
                    None => sum.iter_mut().for_each(|s| *s += rate),
                }
            }
            let node_out = grouped
                .into_iter()
                .map(|((to, kind), rate)| {
                    let bound = rate
                        .iter()
                        .zip(&r)
                        .filter(|&(&f, _)| f > 0.0)
                        .map(|(&f, &r)| if r > 0.0 { f / r } else { f64::INFINITY })
                        .fold(0.0, f64::max);
                    Edge {
                        kind: kind.to_string(),
                        to,
                        rate,
                        bound,
                    }
                })
                .filter(|e| e.bound > 0.0)
                .collect();
            removal.push(r);
            out.push(node_out);
        }
        Self {
            names: names.into_iter().map(str::to_string).collect(),
            removal,
            out,
            dt: merged.iter().map(|m| m.0).collect(),
        }
    }

    /// Per node, the most of what enters it that it can let out over the
    /// steps, `Σ removal dt` at most one: what enters a nuclide with a
    /// 12-year half-life during a week mostly stays there, however early it
    /// arrived.
    fn leaves(&self) -> Vec<f64> {
        self.removal
            .iter()
            .map(|r| {
                r.iter()
                    .zip(&self.dt)
                    .map(|(r, dt)| r * dt)
                    .sum::<f64>()
                    .min(1.0)
            })
            .collect()
    }

    /// Per node, the most any walk from it delivers to the product: per atom
    /// of its outflow, and per atom entering it. Infinite where a loop of
    /// light-particle multiplicities would make them unbounded.
    fn bounds(&self, leaves: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.names.len();
        let mut into: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (from, edges) in self.out.iter().enumerate() {
            for e in edges {
                into[e.to].push((from, e.bound));
            }
        }
        let mut per_outflow = vec![0.0; n];
        // An atom entering the product is delivered unless it leaves, and
        // what leaves comes back at most `per_outflow` times over.
        let entering = |v: usize, per_outflow: f64| {
            let through = if leaves[v] > 0.0 {
                leaves[v] * per_outflow
            } else {
                0.0
            };
            if v == 0 {
                1.0 + (through - leaves[v]).max(0.0)
            } else {
                through
            }
        };
        let mut per_entering: Vec<f64> = (0..n).map(|v| entering(v, 0.0)).collect();
        let mut updates = vec![0usize; n];
        let mut queue = VecDeque::from([0]);
        while let Some(w) = queue.pop_front() {
            for &(v, bound) in &into[w] {
                let candidate = bound * per_entering[w];
                if candidate <= per_outflow[v] * (1.0 + 1e-9) {
                    continue;
                }
                per_outflow[v] = candidate;
                let next = entering(v, candidate);
                if next > per_entering[v] * (1.0 + 1e-9) {
                    updates[v] += 1;
                    per_entering[v] = if updates[v] > n { f64::INFINITY } else { next };
                    queue.push_back(v);
                }
            }
        }
        // Room for the tolerance above and the solver's rounding.
        let margin = |x: Vec<f64>| x.into_iter().map(|b| b * (1.0 + 1e-6)).collect();
        (margin(per_outflow), margin(per_entering))
    }
}

impl Graph {
    /// What is left at the end of `n0` atoms of the product, those that left
    /// and came back included: the whole graph solved from the product alone.
    fn kept(&self, n0: f64) -> Result<f64, String> {
        let n = self.names.len();
        let mut x = vec![0.0; n];
        x[0] = n0;
        for (k, &dt) in self.dt.iter().enumerate() {
            let mut triplets = Vec::new();
            for (v, edges) in self.out.iter().enumerate() {
                triplets.push((v, v, -self.removal[v][k]));
                for e in edges.iter().filter(|e| e.rate[k] > 0.0) {
                    triplets.push((e.to, v, e.rate[k]));
                }
            }
            x = cram48_sparse(&triplets, n, &x, dt)?;
        }
        Ok(x[0])
    }

    /// `walk`, as `(node, edge)` per step, with its loops cut out in the order
    /// they closed: reaching a node already on the path goes back to where
    /// the path first left it.
    fn loop_erased(&self, walk: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut path: Vec<(usize, usize)> = Vec::new();
        for &(from, edge) in walk {
            let to = self.out[from][edge].to;
            match path.iter().position(|&(left, _)| left == to) {
                Some(first) => path.truncate(first),
                None => path.push((from, edge)),
            }
        }
        path
    }
}

/// The depth-first walk from the initial nuclides.
struct Search<'g> {
    graph: &'g Graph,
    /// Per node, the most of what enters it that it lets out.
    leaves: Vec<f64>,
    /// Per node, the most it passes on to the product per atom of outflow.
    reach: Vec<f64>,
    /// Per node, the most it delivers to the product per atom entering it.
    best: Vec<f64>,
    cutoff: f64,
    /// Chain positions solved, once per step each.
    work: usize,
    path: Vec<(usize, usize)>,
    /// Every walk found, as `(node, edge)` per step, with its density;
    /// ordered, so the sums over it are the same on every call.
    found: BTreeMap<Vec<(usize, usize)>, f64>,
    zeros: Vec<f64>,
    scratch: Vec<ChainPoles>,
}

impl Search<'_> {
    /// Visit `node` at the end of `path`, its amount at the end `amount`, its
    /// poles `poles`, and at most `passage` atoms ever entering it.
    fn visit(&mut self, node: usize, poles: &[ChainPoles], amount: f64, passage: f64) {
        let graph = self.graph;
        if node == 0
            && !self.path.is_empty()
            && amount >= self.cutoff
            && !self.found.contains_key(&self.path)
        {
            self.found.insert(self.path.clone(), amount);
        }
        if passage * self.leaves[node] * self.reach[node] < self.cutoff
            || self.path.len() >= MAX_LENGTH
            || self.work >= MAX_WORK
        {
            return;
        }
        let steps = graph.dt.len();
        let removal = &graph.removal[node];
        let outflow = cram48_chain_link(
            Some((poles, removal)),
            0.0,
            &self.zeros,
            &graph.dt,
            &mut self.scratch,
        );
        self.work += steps;
        for (i, e) in graph.out[node].iter().enumerate() {
            let bound = outflow * e.bound;
            if bound * self.best[e.to] < self.cutoff || self.work >= MAX_WORK {
                continue;
            }
            let mut next = Vec::with_capacity(steps);
            let arrived = cram48_chain_link(
                Some((poles, &e.rate)),
                0.0,
                &graph.removal[e.to],
                &graph.dt,
                &mut next,
            );
            self.work += steps;
            self.path.push((node, i));
            self.visit(e.to, &next, arrived, bound);
            self.path.pop();
        }
    }
}

/// The routes by which `product` reached `inventory` atoms per barn-cm at the
/// end of `steps`, starting from `initial`.
pub(crate) fn trace(
    chain: &HashMap<String, ChainNuclide>,
    initial: &HashMap<String, f64>,
    steps: &[Step<'_>],
    product: &str,
    inventory: f64,
) -> Result<ProductionRoutes, String> {
    trace_to(
        chain,
        initial,
        steps,
        product,
        inventory,
        EXPLAINED,
        CUTOFF_EXPONENTS,
    )
}

/// [`trace`], stopping once the routes explain `explained` of the product or
/// the cutoff has run through `exponents`.
fn trace_to(
    chain: &HashMap<String, ChainNuclide>,
    initial: &HashMap<String, f64>,
    steps: &[Step<'_>],
    product: &str,
    inventory: f64,
    explained: f64,
    exponents: std::ops::RangeInclusive<i32>,
) -> Result<ProductionRoutes, String> {
    let graph = Graph::new(chain, initial, steps, product);
    let kept = match initial.get(product) {
        Some(&n0) if n0 > 0.0 => graph.kept(n0)?,
        _ => 0.0,
    };
    let produced = inventory - kept;
    if produced <= 0.0 {
        return Ok(ProductionRoutes {
            routes: Vec::new(),
            produced: produced.max(0.0),
            explained: 1.0,
        });
    }
    let mut starts: Vec<(usize, f64, Vec<ChainPoles>, f64)> = Vec::new();
    for (i, name) in graph.names.iter().enumerate().skip(1) {
        if let Some(&n0) = initial.get(name).filter(|&&n| n > 0.0) {
            let mut poles = Vec::new();
            let left = cram48_chain_link(None, n0, &graph.removal[i], &graph.dt, &mut poles);
            starts.push((i, n0, poles, left));
        }
    }

    let leaves = graph.leaves();
    let (reach, best) = graph.bounds(&leaves);
    let mut search = Search {
        graph: &graph,
        leaves,
        reach,
        best,
        cutoff: 0.0,
        work: 0,
        path: Vec::new(),
        found: BTreeMap::new(),
        zeros: vec![0.0; graph.dt.len()],
        scratch: Vec::new(),
    };
    for exponent in exponents {
        search.cutoff = produced * 10f64.powi(-exponent);
        for (node, n0, poles, left) in &starts {
            search.visit(*node, poles, *left, *n0);
        }
        if search.found.values().sum::<f64>() >= explained * produced || search.work >= MAX_WORK {
            break;
        }
    }

    let mut grouped: BTreeMap<Vec<(usize, usize)>, (f64, f64)> = BTreeMap::new();
    for (walk, density) in &search.found {
        let path = graph.loop_erased(walk);
        let looped = if path.len() < walk.len() {
            *density
        } else {
            0.0
        };
        let group = grouped.entry(path).or_default();
        group.0 += density;
        group.1 += looped;
    }
    let mut routes: Vec<ProductionRoute> = grouped
        .into_iter()
        .map(|(path, (density, looped))| ProductionRoute {
            steps: path
                .into_iter()
                .map(|(from, edge)| {
                    let e = &graph.out[from][edge];
                    (
                        graph.names[from].clone(),
                        e.kind.clone(),
                        graph.names[e.to].clone(),
                    )
                })
                .collect(),
            density,
            share: density / produced,
            looped: looped / density,
        })
        .collect();
    routes.sort_by(|a, b| {
        b.density
            .total_cmp(&a.density)
            .then_with(|| a.steps.len().cmp(&b.steps.len()))
            .then_with(|| a.text().cmp(&b.text()))
    });
    let explained = routes.iter().map(|r| r.share).sum();
    Ok(ProductionRoutes {
        routes,
        produced,
        explained,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use yani::{
        build_matrix, cram48, per_edge_rates, reaction_loss_rates, ChainParts, ChainReaction,
        FissionYieldWeights, ReactionRates,
    };

    fn row(kind: &str, target: &str, branching: f64) -> ChainReaction {
        ChainReaction {
            kind: kind.to_string(),
            target: Some(target.to_string()),
            branching,
            q_value: Some(0.0),
            branching_uncertainty: None,
            evaluated_branching: None,
            multiplicity: None,
        }
    }

    fn nuclide(
        name: &str,
        half_life: Option<f64>,
        reactions: Vec<ChainReaction>,
        decays: Vec<ChainReaction>,
    ) -> (String, ChainNuclide) {
        let nuclide = ChainNuclide {
            name: name.to_string(),
            half_life,
            half_life_uncertainty: None,
            decay_energy: 0.0,
            decay_energy_uncertainty: None,
            decay_evaluated: true,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
            reactions: Arc::new(reactions),
            decays,
            fission_yields: None,
            sources: Default::default(),
        };
        (name.to_string(), nuclide)
    }

    fn rates(entries: &[(&str, &[(&str, f64)])]) -> ReactionRates {
        entries
            .iter()
            .map(|(parent, kinds)| {
                let kinds = kinds.iter().map(|(k, r)| (k.to_string(), *r)).collect();
                (parent.to_string(), kinds)
            })
            .collect()
    }

    /// A schedule solved as the transmutation driver solves it: each step's
    /// burnup matrix from the chain and its rates, and what the results keep of
    /// them.
    struct Solved {
        dt: Vec<f64>,
        edges: Vec<EdgeRates>,
        losses: Vec<HashMap<String, f64>>,
        inventory: HashMap<String, f64>,
    }

    impl Solved {
        fn new(
            chain: &HashMap<String, ChainNuclide>,
            initial: &HashMap<String, f64>,
            schedule: &[(f64, ReactionRates)],
        ) -> Self {
            let mut names: Vec<String> = chain.keys().cloned().collect();
            names.sort();
            let mut n: Vec<f64> = names
                .iter()
                .map(|name| initial.get(name).copied().unwrap_or(0.0))
                .collect();
            for (dt, rates) in schedule {
                let none = FissionYieldWeights::new();
                let a = build_matrix(chain, &names, rates, &none, ChainParts::default()).unwrap();
                n = cram48(&a, names.len(), &n, *dt).unwrap();
            }
            Self {
                dt: schedule.iter().map(|s| s.0).collect(),
                edges: schedule
                    .iter()
                    .map(|s| per_edge_rates(chain, &s.1))
                    .collect(),
                losses: schedule
                    .iter()
                    .map(|s| reaction_loss_rates(chain, &s.1))
                    .collect(),
                inventory: names.into_iter().zip(n).collect(),
            }
        }

        fn steps(&self) -> Vec<Step<'_>> {
            (0..self.dt.len())
                .map(|k| Step {
                    dt: self.dt[k],
                    edges: &self.edges[k],
                    losses: &self.losses[k],
                })
                .collect()
        }
    }

    fn texts(routes: &ProductionRoutes) -> Vec<String> {
        routes.routes.iter().map(|r| r.text()).collect()
    }

    /// W185 is made two ways, straight off the (n,2n) and through the isomer,
    /// and each route is the closed form of its own chain, burnup of the
    /// tungsten and the cooling after included.
    #[test]
    fn each_route_is_the_closed_form_of_its_chain() {
        let chain: HashMap<String, ChainNuclide> = [
            nuclide(
                "W186",
                None,
                vec![row("(n,2n)", "W185", 0.25), row("(n,2n)", "W185_m1", 0.75)],
                vec![],
            ),
            nuclide("W185_m1", Some(100.2), vec![], vec![row("it", "W185", 1.0)]),
            nuclide(
                "W185",
                Some(6.49e6),
                vec![],
                vec![row("beta-", "Re185", 1.0)],
            ),
            nuclide("Re185", None, vec![], vec![]),
        ]
        .into();
        let initial = HashMap::from([("W186".to_string(), 1.0)]);
        let (r0, t1, t2) = (4.0e-9, 1.0e7, 3.0e6);
        let schedule = [
            (t1, rates(&[("W186", &[("(n,2n)", r0)])])),
            (t2, ReactionRates::new()),
        ];
        let solved = Solved::new(&chain, &initial, &schedule);
        let routes = trace(
            &chain,
            &initial,
            &solved.steps(),
            "W185",
            solved.inventory["W185"],
        )
        .unwrap();

        assert_eq!(
            texts(&routes),
            ["W186(n,2n)W185_m1(IT)W185", "W186(n,2n)W185"]
        );
        let lambda = std::f64::consts::LN_2 / 6.49e6;
        let direct = 0.25 * r0 / (lambda - r0)
            * ((-r0 * t1).exp() - (-lambda * t1).exp())
            * (-lambda * t2).exp();
        let found = routes.routes[1].density;
        assert!((found / direct - 1.0).abs() < 1e-12, "{found} vs {direct}");
        assert!((routes.produced / solved.inventory["W185"] - 1.0).abs() < 1e-15);
        assert!(
            (routes.explained - 1.0).abs() < 1e-12,
            "{}",
            routes.explained
        );
    }

    /// A reaction back into its own parent removes nothing and makes nothing,
    /// though the proton it emits is still made. ENDF/B-VIII.1's Pu245 (n,p)
    /// leads back to Pu245 through an Np245 with no decay data.
    #[test]
    fn a_reaction_into_its_own_parent_is_no_route_but_its_proton_is() {
        let chain: HashMap<String, ChainNuclide> = [
            nuclide(
                "Pu245",
                None,
                vec![row("(n,p)", "Pu245", 1.0), row("(n,gamma)", "Pu246", 1.0)],
                vec![],
            ),
            nuclide("Pu246", None, vec![], vec![]),
            nuclide("H1", None, vec![], vec![]),
        ]
        .into();
        let initial = HashMap::from([("Pu245".to_string(), 2.0)]);
        let (np, gamma, t) = (3.0e-9, 1.0e-8, 5.0e7);
        let schedule = [(
            t,
            rates(&[("Pu245", &[("(n,p)", np), ("(n,gamma)", gamma)])]),
        )];
        let solved = Solved::new(&chain, &initial, &schedule);
        let steps = solved.steps();
        let routes = |product: &str| {
            trace(&chain, &initial, &steps, product, solved.inventory[product]).unwrap()
        };

        assert!(routes("Pu245").routes.is_empty());
        let burnt = 2.0 * (1.0 - (-gamma * t).exp());
        let pu246 = routes("Pu246");
        assert_eq!(texts(&pu246), ["Pu245(n,gamma)Pu246"]);
        assert!((pu246.routes[0].density / burnt - 1.0).abs() < 1e-12);
        let h1 = routes("H1");
        assert_eq!(texts(&h1), ["Pu245(n,p)H1"]);
        assert!((h1.routes[0].density / (burnt * np / gamma) - 1.0).abs() < 1e-12);
    }

    /// A network with loops, an `(n,X)` whose rows are a residual's share and
    /// light particles' multiplicities, a reaction into its own parent, alpha
    /// emitters, rates changing between steps, cooling and a step of zero
    /// length. A product's routes, followed far enough, sum to what the solve
    /// made of it.
    fn looped() -> (HashMap<String, ChainNuclide>, HashMap<String, f64>, Solved) {
        let chain: HashMap<String, ChainNuclide> = [
            nuclide(
                "A",
                None,
                vec![
                    row("(n,gamma)", "B", 1.0),
                    row("(n,2n)", "C", 1.0),
                    row("(n,p)", "A", 1.0),
                ],
                vec![],
            ),
            nuclide(
                "B",
                Some(1.0e5),
                vec![row("(n,2n)", "A", 1.0)],
                vec![row("beta-", "D", 0.7), row("alpha", "E", 0.3)],
            ),
            nuclide(
                "C",
                Some(3.0e4),
                vec![
                    row("(n,X)", "D", 0.4),
                    row("(n,X)", "H1", 1.7),
                    row("(n,X)", "H3", 0.2),
                ],
                vec![row("ec/beta+", "A", 1.0)],
            ),
            nuclide(
                "D",
                None,
                vec![row("(n,gamma)", "B", 1.0), row("(n,a)", "E", 1.0)],
                vec![],
            ),
            nuclide("E", Some(5.0e3), vec![], vec![row("beta-", "D", 1.0)]),
            nuclide("H1", None, vec![], vec![]),
            nuclide("He4", None, vec![], vec![]),
            nuclide("H3", Some(3.89e8), vec![], vec![row("beta-", "He3", 1.0)]),
            nuclide("He3", None, vec![row("(n,p)", "H3", 1.0)], vec![]),
        ]
        .into();
        let initial = HashMap::from([
            ("A".to_string(), 1.0),
            ("D".to_string(), 0.3),
            ("He3".to_string(), 1.0e-3),
        ]);
        let first = rates(&[
            (
                "A",
                &[("(n,gamma)", 3.0e-6), ("(n,2n)", 1.0e-7), ("(n,p)", 5.0e-7)],
            ),
            ("B", &[("(n,2n)", 2.0e-7)]),
            ("C", &[("(n,X)", 4.0e-6)]),
            ("D", &[("(n,gamma)", 2.0e-7), ("(n,a)", 3.0e-7)]),
            ("He3", &[("(n,p)", 2.0e-5)]),
        ]);
        let second = rates(&[
            (
                "A",
                &[("(n,gamma)", 1.0e-6), ("(n,2n)", 3.0e-7), ("(n,p)", 1.0e-7)],
            ),
            ("B", &[("(n,2n)", 6.0e-7)]),
            ("C", &[("(n,X)", 1.0e-6)]),
            ("D", &[("(n,gamma)", 4.0e-7), ("(n,a)", 1.0e-7)]),
            ("He3", &[("(n,p)", 5.0e-6)]),
        ]);
        let schedule = [
            (2.0e5, first.clone()),
            (3.0e5, second.clone()),
            (1.0e6, ReactionRates::new()),
            (0.0, second),
            (1.0e5, first),
        ];
        let solved = Solved::new(&chain, &initial, &schedule);
        (chain, initial, solved)
    }

    #[test]
    fn routes_followed_far_enough_sum_to_the_solve() {
        let (chain, initial, solved) = looped();
        let steps = solved.steps();
        for product in ["A", "B", "C", "D", "E", "H1", "He4", "H3", "He3"] {
            let deep = trace_to(
                &chain,
                &initial,
                &steps,
                product,
                solved.inventory[product],
                1.0 - 1e-7,
                2..=12,
            )
            .unwrap();
            assert!(deep.produced > 0.0, "{product}");
            assert!(
                deep.explained >= 1.0 - 1e-7 && deep.explained <= 1.0 + 1e-12,
                "{product}: explained {}",
                deep.explained
            );
        }
    }

    /// The default search explains 99.9% of each product, and following the
    /// walks further adds to its routes only what it left unexplained.
    #[test]
    fn the_default_search_lists_the_largest_routes() {
        let (chain, initial, solved) = looped();
        let steps = solved.steps();
        for product in ["A", "B", "D", "E", "H1", "He4", "H3"] {
            let inventory = solved.inventory[product];
            let shallow = trace(&chain, &initial, &steps, product, inventory).unwrap();
            let deep = trace_to(&chain, &initial, &steps, product, inventory, 1.0, 2..=12).unwrap();
            assert!(
                shallow.explained >= EXPLAINED && shallow.explained <= 1.0 + 1e-12,
                "{product}: explained {}",
                shallow.explained
            );
            let unexplained = 1.0 - shallow.explained;
            for s in &shallow.routes {
                let d = deep
                    .routes
                    .iter()
                    .find(|d| d.steps == s.steps)
                    .expect("in the deep search too");
                let added = d.share - s.share;
                assert!(
                    (0.0..=unexplained + 1e-15).contains(&added),
                    "{product} {}: {added}",
                    s.text()
                );
            }
        }
    }

    /// Every call gives the same bits, however its maps happen to iterate, so
    /// a result saved and read back answers exactly as before.
    #[test]
    fn every_call_gives_the_same_answer() {
        let (chain, initial, solved) = looped();
        let (other_chain, other_initial, _) = looped();
        let steps = solved.steps();
        for product in ["A", "B", "D", "E", "He4"] {
            let inventory = solved.inventory[product];
            let first = trace(&chain, &initial, &steps, product, inventory).unwrap();
            for _ in 0..8 {
                let again = trace(&other_chain, &other_initial, &steps, product, inventory);
                assert_eq!(again.unwrap(), first, "{product}");
            }
        }
    }

    /// Nothing made is nothing to explain, whether the product is out of reach
    /// or not in the chain at all.
    #[test]
    fn a_product_nothing_makes_has_no_routes() {
        let (chain, initial, solved) = looped();
        for product in ["E", "Xx999"] {
            let routes = trace(&chain, &initial, &[], product, 0.0).unwrap();
            assert!(routes.routes.is_empty());
            assert_eq!((routes.produced, routes.explained), (0.0, 1.0));
        }
        let decayed = trace(&chain, &initial, &solved.steps()[2..3], "He3", 1.0e-3).unwrap();
        assert_eq!(
            decayed.produced, 0.0,
            "stable and unfed, so all of it is initial"
        );
    }
}
