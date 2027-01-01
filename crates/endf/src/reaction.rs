//! The reactions of a nuclide, and what their MT numbers mean.

use std::collections::BTreeMap;

use crate::chain::reaction_particles;
use crate::function::Tabulated1D;
use crate::product::Product;

/// The MT numbers that mean fission.
pub const FISSION_MTS: [i32; 5] = [18, 19, 20, 21, 38];

/// The neutron reactions that are named for the particles they emit (ENDF-102 appendix B).
/// [`crate::chain::reaction_particles`] reads such a name.
///
/// The MT numbers of another projectile's reactions can mean something else. Photons have
/// a list of their own.
pub(crate) const NEUTRON_REACTIONS: [(i32, &str); 84] = [
    (11, "(n,2nd)"),
    (16, "(n,2n)"),
    (17, "(n,3n)"),
    (22, "(n,na)"),
    (23, "(n,n3a)"),
    (24, "(n,2na)"),
    (25, "(n,3na)"),
    (28, "(n,np)"),
    (29, "(n,n2a)"),
    (30, "(n,2n2a)"),
    (32, "(n,nd)"),
    (33, "(n,nt)"),
    (34, "(n,n3He)"),
    (35, "(n,nd2a)"),
    (36, "(n,nt2a)"),
    (37, "(n,4n)"),
    (41, "(n,2np)"),
    (42, "(n,3np)"),
    (44, "(n,n2p)"),
    (45, "(n,npa)"),
    (102, "(n,gamma)"),
    (103, "(n,p)"),
    (104, "(n,d)"),
    (105, "(n,t)"),
    (106, "(n,3He)"),
    (107, "(n,a)"),
    (108, "(n,2a)"),
    (109, "(n,3a)"),
    (111, "(n,2p)"),
    (112, "(n,pa)"),
    (113, "(n,t2a)"),
    (114, "(n,d2a)"),
    (115, "(n,pd)"),
    (116, "(n,pt)"),
    (117, "(n,da)"),
    (152, "(n,5n)"),
    (153, "(n,6n)"),
    (154, "(n,2nt)"),
    (155, "(n,ta)"),
    (156, "(n,4np)"),
    (157, "(n,3nd)"),
    (158, "(n,nda)"),
    (159, "(n,2npa)"),
    (160, "(n,7n)"),
    (161, "(n,8n)"),
    (162, "(n,5np)"),
    (163, "(n,6np)"),
    (164, "(n,7np)"),
    (165, "(n,4na)"),
    (166, "(n,5na)"),
    (167, "(n,6na)"),
    (168, "(n,7na)"),
    (169, "(n,4nd)"),
    (170, "(n,5nd)"),
    (171, "(n,6nd)"),
    (172, "(n,3nt)"),
    (173, "(n,4nt)"),
    (174, "(n,5nt)"),
    (175, "(n,6nt)"),
    (176, "(n,2n3He)"),
    (177, "(n,3n3He)"),
    (178, "(n,4n3He)"),
    (179, "(n,3n2p)"),
    (180, "(n,3n2a)"),
    (181, "(n,3npa)"),
    (182, "(n,dt)"),
    (183, "(n,npd)"),
    (184, "(n,npt)"),
    (185, "(n,ndt)"),
    (186, "(n,np3He)"),
    (187, "(n,nd3He)"),
    (188, "(n,nt3He)"),
    (189, "(n,nta)"),
    (190, "(n,2n2p)"),
    (191, "(n,p3He)"),
    (192, "(n,d3He)"),
    (193, "(n,3Hea)"),
    (194, "(n,4n2p)"),
    (195, "(n,4n2a)"),
    (196, "(n,4npa)"),
    (197, "(n,3p)"),
    (198, "(n,n3p)"),
    (199, "(n,3n2pa)"),
    (200, "(n,5n2p)"),
];

/// The names of the reactions that are not: sums, fissions and energies released.
const OTHER_NAMES: [(i32, &str); 20] = [
    (1, "(n,total)"),
    (2, "(n,elastic)"),
    (3, "(n,nonelastic)"),
    (4, "(n,level)"),
    (5, "(n,misc)"),
    (18, "(n,fission)"),
    (19, "(n,f)"),
    (20, "(n,nf)"),
    (21, "(n,2nf)"),
    (27, "(n,absorption)"),
    (38, "(n,3nf)"),
    (101, "(n,disappear)"),
    (203, "(n,Xp)"),
    (204, "(n,Xd)"),
    (205, "(n,Xt)"),
    (206, "(n,X3He)"),
    (207, "(n,Xa)"),
    (301, "heating"),
    (444, "damage-energy"),
    (901, "heating-local"),
];

/// A run of MT numbers for one reaction, each of which leaves the nucleus at another level.
pub(crate) struct Levels {
    pub first: i32,
    /// All the levels above the last that has a number of its own.
    pub continuum: i32,
    /// The particles emitted, as in the name of the reaction.
    pub emitted: &'static str,
    /// Which level `first` is. Inelastic scattering starts at 1, as it is elastic at the
    /// ground state.
    lowest: i32,
}

impl Levels {
    const fn new(first: i32, continuum: i32, emitted: &'static str, lowest: i32) -> Levels {
        Levels {
            first,
            continuum,
            emitted,
            lowest,
        }
    }

    /// The run that has MT.
    fn of(mt: i32) -> Option<&'static Levels> {
        LEVELS
            .iter()
            .find(|run| (run.first..=run.continuum).contains(&mt))
    }
}

pub(crate) const LEVELS: [Levels; 7] = [
    Levels::new(51, 91, "n", 1),
    Levels::new(600, 649, "p", 0),
    Levels::new(650, 699, "d", 0),
    Levels::new(700, 749, "t", 0),
    Levels::new(750, 799, "3He", 0),
    Levels::new(800, 849, "a", 0),
    Levels::new(875, 891, "2n", 0),
];

/// How many protons, deuterons, tritons, helions and alphas reaction `mt`
/// emits, in that order, from its ENDF definition: the level families by MT
/// range (600 to 649 emit one proton, 700 to 749 one triton, ...) and every
/// other reaction from the particles its name lists. `None` for a reaction
/// whose emitted particles its MT does not state (`MT 5`, totals, fission).
///
/// These are the counts NJOY's gas production (MT 203 to 207) sums, so a
/// reaction's share of a production cross section is its count times its
/// cross section.
pub fn light_particles(mt: i32) -> Option<[u32; 5]> {
    let emitted = match Levels::of(mt) {
        Some(run) => reaction_particles(&format!("(n,{})", run.emitted)),
        None => reaction_particles(named(&NEUTRON_REACTIONS, mt)?),
    }?
    .emitted;
    let mut counts = [0; 5];
    for (nuclide, _, _) in emitted {
        match nuclide {
            "H1" => counts[0] += 1,
            "H2" => counts[1] += 1,
            "H3" => counts[2] += 1,
            "He3" => counts[3] += 1,
            "He4" => counts[4] += 1,
            _ => {}
        }
    }
    Some(counts)
}

fn named(names: &[(i32, &'static str)], mt: i32) -> Option<&'static str> {
    let found = names.iter().find(|(number, _)| *number == mt);
    found.map(|(_, name)| *name)
}

/// The name of a reaction: `"(n,2n)"` for MT=16, `"(n,n3)"` for MT=53, which leaves the
/// nucleus at its third level. `None` if the format has no such reaction.
pub fn reaction_name(mt: i32) -> Option<String> {
    if let Some(run) = Levels::of(mt) {
        let emitted = run.emitted;
        return Some(if mt == run.continuum {
            format!("(n,{emitted}c)")
        } else {
            format!("(n,{emitted}{})", mt - run.first + run.lowest)
        });
    }
    let name = named(&NEUTRON_REACTIONS, mt).or_else(|| named(&OTHER_NAMES, mt));
    name.map(str::to_string)
}

/// One reaction of a nuclide: how likely it is, and what comes out of it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reaction {
    pub mt: i32,
    /// The cross section in barns at each temperature, by its label
    /// ([`crate::data::temperature_str`]).
    pub xs: BTreeMap<String, Tabulated1D>,
    /// The particles it emits.
    pub products: Vec<Product>,
    /// Products that are others put together: the neutrons of a fission, prompt and delayed,
    /// next to each of the two.
    pub derived_products: Vec<Product>,
    /// The energy it releases, in eV (QI).
    pub q_reaction: f64,
    /// The same by the masses alone, in eV (QM).
    pub q_massdiff: f64,
    /// Whether it counts what other reactions of the nuclide do too.
    pub redundant: bool,
    /// Whether its products are described in the center of mass.
    pub center_of_mass: bool,
}

impl Reaction {
    /// A reaction without a cross section or products.
    pub fn new(mt: i32) -> Reaction {
        Reaction {
            mt,
            center_of_mass: true,
            ..Default::default()
        }
    }

    /// The name of the reaction, if the format has one.
    pub fn name(&self) -> Option<String> {
        reaction_name(self.mt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_the_reactions_the_format_names() {
        assert_eq!(reaction_name(2).as_deref(), Some("(n,elastic)"));
        assert_eq!(reaction_name(16).as_deref(), Some("(n,2n)"));
        assert_eq!(reaction_name(102).as_deref(), Some("(n,gamma)"));
        assert_eq!(reaction_name(444).as_deref(), Some("damage-energy"));
        // An MT the format does not assign.
        assert_eq!(reaction_name(999), None);
    }

    #[test]
    fn names_the_level_reactions_by_their_level() {
        // The first inelastic level is MT=51 and is named for level 1.
        assert_eq!(reaction_name(51).as_deref(), Some("(n,n1)"));
        assert_eq!(reaction_name(90).as_deref(), Some("(n,n40)"));
        // MT=91 ends the run and is the continuum, not level 41.
        assert_eq!(reaction_name(91).as_deref(), Some("(n,nc)"));
        assert_eq!(reaction_name(600).as_deref(), Some("(n,p0)"));
        assert_eq!(reaction_name(648).as_deref(), Some("(n,p48)"));
        assert_eq!(reaction_name(649).as_deref(), Some("(n,pc)"));
        assert_eq!(reaction_name(750).as_deref(), Some("(n,3He0)"));
        assert_eq!(reaction_name(875).as_deref(), Some("(n,2n0)"));
        assert_eq!(reaction_name(890).as_deref(), Some("(n,2n15)"));
        assert_eq!(reaction_name(891).as_deref(), Some("(n,2nc)"));
    }
}

#[cfg(test)]
mod light_particle_tests {
    use super::light_particles;

    #[test]
    fn reactions_emit_the_particles_their_definitions_name() {
        assert_eq!(light_particles(105), Some([0, 0, 1, 0, 0]), "(n,t)");
        assert_eq!(light_particles(33), Some([0, 0, 1, 0, 0]), "(n,nt)");
        assert_eq!(light_particles(113), Some([0, 0, 1, 0, 2]), "(n,t2a)");
        assert_eq!(light_particles(116), Some([1, 0, 1, 0, 0]), "(n,pt)");
        assert_eq!(light_particles(107), Some([0, 0, 0, 0, 1]), "(n,a)");
        assert_eq!(light_particles(106), Some([0, 0, 0, 1, 0]), "(n,3He)");
        assert_eq!(
            light_particles(705),
            Some([0, 0, 1, 0, 0]),
            "a triton level"
        );
        assert_eq!(light_particles(16), Some([0; 5]), "(n,2n)");
        assert_eq!(light_particles(102), Some([0; 5]), "(n,gamma)");
        assert_eq!(light_particles(5), None, "(n,misc) states nothing");
        assert_eq!(light_particles(1), None, "the total states nothing");
    }
}
