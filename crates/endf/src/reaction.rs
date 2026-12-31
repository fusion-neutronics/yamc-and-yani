//! Reactions: a cross section, its Q values, and what comes out of them.
//!
//! An ACE table keeps these in separate blocks, and [`Reaction`] is one
//! reaction's share of them gathered into one place.

use std::collections::BTreeMap;

use crate::function::Tabulated1D;
use crate::product::Product;

/// The MT numbers that mean fission.
pub const FISSION_MTS: [i32; 5] = [18, 19, 20, 21, 38];

/// The reactions whose names the format states outright, for an incident
/// neutron. ENDF gives some MTs another meaning for an incident charged
/// particle (MT=50 to 91 are then `(z,n)` to discrete levels), so another
/// projectile needs a table of its own, as the photon has
/// (`incident_photon::PHOTON_REACTION_NAME_BASE`).
///
/// The level reactions are not here: their names follow from the MT number by
/// the rules in [`NEUTRON_LEVEL_FAMILIES`].
pub(crate) const NEUTRON_REACTION_NAME_BASE: [(i32, &str); 111] = [
    (1, "(n,total)"),
    (2, "(n,elastic)"),
    (3, "(n,nonelastic)"),
    (4, "(n,level)"),
    (5, "(n,misc)"),
    (11, "(n,2nd)"),
    (16, "(n,2n)"),
    (17, "(n,3n)"),
    (18, "(n,fission)"),
    (19, "(n,f)"),
    (20, "(n,nf)"),
    (21, "(n,2nf)"),
    (22, "(n,na)"),
    (23, "(n,n3a)"),
    (24, "(n,2na)"),
    (25, "(n,3na)"),
    (27, "(n,absorption)"),
    (28, "(n,np)"),
    (29, "(n,n2a)"),
    (30, "(n,2n2a)"),
    (32, "(n,nd)"),
    (33, "(n,nt)"),
    (34, "(n,n3He)"),
    (35, "(n,nd2a)"),
    (36, "(n,nt2a)"),
    (37, "(n,4n)"),
    (38, "(n,3nf)"),
    (41, "(n,2np)"),
    (42, "(n,3np)"),
    (44, "(n,n2p)"),
    (45, "(n,npa)"),
    (91, "(n,nc)"),
    (101, "(n,disappear)"),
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
    (203, "(n,Xp)"),
    (204, "(n,Xd)"),
    (205, "(n,Xt)"),
    (206, "(n,X3He)"),
    (207, "(n,Xa)"),
    (301, "heating"),
    (444, "damage-energy"),
    (649, "(n,pc)"),
    (699, "(n,dc)"),
    (749, "(n,tc)"),
    (799, "(n,3Hec)"),
    (849, "(n,ac)"),
    (891, "(n,2nc)"),
    (901, "heating-local"),
];

/// The runs of MT numbers that count the excited level of the residual, for an
/// incident neutron, as `(first, last + 1, emitted particle, offset)`. The
/// `last + 1` MT closes the run as its continuum (`(n,pc)` for 600 to 648).
///
/// MT=51 is the first inelastic level and is named `(n,n1)`, so the name is
/// the particle followed by `MT - offset`.
pub(crate) const NEUTRON_LEVEL_FAMILIES: [(i32, i32, &str, i32); 7] = [
    (51, 91, "n", 50),
    (600, 649, "p", 600),
    (650, 699, "d", 650),
    (700, 749, "t", 700),
    (750, 799, "3He", 750),
    (800, 849, "a", 800),
    (875, 891, "2n", 875),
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
    // A level family emits what its parent reaction does, the continuum
    // that closes the run included: 600 to 649 one proton each.
    let emitted = match NEUTRON_LEVEL_FAMILIES
        .iter()
        .find(|&&(first, end, _, _)| (first..=end).contains(&mt))
    {
        Some(&(_, _, particle, _)) => {
            crate::chain::reaction_particles(&format!("(n,{particle})"))?.emitted
        }
        None => {
            let name = NEUTRON_REACTION_NAME_BASE
                .iter()
                .find(|&&(m, _)| m == mt)?
                .1;
            crate::chain::reaction_particles(name)?.emitted
        }
    };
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

/// The name of a reaction, e.g. `"(n,2n)"` for MT=16 or `"(n,n3)"` for MT=53.
///
/// `None` for an MT the format does not name, which includes every MT a
/// particular evaluation may have invented.
pub fn reaction_name(mt: i32) -> Option<String> {
    for &(first, end, particle, offset) in &NEUTRON_LEVEL_FAMILIES {
        if (first..end).contains(&mt) {
            return Some(format!("(n,{particle}{})", mt - offset));
        }
    }
    NEUTRON_REACTION_NAME_BASE
        .iter()
        .find(|&&(m, _)| m == mt)
        .map(|&(_, name)| name.to_string())
}

/// One reaction channel of a nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reaction {
    pub mt: i32,
    /// The cross section in barns, by temperature. The key is the temperature
    /// as [`crate::data::temperature_str`] writes it, `"294K"` and the like.
    pub xs: BTreeMap<String, Tabulated1D>,
    pub products: Vec<Product>,
    /// Products the evaluation gives but which duplicate others, such as the
    /// total fission neutron where prompt and delayed are both present.
    ///
    /// Kept for a consumer that wants the total nu-bar.
    pub derived_products: Vec<Product>,
    /// Q value of the reaction in eV.
    pub q_reaction: f64,
    /// Mass-difference Q value in eV.
    pub q_massdiff: f64,
    /// True when the cross section is the sum of others rather than evaluated.
    pub redundant: bool,
    /// Whether the secondary distributions are in the centre-of-mass frame.
    pub center_of_mass: bool,
}

impl Reaction {
    /// An empty reaction with the given MT.
    pub fn new(mt: i32) -> Reaction {
        Reaction {
            mt,
            center_of_mass: true,
            ..Default::default()
        }
    }

    /// The reaction's name, where the format gives it one.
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
