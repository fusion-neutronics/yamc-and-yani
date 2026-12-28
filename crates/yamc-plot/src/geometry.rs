//! What a plot page embeds of the geometry it shows.

use std::collections::BTreeMap;

use serde::Serialize;
use yamc_geo::geometry::CsgGeometry;
use yamc_geo::mesh::GeoMesh;

use crate::mesh_engine::MeshEngine;
use crate::surfaces::{browser_can_sample, build_surface_table, SurfaceTableEntry};
use crate::viewer_html::PresampledGrid;

/// Names by id, ordered so that a page is the same however often it is made.
pub type Names = BTreeMap<i32, String>;

/// A geometry as a viewer page holds it: the JSON the browser samples slices
/// from, and the names its legend and tooltips show.
pub struct PlotGeometry {
    pub(crate) json: String,
    /// `"csg"`, sampled in JavaScript, or `"mesh"`, sampled by the engine below.
    pub(crate) kind: &'static str,
    pub(crate) mesh_engine: Option<MeshEngine>,
    pub(crate) cell_names: Names,
    pub(crate) material_names: Names,
    pub(crate) surfaces: Vec<SurfaceTableEntry>,
    pub(crate) has_bodies: bool,
    browser_can_sample: bool,
}

impl PlotGeometry {
    /// `has_bodies` is whether bodies are placed in cells. `csg` holds no more
    /// of one than a fingerprint, so the browser cannot sample such a geometry:
    /// it would draw the cells without the bodies the particles see.
    pub fn csg(csg: &CsgGeometry, has_bodies: bool) -> Self {
        let cells = &csg.cells;
        PlotGeometry {
            json: js_literal(csg),
            kind: "csg",
            mesh_engine: None,
            cell_names: names(cells.iter().map(|c| (c.cell_id, &c.name))),
            material_names: names(cells.iter().map(|c| (c.material_id, &c.material_name))),
            surfaces: build_surface_table(csg),
            has_bodies,
            browser_can_sample: !has_bodies && browser_can_sample(csg),
        }
    }

    /// `engine` re-slices the mesh in the browser. Without it a page shows the
    /// image yamc rendered and says so.
    pub fn mesh(mesh: &GeoMesh, engine: Option<MeshEngine>) -> Self {
        let volumes = &mesh.volumes;
        PlotGeometry {
            json: js_literal(mesh),
            kind: "mesh",
            mesh_engine: engine,
            cell_names: volumes
                .iter()
                .map(|v| (v.cell_id, format!("Volume {}", v.cell_id)))
                .collect(),
            material_names: names(volumes.iter().map(|v| (v.material_id, &v.material_name))),
            surfaces: Vec::new(),
            has_bodies: false,
            // Its engine takes a while to load.
            browser_can_sample: false,
        }
    }

    /// `rendered` where the page needs it. The browser draws the first view of
    /// a plain CSG geometry itself, which saves megabytes of page.
    pub(crate) fn embedded<'a>(&self, rendered: &'a PresampledGrid) -> Option<&'a PresampledGrid> {
        (!self.browser_can_sample).then_some(rendered)
    }

    /// The JavaScript constants the viewers read a geometry from.
    pub(crate) fn script(geometry: Option<&Self>) -> String {
        let none = Names::new();
        let (json, kind, bodies, cells, materials, surfaces) = match geometry {
            Some(g) => (
                g.json.as_str(),
                js_literal(g.kind),
                g.has_bodies,
                &g.cell_names,
                &g.material_names,
                g.surfaces.as_slice(),
            ),
            None => ("null", "null".to_string(), false, &none, &none, &[][..]),
        };
        let engine = geometry.and_then(|g| g.mesh_engine.as_ref());
        format!(
            "const GEOMETRY_JSON = {json};\n\
             const GEOMETRY_KIND = {kind};\n\
             const HAS_BODIES = {bodies};\n\
             const CELL_NAMES = {};\n\
             const MATERIAL_NAMES = {};\n\
             const SURFACE_TABLE = {};\n{}",
            js_literal(cells),
            js_literal(materials),
            js_literal(surfaces),
            engine.map(MeshEngine::script).unwrap_or_default(),
        )
    }
}

/// The names given, by id; -1, an id that stands for none, has no name.
fn names<'a>(items: impl Iterator<Item = (i32, &'a Option<String>)>) -> Names {
    items
        .filter(|(id, _)| *id != -1)
        .filter_map(|(id, name)| Some((id, name.clone()?)))
        .collect()
}

/// `value` as a JavaScript literal that can stand in a page's script: `<` is
/// escaped, so no name can close the script element.
pub(crate) fn js_literal<T: Serialize + ?Sized>(value: &T) -> String {
    serde_json::to_string(value)
        .expect("plot data has string or integer keys only")
        .replace('<', "\\u003c")
}

#[cfg(test)]
mod tests {
    use super::js_literal;

    #[test]
    fn a_name_cannot_close_the_script() {
        assert_eq!(js_literal("a\"b</script>"), r#""a\"b\u003c/script>""#);
    }
}
