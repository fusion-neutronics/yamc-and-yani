//! A mesh geometry's page carries the engine that re-slices it, or says it
//! was made without one.

use yamc_geo::mesh::GeoMesh;
use yamc_plot::{MeshEngine, PlotGeometry};

use crate::support::{geometry_page, node};

fn page(engine: Option<MeshEngine>) -> String {
    let mesh = GeoMesh {
        volumes: Vec::new(),
    };
    geometry_page(&PlotGeometry::mesh(&mesh, engine))
}

/// The glue of a `--target web` build is a module; a page's script is not, so
/// neither `export` nor `import.meta` may survive.
#[test]
fn the_engine_is_embedded_as_plain_script() {
    let engine = MeshEngine {
        wasm: vec![0, 1, 2],
        glue: "export class WasmMeshPlotter {}\nfunction initSync(module) {}\n\
               async function __wbg_init(m) { if (m) { m = new URL('x', import.meta.url); } }\n\
               export { initSync, __wbg_init as default };"
            .into(),
    };
    let html = page(Some(engine));
    // Ahead of the viewer, which looks for it as it loads.
    let engine_at = html.find("const YAMT_WASM_BASE64 = \"AAEC\";").unwrap();
    assert!(engine_at < html.find("const RESAMPLE_NOTICE").unwrap());
    assert!(html.contains("\nclass WasmMeshPlotter {}"));
    assert!(html.contains("const { yamtWasmInitSync, YamtWasmMeshPlotter } = (() => {"));
    assert!(!html.contains("import.meta"));
    assert!(!html.contains("export class") && !html.contains("export {"));
}

#[test]
fn a_page_without_the_engine_defines_none() {
    let html = page(None);
    assert!(!html.contains("const YAMT_WASM_BASE64"));
    assert!(html.contains("This page was made without the engine that re-slices a mesh"));
}

/// The glue's top-level names are also the viewer's, and declaring one twice in
/// a script stops the whole page. Node parses the page's script to check.
#[test]
fn the_engine_does_not_clash_with_the_viewer() {
    let engine = MeshEngine {
        wasm: vec![0],
        glue: "let wasmModule, wasmInstance, wasm, state, plotter;\n\
               export class WasmMeshPlotter {}\nfunction initSync(module) {}\n\
               export { initSync, __wbg_init as default };"
            .into(),
    };
    let html = page(Some(engine));
    let start = html.rfind("<script>").unwrap() + "<script>".len();
    node(&["--check"], &html[start..html.rfind("</script>").unwrap()]);
}
