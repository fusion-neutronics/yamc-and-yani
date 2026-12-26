//! The WebAssembly engine a page re-slices a mesh geometry with.

use base64::Engine;

/// yamt built for the browser: its wasm and the JavaScript that loads it.
///
/// A caller reads the two files when it makes a plot, rather than this crate
/// embedding them, so building it needs no wasm toolchain.
pub struct MeshEngine {
    /// `yamt_bg.wasm`.
    pub wasm: Vec<u8>,
    /// `yamt.js`, the wasm-bindgen glue of a `--target web` build.
    pub glue: String,
}

impl MeshEngine {
    /// The engine as script for a page that is not a module: defines
    /// `YAMT_WASM_BASE64`, `yamtWasmInitSync` and `YamtWasmMeshPlotter`. The glue
    /// runs in a function of its own, since its top-level names clash with the
    /// viewer's.
    pub(crate) fn script(&self) -> String {
        let glue = self
            .glue
            .replace("export { initSync, __wbg_init as default };", "")
            .replace("export class", "class");
        // The async loader uses `import.meta`, a syntax error outside a module.
        // Only `initSync` is called.
        let glue = without_function(&glue, "async function __wbg_init(");
        format!(
            "// --- yamt WASM mesh engine ---\nconst YAMT_WASM_BASE64 = \"{}\";\n\
             const {{ yamtWasmInitSync, YamtWasmMeshPlotter }} = (() => {{\n{}\n\
             return {{\n  yamtWasmInitSync: (module) => initSync({{ module }}),\n  \
             YamtWasmMeshPlotter: WasmMeshPlotter,\n}};\n}})();\n",
            base64::engine::general_purpose::STANDARD.encode(&self.wasm),
            glue
        )
    }
}

/// `source` without the function that starts with `signature`, found by
/// matching braces.
fn without_function(source: &str, signature: &str) -> String {
    let Some(start) = source.find(signature) else {
        return source.to_string();
    };
    let mut depth = 0;
    for (i, c) in source[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return format!("{}{}", &source[..start], &source[start + i + 1..]);
                }
            }
            _ => {}
        }
    }
    source[..start].to_string()
}
