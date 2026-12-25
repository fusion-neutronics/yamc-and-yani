//! The `pyo3-stub-gen` attributes the bindings use, expanding to nothing.
//!
//! Only the `stub_gen` binaries read what the real ones record, and those bring
//! in about 40 crates, a Python parser among them. `yani_python::stub` picks the
//! real ones under the `stub-gen` feature and these otherwise.

use proc_macro::{Delimiter, Group, TokenStream, TokenTree};

/// `item` without the `#[gen_stub(..)]` helpers the real attributes consume.
fn strip(item: TokenStream) -> TokenStream {
    let mut out: Vec<TokenTree> = Vec::new();
    for token in item {
        let TokenTree::Group(group) = token else {
            out.push(token);
            continue;
        };
        let after_hash = matches!(out.last(), Some(TokenTree::Punct(p)) if p.as_char() == '#');
        if after_hash && group.delimiter() == Delimiter::Bracket {
            let name = group.stream().into_iter().next();
            if matches!(name, Some(TokenTree::Ident(i)) if i.to_string() == "gen_stub") {
                out.pop();
            } else {
                out.push(group.into());
            }
            continue;
        }
        let mut stripped = Group::new(group.delimiter(), strip(group.stream()));
        stripped.set_span(group.span());
        out.push(stripped.into());
    }
    out.into_iter().collect()
}

#[proc_macro_attribute]
pub fn gen_stub_pyclass(_: TokenStream, item: TokenStream) -> TokenStream {
    strip(item)
}

#[proc_macro_attribute]
pub fn gen_stub_pymethods(_: TokenStream, item: TokenStream) -> TokenStream {
    strip(item)
}

#[proc_macro_attribute]
pub fn gen_stub_pyfunction(_: TokenStream, item: TokenStream) -> TokenStream {
    strip(item)
}
