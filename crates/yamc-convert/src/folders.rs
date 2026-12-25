//! Walking a library's `{Name}.arrow` folders, for the binaries that rewrite or
//! reindex them in place.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The `*.arrow` folders under `root`, or `root` itself when it is one.
pub fn folders(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    if root.join("version.json").exists() {
        return Ok(vec![root.to_path_buf()]);
    }
    let mut out: Vec<PathBuf> = std::fs::read_dir(root)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.extension().is_some_and(|e| e == "arrow"))
        .collect();
    out.sort();
    Ok(out)
}

/// Command line: the folders, and the release stamp to write.
struct Args {
    dirs: Vec<String>,
    /// `--data-version VERSION`, the stamp every folder walked is given.
    data_version: Option<String>,
}

/// Parse `argv`, or `None` to print usage and exit 2.
fn parse(argv: Vec<String>) -> Option<Args> {
    let mut out = Args {
        dirs: Vec::new(),
        data_version: None,
    };
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => return None,
            "--data-version" => out.data_version = Some(it.next()?),
            rest if rest.starts_with("--data-version=") => {
                out.data_version = Some(rest["--data-version=".len()..].to_string());
            }
            rest if rest.starts_with('-') => return None,
            rest => out.dirs.push(rest.to_string()),
        }
    }
    (!out.dirs.is_empty()).then_some(out)
}

/// The whole of a tool that rewrites converted folders in place: walk the
/// folders named on the command line, `migrate` each (`Ok(false)` when it has
/// nothing to do), stamp the release on every one that did not fail, and
/// report. `done` is the word the summary counts the migrated ones under.
pub fn run(
    tool: &str,
    done: &str,
    migrate: impl Fn(&Path) -> Result<bool, Box<dyn std::error::Error>>,
) -> ExitCode {
    let Some(args) = parse(std::env::args().skip(1).collect()) else {
        eprintln!("usage: {tool} [--data-version VERSION] DIR [DIR ...]");
        eprintln!("  DIR is a {{Name}}.arrow folder, or a directory holding them");
        eprintln!("  --data-version  stamp every folder walked with this release stamp");
        return ExitCode::from(2);
    };

    let (mut moved, mut skipped, mut stamped, mut failed) = (0usize, 0usize, 0usize, 0usize);
    for arg in &args.dirs {
        let root = Path::new(arg);
        let dirs = match folders(root) {
            Ok(d) if d.is_empty() => {
                eprintln!("no *.arrow folders under {}", root.display());
                failed += 1;
                continue;
            }
            Ok(d) => d,
            Err(e) => {
                eprintln!("FAIL {}: {e}", root.display());
                failed += 1;
                continue;
            }
        };
        for dir in dirs {
            let name = dir
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            match migrate(&dir) {
                Ok(false) => skipped += 1,
                Ok(true) => {
                    moved += 1;
                    println!("ok   {name}");
                }
                Err(e) => {
                    failed += 1;
                    eprintln!("FAIL {name}: {e}");
                    // Not stamped: a folder whose migration failed must not
                    // claim to be part of the release.
                    continue;
                }
            }
            if let Some(version) = &args.data_version {
                match crate::marker::stamp_data_version(&dir, version) {
                    Ok(true) => stamped += 1,
                    Ok(false) => {}
                    Err(e) => {
                        failed += 1;
                        eprintln!("FAIL {name}: stamping data_version: {e}");
                    }
                }
            }
        }
    }

    match &args.data_version {
        Some(v) => {
            println!("{moved} {done}, {skipped} skipped, {stamped} stamped {v}, {failed} failed")
        }
        None => println!("{moved} {done}, {skipped} skipped, {failed} failed"),
    }
    if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
