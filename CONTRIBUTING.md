# Contributing

Bug reports and pull requests are welcome.

- **Bugs**: open an [issue](https://github.com/fusion-neutronics/yamc-and-yani/issues) with a short script that shows the problem.
- **Code**: [the developer guide](docs/developer/developer_info.md) covers building, testing and the layout of the workspace. Before opening a pull request, run

  ```bash
  cargo fmt --all
  cargo clippy --workspace --all-targets -- -D warnings
  ruff check .
  ```

  and the Rust and Python tests of what you changed.
- **Nuclear data**: a wrong or missing value in an evaluation is worth an issue too. Name the library, the nuclide and the reaction.

Contributions are accepted under the project's licence, MIT OR Apache-2.0.
