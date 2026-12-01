// The nuclear data libraries the page offers: which parts each publishes, who
// made it, and what to cite for it.
//
// Every result the page draws rests on evaluated libraries, and their
// evaluators ask to be cited wherever their data is used. The credits are
// copied from the table yamc and yani carry
// (fusion-neutronics/yamc-and-yani, crates/yamc-nuclide/src/storage/credits.rs),
// which also writes them into each release's NOTICE.md and each run's
// `data_releases`. Change a reference there and here together.
//
// JEFF-4.0 is cited by its data sets until its journal paper is published, so
// each of its references names the parts it covers, and the page cites only
// the data sets the chosen parts come from. Every other library's references
// cover all of it. The thermal scattering data set is left out: the page reads
// no thermal scattering data.
//
// Nothing here touches the DOM or the network, so verify.mjs checks it under
// Node.

// Which library publishes which part. Mirrors `TRANSMUTATION_SUBSECTIONS` in
// yamc-nuclide/src/storage/url_cache.rs, with `xs` for the cross sections.
// Offering a library a part it does not publish fails at fetch time with a
// 404, so the dropdowns are built from this rather than from a flat list.
//
// ukdd-2012 and ukdd-2020 are UKAEA's decay data, as FISPACT-II reads it:
// decay data only. ukfy-4.2, UKAEA's fission yields, is left out for now. The
// page fetches a library's fission_yields.arrow whole, and UKFY-4.2's is 131 MB
// (ENDF/B-VIII.1's is 2.8 MB), too much to download in a browser for a
// material that may not even fission.
export const LIBRARIES = {
  "endf-b8.1": { xs: true, decay: true, reactions: true, fission_yields: true, branching: true },
  "jeff-4.0": { xs: true, decay: true, reactions: true, fission_yields: true, branching: true },
  "jendl-5.0": { xs: true, decay: true, reactions: true, fission_yields: true, branching: true },
  "tendl-2025": { xs: true, decay: false, reactions: true, fission_yields: false, branching: true },
  "tendl-2017": { xs: true, decay: false, reactions: true, fission_yields: false, branching: true },
  "fendl-3.2d": { xs: true, decay: false, reactions: false, fission_yields: false, branching: false },
  "ukdd-2012": { xs: false, decay: true, reactions: false, fission_yields: false, branching: false },
  "ukdd-2020": { xs: false, decay: true, reactions: false, fission_yields: false, branching: false },
};

// The parts, in the order the page lists them, and what the citation list
// calls each.
export const PARTS = [
  ["xs", "cross sections"],
  ["reactions", "reaction network"],
  ["decay", "decay data"],
  ["fission_yields", "fission yields"],
  ["branching", "isomeric branching"],
];

const CC_BY_4_0 = "Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/";

const TENDL_REFERENCES = Object.freeze([
  {
    text: 'A.J. Koning, D. Rochman, "Modern Nuclear Data Evaluation with the TALYS Code System", Nuclear Data Sheets 113 (2012) 2841-2934',
    doi: "10.1016/j.nds.2012.11.002",
  },
  {
    text: 'A.J. Koning, D. Rochman, J.-Ch. Sublet, N. Dzysiuk, M. Fleming, S. van der Marck, "TENDL: Complete Nuclear Data Library for Innovative Nuclear Science and Technology", Nuclear Data Sheets 155 (2019) 1-55',
    doi: "10.1016/j.nds.2019.01.002",
  },
]);

const TENDL_MADE_BY = "A.J. Koning and D. Rochman, who founded TENDL in 2008 and make it with the TALYS code system, with processing and benchmarking by J.-Ch. Sublet";

const TENDL_TERMS = "Publicly available from the TENDL project.";

const TENDL_SHORT = "Cite: A.J. Koning, D. Rochman, Nuclear Data Sheets 113 (2012) 2841, doi:10.1016/j.nds.2012.11.002, and A.J. Koning et al., Nuclear Data Sheets 155 (2019) 1, doi:10.1016/j.nds.2019.01.002";

// Where UKAEA's FISPACT-II data is published, and the terms it is
// redistributed under there.
const UKAEA_PAGE = "https://git.oecd-nea.org/fispact/nuclear_data";

const UKAEA_TERMS = "Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/, to the extent of the rights held by UKAEA and the other rights holders, who gave the OECD Nuclear Energy Agency permission to redistribute it in original and processed form. Upstream terms stricter than CC BY 4.0 take precedence for the parts they cover; the ENDF/B parts carry the US Government disclaimer. The data is provided as is, without warranty of any kind. Nothing in the licence waives the privileges and immunities of the OECD as an international organisation.";

/// One entry per library keyword the page offers. `library` is the name its
/// makers use, `short` the one-line citation shown as hover text wherever the
/// library is named, and `references` what to cite, in the order its makers
/// list it. A reference's `doi` is empty for a credit its makers ask for in
/// words rather than by a paper, and its `parts`, where given, are the parts
/// it covers.
export const CREDITS = Object.freeze({
  "endf-b8.1": {
    library: "ENDF/B-VIII.1",
    madeBy: "the Cross Section Evaluation Working Group (CSEWG), released by the National Nuclear Data Center, Brookhaven National Laboratory",
    page: "https://www.nndc.bnl.gov/endf-library/B-VIII.1/summary/",
    terms: "Publicly available from the National Nuclear Data Center; the US Government disclaimer applies.",
    short: "Cite: G.P.A. Nobre, R. Capote, M.T. Pigni et al., Nuclear Data Sheets 210 (2026) 1-224, doi:10.1016/j.nds.2026.04.001",
    references: [
      {
        text: 'G.P.A. Nobre, R. Capote, M.T. Pigni et al., "ENDF/B-VIII.1: Updated Nuclear Reaction Data Library for Science and Applications", Nuclear Data Sheets 210 (2026) 1-224',
        doi: "10.1016/j.nds.2026.04.001",
      },
      {
        text: "ENDF/B-VIII.1, Brookhaven National Laboratory (2024), the library itself",
        doi: "10.11578/endf/2571019",
      },
    ],
  },
  "jeff-4.0": {
    library: "JEFF-4.0",
    madeBy: "the Joint Evaluated Fission and Fusion (JEFF) project, coordinated by the OECD Nuclear Energy Agency Data Bank",
    page: "https://databank.io.oecd-nea.org/data/jeff/40/",
    terms: CC_BY_4_0,
    short: "Cite the JEFF-4.0 data sets the calculation reads, OECD Nuclear Energy Agency (2025): neutron data, doi:10.82555/e9ajn-a3p20; radioactive decay data, doi:10.82555/tw0c6-t1386; fission yields, doi:10.82555/trtwt-k2828",
    references: [
      {
        text: 'Joint Evaluated Fission and Fusion Project, "JEFF-4.0 Evaluated Data: neutron data", OECD Nuclear Energy Agency (2025)',
        doi: "10.82555/e9ajn-a3p20",
        parts: ["xs", "reactions", "branching"],
      },
      {
        text: 'Joint Evaluated Fission and Fusion Project, "JEFF-4.0 Evaluated Data: radioactive decay data", OECD Nuclear Energy Agency (2025)',
        doi: "10.82555/tw0c6-t1386",
        parts: ["decay"],
      },
      {
        text: 'Joint Evaluated Fission and Fusion Project, "JEFF-4.0 Evaluated Data: neutron induced fission products yields", OECD Nuclear Energy Agency (2025)',
        doi: "10.82555/trtwt-k2828",
        parts: ["fission_yields"],
      },
    ],
  },
  "jendl-5.0": {
    library: "JENDL-5",
    madeBy: "the Nuclear Data Center of the Japan Atomic Energy Agency (JAEA)",
    page: "https://wwwndc.jaea.go.jp/jendl/j5/j5.html",
    terms: `${CC_BY_4_0}. JAEA requires the reference below to be cited wherever JENDL-5 is used.`,
    short: "Cite (required by JAEA): O. Iwamoto et al., Journal of Nuclear Science and Technology 60 (2023) 1-60, doi:10.1080/00223131.2022.2141903",
    references: [
      {
        text: 'O. Iwamoto, N. Iwamoto, S. Kunieda, F. Minato et al., "Japanese evaluated nuclear data library version 5: JENDL-5", Journal of Nuclear Science and Technology 60 (2023) 1-60',
        doi: "10.1080/00223131.2022.2141903",
      },
    ],
  },
  "tendl-2025": {
    library: "TENDL-2025",
    madeBy: TENDL_MADE_BY,
    page: "https://tendl.imperial.ac.uk/tendl_2025/reference.html",
    terms: TENDL_TERMS,
    short: TENDL_SHORT,
    references: TENDL_REFERENCES,
  },
  "tendl-2017": {
    library: "TENDL-2017",
    madeBy: TENDL_MADE_BY,
    page: "https://tendl.imperial.ac.uk/tendl_2017/reference.html",
    terms: TENDL_TERMS,
    short: TENDL_SHORT,
    references: TENDL_REFERENCES,
  },
  "fendl-3.2d": {
    library: "FENDL-3.2d",
    madeBy: "the IAEA Nuclear Data Section, which coordinates the Fusion Evaluated Nuclear Data Library",
    page: "https://nds.iaea.org/fendl/",
    terms: "Publicly available from the IAEA Nuclear Data Section.",
    short: "Cite: G. Schnabel et al., Nuclear Data Sheets 193 (2024) 1-78, doi:10.1016/j.nds.2024.01.001",
    references: [
      {
        text: 'G. Schnabel, D.L. Aldama, T. Bohm, U. Fischer, S. Kunieda, A. Trkov et al., "FENDL: A library for fusion research and applications", Nuclear Data Sheets 193 (2024) 1-78',
        doi: "10.1016/j.nds.2024.01.001",
      },
    ],
  },
  "ukdd-2012": {
    library: "UKAEA decay_2012",
    madeBy: "UKAEA, which compiled it from JEFF-3.1.1, JEFF-3.1, JEFF-3.0, JEF-2.2, ENDF/B-VII, ENDF/B-VII.1, UKPADD-6.5 to 6.10, UKHEDD-2.2, EAF-2012, ENDF/A-6 and UKAEA evaluations and processed it for FISPACT-II; the OECD Nuclear Energy Agency redistributes it",
    page: UKAEA_PAGE,
    terms: UKAEA_TERMS,
    short: "Credit: decay_2012 data processed for FISPACT-II by UKAEA, from https://git.oecd-nea.org/fispact/nuclear_data, licensed under CC BY 4.0",
    references: [
      {
        text: "decay_2012 data processed for FISPACT-II by UKAEA, from https://git.oecd-nea.org/fispact/nuclear_data, licensed under CC BY 4.0",
        doi: "",
      },
    ],
  },
  "ukdd-2020": {
    library: "UKAEA decay_2020",
    madeBy: "UKAEA, which compiled it from JEFF-3.3, JEF-2.2, JENDL/DDF-2015, ENDF/B-VIII.0, ENDF/B-VII, UKPADD-6.12, EAF-2012, ENDF/A-6 and UKAEA evaluations and processed it for FISPACT-II; the OECD Nuclear Energy Agency redistributes it",
    page: UKAEA_PAGE,
    terms: UKAEA_TERMS,
    short: "Credit: decay_2020 data processed for FISPACT-II by UKAEA, from https://git.oecd-nea.org/fispact/nuclear_data, licensed under CC BY 4.0; and cite J. Katakura, F. Minato, JAEA-Data/Code 2015-030 (2016), doi:10.11484/jaea-data-code-2015-030",
    references: [
      {
        text: "decay_2020 data processed for FISPACT-II by UKAEA, from https://git.oecd-nea.org/fispact/nuclear_data, licensed under CC BY 4.0",
        doi: "",
      },
      // JAEA requires its JENDL/DDF-2015 part to be cited.
      {
        text: 'J. Katakura, F. Minato, "JENDL Decay Data File 2015", JAEA-Data/Code 2015-030, Japan Atomic Energy Agency (2016)',
        doi: "10.11484/jaea-data-code-2015-030",
      },
    ],
  },
});

/// The resolvable link for a DOI.
export const doiUrl = (doi) => `https://doi.org/${doi}`;

/// Hover text for wherever library `id` is named: its name and the one-line
/// citation. Empty for an id this table does not know.
export function citeTitle(id) {
  const c = CREDITS[id];
  return c ? `${c.library}. ${c.short}` : "";
}

/// What to cite for the five parts `chosen` names (`{xs, reactions, decay,
/// fission_yields, branching}`, each a library keyword): one entry per
/// library, in the order its parts first appear, with the parts it supplies
/// and the references that cover them. Unknown keywords are left out.
export function citations(chosen) {
  const byLibrary = new Map();
  for (const [part, name] of PARTS) {
    const id = chosen[part];
    if (!CREDITS[id]) continue;
    if (!byLibrary.has(id)) byLibrary.set(id, []);
    byLibrary.get(id).push([part, name]);
  }
  return [...byLibrary].map(([id, parts]) => {
    const keys = new Set(parts.map(([part]) => part));
    const c = CREDITS[id];
    return {
      id,
      library: c.library,
      madeBy: c.madeBy,
      page: c.page,
      terms: c.terms,
      parts: parts.map(([, name]) => name),
      references: c.references.filter((r) => !r.parts || r.parts.some((p) => keys.has(p))),
    };
  });
}

const escapeCite = (s) => String(s).replace(/[&<>"']/g, (ch) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
));

/// One reference as HTML: its text, and its DOI as a link where it has one.
function referenceHtml(r) {
  const text = escapeCite(r.text);
  if (!r.doi) return `<li>${text}</li>`;
  const url = escapeCite(doiUrl(r.doi));
  return `<li>${text}, <a href="${url}" target="_blank" rel="noopener">doi:${escapeCite(r.doi)}</a></li>`;
}

/// The citation list for the parts `chosen` names, as HTML.
export function citeListHtml(chosen) {
  const entries = citations(chosen).map((c) => (
    `<li class="cite-entry" data-library="${escapeCite(c.id)}">`
    + `<b>${escapeCite(c.library)}</b> (${escapeCite(c.parts.join(", "))}),`
    + ` made by ${escapeCite(c.madeBy)}`
    + ` (<a href="${escapeCite(c.page)}" target="_blank" rel="noopener">library page</a>).`
    + `<ul class="cite-references">${c.references.map(referenceHtml).join("")}</ul>`
    + `<div class="cite-terms">Terms: ${escapeCite(c.terms)}</div>`
    + "</li>"
  ));
  return `<ul class="cite-list">${entries.join("")}</ul>`;
}

/// The citation list for the parts `chosen` names, as Python comment lines.
export function citePython(chosen) {
  const lines = [];
  for (const c of citations(chosen)) {
    lines.push(`#   ${c.library} (${c.parts.join(", ")}):`);
    for (const r of c.references) {
      lines.push(r.doi ? `#     ${r.text}, doi:${r.doi}` : `#     ${r.text}`);
    }
  }
  return lines.join("\n");
}
