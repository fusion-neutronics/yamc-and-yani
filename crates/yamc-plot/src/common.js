// JavaScript shared by the geometry viewer (viewer.js), the tally viewer
// (tally_viewer.js) and the geometry viewer's sampling workers: where the
// pixels of a slice are, which cell each is in, and which surfaces the pointer
// is over. It has a script element of its own, "common-js", ahead of the
// viewer's, whose text the workers run.

// Units an axis can be labelled in, as lengths of 1 cm.
function unitScale(u) { return {"mm":10,"cm":1,"m":0.01,"km":0.00001}[u]||1; }

// [horizontal, vertical, normal] coordinate indices of a slice plane.
function basisAxes(basis) {
  return { xy: [0, 1, 2], xz: [0, 2, 1], yz: [1, 2, 0] }[basis];
}

// [horizontal, vertical] pixel counts of about `total` pixels, as near square
// as a view of wH by wV allows. As Rust's `Resolution::Total`.
function computePixelDims(total, wH, wV) {
  const pV = Math.max(1, Math.round(Math.sqrt(total * wV / wH)));
  return [Math.max(1, Math.round(total / pV)), pV];
}

// [cell_id, material_id] pairs (-1 for none) at the centres of the pixels of
// rows `rowStart` to `rowEnd` from the top, of a ph by pv view centred on
// (ox, oy, oz). As Rust's `SliceGrid`, but with the top row first.
function sampleCsgRows(cells, basis, ox, oy, oz, wh, wv, ph, pv, rowStart, rowEnd) {
  const data = new Int32Array((rowEnd - rowStart) * ph * 2).fill(-1);
  const origin = [ox, oy, oz], p = [ox, oy, oz];
  const [h, v] = basisAxes(basis);
  let idx = 0;
  for (let i = rowStart; i < rowEnd; i++) {
    p[v] = origin[v] + (0.5 - (i + 0.5) / pv) * wv;
    for (let j = 0; j < ph; j++, idx += 2) {
      p[h] = origin[h] + ((j + 0.5) / ph - 0.5) * wh;
      const cell = cells.find((c) => evalExpr(c.region.expr, p[0], p[1], p[2]));
      if (cell) {
        data[idx] = cell.cell_id;
        data[idx + 1] = cell.material_id;
      }
    }
  }
  return data;
}

// A base64 string of little-endian 32-bit integers, or null for null.
function decodeInt32(b64) {
  return b64 && new Int32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);
}

// The outline of a slice sampled as [cell_id, material_id] pairs: a flag for
// each pixel in a cell and within `width` pixels, along a row or column, of one
// with another cell (`mode` 'cell') or material id. As Rust's `outline_mask`.
function outlineMask(data, ph, pv, mode, width) {
  const id = (i, j) => data[(i * ph + j) * 2 + (mode === 'cell' ? 0 : 1)];
  const mask = new Uint8Array(ph * pv);
  for (let i = 0; i < pv; i++) {
    for (let j = 0; j < ph; j++) {
      if (data[(i * ph + j) * 2] === -1) continue;
      const own = id(i, j);
      for (let d = 1; d <= width; d++) {
        if ((j >= d && id(i, j - d) !== own) || (j + d < ph && id(i, j + d) !== own) ||
            (i >= d && id(i - d, j) !== own) || (i + d < pv && id(i + d, j) !== own)) {
          mask[i * ph + j] = 1;
          break;
        }
      }
    }
  }
  return mask;
}

// Compute nice tick values for a range
function niceTicks(lo, hi, maxTicks) {
  if (maxTicks < 2) maxTicks = 2;
  const range = hi - lo;
  if (range <= 0) return [lo];
  const rough = range / maxTicks;
  const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
  let step;
  const r = rough / pow10;
  if (r < 1.5) step = pow10;
  else if (r < 3.5) step = 2 * pow10;
  else if (r < 7.5) step = 5 * pow10;
  else step = 10 * pow10;
  const start = Math.ceil(lo / step) * step;
  const ticks = [];
  for (let v = start; v <= hi + step * 0.001; v += step) {
    ticks.push(v);
  }
  return ticks;
}

function formatTick(v) {
  if (Math.abs(v) < 1e-10) return '0';
  const av = Math.abs(v);
  if (av >= 1000 || av < 0.01) return v.toExponential(1);
  // Remove trailing zeros
  return parseFloat(v.toPrecision(6)).toString();
}

// Whether a point is inside a region expression: true, false or null (unknown:
// a surface `surfaceEval` cannot evaluate decides it). null is falsy, so a cell
// is never filled where it cannot be placed.
function evalExpr(expr, x, y, z) {
  if (expr.Halfspace) {
    const hs = expr.Halfspace;
    const f = surfaceEval(hs.Above || hs.Below, x, y, z);
    if (Number.isNaN(f)) return null;
    return hs.Above ? f > 0 : f < 0;
  }
  if (expr.Intersection) {
    const a = evalExpr(expr.Intersection[0], x, y, z);
    if (a === false) return false;
    const b = evalExpr(expr.Intersection[1], x, y, z);
    if (b === false) return false;
    return a === null || b === null ? null : true;
  }
  if (expr.Union) {
    const a = evalExpr(expr.Union[0], x, y, z);
    if (a === true) return true;
    const b = evalExpr(expr.Union[1], x, y, z);
    if (b === true) return true;
    return a === null || b === null ? null : false;
  }
  if (expr.Complement) {
    const a = evalExpr(expr.Complement, x, y, z);
    return a === null ? null : !a;
  }
  return false;
}

// Find every surface within `tol` of the world point (x, y, z) -- used by
// the hover tooltip. O(N) over SURFACE_TABLE; for typical N ≤ 100 this
// is sub-microsecond per call, so we eat the cost on every mousemove
// rather than precomputing a grid (which would be ~100 MB at 4K res).
function surfacesAtPoint(x, y, z, tol) {
  const hits = [];
  for (let i = 0; i < SURFACE_TABLE.length; i++) {
    const entry = SURFACE_TABLE[i];
    const f = surfaceEval(entry.surface, x, y, z, true);
    if (!Number.isNaN(f) && Math.abs(f) <= tol) {
      hits.push(entry.name);
    }
  }
  return hits;
}

// Rust's `Surface::evaluate` at (x, y, z), with the same arithmetic and so the
// same sign (all region evaluation reads), or NaN for a kind this cannot
// evaluate (e.g. Flux). With `distance` set (hover, which compares |f| with
// half a pixel) it is about the distance to the surface instead: where Rust's
// value is not one (tori, quadrics, cones), the first-order f / |grad f|.
function surfaceEval(surface, x, y, z, distance) {
  const k = surface.kind;
  if (k.Plane) {
    return k.Plane.a * x + k.Plane.b * y + k.Plane.c * z - k.Plane.d;
  }
  if (k.Sphere) {
    const dx = x - k.Sphere.x0, dy = y - k.Sphere.y0, dz = z - k.Sphere.z0;
    return Math.sqrt(dx*dx + dy*dy + dz*dz) - k.Sphere.radius;
  }
  if (k.Cylinder) {
    const ax = k.Cylinder.axis, or = k.Cylinder.origin;
    const vx = x-or[0], vy = y-or[1], vz = z-or[2];
    const dot = vx*ax[0] + vy*ax[1] + vz*ax[2];
    const dx = vx - dot*ax[0], dy = vy - dot*ax[1], dz = vz - dot*ax[2];
    return Math.sqrt(dx*dx + dy*dy + dz*dz) - k.Cylinder.radius;
  }
  // The tori permute the axes as Rust's `torus_evaluate` calls do.
  if (k.ZTorus) {
    const t = k.ZTorus;
    return torusEval(x - t.x0, y - t.y0, z - t.z0, t, distance);
  }
  if (k.XTorus) {
    const t = k.XTorus;
    return torusEval(y - t.y0, z - t.z0, x - t.x0, t, distance);
  }
  if (k.YTorus) {
    const t = k.YTorus;
    return torusEval(x - t.x0, z - t.z0, y - t.y0, t, distance);
  }
  if (k.Quadric) {
    const q = k.Quadric;
    const f = q.a * x * x + q.b * y * y + q.c * z * z + q.d * x * y + q.e * y * z + q.f * x * z
      + q.g * x + q.h * y + q.j * z + q.k;
    if (!distance) return f;
    const gx = 2 * q.a * x + q.d * y + q.f * z + q.g;
    const gy = 2 * q.b * y + q.d * x + q.e * z + q.h;
    const gz = 2 * q.c * z + q.e * y + q.f * x + q.j;
    return distanceEstimate(f, Math.sqrt(gx*gx + gy*gy + gz*gz));
  }
  if (k.Cone) {
    const cone = k.Cone, ap = cone.apex, ax = cone.axis;
    const vx = x - ap[0], vy = y - ap[1], vz = z - ap[2];
    const s = vx*ax[0] + vy*ax[1] + vz*ax[2];
    const px = vx - s * ax[0], py = vy - s * ax[1], pz = vz - s * ax[2];
    // w = s on both nappes, |s| or -|s| on the one a one-sheet cone keeps.
    const w = coneW(cone.sheet, s);
    const f = (px*px + py*py + pz*pz) - cone.tan2_theta * s * w;
    if (!distance) return f;
    // grad f = 2 (perp - tan2_theta w axis)
    const m = cone.tan2_theta * w;
    const gx = px - m * ax[0], gy = py - m * ax[1], gz = pz - m * ax[2];
    return distanceEstimate(f, 2 * Math.sqrt(gx*gx + gy*gy + gz*gz));
  }
  return NaN;
}

// The w of Rust's cone evaluate, |perp|^2 - tan2_theta s w, for the cone's
// `sheet` (absent in older JSON, which means both nappes).
function coneW(sheet, s) {
  if (sheet === "Positive") return Math.abs(s);
  if (sheet === "Negative") return -Math.abs(s);
  return s;
}

// Rust's `torus_evaluate`, (rho - a)^2 / c^2 + ax^2 / b^2 - 1, with `t1`, `t2`
// the transverse and `ax` the axial offset from the centre, or with
// `distance` set its first-order distance.
function torusEval(t1, t2, ax, t, distance) {
  const rho = Math.sqrt(t1 * t1 + t2 * t2);
  const dr = rho - t.a;
  const f = dr * dr / (t.c * t.c) + ax * ax / (t.b * t.b) - 1.0;
  if (!distance) return f;
  const gr = dr / (t.c * t.c), ga = ax / (t.b * t.b);
  return distanceEstimate(f, 2 * Math.sqrt(gr * gr + ga * ga));
}

// f / g with g = |grad f|, or f itself where that would not keep f's sign
// (g is 0, as at a cone's apex, or overflows).
function distanceEstimate(f, g) {
  const d = f / g;
  return d * f > 0 ? d : f;
}

// Kinds (as named in the geometry JSON) of the surfaces in `cells` that
// `surfaceEval` cannot evaluate, i.e. returns NaN for.
function unsampledSurfaceKinds(cells) {
  const kinds = new Set();
  const visit = (expr) => {
    if (expr.Halfspace) {
      const s = expr.Halfspace.Above || expr.Halfspace.Below;
      if (Number.isNaN(surfaceEval(s, 0, 0, 0))) kinds.add(Object.keys(s.kind)[0]);
    }
    const pair = expr.Intersection || expr.Union;
    if (pair) { visit(pair[0]); visit(pair[1]); }
    if (expr.Complement) visit(expr.Complement);
  };
  for (const cell of cells) visit(cell.region.expr);
  return [...kinds];
}
