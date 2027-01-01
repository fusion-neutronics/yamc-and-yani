function _sampleDiscrete(d, r) {
  const n = d.energies.length;
  if (n === 1) return d.energies[0];
  const u = r();
  const bin = Math.min(Math.floor(u * n), n - 1);
  return r() < d.prob_scaled[bin] ? d.energies[bin] : d.energies[d.alias[bin]];
}
function _sampleUniform(u, r) { return u.a + r() * (u.b - u.a); }
function _sampleNormal(nrm, r) {
  while (true) {
    const x = 2 * r() - 1;
    const y = 2 * r() - 1;
    const r2 = x * x + y * y;
    if (r2 > 0 && r2 < 1) {
      const z = Math.sqrt(-2 * Math.log(r2) / r2);
      return nrm.mean_val + nrm.standard_deviation * z * x;
    }
  }
}
function _sampleUnivariate(u, r) {
  if (u.Discrete) return _sampleDiscrete(u.Discrete, r);
  if (u.Uniform) return _sampleUniform(u.Uniform, r);
  if (u.Normal) return _sampleNormal(u.Normal, r);
  return 0;
}
function _samplePosition(s, r) {
  if (s.Point) return s.Point.xyz;
  if (s.CylindricalRing) {
    const c = s.CylindricalRing;
    const rad = _sampleUnivariate(c.r, r);
    const phi = _sampleUnivariate(c.phi, r);
    const zv = _sampleUnivariate(c.z, r);
    return [c.origin[0] + rad * Math.cos(phi), c.origin[1] + rad * Math.sin(phi), c.origin[2] + zv];
  }
  if (s.Mesh) return _sampleMesh(s.Mesh, r);
  if (s.Sampled) return s.Sampled[Math.floor(r() * s.Sampled.length)];
  throw new Error(`no way to sample a source position of kind ${Object.keys(s)}`);
}
function _sampleMesh(m, r) {
  const cum = m.cumulative, t = r() * cum[cum.length - 1];
  let lo = 0, hi = cum.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (cum[mid] <= t) lo = mid + 1; else hi = mid; }
  const e = m.elements, i = m.bins[lo];
  if (e.Rectangular) {
    const { lower_left: ll, width: w, shape: n } = e.Rectangular;
    const idx = [i % n[0], Math.floor(i / n[0]) % n[1], Math.floor(i / (n[0] * n[1]))];
    return [0, 1, 2].map((k) => ll[k] + w[k] * (idx[k] + r()));
  }
  if (e.Cylindrical) {
    const { origin: o, r: rg, phi: pg, z: zg } = e.Cylindrical;
    const nr = rg.length - 1, np = pg.length - 1;
    const ir = i % nr, ip = Math.floor(i / nr) % np, iz = Math.floor(i / (nr * np));
    const rad = Math.sqrt(rg[ir] ** 2 + (rg[ir + 1] ** 2 - rg[ir] ** 2) * r());
    const phi = pg[ip] + (pg[ip + 1] - pg[ip]) * r();
    return [o[0] + rad * Math.cos(phi), o[1] + rad * Math.sin(phi), o[2] + zg[iz] + (zg[iz + 1] - zg[iz]) * r()];
  }
  const v = e.Tetrahedra[lo];
  const u = [r(), r(), r()].sort((a, b) => a - b);
  const b = [u[0], u[1] - u[0], u[2] - u[1], 1 - u[2]];
  return [0, 1, 2].map((k) => b.reduce((acc, bj, j) => acc + bj * v[j][k], 0));
}
function _pickSource(sources, r) {
  if (sources.length === 1) return sources[0];
  let total = 0;
  for (const s of sources) total += s.strength;
  let t = r() * total;
  let cum = 0;
  for (const s of sources) {
    cum += s.strength;
    if (t <= cum) return s;
  }
  return sources[sources.length - 1];
}
function sampleSourcePoints(dist, n) {
  if (!dist || !dist.sources || dist.sources.length === 0) return [];
  const r = Math.random;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const src = _pickSource(dist.sources, r);
    const pos = _samplePosition(src.spatial, r);
    const en = _sampleUnivariate(src.energy, r);
    out[i] = [pos[0], pos[1], pos[2], en];
  }
  return out;
}
