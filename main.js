// ── 1. Engine Core (alphaMap, blendModes, geometry, tuner) ──
function calculateAlphaMap(bgCaptureImageData) {
  const { width, height, data } = bgCaptureImageData;
  const alphaMap = new Float32Array(width * height);
  for (let i = 0; i < alphaMap.length; i++) {
    const idx = i * 4;
    alphaMap[i] = Math.max(data[idx], data[idx + 1], data[idx + 2]) / 255.0;
  }
  return alphaMap;
}

const ALPHA_THRESHOLD = 0.002;
const MAX_ALPHA = 0.99;
const LOGO_VALUE = 255;

function removeWatermark(imageData, alphaMap, position, options = {}) {
  const { x, y, width, height } = position;
  const gain = Number.isFinite(options.alphaGain) && options.alphaGain > 0
    ? options.alphaGain
    : 1;

  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const imgIdx = ((y + row) * imageData.width + (x + col)) * 4;
      const alphaIdx = row * width + col;

      let alpha = alphaMap[alphaIdx] * gain;
      if (alpha < ALPHA_THRESHOLD) continue;
      alpha = Math.min(alpha, MAX_ALPHA);

      for (let c = 0; c < 3; c++) {
        const watermarked = imageData.data[imgIdx + c];
        const original = (watermarked - alpha * LOGO_VALUE) / (1.0 - alpha);
        imageData.data[imgIdx + c] = Math.max(0, Math.min(255, Math.round(original)));
      }
    }
  }
}

function getWatermarkInfo(width, height) {
  const minDim = Math.min(width, height);
  const ratio = minDim / 1536;
  const size = Math.max(16, Math.round(96 * ratio));
  const margin = Math.max(8, Math.round(64 * ratio));

  return {
    size,
    x: Math.max(0, width - margin - size),
    y: Math.max(0, height - margin - size),
    width: size,
    height: size,
  };
}

function getRoi(width, height, wm) {
  const pad = Math.round(wm.size * 0.6);
  const rx = Math.max(0, Math.min(width - 1, wm.x - pad));
  const ry = Math.max(0, Math.min(height - 1, wm.y - pad));
  const rw = Math.max(1, Math.min(width - rx, wm.width + pad * 2));
  const rh = Math.max(1, Math.min(height - ry, wm.height + pad * 2));
  return { x: rx, y: ry, width: rw, height: rh };
}

function resolveBox(base, width, height, opts = {}) {
  const sizeScale = opts.sizeScale || 1;
  const size = Math.max(8, Math.min(Math.round(base.size * sizeScale), Math.min(width, height)));
  const x = Math.max(0, Math.min(base.x + Math.round(opts.offsetX || 0), width - size));
  const y = Math.max(0, Math.min(base.y + Math.round(opts.offsetY || 0), height - size));
  return { size, x, y, width: size, height: size };
}

function pickTemplateImage(bgSource, size) {
  if (bgSource && bgSource.bg48 && bgSource.bg96) {
    return size <= 48 ? bgSource.bg48 : bgSource.bg96;
  }
  return bgSource;
}

function buildAlphaMaps(bgSource, roi, wm, gain, subX = 0, subY = 0) {
  const count = roi.width * roi.height;
  const alphaMap = new Float32Array(count);
  const rawAlphaMap = new Float32Array(count);
  const offX = wm.x - roi.x;
  const offY = wm.y - roi.y;
  const bgImg = pickTemplateImage(bgSource, wm.size);

  const c = document.createElement('canvas');
  c.width = wm.size; c.height = wm.size;
  const cx = c.getContext('2d', { willReadFrequently: true });
  cx.imageSmoothingEnabled = true;
  cx.imageSmoothingQuality = 'high';
  cx.clearRect(0, 0, wm.size, wm.size);
  cx.drawImage(bgImg, subX || 0, subY || 0, wm.size, wm.size);
  const data = cx.getImageData(0, 0, wm.size, wm.size).data;

  for (let row = 0; row < wm.size; row++) {
    for (let col = 0; col < wm.size; col++) {
      const ri = (offY + row) * roi.width + (offX + col);
      if (ri < 0 || ri >= count) continue;
      const o = (row * wm.size + col) * 4;
      const maxChan = Math.max(data[o], data[o + 1], data[o + 2]);
      // bg_48/bg_96 have ~2/255 background noise outside the star; zero it out cleanly
      const rawA = maxChan <= 6 ? 0 : (maxChan - 2) / 255;
      rawAlphaMap[ri] = rawA;
      const a = rawA * gain;
      alphaMap[ri] = a > 0 ? Math.min(a, 0.99) : 0;
    }
  }
  return { alphaMap, rawAlphaMap };
}

function buildAlpha(bgSource, roi, wm, gain, subX = 0, subY = 0) {
  return buildAlphaMaps(bgSource, roi, wm, gain, subX, subY).alphaMap;
}

// Precompute contour ring mask + full star/halo footprint for residual-free cleanup
function buildEdgeRingMask(rawAlphaMap, width, height, wmSize) {
  const total = width * height;
  let maxRaw = 0;
  for (let i = 0; i < total; i++) {
    if (rawAlphaMap[i] > maxRaw) maxRaw = rawAlphaMap[i];
  }
  if (maxRaw <= 0.01) {
    return {
      ringMask: new Float32Array(total),
      haloMask: new Uint8Array(total),
      starMask: new Uint8Array(total),
      searchRad: 5
    };
  }

  const normArr = new Float32Array(total);
  const seed = new Uint8Array(total);
  const starMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    const na = rawAlphaMap[i] / maxRaw;
    normArr[i] = na;
    if (na >= 0.015) starMask[i] = 1;
  }

  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const idx = r * width + c;
      const normA = normArr[idx];
      if (normA >= 0.015 && normA <= 0.88) {
        seed[idx] = 1;
        continue;
      }
      if (r > 0 && r < height - 1 && c > 0 && c < width - 1) {
        const maxN = Math.max(normArr[idx - 1], normArr[idx + 1], normArr[idx - width], normArr[idx + width]);
        const minN = Math.min(normArr[idx - 1], normArr[idx + 1], normArr[idx - width], normArr[idx + width]);
        if (maxN - minN >= 0.10) {
          seed[idx] = 1;
        }
      }
    }
  }

  const outwardRad = Math.max(4, Math.min(7, Math.round((wmSize || 96) / 18)));
  const inwardRad = Math.max(2, Math.min(3, Math.round((wmSize || 96) / 40)));
  const outSq = outwardRad * outwardRad;
  const outCoreSq = (outwardRad - 1) * (outwardRad - 1);
  const inSq = inwardRad * inwardRad;
  const ringMask = new Float32Array(total);
  const haloMask = new Uint8Array(starMask);

  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      if (!seed[r * width + c]) continue;
      const rMin = Math.max(0, r - outwardRad);
      const rMax = Math.min(height - 1, r + outwardRad);
      const cMin = Math.max(0, c - outwardRad);
      const cMax = Math.min(width - 1, c + outwardRad);
      for (let nr = rMin; nr <= rMax; nr++) {
        const dr = nr - r;
        for (let nc = cMin; nc <= cMax; nc++) {
          const dc = nc - c;
          const d2 = dr * dr + dc * dc;
          if (d2 > outSq) continue;
          const nIdx = nr * width + nc;
          haloMask[nIdx] = 1;
          const nNorm = normArr[nIdx];
          if (nNorm > 0.88 && d2 > inSq) continue;
          const w = (nNorm > 0.88 || d2 <= outCoreSq) ? 1.0 : 0.78;
          if (w > ringMask[nIdx]) ringMask[nIdx] = w;
        }
      }
    }
  }

  return { ringMask, haloMask, starMask, searchRad: outwardRad + 3 };
}

function cleanupWatermarkEdgeOutline(imageData, ringData, position, strength = 1.0, isVideo = false) {
  if (!(strength > 0) || !ringData) return;
  const { ringMask, haloMask, starMask, searchRad } = ringData;
  const { x: x0, y: y0, width: w, height: h } = position;
  const imgW = imageData.width;
  const data = imageData.data;
  const total = w * h;

  const haloIndices = [];
  const ringIndices = [];
  const coreIndices = [];
  const origR = new Float32Array(total);
  const origG = new Float32Array(total);
  const origB = new Float32Array(total);
  const hR = new Float32Array(total);
  const hG = new Float32Array(total);
  const hB = new Float32Array(total);

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const idx = r * w + c;
      const off = ((y0 + r) * imgW + (x0 + c)) * 4;
      origR[idx] = hR[idx] = data[off];
      origG[idx] = hG[idx] = data[off + 1];
      origB[idx] = hB[idx] = data[off + 2];
      if (haloMask[idx]) haloIndices.push(idx);
      if (ringMask[idx] > 0) ringIndices.push(idx);
      else if (starMask[idx]) coreIndices.push(idx);
    }
  }
  if (!haloIndices.length) return;

  // Step 1: Solve smooth exterior harmonic reference H_bg across haloMask (used to detect any residual gain bias)
  for (let i = 0; i < haloIndices.length; i++) {
    const idx = haloIndices[i];
    const r = (idx / w) | 0;
    const c = idx - r * w;
    const rad = searchRad + 4;
    const rMin = Math.max(0, r - rad);
    const rMax = Math.min(h - 1, r + rad);
    const cMin = Math.max(0, c - rad);
    const cMax = Math.min(w - 1, c + rad);
    let sR = 0, sG = 0, sB = 0, sW = 0;
    for (let nr = rMin; nr <= rMax; nr++) {
      const dr = nr - r;
      for (let nc = cMin; nc <= cMax; nc++) {
        const nIdx = nr * w + nc;
        if (haloMask[nIdx]) continue;
        const dc = nc - c;
        const wt = 1.0 / (dr * dr + dc * dc + 0.5);
        sR += origR[nIdx] * wt;
        sG += origG[nIdx] * wt;
        sB += origB[nIdx] * wt;
        sW += wt;
      }
    }
    if (sW > 0) {
      hR[idx] = sR / sW;
      hG[idx] = sG / sW;
      hB[idx] = sB / sW;
    }
  }

  const nextR = new Float32Array(haloIndices.length);
  const nextG = new Float32Array(haloIndices.length);
  const nextB = new Float32Array(haloIndices.length);
  const bgIters = isVideo ? 12 : 20;

  for (let iter = 0; iter < bgIters; iter++) {
    for (let i = 0; i < haloIndices.length; i++) {
      const idx = haloIndices[i];
      const r = (idx / w) | 0;
      const c = idx - r * w;
      let sR = 0, sG = 0, sB = 0, sW = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const nr = r + dr;
        if (nr < 0 || nr >= h) continue;
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const nc = c + dc;
          if (nc < 0 || nc >= w) continue;
          const nIdx = nr * w + nc;
          const wt = (dr === 0 || dc === 0) ? 1.0 : 0.7071;
          sR += hR[nIdx] * wt;
          sG += hG[nIdx] * wt;
          sB += hB[nIdx] * wt;
          sW += wt;
        }
      }
      if (sW > 0) {
        nextR[i] = sR / sW;
        nextG[i] = sG / sW;
        nextB[i] = sB / sW;
      } else {
        nextR[i] = hR[idx];
        nextG[i] = hG[idx];
        nextB[i] = hB[idx];
      }
    }
    for (let i = 0; i < haloIndices.length; i++) {
      const idx = haloIndices[i];
      hR[idx] = nextR[i];
      hG[idx] = nextG[i];
      hB[idx] = nextB[i];
    }
  }

  // Step 2: Neutralize any uniform residual white/tan tint inside the unblended core WITHOUT blurring sharp edges
  const workR = new Float32Array(origR);
  const workG = new Float32Array(origG);
  const workB = new Float32Array(origB);

  if (coreIndices.length >= 8) {
    const dRs = [], dGs = [], dBs = [];
    for (let i = 0; i < coreIndices.length; i++) {
      const idx = coreIndices[i];
      const dr = origR[idx] - hR[idx];
      const dg = origG[idx] - hG[idx];
      const db = origB[idx] - hB[idx];
      if (Math.abs(dr) < 48 && Math.abs(dg) < 48 && Math.abs(db) < 48) {
        dRs.push(dr);
        dGs.push(dg);
        dBs.push(db);
      }
    }
    if (dRs.length >= 6) {
      dRs.sort((a, b) => a - b);
      dGs.sort((a, b) => a - b);
      dBs.sort((a, b) => a - b);
      const mid = (dRs.length * 0.5) | 0;
      const biasR = Math.abs(dRs[mid]) > 2.5 ? dRs[mid] : 0;
      const biasG = Math.abs(dGs[mid]) > 2.5 ? dGs[mid] : 0;
      const biasB = Math.abs(dBs[mid]) > 2.5 ? dBs[mid] : 0;

      for (let i = 0; i < coreIndices.length; i++) {
        const idx = coreIndices[i];
        const corrR = Math.max(0, Math.min(255, origR[idx] - biasR));
        const corrG = Math.max(0, Math.min(255, origG[idx] - biasG));
        const corrB = Math.max(0, Math.min(255, origB[idx] - biasB));
        workR[idx] = origR[idx] * (1 - strength) + corrR * strength;
        workG[idx] = origG[idx] * (1 - strength) + corrG * strength;
        workB[idx] = origB[idx] * (1 - strength) + corrB * strength;
      }
    }
  }

  // Write bias-corrected core pixels into data
  for (let i = 0; i < coreIndices.length; i++) {
    const idx = coreIndices[i];
    const r = (idx / w) | 0;
    const c = idx - r * w;
    const off = ((y0 + r) * imgW + (x0 + c)) * 4;
    data[off] = Math.round(workR[idx]);
    data[off + 1] = Math.round(workG[idx]);
    data[off + 2] = Math.round(workB[idx]);
  }

  if (!ringIndices.length) return;

  // Step 3: Solve harmonic fill ONLY across ringIndices, anchored to BOTH clean exterior AND sharp unblended core
  const ringR = new Float32Array(workR);
  const ringG = new Float32Array(workG);
  const ringB = new Float32Array(workB);

  for (let i = 0; i < ringIndices.length; i++) {
    const idx = ringIndices[i];
    const r = (idx / w) | 0;
    const c = idx - r * w;
    const rMin = Math.max(0, r - searchRad);
    const rMax = Math.min(h - 1, r + searchRad);
    const cMin = Math.max(0, c - searchRad);
    const cMax = Math.min(w - 1, c + searchRad);
    let sR = 0, sG = 0, sB = 0, sW = 0;
    for (let nr = rMin; nr <= rMax; nr++) {
      const dr = nr - r;
      for (let nc = cMin; nc <= cMax; nc++) {
        const nIdx = nr * w + nc;
        if (ringMask[nIdx] > 0) continue;
        const dc = nc - c;
        const wt = 1.0 / (dr * dr + dc * dc + 0.25);
        sR += workR[nIdx] * wt;
        sG += workG[nIdx] * wt;
        sB += workB[nIdx] * wt;
        sW += wt;
      }
    }
    if (sW > 0) {
      ringR[idx] = sR / sW;
      ringG[idx] = sG / sW;
      ringB[idx] = sB / sW;
    }
  }

  const rNextR = new Float32Array(ringIndices.length);
  const rNextG = new Float32Array(ringIndices.length);
  const rNextB = new Float32Array(ringIndices.length);
  const ringIters = isVideo ? 16 : 24;

  for (let iter = 0; iter < ringIters; iter++) {
    for (let i = 0; i < ringIndices.length; i++) {
      const idx = ringIndices[i];
      const r = (idx / w) | 0;
      const c = idx - r * w;
      let sR = 0, sG = 0, sB = 0, sW = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const nr = r + dr;
        if (nr < 0 || nr >= h) continue;
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const nc = c + dc;
          if (nc < 0 || nc >= w) continue;
          const nIdx = nr * w + nc;
          const wt = (dr === 0 || dc === 0) ? 1.0 : 0.7071;
          sR += ringR[nIdx] * wt;
          sG += ringG[nIdx] * wt;
          sB += ringB[nIdx] * wt;
          sW += wt;
        }
      }
      if (sW > 0) {
        rNextR[i] = sR / sW;
        rNextG[i] = sG / sW;
        rNextB[i] = sB / sW;
      } else {
        rNextR[i] = ringR[idx];
        rNextG[i] = ringG[idx];
        rNextB[i] = ringB[idx];
      }
    }
    for (let i = 0; i < ringIndices.length; i++) {
      const idx = ringIndices[i];
      ringR[idx] = rNextR[i];
      ringG[idx] = rNextG[i];
      ringB[idx] = rNextB[i];
    }
  }

  // Step 4: High-pass grain transfer from color-matching non-ring pixels onto contour/halo ring
  const detailR = new Float32Array(total);
  const detailG = new Float32Array(total);
  const detailB = new Float32Array(total);
  for (let r = 1; r < h - 1; r++) {
    for (let c = 1; c < w - 1; c++) {
      const idx = r * w + c;
      if (ringMask[idx] > 0) continue;
      let mR = 0, mG = 0, mB = 0, cnt = 0;
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const nIdx = (r + dr) * w + (c + dc);
          if (ringMask[nIdx] > 0) continue;
          mR += workR[nIdx];
          mG += workG[nIdx];
          mB += workB[nIdx];
          cnt++;
        }
      }
      if (cnt >= 3) {
        detailR[idx] = Math.max(-18, Math.min(18, workR[idx] - mR / cnt));
        detailG[idx] = Math.max(-18, Math.min(18, workG[idx] - mG / cnt));
        detailB[idx] = Math.max(-18, Math.min(18, workB[idx] - mB / cnt));
      }
    }
  }

  const texRad = searchRad + 2;
  for (let i = 0; i < ringIndices.length; i++) {
    const idx = ringIndices[i];
    const r = (idx / w) | 0;
    const c = idx - r * w;
    const bR = ringR[idx];
    const bG = ringG[idx];
    const bB = ringB[idx];

    let bestCleanIdx = -1;
    let bestCost = Infinity;
    const rMin = Math.max(1, r - texRad);
    const rMax = Math.min(h - 2, r + texRad);
    const cMin = Math.max(1, c - texRad);
    const cMax = Math.min(w - 2, c + texRad);

    for (let nr = rMin; nr <= rMax; nr++) {
      const dr = nr - r;
      for (let nc = cMin; nc <= cMax; nc++) {
        const nIdx = nr * w + nc;
        if (ringMask[nIdx] > 0) continue;
        const dc = nc - c;
        const colorDiff = Math.abs(workR[nIdx] - bR) + Math.abs(workG[nIdx] - bG) + Math.abs(workB[nIdx] - bB);
        const cost = colorDiff + Math.sqrt(dr * dr + dc * dc) * 1.4;
        if (cost < bestCost) {
          bestCost = cost;
          bestCleanIdx = nIdx;
        }
      }
    }

    const gR = bestCleanIdx >= 0 ? detailR[bestCleanIdx] * 0.85 : 0;
    const gG = bestCleanIdx >= 0 ? detailG[bestCleanIdx] * 0.85 : 0;
    const gB = bestCleanIdx >= 0 ? detailB[bestCleanIdx] * 0.85 : 0;

    const targetR = Math.max(0, Math.min(255, bR + gR));
    const targetG = Math.max(0, Math.min(255, bG + gG));
    const targetB = Math.max(0, Math.min(255, bB + gB));

    const blend = Math.min(1, ringMask[idx] * strength);
    const inv = 1 - blend;
    const off = ((y0 + r) * imgW + (x0 + c)) * 4;
    data[off] = Math.round(origR[idx] * inv + targetR * blend);
    data[off + 1] = Math.round(origG[idx] * inv + targetG * blend);
    data[off + 2] = Math.round(origB[idx] * inv + targetB * blend);
  }
}

function cleanFrame(bgSource, imageData, width, height, base, opts = {}) {
  const wm = resolveBox(base, width, height, opts);
  const roi = getRoi(width, height, wm);
  const { alphaMap, rawAlphaMap } = buildAlphaMaps(bgSource, roi, wm, opts.gain ?? 1, opts.subX || 0, opts.subY || 0);
  const region = { x: roi.x, y: roi.y, width: roi.width, height: roi.height };
  removeWatermark(imageData, alphaMap, region);
  const edgeStrength = Number.isFinite(opts.edgeClean) ? Math.max(0, Math.min(1, opts.edgeClean / 100)) : 1.0;
  if (edgeStrength > 0) {
    const ringData = buildEdgeRingMask(rawAlphaMap, roi.width, roi.height, wm.size);
    cleanupWatermarkEdgeOutline(imageData, ringData, region, edgeStrength);
  }
  return { wm, roi };
}

// Inline Base64 Reference Images (guarantees zero CORS/Tainted Canvas errors when double clicked)
const BG_48_BASE64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAGVElEQVR4nMVYvXIbNxD+FvKMWInXmd2dK7MTO7sj9QKWS7qy/Ab2o/gNmCp0JyZ9dHaldJcqTHfnSSF1R7kwlYmwKRYA93BHmkrseMcjgzgA++HbH2BBxhhmBiB/RYgo+hkGSFv/ZOY3b94w89u3b6HEL8JEYCYATCAi2JYiQ8xMDADGWsvMbfVagm6ZLxKGPXr0qN/vJ0mSpqn0RzuU//Wu9MoyPqxmtqmXJYwxxpiAQzBF4x8/fiyN4XDYoZLA5LfEhtg0+glMIGZY6wABMMbs4CaiR8brkYIDwGg00uuEMUTQ1MYqPBRRYZjZ+q42nxEsaYiV5VOapkmSSLvX62VZprUyM0DiQACIGLCAESIAEINAAAEOcQdD4a+2FJqmhDd/YEVkMpmEtrU2igCocNHW13swRBQYcl0enxbHpzEhKo0xSZJEgLIsC4Q5HJaJ2Qg7kKBjwMJyCDciBBcw7fjSO4tQapdi5vF43IZ+cnISdh9Y0At2RoZWFNtLsxr8N6CUTgCaHq3g+Pg4TVO1FACSaDLmgMhYC8sEQzCu3/mQjNEMSTvoDs4b+nXny5cvo4lBJpNJmKj9z81VrtNhikCgTsRRfAklmurxeKx9JZIsy548eeITKJgAQwzXJlhDTAwDgrXkxxCD2GfqgEPa4rnBOlApFUC/39fR1CmTyWQwGAQrR8TonMRNjjYpTmPSmUnC8ODgQHqSJDk7O9uNBkCv15tOp4eHh8SQgBICiCGu49YnSUJOiLGJcG2ydmdwnRcvXuwwlpYkSabTaZS1vyimc7R2Se16z58/f/jw4Z5LA8iy7NmzZ8J76CQ25F2UGsEAJjxo5194q0fn9unp6fHx8f5oRCQ1nJ+fbxtA3HAjAmCMCaGuAQWgh4eH0+k0y7LGvPiU3CVXV1fz+by+WQkCJYaImKzL6SEN6uMpjBVMg8FgOp3GfnNPQADqup79MLv59AlWn75E/vAlf20ibmWg0Pn06dPJZNLr9e6nfLu8//Ahv/gFAEdcWEsgZnYpR3uM9KRpOplMGmb6SlLX9Ww2q29WyjH8+SI+pD0GQJIkJycn/8J/I4mWjaQoijzPb25uJJsjmAwqprIsG4/HbVZ2L/1fpCiKoijKqgTRBlCWZcPhcDQafUVfuZfUdb1cLpfL5cePf9Lr16/3zLz/g9T1quNy+F2FiYjSNB0Oh8Ph8HtRtV6vi6JYLpdVVbmb8t3dnSAbjUbRNfmbSlmWeZ6XHytEUQafEo0xR0dHUdjvG2X3Sd/Fb0We56t6BX8l2mTq6BCVnqOjo7Ozs29hRGGlqqrOr40CIKqeiGg8Hn/xcri/rG/XeZ7/evnrjjGbC3V05YC/BSRJ8urVq36/3zX7Hjaq63o+n19fX/upUqe5VxFok7UBtQ+T6XQ6GAz2Vd6Ssizn8/nt7a3ay1ZAYbMN520XkKenpx0B2E2SLOo+FEWxWPwMgMnC3/adejZMYLLS42r7oH4LGodpsVgURdHQuIcURbFYLDYlVKg9sCk5wpWNiHym9pUAEQGG6EAqSxhilRQWi0VZVmrz23yI5cPV1dX5TwsmWGYrb2TW36OJGjdXhryKxEeHvjR2Fgzz+bu6XnVgaHEmXhytEK0W1aUADJPjAL6CtPZv5rsGSvUKtv7r8/zdj+v1uoOUpsxms7qunT6+g1/TvTQCxE6XR2kBqxjyZo6K66gsAXB1fZ3neQdJSvI8X61WpNaMWCFuKNrkGuGGmMm95fhpvPkn/f6lAgAuLy/LstyGpq7r9+8d4rAr443qaln/ehHt1siv3dvt2B/RDpJms5lGE62gEy9az0XGcQCK3DL4DTPr0pPZEjPAZVlusoCSoihWqzpCHy7ODRXhbUTJly9oDr4fKDaV9NZJUrszPOjsI0a/FzfwNt4eHH+BSyICqK7rqqo0u0VRrFYridyN87L3pBYf7qvq3wqc3DMldJmiK06pgi8uLqQjAAorRG+p+zLUxks+z7rOkOzlIUy8yrAcQFVV3a4/ywBPmJsVMcTM3l/h9xDlLga4I1PDGaD7UNBPuCKBleUfy2gd+DOrPWubGHJJyD+L+LCTjEXEgH//2uSxhu1/Xzocy+VSL+2cUhrqLVZ/jTYL0IMtQEklT3/iWCutzUljDDNXVSVHRFWW7SOtccHag6V/AF1/slVRyOkZAAAAAElFTkSuQmCC";
const BG_96_BASE64 = "data:image/png;base64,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";

// ── 2. WatermarkEngine Class ──
class WatermarkEngine {
  constructor(bg48, bg96) {
    this.bg48 = bg48;
    this.bg96 = bg96;
    this.alphaMaps = {};
  }

  static async create() {
    const loadImage = (src) => new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = (e) => reject(e);
      img.src = src;
    });

    try {
      const [bg48, bg96] = await Promise.all([
        loadImage(BG_48_BASE64),
        loadImage(BG_96_BASE64)
      ]);
      return new WatermarkEngine(bg48, bg96);
    } catch (e) {
      console.error("Failed to load watermark background assets.", e);
      throw e;
    }
  }

  getWatermarkInfo(width, height) {
    return getWatermarkInfo(width, height);
  }

  async getAlphaMap(size) {
    if (this.alphaMaps[size]) return this.alphaMaps[size];

    const canvas = document.createElement('canvas');
    canvas.width = size; canvas.height = size;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(size <= 48 ? this.bg48 : this.bg96, 0, 0, size, size);

    const map = calculateAlphaMap(ctx.getImageData(0, 0, size, size));
    this.alphaMaps[size] = map;
    return map;
  }

  buildScaledAlphaMap(size) {
    if (this.alphaMaps[size]) return this.alphaMaps[size];

    const canvas = document.createElement('canvas');
    canvas.width = size; canvas.height = size;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.bg96, 0, 0, size, size);

    const map = calculateAlphaMap(ctx.getImageData(0, 0, size, size));
    this.alphaMaps[size] = map;
    return map;
  }

  async process(imageFile) {
    const objectUrl = URL.createObjectURL(imageFile);
    const img = await new Promise((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = reject;
      i.src = objectUrl;
    });

    const canvas = document.createElement('canvas');
    canvas.width = img.width;
    canvas.height = img.height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0);

    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const config = this.getWatermarkInfo(canvas.width, canvas.height);

    const alphaMap = await this.getAlphaMap(config.size);
    removeWatermark(imageData, alphaMap, config);

    ctx.putImageData(imageData, 0, 0);

    return {
      blob: await new Promise(r => canvas.toBlob(r, 'image/png')),
      originalSrc: objectUrl,
      width: img.width,
      height: img.height
    };
  }

  async prepareForSize(width, height) {
    const config = this.getWatermarkInfo(width, height);
    const alphaMap = await this.getAlphaMap(config.size);
    return { config, alphaMap };
  }

  removeFromImageData(imageData, prepared) {
    const { config, alphaMap } = prepared || this._sync(imageData.width, imageData.height);
    removeWatermark(imageData, alphaMap, config);
    return imageData;
  }

  _sync(width, height) {
    const config = this.getWatermarkInfo(width, height);
    return { config, alphaMap: this.alphaMaps[config.size] };
  }
}

// ── 3. VideoWatermarkEngine Class ──
const VIDEO_DEFAULTS = { gain: 1.0, offsetX: -24, offsetY: -24, sizeScale: 1 };

class VideoWatermarkEngine {
  constructor(engine) {
    this.engine = engine;
    this._mb = null;
  }

  static async create() {
    const engine = await WatermarkEngine.create();
    return new VideoWatermarkEngine(engine);
  }

  static isSupported() {
    return (
      typeof VideoEncoder !== 'undefined' &&
      typeof VideoDecoder !== 'undefined'
    );
  }

  async _lib() {
    if (!this._mb) this._mb = await import('https://cdn.jsdelivr.net/npm/mediabunny@1.52.3/+esm');
    return this._mb;
  }

  get sparkleImage() {
    return this.engine.bg96;
  }

  getVeoWatermark(width, height) {
    const base = Math.min(width, height);
    const size = Math.max(24, Math.min(Math.round(base / 15), base));
    const margin = Math.round(base / 10);
    return {
      size,
      x: Math.max(0, width - margin - size),
      y: Math.max(0, height - margin - size),
      width: size,
      height: size,
    };
  }

  previewClean(fullImageData, width, height, opts = {}) {
    const base = this.getVeoWatermark(width, height);
    return cleanFrame(this.engine.bg96, fullImageData, width, height, base, {
      ...opts,
      gain: opts.gain ?? VIDEO_DEFAULTS.gain,
    });
  }

  async process(file, opts = {}) {
    const onProgress = opts.onProgress || (() => { });
    const gain = opts.gain ?? VIDEO_DEFAULTS.gain;

    const mb = await this._lib();
    const {
      ALL_FORMATS, BlobSource, BufferTarget, CanvasSource,
      EncodedAudioPacketSource, EncodedPacketSink, Input,
      Mp4OutputFormat, WebMOutputFormat, Output, QUALITY_HIGH, VideoSampleSink, canEncodeVideo,
    } = mb;

    let useWebM = false;
    let videoCodec = 'avc';
    if (canEncodeVideo) {
      const canAvc = await canEncodeVideo('avc').catch(() => false);
      if (!canAvc) {
        const canVp9 = await canEncodeVideo('vp9').catch(() => false);
        if (canVp9 && WebMOutputFormat) {
          useWebM = true;
          videoCodec = 'vp9';
        } else {
          throw new Error(
            'Your browser cannot encode H.264 or VP9 video locally via WebCodecs. Please use Chrome or Edge desktop.'
          );
        }
      }
    }

    const originalUrl = URL.createObjectURL(file);
    const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });

    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) {
      input.dispose?.();
      URL.revokeObjectURL(originalUrl);
      throw new Error('No decodable video track found.');
    }

    const width = videoTrack.displayWidth ?? videoTrack.codedWidth;
    const height = videoTrack.displayHeight ?? videoTrack.codedHeight;
    const duration = await input.computeDuration().catch(() => 0);

    let frameRate = 30;
    try {
      const stats = await videoTrack.computePacketStats(120);
      if (stats?.averagePacketRate && Number.isFinite(stats.averagePacketRate)) {
        frameRate = Math.max(1, Math.round(stats.averagePacketRate));
      }
    } catch { }

    const base = opts.mode === 'gemini' ? getWatermarkInfo(width, height) : this.getVeoWatermark(width, height);
    const wm = resolveBox(base, width, height, opts);
    const roi = getRoi(width, height, wm);
    const { alphaMap: alpha, rawAlphaMap } = buildAlphaMaps(this.engine, roi, wm, gain, opts.subX || 0, opts.subY || 0);
    const edgeStrength = Number.isFinite(opts.edgeClean) ? Math.max(0, Math.min(1, opts.edgeClean / 100)) : 1.0;
    const ringData = edgeStrength > 0 ? buildEdgeRingMask(rawAlphaMap, roi.width, roi.height, wm.size) : null;
    const region = { x: 0, y: 0, width: roi.width, height: roi.height };

    const canvas = Object.assign(document.createElement('canvas'), { width, height });
    const ctx = canvas.getContext('2d', { willReadFrequently: true });

    const outputFormat = useWebM ? new WebMOutputFormat() : new Mp4OutputFormat();
    const target = new BufferTarget();
    const output = new Output({ format: outputFormat, target });
    const videoSource = new CanvasSource(canvas, {
      codec: videoCodec,
      bitrate: QUALITY_HIGH,
      keyFrameInterval: 2,
      sizeChangeBehavior: 'passThrough',
    });
    output.addVideoTrack(videoSource, { frameRate });

    let audioSource = null;
    let audioTrack = null;
    let audioDecoderConfig = null;
    try {
      audioTrack = await input.getPrimaryAudioTrack();
      if (audioTrack) {
        const audioCodec = await audioTrack.getCodec();
        audioDecoderConfig = await audioTrack.getDecoderConfig().catch(() => null);
        const supportedAudio = typeof outputFormat.getSupportedAudioCodecs === 'function'
          ? outputFormat.getSupportedAudioCodecs()
          : null;
        const isCodecCompatible = !supportedAudio || !audioCodec || supportedAudio.includes(audioCodec);
        if (audioCodec && audioDecoderConfig && isCodecCompatible) {
          audioSource = new EncodedAudioPacketSource(audioCodec);
          output.addAudioTrack(audioSource);
        }
      }
    } catch {
      audioSource = null;
    }

    await output.start();

    const fallbackDur = frameRate > 0 ? 1 / frameRate : 1 / 30;
    const sink = new VideoSampleSink(videoTrack);
    let firstTimestamp = null;
    let lastTimestamp = -1;
    for await (const sample of sink.samples()) {
      if (firstTimestamp === null) firstTimestamp = sample.timestamp;
      let timestamp = sample.timestamp - firstTimestamp;
      if (!(timestamp >= 0)) timestamp = 0;
      if (timestamp <= lastTimestamp) timestamp = lastTimestamp + fallbackDur;
      const dur = Number.isFinite(sample.duration) && sample.duration > 0 ? sample.duration : fallbackDur;
      lastTimestamp = timestamp;

      sample.draw(ctx, 0, 0, width, height);
      sample.close();

      const px = ctx.getImageData(roi.x, roi.y, roi.width, roi.height);
      removeWatermark(px, alpha, region);
      if (ringData && edgeStrength > 0) {
        cleanupWatermarkEdgeOutline(px, ringData, region, edgeStrength, true);
      }

      // Force GPU texture sync for WebCodecs by using ImageBitmap
      const bmp = await createImageBitmap(px);
      ctx.drawImage(bmp, roi.x, roi.y);
      bmp.close();

      await videoSource.add(timestamp, dur);
      if (duration) onProgress({ progress: Math.min(0.99, timestamp / duration) });
    }
    videoSource.close();

    if (audioSource) {
      try {
        const offset = firstTimestamp ?? 0;
        const aSink = new EncodedPacketSink(audioTrack);
        let isFirstAudio = true;
        let lastAudioTs = -1;
        for await (const packet of aSink.packets()) {
          let newTs = packet.timestamp - offset;
          if (newTs < 0) continue;
          if (newTs <= lastAudioTs) newTs = lastAudioTs + 1e-6;
          lastAudioTs = newTs;
          let outPacket = packet;
          if (newTs !== packet.timestamp && typeof packet.clone === 'function') {
            outPacket = packet.clone({ timestamp: newTs });
          }
          await audioSource.add(
            outPacket,
            isFirstAudio && audioDecoderConfig ? { decoderConfig: audioDecoderConfig } : undefined
          );
          isFirstAudio = false;
        }
      } catch (e) {
        console.warn('Audio passthrough failed.', e);
      } finally {
        audioSource.close();
      }
    }

    await output.finalize();
    input.dispose?.();

    if (!target.buffer) {
      URL.revokeObjectURL(originalUrl);
      throw new Error('Video export produced no output.');
    }

    const ext = useWebM ? 'webm' : 'mp4';
    const mime = useWebM ? 'video/webm' : 'video/mp4';
    const blob = new Blob([target.buffer], { type: mime });
    onProgress({ progress: 1 });

    return {
      blob,
      url: URL.createObjectURL(blob),
      originalUrl,
      ext,
      mime,
      width,
      height,
    };
  }
}

// ── 4. App Controller & Event Handlers ──
let currentTab = 'image';
let watermarkEngine = null;
let videoEngine = null;

const IMG_PRESETS = {
  new: { gain: 0.6, offsetX: -128, offsetY: -128, sizeScale: 1, edgeClean: 100 },
  classic: { gain: 1, offsetX: 0, offsetY: 0, sizeScale: 1, edgeClean: 100 }
};

const VIDEO_PRESETS = {
  veo: { gain: 0.6, offsetX: -24, offsetY: -24, sizeScale: 1, edgeClean: 100 },
  corner: { gain: 0.6, offsetX: 0, offsetY: 0, sizeScale: 1, edgeClean: 100 },
  sparkle: { gain: 0.6, offsetX: 0, offsetY: 0, sizeScale: 1, edgeClean: 100 }
};

function getAdaptiveImagePreset(presetKey, width = 1536, height = 1536) {
  if (presetKey === 'classic') {
    return { gain: 1.0, offsetX: 0, offsetY: 0, sizeScale: 1.0, edgeClean: 100 };
  }
  if (presetKey === 'flow') {
    const imgBase = getWatermarkInfo(width, height);
    const minDim = Math.min(width, height || width);
    const veoSize = Math.max(24, Math.min(Math.round(minDim / 15), minDim));
    const veoMargin = Math.round(minDim / 10);
    const veoX = Math.max(0, width - veoMargin - veoSize);
    const veoY = Math.max(0, height - veoMargin - veoSize);
    const scale = Math.max(0.5, Math.min(2.5, Math.round((veoSize / imgBase.size) * 100) / 100));
    return {
      gain: 0.6,
      offsetX: veoX - imgBase.x,
      offsetY: veoY - imgBase.y,
      sizeScale: scale,
      edgeClean: 100
    };
  }
  const minDim = Math.min(width, height || width);
  const scaleRatio = Math.max(0.25, Math.min(1.5, minDim / 1536));
  const adaptiveOffset = Math.round(-128 * scaleRatio);
  return {
    gain: 0.6,
    offsetX: adaptiveOffset,
    offsetY: adaptiveOffset,
    sizeScale: 1.0,
    edgeClean: 100
  };
}

function getAdaptiveVideoPreset(presetKey, width = 720, height = 720) {
  if (presetKey === 'corner') {
    return { gain: 0.6, offsetX: 0, offsetY: 0, sizeScale: 1.0, edgeClean: 100 };
  }
  if (presetKey === 'sparkle') {
    const minDim = Math.min(width, height || width);
    const m = Math.max(16, Math.round(192 * (minDim / 1536)));
    const s = Math.max(24, Math.round(96 * (minDim / 1536)));
    const baseDim = Math.min(width, height);
    const veoBase = {
      size: Math.max(24, Math.min(Math.round(baseDim / 15), baseDim)),
      margin: Math.round(baseDim / 10),
    };
    const baseX = Math.max(0, width - veoBase.margin - veoBase.size);
    const baseY = Math.max(0, height - veoBase.margin - veoBase.size);
    return {
      gain: 0.6,
      offsetX: Math.max(0, width - m - s) - baseX,
      offsetY: Math.max(0, height - m - s) - baseY,
      sizeScale: 1.0,
      edgeClean: 100
    };
  }
  const minDim = Math.min(width, height || width);
  const scaleRatio = Math.max(0.3, Math.min(1.5, minDim / 720));
  const adaptiveOffset = Math.round(-24 * scaleRatio);
  return {
    gain: 0.6,
    offsetX: adaptiveOffset,
    offsetY: adaptiveOffset,
    sizeScale: 1.0,
    edgeClean: 100
  };
}

// ── Advanced Watermark Auto-Detection System (Fused Multi-Scale, Gradient & Dual-Polarity) ──

const alphaTemplateCache = new Map();

function getAlphaTemplateData(bgImg, size) {
  if (alphaTemplateCache.has(size)) {
    return alphaTemplateCache.get(size);
  }
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const cx = c.getContext('2d', { willReadFrequently: true });
  cx.imageSmoothingEnabled = true;
  cx.imageSmoothingQuality = 'high';
  cx.drawImage(bgImg, 0, 0, size, size);
  const raw = cx.getImageData(0, 0, size, size).data;

  const alphas = new Float32Array(size * size);
  for (let i = 0; i < alphas.length; i++) {
    const o = i * 4;
    const maxChan = Math.max(raw[o], raw[o + 1], raw[o + 2]);
    alphas[i] = maxChan <= 6 ? 0 : (maxChan - 2) / 255.0;
  }

  const gradMag = new Float32Array(size * size);
  for (let r = 1; r < size - 1; r++) {
    for (let col = 1; col < size - 1; col++) {
      const idx = r * size + col;
      const gx = alphas[idx + 1] - alphas[idx - 1];
      const gy = alphas[(r + 1) * size + col] - alphas[(r - 1) * size + col];
      gradMag[idx] = Math.sqrt(gx * gx + gy * gy);
    }
  }

  const template = { raw, alphas, gradMag, size };
  alphaTemplateCache.set(size, template);
  return template;
}

function evaluateCandidateMatch(imageData, width, height, bgImg, box, fullRes = false) {
  const { x, y, size } = box;
  if (x < 0 || y < 0 || x + size > width || y + size > height || size <= 0) {
    return { score: -1, variance: 0 };
  }

  const template = getAlphaTemplateData(bgImg, size);
  const { alphas, gradMag } = template;

  let sumL = 0, sumA = 0;
  let sumL2 = 0, sumA2 = 0;
  let sumLA = 0;

  let sumInvL = 0;
  let sumInvL2 = 0;
  let sumInvLA = 0;

  let sumG = 0, sumGA = 0;
  let sumG2 = 0, sumGA2 = 0;
  let sumGGA = 0;

  let n = 0;
  let nGrad = 0;

  const step = fullRes ? 1 : (size > 80 ? 2 : 1);

  for (let r = 0; r < size; r += step) {
    const imgRow = y + r;
    for (let col = 0; col < size; col += step) {
      const imgCol = x + col;
      const imgIdx = (imgRow * width + imgCol) * 4;
      const alphaIdx = r * size + col;

      const rVal = imageData.data[imgIdx];
      const gVal = imageData.data[imgIdx + 1];
      const bVal = imageData.data[imgIdx + 2];
      const lum = 0.299 * rVal + 0.587 * gVal + 0.114 * bVal;
      const invLum = 255.0 - lum;
      const alpha = alphas[alphaIdx];

      sumL += lum;
      sumA += alpha;
      sumL2 += lum * lum;
      sumA2 += alpha * alpha;
      sumLA += lum * alpha;

      sumInvL += invLum;
      sumInvL2 += invLum * invLum;
      sumInvLA += invLum * alpha;
      n++;

      // Gradient analysis (high-frequency diamond sparkle edges)
      if (r > 0 && r < size - 1 && col > 0 && col < size - 1 && imgRow > 0 && imgRow < height - 1 && imgCol > 0 && imgCol < width - 1) {
        const leftIdx = (imgRow * width + (imgCol - 1)) * 4;
        const rightIdx = (imgRow * width + (imgCol + 1)) * 4;
        const upIdx = ((imgRow - 1) * width + imgCol) * 4;
        const downIdx = ((imgRow + 1) * width + imgCol) * 4;

        const lumLeft = 0.299 * imageData.data[leftIdx] + 0.587 * imageData.data[leftIdx + 1] + 0.114 * imageData.data[leftIdx + 2];
        const lumRight = 0.299 * imageData.data[rightIdx] + 0.587 * imageData.data[rightIdx + 1] + 0.114 * imageData.data[rightIdx + 2];
        const lumUp = 0.299 * imageData.data[upIdx] + 0.587 * imageData.data[upIdx + 1] + 0.114 * imageData.data[upIdx + 2];
        const lumDown = 0.299 * imageData.data[downIdx] + 0.587 * imageData.data[downIdx + 1] + 0.114 * imageData.data[downIdx + 2];

        const gx = lumRight - lumLeft;
        const gy = lumDown - lumUp;
        const imgGrad = Math.sqrt(gx * gx + gy * gy);
        const aGrad = gradMag[alphaIdx];

        sumG += imgGrad;
        sumGA += aGrad;
        sumG2 += imgGrad * imgGrad;
        sumGA2 += aGrad * aGrad;
        sumGGA += imgGrad * aGrad;
        nGrad++;
      }
    }
  }

  if (n === 0) return { score: -1, variance: 0 };

  const meanL = sumL / n;
  const meanA = sumA / n;
  const varL = Math.max(0, sumL2 / n - meanL * meanL);
  const varA = Math.max(0, sumA2 / n - meanA * meanA);

  if (varA <= 0.0001) {
    return { score: 0, variance: varL };
  }

  // White polarity NCC
  let nccWhite = 0;
  if (varL > 0.5) {
    const covLA = sumLA / n - meanL * meanA;
    nccWhite = covLA / Math.sqrt(varL * varA);
  }

  // Dark polarity NCC (for bright white backgrounds)
  let nccDark = 0;
  const meanInvL = sumInvL / n;
  const varInvL = Math.max(0, sumInvL2 / n - meanInvL * meanInvL);
  if (varInvL > 0.5 && meanL > 160) {
    const covInvLA = sumInvLA / n - meanInvL * meanA;
    nccDark = covInvLA / Math.sqrt(varInvL * varA);
  }

  const nccLum = Math.max(nccWhite, nccDark);

  // Gradient edge NCC
  let nccGrad = 0;
  if (nGrad > 10) {
    const meanG = sumG / nGrad;
    const meanGA = sumGA / nGrad;
    const varG = Math.max(0, sumG2 / nGrad - meanG * meanG);
    const varGA = Math.max(0, sumGA2 / nGrad - meanGA * meanGA);
    if (varG > 0.5 && varGA > 0.0001) {
      const covGGA = sumGGA / nGrad - meanG * meanGA;
      nccGrad = Math.max(0, covGGA / Math.sqrt(varG * varGA));
    }
  }

  let fusedScore = (nccLum * 0.65) + (nccGrad * 0.35);
  if (varL < 20) {
    fusedScore = Math.max(fusedScore, (nccLum * 0.40) + (nccGrad * 0.60));
  }

  return { score: Math.max(0, fusedScore), variance: varL };
}

function solveOptimalGain(imageData, width, height, bgImg, box, fallbackGain = 0.6) {
  const { x, y, size } = box;
  if (x < 0 || y < 0 || x + size > width || y + size > height || size <= 0) {
    return fallbackGain;
  }

  const template = getAlphaTemplateData(bgImg, size);
  const { alphas } = template;
  let maxA = 0;
  for (let i = 0; i < alphas.length; i++) {
    if (alphas[i] > maxA) maxA = alphas[i];
  }
  if (maxA <= 0.01) return fallbackGain;

  const lumArr = new Float32Array(size * size);
  const bgSamples = [];
  let hasStar = 0;

  for (let r = 0; r < size; r++) {
    const imgRow = y + r;
    for (let col = 0; col < size; col++) {
      const idx = r * size + col;
      const imgIdx = (imgRow * width + (x + col)) * 4;
      const lum = 0.299 * imageData.data[imgIdx] + 0.587 * imageData.data[imgIdx + 1] + 0.114 * imageData.data[imgIdx + 2];
      lumArr[idx] = lum;
      const na = alphas[idx] / maxA;
      if (na < 0.01) {
        bgSamples.push(lum);
      } else if (na >= 0.45) {
        hasStar++;
      }
    }
  }

  if (bgSamples.length < 20 || hasStar < 10) return fallbackGain;
  // Use median background luminance so a bright towel/object in one corner does not skew the estimate
  bgSamples.sort((a, b) => a - b);
  const bgMedian = bgSamples[(bgSamples.length * 0.5) | 0];
  if (bgMedian > 246) return fallbackGain;

  const evalGain = (g) => {
    let sumB = 0, sumA = 0, sumBA = 0, n = 0;
    let sumCore = 0, nCore = 0;
    let clampPenalty = 0;
    for (let i = 0; i < lumArr.length; i++) {
      const rawA = alphas[i];
      if (rawA < 0.015) continue;
      const alpha = Math.min(0.985, rawA * g);
      const rawHat = (lumArr[i] - alpha * 255) / (1.0 - alpha);
      if (rawHat < -8 && bgMedian > 30) clampPenalty += (-rawHat - 8);
      const bHat = Math.max(0, Math.min(255, rawHat));
      sumB += bHat;
      sumA += rawA;
      sumBA += bHat * rawA;
      n++;
      if (rawA / maxA >= 0.50) {
        sumCore += bHat;
        nCore++;
      }
    }
    if (n < 10 || nCore < 5) return Infinity;
    const meanB = sumB / n;
    const meanA = sumA / n;
    const covBA = (sumBA / n) - (meanB * meanA);
    const coreDiff = (sumCore / nCore) - bgMedian;
    return Math.abs(covBA) * 4.0 + Math.abs(coreDiff) * 0.65 + (clampPenalty / n) * 2.0;
  };

  let bestGain = fallbackGain;
  let bestErr = Infinity;
  for (let g = 0.30; g <= 1.85; g += 0.05) {
    const err = evalGain(g);
    if (err < bestErr) {
      bestErr = err;
      bestGain = g;
    }
  }
  const start = Math.max(0.25, bestGain - 0.06);
  const end = Math.min(1.90, bestGain + 0.06);
  for (let g = start; g <= end; g += 0.01) {
    const err = evalGain(g);
    if (err < bestErr) {
      bestErr = err;
      bestGain = g;
    }
  }
  return Math.round(bestGain * 100) / 100;
}

function sampleTemplateBilinear(alphas, size, r, c) {
  const r0 = Math.floor(r);
  const c0 = Math.floor(c);
  const dr = r - r0;
  const dc = c - c0;
  const get = (rr, cc) => (rr >= 0 && rr < size && cc >= 0 && cc < size) ? alphas[rr * size + cc] : 0;
  const a00 = get(r0, c0);
  const a01 = get(r0, c0 + 1);
  const a10 = get(r0 + 1, c0);
  const a11 = get(r0 + 1, c0 + 1);
  return (a00 * (1 - dc) + a01 * dc) * (1 - dr) + (a10 * (1 - dc) + a11 * dc) * dr;
}

function evalUnblendContourError(imageData, width, height, bgImg, x, y, size, gain, subX = 0, subY = 0) {
  if (x < 2 || y < 2 || x + size + 2 > width || y + size + 2 > height || size < 16) return Infinity;
  const { alphas } = getAlphaTemplateData(bgImg, size);
  let maxA = 0;
  for (let i = 0; i < alphas.length; i++) {
    if (alphas[i] > maxA) maxA = alphas[i];
  }
  if (maxA <= 0.01) return Infinity;

  const pad = 2;
  const pw = size + pad * 2;
  const unblended = new Float32Array(pw * pw);
  const alphaPatch = new Float32Array(pw * pw);

  for (let pr = 0; pr < pw; pr++) {
    const imgRow = y - pad + pr;
    const tr = pr - pad - subY;
    for (let pc = 0; pc < pw; pc++) {
      const imgCol = x - pad + pc;
      const tc = pc - pad - subX;
      const rawA = (tr >= -0.5 && tr < size - 0.5 && tc >= -0.5 && tc < size - 0.5)
        ? sampleTemplateBilinear(alphas, size, tr, tc)
        : 0;
      const pIdx = pr * pw + pc;
      alphaPatch[pIdx] = rawA;
      const imgIdx = (imgRow * width + imgCol) * 4;
      const lum = 0.299 * imageData.data[imgIdx] + 0.587 * imageData.data[imgIdx + 1] + 0.114 * imageData.data[imgIdx + 2];
      const a = Math.min(0.985, rawA * gain);
      unblended[pIdx] = a >= 0.002 ? Math.max(0, Math.min(255, (lum - a * 255) / (1.0 - a))) : lum;
    }
  }

  let errSum = 0;
  let count = 0;
  const lowThresh = maxA * 0.05;
  const highThresh = maxA * 0.85;
  for (let pr = 1; pr < pw - 1; pr++) {
    for (let pc = 1; pc < pw - 1; pc++) {
      const idx = pr * pw + pc;
      const a = alphaPatch[idx];
      if (a >= lowThresh && a <= highThresh) {
        const lap = unblended[idx] - 0.25 * (unblended[idx - 1] + unblended[idx + 1] + unblended[idx - pw] + unblended[idx + pw]);
        errSum += lap * lap;
        count++;
      }
    }
  }
  return count > 0 ? errSum / count : Infinity;
}

function refineAlignmentByUnblend(imageData, width, height, bgImg, initX, initY, initSize, baseGain) {
  let bestX = initX;
  let bestY = initY;
  let bestSize = initSize;
  let bestErr = evalUnblendContourError(imageData, width, height, bgImg, bestX, bestY, bestSize, baseGain, 0, 0);

  // Integer 1px & 1px-size search around initial candidate
  for (let ds = -2; ds <= 2; ds++) {
    const s = Math.max(16, Math.min(Math.min(width, height) - 8, initSize + ds));
    for (let dy = -3; dy <= 3; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        const tx = Math.max(2, Math.min(width - s - 2, initX + dx));
        const ty = Math.max(2, Math.min(height - s - 2, initY + dy));
        const err = evalUnblendContourError(imageData, width, height, bgImg, tx, ty, s, baseGain, 0, 0);
        if (err < bestErr) {
          bestErr = err;
          bestX = tx;
          bestY = ty;
          bestSize = s;
        }
      }
    }
  }

  // Sub-pixel 0.25px refinement
  let bestSubX = 0;
  let bestSubY = 0;
  const subSteps = [-0.5, -0.25, 0, 0.25, 0.5];
  for (const sy of subSteps) {
    for (const sx of subSteps) {
      const err = evalUnblendContourError(imageData, width, height, bgImg, bestX, bestY, bestSize, baseGain, sx, sy);
      if (err < bestErr) {
        bestErr = err;
        bestSubX = sx;
        bestSubY = sy;
      }
    }
  }

  return { x: bestX, y: bestY, size: bestSize, subX: bestSubX, subY: bestSubY };
}

function detectWatermarkCandidate(imageData, width, height, bgImg) {
  const minDim = Math.min(width, height);
  const baseRatio = minDim / 1536;
  const base = getWatermarkInfo(width, height);

  // Candidate Layout Families with Bayesian Priors:
  const layoutFamilies = [
    // 1. Gemini & Nano Banana Adaptive Inset (12.5% Inset)
    {
      presetKey: 'new',
      name: 'Gemini & Nano Banana (Adaptive)',
      baseSize: base.size,
      calcPos: (s) => {
        const m = Math.max(8, Math.round(192 * baseRatio));
        return { x: Math.max(0, width - m - s), y: Math.max(0, height - m - s) };
      },
      gain: 0.6,
      prior: 1.08
    },
    // 2. Classic Corner Adaptive (4.16% Margin)
    {
      presetKey: 'classic',
      name: 'Classic Corner (Adaptive)',
      baseSize: base.size,
      calcPos: (s) => {
        const m = Math.max(8, Math.round(64 * baseRatio));
        return { x: Math.max(0, width - m - s), y: Math.max(0, height - m - s) };
      },
      gain: 1.0,
      prior: 1.04
    },
    // 3. Google Flow / Veo Frame (Bottom-Right 10% Margin)
    {
      presetKey: 'flow',
      name: 'Google Flow / Veo Frame',
      baseSize: Math.max(24, Math.min(Math.round(minDim / 15), minDim)),
      calcPos: (s) => {
        const m = Math.round(minDim / 10);
        return { x: Math.max(0, width - m - s), y: Math.max(0, height - m - s) };
      },
      gain: 0.6,
      prior: 1.03
    },
    // 4. Fixed Standard (96px watermark regardless of crop/resize)
    {
      presetKey: 'new',
      name: 'Gemini & Nano Banana (Fixed 96px Inset)',
      baseSize: 96,
      calcPos: (s) => {
        const m = minDim >= 1400 ? 192 : Math.round(128 * Math.max(0.5, minDim / 1024));
        return { x: Math.max(0, width - m - s), y: Math.max(0, height - m - s) };
      },
      gain: 0.6,
      prior: 1.02
    },
    // 5. Fixed 96px Classic Corner
    {
      presetKey: 'classic',
      name: 'Classic Corner (Fixed 96px)',
      baseSize: 96,
      calcPos: (s) => {
        const m = minDim >= 1024 ? 64 : 32;
        return { x: Math.max(0, width - m - s), y: Math.max(0, height - m - s) };
      },
      gain: 1.0,
      prior: 1.01
    }
  ];

  // Multi-Scale search pyramid: 0.55x to 1.70x
  const scalePyramid = [0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.50, 1.70];

  let bestMatch = null;
  let bestScore = -1;

  for (const layout of layoutFamilies) {
    for (const scale of scalePyramid) {
      const s = Math.max(16, Math.min(Math.round(layout.baseSize * scale), Math.min(width, height) - 8));
      const pos = layout.calcPos(s);
      const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: pos.x, y: pos.y, size: s });
      const weightedScore = score * (layout.prior || 1.0);

      if (weightedScore > bestScore) {
        bestScore = weightedScore;
        bestMatch = {
          layout,
          size: s,
          scale,
          x: pos.x,
          y: pos.y,
          score: weightedScore
        };
      }
    }
  }

  // If prior layouts had a weak score (e.g. cropped/portrait photo), scan the bottom-right quadrant broadly
  if (!bestMatch || bestMatch.score < 0.45) {
    const scanSizes = [...new Set([
      Math.max(24, Math.round(96 * baseRatio)),
      Math.max(24, Math.round(minDim / 15)),
      64, 72, 84, 96
    ])].filter(s => s >= 16 && s < minDim - 8);
    const maxSpanX = Math.min(width - 16, Math.round(minDim * 0.34));
    const maxSpanY = Math.min(height - 16, Math.round(minDim * 0.34));
    for (const s of scanSizes) {
      const stepScan = Math.max(8, Math.round(s / 8));
      for (let my = 8; my <= maxSpanY; my += stepScan) {
        const ty = Math.max(0, height - my - s);
        for (let mx = 8; mx <= maxSpanX; mx += stepScan) {
          const tx = Math.max(0, width - mx - s);
          const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: tx, y: ty, size: s });
          if (score > bestScore) {
            bestScore = score;
            bestMatch = {
              layout: layoutFamilies[0],
              size: s,
              scale: s / base.size,
              x: tx,
              y: ty,
              score
            };
          }
        }
      }
    }
  }

  // Refinement: Coarse (±24px, step 4) followed by 1px precision pass & unblend contour minimization
  if (bestMatch && bestMatch.score > 0.05) {
    let refinedX = bestMatch.x;
    let refinedY = bestMatch.y;
    let refinedSize = bestMatch.size;
    let refinedScore = bestMatch.score;

    const fineSizes = [
      Math.max(16, Math.round(bestMatch.size * 0.90)),
      Math.max(16, Math.round(bestMatch.size * 0.95)),
      bestMatch.size,
      Math.min(Math.min(width, height) - 8, Math.round(bestMatch.size * 1.05)),
      Math.min(Math.min(width, height) - 8, Math.round(bestMatch.size * 1.10))
    ];
    const uniqueSizes = [...new Set(fineSizes)];

    const coarseRange = bestMatch.score < 0.55 ? 24 : 16;
    for (const testSize of uniqueSizes) {
      for (let dy = -coarseRange; dy <= coarseRange; dy += 4) {
        for (let dx = -coarseRange; dx <= coarseRange; dx += 4) {
          const testX = Math.max(0, Math.min(width - testSize, bestMatch.x + dx));
          const testY = Math.max(0, Math.min(height - testSize, bestMatch.y + dy));
          const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: testX, y: testY, size: testSize });
          const weightedScore = score * (bestMatch.layout.prior || 1.0);

          if (weightedScore > refinedScore) {
            refinedScore = weightedScore;
            refinedX = testX;
            refinedY = testY;
            refinedSize = testSize;
          }
        }
      }
    }

    // Stage 2: 1-pixel & 1px-size precision refinement (full resolution step=1)
    const pxBaseX = refinedX;
    const pxBaseY = refinedY;
    const pxBaseSize = refinedSize;
    const pxSizes = [-3, -2, -1, 0, 1, 2, 3]
      .map(d => Math.max(16, Math.min(Math.min(width, height) - 8, pxBaseSize + d)));
    for (const testSize of [...new Set(pxSizes)]) {
      for (let dy = -4; dy <= 4; dy++) {
        for (let dx = -4; dx <= 4; dx++) {
          const testX = Math.max(0, Math.min(width - testSize, pxBaseX + dx));
          const testY = Math.max(0, Math.min(height - testSize, pxBaseY + dy));
          const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: testX, y: testY, size: testSize }, true);
          const weightedScore = score * (bestMatch.layout.prior || 1.0);

          if (weightedScore > refinedScore) {
            refinedScore = weightedScore;
            refinedX = testX;
            refinedY = testY;
            refinedSize = testSize;
          }
        }
      }
    }

    let optimalGain = refinedScore >= 0.10
      ? solveOptimalGain(imageData, width, height, bgImg, { x: refinedX, y: refinedY, size: refinedSize }, bestMatch.layout.gain || 0.6)
      : (bestMatch.layout.gain || 0.6);

    let subX = 0;
    let subY = 0;
    if (refinedScore >= 0.10) {
      const unblendAligned = refineAlignmentByUnblend(imageData, width, height, bgImg, refinedX, refinedY, refinedSize, optimalGain);
      refinedX = unblendAligned.x;
      refinedY = unblendAligned.y;
      refinedSize = unblendAligned.size;
      subX = unblendAligned.subX;
      subY = unblendAligned.subY;
      optimalGain = solveOptimalGain(imageData, width, height, bgImg, { x: refinedX, y: refinedY, size: refinedSize }, optimalGain);
    }

    const calculatedScale = Math.round((refinedSize / base.size) * 100) / 100;

    return {
      matchFound: refinedScore >= 0.10,
      score: Math.min(1.0, refinedScore),
      presetKey: bestMatch.layout.presetKey,
      name: `${bestMatch.layout.name} (${refinedSize}px)`,
      offsetX: refinedX - base.x,
      offsetY: refinedY - base.y,
      sizeScale: Math.max(0.5, Math.min(2.5, calculatedScale)),
      gain: optimalGain,
      subX,
      subY,
    };
  }

  const fallbackOffset = Math.round(-128 * baseRatio);
  return {
    matchFound: false,
    score: bestScore > 0 ? bestScore : 0,
    presetKey: 'new',
    name: 'Gemini & Nano Banana (Adaptive)',
    offsetX: fallbackOffset,
    offsetY: fallbackOffset,
    sizeScale: 1.0,
    gain: 0.6,
    subX: 0,
    subY: 0,
  };
}

function detectVideoWatermarkCandidate(imageData, width, height, bgImg) {
  const baseDim = Math.min(width, height);
  const veoBase = {
    size: Math.max(24, Math.min(Math.round(baseDim / 15), baseDim)),
    margin: Math.round(baseDim / 10),
  };

  const layoutFamilies = [
    // 1. Gemini Omni & Google Flow Adaptive Inset
    {
      presetKey: 'veo',
      name: 'Gemini Omni & Google Flow (Adaptive Inset)',
      baseSize: veoBase.size,
      calcPos: (s) => {
        const adaptiveOffset = Math.round(-24 * (baseDim / 720));
        const baseX = Math.max(0, width - veoBase.margin - veoBase.size);
        const baseY = Math.max(0, height - veoBase.margin - veoBase.size);
        return {
          x: Math.max(0, Math.min(width - s, baseX + adaptiveOffset)),
          y: Math.max(0, Math.min(height - s, baseY + adaptiveOffset))
        };
      },
      gain: 0.6,
      prior: 1.06
    },
    // 2. Veo Classic Corner
    {
      presetKey: 'corner',
      name: 'Gemini Veo & Flow (Corner)',
      baseSize: veoBase.size,
      calcPos: (s) => {
        const baseX = Math.max(0, width - veoBase.margin - veoBase.size);
        const baseY = Math.max(0, height - veoBase.margin - veoBase.size);
        return {
          x: Math.max(0, Math.min(width - s, baseX)),
          y: Math.max(0, Math.min(height - s, baseY))
        };
      },
      gain: 0.6,
      prior: 1.02
    },
    // 3. Gemini Sparkle Image-style on Video
    {
      presetKey: 'sparkle',
      name: 'Gemini Sparkle (Standard Video)',
      baseSize: Math.max(24, Math.round(96 * (baseDim / 1536))),
      calcPos: (s) => {
        const m = Math.max(16, Math.round(192 * (baseDim / 1536)));
        return {
          x: Math.max(0, width - m - s),
          y: Math.max(0, height - m - s)
        };
      },
      gain: 0.6,
      prior: 1.01
    }
  ];

  const scalePyramid = [0.65, 0.85, 1.00, 1.20, 1.45];

  let bestMatch = null;
  let bestScore = -1;

  for (const layout of layoutFamilies) {
    for (const scale of scalePyramid) {
      const s = Math.max(16, Math.min(Math.round(layout.baseSize * scale), Math.min(width, height) - 8));
      const pos = layout.calcPos(s);
      const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: pos.x, y: pos.y, size: s });
      const weightedScore = score * (layout.prior || 1.0);

      if (weightedScore > bestScore) {
        bestScore = weightedScore;
        bestMatch = {
          layout,
          size: s,
          scale,
          x: pos.x,
          y: pos.y,
          score: weightedScore
        };
      }
    }
  }

  const baseX = Math.max(0, width - veoBase.margin - veoBase.size);
  const baseY = Math.max(0, height - veoBase.margin - veoBase.size);

  if (bestMatch && bestMatch.score > 0.05) {
    let refinedX = bestMatch.x;
    let refinedY = bestMatch.y;
    let refinedSize = bestMatch.size;
    let refinedScore = bestMatch.score;

    const fineSizes = [
      Math.max(16, Math.round(bestMatch.size * 0.92)),
      bestMatch.size,
      Math.min(Math.min(width, height) - 8, Math.round(bestMatch.size * 1.08))
    ];
    const uniqueSizes = [...new Set(fineSizes)];

    for (const testSize of uniqueSizes) {
      for (let dy = -16; dy <= 16; dy += 4) {
        for (let dx = -16; dx <= 16; dx += 4) {
          const testX = Math.max(0, Math.min(width - testSize, bestMatch.x + dx));
          const testY = Math.max(0, Math.min(height - testSize, bestMatch.y + dy));
          const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: testX, y: testY, size: testSize });
          const weightedScore = score * (bestMatch.layout.prior || 1.0);

          if (weightedScore > refinedScore) {
            refinedScore = weightedScore;
            refinedX = testX;
            refinedY = testY;
            refinedSize = testSize;
          }
        }
      }
    }

    // Stage 2: 1-pixel & 1px-size precision refinement (full resolution step=1)
    const pxBaseX = refinedX;
    const pxBaseY = refinedY;
    const pxBaseSize = refinedSize;
    const pxSizes = [-2, -1, 0, 1, 2]
      .map(d => Math.max(16, Math.min(Math.min(width, height) - 8, pxBaseSize + d)));
    for (const testSize of [...new Set(pxSizes)]) {
      for (let dy = -4; dy <= 4; dy++) {
        for (let dx = -4; dx <= 4; dx++) {
          const testX = Math.max(0, Math.min(width - testSize, pxBaseX + dx));
          const testY = Math.max(0, Math.min(height - testSize, pxBaseY + dy));
          const { score } = evaluateCandidateMatch(imageData, width, height, bgImg, { x: testX, y: testY, size: testSize }, true);
          const weightedScore = score * (bestMatch.layout.prior || 1.0);

          if (weightedScore > refinedScore) {
            refinedScore = weightedScore;
            refinedX = testX;
            refinedY = testY;
            refinedSize = testSize;
          }
        }
      }
    }

    let optimalGain = refinedScore >= 0.08
      ? solveOptimalGain(imageData, width, height, bgImg, { x: refinedX, y: refinedY, size: refinedSize }, bestMatch.layout.gain || 0.6)
      : (bestMatch.layout.gain || 0.6);

    let subX = 0;
    let subY = 0;
    if (refinedScore >= 0.08) {
      const unblendAligned = refineAlignmentByUnblend(imageData, width, height, bgImg, refinedX, refinedY, refinedSize, optimalGain);
      refinedX = unblendAligned.x;
      refinedY = unblendAligned.y;
      refinedSize = unblendAligned.size;
      subX = unblendAligned.subX;
      subY = unblendAligned.subY;
      optimalGain = solveOptimalGain(imageData, width, height, bgImg, { x: refinedX, y: refinedY, size: refinedSize }, optimalGain);
    }

    const calculatedScale = Math.round((refinedSize / veoBase.size) * 100) / 100;

    return {
      matchFound: refinedScore >= 0.08,
      score: Math.min(1.0, refinedScore),
      presetKey: bestMatch.layout.presetKey,
      name: `${bestMatch.layout.name} (${refinedSize}px)`,
      offsetX: refinedX - baseX,
      offsetY: refinedY - baseY,
      sizeScale: Math.max(0.5, Math.min(2.5, calculatedScale)),
      gain: optimalGain,
      subX,
      subY,
    };
  }

  const fallbackOffset = Math.round(-24 * (baseDim / 720));
  return {
    matchFound: false,
    score: bestScore > 0 ? bestScore : 0,
    presetKey: 'veo',
    name: 'Gemini Omni & Google Flow (Adaptive Inset)',
    offsetX: fallbackOffset,
    offsetY: fallbackOffset,
    sizeScale: 1.0,
    gain: 0.6,
    subX: 0,
    subY: 0,
  };
}

function smoothScrollTo(element, offset = 75) {
  if (!element) return;
  setTimeout(() => {
    const rect = element.getBoundingClientRect();
    const scrollTop = window.pageYOffset || document.documentElement.scrollTop;
    const targetY = rect.top + scrollTop - offset;
    window.scrollTo({
      top: Math.max(0, targetY),
      behavior: 'smooth'
    });
  }, 100);
}

function init() {
  initTabs();
  initImageRemover();
  initVideoRemover();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}

function initTabs() {
  const tabImage = document.getElementById('tab-image');
  const tabVideo = document.getElementById('tab-video');
  const panelImage = document.getElementById('panel-image');
  const panelVideo = document.getElementById('panel-video');

  if (!tabImage || !tabVideo || !panelImage || !panelVideo) return;

  function switchTab(target, updateHash = false) {
    if (target === 'image') {
      currentTab = 'image';
      try { sessionStorage.setItem('activeTab', 'image'); } catch (e) { }
      tabImage.classList.add('active');
      tabVideo.classList.remove('active');
      panelImage.style.display = 'block';
      panelVideo.style.display = 'none';
      panelImage.classList.remove('hidden');
      panelVideo.classList.add('hidden');
      if (updateHash && window.location.hash.toLowerCase().includes('video')) {
        try {
          history.replaceState(null, '', window.location.pathname + window.location.search);
        } catch (e) { }
      }
    } else {
      currentTab = 'video';
      try { sessionStorage.setItem('activeTab', 'video'); } catch (e) { }
      tabVideo.classList.add('active');
      tabImage.classList.remove('active');
      panelVideo.style.display = 'block';
      panelImage.style.display = 'none';
      panelVideo.classList.remove('hidden');
      panelImage.classList.add('hidden');
      if (updateHash) {
        try {
          history.replaceState(null, '', window.location.pathname + window.location.search + '#video');
        } catch (e) { }
      }
    }
  }

  tabImage.onclick = (e) => {
    e.preventDefault();
    switchTab('image', true);
  };

  tabVideo.onclick = (e) => {
    e.preventDefault();
    switchTab('video', true);
  };

  // Deep-link check for video intent (from search engines or internal links)
  function checkUrlIntent() {
    const hash = (window.location.hash || '').toLowerCase();
    const urlParams = new URLSearchParams(window.location.search);
    const param = (urlParams.get('tab') || urlParams.get('type') || '').toLowerCase();

    if (hash === '#video' || hash === '#panel-video' || param === 'video') {
      switchTab('video');
      return true;
    }
    return false;
  }

  if (!checkUrlIntent()) {
    try {
      const savedTab = sessionStorage.getItem('activeTab');
      if (savedTab === 'video') {
        switchTab('video');
      } else if (savedTab === 'image') {
        switchTab('image');
      }
    } catch (e) { }
  }

  window.addEventListener('hashchange', () => {
    checkUrlIntent();
  });

  // Attach click listeners to any links pointing to video tab
  document.querySelectorAll('a[href="#panel-video"], a[href="#video"]').forEach(link => {
    link.addEventListener('click', () => {
      switchTab('video', true);
    });
  });

  // Attach click listeners to any links pointing to image tab
  document.querySelectorAll('a[href="#panel-image"], a[href="#image"]').forEach(link => {
    link.addEventListener('click', () => {
      switchTab('image', true);
    });
  });
}

// ── 5. Shared UI, ZIP & Interactive Preview Helpers ──
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function replaceExt(filename, newExt) {
  const cleanName = String(filename || 'output').replace(/\.[^.]+$/, '');
  return `clean_${cleanName}.${newExt}`;
}

function triggerDownload(url, filename) {
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function showToast(message, type = 'info') {
  let container = document.getElementById('app-toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'app-toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  toast.className = `app-toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.classList.add('fade-out');
    setTimeout(() => toast.remove(), 250);
  }, 4200);
}

// Pure-JS CRC32 & Store-mode ZIP builder (zero external dependencies)
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

async function createZipBlob(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  const now = new Date();
  const dosTime = ((now.getHours() & 0x1f) << 11) | ((now.getMinutes() & 0x3f) << 5) | ((now.getSeconds() >> 1) & 0x1f);
  const dosDate = (((Math.max(1980, now.getFullYear()) - 1980) & 0x7f) << 9) | (((now.getMonth() + 1) & 0x0f) << 5) | (now.getDate() & 0x1f);

  const usedNames = new Map();
  for (const entry of entries) {
    let name = entry.name || 'file';
    if (usedNames.has(name)) {
      const count = usedNames.get(name) + 1;
      usedNames.set(name, count);
      const dot = name.lastIndexOf('.');
      name = dot > 0 ? `${name.slice(0, dot)}_${count}${name.slice(dot)}` : `${name}_${count}`;
    } else {
      usedNames.set(name, 1);
    }

    const nameBytes = encoder.encode(name);
    const dataBytes = entry.blob instanceof Uint8Array
      ? entry.blob
      : new Uint8Array(await entry.blob.arrayBuffer());
    const crc = crc32(dataBytes);
    const size = dataBytes.length;

    // Local file header (30 bytes + name)
    const lfh = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(lfh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true); // version needed
    lv.setUint16(6, 0x0800, true); // UTF-8
    lv.setUint16(8, 0, true); // store (no compression)
    lv.setUint16(10, dosTime, true);
    lv.setUint16(12, dosDate, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    lfh.set(nameBytes, 30);

    localParts.push(lfh, dataBytes);

    // Central directory header (46 bytes + name)
    const cdh = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(cdh.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, dosTime, true);
    cv.setUint16(14, dosDate, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    cdh.set(nameBytes, 46);

    centralParts.push(cdh);
    offset += lfh.length + size;
  }

  let cdSize = 0;
  for (const part of centralParts) cdSize += part.length;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, cdSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, eocd], { type: 'application/zip' });
}

function initCompareStage(prefix) {
  const stage = document.getElementById(`${prefix}-compare-stage`);
  const afterPane = document.getElementById(`${prefix}-after-pane`);
  const divider = document.getElementById(`${prefix}-compare-divider`);
  const viewBtns = document.querySelectorAll(`.view-mode-btn[data-panel="${prefix}"]`);
  if (!stage || !afterPane || !divider) return { setPercent: () => {} };

  let splitPct = 50;
  let mode = 'split';

  function applySplit(pct) {
    splitPct = Math.max(2, Math.min(98, pct));
    stage.style.setProperty('--split-pos', `${splitPct}%`);
    divider.setAttribute('aria-valuenow', String(Math.round(splitPct)));
  }

  function setMode(nextMode) {
    mode = nextMode;
    stage.setAttribute('data-view', mode);
    viewBtns.forEach(b => b.classList.toggle('active', b.dataset.view === mode));
    if (mode === 'split') applySplit(splitPct);
  }

  viewBtns.forEach(btn => {
    btn.addEventListener('click', () => setMode(btn.dataset.view || 'split'));
  });

  let dragging = false;
  const updateFromClientX = (clientX) => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    applySplit(pct);
  };

  divider.addEventListener('pointerdown', (e) => {
    if (mode !== 'split') return;
    dragging = true;
    divider.setPointerCapture?.(e.pointerId);
    updateFromClientX(e.clientX);
    e.preventDefault();
  });

  stage.addEventListener('pointerdown', (e) => {
    if (mode !== 'split') return;
    dragging = true;
    updateFromClientX(e.clientX);
  });

  window.addEventListener('pointermove', (e) => {
    if (!dragging || mode !== 'split') return;
    updateFromClientX(e.clientX);
  });

  window.addEventListener('pointerup', () => {
    dragging = false;
  });

  divider.addEventListener('keydown', (e) => {
    if (mode !== 'split') return;
    if (e.key === 'ArrowLeft') { applySplit(splitPct - 3); e.preventDefault(); }
    if (e.key === 'ArrowRight') { applySplit(splitPct + 3); e.preventDefault(); }
  });

  applySplit(50);
  setMode('split');
  return { setPercent: applySplit, setMode };
}

function renderLivePreview({
  beforeCanvas,
  mainCanvas,
  zoomCanvas,
  zoomCleanedCanvas,
  frame,
  base,
  settings,
  bgSource,
  originalBitmap,
  showBox = true
}) {
  if (!frame || !mainCanvas || !bgSource) return;
  const { width, height, imageData } = frame;

  const offscreen = document.createElement('canvas');
  offscreen.width = width;
  offscreen.height = height;

  const copy = new ImageData(new Uint8ClampedArray(imageData.data), width, height);
  const { wm, roi } = cleanFrame(bgSource, copy, width, height, base, settings);
  offscreen.getContext('2d').putImageData(copy, 0, 0);

  const maxW = 540;
  const scale = Math.min(1, maxW / width);
  const dispW = Math.max(1, Math.round(width * scale));
  const dispH = Math.max(1, Math.round(height * scale));

  if (beforeCanvas && originalBitmap) {
    beforeCanvas.width = dispW;
    beforeCanvas.height = dispH;
    const bctx = beforeCanvas.getContext('2d');
    bctx.drawImage(originalBitmap, 0, 0, dispW, dispH);
    if (showBox) {
      bctx.strokeStyle = '#60a5fa';
      bctx.lineWidth = 2;
      bctx.strokeRect(wm.x * scale, wm.y * scale, wm.width * scale, wm.height * scale);
    }
  }

  mainCanvas.width = dispW;
  mainCanvas.height = dispH;
  const mctx = mainCanvas.getContext('2d');
  mctx.drawImage(offscreen, 0, 0, dispW, dispH);
  if (showBox) {
    mctx.strokeStyle = '#34d399';
    mctx.lineWidth = 2;
    mctx.strokeRect(wm.x * scale, wm.y * scale, wm.width * scale, wm.height * scale);
  }

  if (zoomCanvas && originalBitmap) {
    const zctx = zoomCanvas.getContext('2d');
    zctx.imageSmoothingEnabled = false;
    zctx.clearRect(0, 0, zoomCanvas.width, zoomCanvas.height);
    zctx.drawImage(originalBitmap, roi.x, roi.y, roi.width, roi.height, 0, 0, zoomCanvas.width, zoomCanvas.height);
    if (showBox) {
      const sx = zoomCanvas.width / roi.width;
      const sy = zoomCanvas.height / roi.height;
      zctx.strokeStyle = '#60a5fa';
      zctx.lineWidth = 2;
      zctx.strokeRect((wm.x - roi.x) * sx, (wm.y - roi.y) * sy, wm.width * sx, wm.height * sy);
    }
  }

  if (zoomCleanedCanvas) {
    const zctx = zoomCleanedCanvas.getContext('2d');
    zctx.imageSmoothingEnabled = false;
    zctx.clearRect(0, 0, zoomCleanedCanvas.width, zoomCleanedCanvas.height);
    zctx.drawImage(offscreen, roi.x, roi.y, roi.width, roi.height, 0, 0, zoomCleanedCanvas.width, zoomCleanedCanvas.height);
    if (showBox) {
      const sx = zoomCleanedCanvas.width / roi.width;
      const sy = zoomCleanedCanvas.height / roi.height;
      zctx.strokeStyle = '#34d399';
      zctx.lineWidth = 2;
      zctx.strokeRect((wm.x - roi.x) * sx, (wm.y - roi.y) * sy, wm.width * sx, wm.height * sy);
    }
  }
}

// Cross-tab file drop bridge
let queueImageFilesExternal = null;
let queueVideoFilesExternal = null;

function routeDroppedFiles(fileList, preferredTab) {
  const files = Array.from(fileList || []);
  if (!files.length) return;

  const images = files.filter(f => f.type.startsWith('image/') || /\.(png|jpe?g|webp)$/i.test(f.name));
  const videos = files.filter(f => f.type.startsWith('video/') || /\.(mp4|mov|webm)$/i.test(f.name));

  if (!images.length && !videos.length) {
    showToast('Unsupported file format. Please upload PNG, JPG, WebP, MP4, MOV, or WebM.', 'error');
    return;
  }

  if (preferredTab === 'image') {
    if (images.length && queueImageFilesExternal) queueImageFilesExternal(images);
    if (videos.length && queueVideoFilesExternal) {
      queueVideoFilesExternal(videos);
      if (!images.length) {
        document.getElementById('tab-video')?.click();
        showToast(`Switched to Video Remover for ${videos.length} video file(s).`, 'info');
      } else {
        showToast(`Queued ${images.length} image(s) and ${videos.length} video(s) in their tabs.`, 'info');
      }
    }
  } else {
    if (videos.length && queueVideoFilesExternal) queueVideoFilesExternal(videos);
    if (images.length && queueImageFilesExternal) {
      queueImageFilesExternal(images);
      if (!videos.length) {
        document.getElementById('tab-image')?.click();
        showToast(`Switched to Image Remover for ${images.length} image file(s).`, 'info');
      } else {
        showToast(`Queued ${videos.length} video(s) and ${images.length} image(s) in their tabs.`, 'info');
      }
    }
  }
}

function initImageRemover() {
  const dropzone = document.getElementById('img-dropzone');
  const fileInput = document.getElementById('img-input');
  const resultsArea = document.getElementById('img-results');
  const statusContainer = document.getElementById('img-status');
  const progressBar = document.getElementById('img-progress-bar');
  const progressText = document.getElementById('img-progress-text');

  const batchBar = document.getElementById('img-batch-bar');
  const batchCount = document.getElementById('img-batch-count');
  const queueList = document.getElementById('img-queue-list');
  const chkSyncAll = document.getElementById('chk-img-sync-all');
  const btnAddMore = document.getElementById('btn-img-add-more');
  const btnClearAll = document.getElementById('btn-img-clear-all');

  const tunerContainer = document.getElementById('img-tuner-container');
  const activeNameEl = document.getElementById('img-active-name');
  const beforeCanvas = document.getElementById('img-before-canvas');
  const mainCanvas = document.getElementById('img-main-canvas');
  const zoomCanvas = document.getElementById('img-zoom-canvas');
  const zoomCleanedCanvas = document.getElementById('img-zoom-cleaned-canvas');
  const chkGuideBox = document.getElementById('chk-img-guide-box');

  const sliderGain = document.getElementById('slider-img-gain');
  const sliderScale = document.getElementById('slider-img-scale');
  const sliderOffsetX = document.getElementById('slider-img-offset-x');
  const sliderOffsetY = document.getElementById('slider-img-offset-y');
  const sliderEdgeClean = document.getElementById('slider-img-edge-clean');

  const lblGain = document.getElementById('lbl-img-gain');
  const lblScale = document.getElementById('lbl-img-scale');
  const lblOffsetX = document.getElementById('lbl-img-offset-x');
  const lblOffsetY = document.getElementById('lbl-img-offset-y');
  const lblEdgeClean = document.getElementById('lbl-img-edge-clean');

  const btnRedetect = document.getElementById('btn-img-redetect');
  const btnResetSliders = document.getElementById('btn-img-reset-sliders');
  const btnExport = document.getElementById('btn-img-export');
  const btnProcessAll = document.getElementById('btn-img-process-all');
  const processCountEl = document.getElementById('img-process-count');
  const btnDownloadZip = document.getElementById('btn-img-download-zip');

  if (!dropzone || !fileInput) return;

  initCompareStage('img');

  let queue = [];
  let activeId = null;
  let isBusy = false;
  let nextId = 1;

  const getActiveItem = () => queue.find(item => item.id === activeId) || null;

  function setDropzoneLoading(loading, message = 'Analyzing images...') {
    isBusy = loading;
    if (loading) {
      dropzone.classList.add('loading');
      dropzone.innerHTML = `
        <div class="dropzone-loader">
          <div class="dropzone-spinner"></div>
          <p class="dropzone-title">${escapeHtml(message)}</p>
          <p class="dropzone-sub">Running client-side watermark detection...</p>
        </div>
      `;
    } else {
      dropzone.classList.remove('loading');
      dropzone.innerHTML = `
        <div class="dropzone-icon">
          <iconify-icon icon="ph:upload-simple-bold"></iconify-icon>
        </div>
        <p class="dropzone-title">Drop or select Gemini &amp; Google Flow Images</p>
        <p class="dropzone-sub">Supports PNG, JPG, WebP • Single or Batch Upload • 100% Client-Side</p>
      `;
    }
  }

  function updateSliderLabels(settings) {
    if (lblGain) lblGain.textContent = `${settings.gain.toFixed(2)}x`;
    if (lblScale) lblScale.textContent = `${settings.sizeScale.toFixed(2)}x`;
    if (lblOffsetX) lblOffsetX.textContent = `${settings.offsetX}px`;
    if (lblOffsetY) lblOffsetY.textContent = `${settings.offsetY}px`;
    if (lblEdgeClean) lblEdgeClean.textContent = `${settings.edgeClean ?? 100}%`;
  }

  function updateDetectBadge(item) {
    const badgeEl = document.getElementById('img-detect-badge');
    if (!badgeEl) return;
    if (!item || !item.detected) {
      badgeEl.classList.add('hidden');
      return;
    }
    if (item.detected.matchFound) {
      badgeEl.className = 'detect-badge';
      badgeEl.innerHTML = `<iconify-icon icon="ph:scan" width="16"></iconify-icon> <span>Auto-Detected: <strong>${escapeHtml(item.detected.name)}</strong> (${Math.round(item.detected.score * 100)}% match)</span>`;
    } else {
      badgeEl.className = 'detect-badge warning';
      badgeEl.innerHTML = `<iconify-icon icon="ph:info" width="16"></iconify-icon> <span>Preset Applied (${escapeHtml(item.detected.name)})</span>`;
    }
    badgeEl.classList.remove('hidden');
  }

  function syncActionButtons() {
    const count = queue.length;
    const isBatch = count > 1;
    const cleanedCount = queue.filter(i => i.status === 'done' && i.resultBlob).length;

    btnExport?.classList.toggle('hidden', isBatch);
    btnProcessAll?.classList.toggle('hidden', !isBatch);
    if (processCountEl) processCountEl.textContent = String(count);
    btnDownloadZip?.classList.toggle('hidden', !(isBatch && cleanedCount > 0));
    if (btnDownloadZip && cleanedCount > 0) {
      btnDownloadZip.innerHTML = `<iconify-icon icon="ph:file-zip-bold"></iconify-icon> Download All as ZIP (${cleanedCount})`;
    }
  }

  function renderQueueList() {
    if (!batchBar || !queueList) return;
    if (!queue.length) {
      batchBar.classList.add('hidden');
      queueList.innerHTML = '';
      syncActionButtons();
      return;
    }

    batchBar.classList.remove('hidden');
    if (batchCount) {
      const doneCount = queue.filter(i => i.status === 'done').length;
      batchCount.textContent = doneCount > 0
        ? `Queue (${queue.length} ${queue.length === 1 ? 'image' : 'images'} • ${doneCount} cleaned)`
        : `Queue (${queue.length} ${queue.length === 1 ? 'image' : 'images'})`;
    }

    queueList.innerHTML = queue.map(item => {
      const isActive = item.id === activeId;
      const statusLabel = item.status === 'done'
        ? '<span class="q-status q-done">Cleaned</span>'
        : item.status === 'processing'
          ? '<span class="q-status q-proc">Cleaning...</span>'
          : item.status === 'error'
            ? '<span class="q-status q-err">Error</span>'
            : '<span class="q-status q-ready">Ready</span>';

      const dlBtn = item.status === 'done' && item.resultUrl
        ? `<button type="button" class="q-btn q-btn-dl" data-dl-id="${item.id}" title="Download cleaned image"><iconify-icon icon="ph:download-simple-bold" width="14"></iconify-icon></button>`
        : '';

      return `
        <div class="queue-item ${isActive ? 'active' : ''}" data-item-id="${item.id}">
          <img class="queue-thumb" src="${item.originalUrl}" alt="" />
          <div class="queue-meta">
            <div class="queue-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
            <div class="queue-sub">${item.width}×${item.height} • ${statusLabel}</div>
          </div>
          <div class="queue-item-actions">
            ${dlBtn}
            <button type="button" class="q-btn q-btn-rm" data-rm-id="${item.id}" title="Remove from queue"><iconify-icon icon="ph:x-bold" width="13"></iconify-icon></button>
          </div>
        </div>
      `;
    }).join('');

    queueList.querySelectorAll('.queue-item').forEach(el => {
      el.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;
        const id = Number(el.dataset.itemId);
        selectItem(id);
      });
    });

    queueList.querySelectorAll('[data-dl-id]').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const item = queue.find(i => i.id === Number(btn.dataset.dlId));
        if (item?.resultUrl) triggerDownload(item.resultUrl, item.outputName);
      });
    });

    queueList.querySelectorAll('[data-rm-id]').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        removeItem(Number(btn.dataset.rmId));
      });
    });

    syncActionButtons();
  }

  function selectItem(id) {
    const item = queue.find(i => i.id === id);
    if (!item) return;
    activeId = id;

    if (activeNameEl) activeNameEl.textContent = item.name;

    if (sliderOffsetX) {
      sliderOffsetX.min = -Math.round(item.width * 0.45);
      sliderOffsetX.max = Math.round(item.width * 0.2);
      sliderOffsetX.value = item.settings.offsetX;
    }
    if (sliderOffsetY) {
      sliderOffsetY.min = -Math.round(item.height * 0.45);
      sliderOffsetY.max = Math.round(item.height * 0.2);
      sliderOffsetY.value = item.settings.offsetY;
    }
    if (sliderGain) sliderGain.value = item.settings.gain;
    if (sliderScale) sliderScale.value = item.settings.sizeScale;
    if (sliderEdgeClean) sliderEdgeClean.value = item.settings.edgeClean ?? 100;

    document.querySelectorAll('#panel-image .btn-preset[data-preset]').forEach(b => {
      b.classList.toggle('active', b.dataset.preset === item.presetKey);
    });

    updateSliderLabels(item.settings);
    updateDetectBadge(item);
    renderActiveTuner();
    renderQueueList();
  }

  function renderActiveTuner() {
    const item = getActiveItem();
    if (!item || !watermarkEngine) return;
    renderLivePreview({
      beforeCanvas,
      mainCanvas,
      zoomCanvas,
      zoomCleanedCanvas,
      frame: item.previewFrame,
      base: item.base,
      settings: item.settings,
      bgSource: watermarkEngine,
      originalBitmap: item.bitmap,
      showBox: chkGuideBox ? chkGuideBox.checked : true
    });
  }

  function cleanupItemResources(item) {
    if (item.originalUrl) URL.revokeObjectURL(item.originalUrl);
    if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
    if (item.bitmap) item.bitmap.close();
  }

  function removeItem(id) {
    const idx = queue.findIndex(i => i.id === id);
    if (idx === -1) return;
    cleanupItemResources(queue[idx]);
    queue.splice(idx, 1);

    if (!queue.length) {
      resetAll();
      return;
    }
    if (activeId === id) {
      activeId = queue[Math.min(idx, queue.length - 1)].id;
    }
    selectItem(activeId);
  }

  function resetAll() {
    queue.forEach(cleanupItemResources);
    queue = [];
    activeId = null;
    batchBar?.classList.add('hidden');
    tunerContainer?.classList.add('hidden');
    statusContainer?.classList.add('hidden');
    resultsArea?.classList.add('hidden');
    if (resultsArea) resultsArea.innerHTML = '';
    dropzone.classList.remove('hidden');
    fileInput.value = '';
    syncActionButtons();
  }

  function propagateSettingsIfSynced(sourceItem) {
    if (!chkSyncAll?.checked || !sourceItem) return;
    for (const item of queue) {
      if (item.id === sourceItem.id) continue;
      item.presetKey = sourceItem.presetKey;
      item.settings = { ...sourceItem.settings };
      if (item.status === 'done') item.status = 'ready';
    }
  }

  document.querySelectorAll('#panel-image .btn-preset[data-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      const item = getActiveItem();
      if (!item) return;
      const presetKey = btn.dataset.preset;
      const p = getAdaptiveImagePreset(presetKey, item.width, item.height);
      item.presetKey = presetKey;
      item.settings = { ...p };
      if (item.status === 'done') item.status = 'ready';

      if (chkSyncAll?.checked) {
        for (const other of queue) {
          if (other.id === item.id) continue;
          other.presetKey = presetKey;
          other.settings = getAdaptiveImagePreset(presetKey, other.width, other.height);
          if (other.status === 'done') other.status = 'ready';
        }
      }

      selectItem(item.id);
    });
  });

  btnRedetect?.addEventListener('click', () => {
    const item = getActiveItem();
    if (!item || !watermarkEngine) return;
    const detected = detectWatermarkCandidate(item.previewFrame.imageData, item.width, item.height, watermarkEngine.bg96);
    item.detected = detected;
    item.presetKey = detected.presetKey || 'new';
    item.settings = {
      gain: detected.gain,
      offsetX: detected.offsetX,
      offsetY: detected.offsetY,
      sizeScale: detected.sizeScale,
      subX: detected.subX || 0,
      subY: detected.subY || 0,
      edgeClean: item.settings.edgeClean ?? 100
    };
    if (item.status === 'done') item.status = 'ready';
    selectItem(item.id);
  });

  function bindSlider(element, prop, isFloat = false) {
    if (!element) return;
    element.addEventListener('input', (e) => {
      const item = getActiveItem();
      if (!item) return;
      item.settings[prop] = isFloat ? parseFloat(e.target.value) : parseInt(e.target.value, 10);
      if (item.status === 'done') item.status = 'ready';
      propagateSettingsIfSynced(item);
      updateSliderLabels(item.settings);
      renderActiveTuner();
      renderQueueList();
    });
  }

  bindSlider(sliderGain, 'gain', true);
  bindSlider(sliderScale, 'sizeScale', true);
  bindSlider(sliderOffsetX, 'offsetX', false);
  bindSlider(sliderOffsetY, 'offsetY', false);
  bindSlider(sliderEdgeClean, 'edgeClean', false);

  chkGuideBox?.addEventListener('change', renderActiveTuner);

  btnResetSliders?.addEventListener('click', () => {
    const item = getActiveItem();
    if (!item) return;
    if (item.detected) {
      item.presetKey = item.detected.presetKey || 'new';
      item.settings = {
        gain: item.detected.gain,
        offsetX: item.detected.offsetX,
        offsetY: item.detected.offsetY,
        sizeScale: item.detected.sizeScale,
        subX: item.detected.subX || 0,
        subY: item.detected.subY || 0,
        edgeClean: 100
      };
    } else {
      item.presetKey = 'new';
      item.settings = getAdaptiveImagePreset('new', item.width, item.height);
    }
    if (item.status === 'done') item.status = 'ready';
    selectItem(item.id);
  });

  btnAddMore?.addEventListener('click', () => {
    if (!isBusy) fileInput.click();
  });

  btnClearAll?.addEventListener('click', resetAll);

  dropzone.onclick = () => { if (!isBusy) fileInput.click(); };
  dropzone.onkeydown = (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && !isBusy) {
      e.preventDefault();
      fileInput.click();
    }
  };

  dropzone.ondragover = (e) => {
    e.preventDefault();
    if (!isBusy) dropzone.classList.add('drag-over');
  };
  dropzone.ondragleave = () => dropzone.classList.remove('drag-over');
  dropzone.ondrop = (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    if (isBusy) return;
    if (e.dataTransfer.files.length) routeDroppedFiles(e.dataTransfer.files, 'image');
  };

  fileInput.onchange = (e) => {
    if (isBusy) return;
    if (e.target.files.length) routeDroppedFiles(e.target.files, 'image');
    fileInput.value = '';
  };

  async function grabImageFrame(file) {
    if (typeof createImageBitmap === 'function') {
      try {
        const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
        const width = bmp.width;
        const height = bmp.height;
        const c = document.createElement('canvas');
        c.width = width;
        c.height = height;
        const cx = c.getContext('2d', { willReadFrequently: true });
        cx.drawImage(bmp, 0, 0, width, height);
        const imageData = cx.getImageData(0, 0, width, height);
        bmp.close();
        return { width, height, imageData };
      } catch { }
    }

    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const w = img.naturalWidth || img.width;
        const h = img.naturalHeight || img.height;
        const c = document.createElement('canvas');
        c.width = w; c.height = h;
        const cx = c.getContext('2d', { willReadFrequently: true });
        cx.drawImage(img, 0, 0, w, h);
        const imageData = cx.getImageData(0, 0, w, h);
        URL.revokeObjectURL(url);
        resolve({ width: w, height: h, imageData });
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error('Could not read image file.'));
      };
      img.src = url;
    });
  }

  async function enqueueImageFiles(files) {
    const valid = Array.from(files).filter(f => f.type.startsWith('image/') || /\.(png|jpe?g|webp)$/i.test(f.name));
    if (!valid.length || isBusy) return;

    const wasEmpty = queue.length === 0;
    if (wasEmpty) {
      setDropzoneLoading(true, valid.length > 1 ? `Loading ${valid.length} images...` : 'Loading image...');
    } else {
      isBusy = true;
    }

    resultsArea.classList.add('hidden');

    try {
      if (!watermarkEngine) {
        watermarkEngine = await WatermarkEngine.create();
      }

      let firstNewId = null;
      for (const file of valid) {
        try {
          const previewFrame = await grabImageFrame(file);
          const base = watermarkEngine.getWatermarkInfo(previewFrame.width, previewFrame.height);
          const bitmap = await createImageBitmap(previewFrame.imageData);
          const detected = detectWatermarkCandidate(previewFrame.imageData, previewFrame.width, previewFrame.height, watermarkEngine.bg96);
          const settings = {
            gain: detected.gain,
            offsetX: detected.offsetX,
            offsetY: detected.offsetY,
            sizeScale: detected.sizeScale,
            subX: detected.subX || 0,
            subY: detected.subY || 0,
            edgeClean: 100
          };

          const item = {
            id: nextId++,
            file,
            name: file.name,
            width: previewFrame.width,
            height: previewFrame.height,
            previewFrame,
            bitmap,
            base,
            detected,
            presetKey: detected.presetKey || 'new',
            settings,
            status: 'ready',
            originalUrl: URL.createObjectURL(file),
            resultUrl: null,
            resultBlob: null,
            outputName: replaceExt(file.name, 'png')
          };
          queue.push(item);
          if (firstNewId === null) firstNewId = item.id;
        } catch (err) {
          console.error('Failed to load image:', file.name, err);
          showToast(`Could not load "${file.name}": ${err.message || 'Invalid image'}`, 'error');
        }
      }

      if (queue.length) {
        dropzone.classList.add('hidden');
        tunerContainer.classList.remove('hidden');
        selectItem(firstNewId ?? queue[0].id);
        smoothScrollTo(queue.length > 1 ? batchBar : tunerContainer);
      }
    } finally {
      setDropzoneLoading(false);
    }
  }

  queueImageFilesExternal = enqueueImageFiles;

  async function processImageItem(item) {
    const { width, height, imageData } = item.previewFrame;
    const copy = new ImageData(new Uint8ClampedArray(imageData.data), width, height);
    cleanFrame(watermarkEngine, copy, width, height, item.base, item.settings);

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').putImageData(copy, 0, 0);

    const blob = await new Promise(r => canvas.toBlob(r, 'image/png'));
    if (!blob) throw new Error('PNG encoding failed');
    if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
    item.resultBlob = blob;
    item.resultUrl = URL.createObjectURL(blob);
    item.outputName = replaceExt(item.name, 'png');
    item.status = 'done';
  }

  btnExport?.addEventListener('click', async () => {
    const item = getActiveItem();
    if (!item || !watermarkEngine || isBusy) return;

    isBusy = true;
    try {
      item.status = 'processing';
      renderQueueList();
      await processImageItem(item);
      renderQueueList();
      triggerDownload(item.resultUrl, item.outputName);

      resultsArea.classList.remove('hidden');
      resultsArea.innerHTML = `
        <div class="result-card">
          <h3 class="result-title">Image Cleaned Successfully — Zero Quality Loss</h3>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <p class="text-xs result-label">Original (${item.width}×${item.height}px)</p>
              <div class="checker result-media-box">
                <img src="${item.originalUrl}" alt="Original image" />
              </div>
            </div>
            <div>
              <p class="text-xs result-label result-label-clean">Cleaned PNG (${item.width}×${item.height}px)</p>
              <div class="checker result-media-box">
                <img src="${item.resultUrl}" alt="Cleaned image" />
              </div>
            </div>
          </div>
          <div class="result-actions">
            <button type="button" class="btn btn-primary" id="btn-img-dl-again">
              <iconify-icon icon="ph:download-simple-bold" width="16"></iconify-icon> Download PNG
            </button>
            <button type="button" class="btn btn-secondary" id="btn-img-clean-another">
              <iconify-icon icon="ph:arrows-clockwise" width="16"></iconify-icon> Clean Another
            </button>
          </div>
        </div>
      `;

      document.getElementById('btn-img-dl-again')?.addEventListener('click', () => {
        triggerDownload(item.resultUrl, item.outputName);
      });
      document.getElementById('btn-img-clean-another')?.addEventListener('click', resetAll);
      smoothScrollTo(resultsArea);
    } catch (err) {
      console.error(err);
      item.status = 'error';
      renderQueueList();
      showToast('Error exporting image: ' + (err.message || err), 'error');
    } finally {
      isBusy = false;
    }
  });

  async function processAllImages() {
    if (!queue.length || !watermarkEngine || isBusy) return;
    isBusy = true;
    statusContainer?.classList.remove('hidden');
    resultsArea.classList.add('hidden');
    if (progressBar) progressBar.style.width = '0%';
    if (progressText) progressText.textContent = `0 / ${queue.length} cleaned`;

    let completed = 0;
    let failed = 0;
    for (const item of queue) {
      try {
        item.status = 'processing';
        renderQueueList();
        await processImageItem(item);
      } catch (err) {
        console.error('Batch image error:', item.name, err);
        item.status = 'error';
        failed++;
      }
      completed++;
      const pct = Math.round((completed / queue.length) * 100);
      if (progressBar) progressBar.style.width = `${pct}%`;
      if (progressText) progressText.textContent = `${completed} / ${queue.length} (${pct}%)`;
      renderQueueList();
    }

    isBusy = false;
    statusContainer?.classList.add('hidden');
    syncActionButtons();
    renderBatchImageResults(failed);
  }

  function renderBatchImageResults(failed = 0) {
    const doneItems = queue.filter(i => i.status === 'done' && i.resultBlob);
    if (!doneItems.length) {
      showToast('No images could be processed.', 'error');
      return;
    }
    resultsArea.classList.remove('hidden');
    resultsArea.innerHTML = `
      <div class="result-card">
        <div class="batch-result-header">
          <div>
            <h3 class="result-title">Batch Complete: ${doneItems.length} of ${queue.length} Images Cleaned</h3>
            <p class="result-sub">${failed > 0 ? `${failed} failed. ` : ''}100% lossless client-side PNG output ready for download.</p>
          </div>
          <div class="result-actions-inline">
            <button type="button" class="btn btn-success" id="btn-img-res-zip">
              <iconify-icon icon="ph:file-zip-bold" width="17"></iconify-icon> Download All as ZIP (${doneItems.length})
            </button>
            <button type="button" class="btn btn-secondary" id="btn-img-batch-reset">
              <iconify-icon icon="ph:arrows-clockwise" width="16"></iconify-icon> New Batch
            </button>
          </div>
        </div>
        <div class="batch-results-grid">
          ${doneItems.map(item => `
            <div class="batch-result-item">
              <div class="checker batch-result-thumb">
                <img src="${item.resultUrl}" alt="${escapeHtml(item.outputName)}" />
              </div>
              <div class="batch-result-info">
                <span class="batch-result-name" title="${escapeHtml(item.outputName)}">${escapeHtml(item.outputName)}</span>
                <span class="batch-result-dims">${item.width}×${item.height}px</span>
              </div>
              <button type="button" class="btn btn-primary btn-sm" data-batch-dl="${item.id}">
                <iconify-icon icon="ph:download-simple-bold" width="14"></iconify-icon> Download
              </button>
            </div>
          `).join('')}
        </div>
      </div>
    `;

    document.getElementById('btn-img-res-zip')?.addEventListener('click', downloadImagesAsZip);
    document.getElementById('btn-img-batch-reset')?.addEventListener('click', resetAll);
    resultsArea.querySelectorAll('[data-batch-dl]').forEach(btn => {
      btn.addEventListener('click', () => {
        const item = queue.find(i => i.id === Number(btn.dataset.batchDl));
        if (item?.resultUrl) triggerDownload(item.resultUrl, item.outputName);
      });
    });
    smoothScrollTo(resultsArea);
  }

  async function downloadImagesAsZip() {
    const doneItems = queue.filter(i => i.status === 'done' && i.resultBlob);
    if (!doneItems.length) return;
    try {
      const zipBlob = await createZipBlob(doneItems.map(i => ({ name: i.outputName, blob: i.resultBlob })));
      const zipUrl = URL.createObjectURL(zipBlob);
      triggerDownload(zipUrl, 'gemini-cleaned-images.zip');
      setTimeout(() => URL.revokeObjectURL(zipUrl), 10000);
    } catch (err) {
      console.error('ZIP creation failed:', err);
      showToast('Failed to build ZIP archive: ' + (err.message || err), 'error');
    }
  }

  btnProcessAll?.addEventListener('click', processAllImages);
  btnDownloadZip?.addEventListener('click', downloadImagesAsZip);
}

function initVideoRemover() {
  const compatBanner = document.getElementById('video-compat-banner');
  const dropzone = document.getElementById('video-dropzone');
  const fileInput = document.getElementById('video-input');
  const statusContainer = document.getElementById('video-status');
  const statusTitle = document.getElementById('video-status-title');
  const progressBar = document.getElementById('video-progress-bar');
  const progressText = document.getElementById('video-progress-text');
  const resultsArea = document.getElementById('video-results');

  const batchBar = document.getElementById('video-batch-bar');
  const batchCount = document.getElementById('video-batch-count');
  const queueList = document.getElementById('video-queue-list');
  const chkSyncAll = document.getElementById('chk-video-sync-all');
  const btnAddMore = document.getElementById('btn-video-add-more');
  const btnClearAll = document.getElementById('btn-video-clear-all');

  const tunerContainer = document.getElementById('video-tuner-container');
  const activeNameEl = document.getElementById('video-active-name');
  const beforeCanvas = document.getElementById('video-before-canvas');
  const mainCanvas = document.getElementById('video-main-canvas');
  const zoomCanvas = document.getElementById('video-zoom-canvas');
  const zoomCleanedCanvas = document.getElementById('video-zoom-cleaned-canvas');
  const chkGuideBox = document.getElementById('chk-video-guide-box');

  const sliderGain = document.getElementById('slider-video-gain');
  const sliderScale = document.getElementById('slider-video-scale');
  const sliderOffsetX = document.getElementById('slider-video-offset-x');
  const sliderOffsetY = document.getElementById('slider-video-offset-y');
  const sliderEdgeClean = document.getElementById('slider-video-edge-clean');

  const lblGain = document.getElementById('lbl-video-gain');
  const lblScale = document.getElementById('lbl-video-scale');
  const lblOffsetX = document.getElementById('lbl-video-offset-x');
  const lblOffsetY = document.getElementById('lbl-video-offset-y');
  const lblEdgeClean = document.getElementById('lbl-video-edge-clean');

  const btnRedetect = document.getElementById('btn-video-redetect');
  const btnResetSliders = document.getElementById('btn-video-reset-sliders');
  const btnExport = document.getElementById('btn-video-export');
  const btnProcessAll = document.getElementById('btn-video-process-all');
  const processCountEl = document.getElementById('video-process-count');
  const btnDownloadZip = document.getElementById('btn-video-download-zip');

  if (!dropzone || !fileInput) return;

  if (!VideoWatermarkEngine.isSupported() && compatBanner) {
    compatBanner.classList.remove('hidden');
  }

  initCompareStage('video');

  let queue = [];
  let activeId = null;
  let isBusy = false;
  let nextId = 1;

  const getActiveItem = () => queue.find(item => item.id === activeId) || null;

  function setDropzoneLoading(loading, message = 'Extracting preview frame...') {
    isBusy = loading;
    if (loading) {
      dropzone.classList.add('loading');
      dropzone.innerHTML = `
        <div class="dropzone-loader">
          <div class="dropzone-spinner"></div>
          <p class="dropzone-title">${escapeHtml(message)}</p>
          <p class="dropzone-sub">Scanning frames &amp; detecting watermark...</p>
        </div>
      `;
    } else {
      dropzone.classList.remove('loading');
      dropzone.innerHTML = `
        <div class="dropzone-icon">
          <iconify-icon icon="ph:video-bold"></iconify-icon>
        </div>
        <p class="dropzone-title">Drop or select Google Flow, Veo, or Gemini Videos</p>
        <p class="dropzone-sub">Supports MP4, MOV, WebM • Single or Batch Upload • Original Audio Preserved</p>
      `;
    }
  }

  function updateSliderLabels(settings) {
    if (lblGain) lblGain.textContent = `${settings.gain.toFixed(2)}x`;
    if (lblScale) lblScale.textContent = `${settings.sizeScale.toFixed(2)}x`;
    if (lblOffsetX) lblOffsetX.textContent = `${settings.offsetX}px`;
    if (lblOffsetY) lblOffsetY.textContent = `${settings.offsetY}px`;
    if (lblEdgeClean) lblEdgeClean.textContent = `${settings.edgeClean ?? 100}%`;
  }

  function updateDetectBadge(item) {
    const badgeEl = document.getElementById('video-detect-badge');
    if (!badgeEl) return;
    if (!item || !item.detected) {
      badgeEl.classList.add('hidden');
      return;
    }
    if (item.detected.matchFound) {
      badgeEl.className = 'detect-badge';
      badgeEl.innerHTML = `<iconify-icon icon="ph:scan" width="16"></iconify-icon> <span>Auto-Detected: <strong>${escapeHtml(item.detected.name)}</strong> (${Math.round(item.detected.score * 100)}% match)</span>`;
    } else {
      badgeEl.className = 'detect-badge warning';
      badgeEl.innerHTML = `<iconify-icon icon="ph:info" width="16"></iconify-icon> <span>Preset Applied (${escapeHtml(item.detected.name)})</span>`;
    }
    badgeEl.classList.remove('hidden');
  }

  function syncActionButtons() {
    const count = queue.length;
    const isBatch = count > 1;
    const cleanedCount = queue.filter(i => i.status === 'done' && i.resultBlob).length;

    btnExport?.classList.toggle('hidden', isBatch);
    btnProcessAll?.classList.toggle('hidden', !isBatch);
    if (processCountEl) processCountEl.textContent = String(count);
    btnDownloadZip?.classList.toggle('hidden', !(isBatch && cleanedCount > 0));
    if (btnDownloadZip && cleanedCount > 0) {
      btnDownloadZip.innerHTML = `<iconify-icon icon="ph:file-zip-bold"></iconify-icon> Download All as ZIP (${cleanedCount})`;
    }
  }

  function renderQueueList() {
    if (!batchBar || !queueList) return;
    if (!queue.length) {
      batchBar.classList.add('hidden');
      queueList.innerHTML = '';
      syncActionButtons();
      return;
    }

    batchBar.classList.remove('hidden');
    if (batchCount) {
      const doneCount = queue.filter(i => i.status === 'done').length;
      batchCount.textContent = doneCount > 0
        ? `Queue (${queue.length} ${queue.length === 1 ? 'video' : 'videos'} • ${doneCount} cleaned)`
        : `Queue (${queue.length} ${queue.length === 1 ? 'video' : 'videos'})`;
    }

    queueList.innerHTML = queue.map(item => {
      const isActive = item.id === activeId;
      const statusLabel = item.status === 'done'
        ? '<span class="q-status q-done">Cleaned</span>'
        : item.status === 'processing'
          ? '<span class="q-status q-proc">Encoding...</span>'
          : item.status === 'error'
            ? '<span class="q-status q-err">Error</span>'
            : '<span class="q-status q-ready">Ready</span>';

      const dlBtn = item.status === 'done' && item.resultUrl
        ? `<button type="button" class="q-btn q-btn-dl" data-dl-id="${item.id}" title="Download cleaned video"><iconify-icon icon="ph:download-simple-bold" width="14"></iconify-icon></button>`
        : '';

      return `
        <div class="queue-item ${isActive ? 'active' : ''}" data-item-id="${item.id}">
          <img class="queue-thumb" src="${item.thumbUrl}" alt="" />
          <div class="queue-meta">
            <div class="queue-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
            <div class="queue-sub">${item.width}×${item.height} • ${statusLabel}</div>
          </div>
          <div class="queue-item-actions">
            ${dlBtn}
            <button type="button" class="q-btn q-btn-rm" data-rm-id="${item.id}" title="Remove from queue"><iconify-icon icon="ph:x-bold" width="13"></iconify-icon></button>
          </div>
        </div>
      `;
    }).join('');

    queueList.querySelectorAll('.queue-item').forEach(el => {
      el.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;
        selectItem(Number(el.dataset.itemId));
      });
    });

    queueList.querySelectorAll('[data-dl-id]').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const item = queue.find(i => i.id === Number(btn.dataset.dlId));
        if (item?.resultUrl) triggerDownload(item.resultUrl, item.outputName);
      });
    });

    queueList.querySelectorAll('[data-rm-id]').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        removeItem(Number(btn.dataset.rmId));
      });
    });

    syncActionButtons();
  }

  function selectItem(id) {
    const item = queue.find(i => i.id === id);
    if (!item) return;
    activeId = id;

    if (activeNameEl) activeNameEl.textContent = item.name;

    if (sliderOffsetX) {
      sliderOffsetX.min = -Math.round(item.width * 0.45);
      sliderOffsetX.max = Math.round(item.width * 0.2);
      sliderOffsetX.value = item.settings.offsetX;
    }
    if (sliderOffsetY) {
      sliderOffsetY.min = -Math.round(item.height * 0.45);
      sliderOffsetY.max = Math.round(item.height * 0.2);
      sliderOffsetY.value = item.settings.offsetY;
    }
    if (sliderGain) sliderGain.value = item.settings.gain;
    if (sliderScale) sliderScale.value = item.settings.sizeScale;
    if (sliderEdgeClean) sliderEdgeClean.value = item.settings.edgeClean ?? 100;

    document.querySelectorAll('#panel-video .btn-preset[data-preset]').forEach(b => {
      b.classList.toggle('active', b.dataset.preset === item.presetKey);
    });

    updateSliderLabels(item.settings);
    updateDetectBadge(item);
    renderActiveTuner();
    renderQueueList();
  }

  function renderActiveTuner() {
    const item = getActiveItem();
    if (!item || !videoEngine) return;
    renderLivePreview({
      beforeCanvas,
      mainCanvas,
      zoomCanvas,
      zoomCleanedCanvas,
      frame: item.previewFrame,
      base: item.base,
      settings: item.settings,
      bgSource: videoEngine.engine,
      originalBitmap: item.bitmap,
      showBox: chkGuideBox ? chkGuideBox.checked : true
    });
  }

  function cleanupItemResources(item) {
    if (item.originalUrl) URL.revokeObjectURL(item.originalUrl);
    if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
    if (item.bitmap) item.bitmap.close();
  }

  function removeItem(id) {
    const idx = queue.findIndex(i => i.id === id);
    if (idx === -1) return;
    cleanupItemResources(queue[idx]);
    queue.splice(idx, 1);

    if (!queue.length) {
      resetAll();
      return;
    }
    if (activeId === id) {
      activeId = queue[Math.min(idx, queue.length - 1)].id;
    }
    selectItem(activeId);
  }

  function resetAll() {
    queue.forEach(cleanupItemResources);
    queue = [];
    activeId = null;
    batchBar?.classList.add('hidden');
    tunerContainer?.classList.add('hidden');
    statusContainer?.classList.add('hidden');
    resultsArea?.classList.add('hidden');
    if (resultsArea) resultsArea.innerHTML = '';
    dropzone.classList.remove('hidden');
    fileInput.value = '';
    syncActionButtons();
  }

  function propagateSettingsIfSynced(sourceItem) {
    if (!chkSyncAll?.checked || !sourceItem) return;
    for (const item of queue) {
      if (item.id === sourceItem.id) continue;
      item.presetKey = sourceItem.presetKey;
      item.settings = { ...sourceItem.settings };
      if (item.status === 'done') item.status = 'ready';
    }
  }

  document.querySelectorAll('#panel-video .btn-preset[data-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      const item = getActiveItem();
      if (!item) return;
      const presetKey = btn.dataset.preset;
      const p = getAdaptiveVideoPreset(presetKey, item.width, item.height);
      item.presetKey = presetKey;
      item.settings = { ...p };
      if (item.status === 'done') item.status = 'ready';

      if (chkSyncAll?.checked) {
        for (const other of queue) {
          if (other.id === item.id) continue;
          other.presetKey = presetKey;
          other.settings = getAdaptiveVideoPreset(presetKey, other.width, other.height);
          if (other.status === 'done') other.status = 'ready';
        }
      }

      selectItem(item.id);
    });
  });

  btnRedetect?.addEventListener('click', () => {
    const item = getActiveItem();
    if (!item || !videoEngine) return;
    const detected = detectVideoWatermarkCandidate(item.previewFrame.imageData, item.width, item.height, videoEngine.sparkleImage);
    item.detected = detected;
    item.presetKey = detected.presetKey || 'veo';
    item.settings = {
      gain: detected.gain,
      offsetX: detected.offsetX,
      offsetY: detected.offsetY,
      sizeScale: detected.sizeScale,
      subX: detected.subX || 0,
      subY: detected.subY || 0,
      edgeClean: item.settings.edgeClean ?? 100
    };
    if (item.status === 'done') item.status = 'ready';
    selectItem(item.id);
  });

  function bindSlider(element, prop, isFloat = false) {
    if (!element) return;
    element.addEventListener('input', (e) => {
      const item = getActiveItem();
      if (!item) return;
      item.settings[prop] = isFloat ? parseFloat(e.target.value) : parseInt(e.target.value, 10);
      if (item.status === 'done') item.status = 'ready';
      propagateSettingsIfSynced(item);
      updateSliderLabels(item.settings);
      renderActiveTuner();
      renderQueueList();
    });
  }

  bindSlider(sliderGain, 'gain', true);
  bindSlider(sliderScale, 'sizeScale', true);
  bindSlider(sliderOffsetX, 'offsetX', false);
  bindSlider(sliderOffsetY, 'offsetY', false);
  bindSlider(sliderEdgeClean, 'edgeClean', false);

  chkGuideBox?.addEventListener('change', renderActiveTuner);

  btnResetSliders?.addEventListener('click', () => {
    const item = getActiveItem();
    if (!item) return;
    if (item.detected) {
      item.presetKey = item.detected.presetKey || 'veo';
      item.settings = {
        gain: item.detected.gain,
        offsetX: item.detected.offsetX,
        offsetY: item.detected.offsetY,
        sizeScale: item.detected.sizeScale,
        subX: item.detected.subX || 0,
        subY: item.detected.subY || 0,
        edgeClean: 100
      };
    } else {
      item.presetKey = 'veo';
      item.settings = getAdaptiveVideoPreset('veo', item.width, item.height);
    }
    if (item.status === 'done') item.status = 'ready';
    selectItem(item.id);
  });

  btnAddMore?.addEventListener('click', () => {
    if (!isBusy) fileInput.click();
  });

  btnClearAll?.addEventListener('click', resetAll);

  dropzone.onclick = () => { if (!isBusy) fileInput.click(); };
  dropzone.onkeydown = (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && !isBusy) {
      e.preventDefault();
      fileInput.click();
    }
  };

  dropzone.ondragover = (e) => {
    e.preventDefault();
    if (!isBusy) dropzone.classList.add('drag-over');
  };
  dropzone.ondragleave = () => dropzone.classList.remove('drag-over');
  dropzone.ondrop = (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    if (isBusy) return;
    if (e.dataTransfer.files.length) routeDroppedFiles(e.dataTransfer.files, 'video');
  };

  fileInput.onchange = (e) => {
    if (isBusy) return;
    if (e.target.files.length) routeDroppedFiles(e.target.files, 'video');
    fileInput.value = '';
  };

  function isFrameMeaningful(imageData) {
    const data = imageData.data;
    let sum = 0, sumSq = 0;
    const len = data.length;
    const step = Math.max(4, Math.floor(len / 2000) * 4);
    let samples = 0;
    for (let i = 0; i < len; i += step) {
      const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sum += lum;
      sumSq += lum * lum;
      samples++;
    }
    if (samples === 0) return false;
    const mean = sum / samples;
    const variance = (sumSq / samples) - (mean * mean);
    return mean > 12 && mean < 245 && variance > 10;
  }

  function grabPreviewFrame(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const v = document.createElement('video');
      v.preload = 'auto';
      v.muted = true;
      v.playsInline = true;
      v.src = url;

      let cleanedUp = false;
      const cleanup = () => {
        if (!cleanedUp) {
          cleanedUp = true;
          URL.revokeObjectURL(url);
          v.removeAttribute('src');
          v.load();
        }
      };

      const globalTimeout = setTimeout(() => {
        cleanup();
        reject(new Error('Timed out waiting for video frame extraction.'));
      }, 12000);

      v.onerror = () => {
        clearTimeout(globalTimeout);
        cleanup();
        reject(new Error('Could not read this video file.'));
      };

      const onReady = async () => {
        v.onloadedmetadata = null;
        v.onloadeddata = null;

        const duration = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : 1;
        const ratios = [0.35, 0.50, 0.20, 0.65, 0.10];
        const timestamps = ratios.map(r => Math.min(Math.max(duration * r, 0.05), Math.max(0.05, duration - 0.05)));

        let bestFrame = null;
        let highestVariance = -1;

        const w = v.videoWidth || 720;
        const h = v.videoHeight || 1280;
        const c = document.createElement('canvas');
        c.width = w;
        c.height = h;
        const cx = c.getContext('2d', { willReadFrequently: true });

        const seekAndCapture = (time) => {
          return new Promise((res) => {
            let done = false;
            const finish = () => {
              if (done) return;
              done = true;
              clearTimeout(seekTimer);
              v.removeEventListener('seeked', onSeeked);
              try {
                cx.drawImage(v, 0, 0, w, h);
                res(cx.getImageData(0, 0, w, h));
              } catch {
                res(null);
              }
            };

            const onSeeked = () => setTimeout(finish, 20);
            const seekTimer = setTimeout(finish, 1200);

            v.addEventListener('seeked', onSeeked, { once: true });
            try {
              if (Math.abs(v.currentTime - time) < 0.01) finish();
              else v.currentTime = time;
            } catch {
              finish();
            }
          });
        };

        for (const t of timestamps) {
          const imageData = await seekAndCapture(t);
          if (!imageData) continue;

          if (isFrameMeaningful(imageData)) {
            clearTimeout(globalTimeout);
            cleanup();
            resolve({ width: w, height: h, imageData });
            return;
          }

          const data = imageData.data;
          let sum = 0, sumSq = 0, samples = 0;
          const step = Math.max(4, Math.floor(data.length / 1000) * 4);
          for (let i = 0; i < data.length; i += step) {
            const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
            sum += lum;
            sumSq += lum * lum;
            samples++;
          }
          const mean = sum / (samples || 1);
          const variance = (sumSq / (samples || 1)) - (mean * mean);
          if (variance > highestVariance) {
            highestVariance = variance;
            bestFrame = imageData;
          }
        }

        clearTimeout(globalTimeout);
        cleanup();
        if (bestFrame) resolve({ width: w, height: h, imageData: bestFrame });
        else reject(new Error('Could not extract a readable frame from this video.'));
      };

      if (v.readyState >= 1) onReady();
      else {
        v.onloadedmetadata = onReady;
        v.onloadeddata = onReady;
      }
    });
  }

  async function enqueueVideoFiles(files) {
    const valid = Array.from(files).filter(f => f.type.startsWith('video/') || /\.(mp4|mov|webm)$/i.test(f.name));
    if (!valid.length || isBusy) return;

    const wasEmpty = queue.length === 0;
    if (wasEmpty) {
      setDropzoneLoading(true, valid.length > 1 ? `Analyzing ${valid.length} videos...` : 'Extracting preview frame...');
    } else {
      isBusy = true;
    }

    resultsArea.classList.add('hidden');
    statusContainer.classList.add('hidden');

    try {
      if (!videoEngine) {
        videoEngine = await VideoWatermarkEngine.create();
      }

      let firstNewId = null;
      for (const file of valid) {
        try {
          const previewFrame = await grabPreviewFrame(file);
          const base = videoEngine.getVeoWatermark(previewFrame.width, previewFrame.height);
          const bitmap = await createImageBitmap(previewFrame.imageData);
          const detected = detectVideoWatermarkCandidate(previewFrame.imageData, previewFrame.width, previewFrame.height, videoEngine.sparkleImage);

          const thumbCanvas = document.createElement('canvas');
          thumbCanvas.width = previewFrame.width;
          thumbCanvas.height = previewFrame.height;
          thumbCanvas.getContext('2d').putImageData(previewFrame.imageData, 0, 0);
          const thumbUrl = thumbCanvas.toDataURL('image/jpeg', 0.78);

          const item = {
            id: nextId++,
            file,
            name: file.name,
            width: previewFrame.width,
            height: previewFrame.height,
            previewFrame,
            thumbUrl,
            bitmap,
            base,
            detected,
            presetKey: detected.presetKey || 'veo',
            settings: {
              gain: detected.gain,
              offsetX: detected.offsetX,
              offsetY: detected.offsetY,
              sizeScale: detected.sizeScale,
              subX: detected.subX || 0,
              subY: detected.subY || 0,
              edgeClean: 100
            },
            status: 'ready',
            originalUrl: URL.createObjectURL(file),
            resultUrl: null,
            resultBlob: null,
            outputName: replaceExt(file.name, 'mp4')
          };
          queue.push(item);
          if (firstNewId === null) firstNewId = item.id;
        } catch (err) {
          console.error('Failed to load video:', file.name, err);
          showToast(`Could not load "${file.name}": ${err.message || 'Unsupported video'}`, 'error');
        }
      }

      if (queue.length) {
        dropzone.classList.add('hidden');
        tunerContainer.classList.remove('hidden');
        selectItem(firstNewId ?? queue[0].id);
        smoothScrollTo(queue.length > 1 ? batchBar : tunerContainer);
      }
    } finally {
      setDropzoneLoading(false);
    }
  }

  queueVideoFilesExternal = enqueueVideoFiles;

  btnExport?.addEventListener('click', async () => {
    const item = getActiveItem();
    if (!item || !videoEngine || isBusy) return;

    isBusy = true;
    tunerContainer.classList.add('hidden');
    statusContainer.classList.remove('hidden');
    resultsArea.classList.add('hidden');
    if (statusTitle) statusTitle.textContent = `Cleaning & Encoding "${item.name}"...`;
    progressBar.style.width = '0%';
    progressText.textContent = '0% — keep tab open';
    smoothScrollTo(statusContainer);

    try {
      item.status = 'processing';
      renderQueueList();

      const res = await videoEngine.process(item.file, {
        ...item.settings,
        onProgress: ({ progress }) => {
          const pct = Math.round(progress * 100);
          progressBar.style.width = `${pct}%`;
          progressText.textContent = `${pct}% — keep tab open`;
        }
      });

      if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
      if (item.originalUrl) URL.revokeObjectURL(item.originalUrl);
      item.resultBlob = res.blob;
      item.resultUrl = res.url;
      item.originalUrl = res.originalUrl;
      item.outputName = replaceExt(item.name, res.ext || 'mp4');
      item.status = 'done';
      renderQueueList();

      statusContainer.classList.add('hidden');
      tunerContainer.classList.remove('hidden');
      resultsArea.classList.remove('hidden');

      resultsArea.innerHTML = `
        <div class="result-card">
          <h3 class="result-title">Video Watermark Cleaned Successfully!</h3>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <p class="text-xs result-label">Original Video</p>
              <video src="${item.originalUrl}" controls playsinline class="result-video"></video>
            </div>
            <div>
              <p class="text-xs result-label result-label-clean">Cleaned Video (${res.ext.toUpperCase()})</p>
              <video src="${item.resultUrl}" controls playsinline class="result-video"></video>
            </div>
          </div>
          <div class="result-actions">
            <button type="button" class="btn btn-primary" id="btn-video-dl-again">
              <iconify-icon icon="ph:download-simple-bold" width="16"></iconify-icon>
              Download Cleaned ${res.ext.toUpperCase()}
            </button>
            <button type="button" class="btn btn-secondary" id="btn-video-clean-another">
              <iconify-icon icon="ph:arrows-clockwise" width="16"></iconify-icon>
              Clean Another Video
            </button>
          </div>
        </div>
      `;

      document.getElementById('btn-video-dl-again')?.addEventListener('click', () => {
        triggerDownload(item.resultUrl, item.outputName);
      });
      document.getElementById('btn-video-clean-another')?.addEventListener('click', resetAll);
      smoothScrollTo(resultsArea);
    } catch (err) {
      console.error(err);
      item.status = 'error';
      renderQueueList();
      statusContainer.classList.add('hidden');
      tunerContainer.classList.remove('hidden');
      showToast(`Video processing failed: ${err.message || err}`, 'error');
    } finally {
      isBusy = false;
    }
  });

  async function processAllVideos() {
    if (!queue.length || !videoEngine || isBusy) return;
    isBusy = true;
    tunerContainer.classList.add('hidden');
    statusContainer.classList.remove('hidden');
    resultsArea.classList.add('hidden');
    smoothScrollTo(statusContainer);

    let failed = 0;
    for (let i = 0; i < queue.length; i++) {
      const item = queue[i];
      if (statusTitle) statusTitle.textContent = `Processing video ${i + 1} of ${queue.length}: ${item.name}`;
      try {
        item.status = 'processing';
        renderQueueList();
        const res = await videoEngine.process(item.file, {
          ...item.settings,
          onProgress: ({ progress }) => {
            const overall = ((i + progress) / queue.length) * 100;
            const pct = Math.round(overall);
            progressBar.style.width = `${pct}%`;
            progressText.textContent = `Video ${i + 1}/${queue.length} (${Math.round(progress * 100)}%) — Total ${pct}%`;
          }
        });
        if (item.resultUrl) URL.revokeObjectURL(item.resultUrl);
        if (item.originalUrl) URL.revokeObjectURL(item.originalUrl);
        item.resultBlob = res.blob;
        item.resultUrl = res.url;
        item.originalUrl = res.originalUrl;
        item.outputName = replaceExt(item.name, res.ext || 'mp4');
        item.status = 'done';
      } catch (err) {
        console.error('Batch video error:', item.name, err);
        item.status = 'error';
        failed++;
      }
      renderQueueList();
    }

    isBusy = false;
    statusContainer.classList.add('hidden');
    tunerContainer.classList.remove('hidden');
    syncActionButtons();
    renderBatchVideoResults(failed);
  }

  function renderBatchVideoResults(failed = 0) {
    const doneItems = queue.filter(i => i.status === 'done' && i.resultBlob);
    if (!doneItems.length) {
      showToast('No videos could be processed.', 'error');
      return;
    }
    resultsArea.classList.remove('hidden');
    resultsArea.innerHTML = `
      <div class="result-card">
        <div class="batch-result-header">
          <div>
            <h3 class="result-title">Batch Complete: ${doneItems.length} of ${queue.length} Videos Cleaned</h3>
            <p class="result-sub">${failed > 0 ? `${failed} failed. ` : ''}Audio preserved &amp; ready for download.</p>
          </div>
          <div class="result-actions-inline">
            <button type="button" class="btn btn-success" id="btn-video-res-zip">
              <iconify-icon icon="ph:file-zip-bold" width="17"></iconify-icon> Download All as ZIP (${doneItems.length})
            </button>
            <button type="button" class="btn btn-secondary" id="btn-video-batch-reset">
              <iconify-icon icon="ph:arrows-clockwise" width="16"></iconify-icon> New Batch
            </button>
          </div>
        </div>
        <div class="batch-results-grid">
          ${doneItems.map(item => `
            <div class="batch-result-item">
              <video src="${item.resultUrl}" controls playsinline class="batch-result-video"></video>
              <div class="batch-result-info">
                <span class="batch-result-name" title="${escapeHtml(item.outputName)}">${escapeHtml(item.outputName)}</span>
                <span class="batch-result-dims">${item.width}×${item.height}px</span>
              </div>
              <button type="button" class="btn btn-primary btn-sm" data-batch-dl="${item.id}">
                <iconify-icon icon="ph:download-simple-bold" width="14"></iconify-icon> Download
              </button>
            </div>
          `).join('')}
        </div>
      </div>
    `;

    document.getElementById('btn-video-res-zip')?.addEventListener('click', downloadVideosAsZip);
    document.getElementById('btn-video-batch-reset')?.addEventListener('click', resetAll);
    resultsArea.querySelectorAll('[data-batch-dl]').forEach(btn => {
      btn.addEventListener('click', () => {
        const item = queue.find(i => i.id === Number(btn.dataset.batchDl));
        if (item?.resultUrl) triggerDownload(item.resultUrl, item.outputName);
      });
    });
    smoothScrollTo(resultsArea);
  }

  async function downloadVideosAsZip() {
    const doneItems = queue.filter(i => i.status === 'done' && i.resultBlob);
    if (!doneItems.length) return;
    try {
      const zipBlob = await createZipBlob(doneItems.map(i => ({ name: i.outputName, blob: i.resultBlob })));
      const zipUrl = URL.createObjectURL(zipBlob);
      triggerDownload(zipUrl, 'gemini-cleaned-videos.zip');
      setTimeout(() => URL.revokeObjectURL(zipUrl), 10000);
    } catch (err) {
      console.error('ZIP creation failed:', err);
      showToast('Failed to build ZIP archive: ' + (err.message || err), 'error');
    }
  }

  btnProcessAll?.addEventListener('click', processAllVideos);
  btnDownloadZip?.addEventListener('click', downloadVideosAsZip);
}

// ── GitHub Star Count Fetcher ──
async function fetchGitHubStars() {
  const starCountEl = document.getElementById('star-count-num');
  if (!starCountEl) return;
  try {
    const res = await fetch('https://api.github.com/repos/ishara-madu/gemini-watermark-remover');
    if (res.ok) {
      const data = await res.json();
      if (typeof data.stargazers_count === 'number') {
        starCountEl.textContent = data.stargazers_count;
      }
    }
  } catch (e) {
    console.warn('Could not fetch GitHub star count:', e);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  fetchGitHubStars();
  initCustomSelects();
  initMobileMenu();
  initAutoFavicons();
});

// ── Automatic Favicon Resolver for Tools ──
function initAutoFavicons() {
  document.querySelectorAll('[data-auto-favicon]').forEach((el) => {
    const targetUrl = el.getAttribute('data-auto-favicon') || el.getAttribute('href');
    if (!targetUrl) return;

    const img = el.querySelector('.tool-favicon-img');
    if (!img) return;

    try {
      const parsedUrl = new URL(targetUrl, window.location.href);
      const domain = parsedUrl.hostname;
      const directFavicon = `${parsedUrl.origin}${parsedUrl.pathname.replace(/\/+$/, '')}/assets/favicon-96x96.png`;
      const fallbackFavicon = `https://www.google.com/s2/favicons?domain=${domain}&sz=64`;

      img.onerror = () => {
        if (img.src !== fallbackFavicon) {
          img.src = fallbackFavicon;
        }
      };

      if (!img.src || img.src.includes('undefined')) {
        img.src = directFavicon;
      }
    } catch (e) {
      console.warn('Auto favicon parsing failed:', e);
    }
  });
}

// ── Mobile Hamburger Menu & Navbar Interactions ──
function initMobileMenu() {
  const menuBtn = document.getElementById('mobile-menu-btn');
  const headerActions = document.getElementById('header-actions');
  if (!menuBtn || !headerActions) return;

  const iconHamburger = menuBtn.querySelector('.icon-hamburger');
  const iconClose = menuBtn.querySelector('.icon-close');

  const closeMenu = () => {
    headerActions.classList.remove('open');
    menuBtn.classList.remove('active');
    menuBtn.setAttribute('aria-expanded', 'false');
    if (iconHamburger && iconClose) {
      iconHamburger.classList.remove('hidden');
      iconClose.classList.add('hidden');
    }
  };

  menuBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const isOpen = headerActions.classList.toggle('open');
    menuBtn.classList.toggle('active', isOpen);
    menuBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    if (iconHamburger && iconClose) {
      iconHamburger.classList.toggle('hidden', isOpen);
      iconClose.classList.toggle('hidden', !isOpen);
    }
  });

  // Close mobile menu when clicking nav links or promo links
  headerActions.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => {
      closeMenu();
    });
  });

  document.addEventListener('click', (e) => {
    if (!headerActions.contains(e.target) && !menuBtn.contains(e.target)) {
      closeMenu();
    }
  });

  // Tools dropdown click toggle (for touch/click accessibility)
  const toolsDropdown = document.getElementById('tools-dropdown');
  const toolsBtn = document.getElementById('tools-dropdown-btn');
  if (toolsDropdown && toolsBtn) {
    toolsBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = toolsDropdown.classList.toggle('open');
      toolsBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    });

    document.addEventListener('click', (e) => {
      if (!toolsDropdown.contains(e.target)) {
        toolsDropdown.classList.remove('open');
        toolsBtn.setAttribute('aria-expanded', 'false');
      }
    });
  }
}

// ── Custom Select Component Logic ──
function initCustomSelects() {
  document.querySelectorAll('.custom-select').forEach((selectEl) => {
    const targetId = selectEl.getAttribute('data-select-target');
    const nativeSelect = document.getElementById(targetId);
    if (!nativeSelect) return;

    const trigger = selectEl.querySelector('.custom-select-trigger');
    const valueDisplay = selectEl.querySelector('.custom-select-value');
    const options = selectEl.querySelectorAll('.custom-option');

    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      document.querySelectorAll('.custom-select.open').forEach((other) => {
        if (other !== selectEl) other.classList.remove('open');
      });
      selectEl.classList.toggle('open');
    });

    options.forEach((opt) => {
      opt.addEventListener('click', (e) => {
        e.stopPropagation();
        const val = opt.getAttribute('data-value');
        const text = opt.querySelector('.option-title').textContent;

        valueDisplay.textContent = text;
        options.forEach((o) => o.classList.remove('selected'));
        opt.classList.add('selected');

        nativeSelect.value = val;
        nativeSelect.dispatchEvent(new Event('change'));

        selectEl.classList.remove('open');
      });
    });
  });

  document.addEventListener('click', () => {
    document.querySelectorAll('.custom-select.open').forEach((s) => s.classList.remove('open'));
  });
}
