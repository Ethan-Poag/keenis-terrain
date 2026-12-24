//! High-frequency micro-relief roughness & 2D FFT radial Power Spectral Density (PSD) metrics.
//!
//! Operates on a square 1:1 block-scale heightfield (typically 128x128 blocks, `step = 1`).
//! Designed to quantitatively compare `v15-micro-noise-*` and `v15-delta-*` branches against
//! `swarm-v14`.

use std::f64::consts::PI;

#[derive(Clone, Debug, Default)]
pub struct MicroSpectrumMetrics {
    /// RMS of discrete 2D Laplacian (h[x+1]+h[x-1]+h[z+1]+h[z-1]-4h[x,z]) at 1-block scale (m).
    pub laplacian_rms: f32,
    /// RMS of high-pass residual `h - box_mean(h, r=2)` (~2..4m wavelengths) (m).
    pub hp4_rms: f32,
    /// RMS of high-pass residual `h - box_mean(h, r=8)` (~2..16m wavelengths) (m).
    pub hp16_rms: f32,
    /// RMS of 1-block finite-difference gradient magnitude (m/block).
    pub grad_rms: f32,
    /// Slope-normalized micro-roughness: `hp16_rms / max(slope_mean, 0.05)`.
    pub roughness_index: f32,
    /// RMS spectral amplitude (m) in spatial wavelength band 2..4 blocks.
    pub psd_band_2_4m: f32,
    /// RMS spectral amplitude (m) in spatial wavelength band 4..8 blocks.
    pub psd_band_4_8m: f32,
    /// RMS spectral amplitude (m) in spatial wavelength band 8..16 blocks.
    pub psd_band_8_16m: f32,
    /// RMS spectral amplitude (m) in spatial wavelength band 16..32 blocks.
    pub psd_band_16_32m: f32,
    /// RMS spectral amplitude (m) in spatial wavelength band 32..64 blocks.
    pub psd_band_32_64m: f32,
    /// Ratio of fine micro-detail energy (2..8m) to meso/macro energy (16..64m).
    pub psd_hf_ratio: f32,
    /// Log-log slope `beta` of radial PSD `P(k) ~ k^beta` over wavelengths 3..48 blocks.
    /// Natural fBm terrain typically has beta in [-3.0, -1.8].
    pub psd_spectral_slope: f32,
    /// Ratio of RMS height-step across 16-block chunk boundaries vs interior columns (~1.00 = no seams).
    pub chunk_seam_ratio: f32,
    /// High-pass 16m residual field (same dimensions as input) for visualization.
    pub hp16_field: Vec<f32>,
}

#[derive(Clone, Copy)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// In-place radix-2 Cooley-Tukey 1D FFT (`buf.len()` must be a power of 2).
fn fft_1d(buf: &mut [C64]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f64);
        let wlen = C64::new(ang.cos(), ang.sin());
        let half = len >> 1;
        for start in (0..n).step_by(len) {
            let mut w = C64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half].mul(w);
                buf[start + k] = u.add(v);
                buf[start + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
    }
}

fn box_smooth(heights: &[f32], n: usize, radius: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f64; n * n];
    let mut out = vec![0.0f32; n * n];
    let r = radius as isize;

    // Horizontal pass
    for z in 0..n {
        let row = z * n;
        for x in 0..n {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min((n - 1) as isize) as usize;
            let mut sum = 0.0f64;
            for kx in x0..=x1 {
                sum += heights[row + kx] as f64;
            }
            tmp[row + x] = sum / (x1 - x0 + 1) as f64;
        }
    }
    // Vertical pass
    for z in 0..n {
        let z0 = (z as isize - r).max(0) as usize;
        let z1 = (z as isize + r).min((n - 1) as isize) as usize;
        let cnt = (z1 - z0 + 1) as f64;
        for x in 0..n {
            let mut sum = 0.0f64;
            for kz in z0..=z1 {
                sum += tmp[kz * n + x];
            }
            out[z * n + x] = (sum / cnt) as f32;
        }
    }
    out
}

/// Compute comprehensive micro-relief & 2D FFT spectral metrics on an `n x n` heightfield
/// (`n` must be a power of 2, e.g., 128) sampled at `step` blocks per cell (typically 1).
pub fn analyze_micro_spectrum(
    heights: &[f32],
    n: usize,
    x0: i32,
    z0: i32,
    step: i32,
) -> MicroSpectrumMetrics {
    assert_eq!(heights.len(), n * n);
    assert!(n.is_power_of_two() && n >= 16);

    let s = step as f64;

    // 1. Discrete Laplacian RMS, gradient RMS, and chunk-boundary seam ratio
    let mut lap_sq = 0.0f64;
    let mut lap_cnt = 0usize;
    let mut grad_sq = 0.0f64;
    let mut grad_sum = 0.0f64;
    let mut grad_cnt = 0usize;

    let mut seam_sq = 0.0f64;
    let mut seam_cnt = 0usize;
    let mut intr_sq = 0.0f64;
    let mut intr_cnt = 0usize;

    for z in 1..(n - 1) {
        let wz = z0 + (z as i32) * step;
        for x in 1..(n - 1) {
            let wx = x0 + (x as i32) * step;
            let h0 = heights[z * n + x] as f64;
            let hx_p = heights[z * n + (x + 1)] as f64;
            let hx_m = heights[z * n + (x - 1)] as f64;
            let hz_p = heights[(z + 1) * n + x] as f64;
            let hz_m = heights[(z - 1) * n + x] as f64;

            let lap = (hx_p + hx_m + hz_p + hz_m - 4.0 * h0) / (s * s);
            lap_sq += lap * lap;
            lap_cnt += 1;

            let gx = (hx_p - hx_m) / (2.0 * s);
            let gz = (hz_p - hz_m) / (2.0 * s);
            let gmag = (gx * gx + gz * gz).sqrt();
            grad_sq += gmag * gmag;
            grad_sum += gmag;
            grad_cnt += 1;

            // Check 1-step finite differences along X and Z for 16-block chunk seams
            if step == 1 {
                let dx_step = (hx_p - h0) - (h0 - hx_m); // second diff highlights step jumps
                if (wx + 1).rem_euclid(16) == 0 || wx.rem_euclid(16) == 0 {
                    seam_sq += dx_step * dx_step;
                    seam_cnt += 1;
                } else {
                    intr_sq += dx_step * dx_step;
                    intr_cnt += 1;
                }
                let dz_step = (hz_p - h0) - (h0 - hz_m);
                if (wz + 1).rem_euclid(16) == 0 || wz.rem_euclid(16) == 0 {
                    seam_sq += dz_step * dz_step;
                    seam_cnt += 1;
                } else {
                    intr_sq += dz_step * dz_step;
                    intr_cnt += 1;
                }
            }
        }
    }

    let laplacian_rms = (lap_sq / lap_cnt.max(1) as f64).sqrt() as f32;
    let grad_rms = (grad_sq / grad_cnt.max(1) as f64).sqrt() as f32;
    let grad_mean = (grad_sum / grad_cnt.max(1) as f64) as f32;
    let chunk_seam_ratio = if seam_cnt > 0 && intr_cnt > 0 && intr_sq > 1e-12 {
        ((seam_sq / seam_cnt as f64) / (intr_sq / intr_cnt as f64)).sqrt() as f32
    } else {
        1.0
    };

    // 2. High-pass residuals (r=2 -> ~4m, r=8 -> ~16m)
    let sm4 = box_smooth(heights, n, (2 / step.max(1)).max(1) as usize);
    let sm16 = box_smooth(heights, n, (8 / step.max(1)).max(2) as usize);
    let mut hp4_sq = 0.0f64;
    let mut hp16_sq = 0.0f64;
    let mut hp16_field = vec![0.0f32; n * n];
    // Exclude border margin of 8 cells from RMS to avoid edge bias
    let margin = 8.min(n / 4);
    let mut hp_cnt = 0usize;
    for z in 0..n {
        for x in 0..n {
            let idx = z * n + x;
            let r4 = (heights[idx] - sm4[idx]) as f64;
            let r16 = (heights[idx] - sm16[idx]) as f64;
            hp16_field[idx] = r16 as f32;
            if z >= margin && z < n - margin && x >= margin && x < n - margin {
                hp4_sq += r4 * r4;
                hp16_sq += r16 * r16;
                hp_cnt += 1;
            }
        }
    }
    let hp4_rms = (hp4_sq / hp_cnt.max(1) as f64).sqrt() as f32;
    let hp16_rms = (hp16_sq / hp_cnt.max(1) as f64).sqrt() as f32;
    let roughness_index = hp16_rms / grad_mean.max(0.05);

    // 3. Planar detrend + 2D Hann window + 2D FFT
    // Fit linear plane h(x,z) ~ a + bx*cx + bz*cz via least squares over centered coords
    let half = (n as f64 - 1.0) * 0.5;
    let mut sum_h = 0.0f64;
    let mut sum_xh = 0.0f64;
    let mut sum_zh = 0.0f64;
    let mut sum_x2 = 0.0f64;
    for z in 0..n {
        let cz = z as f64 - half;
        for x in 0..n {
            let cx = x as f64 - half;
            let h = heights[z * n + x] as f64;
            sum_h += h;
            sum_xh += cx * h;
            sum_zh += cz * h;
            sum_x2 += cx * cx;
        }
    }
    let nn = (n * n) as f64;
    let mean_h = sum_h / nn;
    let bx = sum_xh / sum_x2.max(1.0);
    let bz = sum_zh / sum_x2.max(1.0);

    // 1D Hann weights
    let hann: Vec<f64> = (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
        .collect();
    let mut win_pow = 0.0f64;

    let mut data = vec![C64::new(0.0, 0.0); n * n];
    for z in 0..n {
        let cz = z as f64 - half;
        for x in 0..n {
            let cx = x as f64 - half;
            let detrended = heights[z * n + x] as f64 - (mean_h + bx * cx + bz * cz);
            let w = hann[x] * hann[z];
            win_pow += w * w;
            data[z * n + x] = C64::new(detrended * w, 0.0);
        }
    }

    // Row FFTs
    for z in 0..n {
        fft_1d(&mut data[z * n..(z + 1) * n]);
    }
    // Column FFTs
    let mut col = vec![C64::new(0.0, 0.0); n];
    for x in 0..n {
        for z in 0..n {
            col[z] = data[z * n + x];
        }
        fft_1d(&mut col);
        for z in 0..n {
            data[z * n + x] = col[z];
        }
    }

    // Parseval normalization: sum(|F|^2) / (N^2 * win_pow) = variance of signal
    let norm = nn * win_pow.max(1e-12);
    let domain_m = (n as f64) * s; // 128m for n=128, step=1

    // Accumulate total Parseval variance per spatial wavelength band
    // Wavelength lambda = domain_m / k_mag
    let mut band_pow = [0.0f64; 5]; // [2..4, 4..8, 8..16, 16..32, 32..64]
    let max_r = n / 2;
    let mut radial_sum = vec![0.0f64; max_r + 1];
    let mut radial_cnt = vec![0usize; max_r + 1];

    for kz_idx in 0..n {
        let kz = if kz_idx <= n / 2 {
            kz_idx as f64
        } else {
            kz_idx as f64 - n as f64
        };
        for kx_idx in 0..n {
            let kx = if kx_idx <= n / 2 {
                kx_idx as f64
            } else {
                kx_idx as f64 - n as f64
            };
            let kmag = (kx * kx + kz * kz).sqrt();
            if kmag < 0.5 {
                continue;
            }
            let p = data[kz_idx * n + kx_idx].norm_sqr() / norm;
            let lambda = domain_m / kmag;
            if lambda >= 2.0 && lambda < 4.0 {
                band_pow[0] += p;
            } else if lambda >= 4.0 && lambda < 8.0 {
                band_pow[1] += p;
            } else if lambda >= 8.0 && lambda < 16.0 {
                band_pow[2] += p;
            } else if lambda >= 16.0 && lambda < 32.0 {
                band_pow[3] += p;
            } else if lambda >= 32.0 && lambda <= 64.0 {
                band_pow[4] += p;
            }

            let rbin = kmag.round() as usize;
            if rbin >= 1 && rbin <= max_r {
                radial_sum[rbin] += p;
                radial_cnt[rbin] += 1;
            }
        }
    }

    // Fit log10(P_radial) vs log10(k) over wavelengths 3..48 blocks
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    let mut scnt = 0usize;
    for rbin in 2..=max_r {
        if radial_cnt[rbin] == 0 {
            continue;
        }
        let lambda = domain_m / (rbin as f64);
        if !(3.0..=48.0).contains(&lambda) {
            continue;
        }
        let mean_p = radial_sum[rbin] / radial_cnt[rbin] as f64;
        if mean_p <= 1e-18 {
            continue;
        }
        let lx = (rbin as f64).log10();
        let ly = mean_p.log10();
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
        scnt += 1;
    }
    let psd_spectral_slope = if scnt >= 3 {
        let m = scnt as f64;
        let denom = m * sxx - sx * sx;
        if denom.abs() > 1e-12 {
            ((m * sxy - sx * sy) / denom) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };

    let hf_pow = band_pow[0] + band_pow[1];
    let mf_pow = band_pow[3] + band_pow[4];
    let psd_hf_ratio = if mf_pow > 1e-12 {
        (hf_pow / mf_pow).sqrt() as f32
    } else {
        0.0
    };

    MicroSpectrumMetrics {
        laplacian_rms,
        hp4_rms,
        hp16_rms,
        grad_rms,
        roughness_index,
        psd_band_2_4m: band_pow[0].sqrt() as f32,
        psd_band_4_8m: band_pow[1].sqrt() as f32,
        psd_band_8_16m: band_pow[2].sqrt() as f32,
        psd_band_16_32m: band_pow[3].sqrt() as f32,
        psd_band_32_64m: band_pow[4].sqrt() as f32,
        psd_hf_ratio,
        psd_spectral_slope,
        chunk_seam_ratio,
        hp16_field,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_plane_has_zero_roughness() {
        let n = 128;
        let mut h = vec![0.0f32; n * n];
        for z in 0..n {
            for x in 0..n {
                h[z * n + x] = 100.0 + 0.5 * x as f32 - 0.25 * z as f32;
            }
        }
        let m = analyze_micro_spectrum(&h, n, 0, 0, 1);
        assert!(m.laplacian_rms < 1e-5, "lap={}", m.laplacian_rms);
        assert!(m.psd_band_2_4m < 1e-4, "b24={}", m.psd_band_2_4m);
        assert!(m.psd_band_4_8m < 1e-4, "b48={}", m.psd_band_4_8m);
    }

    #[test]
    fn sine_wave_6m_peaks_in_4_8m_band() {
        let n = 128;
        let mut h = vec![0.0f32; n * n];
        for z in 0..n {
            for x in 0..n {
                // Wavelength 6 blocks -> RMS amplitude = 1.0 / sqrt(2) ~ 0.707
                h[z * n + x] = (2.0 * std::f32::consts::PI * x as f32 / 6.0).sin();
            }
        }
        let m = analyze_micro_spectrum(&h, n, 0, 0, 1);
        assert!(
            m.psd_band_4_8m > 0.55 && m.psd_band_4_8m < 0.85,
            "expected ~0.707 in 4..8m band, got {}",
            m.psd_band_4_8m
        );
        assert!(m.psd_band_4_8m > m.psd_band_16_32m * 5.0);
        assert!(
            (m.chunk_seam_ratio - 1.0).abs() < 0.15,
            "seam={}",
            m.chunk_seam_ratio
        );
    }
}
