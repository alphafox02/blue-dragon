// Copyright 2025-2026 CEMAXECUTER LLC

use num_complex::Complex32;

const MEDIAN_SYMBOLS: usize = 64;
/// Maximum FM discriminator value before rejecting burst.
/// Must accommodate BLE 2M (±0.5 normalized) plus PFB bin frequency offset
/// (up to ±0.28 for RFNM at 122.88 Msps / 122 channels).
const MAX_FREQ_OFFSET: f32 = 0.85;

/// Result of FSK demodulation
pub struct FskResult {
    pub demod: Vec<f32>,
    pub bits: Vec<u8>,
    pub silence: usize,
    pub cfo: f32,
    pub deviation: f32,
    pub resample_ratio: f64,
}

/// FSK demodulator: replaces liquid-dsp's freqdem
#[derive(Clone)]
pub struct FskDemod {
    prev_sample: Complex32,
    last_demod: f32,
    env_sq_ewma: f32,
    blank_run: usize,
    pos_points: Vec<f32>,
    neg_points: Vec<f32>,
    sps: usize,
    /// Ratio of target sample rate to actual sample rate.
    /// 1.0 = no resampling needed (exact rate match).
    /// < 1.0 = actual rate is higher than target (e.g., RFNM 122.88 vs 122 MHz).
    resample_ratio: f64,
}

impl FskDemod {
    pub fn new(sps: usize) -> Self {
        Self::with_resample(sps, 1.0)
    }

    /// Create demodulator with resampling support.
    /// `resample_ratio` = target_channel_rate / actual_channel_rate.
    /// For SDRs with exact sample rates (USRP, bladeRF), ratio = 1.0.
    /// For RFNM at 122.88 Msps / 122 ch: ratio = 2.0 / 2.0144 = 0.99283.
    pub fn with_resample(sps: usize, resample_ratio: f64) -> Self {
        let median_size = sps * MEDIAN_SYMBOLS;
        Self {
            prev_sample: Complex32::new(0.0, 0.0),
            last_demod: 0.0,
            env_sq_ewma: 0.0,
            blank_run: 0,
            pos_points: Vec::with_capacity(median_size),
            neg_points: Vec::with_capacity(median_size),
            sps,
            resample_ratio,
        }
    }

    fn median_size(&self) -> usize {
        self.sps * MEDIAN_SYMBOLS
    }

    fn needs_resample(&self) -> bool {
        (self.resample_ratio - 1.0).abs() > 1e-5
    }

    /// Reset demodulator state
    pub fn reset(&mut self) {
        self.prev_sample = Complex32::new(0.0, 0.0);
        self.last_demod = 0.0;
        self.env_sq_ewma = 0.0;
        self.blank_run = 0;
    }

    /// FM frequency discriminator: arg(y[n] * conj(y[n-1])) / (2*pi*kf)
    /// This replaces liquid-dsp's freqdem_demodulate_block.
    /// The kf=0.5 normalization matches liquid-dsp's freqdem_create(0.5f),
    /// producing output in roughly [-1, 1] range for BLE signals.
    fn freq_discriminate(&mut self, burst: &[Complex32]) -> Vec<f32> {
        let mut demod = Vec::with_capacity(burst.len());
        self.freq_discriminate_into(burst, &mut demod);
        demod
    }

    /// Append the discriminator output for `burst` to `demod`, continuing
    /// from the previous sample.
    fn freq_discriminate_into(&mut self, burst: &[Complex32], demod: &mut Vec<f32>) {
        // kf = 0.5 → normalization = 1/(2*pi*0.5) = 1/pi
        const KF_NORM: f32 = std::f32::consts::FRAC_1_PI;
        const ENV_ALPHA: f32 = 0.1;
        let max_blank = 6 * self.sps;

        for &sample in burst {
            let mag_sq = sample.norm_sqr();
            let is_blank = mag_sq < 1e-12
                || (self.env_sq_ewma > 1e-8
                    && mag_sq < self.env_sq_ewma * 0.04
                    && self.blank_run < max_blank);
            if is_blank {
                // Hold last valid frequency over short ADC blanking dips and
                // clear prev_sample so re-lock does not wrap phase across the gap.
                demod.push(self.last_demod);
                self.blank_run += 1;
                self.prev_sample = Complex32::new(0.0, 0.0);
                continue;
            }

            if self.blank_run >= max_blank || self.env_sq_ewma == 0.0 {
                self.env_sq_ewma = mag_sq;
            } else {
                self.env_sq_ewma = ENV_ALPHA * mag_sq + (1.0 - ENV_ALPHA) * self.env_sq_ewma;
            }
            self.blank_run = 0;

            if self.prev_sample.norm_sqr() < 1e-12 {
                demod.push(self.last_demod);
            } else {
                let product = sample * self.prev_sample.conj();
                let d = fast_atan2(product.im, product.re) * KF_NORM;
                self.last_demod = d;
                demod.push(d);
            }
            self.prev_sample = sample;
        }
    }

    /// Carrier frequency offset correction using median of positive/negative points.
    /// Returns (cfo, deviation) or None if the burst is invalid.
    fn cfo_median(&mut self, demod: &[f32]) -> Option<(f32, f32)> {
        self.pos_points.clear();
        self.neg_points.clear();

        let end = 8 + self.median_size();
        if end > demod.len() {
            return None;
        }

        let max_outliers = (self.median_size() / 16).max(1);
        let mut outliers = 0usize;
        for &val in &demod[8..end] {
            if !val.is_finite() || val.abs() > MAX_FREQ_OFFSET {
                outliers += 1;
                if outliers > max_outliers {
                    return None;
                }
                continue;
            }
            if val > 0.0 {
                self.pos_points.push(val);
            } else {
                self.neg_points.push(val);
            }
        }

        if self.pos_points.len() < MEDIAN_SYMBOLS / 4 || self.neg_points.len() < MEDIAN_SYMBOLS / 4
        {
            return None;
        }

        self.pos_points
            .sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        self.neg_points
            .sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let midpoint = (self.pos_points[self.pos_points.len() * 3 / 4]
            + self.neg_points[self.neg_points.len() / 4])
            / 2.0;
        let deviation = self.pos_points[self.pos_points.len() * 3 / 4] - midpoint;

        if deviation.abs() < 1e-6 {
            return None; // flat signal, not valid FSK
        }

        Some((midpoint, deviation))
    }

    /// Silence detection: EWMA of |demod|, returns first index where signal exceeds threshold
    fn silence_skip(demod: &[f32]) -> usize {
        const ALPHA: f32 = 0.8;
        let mut ewma: f32 = 0.0;

        for (i, &val) in demod.iter().enumerate() {
            ewma = ALPHA * val.abs() + (1.0 - ALPHA) * ewma;
            if ewma > 0.5 {
                return if i > 0 { i - 1 } else { 0 };
            }
        }
        0
    }

    /// Raw FM discriminator only (no CFO check, no normalization).
    /// Used by LE Coded decoder as a fallback when full demod fails,
    /// since coded preamble correlation works on unnormalized FM output.
    /// Resamples output if channel rate doesn't match target.
    pub fn fm_discriminate_raw(&mut self, burst: &[Complex32]) -> Vec<f32> {
        self.reset();
        let demod = self.freq_discriminate(burst);
        if self.needs_resample() {
            resample_linear(&demod, self.resample_ratio)
        } else {
            demod
        }
    }

    /// Full FSK demodulation pipeline:
    /// 1. FM demodulate
    /// 2. CFO correction (median-based)
    /// 3. Normalize to roughly [-1, 1]
    /// 4. Resample to target rate (if channel rate != target)
    /// 5. Silence detection
    /// 6. Bit slicing (one bit per symbol, sample at center)
    pub fn demodulate(&mut self, burst: &[Complex32]) -> Option<FskResult> {
        self.reset();

        if burst.len() < 8 + self.median_size() {
            return None;
        }

        // The CFO estimate only looks at the start of the burst. Most bursts
        // that fail it are noise, often long, so discriminate the rest only
        // once it passes.
        let head = 8 + self.median_size();
        let mut demod = Vec::with_capacity(burst.len());
        self.freq_discriminate_into(&burst[..head], &mut demod);
        let (cfo, deviation) = self.cfo_median(&demod)?;
        self.freq_discriminate_into(&burst[head..], &mut demod);

        // CFO correction and normalization
        for val in demod.iter_mut() {
            *val -= cfo;
            *val /= deviation;
        }
        // Clamp first sample (tends to be wild)
        if demod[0].abs() > 1.5 {
            demod[0] = 0.0;
        }

        // Resample from actual channel rate to target (sps * 1 MHz).
        // This corrects timing drift from non-integer PFB bin spacing
        // (e.g., RFNM 122.88/61 = 2.0144 Msps → resample to 2.0 Msps).
        if self.needs_resample() {
            demod = resample_linear(&demod, self.resample_ratio);
        }

        let silence_offset = Self::silence_skip(&demod);

        // Bit slicing: sample every sps samples starting at offset+1
        let mut bits = Vec::with_capacity((demod.len() - silence_offset) / self.sps);
        let mut i = silence_offset + 1;
        while i < demod.len() {
            bits.push(if demod[i] > 0.0 { 1 } else { 0 });
            i += self.sps;
        }

        Some(FskResult {
            demod,
            bits,
            silence: silence_offset,
            cfo,
            deviation,
            resample_ratio: self.resample_ratio,
        })
    }
}

/// atan2 to within 4e-7 rad, several times cheaper than libm. The
/// discriminator calls it once per burst sample.
#[inline]
fn fast_atan2(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (ax, ay) = (x.abs(), y.abs());
    let (num, den) = if ay > ax { (ax, ay) } else { (ay, ax) };
    if !(den > 0.0 && den.is_finite()) {
        // Zeros keep their IEEE signs, infinities and NaN their meaning.
        return y.atan2(x);
    }
    // Minimax fit of atan(a) / a in a^2 on [0, 1].
    let a = num / den;
    let s = a * a;
    let mut r = 0.006_811_8_f32;
    r = r * s - 0.033_604_24;
    r = r * s + 0.079_623_68;
    r = r * s - 0.132_333_43;
    r = r * s + 0.198_078_16;
    r = r * s - 0.333_173_7;
    r = r * s + 0.999_996_1;
    r *= a;
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x.is_sign_negative() {
        r = PI - r;
    }
    r.copysign(y)
}

/// Resample a signal using linear interpolation.
/// `ratio` = target_rate / source_rate (< 1.0 means output is shorter).
/// For each output sample i, the corresponding source position is i / ratio.
fn resample_linear(input: &[f32], ratio: f64) -> Vec<f32> {
    let out_len = (input.len() as f64 * ratio).round() as usize;
    let mut output = Vec::with_capacity(out_len);
    let step = 1.0 / ratio; // source samples per output sample
    for i in 0..out_len {
        let src = i as f64 * step;
        let idx = src as usize;
        let frac = (src - idx as f64) as f32;
        if idx + 1 < input.len() {
            output.push(input[idx] * (1.0 - frac) + input[idx + 1] * frac);
        } else if idx < input.len() {
            output.push(input[idx]);
        }
    }
    output
}

/// Re-slice an existing demod signal at a different samples-per-symbol rate.
/// Used to try LE 2M decoding (SPS=1) from the same burst that was already
/// FM-demodulated and CFO-corrected at 2 Msps.
pub fn reslice(demod: &[f32], silence_offset: usize, sps: usize) -> Vec<u8> {
    let mut bits = Vec::with_capacity((demod.len() - silence_offset) / sps);
    let mut i = silence_offset + 1;
    while i < demod.len() {
        bits.push(if demod[i] > 0.0 { 1 } else { 0 });
        i += sps;
    }
    bits
}

#[cfg(test)]
mod tests {

    #[test]
    fn fast_atan2_matches_libm() {
        let mut worst = 0.0f32;
        for i in -200..=200 {
            for j in -200..=200 {
                let (y, x) = (i as f32 * 0.37, j as f32 * 0.53);
                let d = (fast_atan2(y, x) - y.atan2(x)).abs();
                worst = worst.max(d);
            }
        }
        assert!(worst < 1e-6, "max error {worst}");
        for (y, x) in [(0.0f32, 0.0f32), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (0.0, -1.0), (-0.0, -1.0), (1.0, 0.0), (-1.0, -0.0)] {
            assert_eq!(fast_atan2(y, x).to_bits(), y.atan2(x).to_bits(), "atan2({y}, {x})");
        }
    }

    use super::*;

    #[test]
    fn test_freq_discriminator_dc() {
        let mut demod = FskDemod::new(2);
        // Constant frequency signal should give constant output
        let freq = 0.1f32;
        let burst: Vec<Complex32> = (0..256)
            .map(|i| Complex32::from_polar(1.0, freq * i as f32))
            .collect();
        let result = demod.freq_discriminate(&burst);
        // After the first sample, all values should be ~freq/PI (normalized by kf=0.5)
        let expected = freq * std::f32::consts::FRAC_1_PI;
        for &val in &result[1..] {
            assert!(
                (val - expected).abs() < 0.01,
                "got {}, expected {}",
                val,
                expected
            );
        }
    }

    #[test]
    fn test_silence_skip() {
        // Signal that starts quiet then gets loud
        let mut demod = vec![0.0f32; 100];
        for i in 50..100 {
            demod[i] = 1.0;
        }
        let offset = FskDemod::silence_skip(&demod);
        assert!(
            offset > 40 && offset < 55,
            "silence_skip returned {}",
            offset
        );
    }

    #[test]
    fn test_resample_identity() {
        // Ratio 1.0 should produce identical output
        let input: Vec<f32> = (0..100).map(|i| i as f32 * 0.1).collect();
        let output = resample_linear(&input, 1.0);
        assert_eq!(output.len(), input.len());
        for (a, b) in input.iter().zip(output.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_resample_downsample() {
        // Ratio < 1.0: output should be shorter
        let input: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin()).collect();
        let ratio = 2.0 / 2.0144; // RFNM case
        let output = resample_linear(&input, ratio);
        let expected_len = (1000.0 * ratio).round() as usize;
        assert_eq!(output.len(), expected_len);
        // First and last samples should be close to input
        assert!((output[0] - input[0]).abs() < 0.01);
    }

    fn synth_fsk_burst(bits: &[u8], sps: usize, amp: f32) -> Vec<Complex32> {
        let mut phase = 0.0f32;
        let dphi = std::f32::consts::PI * 0.5 / sps as f32;
        let mut out = Vec::with_capacity(bits.len() * sps);
        for &b in bits {
            let sign = if b == 1 { 1.0 } else { -1.0 };
            for _ in 0..sps {
                phase += sign * dphi;
                out.push(Complex32::from_polar(amp, phase));
            }
        }
        out
    }

    #[test]
    fn test_demodulate_blanking_dip() {
        let bits: Vec<u8> = (0..180).map(|i| ((i * 7 + 3) & 1) as u8).collect();
        let mut burst = synth_fsk_burst(&bits, 2, 1.0);
        // Inject a 3-sample zeroed ADC blanking dip in the middle of the burst
        for s in &mut burst[200..203] {
            *s = Complex32::new(0.0, 0.0);
        }
        let mut demod = FskDemod::new(2);
        let res = demod
            .demodulate(&burst)
            .expect("demodulate should tolerate short blanking dip");
        // Verify no wild phase-wraparound spike at re-lock
        for &v in &res.demod {
            assert!(v.abs() < 2.0, "unexpected demod spike: {}", v);
        }
        assert!(res.bits.len() >= 160);
    }

    #[test]
    fn test_demodulate_loud_preamble_no_latchup() {
        let bits: Vec<u8> = (0..200).map(|i| (i & 1) as u8).collect();
        let mut burst = synth_fsk_burst(&bits, 2, 1.0);
        // Make the first 16 samples 10x louder to test envelope latch-up recovery
        for s in &mut burst[..16] {
            *s *= 10.0;
        }
        let mut demod = FskDemod::new(2);
        let res = demod
            .demodulate(&burst)
            .expect("demodulate should recover after loud preamble without latch-up");
        // Verify tail bits alternate cleanly after blank_run cap expires
        let tail = &res.bits[res.bits.len() - 40..];
        let transitions = tail.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(
            transitions >= 30,
            "expected alternating tail bits, got {} transitions",
            transitions
        );
    }
}
