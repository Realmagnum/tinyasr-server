//! Audio in: any upload to 16 kHz mono f32.
//!
//! WAV is read here (PCM 8/16/24/32-bit, IEEE float 32/64-bit, plain or WAVE_FORMAT_EXTENSIBLE, any channel count,
//! any sample rate). Everything else (m4a, ogg, mp3, flac, webm, compressed WAV) goes through ffmpeg into a
//! temporary 16 kHz mono WAV that is removed as soon as it has been read.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const RATE: u32 = 16_000;
const FFMPEG_TIMEOUT: Duration = Duration::from_secs(120);

pub struct Decoded {
    pub pcm: Vec<f32>,
    /// "wav" (read natively) or "ffmpeg".
    pub via: &'static str,
}

pub fn is_wav(b: &[u8]) -> bool {
    b.len() >= 12 && (&b[..4] == b"RIFF" || &b[..4] == b"RF64") && &b[8..12] == b"WAVE"
}

/// Any upload to 16 kHz mono. `unique` names the temporary files of this request.
pub fn decode(data: &[u8], ffmpeg: &Path, unique: u64) -> Result<Decoded, String> {
    if is_wav(data) {
        match parse_wav(data) {
            Ok((mono, rate)) => return Ok(Decoded { pcm: resample(&mono, rate, RATE), via: "wav" }),
            // a WAV container with a codec this reader does not know (ADPCM, mu-law, ...): let ffmpeg try
            Err(native) => {
                return via_ffmpeg(data, ffmpeg, unique).map_err(|e| format!("{native}; {e}"));
            }
        }
    }
    via_ffmpeg(data, ffmpeg, unique)
}

/// Mono samples in [-1, 1] and the file's sample rate.
pub fn parse_wav(b: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if !is_wav(b) {
        return Err("not a WAV file".into());
    }
    let u16_at = |d: &[u8], i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
    let u32_at = |d: &[u8], i: usize| u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]);
    let mut fmt: Option<(u16, usize, u32, usize)> = None; // (format tag, channels, rate, bits)
    let mut p = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let len = u32_at(b, p + 4) as usize;
        let start = p + 8;
        // a streamed file (ffmpeg to a pipe) leaves 0 or 0xFFFFFFFF as the data length: the data runs to the end
        let end = if id == b"data" && (len == 0 || len == 0xFFFF_FFFF || start.saturating_add(len) > b.len()) { b.len() } else { start.saturating_add(len).min(b.len()) };
        let d = &b[start..end];
        match id {
            b"fmt " => {
                if d.len() < 16 {
                    return Err("WAV: short fmt chunk".into());
                }
                let mut tag = u16_at(d, 0);
                if tag == 0xFFFE && d.len() >= 26 {
                    tag = u16_at(d, 24); // WAVE_FORMAT_EXTENSIBLE: the real format starts the sub-format GUID
                }
                fmt = Some((tag, u16_at(d, 2) as usize, u32_at(d, 4), u16_at(d, 14) as usize));
            }
            b"data" => {
                let (tag, ch, rate, bits) = fmt.ok_or("WAV: data before fmt")?;
                if ch == 0 || rate == 0 {
                    return Err("WAV: no channels or sample rate".into());
                }
                let bytes = bits / 8;
                let sample: fn(&[u8]) -> f32 = match (tag, bits) {
                    (1, 8) => |s| (s[0] as f32 - 128.0) / 128.0,
                    (1, 16) => |s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                    (1, 24) => |s| (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
                    (1, 32) => |s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                    (3, 32) => |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                    (3, 64) => |s| f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32,
                    _ => return Err(format!("WAV: unsupported encoding (format {tag}, {bits} bit)")),
                };
                let frame = bytes * ch;
                let scale = 1.0 / ch as f32;
                let mono = d
                    .chunks_exact(frame)
                    .map(|f| {
                        let sum: f32 = f.chunks_exact(bytes).map(sample).sum();
                        let v = sum * scale;
                        if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                    })
                    .collect();
                return Ok((mono, rate));
            }
            _ => {}
        }
        p = start.saturating_add(len).saturating_add(len & 1);
    }
    Err("WAV: no audio data".into())
}

/// Band-limited resampling (Hann-windowed sinc, 16 zero crossings a side). Only runs when the rate is not already `to`.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let cutoff = ratio.min(1.0) * 0.96; // of the input Nyquist; a little under to keep the transition band out
    let half = 16.0 / cutoff; // filter half-width in input samples
    let n_out = (x.len() as f64 * ratio).floor() as usize;
    let last = x.len() as isize - 1;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let c = i as f64 / ratio;
        let lo = ((c - half).ceil() as isize).max(0);
        let hi = ((c + half).floor() as isize).min(last);
        let mut acc = 0.0f64;
        for n in lo..=hi {
            let t = n as f64 - c;
            let u = std::f64::consts::PI * cutoff * t;
            let sinc = if u.abs() < 1e-9 { 1.0 } else { u.sin() / u };
            let window = 0.5 + 0.5 * (std::f64::consts::PI * t / half).cos();
            acc += x[n as usize] as f64 * cutoff * sinc * window;
        }
        out.push((acc as f32).clamp(-1.0, 1.0));
    }
    out
}

/// Removes its file when dropped (also when the request fails or panics).
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn via_ffmpeg(data: &[u8], ffmpeg: &Path, unique: u64) -> Result<Decoded, String> {
    if !ffmpeg.is_file() {
        return Err(format!("this is not a WAV file and ffmpeg was not found at {}", ffmpeg.display()));
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let base = std::env::temp_dir().join(format!("tinyasr-server-{}-{unique}-{stamp}", std::process::id()));
    let input = TempFile(base.with_extension("in"));
    let output = TempFile(base.with_extension("wav"));
    {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let mut f = o.open(&input.0).map_err(|e| format!("temporary file: {e}"))?;
        f.write_all(data).map_err(|e| format!("temporary file: {e}"))?;
    }
    let mut child = Command::new(ffmpeg)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&input.0)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav"])
        .arg(&output.0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() > FFMPEG_TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("ffmpeg: conversion timed out".into());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(format!("ffmpeg: {e}")),
        }
    };
    if !status.success() {
        return Err("unsupported or damaged audio (ffmpeg could not decode it)".into());
    }
    let wav = std::fs::read(&output.0).map_err(|e| format!("ffmpeg output: {e}"))?;
    let (mono, rate) = parse_wav(&wav)?;
    Ok(Decoded { pcm: resample(&mono, rate, RATE), via: "ffmpeg" })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(tag: u16, ch: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ch.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * ch as u32 * bits as u32 / 8).to_le_bytes());
        b.extend_from_slice(&(ch * bits / 8).to_le_bytes());
        b.extend_from_slice(&bits.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn pcm16_mono_and_stereo() {
        let d: Vec<u8> = [16384i16, -16384].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(parse_wav(&wav(1, 1, 16000, 16, &d)).unwrap(), (vec![0.5, -0.5], 16000));
        // stereo: the two channels of one frame are averaged
        assert_eq!(parse_wav(&wav(1, 2, 44100, 16, &d)).unwrap(), (vec![0.0], 44100));
    }

    #[test]
    fn pcm24_pcm32_float32() {
        let d24: Vec<u8> = vec![0x00, 0x00, 0x40, 0x00, 0x00, 0xC0]; // +0.5, -0.5
        assert_eq!(parse_wav(&wav(1, 1, 48000, 24, &d24)).unwrap(), (vec![0.5, -0.5], 48000));
        let d32: Vec<u8> = [1i32 << 30, -(1i32 << 30)].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(parse_wav(&wav(1, 1, 16000, 32, &d32)).unwrap(), (vec![0.5, -0.5], 16000));
        let df: Vec<u8> = [0.25f32, -0.75].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(parse_wav(&wav(3, 1, 16000, 32, &df)).unwrap(), (vec![0.25, -0.75], 16000));
    }

    #[test]
    fn streamed_length_and_unknown_codec() {
        let d: Vec<u8> = [8192i16; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b = wav(1, 1, 16000, 16, &d);
        let n = b.len();
        b[n - d.len() - 4..n - d.len()].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        assert_eq!(parse_wav(&b).unwrap().0.len(), 4);
        assert!(parse_wav(&wav(7, 1, 8000, 8, &d)).is_err()); // mu-law: left to ffmpeg
        assert!(parse_wav(b"ID3\x04 not a wav at all").is_err());
    }

    #[test]
    fn resample_keeps_a_tone() {
        // 440 Hz at 48 kHz -> 16 kHz: same length in seconds, same amplitude, same frequency
        let x: Vec<f32> = (0..48000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin() * 0.5).collect();
        let y = resample(&x, 48000, 16000);
        assert_eq!(y.len(), 16000);
        let peak = y[2000..14000].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 0.5).abs() < 0.01, "{peak}");
        let crossings = y[..16000].windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!((439..=441).contains(&crossings), "{crossings}");
        // upsampling works too
        assert_eq!(resample(&y, 16000, 8000).len(), 8000);
        assert_eq!(resample(&x[..8000], 8000, 16000).len(), 16000);
    }
}
