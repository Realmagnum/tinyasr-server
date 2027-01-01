//! Standalone streaming ASR example powered by `tinyasr::Session`.
//!
//! Feeds a WAV file in real-time-sized PCM chunks (default 320 ms), prints live
//! `partial`, `commit`, and `replace` events with timestamps, and reports final text + RTF.
//!
//! Usage:
//!   cargo run --release --example stream -- \
//!     --model models/en-ru-uk.tzf.gz \
//!     --vad models/silero_vad.onnx \
//!     --wav clip.wav \
//!     [--lang ru] [--chunk-ms 320] [--prompt "term1, term2"] [--itn off|ru]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use tinyasr::{Event, Models, Options, Session, Word};
use tinyasr_server::{
    DEFAULT_MAX_HOTWORDS, ItnMode, MAX_HOTWORDS_LIMIT, audio, itn, join_words, parse_hotwords, load_lid, read_model, request_lang, resolve_lang, set_tinypar_path,
};

const USAGE: &str = "Usage: stream --model <path> --wav <file.wav> [options]

Options:
  --model <file>         .tzf or .tzf.gz model (required)
  --wav <file>           input WAV file (required)
  --vad <file>           silero_vad.onnx (default: models/silero_vad.onnx or sibling of --model)
  --tinypar <file>       optional .tpar or .tpar.gz
  --lid <file>           .bin or .bin.gz for --lang auto
  --lang <code>          language code (default: ru)
  --chunk-ms <n>         chunk size in ms, 40..=5000 (default: 320)
  --prompt <terms>       optional hotwords separated by commas, semicolons, or newlines
  --hotword-score <f>    boost for hotwords (default: 1.3)
  --max-hotwords <n>     max hotwords, 0..=10000 (default: 2000)
  --threads <n>          inference threads (default: 4)
  --beam <n>             beam width for full-context re-decodes (default: 4)
  --itn <off|ru>         optional Russian number normalization (default: off)
  --realtime             sleep between chunks to simulate a live microphone stream
  -h, --help             show this help
";

struct Args {
    model: PathBuf,
    wav: PathBuf,
    vad: Option<PathBuf>,
    tinypar: Option<PathBuf>,
    lid: Option<PathBuf>,
    lang: String,
    chunk_ms: usize,
    prompt: String,
    hotword_score: f32,
    max_hotwords: usize,
    threads: usize,
    beam: usize,
    itn: ItnMode,
    realtime: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut wav: Option<PathBuf> = None;
    let mut vad: Option<PathBuf> = None;
    let (mut tinypar, mut lid) = (None, None);
    let mut lang = String::from("ru");
    let mut chunk_ms: usize = 320;
    let mut prompt = String::new();
    let mut hotword_score: f32 = 1.3;
    let mut max_hotwords: usize = DEFAULT_MAX_HOTWORDS;
    let mut threads: usize = 4;
    let mut beam: usize = 4;
    let mut itn_mode = ItnMode::Off;
    let mut realtime = false;

    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        if a == "-h" || a == "--help" {
            print!("{USAGE}");
            std::process::exit(0);
        }
        if a == "--realtime" {
            realtime = true;
            continue;
        }
        let Some(rest) = a.strip_prefix("--") else {
            return Err(format!("unexpected argument: {a}"));
        };
        let (key, val) = match rest.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => (rest.to_string(), it.next().ok_or_else(|| format!("--{rest} needs a value"))?),
        };
        match key.as_str() {
            "model" => model = Some(val.into()),
            "wav" => wav = Some(val.into()),
            "vad" => vad = Some(val.into()),
            "tinypar" => tinypar = Some(val.into()),
            "lid" => lid = Some(val.into()),
            "lang" => lang = val.trim().to_ascii_lowercase(),
            "chunk-ms" => {
                chunk_ms = val.trim().parse().map_err(|_| format!("--chunk-ms: not a number: {val}"))?;
                if !(40..=5000).contains(&chunk_ms) {
                    return Err(format!("--chunk-ms: must be 40..=5000, got {chunk_ms}"));
                }
            }
            "prompt" => prompt = val,
            "hotword-score" => {
                hotword_score = val.trim().parse().map_err(|_| format!("--hotword-score: not a number: {val}"))?;
                if !(hotword_score.is_finite() && hotword_score > 0.0) {
                    return Err("--hotword-score must be positive".into());
                }
            }
            "max-hotwords" => {
                max_hotwords = val.trim().parse().map_err(|_| format!("--max-hotwords: not a number: {val}"))?;
                if max_hotwords > MAX_HOTWORDS_LIMIT {
                    return Err(format!("--max-hotwords: must be 0..={MAX_HOTWORDS_LIMIT}, got {max_hotwords}"));
                }
            }
            "threads" => {
                threads = val.trim().parse::<usize>().map_err(|_| format!("--threads: not a number: {val}"))?.clamp(1, 64);
            }
            "beam" => {
                beam = val.trim().parse::<usize>().map_err(|_| format!("--beam: not a number: {val}"))?.clamp(1, 16);
            }
            "itn" => itn_mode = ItnMode::parse(&val)?,
            other => return Err(format!("unknown option: --{other}")),
        }
    }

    Ok(Args {
        model: model.ok_or("--model is required")?,
        wav: wav.ok_or("--wav is required")?,
        vad,
        tinypar,
        lid,
        lang,
        chunk_ms,
        prompt,
        hotword_score,
        max_hotwords,
        threads,
        beam,
        itn: itn_mode,
        realtime,
    })
}

fn resolve_vad(args: &Args) -> Result<PathBuf, String> {
    if let Some(p) = &args.vad {
        return Ok(p.clone());
    }
    let default = PathBuf::from("models/silero_vad.onnx");
    if default.is_file() {
        return Ok(default);
    }
    if let Some(dir) = args.model.parent() {
        let sibling = dir.join("silero_vad.onnx");
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    Err("silero_vad.onnx not found; pass --vad <path>".into())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("stream: {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let vad_path = resolve_vad(&args).unwrap_or_else(|e| {
        eprintln!("stream: {e}");
        std::process::exit(1);
    });

    let t_load = Instant::now();
    let asr = read_model(&args.model).unwrap_or_else(|e| {
        eprintln!("stream: {e}");
        std::process::exit(1);
    });
    let vad = read_model(&vad_path).unwrap_or_else(|e| {
        eprintln!("stream: vad {}: {e}", vad_path.display());
        std::process::exit(1);
    });
    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap_or_else(|e| {
        eprintln!("stream: load failed: {e}");
        std::process::exit(1);
    });
    drop(asr);
    let fail = |e: String| -> ! {
        eprintln!("stream: {e}");
        std::process::exit(1);
    };
    if let Some(path) = &args.tinypar {
        set_tinypar_path(&mut models, path).unwrap_or_else(|e| fail(e));
    }
    let lid = args.lid.as_deref().map(|path| load_lid(path, &vad, args.threads)).transpose().unwrap_or_else(|e| fail(e));
    drop(vad);
    models.set_threads(args.threads);
    let langs: Vec<String> = models.langs().iter().map(|s| s.to_string()).collect();
    let lang = request_lang(Some(&args.lang), &langs, "ru", lid.is_some()).unwrap_or_else(|e| fail(e));

    let wav_bytes = std::fs::read(&args.wav).unwrap_or_else(|e| {
        eprintln!("stream: wav {}: {e}", args.wav.display());
        std::process::exit(1);
    });
    let (mono, rate) = audio::parse_wav(&wav_bytes).unwrap_or_else(|e| {
        eprintln!("stream: {e}");
        std::process::exit(1);
    });
    let pcm = audio::resample(&mono, rate, audio::RATE);
    let (lang, _) = resolve_lang(&lang, "ru", &models, lid.as_ref(), &pcm);
    let audio_secs = pcm.len() as f64 / audio::RATE as f64;

    let hotwords = parse_hotwords(&args.prompt, args.max_hotwords);
    let mut session = Session::new(&models, &lang, Options { beam: args.beam, ..Default::default() }).unwrap_or_else(|e| {
        eprintln!("stream: session init failed: {e}");
        std::process::exit(1);
    });
    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(String::as_str).collect();
        session.set_context_phrases(&refs, args.hotword_score);
    }

    eprintln!(
        "Loaded model in {} ms | lang={} | audio={audio_secs:.2}s | chunk={}ms | threads={} | beam={} | hotwords={} | itn={}",
        t_load.elapsed().as_millis(),
        session.lang(),
        args.chunk_ms,
        args.threads,
        args.beam,
        hotwords.len(),
        args.itn.as_str(),
    );

    let chunk_samples = (audio::RATE as usize * args.chunk_ms / 1000).max(1);
    let mut committed: Vec<Word> = Vec::new();
    let mut first_partial: Option<f64> = None;
    let mut first_commit: Option<f64> = None;
    let mut decode_secs = 0.0f64;
    let mut max_lag_secs = 0.0f64;
    let mut fed_samples = 0usize;
    let stream_start = Instant::now();

    let mut handle_events = |events: Vec<Event>, audio_t: f64| {
        for ev in events {
            match ev {
                Event::Partial { open, tail } => {
                    let mut all = Vec::with_capacity(open.len() + tail.len());
                    all.extend_from_slice(&open);
                    all.extend_from_slice(&tail);
                    let text = itn::apply(join_words(&all).trim(), args.itn);
                    if !text.is_empty() {
                        if first_partial.is_none() {
                            first_partial = Some(audio_t);
                        }
                        println!("[{audio_t:6.2}s] partial: {text}");
                    }
                }
                Event::Commit(words) => {
                    let start = words.first().map_or(0.0, |w| w.start);
                    let end = words.last().map_or(0.0, |w| w.end);
                    let text = itn::apply(join_words(&words).trim(), args.itn);
                    committed.extend(words);
                    if !text.is_empty() {
                        if first_commit.is_none() {
                            first_commit = Some(audio_t);
                        }
                        println!("[{audio_t:6.2}s] commit : {text} ({start:.2}s..{end:.2}s)");
                    }
                }
                Event::Replace(words) => {
                    let text = itn::apply(join_words(&words).trim(), args.itn);
                    committed = words;
                    println!("[{audio_t:6.2}s] replace: {text}");
                }
                Event::Eou { at, p } => println!("[{at:6.2}s] end_of_turn={} p={p:.3}", p > 0.5),
            }
        }
    };

    for chunk in pcm.chunks(chunk_samples) {
        fed_samples += chunk.len();
        let audio_t = fed_samples as f64 / audio::RATE as f64;
        if args.realtime {
            let target = Duration::from_secs_f64(audio_t);
            let elapsed = stream_start.elapsed();
            if target > elapsed {
                std::thread::sleep(target - elapsed);
            }
        }
        let t0 = Instant::now();
        let events = session.push(chunk);
        let dt = t0.elapsed().as_secs_f64();
        decode_secs += dt;
        let lag = if args.realtime {
            (stream_start.elapsed().as_secs_f64() - audio_t).max(0.0)
        } else {
            (decode_secs - audio_t).max(0.0)
        };
        if lag > max_lag_secs {
            max_lag_secs = lag;
        }
        handle_events(events, audio_t);
    }

    let t0 = Instant::now();
    let final_events = session.finish();
    decode_secs += t0.elapsed().as_secs_f64();
    handle_events(final_events, audio_secs);

    let final_text = itn::apply(join_words(&committed).trim(), args.itn);
    let rtf = if audio_secs > 0.0 { decode_secs / audio_secs } else { 0.0 };
    let speed = if decode_secs > 0.0 { audio_secs / decode_secs } else { 0.0 };
    println!();
    println!("Final text: {final_text}");
    println!(
        "Summary: audio={audio_secs:.2}s decode={decode_secs:.3}s rtf={rtf:.3} ({speed:.1}x realtime) first_partial={} first_commit={} max_lag={max_lag_secs:.3}s",
        first_partial.map_or_else(|| "none".into(), |t| format!("{t:.2}s")),
        first_commit.map_or_else(|| "none".into(), |t| format!("{t:.2}s")),
    );
}
