//! tinyasr-server: a local OpenAI-compatible transcription server powered by TinyASR.
//!
//! One process, one model kept in RAM, three endpoints:
//!
//!   GET  /health                    -> {"status":"ok","model":"tinyasr-ru-it-32m"}
//!   GET  /v1/models                 -> OpenAI model list
//!   POST /v1/audio/transcriptions   -> OpenAI Transcriptions (multipart/form-data)
//!   POST /audio/transcriptions      -> the same, for a base URL typed without /v1
//!
//! Any OpenAI Transcriptions client works. Hex (Custom API, protocol "OpenAI Transcriptions") posts a 16 kHz mono
//! 16-bit WAV as the `file` part and its Vocabulary as a comma-separated `prompt`. The prompt becomes native TinyASR
//! hotwords.

mod audio;
mod http;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tinyasr::{Models, Transcription, Word};

pub const DEFAULT_MODEL_ID: &str = "tinyasr-ru-it-32m";
/// The bundled engine keeps at most this many explicit phrases (`MAX_EXPLICIT_PHRASES`).
pub const MAX_HOTWORDS: usize = 2000;
/// A vocabulary entry longer than this is prose, not a term, and is skipped.
const MAX_HOTWORD_WORDS: usize = 8;
const MAX_HOTWORD_CHARS: usize = 96;
const LOG_ROTATE_BYTES: u64 = 10 * 1024 * 1024;
/// Transcriptions in the server at once: one being recognized and two waiting, the same queue Hex keeps for remote
/// dictation (two waiting jobs plus one active). More are refused with 503 instead of piling their uploads up in
/// memory.
pub const MAX_TRANSCRIPTIONS: usize = 3;
/// Connections handled at once, of any kind.
const MAX_CONNECTIONS: usize = 32;

pub struct Config {
    pub bind: String,
    pub port: u16,
    pub model: PathBuf,
    pub vad: PathBuf,
    pub threads: usize,
    pub lang: String,
    pub beam: usize,
    pub hotword_score: f32,
    pub model_id: String,
    pub log: PathBuf,
    pub ffmpeg: PathBuf,
    pub max_body: usize,
    pub final_ellipsis: Ellipsis,
}

/// What to do with a "..." the engine puts on the very last word.
///
/// At the end of the audio the engine asks the model's end-of-turn head whether the speaker had finished; if the head
/// says no, it takes the full stop off and writes "..." (`session.rs`, `close`). A push-to-talk clip always ends right
/// after the last word, so in dictation this is a guess about the recording, not something the speaker said.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Ellipsis {
    /// The engine's text as it is.
    Keep,
    /// "..." at the very end becomes the full stop it replaced.
    Period,
    /// "..." at the very end is removed, with no mark instead.
    Strip,
}

/// Applies [`Ellipsis`] to the end of a text; true if it changed.
pub fn close_ellipsis(text: &mut String, mode: Ellipsis) -> bool {
    if mode == Ellipsis::Keep || !text.ends_with("...") {
        return false;
    }
    let base = text.trim_end_matches('.').trim_end().len();
    if base == 0 {
        return false;
    }
    text.truncate(base);
    if mode == Ellipsis::Period {
        text.push('.');
    }
    true
}

const USAGE: &str = "tinyasr-server: local OpenAI-compatible transcription server (TinyASR)

Options (each also reads the environment variable in brackets):
  --bind <addr>           listen address            [TINYASR_BIND]     default 127.0.0.1
  --port <port>           listen port               [TINYASR_PORT]     default 8765
  --model <file>          .tzf or .tzf.gz           [TINYASR_MODEL]    default models/en-ru-uk.tzf.gz
  --vad <file>            silero_vad.onnx           [TINYASR_VAD]      default models/silero_vad.onnx
  --threads <n>           inference threads         [TINYASR_THREADS]  default 4
  --lang <code>           language when the request has none or \"auto\"  [TINYASR_LANG]  default ru
  --beam <n>              beam width                [TINYASR_BEAM]     default 4
  --hotword-score <f>     boost for prompt terms    [TINYASR_HOTWORD_SCORE]  default 1.3
  --model-id <name>       name in /v1/models        [TINYASR_MODEL_ID] default tinyasr-ru-it-32m
  --log <file>            request log               [TINYASR_LOG]      default logs/server.log
  --ffmpeg <file>         converter for non-WAV     [TINYASR_FFMPEG]   default: ffmpeg found on PATH
  --max-body-mb <n>       largest upload            [TINYASR_MAX_BODY_MB]  default 100
  --final-ellipsis <m>    keep | period | strip: a \"...\" the engine puts at the very end of a clip that stops
                          right after the last word      [TINYASR_FINAL_ELLIPSIS]  default keep
  -h, --help              this text
";

fn parse_config() -> Result<Config, String> {
    let mut given: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "-h" || a == "--help" {
            print!("{USAGE}");
            std::process::exit(0);
        }
        let Some(rest) = a.strip_prefix("--") else { return Err(format!("unexpected argument: {a}")) };
        let (key, value) = match rest.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => (rest.to_string(), args.next().ok_or_else(|| format!("--{rest} needs a value"))?),
        };
        given.insert(key, value);
    }
    let mut take = |flag: &str, env: &str, default: &str| -> String {
        given.remove(flag).or_else(|| std::env::var(env).ok().filter(|v| !v.trim().is_empty())).unwrap_or_else(|| default.to_string())
    };
    fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
        v.trim().parse().map_err(|_| format!("--{name}: not a number: {v}"))
    }
    let cfg = Config {
        bind: take("bind", "TINYASR_BIND", "127.0.0.1"),
        port: num("port", take("port", "TINYASR_PORT", "8765"))?,
        model: take("model", "TINYASR_MODEL", "models/en-ru-uk.tzf.gz").into(),
        vad: take("vad", "TINYASR_VAD", "models/silero_vad.onnx").into(),
        threads: num::<usize>("threads", take("threads", "TINYASR_THREADS", "4"))?.clamp(1, 64),
        lang: take("lang", "TINYASR_LANG", "ru").trim().to_ascii_lowercase(),
        beam: num::<usize>("beam", take("beam", "TINYASR_BEAM", "4"))?.clamp(1, 16),
        hotword_score: num("hotword-score", take("hotword-score", "TINYASR_HOTWORD_SCORE", "1.3"))?,
        model_id: take("model-id", "TINYASR_MODEL_ID", DEFAULT_MODEL_ID),
        log: take("log", "TINYASR_LOG", "logs/server.log").into(),
        ffmpeg: take("ffmpeg", "TINYASR_FFMPEG", &default_ffmpeg()).into(),
        max_body: num::<usize>("max-body-mb", take("max-body-mb", "TINYASR_MAX_BODY_MB", "100"))?.clamp(1, 2048) * 1024 * 1024,
        final_ellipsis: match take("final-ellipsis", "TINYASR_FINAL_ELLIPSIS", "keep").trim().to_ascii_lowercase().as_str() {
            "keep" => Ellipsis::Keep,
            "period" | "dot" => Ellipsis::Period,
            "strip" | "none" => Ellipsis::Strip,
            other => return Err(format!("--final-ellipsis: keep, period or strip, not {other}")),
        },
    };
    if let Some(unknown) = given.keys().next() {
        return Err(format!("unknown option: --{unknown}"));
    }
    if !(cfg.hotword_score.is_finite() && cfg.hotword_score > 0.0) {
        return Err("--hotword-score must be a positive number".into());
    }
    Ok(cfg)
}

/// ffmpeg for uploads that are not WAV: the first `ffmpeg` on PATH, then the usual install locations (a LaunchAgent
/// starts with a minimal PATH). When there is none the bare name is kept and non-WAV uploads are refused with a
/// clear message.
fn default_ffmpeg() -> String {
    let on_path = std::env::var_os("PATH").into_iter().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).map(|d| d.join("ffmpeg"));
    let usual = ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"].into_iter().map(PathBuf::from);
    on_path.chain(usual).find(|p| p.is_file()).map_or_else(|| "ffmpeg".to_string(), |p| p.to_string_lossy().into_owned())
}

/// The request log: one short line per request, never any recognized text, prompt or audio.
pub struct Logger {
    path: PathBuf,
    file: Option<std::fs::File>,
}

impl Logger {
    fn open(path: PathBuf) -> Logger {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut l = Logger { path, file: None };
        l.reopen();
        l
    }

    fn reopen(&mut self) {
        self.file = std::fs::OpenOptions::new().create(true).append(true).open(&self.path).ok();
    }

    pub fn line(&mut self, text: &str) {
        // keep one previous file once this one is large
        if self.file.as_ref().and_then(|f| f.metadata().ok()).is_some_and(|m| m.len() > LOG_ROTATE_BYTES) {
            self.file = None;
            let mut old = self.path.clone().into_os_string();
            old.push(".1");
            let _ = std::fs::rename(&self.path, old);
            self.reopen();
        }
        let line = format!("{} {text}\n", utc_now());
        match self.file.as_mut() {
            Some(f) => {
                let _ = f.write_all(line.as_bytes());
            }
            None => eprint!("{line}"),
        }
    }
}

/// `2027-01-15T09:14:05Z`, without a date library.
fn utc_now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

pub struct App {
    pub cfg: Config,
    pub models: Mutex<Models>,
    pub langs: Vec<String>,
    pub log: Mutex<Logger>,
    pub started_unix: u64,
    pub seq: AtomicU64,
    /// Transcription requests inside the server (recognizing or waiting for the model).
    pub transcribing: std::sync::atomic::AtomicUsize,
}

impl App {
    pub fn log(&self, text: &str) {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).line(text);
    }

    pub fn next_id(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }
}

/// Reads a `.tzf` or `.tzf.gz` (told apart by the gzip magic, not the name) into memory.
fn read_model(path: &std::path::Path) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("model {}: {e}", path.display()))?;
    if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::with_capacity(raw.len() + raw.len() / 4);
        std::io::Read::read_to_end(&mut flate2::read::MultiGzDecoder::new(&raw[..]), &mut out)
            .map_err(|e| format!("model {}: bad gzip: {e}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

/// The language of one request: the default (ru) when none is asked for, the asked one when the model has it.
pub fn pick_lang(asked: Option<&str>, langs: &[String], default: &str) -> String {
    let a = asked.unwrap_or("").trim().to_lowercase();
    let a = match a.as_str() {
        "" | "auto" | "automatic" | "detect" | "und" | "none" | "null" => return default.to_string(),
        "russian" | "русский" | "rus" => "ru",
        "english" | "английский" | "eng" => "en",
        "ukrainian" | "украинский" | "українська" | "ukr" | "ua" => "uk",
        other => other,
    };
    let base = a.split(['-', '_']).next().unwrap_or("");
    langs.iter().find(|l| l.eq_ignore_ascii_case(a)).or_else(|| langs.iter().find(|l| l.eq_ignore_ascii_case(base))).cloned().unwrap_or_else(|| default.to_string())
}

/// Vocabulary terms out of an OpenAI `prompt`.
///
/// Hex joins its canonical Vocabulary with ", "; one term per line and `;` are accepted too. Terms are trimmed,
/// unquoted, deduplicated without regard to case, and cut at [`MAX_HOTWORDS`]. Entries that look like prose (long
/// sentences) are not terms and are dropped.
pub fn parse_hotwords(prompt: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for raw in prompt.split(['\n', '\r', ',', ';', '\u{3001}', '\u{ff0c}']) {
        let term = raw.trim().trim_matches(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '`' | '«' | '»' | '“' | '”' | '„'));
        let term = term.trim_end_matches(['.', ':']).trim();
        if term.is_empty() || term.chars().count() > MAX_HOTWORD_CHARS || term.split_whitespace().count() > MAX_HOTWORD_WORDS {
            continue;
        }
        if !term.chars().any(char::is_alphanumeric) {
            continue;
        }
        let term = term.split_whitespace().collect::<Vec<_>>().join(" ");
        if seen.insert(term.to_lowercase()) {
            out.push(term);
            if out.len() == MAX_HOTWORDS {
                break;
            }
        }
    }
    out
}

pub struct Recognized {
    pub text: String,
    pub words: Vec<Word>,
    pub lang: String,
    /// The engine's closing "..." was replaced ([`Ellipsis`]).
    pub ellipsis_closed: bool,
}

/// One whole-clip recognition on the hot model. The caller holds the lock on `models`: requests are recognized one at
/// a time (the model's thread pool is shared).
pub fn transcribe(app: &App, models: &Models, lang: &str, pcm: &[f32], hotwords: &[String]) -> Result<Recognized, String> {
    let mut t = Transcription::new(models, lang, app.cfg.beam)?;
    if !hotwords.is_empty() {
        let phrases: Vec<&str> = hotwords.iter().map(String::as_str).collect();
        t.set_context_phrases(&phrases, app.cfg.hotword_score);
    }
    let lang = t.lang().to_string();
    let mut text = String::new();
    let mut words = Vec::new();
    // Fed in 30 s pieces, taking the words out as they come: the engine then keeps only a sliding window of a long
    // recording instead of a second copy of all of it (a dictation clip is one piece either way).
    let mut chunks = pcm.chunks(30 * tinyasr::SAMPLE_RATE as usize).peekable();
    if chunks.peek().is_none() {
        t.finish();
    }
    while let Some(chunk) = chunks.next() {
        t.push(chunk);
        if chunks.peek().is_none() {
            t.finish();
        }
        for w in t.by_ref().flatten() {
            if !w.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&w.text);
            words.push(w);
        }
    }
    let mut text = text.trim().to_string();
    let ellipsis_closed = close_ellipsis(&mut text, app.cfg.final_ellipsis);
    if ellipsis_closed && let Some(last) = words.last_mut() {
        close_ellipsis(&mut last.text, app.cfg.final_ellipsis);
    }
    Ok(Recognized { text, words, lang, ellipsis_closed })
}

fn fail(logger: &mut Logger, e: String) -> ! {
    logger.line(&format!("fatal {e}"));
    eprintln!("tinyasr-server: {e}");
    std::process::exit(1);
}

fn main() {
    let cfg = match parse_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("tinyasr-server: {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let mut logger = Logger::open(cfg.log.clone());

    let t0 = Instant::now();
    let asr = read_model(&cfg.model).unwrap_or_else(|e| fail(&mut logger, e));
    let vad = std::fs::read(&cfg.vad).unwrap_or_else(|e| fail(&mut logger, format!("vad {}: {e}", cfg.vad.display())));
    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap_or_else(|e| fail(&mut logger, format!("load: {e}")));
    let model_bytes = asr.len();
    drop(asr); // the engine keeps its own packed copy
    drop(vad);
    models.set_threads(cfg.threads);
    let langs: Vec<String> = models.langs().iter().map(|l| l.to_string()).collect();
    if !langs.iter().any(|l| l.eq_ignore_ascii_case(&cfg.lang)) {
        fail(&mut logger, format!("--lang {}: the model has only {}", cfg.lang, langs.join(", ")));
    }

    let addr = format!("{}:{}", cfg.bind, cfg.port);
    let server = tiny_http::Server::http(&addr).unwrap_or_else(|e| fail(&mut logger, format!("cannot listen on {addr}: {e}")));
    logger.line(&format!(
        "start listen=http://{addr} model={} model_mib={:.2} langs={} default_lang={} threads={} beam={} hotword_score={} final_ellipsis={:?} load_ms={} pid={}",
        cfg.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        model_bytes as f64 / 1048576.0,
        langs.join(","),
        cfg.lang,
        cfg.threads,
        cfg.beam,
        cfg.hotword_score,
        cfg.final_ellipsis,
        t0.elapsed().as_millis(),
        std::process::id(),
    ));

    let app = std::sync::Arc::new(App {
        cfg,
        models: Mutex::new(models),
        langs,
        log: Mutex::new(logger),
        started_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        seq: AtomicU64::new(1),
        transcribing: std::sync::atomic::AtomicUsize::new(0),
    });
    // One thread per request: /health and /v1/models answer at once while a recording is being recognized.
    let connections = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    loop {
        let request = match server.recv() {
            Ok(r) => r,
            Err(e) => {
                app.log(&format!("accept_error {}", e.kind()));
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            }
        };
        if connections.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
            connections.fetch_sub(1, Ordering::AcqRel);
            http::busy(&app, request);
            continue;
        }
        let (app, connections) = (app.clone(), connections.clone());
        let spawned = std::thread::Builder::new().name("request".into()).spawn(move || {
            // counted down also if the handler unwinds
            struct Done(std::sync::Arc<std::sync::atomic::AtomicUsize>);
            impl Drop for Done {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _done = Done(connections);
            http::serve(&app, request);
        });
        if spawned.is_err() {
            // the request went with the closure; the client sees a closed connection
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotwords_from_hex_prompt() {
        // exactly what Hex sends: canonical terms joined with ", "
        assert_eq!(parse_hotwords("Kubernetes, ClickHouse, PyTorch"), ["Kubernetes", "ClickHouse", "PyTorch"]);
        assert_eq!(parse_hotwords("VS Code, GitHub Actions"), ["VS Code", "GitHub Actions"]);
        // one per line, quotes, duplicates in another case, blanks
        assert_eq!(parse_hotwords("vLLM\n\n \"SGLang\" \r\nvllm;  Qwen   Coder ,,"), ["vLLM", "SGLang", "Qwen Coder"]);
        assert!(parse_hotwords("").is_empty());
        assert!(parse_hotwords(" , ;\n").is_empty());
        // prose is not vocabulary
        assert!(parse_hotwords("This is a long sentence about how the speaker talks in the recording today").is_empty());
    }

    #[test]
    fn hotwords_are_capped() {
        let many = (0..5000).map(|i| format!("term{i}")).collect::<Vec<_>>().join(", ");
        let got = parse_hotwords(&many);
        assert_eq!(got.len(), MAX_HOTWORDS);
        assert_eq!(got[1999], "term1999");
    }

    #[test]
    fn language_defaults_to_ru() {
        let langs = ["en".to_string(), "ru".to_string(), "uk".to_string()];
        for none in [None, Some(""), Some(" "), Some("auto"), Some("AUTO"), Some("de"), Some("xx-YY")] {
            assert_eq!(pick_lang(none, &langs, "ru"), "ru", "{none:?}");
        }
        assert_eq!(pick_lang(Some("en"), &langs, "ru"), "en");
        assert_eq!(pick_lang(Some("en-US"), &langs, "ru"), "en");
        assert_eq!(pick_lang(Some("UK"), &langs, "ru"), "uk");
        assert_eq!(pick_lang(Some("english"), &langs, "ru"), "en");
        assert_eq!(pick_lang(Some("ru_RU"), &langs, "ru"), "ru");
    }

    #[test]
    fn closing_ellipsis() {
        let run = |t: &str, m| {
            let mut s = t.to_string();
            let changed = close_ellipsis(&mut s, m);
            (s, changed)
        };
        assert_eq!(run("меняли сегодня...", Ellipsis::Keep), ("меняли сегодня...".into(), false));
        assert_eq!(run("меняли сегодня...", Ellipsis::Period), ("меняли сегодня.".into(), true));
        assert_eq!(run("меняли сегодня...", Ellipsis::Strip), ("меняли сегодня".into(), true));
        // only the engine's closing mark: other endings and inner marks stay
        assert_eq!(run("Так... и что?", Ellipsis::Period), ("Так... и что?".into(), false));
        assert_eq!(run("Готово.", Ellipsis::Period), ("Готово.".into(), false));
        assert_eq!(run("...", Ellipsis::Period), ("...".into(), false));
    }

    #[test]
    fn timestamp_shape() {
        let t = utc_now();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z') && t.as_bytes()[10] == b'T');
    }
}
