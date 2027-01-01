//! tinyasr-server: a local OpenAI-compatible transcription server powered by TinyASR.
//!
//! One process, one model kept in RAM, four endpoints:
//!
//!   GET  /health                    -> {"status":"ok","model":"tinyasr-ru-it-32m"}
//!   GET  /v1/models                 -> OpenAI model list
//!   POST /v1/audio/transcriptions   -> OpenAI Transcriptions (multipart/form-data)
//!   POST /audio/transcriptions      -> the same, for a base URL typed without /v1
//!   POST /v1/audio/stream           -> HTTP PCM streaming -> application/x-ndjson events
//!   GET  /v1/audio/stream           -> RFC 6455 WebSocket full-duplex PCM streaming

pub mod audio;
pub mod http;
pub mod itn;
pub mod ws;

pub use http::request_lang;

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tinyasr::{Models, SharedContextGraph, Transcription, Word};

pub use itn::ItnMode;

pub const DEFAULT_MODEL_ID: &str = "tinyasr-ru-it-32m";
/// Default cap on hotword phrases per request (`--max-hotwords`).
pub const DEFAULT_MAX_HOTWORDS: usize = 2000;
/// Backward-compatible alias for [`DEFAULT_MAX_HOTWORDS`].
pub const MAX_HOTWORDS: usize = DEFAULT_MAX_HOTWORDS;
/// Hard safety upper bound for `--max-hotwords`, matching the bundled engine's `MAX_EXPLICIT_PHRASES`.
pub const MAX_HOTWORDS_LIMIT: usize = tinyasr::MAX_EXPLICIT_PHRASES;
/// A vocabulary entry longer than this is prose, not a term, and is skipped.
const MAX_HOTWORD_WORDS: usize = 8;
const MAX_HOTWORD_CHARS: usize = 96;
/// Number of compiled hotword context graphs kept in RAM. Canonical vocabulary is stable from request to request.
const CONTEXT_CACHE_CAPACITY: usize = 8;
/// Hard byte budget for cached graphs. An individual graph larger than this is still used for its request but not
/// retained; cache pressure is measured from the graph's tables, not from the number of terms.
const CONTEXT_CACHE_BYTE_LIMIT: usize = 64 * 1024 * 1024;
const LOG_ROTATE_BYTES: u64 = 10 * 1024 * 1024;
/// Transcriptions in the server at once: one being recognized and two waiting, the same queue Hex keeps for remote
/// dictation (two waiting jobs plus one active). More are refused with 503 instead of piling their uploads up in
/// memory.
pub const MAX_TRANSCRIPTIONS: usize = 3;

pub struct Config {
    pub bind: String,
    pub port: u16,
    pub model: PathBuf,
    pub vad: PathBuf,
    pub tinypar: Option<PathBuf>,
    pub lid: Option<PathBuf>,
    pub threads: usize,
    pub lang: String,
    pub beam: usize,
    pub hotword_score: f32,
    pub max_hotwords: usize,
    pub itn: ItnMode,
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
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

pub const USAGE: &str = "tinyasr-server: local OpenAI-compatible transcription server (TinyASR)

Options (each also reads the environment variable in brackets):
  --bind <addr>           listen address            [TINYASR_BIND]          default 127.0.0.1
  --port <port>           listen port               [TINYASR_PORT]          default 8765
  --model <file>          .tzf or .tzf.gz           [TINYASR_MODEL]         default models/en-ru-uk.tzf.gz
  --vad <file>            silero_vad.onnx           [TINYASR_VAD]           default models/silero_vad.onnx
  --tinypar <file>        optional .tpar or .tpar.gz [TINYASR_TINYPAR]
  --lid <file>            optional .bin or .bin.gz   [TINYASR_LID]
  --threads <n>           inference threads         [TINYASR_THREADS]       default 4
  --lang <code>           default language or auto (requires --lid)  [TINYASR_LANG]  default ru
  --beam <n>              beam width                [TINYASR_BEAM]          default 4
  --hotword-score <f>     boost for prompt terms    [TINYASR_HOTWORD_SCORE] default 1.3
  --max-hotwords <n>      max hotwords per request (0 disables, max 10000)  [TINYASR_MAX_HOTWORDS]  default 2000
  --itn <mode>            off | ru: optional Russian number normalization   [TINYASR_ITN]           default off
  --model-id <name>       name in /v1/models        [TINYASR_MODEL_ID]      default tinyasr-ru-it-32m
  --log <file>            request log               [TINYASR_LOG]           default logs/server.log
  --ffmpeg <file>         converter for non-WAV     [TINYASR_FFMPEG]        default: ffmpeg found on PATH
  --max-body-mb <n>       largest upload            [TINYASR_MAX_BODY_MB]   default 100
  --final-ellipsis <m>    keep | period | strip: a \"...\" the engine puts at the very end of a clip that stops
                          right after the last word      [TINYASR_FINAL_ELLIPSIS]  default keep
  -h, --help              this text
";

pub fn parse_config() -> Result<Config, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{USAGE}");
        std::process::exit(0);
    }
    parse_config_from(&args, |k| std::env::var(k).ok())
}

pub fn parse_config_from(args: &[String], env_lookup: impl Fn(&str) -> Option<String>) -> Result<Config, String> {
    let mut given: HashMap<String, String> = HashMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let Some(rest) = a.strip_prefix("--") else {
            return Err(format!("unexpected argument: {a}"));
        };
        let (key, value) = match rest.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => (rest.to_string(), it.next().ok_or_else(|| format!("--{rest} needs a value"))?.clone()),
        };
        if matches!(key.as_str(), "tinypar" | "lid") && value.trim().is_empty() {
            return Err(format!("--{key} needs a file path"));
        }
        given.insert(key, value);
    }
    let mut take = |flag: &str, env: &str, default: &str| -> String {
        given
            .remove(flag)
            .or_else(|| env_lookup(env).filter(|v| !v.trim().is_empty()))
            .unwrap_or_else(|| default.to_string())
    };
    fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
        v.trim().parse().map_err(|_| format!("--{name}: not a number: {v}"))
    }
    let max_hotwords_raw = take("max-hotwords", "TINYASR_MAX_HOTWORDS", &DEFAULT_MAX_HOTWORDS.to_string());
    let max_hotwords: usize = num("max-hotwords", max_hotwords_raw)?;
    if max_hotwords > MAX_HOTWORDS_LIMIT {
        return Err(format!("--max-hotwords: must be 0..={MAX_HOTWORDS_LIMIT}, got {max_hotwords}"));
    }
    let itn = ItnMode::parse(&take("itn", "TINYASR_ITN", "off")).map_err(|e| format!("--{e}"))?;
    let optional_path = |s: String| (!s.is_empty()).then(|| PathBuf::from(s));
    let cfg = Config {
        tinypar: optional_path(take("tinypar", "TINYASR_TINYPAR", "")),
        lid: optional_path(take("lid", "TINYASR_LID", "")),
        bind: take("bind", "TINYASR_BIND", "127.0.0.1"),
        port: num("port", take("port", "TINYASR_PORT", "8765"))?,
        model: take("model", "TINYASR_MODEL", "models/en-ru-uk.tzf.gz").into(),
        vad: take("vad", "TINYASR_VAD", "models/silero_vad.onnx").into(),
        threads: num::<usize>("threads", take("threads", "TINYASR_THREADS", "4"))?.clamp(1, 64),
        lang: take("lang", "TINYASR_LANG", "ru").trim().to_ascii_lowercase(),
        beam: num::<usize>("beam", take("beam", "TINYASR_BEAM", "4"))?.clamp(1, 16),
        hotword_score: num("hotword-score", take("hotword-score", "TINYASR_HOTWORD_SCORE", "1.3"))?,
        max_hotwords,
        itn,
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
    if cfg.lang == "auto" && cfg.lid.is_none() {
        return Err("--lang auto requires --lid".into());
    }
    Ok(cfg)
}

/// ffmpeg for uploads that are not WAV: the first `ffmpeg` on PATH, then the usual install locations (a LaunchAgent
/// starts with a minimal PATH). When there is none the bare name is kept and non-WAV uploads are refused with a
/// clear message.
pub fn default_ffmpeg() -> String {
    let on_path = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .map(|d| d.join("ffmpeg"));
    let usual = ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"].into_iter().map(PathBuf::from);
    on_path
        .chain(usual)
        .find(|p| p.is_file())
        .map_or_else(|| "ffmpeg".to_string(), |p| p.to_string_lossy().into_owned())
}

/// The request log: one short line per request, never any recognized text, prompt or audio.
pub struct Logger {
    path: PathBuf,
    file: Option<std::fs::File>,
}

impl Logger {
    pub fn open(path: PathBuf) -> Logger {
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
pub fn utc_now() -> String {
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
    pub lid: Option<tinyasr::lid::Model>,
    /// Compiled hotword graphs keyed by language, score and normalized phrase list.
    pub context_cache: Mutex<ContextCache>,
    pub langs: Vec<String>,
    pub log: Mutex<Logger>,
    pub started_unix: u64,
    pub seq: AtomicU64,
    /// Transcription requests inside the server (recognizing or waiting for the model).
    pub transcribing: AtomicUsize,
}

impl App {
    pub fn log(&self, text: &str) {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).line(text);
    }

    pub fn next_id(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }
}

/// Reads a raw or gzip-compressed model (told apart by the gzip magic, not the name) into memory.
pub fn read_model(path: &Path) -> Result<Vec<u8>, String> {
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

pub fn set_tinypar_path(models: &mut Models, path: &Path) -> Result<(), String> {
    let bytes = read_model(path).map_err(|e| format!("--tinypar: {e}"))?;
    models.set_tinypar_bytes(&bytes).map_err(|e| format!("--tinypar {}: {e}", path.display()))
}

pub fn load_lid(path: &Path, vad: &[u8], threads: usize) -> Result<tinyasr::lid::Model, String> {
    let bytes = read_model(path).map_err(|e| format!("--lid: {e}"))?;
    let mut lid = tinyasr::lid::Model::from_bytes(&bytes).map_err(|e| format!("--lid {}: {e}", path.display()))?;
    lid.set_vad(vad).map_err(|e| format!("--lid: VAD: {e}"))?;
    lid.set_threads(threads);
    Ok(lid)
}

fn confident_language(candidate: Option<(String, f32)>) -> Option<String> {
    candidate.filter(|(code, p)| *p >= 0.6 && !matches!(code.as_str(), "other" | "nospeech")).map(|(code, _)| code)
}

/// Returns the model's exact code and whether a detector decision was available.
pub fn resolve_lang(lang: &str, default: &str, models: &Models, lid: Option<&tinyasr::lid::Model>, pcm: &[f32]) -> (String, bool) {
    if lang != "auto" {
        return (lang.to_string(), false);
    }
    let codes = models.langs();
    if let Some(code) = confident_language(lid.and_then(|m| m.detect(pcm, &codes))) {
        let base = code.split(['-', '_']).next().unwrap_or("");
        if let Some(c) = codes.iter().find(|&&c| c == code).or_else(|| codes.iter().find(|&&c| c == base)) {
            return (c.to_string(), true);
        }
    }
    let fallback = codes.iter().find(|c| c.eq_ignore_ascii_case(default))
        .or_else(|| codes.iter().find(|c| c.eq_ignore_ascii_case("ru")))
        .or_else(|| codes.first());
    (fallback.copied().unwrap_or("ru").to_string(), false)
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
    let canonical = a.replace('_', "-");
    let base = canonical.split('-').next().unwrap_or("");
    langs
        .iter()
        .find(|l| l.replace('_', "-").eq_ignore_ascii_case(&canonical))
        .or_else(|| langs.iter().find(|l| l.eq_ignore_ascii_case(base)))
        .or_else(|| langs.iter().find(|l| l.split(['-', '_']).next().is_some_and(|c| c.eq_ignore_ascii_case(&canonical))))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

/// Vocabulary terms out of an OpenAI `prompt`.
///
/// Hex joins its canonical Vocabulary with ", "; one term per line and `;` are accepted too. Terms are trimmed,
/// unquoted, deduplicated without regard to case, and cut at `max_hotwords` (`0` disables hotwords). Entries that
/// look like prose (long sentences) are not terms and are dropped.
pub fn parse_hotwords(prompt: &str, max_hotwords: usize) -> Vec<String> {
    if max_hotwords == 0 {
        return Vec::new();
    }
    let cap = max_hotwords.min(MAX_HOTWORDS_LIMIT);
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
            if out.len() == cap {
                break;
            }
        }
    }
    out
}

/// Joins recognized words respecting each word's `join` flag (no leading space when `join` is true).
pub fn join_words(words: &[Word]) -> String {
    let mut text = String::new();
    for w in words {
        if !w.join && !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
    text
}

pub struct Recognized {
    pub text: String,
    pub words: Vec<Word>,
    pub lang: String,
    /// The engine's closing "..." was replaced ([`Ellipsis`]).
    pub ellipsis_closed: bool,
}

/// Small bounded cache of immutable hotword context graphs. The graph is built outside the model's decoder and can
/// be shared by all subsequent transcriptions with the same language, score and normalized phrase list. Both the
/// number of entries and their approximate heap bytes are bounded, because an individual 10,000-term graph is much
/// larger than a typical 222-term vocabulary graph.
pub struct ContextCache {
    entries: HashMap<String, (SharedContextGraph, usize)>,
    order: VecDeque<String>,
    bytes: usize,
    entry_limit: usize,
    byte_limit: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    oversized: u64,
}

impl Default for ContextCache {
    fn default() -> Self {
        Self::new(CONTEXT_CACHE_CAPACITY, CONTEXT_CACHE_BYTE_LIMIT)
    }
}

impl ContextCache {
    fn new(entry_limit: usize, byte_limit: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            entry_limit,
            byte_limit,
            hits: 0,
            misses: 0,
            evictions: 0,
            oversized: 0,
        }
    }

    fn lookup(&mut self, key: &str) -> Option<SharedContextGraph> {
        let (graph, _) = self.entries.get(key)?;
        let graph = graph.clone();
        self.hits += 1;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.to_owned());
        Some(graph)
    }

    fn store(&mut self, key: String, graph: SharedContextGraph) -> SharedContextGraph {
        let size = graph.approx_bytes();
        if self.entry_limit == 0 || size > self.byte_limit {
            self.oversized += 1;
            return graph;
        }
        while self.entries.len() >= self.entry_limit || self.bytes.saturating_add(size) > self.byte_limit {
            let Some(old) = self.order.pop_front() else { break };
            if let Some((_, old_size)) = self.entries.remove(&old) {
                self.bytes = self.bytes.saturating_sub(old_size);
                self.evictions += 1;
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (graph.clone(), size));
        self.bytes = self.bytes.saturating_add(size);
        graph
    }

    /// (hits, misses, stored graphs, estimated bytes).
    pub fn stats(&self) -> (u64, u64, usize, usize) {
        (self.hits, self.misses, self.entries.len(), self.bytes)
    }

    /// Why entries were dropped or bypassed: (entry evictions, oversize graphs not stored).
    pub fn pressure(&self) -> (u64, u64) {
        (self.evictions, self.oversized)
    }
}

/// Return a shared graph for this request, building it at most once for a stable prompt. Terms are already parsed
/// and capped by [`parse_hotwords`]; newline cannot occur inside a term, so it separates the list unambiguously.
fn context_cache_key(lang: &str, score: f32, hotwords: &[String]) -> String {
    format!("{lang}\x1f{}\x1f{}", score.to_bits(), hotwords.join("\n"))
}

pub fn context_graph_for(app: &App, models: &Models, lang: &str, hotwords: &[String]) -> Result<Option<SharedContextGraph>, String> {
    if hotwords.is_empty() {
        return Ok(None);
    }
    let key = context_cache_key(lang, app.cfg.hotword_score, hotwords);
    {
        let mut cache = app.context_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(graph) = cache.lookup(&key) {
            return Ok(Some(graph));
        }
        cache.misses += 1;
    }
    let phrases: Vec<&str> = hotwords.iter().map(String::as_str).collect();
    let Some(graph) = models.build_context_graph(lang, &phrases, app.cfg.hotword_score)? else {
        return Ok(None);
    };
    let mut cache = app.context_cache.lock().unwrap_or_else(|e| e.into_inner());
    Ok(Some(cache.store(key, graph)))
}

/// One whole-clip recognition on the hot model. The caller holds the lock on `models`: requests are recognized one at
/// a time (the model's thread pool is shared).
pub fn transcribe(app: &App, models: &Models, lang: &str, pcm: &[f32], hotwords: &[String], itn_mode: ItnMode) -> Result<Recognized, String> {
    let mut t = Transcription::new(models, lang, app.cfg.beam)?;
    let lang = t.lang().to_string();
    if !hotwords.is_empty() {
        t.set_context_graph(context_graph_for(app, models, &lang, hotwords)?);
    }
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
        words.extend(t.by_ref().flatten());
    }
    let mut text = join_words(&words).trim().to_string();
    let ellipsis_closed = close_ellipsis(&mut text, app.cfg.final_ellipsis);
    if ellipsis_closed && let Some(last) = words.last_mut() {
        close_ellipsis(&mut last.text, app.cfg.final_ellipsis);
    }
    let text = itn::apply(&text, itn_mode);
    Ok(Recognized { text, words, lang, ellipsis_closed })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotwords_from_hex_prompt() {
        // exactly what Hex sends: canonical terms joined with ", "
        assert_eq!(parse_hotwords("Kubernetes, ClickHouse, PyTorch", DEFAULT_MAX_HOTWORDS), ["Kubernetes", "ClickHouse", "PyTorch"]);
        assert_eq!(parse_hotwords("VS Code, GitHub Actions", DEFAULT_MAX_HOTWORDS), ["VS Code", "GitHub Actions"]);
        // one per line, quotes, duplicates in another case, blanks
        assert_eq!(parse_hotwords("vLLM\n\n \"SGLang\" \r\nvllm;  Qwen   Coder ,,", DEFAULT_MAX_HOTWORDS), ["vLLM", "SGLang", "Qwen Coder"]);
        assert!(parse_hotwords("", DEFAULT_MAX_HOTWORDS).is_empty());
        assert!(parse_hotwords(" , ;\n", DEFAULT_MAX_HOTWORDS).is_empty());
        // prose is not vocabulary
        assert!(parse_hotwords("This is a long sentence about how the speaker talks in the recording today", DEFAULT_MAX_HOTWORDS).is_empty());
    }

    #[test]
    fn hotwords_configurable_cap() {
        let many = (0..5000).map(|i| format!("term{i}")).collect::<Vec<_>>().join(", ");

        // Default cap: 2000
        let def = parse_hotwords(&many, DEFAULT_MAX_HOTWORDS);
        assert_eq!(def.len(), 2000);
        assert_eq!(def[1999], "term1999");

        // Custom lower cap: 10
        let low = parse_hotwords(&many, 10);
        assert_eq!(low.len(), 10);
        assert_eq!(low[9], "term9");

        // Zero disables hotwords completely
        assert!(parse_hotwords(&many, 0).is_empty());

        // Raised cap: 2500
        let raised = parse_hotwords(&many, 2500);
        assert_eq!(raised.len(), 2500);
        assert_eq!(raised[2499], "term2499");
    }

    fn test_context_graph(phrases: &[&str]) -> SharedContextGraph {
        let pieces: Vec<String> = ["<blank>", "▁a", "b", "▁c", "d"].iter().map(|s| s.to_string()).collect();
        let allowed: Vec<u32> = (1..pieces.len() as u32).collect();
        std::sync::Arc::new(tinyasr::ContextGraph::from_phrases(&pieces, &allowed, phrases, 1.3).unwrap())
    }

    #[test]
    fn context_cache_is_byte_bounded_and_evicts() {
        use std::sync::Arc;
        let graph = test_context_graph(&["ab", "cd"]);
        let size = graph.approx_bytes();
        assert!(size > 0);
        let mut cache = ContextCache::new(8, size);
        let stored = cache.store("one".into(), graph.clone());
        assert!(Arc::ptr_eq(&stored, &graph));
        assert_eq!(cache.stats(), (0, 0, 1, size));
        assert!(cache.lookup("one").is_some());
        // A second graph of the same size exceeds the one-graph byte budget, so the first is evicted.
        cache.store("two".into(), test_context_graph(&["ab", "cd"]));
        assert!(cache.lookup("one").is_none());
        assert!(cache.lookup("two").is_some());
        assert_eq!(cache.pressure(), (1, 0));
        // A single graph larger than the whole budget is still used but not retained.
        let mut tiny = ContextCache::new(8, size - 1);
        let passed = tiny.store("big".into(), graph);
        assert_eq!(passed.approx_bytes(), size);
        assert_eq!(tiny.stats().2, 0);
        assert_eq!(tiny.pressure(), (0, 1));
    }

    #[test]
    fn context_cache_key_is_exact_and_complete() {
        let words = vec!["Alpha".to_string(), "Beta".to_string()];
        let key = context_cache_key("ru", 1.3, &words);
        assert_eq!(key, context_cache_key("ru", 1.3, &words.clone()));
        assert_ne!(key, context_cache_key("en", 1.3, &words));
        assert_ne!(key, context_cache_key("ru", 1.4, &words));
        assert_ne!(key, context_cache_key("ru", 1.3, &words[..1].to_vec()));
        assert_ne!(key, context_cache_key("ru", 1.3, &vec!["Alpha".to_string(), "Gamma".to_string()]));
    }

    #[test]
    fn config_max_hotwords_and_itn_parsing() {
        let no_env = |_: &str| None;

        // Defaults
        let cfg = parse_config_from(&[], no_env).unwrap();
        assert_eq!(cfg.max_hotwords, 2000);
        assert_eq!(cfg.itn, ItnMode::Off);

        // Env overrides
        let env = |k: &str| match k {
            "TINYASR_MAX_HOTWORDS" => Some("2500".into()),
            "TINYASR_ITN" => Some("ru".into()),
            _ => None,
        };
        let cfg = parse_config_from(&[], env).unwrap();
        assert_eq!(cfg.max_hotwords, 2500);
        assert_eq!(cfg.itn, ItnMode::Ru);

        // CLI overrides env
        let args = vec!["--max-hotwords".into(), "0".into(), "--itn=off".into()];
        let cfg = parse_config_from(&args, env).unwrap();
        assert_eq!(cfg.max_hotwords, 0);
        assert_eq!(cfg.itn, ItnMode::Off);

        // Upper bound accepted, above upper bound rejected, negative rejected
        assert_eq!(parse_config_from(&["--max-hotwords=10000".into()], no_env).unwrap().max_hotwords, 10_000);
        assert!(parse_config_from(&["--max-hotwords=10001".into()], no_env).is_err());
        assert!(parse_config_from(&["--max-hotwords=-1".into()], no_env).is_err());
        assert!(parse_config_from(&["--itn=bogus".into()], no_env).is_err());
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
    fn detection_requires_a_confident_language() {
        assert_eq!(confident_language(Some(("en".into(), 0.6))).as_deref(), Some("en"));
        for (lang, p) in [("uk", 0.59999), ("ru", f32::NAN), ("other", 0.93), ("nospeech", 0.99)] {
            assert!(confident_language(Some((lang.into(), p))).is_none());
        }
        assert!(confident_language(None).is_none());
    }

    #[test]
    fn optional_models_and_auto_language() {
        let env = |k: &str| match k {
            "TINYASR_TINYPAR" => Some("p.tpar".into()),
            "TINYASR_LID" => Some("lid.bin.gz".into()),
            _ => None,
        };
        let cfg = parse_config_from(&["--lang=auto".into(), "--tinypar=p.gz".into()], env).unwrap();
        assert_eq!(cfg.tinypar.as_deref(), Some(Path::new("p.gz")));
        assert_eq!(cfg.lid.as_deref(), Some(Path::new("lid.bin.gz")));
        assert_eq!(cfg.beam, 4);
        for arg in ["--lang=auto", "--tinypar=", "--lid="] {
            assert!(parse_config_from(&[arg.into()], |_| None).is_err());
        }
        let langs = ["en".to_owned(), "ru".to_owned(), "uk".to_owned()];
        assert_eq!(request_lang(None, &langs, "auto", true).unwrap(), "auto");
        assert_eq!(request_lang(Some("en-US"), &langs, "auto", true).unwrap(), "en");
        assert!(request_lang(Some("AUTO"), &langs, "ru", false).unwrap_err().contains("--lid"));
        assert!(request_lang(Some("de"), &langs, "ru", true).unwrap_err().contains("en, ru, uk"));
    }

    #[test]
    fn closing_only_changes_the_last_line() {
        let mut text = "тридцать два.\nЕщё.\n\nКонец...".to_string();
        assert!(close_ellipsis(&mut text, Ellipsis::Period));
        assert_eq!(itn::apply(&text, ItnMode::Ru), "32.\nЕщё.\n\nКонец.");
        assert_eq!(itn::apply("двадцать\nпять\n\nтри", ItnMode::Ru), "20\n5\n\n3");
    }

    #[test]
    fn timestamp_shape() {
        let t = utc_now();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z') && t.as_bytes()[10] == b'T');
    }
}
