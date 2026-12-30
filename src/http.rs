//! HTTP: routing, multipart/form-data, OpenAI-shaped answers and errors.

use std::io::Read;
use std::time::Instant;

use tiny_http::{Header, Method, Request, Response};

use crate::{App, audio, parse_hotwords, pick_lang, transcribe};

struct Reply {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
    /// What goes to the request log after the method, path and status (never any text or audio).
    note: String,
}

impl Reply {
    fn json(status: u16, body: String) -> Reply {
        Reply { status, content_type: "application/json", body: body.into_bytes(), note: String::new() }
    }

    /// An error in OpenAI's envelope; Hex shows `type: message` to the user.
    fn error(status: u16, message: &str) -> Reply {
        let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
        let mut r = Reply::json(status, format!("{{\"error\":{{\"message\":{},\"type\":\"{kind}\"}}}}", json_str(message)));
        // the message describes the request's shape, not its content
        r.note = format!("error={}", json_str(message));
        r
    }
}

pub fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn header<'a>(request: &'a Request, name: &'static str) -> Option<&'a str> {
    request.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str())
}

/// Too many connections at once: answered on the accept thread, without reading the body.
pub fn busy(app: &App, request: Request) {
    app.log("(any) 503 error=\"too many connections\"");
    respond(request, Reply::error(503, "the server is busy, try again"));
}

fn respond(request: Request, reply: Reply) {
    let mut response = Response::from_data(reply.body)
        .with_status_code(reply.status)
        .with_header(Header::from_bytes(&b"Content-Type"[..], reply.content_type.as_bytes()).unwrap())
        .with_header(Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap());
    if reply.status == 503 {
        response = response.with_header(Header::from_bytes(&b"Retry-After"[..], &b"1"[..]).unwrap());
    }
    let _ = request.respond(response);
}

pub fn serve(app: &App, mut request: Request) {
    let started = Instant::now();
    let method = request.method().clone();
    let path = request.url().split(['?', '#']).next().unwrap_or("").trim_end_matches('/').to_string();
    let path = if path.is_empty() { "/".to_string() } else { path };

    let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| route(app, &mut request, &method, &path)))
        .unwrap_or_else(|_| Reply::error(500, "internal error while handling the request"));

    // paths are logged only when they are ours: an arbitrary URL could carry anything
    let shown = if reply.status == 404 { "(other)" } else { path.as_str() };
    if !(reply.status == 200 && reply.note.is_empty()) {
        app.log(&format!("{method} {shown} {} {} total_ms={}", reply.status, reply.note, started.elapsed().as_millis()));
    }
    respond(request, reply);
}

fn route(app: &App, request: &mut Request, method: &Method, path: &str) -> Reply {
    // A web page must not be able to drive this server: browsers always send Origin on cross-site POSTs.
    if let Some(origin) = header(request, "Origin") {
        let local = ["http://127.0.0.1", "http://localhost", "http://[::1]"].iter().any(|p| origin == *p || origin.strip_prefix(p).is_some_and(|rest| rest.starts_with(':')));
        if !local {
            return Reply::error(403, "requests from web pages are not allowed");
        }
    }
    let id = &app.cfg.model_id;
    let model_json = || format!("{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"local\"}}", json_str(id), app.started_unix);
    match (method, path) {
        (Method::Get | Method::Head, "/health" | "/healthz" | "/v1/health") => Reply::json(200, format!("{{\"status\":\"ok\",\"model\":{}}}", json_str(id))),
        (Method::Get | Method::Head, "/v1/models" | "/models") => Reply::json(200, format!("{{\"object\":\"list\",\"data\":[{}]}}", model_json())),
        (Method::Get | Method::Head, p) if p.strip_prefix("/v1/models/").or_else(|| p.strip_prefix("/models/")) == Some(id.as_str()) => Reply::json(200, model_json()),
        (Method::Get | Method::Head, "/") => Reply::json(200, format!("{{\"service\":\"tinyasr-server\",\"model\":{},\"endpoints\":[\"/health\",\"/v1/models\",\"/v1/audio/transcriptions\"]}}", json_str(id))),
        (Method::Post, "/v1/audio/transcriptions" | "/audio/transcriptions") => transcriptions(app, request),
        (_, "/health" | "/healthz" | "/v1/health" | "/v1/models" | "/models" | "/" | "/v1/audio/transcriptions" | "/audio/transcriptions") => Reply::error(405, "method not allowed"),
        _ => Reply::error(404, "not found; this server has /health, /v1/models and POST /v1/audio/transcriptions"),
    }
}

/// One part of a multipart/form-data body.
pub struct Part<'a> {
    pub name: String,
    pub filename: Option<String>,
    pub data: &'a [u8],
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    let first = needle[0];
    let mut i = 0;
    while let Some(k) = haystack[i..=haystack.len() - needle.len()].iter().position(|&b| b == first) {
        let at = i + k;
        if &haystack[at..at + needle.len()] == needle {
            return Some(at);
        }
        i = at + 1;
        if i + needle.len() > haystack.len() {
            break;
        }
    }
    None
}

/// The boundary of a `multipart/form-data; boundary=...` content type.
pub fn boundary(content_type: &str) -> Option<String> {
    if !content_type.trim_start().to_ascii_lowercase().starts_with("multipart/form-data") {
        return None;
    }
    content_type.split(';').skip(1).find_map(|p| {
        let (k, v) = p.split_once('=')?;
        (k.trim().eq_ignore_ascii_case("boundary")).then(|| v.trim().trim_matches('"').to_string())
    }).filter(|b| !b.is_empty())
}

pub fn parts<'a>(body: &'a [u8], boundary: &str) -> Vec<Part<'a>> {
    let delim = format!("--{boundary}").into_bytes();
    let closing = [b"\r\n", &delim[..]].concat();
    let mut out = Vec::new();
    let Some(first) = find(body, &delim) else { return out };
    let mut rest = &body[first + delim.len()..];
    loop {
        if rest.starts_with(b"--") {
            break;
        }
        let Some(h) = find(rest, b"\r\n\r\n") else { break };
        let head = String::from_utf8_lossy(&rest[..h]);
        let data = &rest[h + 4..];
        let end = find(data, &closing).unwrap_or(data.len());
        let (mut name, mut filename) = (String::new(), None);
        for line in head.split("\r\n") {
            let Some((k, v)) = line.split_once(':') else { continue };
            if !k.trim().eq_ignore_ascii_case("content-disposition") {
                continue;
            }
            for param in v.split(';') {
                let Some((pk, pv)) = param.split_once('=') else { continue };
                let pv = pv.trim().trim_matches('"').to_string();
                match pk.trim().to_ascii_lowercase().as_str() {
                    "name" => name = pv,
                    "filename" | "filename*" => filename = Some(pv),
                    _ => {}
                }
            }
        }
        out.push(Part { name, filename, data: &data[..end] });
        if end == data.len() {
            break;
        }
        rest = &data[end + closing.len()..];
    }
    out
}

fn transcriptions(app: &App, request: &mut Request) -> Reply {
    use std::sync::atomic::Ordering;
    let total = Instant::now();
    // a place in the queue first: an upload is read only when there is one
    struct Slot<'a>(&'a std::sync::atomic::AtomicUsize);
    impl Drop for Slot<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    let ahead = app.transcribing.fetch_add(1, Ordering::AcqRel);
    let _slot = Slot(&app.transcribing);
    if ahead >= crate::MAX_TRANSCRIPTIONS {
        return Reply::error(503, "the server is busy with other recordings, try again");
    }
    if request.body_length().is_some_and(|n| n > app.cfg.max_body) {
        return Reply::error(413, "the recording is too large");
    }
    let content_type = header(request, "Content-Type").unwrap_or("").to_string();
    let mut body = Vec::with_capacity(request.body_length().unwrap_or(0).min(app.cfg.max_body));
    match request.as_reader().take(app.cfg.max_body as u64 + 1).read_to_end(&mut body) {
        Ok(_) if body.len() > app.cfg.max_body => return Reply::error(413, "the recording is too large"),
        Ok(_) => {}
        Err(_) => return Reply::error(400, "could not read the request body"),
    }

    let field = |ps: &[Part], name: &str| ps.iter().find(|p| p.name == name).map(|p| String::from_utf8_lossy(p.data).trim().to_string());
    let (audio_bytes, language, prompt, format): (&[u8], Option<String>, String, String) = match boundary(&content_type) {
        Some(b) => {
            let ps = parts(&body, &b);
            // OpenAI names the part `file`; take any uploaded file if a client names it differently
            let Some(file) = ps.iter().find(|p| p.name == "file").or_else(|| ps.iter().find(|p| p.filename.is_some())) else {
                return Reply::error(400, "multipart/form-data without a `file` part");
            };
            let data: &[u8] = file.data;
            (data, field(&ps, "language"), field(&ps, "prompt").unwrap_or_default(), field(&ps, "response_format").unwrap_or_default())
        }
        // a bare audio body is accepted as well (curl --data-binary @clip.wav)
        None if audio::is_wav(&body) || content_type.starts_with("audio/") || content_type.starts_with("application/octet-stream") => (&body[..], None, String::new(), String::new()),
        None => return Reply::error(400, "expected multipart/form-data with a `file` part"),
    };
    if audio_bytes.is_empty() {
        return Reply::error(400, "the `file` part is empty");
    }

    // the model first, then the audio: a request that waits holds only its upload, not the decoded samples too
    let waited = Instant::now();
    let models = app.models.lock().unwrap_or_else(|e| e.into_inner());
    let wait_ms = waited.elapsed().as_millis();
    let t_audio = Instant::now();
    let decoded = match audio::decode(audio_bytes, &app.cfg.ffmpeg, app.next_id()) {
        Ok(d) => d,
        Err(e) => return Reply::error(400, &format!("audio: {e}")),
    };
    let audio_ms = t_audio.elapsed().as_millis();
    let seconds = decoded.pcm.len() as f64 / audio::RATE as f64;

    let hotwords = parse_hotwords(&prompt);
    let lang = pick_lang(language.as_deref(), &app.langs, &app.cfg.lang);
    let t_decode = Instant::now();
    let rec = match transcribe(app, &models, &lang, &decoded.pcm, &hotwords) {
        Ok(r) => r,
        Err(e) => return Reply::error(500, &format!("recognition failed: {e}")),
    };
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    drop(models);
    drop(decoded.pcm);

    let format = format.to_ascii_lowercase();
    let (content_type, body, shown_format) = match format.as_str() {
        "text" => ("text/plain; charset=utf-8", rec.text.clone(), "text"),
        "verbose_json" => {
            let words: Vec<String> = rec.words.iter().map(|w| format!("{{\"word\":{},\"start\":{:.2},\"end\":{:.2}}}", json_str(&w.text), w.start, w.end)).collect();
            (
                "application/json",
                format!("{{\"task\":\"transcribe\",\"language\":{},\"duration\":{:.2},\"text\":{},\"words\":[{}]}}", json_str(&rec.lang), seconds, json_str(&rec.text), words.join(",")),
                "verbose_json",
            )
        }
        _ => ("application/json", format!("{{\"text\":{}}}", json_str(&rec.text)), "json"),
    };
    Reply {
        status: 200,
        content_type,
        body: body.into_bytes(),
        note: format!(
            "audio_s={seconds:.2} decode_ms={decode_ms:.0} rtf={:.3} audio_ms={audio_ms} wait_ms={wait_ms} hotwords={} lang={} fmt={shown_format} src={} chars={} ellipsis_closed={} req_ms={}",
            if seconds > 0.0 { decode_ms / 1000.0 / seconds } else { 0.0 },
            hotwords.len(),
            rec.lang,
            decoded.via,
            rec.text.chars().count(),
            rec.ellipsis_closed as u8,
            total.elapsed().as_millis(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The body Hex builds for a remote dictation request.
    fn hex_body(boundary: &str, prompt: Option<&str>, wav: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        let mut field = |name: &str, value: &str| b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
        field("model", "tinyasr-ru-it-32m");
        field("response_format", "json");
        if let Some(p) = prompt {
            field("prompt", p);
        }
        b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"dictation.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
        b.extend_from_slice(wav);
        b.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        b
    }

    #[test]
    fn multipart_as_hex_sends_it() {
        // binary audio with CR LF and dashes inside must survive intact
        let wav = b"RIFF\x00\x00\x00\x00WAVE\r\n--not-the-boundary\r\n\x00\xff\r\n";
        let body = hex_body("3f9a1c", Some("Kubernetes, ClickHouse"), wav);
        let ps = parts(&body, "3f9a1c");
        let names: Vec<&str> = ps.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["model", "response_format", "prompt", "file"]);
        assert_eq!(ps[2].data, b"Kubernetes, ClickHouse");
        assert_eq!(ps[3].filename.as_deref(), Some("dictation.wav"));
        assert_eq!(ps[3].data, wav);
        assert_eq!(parts(&hex_body("b", None, wav), "b").len(), 3);
    }

    #[test]
    fn boundary_from_content_type() {
        assert_eq!(boundary("multipart/form-data; boundary=abc123").as_deref(), Some("abc123"));
        assert_eq!(boundary("Multipart/Form-Data; charset=utf-8; boundary=\"a b\"").as_deref(), Some("a b"));
        assert_eq!(boundary("application/json"), None);
        assert_eq!(boundary("multipart/form-data"), None);
    }

    #[test]
    fn json_escaping() {
        assert_eq!(json_str("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        assert_eq!(json_str("Привет, vLLM"), "\"Привет, vLLM\"");
    }
}
