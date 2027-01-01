//! Integration tests for HTTP and WebSocket streaming endpoints.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tiny_http::{Header, Response, Server, StatusCode};
use tinyasr::Models;
use tinyasr_server::{App, Config, Ellipsis, ItnMode, Logger, http, read_model, ws};

/// Verifies RFC 6455 WebSocket upgrade + binary/text/ping/close frames over a real loopback TCP socket
/// (runs everywhere, without requiring downloaded model weights).
#[test]
fn websocket_loopback_upgrade_and_framing() {
    let server = Server::http("127.0.0.1:0").unwrap();
    let addr = server.server_addr().to_ip().unwrap();

    let handle = std::thread::spawn(move || {
        let req = server.recv().unwrap();
        let key = req
            .headers()
            .iter()
            .find(|h| h.field.equiv("Sec-WebSocket-Key"))
            .unwrap()
            .value
            .as_str()
            .to_string();
        let accept = ws::accept_key(&key);
        let resp = Response::new(
            StatusCode(101),
            vec![Header::from_bytes(&b"Sec-WebSocket-Accept"[..], accept.as_bytes()).unwrap()],
            std::io::empty(),
            Some(0),
            None,
        );
        let mut stream = req.upgrade("websocket", resp);
        let mut total_pcm_bytes = 0usize;
        loop {
            match ws::read_message(stream.as_mut(), 1024 * 1024).unwrap() {
                Some(ws::Message::Binary(b)) => {
                    total_pcm_bytes += b.len();
                    ws::write_text(stream.as_mut(), &format!("{{\"type\":\"partial\",\"bytes\":{total_pcm_bytes}}}")).unwrap();
                }
                Some(ws::Message::Ping(p)) => ws::write_pong(stream.as_mut(), &p).unwrap(),
                Some(ws::Message::Text(_)) | Some(ws::Message::Close) | None => break,
                Some(ws::Message::Pong(_)) => {}
            }
        }
        ws::write_text(stream.as_mut(), &format!("{{\"type\":\"done\",\"bytes\":{total_pcm_bytes}}}")).unwrap();
        ws::write_close(stream.as_mut(), 1000).unwrap();
    });

    let mut tcp = TcpStream::connect(addr).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let key = "dGhlIHNhbXBsZSBub25jZQ==";
    write!(
        tcp,
        "GET /v1/audio/stream HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    .unwrap();
    tcp.flush().unwrap();

    let mut reader = BufReader::new(tcp.try_clone().unwrap());
    let mut headers = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        headers.push_str(&line);
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }
    assert!(headers.starts_with("HTTP/1.1 101"), "unexpected handshake: {headers}");
    assert!(headers.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="), "missing Sec-WebSocket-Accept: {headers}");

    let chunk = vec![0u8; 10_240]; // 320 ms of 16 kHz s16le silence
    ws::write_client_frame(&mut tcp, ws::OP_BINARY, &chunk, [1, 2, 3, 4]).unwrap();
    let msg1 = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(msg1, ws::Message::Text("{\"type\":\"partial\",\"bytes\":10240}".into()));

    ws::write_client_frame(&mut tcp, ws::OP_PING, b"hi", [5, 6, 7, 8]).unwrap();
    let pong = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(pong, ws::Message::Pong(b"hi".to_vec()));

    ws::write_client_frame(&mut tcp, ws::OP_TEXT, br#"{"type":"finish"}"#, [9, 10, 11, 12]).unwrap();
    let done = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(done, ws::Message::Text("{\"type\":\"done\",\"bytes\":10240}".into()));
    let close = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(close, ws::Message::Close);

    handle.join().unwrap();
}

fn find_test_model_and_vad() -> Option<(PathBuf, PathBuf)> {
    if let (Ok(m), Ok(v)) = (std::env::var("TINYASR_TEST_MODEL"), std::env::var("TINYASR_TEST_VAD")) {
        let (mp, vp) = (PathBuf::from(m), PathBuf::from(v));
        if mp.is_file() && vp.is_file() {
            return Some((mp, vp));
        }
    }
    let mp = PathBuf::from("models/en-ru-uk.tzf.gz");
    let vp = PathBuf::from("models/silero_vad.onnx");
    if mp.is_file() && vp.is_file() { Some((mp, vp)) } else { None }
}

fn http_exchange(addr: std::net::SocketAddr, raw_request: &[u8]) -> String {
    let mut tcp = TcpStream::connect(addr).unwrap();
    // A few seconds of speech can take longer than real time in debug builds.
    tcp.set_read_timeout(Some(Duration::from_secs(if cfg!(debug_assertions) { 120 } else { 15 }))).unwrap();
    tcp.write_all(raw_request).unwrap();
    tcp.flush().unwrap();
    let mut resp = String::new();
    tcp.read_to_string(&mut resp).unwrap();
    resp
}

/// Full server integration test covering /health, /v1/audio/stream (HTTP chunked + WebSocket),
/// cross-protocol hotword reuse, and clean teardown on abrupt client disconnect.
/// Set TINYASR_TEST_WAV to a short 16 kHz speech clip to compare cold and cached text.
/// Runs automatically when TINYASR_TEST_MODEL & TINYASR_TEST_VAD (or models/*) are present.
#[test]
fn live_server_http_and_ws_streaming() {
    let Some((model_path, vad_path)) = find_test_model_and_vad() else {
        eprintln!("skipping live_server_http_and_ws_streaming (set TINYASR_TEST_MODEL and TINYASR_TEST_VAD to enable)");
        return;
    };

    let asr = read_model(&model_path).unwrap();
    let vad = std::fs::read(&vad_path).unwrap();
    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap();
    models.set_threads(2);
    let langs: Vec<String> = models.langs().iter().map(|l| l.to_string()).collect();

    let phrases = ["DeepSeek", "PyTorch"];
    let graph = models.build_context_graph("ru", &phrases, 1.3).unwrap().unwrap();
    assert!(models.build_context_graph("ru", &[], 1.3).unwrap().is_none());
    assert!(models.build_context_graph("zz", &phrases, 1.3).is_err());
    let mut file = tinyasr::Transcription::new(&models, "ru", 4).unwrap();
    let mut stream = tinyasr::Session::new(&models, "ru", Default::default()).unwrap();
    file.set_context_graph(Some(graph.clone()));
    stream.set_context_graph(Some(graph.clone()));
    assert_eq!(Arc::strong_count(&graph), 3);
    file.set_context_phrases(&[], 1.3);
    stream.set_context_graph(None);
    assert_eq!(Arc::strong_count(&graph), 1);
    drop((file, stream));

    let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
    let addr = server.server_addr().to_ip().unwrap();
    let log_path = std::env::temp_dir().join(format!("tinyasr-inttest-{}.log", std::process::id()));

    let app = Arc::new(App {
        cfg: Config {
            bind: "127.0.0.1".into(),
            port: addr.port(),
            model: model_path,
            vad: vad_path,
            tinypar: None,
            lid: None,
            threads: 2,
            lang: "ru".into(),
            beam: 4,
            hotword_score: 1.3,
            max_hotwords: 2500,
            itn: ItnMode::Off,
            model_id: "tinyasr-test".into(),
            log: log_path.clone(),
            ffmpeg: PathBuf::from("ffmpeg"),
            max_body: 16 * 1024 * 1024,
            final_ellipsis: Ellipsis::Keep,
        },
        models: Mutex::new(models),
        hotwords: Default::default(),
        lid: None,
        langs,
        log: Mutex::new(Logger::open(log_path.clone())),
        started_unix: SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs(),
        seq: AtomicU64::new(1),
        transcribing: AtomicUsize::new(0),
    });

    let srv = server.clone();
    let app_loop = app.clone();
    let handle = std::thread::spawn(move || {
        for req in srv.incoming_requests() {
            http::serve(&app_loop, req);
        }
    });

    // 1. /health
    let health = http_exchange(addr, format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes());
    assert!(health.starts_with("HTTP/1.1 200") && health.contains("\"status\":\"ok\""), "{health}");

    for (lang, reason) in [("auto", "--lid"), ("zz", "supported languages")] {
        for route in ["stream", "transcriptions"] {
            let req = format!(
                "POST /v1/audio/{route}?language={lang} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: audio/wav\r\nContent-Length: 2\r\nConnection: close\r\n\r\nxx"
            );
            let resp = http_exchange(addr, req.as_bytes());
            assert!(resp.starts_with("HTTP/1.1 400") && resp.contains(reason) && resp.contains("invalid_request_error"), "{resp}");
        }
    }

    // 2. POST /v1/audio/stream (chunked Transfer-Encoding, 3 x 320ms silence s16le chunks, with hotwords & itn=ru)
    let chunk = vec![0u8; 10_240];
    let mut chunked_req = format!(
        "POST /v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000&prompt=DeepSeek%2C+PyTorch&itn=ru HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    for _ in 0..3 {
        chunked_req.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        chunked_req.extend_from_slice(&chunk);
        chunked_req.extend_from_slice(b"\r\n");
    }
    chunked_req.extend_from_slice(b"0\r\n\r\n");
    let ndjson_resp = http_exchange(addr, &chunked_req);
    assert!(ndjson_resp.starts_with("HTTP/1.1 200"), "{ndjson_resp}");
    assert!(ndjson_resp.to_ascii_lowercase().contains("application/x-ndjson"), "{ndjson_resp}");
    assert!(ndjson_resp.contains("\"type\":\"done\""), "{ndjson_resp}");
    assert!(ndjson_resp.contains("\"duration\":0.96"), "{ndjson_resp}");

    let mut expected = vec!["miss"];
    if let Some(path) = std::env::var_os("TINYASR_TEST_WAV") {
        let wav = std::fs::read(path).unwrap();
        let (pcm, rate) = tinyasr_server::audio::parse_wav(&wav).unwrap();
        assert_eq!(rate, 16000);
        let samples: Vec<u8> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let post = |path: &str, data: &[u8]| {
            let mut request = format!(
                "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                data.len()
            ).into_bytes();
            request.extend_from_slice(data);
            let response = http_exchange(addr, &request);
            assert!(response.starts_with("HTTP/1.1 200"));
            response.split_once("\r\n\r\n").unwrap().1.to_owned()
        };
        let cold = post("/v1/audio/transcriptions?prompt=Kubernetes,PyTorch", &wav);
        let hot = post("/audio/transcriptions?prompt=+%22Kubernetes%22%3B++PyTorch+", &wav);
        assert_eq!(cold, hot);
        assert!(!cold.contains(r#""text":"""#));
        let live = || {
            let body = post("/v1/audio/stream?format=pcm_f32le&prompt=GitHub,PyTorch", &samples);
            let done = body.lines().find(|line| line.contains(r#""type":"done""#)).unwrap();
            assert!(!done.contains(r#""text":"""#));
            done.split_once(r#","decode_ms":"#).unwrap().0.to_owned()
        };
        let cold_stream = live();
        assert_eq!(cold_stream, live());
        post("/audio/transcriptions", &wav);
        expected.extend(["miss", "hit", "miss", "hit", "off"]);
    }

    // 3. Abrupt WebSocket client disconnect must release server slot and model lock cleanly.
    {
        let mut tcp = TcpStream::connect(addr).unwrap();
        write!(
            tcp,
            "GET /v1/audio/stream?lang=ru&format=pcm_s16le HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        .unwrap();
        tcp.flush().unwrap();
        let mut r = BufReader::new(tcp.try_clone().unwrap());
        let mut line = String::new();
        r.read_line(&mut line).unwrap();
        assert!(line.starts_with("HTTP/1.1 101"), "{line}");
        // Drop immediately without Close frame.
    }

    // 4. Clean WebSocket stream after abrupt disconnect verifies zero lock starvation.
    {
        let mut tcp = TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(
            tcp,
            "GET /v1/audio/stream?lang=ru&format=pcm_f32le&sample_rate=16000&itn=ru&prompt=DeepSeek,PyTorch HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        .unwrap();
        tcp.flush().unwrap();
        let mut r = BufReader::new(tcp.try_clone().unwrap());
        loop {
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
        }
        let f32_chunk = vec![0u8; 5120 * 4]; // 320 ms f32le
        ws::write_client_frame(&mut tcp, ws::OP_BINARY, &f32_chunk, [1, 2, 3, 4]).unwrap();
        ws::write_client_frame(&mut tcp, ws::OP_TEXT, br#"{"type":"finish"}"#, [5, 6, 7, 8]).unwrap();
        let mut saw_done = false;
        while let Ok(Some(msg)) = ws::read_message(&mut r, 1024 * 1024) {
            match msg {
                ws::Message::Text(t) if t.contains("\"type\":\"done\"") => saw_done = true,
                ws::Message::Close => break,
                _ => {}
            }
        }
        assert!(saw_done, "expected done event over WebSocket");
    }

    server.unblock();
    handle.join().unwrap();
    let log = std::fs::read_to_string(&log_path).unwrap();
    assert!(!log.contains("DeepSeek") && !log.contains("PyTorch") && !log.contains("Kubernetes"));
    // An abrupt socket may close before the session starts. The clean socket reuses the first HTTP graph.
    let statuses: Vec<_> = log.lines().filter(|s| !s.contains("disconnected=1"))
        .flat_map(str::split_whitespace).filter_map(|s| s.strip_prefix("hw_cache=")).collect();
    expected.push("hit");
    assert_eq!(statuses, expected);
    let _ = std::fs::remove_file(log_path);
}

#[test]
fn optional_models_raw_and_gzip() {
    use flate2::{Compression, write::GzEncoder};
    use tinyasr_server::{load_lid, resolve_lang, set_tinypar_path};

    let Some((model, vad)) = find_test_model_and_vad() else { return };
    let vad = read_model(&vad).unwrap();
    let mut models = Models::load(tinyasr::Files { asr: &read_model(&model).unwrap(), vad: &vad }).unwrap();
    assert!(models.set_tinypar_bytes(&[]).is_err());
    assert!(models.set_tinypar_bytes(b"TPAR4").is_err());
    for (key, ext) in [("TINYASR_TEST_TINYPAR", "tpar"), ("TINYASR_TEST_LID", "bin")] {
        let Ok(path) = std::env::var(key) else { continue };
        let raw = read_model(&PathBuf::from(path)).unwrap();
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&raw).unwrap();
        for (suffix, data) in [(ext, raw.clone()), ("gz", gz.finish().unwrap())] {
            let tmp = std::env::temp_dir().join(format!("tinyasr-{}-{ext}.{suffix}", std::process::id()));
            std::fs::File::create_new(&tmp).unwrap().write_all(&data).unwrap();
            assert_eq!(read_model(&tmp).unwrap(), raw);
            if ext == "tpar" {
                set_tinypar_path(&mut models, &tmp).unwrap();
            } else {
                let lid = load_lid(&tmp, &vad, 2).unwrap();
                assert!(lid.has_vad());
                let default = models.langs()[0].to_owned();
                assert_eq!(resolve_lang("auto", &default, &models, Some(&lid), &[0.; 16000]), (default, false));
            }
            std::fs::remove_file(tmp).unwrap();
        }
    }
}
