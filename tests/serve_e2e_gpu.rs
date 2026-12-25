//! End-to-end serving test with the real 0.5B model over real HTTP.
//!
//! Needs a CUDA device and `models/qwen2.5-0.5b-instruct-q4_k_m.gguf`. It skips itself when the
//! model is not there, so a checkout without the weights still runs the rest of the suite.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use tandem::json::{JsonObject, JsonValue, parse_json};
use tandem::model::KvDType;
use tandem::model::scratch::{MAX_BATCH_SEQS, MAX_LOGIT_ROWS};
use tandem::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher};
use tandem::server::{
    ChannelBackend, EngineCommand, HttpServer, LoopConfig, ServeLoop, ServerConfig,
};
use tandem::{CudaContext, DeviceOrdinal, InferenceEngine, LoadedModel};

const MODEL: &str = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
const CTX: usize = 2048;
const MAX_BATCH: usize = 8;

struct Server {
    addr: String,
    cmd_tx: mpsc::Sender<EngineCommand>,
    http: HttpServer,
    worker: Option<thread::JoinHandle<()>>,
}

impl Server {
    fn start() -> Option<Self> {
        let model_exists = std::path::Path::new(MODEL).exists();
        if !model_exists {
            if std::env::var_os("TANDEM_SKIP_MISSING_MODELS").is_some() {
                eprintln!("skipping test: {MODEL} is missing and TANDEM_SKIP_MISSING_MODELS is set");
                return None;
            }
            panic!("{MODEL} is missing; set TANDEM_SKIP_MISSING_MODELS=1 to skip");
        }
        let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let worker = thread::spawn(move || match build_loop() {
            Ok(mut serve) => {
                let _ = ready_tx.send(Ok(()));
                serve.run(&cmd_rx).expect("a clean end");
            }
            Err(err) => {
                let _ = ready_tx.send(Err(err.to_string()));
            }
        });
        // A broken setup must fail the test, not skip it.
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => panic!("engine setup failed: {err}"),
            Err(_) => panic!("engine thread died during startup"),
        }
        let http = HttpServer::start(
            ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..ServerConfig::default() },
            Arc::new(ChannelBackend::new(cmd_tx.clone())),
        )
        .expect("http server");
        let addr = http.local_addr().to_string();
        Some(Self { addr, cmd_tx, http, worker: Some(worker) })
    }

    fn stop(mut self) {
        self.http.shutdown();
        let _ = self.cmd_tx.send(EngineCommand::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn build_loop() -> tandem::Result<ServeLoop<InferenceEngine>> {
    let ctx = CudaContext::new(DeviceOrdinal(0))?;
    let loaded =
        LoadedModel::load_with_options(&ctx, MODEL, Some(CTX), None, KvDType::F16, None)?;
    let engine = InferenceEngine::with_l2_window(ctx, loaded, 0)?;
    let max_batch = MAX_BATCH.clamp(1, MAX_BATCH_SEQS.min(MAX_LOGIT_ROWS));
    let max_context = engine.config().max_context_length;
    let add_bos = engine.config().add_bos_token;
    let batcher = ContinuousBatcher::new(BatcherConfig {
        max_batch_size: max_batch,
        max_context,
        admission: AdmissionConfig {
            max_queue_depth: 64,
            default_deadline_ms: 120_000,
            ..AdmissionConfig::default()
        },
        ..BatcherConfig::default()
    })?;
    let config = LoopConfig {
        model_id: "qwen2.5-0.5b".to_string(),
        add_bos,
        max_context,
        default_deadline_ms: 120_000,
        ..LoopConfig::default()
    };
    Ok(ServeLoop::new(engine, batcher, config))
}

fn post_body(prompt: &str, max_tokens: usize) -> String {
    let body = format!(
        r#"{{"model":"qwen2.5-0.5b","prompt":{},"max_tokens":{max_tokens},"temperature":0,"stream":true}}"#,
        json_string(prompt)
    );
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// A chat request, so the instruct model answers plainly instead of inventing a template.
fn post_chat(content: &str, max_tokens: usize) -> String {
    let body = format!(
        r#"{{"model":"qwen2.5-0.5b","messages":[{{"role":"user","content":{}}}],"max_tokens":{max_tokens},"temperature":0,"stream":true}}"#,
        json_string(content)
    );
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// Runs `raw` on `count` sockets at once and returns each reply's chunks.
fn concurrent(addr: &str, raws: Vec<String>) -> Vec<Vec<String>> {
    let handles: Vec<_> = raws
        .into_iter()
        .map(|raw| {
            let addr = addr.to_string();
            thread::spawn(move || sse_deltas(&request(&addr, &raw)))
        })
        .collect();
    handles.into_iter().map(|h| h.join().expect("client")).collect()
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn request(addr: &str, raw: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(120))).expect("timeout");
    stream.write_all(raw.as_bytes()).expect("write");
    stream.flush().expect("flush");
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    resp
}

fn health(addr: &str) -> String {
    request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
}

fn health_number(body: &str, key: &str) -> u64 {
    let needle = format!("\"{key}\":");
    let start = body.find(&needle).unwrap_or_else(|| panic!("{key} missing in {body}")) + needle.len();
    let rest = &body[start..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end].trim().parse::<f64>().unwrap_or_else(|_| panic!("{key} in {body}")) as u64
}

/// The content of every `delta` chunk, in arrival order.
fn sse_deltas(response: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in response.lines().filter(|l| l.starts_with("data: ")) {
        let Some(at) = line.find("\"content\":\"") else {
            continue;
        };
        let rest = &line[at + "\"content\":\"".len()..];
        let Some(end) = rest.find("\"}") else {
            continue;
        };
        out.push(rest[..end].to_string());
    }
    out
}

#[test]
fn concurrent_requests_match_the_same_requests_run_alone() {
    let Some(server) = Server::start() else { return };
    // Four different questions with long, confident answers. Different answers are the point: if
    // the loop handed a sequence another one's logits, the replies would be swapped or garbled,
    // and that shows up within a few tokens. Long answers give many tokens to compare.
    let questions = [
        "List the seven days of the week in order, separated by commas. Nothing else.",
        "Count from 1 to 20, separated by commas. Nothing else.",
        "Count from 100 to 130, separated by commas. Nothing else.",
        "List the twelve months of the year in order, separated by commas. Nothing else.",
    ];
    let max_tokens = 48;

    let solo: Vec<Vec<String>> = questions
        .iter()
        .map(|q| sse_deltas(&request(&server.addr, &post_chat(q, max_tokens))))
        .collect();
    for (q, reply) in questions.iter().zip(&solo) {
        assert!(reply.len() >= 10, "{q:?} answered in only {} chunks: {reply:?}", reply.len());
    }

    let peak_before = health_number(&health(&server.addr), "peak_batch_seqs");
    let together = concurrent(
        &server.addr,
        questions.iter().map(|q| post_chat(q, max_tokens)).collect(),
    );
    let after = health(&server.addr);
    assert!(
        health_number(&after, "peak_batch_seqs") > peak_before.max(1),
        "the four requests never shared a forward pass: {after}"
    );

    // Greedy decoding. Running alone replays the captured single-row graph and running together
    // uses the batched kernels, so the two round differently; the first ten chunks are compared.
    for (index, (alone, batched)) in solo.iter().zip(&together).enumerate() {
        let take = 10.min(alone.len()).min(batched.len());
        assert!(take >= 10, "question {index} gave only {take} comparable chunks");
        assert_eq!(
            alone[..take],
            batched[..take],
            "question {index} ({:?}) differed when batched: alone {alone:?}, batched {batched:?}",
            questions[index]
        );
    }
    server.stop();
}

#[test]
fn identical_prompts_in_one_batch_all_agree() {
    let Some(server) = Server::start() else { return };
    // Same prompt on four sockets at once: every reply takes the batched path, so any difference
    // is nondeterminism in the batch itself rather than rounding against the single-row path.
    let raws = vec![post_chat("Count from 1 to 20, separated by commas. Nothing else.", 48); 4];
    let replies = concurrent(&server.addr, raws);
    for (index, reply) in replies.iter().enumerate() {
        assert!(reply.len() >= 10, "reply {index} carried only {} chunks", reply.len());
        assert_eq!(reply, &replies[0], "reply {index} differs from its identical siblings");
    }
    server.stop();
}

#[test]
fn a_shared_prefix_runs_fewer_prefill_rows_the_second_time() {
    let Some(server) = Server::start() else { return };
    // Long enough to fill several 16-token KV blocks, so there is a prefix worth reusing.
    let shared = "In a quiet village high in the mountains there lived an old clockmaker who \
                  repaired every timepiece brought to him, and who told anyone who would listen \
                  that a clock is only honest when it is wound by hand every single morning. \
                  Answer in one word. The clockmaker repaired";

    let base = health_number(&health(&server.addr), "prefill_rows");
    let _ = request(&server.addr, &post_body(shared, 8));
    let cold = health_number(&health(&server.addr), "prefill_rows") - base;

    let _ = request(&server.addr, &post_body(shared, 8));
    let warm = health_number(&health(&server.addr), "prefill_rows") - base - cold;

    assert!(cold > 32, "the first run should prefill the whole prompt, ran {cold} rows");
    assert!(
        warm * 2 < cold,
        "a shared prefix must skip prefill rows: cold {cold}, warm {warm}"
    );
    server.stop();
}

#[test]
fn tokens_stream_as_they_are_made_and_a_disconnect_stops_the_work() {
    let Some(server) = Server::start() else { return };
    // Short prompt, long answer: it fits the context and takes hundreds of decode steps, so a
    // server that buffered the whole reply, or ignored the disconnect, would run far more rows.
    let max_tokens: u64 = 600;
    let base = health_number(&health(&server.addr), "decode_rows");
    let mid_rows;
    {
        let mut stream = TcpStream::connect(&server.addr).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(60))).expect("timeout");
        let raw = post_chat("Count from 1 to 500, one number per line.", max_tokens as usize);
        stream.write_all(raw.as_bytes()).expect("write");
        stream.flush().expect("flush");

        // Read only as far as the first token of content.
        let head = read_until(&mut stream, "\"content\"");
        assert!(head.starts_with("HTTP/1.1 200 OK"), "request was not accepted: {head}");

        // The socket is still open and the model is still going.
        let body = health(&server.addr);
        assert_eq!(health_number(&body, "active"), 1, "the request should still be running: {body}");
        mid_rows = health_number(&body, "decode_rows") - base;
        assert!(mid_rows > 0, "no decode work had happened when the first token arrived");
        assert!(
            mid_rows < max_tokens / 2,
            "the first token arrived only after {mid_rows} of {max_tokens} tokens, so the reply \
             was buffered rather than streamed"
        );
    }

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let body = health(&server.addr);
        if health_number(&body, "active") == 0 && health_number(&body, "active_kv_blocks") == 0 {
            let total = health_number(&body, "decode_rows") - base;
            assert!(
                total < max_tokens / 2,
                "the disconnect did not stop the work: ran {total} of {max_tokens} decode rows"
            );
            break;
        }
        assert!(Instant::now() < deadline, "a disconnect must stop the work and free KV: {body}");
        thread::sleep(Duration::from_millis(20));
    }
    server.stop();
}

/// Reads from `stream` until `needle` shows up, or the read times out.
fn read_until(stream: &mut TcpStream, needle: &str) -> String {
    let mut seen = String::new();
    let mut buf = [0u8; 256];
    while !seen.contains(needle) {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => seen.push_str(&String::from_utf8_lossy(&buf[..n])),
            Err(err) => panic!("read failed after {seen:?}: {err}"),
        }
    }
    seen
}

fn post_fields(fields: &str) -> String {
    let body = format!(r#"{{"temperature":0,{fields}}}"#);
    format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len())
}

fn first_choice(answer: &str) -> JsonObject {
    let body = parse_json(answer.split_once("\r\n\r\n").expect("body").1).expect("JSON body");
    let choices = body.as_object().and_then(|body| body.get("choices")).and_then(JsonValue::as_array);
    choices.expect(answer)[0].as_object().expect("choice").clone()
}

#[test]
fn constrained_and_free_requests_share_a_batch() {
    let Some(server) = Server::start() else { return };
    let free = post_chat("Count from 1 to 20, separated by commas. Nothing else.", 48);
    let alone = sse_deltas(&request(&server.addr, &free)).concat();
    let schema = r#"{"type":"object","properties":{"name":{"type":"string","maxLength":30},"age":{"type":"integer","minimum":0,"maximum":120},"color":{"enum":["red","blue"]}},"required":["name","age","color"],"additionalProperties":false}"#;
    let record = post_fields(&format!(
        r#""messages":[{{"role":"user","content":"Invent a person."}}],"max_tokens":120,"response_format":{{"type":"json_schema","json_schema":{{"name":"p","schema":{schema}}}}}"#
    ));
    let call = post_fields(&format!(
        r#""messages":[{{"role":"user","content":"Save Ann, 31, who likes blue."}}],"max_tokens":120,"tool_choice":"required","parallel_tool_calls":false,"tools":[{{"type":"function","function":{{"name":"save","parameters":{schema}}}}}]"#
    ));
    let answers: Vec<String> = [free, record, call]
        .map(|raw| {
            let addr = server.addr.clone();
            thread::spawn(move || request(&addr, &raw))
        })
        .map(|client| client.join().expect("client"))
        .into();
    server.stop();

    assert_eq!(sse_deltas(&answers[0]).concat(), alone, "a constrained neighbour changed a free request");
    let object = |text: &str| parse_json(text).expect("valid JSON").as_object().expect("object").clone();
    let record = first_choice(&answers[1]);
    assert_eq!(record.get("finish_reason").and_then(JsonValue::as_str), Some("stop"));
    let message = record.get("message").and_then(JsonValue::as_object).expect("message");
    let person = object(message.get("content").and_then(JsonValue::as_str).expect("content"));
    assert!(person.get("age").and_then(JsonValue::as_f64).is_some_and(|age| (0.0..=120.0).contains(&age)));
    let call = first_choice(&answers[2]);
    assert_eq!(call.get("finish_reason").and_then(JsonValue::as_str), Some("tool_calls"));
    let message = call.get("message").and_then(JsonValue::as_object).expect("message");
    let calls = message.get("tool_calls").and_then(JsonValue::as_array).expect("calls");
    let function = calls[0].as_object().and_then(|call| call.get("function")).and_then(JsonValue::as_object).expect("function");
    let arguments = object(function.get("arguments").and_then(JsonValue::as_str).expect("arguments"));
    assert!(arguments.contains_key("color") && arguments.len() == 3);
}
