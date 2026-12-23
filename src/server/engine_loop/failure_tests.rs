use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::thread::{JoinHandle, spawn};
use std::time::Duration;

use crate::error::Result;
use crate::prefix_store::fakes::{Folder, Host, PLAIN, Setup, Work, prompt, request, text_of};
use crate::server::http::{ChannelBackend, EngineCommand, HttpServer, RejectInfo, ServerConfig};

const ILLEGAL_ADDRESS: i32 = 700;
const LAUNCH_FAILED: i32 = 719;
const OUT_OF_MEMORY: i32 = 2;
const SOON: Duration = Duration::from_secs(5);

fn says_the_gpu_failed(message: Option<&str>) -> bool {
    message.is_some_and(|message| message.contains("GPU failed") || message.contains("(code 700"))
}

fn send(address: SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(address).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(10))).expect("timeout");
    stream.write_all(request.as_bytes()).expect("write");
    let mut reply = String::new();
    stream.read_to_string(&mut reply).expect("read");
    reply
}

fn ask(address: SocketAddr, is_streamed: bool) -> String {
    let prompt = text_of(&prompt(1, 2));
    let body = format!(r#"{{"model":"m","prompt":"{prompt}","max_tokens":500,"stream":{is_streamed}}}"#);
    let length = body.len();
    send(address, &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {length}\r\n\r\n{body}"))
}

fn health(address: SocketAddr) -> String {
    send(address, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
}

fn serve(mut host: Host) -> (HttpServer, SocketAddr, JoinHandle<Result<()>>) {
    let backend = Arc::new(ChannelBackend::new(host.commands.clone()));
    let config = ServerConfig { bind_addr: "127.0.0.1:0".to_string(), ..ServerConfig::default() };
    let server = HttpServer::start(config, backend).expect("server");
    let address = server.local_addr().parse().expect("address");
    (server, address, spawn(move || host.serve.run(&host.inbox)))
}

#[test]
fn a_dead_gpu_ends_the_loop_and_running_and_queued_clients_are_told() {
    for (work, has_drafter) in [(Work::Forward, false), (Work::Sample, false), (Work::Draft, true)] {
        let folder = Folder::new("dead");
        let mut host = Host::start(&folder, Setup { max_batch: 1, ..PLAIN });
        host.serve.engine_mut().has_drafter = has_drafter;
        let mut active = host.submit(request(&prompt(1, 2), 500));
        assert!(host.turn_until(SOON, |_| !active.poll().tokens.is_empty()));
        let mut queued = host.submit(request(&prompt(2, 2), 5));
        host.turn();
        assert!(matches!(queued.poll().replied, Some(Ok(_))));
        host.serve.engine_mut().break_at(work, ILLEGAL_ADDRESS, 0);

        let outcome = host.serve.run(&host.inbox);

        assert!(outcome.expect_err("the loop ends").to_string().contains("(code 700"), "{work:?}");
        assert!(says_the_gpu_failed(active.poll().finish.as_deref()), "{work:?} {:?}", active.finish);
        assert!(says_the_gpu_failed(queued.poll().finish.as_deref()), "{work:?} {:?}", queued.finish);
    }
}

#[test]
fn a_gpu_that_dies_while_an_idle_loop_saves_a_prompt_ends_the_loop() {
    let folder = Folder::new("dead_save");
    let mut host = Host::start(&folder, PLAIN);
    host.serve.engine_mut().break_at(Work::Save, LAUNCH_FAILED, 0);
    assert_eq!(host.ask(&prompt(1, 40), 1).len(), 1);

    assert!(host.serve.run(&host.inbox).is_err());
}

#[test]
fn a_client_whose_prompt_is_being_restored_is_told_too() {
    let folder = Folder::new("dead_held");
    let mut host = Host::start(&folder, PLAIN);
    host.ask(&prompt(1, 40), 1);
    host.settle();
    drop(host);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);
    let mut held = host.submit(request(&prompt(1, 40), 1));
    let mut active = host.submit(request(&prompt(2, 2), 500));
    assert!(host.turn_until(SOON, |_| !active.poll().tokens.is_empty()));
    assert!(held.poll().replied.is_none(), "the prompt is held");
    host.serve.engine_mut().break_at(Work::Forward, LAUNCH_FAILED, 0);

    assert!(host.serve.run(&host.inbox).is_err());

    assert!(matches!(&held.poll().replied, Some(Err(RejectInfo::Unavailable { reason })) if reason.contains("GPU failed")));
}

#[test]
fn over_http_a_dead_gpu_is_reported_to_clients_and_by_health() {
    let folder = Folder::new("dead_http");
    let mut host = Host::start(&folder, PLAIN);
    host.serve.engine_mut().delay = Duration::from_millis(2);
    host.serve.engine_mut().break_at(Work::Forward, ILLEGAL_ADDRESS, 100);
    let (_server, address, running) = serve(host);
    assert!(health(address).starts_with("HTTP/1.1 200 OK"));

    let whole = spawn(move || ask(address, false));
    let streamed = ask(address, true);
    let whole = whole.join().expect("reply");
    let (sick, refused) = (health(address), ask(address, true));

    assert!(streamed.starts_with("HTTP/1.1 200 OK") && says_the_gpu_failed(Some(&streamed)), "{streamed}");
    assert!(whole.starts_with("HTTP/1.1 500") && says_the_gpu_failed(Some(&whole)), "{whole}");
    assert!(sick.starts_with("HTTP/1.1 503") && sick.contains(r#""status":"failed""#), "{sick}");
    assert!(refused.starts_with("HTTP/1.1 503") && says_the_gpu_failed(Some(&refused)), "{refused}");
    assert!(running.join().expect("no panic").is_err());
    assert!(health(address).starts_with("HTTP/1.1 503"));
}

#[test]
fn an_error_that_leaves_the_gpu_usable_ends_only_the_requests_it_hit() {
    let folder = Folder::new("alive");
    let mut host = Host::start(&folder, PLAIN);
    host.serve.engine_mut().break_at(Work::Sample, OUT_OF_MEMORY, 0);
    let mut pair = [1, 2].map(|salt| host.submit(request(&prompt(salt, 2), 5)));
    assert!(host.turn_until(SOON, |_| pair.iter_mut().all(|client| client.poll().is_finished())));
    assert_eq!(pair.iter().filter(|client| client.finish.as_deref() == Some("length")).count(), 1);

    host.serve.engine_mut().break_at(Work::Forward, OUT_OF_MEMORY, 0);
    let commands = host.commands.clone();
    let (_server, address, running) = serve(host);
    assert!(ask(address, false).starts_with("HTTP/1.1 500"));
    assert!(ask(address, false).starts_with("HTTP/1.1 200"));
    assert!(health(address).starts_with("HTTP/1.1 200"));
    commands.send(EngineCommand::Shutdown).expect("send");
    assert!(running.join().expect("no panic").is_ok());
}
