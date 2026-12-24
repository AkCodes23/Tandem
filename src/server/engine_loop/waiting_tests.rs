use std::time::Duration;

use crate::prefix_store::fakes::{Client, Folder, Host, PLAIN, Setup, prompt, request};
use crate::server::http::{CompletionRequest, EngineCommand, RejectInfo};

const SOON: Duration = Duration::from_secs(10);

fn save(folder: &Folder, prompts: &[Vec<u32>]) {
    let mut host = Host::start(folder, PLAIN);
    for prompt in prompts {
        host.ask(prompt, 1);
        host.settle();
    }
}

fn answer_alone(prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let folder = Folder::new(&format!("alone_{}_{max_tokens}", prompt[0]));
    Host::start(&folder, PLAIN).ask(prompt, max_tokens)
}

fn finish_all(host: &mut Host, clients: &mut [Client]) {
    let done = host.turn_until(SOON, |_| clients.iter_mut().all(|client| client.poll().is_finished()));
    assert!(done, "{:?}", clients.iter().map(|client| client.tokens.len()).collect::<Vec<_>>());
    assert!(clients.iter().all(|client| client.finish.as_deref() == Some("length")));
    let health = host.serve.health();
    assert_eq!((health.active, health.queued, health.active_kv_blocks), (0, 0, 0));
}

#[test]
fn a_request_waits_for_blocks_and_gets_the_answer_it_gets_alone() {
    let folder = Folder::new("waits");
    let mut host = Host::start(&folder, Setup { kv_blocks: 24, ..PLAIN });
    let asks: Vec<_> = (1..=12).map(|salt| (prompt(salt, 1 + salt as usize % 5), 40 + 20 * (salt as usize % 7))).collect();

    let mut clients: Vec<Client> = asks.iter().map(|(prompt, limit)| host.submit(request(prompt, *limit))).collect();
    host.turn();
    assert!(clients.iter_mut().all(|client| matches!(client.poll().replied, Some(Ok(_)))));
    assert!(host.serve.health().queued > 0);
    finish_all(&mut host, &mut clients);

    for ((prompt, limit), client) in asks.iter().zip(&clients) {
        assert_eq!(client.tokens, answer_alone(prompt, *limit));
    }
}

#[test]
fn a_request_that_can_never_fit_and_one_beyond_the_queue_are_refused_at_once() {
    let folder = Folder::new("refused");
    let mut host = Host::start(&folder, Setup { kv_blocks: 24, max_queue: 2, ..PLAIN });
    let mut running = host.submit(request(&prompt(1, 10), 200));
    host.turn();
    let mut never = host.submit(request(&prompt(2, 20), 100));
    let mut waiting = [3, 4].map(|salt| host.submit(request(&prompt(salt, 10), 100)));
    let mut beyond = host.submit(request(&prompt(5, 1), 1));
    host.turn();

    assert!(matches!(never.poll().replied, Some(Err(RejectInfo::TooLong { .. }))));
    assert!(waiting.iter_mut().all(|client| matches!(client.poll().replied, Some(Ok(_)))));
    assert!(matches!(beyond.poll().replied, Some(Err(RejectInfo::Overloaded { .. }))));
    host.finish(&mut running);
    finish_all(&mut host, &mut waiting);
}

#[test]
fn a_deadline_holds_while_a_request_waits_for_blocks() {
    let folder = Folder::new("late");
    let mut host = Host::start(&folder, Setup { kv_blocks: 24, ..PLAIN });
    host.serve.engine_mut().delay = Duration::from_millis(2);
    let mut running = host.submit(request(&prompt(1, 10), 200));
    host.turn();
    let hurried = CompletionRequest { deadline_ms: Some(100), ..request(&prompt(2, 10), 100) };
    let mut hurried = host.submit(hurried);
    let mut patient = host.submit(request(&prompt(3, 10), 100));

    assert!(host.turn_until(SOON, |_| hurried.poll().is_finished()));
    assert_eq!(hurried.finish.as_deref(), Some("deadline"));
    assert!(!running.poll().is_finished());
    host.finish(&mut running);
    host.finish(&mut patient);
}

#[test]
fn a_client_that_leaves_the_queue_lets_the_next_one_start() {
    let folder = Folder::new("left_queue");
    let mut host = Host::start(&folder, Setup { kv_blocks: 24, ..PLAIN });
    let _running = host.submit(request(&prompt(1, 10), 100));
    host.turn();
    let mut large = host.submit(request(&prompt(2, 10), 200));
    let mut small = host.submit(request(&prompt(3, 1), 4));
    host.turn();
    assert!(small.poll().tokens.is_empty());

    let Some(Ok(req_id)) = large.poll().replied else { panic!("the large request must wait") };
    host.commands.send(EngineCommand::Cancel { req_id }).expect("send");
    host.finish(&mut small);
}

#[test]
fn a_large_request_is_not_passed_for_ever_by_small_ones() {
    let folder = Folder::new("large");
    let mut host = Host::start(&folder, Setup { kv_blocks: 64, ..PLAIN });
    let mut small: Vec<Client> = (0..6).map(|salt| host.submit(request(&prompt(salt, 4), 60))).collect();
    host.turn();
    let mut large = host.submit(request(&prompt(100, 50), 200));
    let mut turns = 0;
    while large.poll().tokens.is_empty() {
        small.push(host.submit(request(&prompt(6 + turns, 1), 60)));
        host.turn();
        turns += 1;
        assert!(turns < 100, "still waiting behind {} small requests", small.len());
        small.retain_mut(|client| !client.poll().is_finished());
    }
    host.finish(&mut large);
}

fn preemptions_in_a_crowd(folder: &str, limits: impl Iterator<Item = usize>) -> u64 {
    let folder = Folder::new(folder);
    let mut host = Host::start(&folder, Setup { kv_blocks: 64, max_queue: 64, ..PLAIN });
    let ask = |(salt, limit): (u32, usize)| (host.submit(request(&prompt(salt, 5), limit)), limit);
    let mut crowd: Vec<(Client, usize)> = (0..).zip(limits).map(ask).collect();
    assert!(host.turn_until(SOON, |_| crowd.iter_mut().all(|(client, _)| client.poll().is_finished())));
    assert!(crowd.iter().all(|(client, limit)| client.tokens.len() == *limit));
    host.serve.health().preemptions
}

#[test]
fn a_crowd_in_the_queue_rarely_pushes_a_running_request_out() {
    let mixed = preemptions_in_a_crowd("mixed", (0..60).map(|i| 20 + i * 37 % 100));
    let equal = preemptions_in_a_crowd("equal", [120; 60].into_iter());
    assert!(mixed <= 3 && equal <= 20, "{mixed} and {equal} preemptions in 60 requests");
}

#[test]
fn restores_do_not_keep_an_older_request_from_its_blocks() {
    let folder = Folder::new("restores_pass");
    let saved: Vec<Vec<u32>> = (1..=20).map(|salt| prompt(salt, 20)).collect();
    save(&folder, &saved);
    let mut host = Host::start(&folder, Setup { kv_blocks: 128, ..PLAIN });
    host.disk.set_delay(Duration::from_millis(20));

    let mut held = vec![host.submit(request(&saved[0], 1))];
    host.turn();
    let mut waiting = host.submit(request(&prompt(100, 110), 100));
    held.extend(saved[1..].iter().map(|prompt| host.submit(request(prompt, 1))));
    assert!(host.turn_until(SOON, |_| !waiting.poll().tokens.is_empty()));

    assert_eq!(host.restored(), 20, "prompts that arrived later were restored first");
    host.finish(&mut waiting);
    held.iter_mut().for_each(|client| host.finish(client));
}
