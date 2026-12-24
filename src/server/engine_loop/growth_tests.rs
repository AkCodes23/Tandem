use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::StepEngine;
use crate::kv_cache::growth_tests::{Lent, REASON, wait_out_the_pause};
use crate::kv_cache::{KV_BLOCK_SIZE, PagedKvManager};
use crate::prefix_store::fakes::{Client, Folder, Host, PLAIN, Setup, prompt, request};

const TOTAL: usize = 64;
const SOON: Duration = Duration::from_secs(5);

fn host_that_can_map(folder: &Folder, blocks: usize) -> (Host, Arc<AtomicUsize>) {
    let mut host = Host::start(folder, Setup { kv_blocks: TOTAL, ..PLAIN });
    let (memory, most) = Lent::up_to(blocks);
    let kv = host.serve.engine_mut().kv_mut();
    *kv = PagedKvManager::new(kv.config(), TOTAL).expect("pool").backed_by(Box::new(memory));
    (host, most)
}

fn is_told_why(client: &Client) -> bool {
    client.finish.as_deref().is_some_and(|finish| finish.contains(REASON))
}

fn is_full(client: &Client, tokens: usize) -> bool {
    client.finish.as_deref() == Some("length") && client.tokens.len() == tokens
}

#[test]
fn a_chat_that_cannot_grow_is_told_why_and_the_next_one_is_answered() {
    let folder = Folder::new("refused_chat");
    let (mut host, _) = host_that_can_map(&folder, 8);
    for salt in 0..3 {
        let mut long = host.submit(request(&prompt(salt, 2), 500));
        assert!(host.turn_until(SOON, |_| long.poll().is_finished()), "round {salt}");
        let seen = long.poll();
        assert!(is_told_why(seen), "{:?}", seen.finish);
        let room = 8 * KV_BLOCK_SIZE - prompt(salt, 2).len();
        assert_eq!(seen.tokens.len(), room + 1, "every ready block was used");

        let mut short = host.submit(request(&prompt(100 + salt, 2), 20));
        assert!(host.turn_until(SOON, |_| short.poll().is_finished()), "round {salt}");
        assert!(is_full(short.poll(), 20));
        assert_eq!(host.serve.health().active_kv_blocks, 0);
    }
}

#[test]
fn a_prompt_that_cannot_be_held_is_told_why_and_does_not_block_the_queue() {
    let folder = Folder::new("refused_prompt");
    let (mut host, _) = host_that_can_map(&folder, 8);
    let mut long = host.submit(request(&prompt(1, 20), 5));
    let mut short = host.submit(request(&prompt(2, 2), 5));
    assert!(host.turn_until(SOON, |_| long.poll().is_finished() && short.poll().is_finished()));
    assert!(is_told_why(long.poll()));
    assert!(is_full(short.poll(), 5));
}

#[test]
fn a_prompt_as_long_as_the_ready_memory_is_answered_or_told_why() {
    const ANSWER: usize = 5;
    let folder = Folder::new("border");
    let (mut host, _) = host_that_can_map(&folder, 8);
    let room = 8 * KV_BLOCK_SIZE;
    for tokens in room - 20..=room + 20 {
        let asked = prompt(tokens as u32, 12)[..tokens].to_vec();
        let mut client = host.submit(request(&asked, ANSWER));
        assert!(host.turn_until(SOON, |_| client.poll().is_finished()), "{tokens} tokens hang");
        let seen = client.poll();
        if tokens + ANSWER <= room + 1 {
            assert!(is_full(seen, ANSWER), "{tokens} tokens: {:?}", seen.finish);
        } else {
            assert!(is_told_why(seen), "{tokens} tokens: {:?}", seen.finish);
        }
        assert_eq!(host.serve.health().active_kv_blocks, 0);
    }
}

#[test]
fn a_chat_that_grows_leaves_the_answers_of_the_others_alone() {
    let alone = |salt, tokens| {
        let folder = Folder::new("others_alone");
        let mut host = Host::start(&folder, PLAIN);
        let mut client = host.submit(request(&prompt(salt, 2), tokens));
        assert!(host.turn_until(SOON, |_| client.poll().is_finished()));
        client.poll().tokens.clone()
    };
    let folder = Folder::new("others_together");
    let (mut host, _) = host_that_can_map(&folder, 12);
    let mut clients: Vec<_> = (0..4).map(|salt| host.submit(request(&prompt(salt, 2), 60))).collect();
    assert!(host.turn_until(SOON, |_| clients.iter_mut().all(|client| client.poll().is_finished())));
    for (salt, client) in clients.iter_mut().enumerate() {
        assert!(is_full(client.poll(), 60), "chat {salt} fits once the others are done");
        assert_eq!(client.poll().tokens, alone(salt as u32, 60), "chat {salt}");
    }
}

#[test]
fn a_waiting_prompt_starts_when_the_other_program_closes() {
    let folder = Folder::new("memory_returns");
    let (mut host, most) = host_that_can_map(&folder, 8);
    let mut running = host.submit(request(&prompt(1, 2), 40));
    assert!(host.turn_until(SOON, |_| !running.poll().tokens.is_empty()));
    let mut waiting = host.submit(request(&prompt(2, 20), 5));
    (0..5).for_each(|_| host.turn());
    assert!(waiting.poll().tokens.is_empty() && !waiting.poll().is_finished(), "it waits for the running chat");
    most.store(TOTAL, Ordering::Relaxed);
    assert!(host.turn_until(SOON, |_| waiting.poll().is_finished()));
    assert!(is_full(waiting.poll(), 5));
}

#[test]
fn a_prompt_that_waits_for_memory_costs_nobody_a_cached_prompt() {
    let folder = Folder::new("refused_waiter");
    let mut host = Host::start(&folder, Setup { kv_blocks: TOTAL, ..PLAIN });
    let (memory, _) = Lent::up_to(24);
    let asked = memory.asked();
    let kv = host.serve.engine_mut().kv_mut();
    *kv = PagedKvManager::new(kv.config(), TOTAL).expect("pool").backed_by(Box::new(memory));
    host.ask(&prompt(1, 10), 1);
    let mut running = host.submit(request(&prompt(2, 2), 160));
    assert!(host.turn_until(SOON, |_| !running.poll().tokens.is_empty()));
    let mut waiting = host.submit(request(&prompt(3, 25), 5));
    host.turn();
    let cached = host.serve.engine_mut().kv_mut().cached_blocks();
    let before = asked.load(Ordering::Relaxed);
    (0..100).for_each(|_| host.turn());
    assert!(!running.poll().is_finished() && !waiting.poll().is_finished());
    assert!(cached >= 10, "{cached} blocks are cached");
    assert_eq!(host.serve.engine_mut().kv_mut().cached_blocks(), cached);
    assert!(asked.load(Ordering::Relaxed) <= before + 2, "{} tries", asked.load(Ordering::Relaxed) - before);
}

#[test]
fn an_old_refusal_ends_nobody_once_the_memory_is_free() {
    let folder = Folder::new("old_refusal");
    let (mut host, most) = host_that_can_map(&folder, 8);
    let mut first = host.submit(request(&prompt(1, 20), 5));
    assert!(host.turn_until(SOON, |_| first.poll().is_finished()));
    assert!(is_told_why(first.poll()));
    most.store(TOTAL, Ordering::Relaxed);
    let mut second = host.submit(request(&prompt(2, 20), 5));
    host.serve.drain_commands(&host.inbox);
    host.serve.end_requests_that_cannot_grow();
    assert!(!second.poll().is_finished(), "{:?}", second.finish);
    assert!(host.turn_until(SOON, |_| second.poll().is_finished()));
    assert!(is_full(second.poll(), 5));
}

fn folder_with_a_saved_prompt(name: &str, saved: &[u32]) -> Folder {
    let folder = Folder::new(name);
    let mut host = Host::start(&folder, PLAIN);
    host.ask(saved, 1);
    host.settle();
    folder
}

#[test]
fn a_saved_prompt_is_loaded_in_place_of_cached_text_when_the_memory_cannot_grow() {
    let saved = prompt(1, 40);
    let folder = folder_with_a_saved_prompt("refused_restore", &saved);
    let (mut host, _) = host_that_can_map(&folder, 48);
    host.ask(&prompt(2, 40), 1);
    host.ask(&saved, 1);
    assert_eq!(host.restored(), 40);
}

#[test]
fn an_old_refusal_keeps_no_saved_prompt_on_the_drive() {
    let saved = prompt(1, 40);
    let folder = folder_with_a_saved_prompt("restore_after_refusal", &saved);
    let (mut host, most) = host_that_can_map(&folder, 8);
    let mut refused = host.submit(request(&prompt(2, 20), 5));
    assert!(host.turn_until(SOON, |_| refused.poll().is_finished()));
    assert!(is_told_why(refused.poll()));
    most.store(TOTAL, Ordering::Relaxed);
    wait_out_the_pause(host.serve.engine_mut().kv_mut());
    host.ask(&saved, 1);
    assert_eq!(host.restored(), 40);
}
