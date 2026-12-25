use std::fs::{self, File};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use crate::kv_cache::KV_BLOCK_SIZE;
use crate::prefix_store::fakes::{
    BLOCK_BYTES, Client, Folder, Host, PLAIN, ReadOnly, Setup, prompt, request, request_with_schema,
    text_of,
};
use crate::prefix_store::format::head_bytes;
use crate::json::parse_json;
use crate::server::http::{CompletionRequest, EngineCommand};

const SOON: Duration = Duration::from_secs(4);

fn save_prompts(folder: &Folder, prompts: &[Vec<u32>], new_tokens: usize) -> Vec<Vec<u32>> {
    save_prompts_with(PLAIN, folder, prompts, new_tokens)
}

fn save_prompts_with(setup: Setup, folder: &Folder, prompts: &[Vec<u32>], new_tokens: usize) -> Vec<Vec<u32>> {
    let mut host = Host::start(folder, setup);
    let ask = |prompt: &Vec<u32>| {
        let answer = host.ask(prompt, new_tokens);
        host.settle();
        answer
    };
    prompts.iter().map(ask).collect()
}

fn salted_prompts(count: u32, blocks: usize) -> Vec<Vec<u32>> {
    (1..=count).map(|salt| prompt(salt, blocks)).collect()
}

#[test]
fn a_restarted_loop_restores_a_prompt_and_gives_the_same_answer() {
    let folder = Folder::new("restart");
    let prompts = salted_prompts(1, 40);
    let expected = save_prompts(&folder, &prompts, 20);

    let mut host = Host::start(&folder, PLAIN);
    let answer = host.ask(&prompts[0], 20);

    assert_eq!(answer, expected[0]);
    assert_eq!(host.restored(), 40);
    assert!(host.serve.counters().prefill_rows <= 16);
}

#[test]
fn every_held_client_is_answered_soon_when_the_disk_is_stuck() {
    let folder = Folder::new("stuck");
    let prompts = salted_prompts(6, 40);
    let expected = save_prompts(&folder, &prompts, 20);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);

    let mut clients: Vec<Client> = prompts.iter().map(|prompt| host.submit(request(prompt, 20))).collect();
    let answered = host.turn_until(SOON, |_| clients.iter_mut().all(|client| client.poll().is_finished()));

    let answers: Vec<_> = clients.iter().map(|client| client.tokens.clone()).collect();
    assert!(answered, "{:?}", answers.iter().map(Vec::len).collect::<Vec<_>>());
    assert_eq!(answers, expected);
    assert_eq!(host.restored(), 0);
}

#[test]
fn a_stuck_disk_holds_nobody_else_and_is_used_again_once_it_recovers() {
    let folder = Folder::new("recovers");
    let prompts = salted_prompts(3, 40);
    save_prompts(&folder, &prompts, 20);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);
    host.ask(&prompts[0], 20);

    let started = Instant::now();
    host.ask(&prompts[1], 20);
    let waited = started.elapsed();
    host.disk.set_stuck(false);
    host.turn_until(Duration::from_millis(100), |_| false);
    host.ask(&prompts[2], 20);

    assert!(waited < Duration::from_millis(500), "{waited:?}");
    assert_eq!(host.restored(), 40);
}

#[test]
fn every_finished_read_is_taken_in_the_next_step() {
    let folder = Folder::new("steps");
    let prompts = salted_prompts(1, 64);
    save_prompts(&folder, &prompts, 1);
    let mut host = Host::start(&folder, PLAIN);
    let _client = host.submit(request(&prompts[0], 1));

    for _ in 0..3 {
        host.turn();
        std::thread::sleep(Duration::from_millis(100));
    }

    assert_eq!(host.restored(), 64);
}

#[test]
fn time_spent_held_counts_towards_the_deadline() {
    let folder = Folder::new("deadline");
    let prompts = salted_prompts(1, 40);
    save_prompts(&folder, &prompts, 1);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);
    host.serve.engine_mut().delay = Duration::from_millis(5);
    let deadline = Duration::from_millis(2500);

    let started = Instant::now();
    let limited = request(&prompts[0], 1300);
    let mut client = host.submit(CompletionRequest { deadline_ms: Some(2500), ..limited });
    host.turn_until(SOON * 2, |_| client.poll().is_finished());

    assert_eq!(client.finish.as_deref(), Some("deadline"));
    assert!(started.elapsed() < deadline + Duration::from_millis(500), "{:?}", started.elapsed());
    assert!(!client.tokens.is_empty());
}

#[test]
fn a_short_deadline_is_not_spent_waiting_for_the_disk() {
    let folder = Folder::new("short_deadline");
    let prompts = salted_prompts(1, 40);
    let expected = save_prompts(&folder, &prompts, 20);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);

    let started = Instant::now();
    let limited = request(&prompts[0], 20);
    let mut client = host.submit(CompletionRequest { deadline_ms: Some(1000), ..limited });
    host.finish(&mut client);

    assert_eq!(client.tokens, expected[0]);
    assert!(started.elapsed() < Duration::from_secs(1), "{:?}", started.elapsed());
}

fn visits_in_half_a_second(host: &mut Host) -> usize {
    let before = host.serve.engine().visits;
    let commands = host.commands.clone();
    let stop = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        commands.send(EngineCommand::Shutdown).expect("the loop is alive");
    });
    host.serve.run(&host.inbox).expect("a clean end");
    stop.join().expect("the stopping thread");
    host.serve.engine().visits - before
}

#[test]
fn a_loop_waits_while_a_restore_holds_the_blocks_a_queued_request_needs() {
    let folder = Folder::new("queued");
    let saved = prompt(1, 40);
    save_prompts(&folder, std::slice::from_ref(&saved), 1);
    let mut host = Host::start(&folder, Setup { kv_blocks: 48, ..PLAIN });
    host.disk.set_stuck(true);
    let _held = host.submit(request(&saved, 1));
    let mut queued = host.submit(request(&prompt(2, 40), 1));

    let visits = visits_in_half_a_second(&mut host);

    assert!(host.disk.reads_started() > 0);
    assert!(matches!(queued.poll().replied, Some(Ok(_))) && queued.tokens.is_empty());
    assert!(visits < 2000, "{visits} visits");
}

#[test]
fn an_idle_loop_sleeps_while_every_buffer_is_stuck() {
    let folder = Folder::new("idle");
    let prompts = salted_prompts(2, 40);
    save_prompts(&folder, &prompts[..1], 1);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);
    host.ask(&prompts[0], 1);
    host.ask(&prompts[1], 1);
    assert!(!host.keeper().is_settled(), "a save waits for a buffer");

    let visits = visits_in_half_a_second(&mut host);

    assert!(visits < 1000, "{visits} visits");
}

#[test]
fn a_client_that_leaves_while_held_costs_nothing_and_disturbs_nobody() {
    check_clients_that_leave("leaves", PLAIN);
}

#[test]
fn a_client_that_leaves_while_the_cache_of_the_draft_model_loads_disturbs_nobody() {
    let counters = check_clients_that_leave("leaves_drafter", DRAFTED).serve.counters();
    assert!(counters.accepted_rows > 0);
    assert_eq!(counters.failed_drafts, 0);
}

fn check_clients_that_leave(folder: &str, setup: Setup) -> Host {
    let folder = Folder::new(folder);
    let prompts = salted_prompts(3, 40);
    let expected = save_prompts_with(setup, &folder, &prompts, 20);
    let mut host = Host::start(&folder, setup);
    host.disk.set_stuck(true);
    let gone: Vec<Client> = prompts[..2].iter().map(|prompt| host.submit(request(prompt, 200))).collect();
    let mut stays = host.submit(request(&prompts[2], 20));
    host.turn();

    drop(gone);
    host.disk.set_stuck(false);
    host.finish(&mut stays);
    host.settle();

    assert_eq!(stays.tokens, expected[2]);
    let health = host.serve.health();
    assert_eq!((health.active, health.queued, health.active_kv_blocks), (0, 0, 0));
    assert!(host.serve.counters().decode_rows <= 20, "nothing was generated for the clients that left");
    assert!(host.restored() >= 40, "the prompt of the client that stayed came from disk");
    host
}

fn busy_beside_a_held_prompt(folder: &str, kv_blocks: usize) -> (Host, Client, Client) {
    let folder = Folder::new(folder);
    let saved = prompt(1, 40);
    save_prompts(&folder, std::slice::from_ref(&saved), 1);
    let mut host = Host::start(&folder, Setup { kv_blocks, ..PLAIN });
    host.disk.set_stuck(true);
    host.serve.engine_mut().delay = Duration::from_millis(2);
    let mut busy = host.submit(request(&prompt(2, 4), 100));
    host.turn_until(SOON, |_| !busy.poll().tokens.is_empty());

    let mut held = host.submit(request(&saved, 1));
    let finished = host.turn_until(Duration::from_millis(1500), |_| {
        held.poll();
        busy.poll().is_finished()
    });

    assert!(finished, "the running request stopped at {} tokens", busy.tokens.len());
    (host, busy, held)
}

#[test]
fn a_restore_that_would_leave_no_spare_block_never_starts() {
    let (host, busy, _held) = busy_beside_a_held_prompt("no_spare", 46);
    assert_eq!(busy.tokens.len(), 100);
    assert_eq!(host.disk.reads_started(), 0);

    let (mut host, busy, mut held) = busy_beside_a_held_prompt("no_room", 45);
    assert_eq!(busy.tokens.len(), 100);
    assert_eq!(host.disk.reads_started(), 0);
    assert_eq!(host.serve.counters().prefill_rows, 65, "the running request was never pushed out");
    host.disk.set_stuck(false);
    host.finish(&mut held);
    assert_eq!(held.tokens.len(), 1);
}

#[test]
fn a_restore_gives_way_when_a_running_request_needs_its_blocks() {
    let (host, busy, held) = busy_beside_a_held_prompt("gives_way", 48);

    assert_eq!(busy.tokens.len(), 100);
    assert!(host.disk.reads_started() > 0);
    assert!(held.replied.is_some(), "the restore ended early");
    assert_eq!(host.serve.counters().prefill_rows, 65, "the running request was never pushed out");
}

#[test]
fn saved_prompts_that_arrive_together_are_all_answered_when_only_one_fits() {
    for (name, blocks, max_tokens) in [("both_long", [87, 87], 256), ("long_answer", [12, 87], 1800)] {
        let folder = Folder::new(name);
        let prompts = [prompt(1, blocks[0]), prompt(2, blocks[1])];
        save_prompts(&folder, &prompts, 1);
        let room = Setup { kv_blocks: 128, ..PLAIN };
        let mut host = Host::start(&folder, room);
        host.disk.set_delay(Duration::from_millis(5));

        let limits = [max_tokens, 256];
        let mut clients = [0, 1].map(|i| host.submit(request(&prompts[i], limits[i])));
        clients.iter_mut().for_each(|client| host.finish(client));

        assert_eq!(clients.map(|client| client.tokens.len()), limits, "{name}");
        assert_eq!(host.restored(), blocks[0] as u64, "{name}: the first is restored, the second is read");
    }
}

#[test]
fn a_held_prompt_that_runs_out_of_time_is_queued_and_not_refused() {
    let folder = Folder::new("overdue");
    let prompts = [prompt(1, 87), prompt(2, 87)];
    save_prompts(&folder, &prompts, 1);
    let mut host = Host::start(&folder, Setup { kv_blocks: 128, ..PLAIN });
    host.disk.set_stuck(true);

    let mut first = host.submit(request(&prompts[0], 256));
    let mut hurried = host.submit(CompletionRequest { deadline_ms: Some(1000), ..request(&prompts[1], 1) });
    host.finish(&mut hurried);
    host.finish(&mut first);

    assert_eq!((hurried.tokens.len(), first.tokens.len()), (1, 256));
}

fn stored_segments(count: u64) -> u64 {
    count * (head_bytes(PLAIN.segment_blocks) + PLAIN.segment_blocks * BLOCK_BYTES) as u64
}

fn restored_after_restart(folder: &Folder, prompt: &[u32]) -> u64 {
    let mut host = Host::start(folder, PLAIN);
    host.ask(prompt, 1);
    host.restored()
}

fn set_age(path: &Path, age: Duration) {
    let file = File::options().write(true).open(path).expect("open");
    file.set_modified(SystemTime::now() - age).expect("set time");
}

#[test]
fn a_prompt_larger_than_the_limit_keeps_its_first_part() {
    let folder = Folder::new("too_large");
    let long = prompt(1, 100);
    let mut host = Host::start(&folder, Setup { limit_bytes: stored_segments(6) + 100, ..PLAIN });
    host.ask(&long, 1);
    host.settle();
    drop(host);

    assert_eq!(folder.bytes(), stored_segments(6));
    assert_eq!(restored_after_restart(&folder, &long), 48);
}

#[test]
fn an_older_prompt_loses_its_end_first() {
    let folder = Folder::new("tail_first");
    let prompts = salted_prompts(2, 40);
    let mut host = Host::start(&folder, Setup { limit_bytes: stored_segments(8), ..PLAIN });
    for prompt in &prompts {
        host.ask(prompt, 1);
        host.settle();
    }
    drop(host);

    assert_eq!(restored_after_restart(&folder, &prompts[1]), 40);
    assert_eq!(restored_after_restart(&folder, &prompts[0]), 24);
}

#[test]
fn a_prompt_whose_end_was_used_last_still_loses_its_end_first() {
    let folder = Folder::new("old_head");
    let long = prompt(1, 40);
    save_prompts(&folder, std::slice::from_ref(&long), 1);
    for path in folder.files() {
        let name = path.file_name().expect("name").to_string_lossy().into_owned();
        let first: u64 = name.rsplit('-').nth(1).expect("first block").parse().expect("number");
        set_age(&path, Duration::from_secs(1000 - first));
    }

    let mut host = Host::start(&folder, Setup { limit_bytes: stored_segments(5), ..PLAIN });
    host.ask(&prompt(2, 16), 1);
    host.settle();
    drop(host);

    assert_eq!(restored_after_restart(&folder, &long), 24);
}

#[test]
fn a_longer_prompt_replaces_the_short_end_of_the_saved_one() {
    let folder = Folder::new("longer");
    let long = prompt(1, 14);
    let mut host = Host::start(&folder, PLAIN);
    host.ask(&long[..10 * KV_BLOCK_SIZE + 1], 1);
    host.settle();
    assert_eq!(folder.files().len(), 2);
    host.ask(&long, 1);
    host.settle();
    drop(host);

    assert_eq!(folder.files().len(), 2, "the short end was replaced");
    assert_eq!(restored_after_restart(&folder, &long), 14);
}

#[test]
fn a_request_that_expires_in_the_queue_leaves_the_saved_end_alone() {
    let folder = Folder::new("expires");
    let long = prompt(1, 14);
    let short = &long[..10 * KV_BLOCK_SIZE + 1];
    let mut host = Host::start(&folder, PLAIN);
    host.ask(short, 1);
    host.settle();
    let saved = folder.files();

    let mut late = host.submit(CompletionRequest { deadline_ms: Some(1), ..request(&long, 1) });
    host.serve.drain_commands(&host.inbox);
    std::thread::sleep(Duration::from_millis(20));
    host.turn();
    assert_eq!(late.poll().finish.as_deref(), Some("deadline"));
    host.settle();
    drop(host);

    assert_eq!(folder.files(), saved);
    assert_eq!(restored_after_restart(&folder, short), 10);
}

#[test]
fn a_smaller_limit_is_enforced_when_the_server_starts() {
    let folder = Folder::new("smaller_limit");
    let long = prompt(1, 40);
    save_prompts(&folder, std::slice::from_ref(&long), 1);

    let host = Host::start(&folder, Setup { limit_bytes: stored_segments(3), ..PLAIN });

    assert_eq!(folder.bytes(), stored_segments(3));
    assert_eq!(host.keeper().stored_bytes(), folder.bytes());
    drop(host);
    assert_eq!(restored_after_restart(&folder, &long), 24);
}

#[test]
fn prompts_unused_for_a_month_are_deleted_when_the_server_starts() {
    const DAY: Duration = Duration::from_secs(24 * 3600);
    let folder = Folder::new("month");
    let prompts = salted_prompts(3, 40);
    let mut saved: Vec<Vec<PathBuf>> = Vec::new();
    for prompt in &prompts {
        save_prompts(&folder, std::slice::from_ref(prompt), 1);
        let known = saved.concat();
        saved.push(folder.files().into_iter().filter(|path| !known.contains(path)).collect());
    }
    saved[0].iter().for_each(|path| set_age(path, 31 * DAY));
    saved[1].iter().for_each(|path| set_age(path, 29 * DAY));
    let is_end = |path: &&PathBuf| path.to_string_lossy().ends_with("-32-8.kv");
    saved[2].iter().filter(|path| !is_end(path)).for_each(|path| set_age(path, 31 * DAY));

    drop(Host::start(&folder, PLAIN));

    let left = |paths: &[PathBuf]| paths.iter().filter(|path| path.exists()).count();
    assert_eq!(saved.iter().map(|paths| left(paths)).collect::<Vec<_>>(), [0, 5, 5]);
}

#[test]
fn a_prompt_served_from_memory_counts_as_used() {
    let folder = Folder::new("from_memory");
    let long = prompt(1, 40);
    let mut host = Host::start(&folder, PLAIN);
    host.ask(&long, 1);
    host.settle();
    folder.files().iter().for_each(|path| set_age(path, Duration::from_secs(31 * 24 * 3600)));

    host.ask(&long, 1);
    host.settle();
    assert_eq!(host.restored(), 0);
    drop(host);

    assert_eq!(restored_after_restart(&folder, &long), 40);
}

#[test]
fn a_file_that_cannot_be_read_for_now_is_kept_when_the_server_starts() {
    let folder = Folder::new("locked");
    let long = prompt(1, 16);
    save_prompts(&folder, std::slice::from_ref(&long), 1);
    let scanners: Vec<File> = folder.files().iter().map(|path| File::open(path).expect("open")).collect();
    scanners.iter().for_each(|file| file.lock().expect("lock"));

    let host = Host::start(&folder, PLAIN);

    assert_eq!(folder.files().len(), 2);
    assert_eq!(host.keeper().stored_bytes(), folder.bytes());
    drop((host, scanners));
    assert_eq!(restored_after_restart(&folder, &long), 16);
}

#[test]
fn a_file_that_cannot_be_deleted_still_counts_towards_the_limit() {
    let folder = Folder::new("undeletable");
    let mut host = Host::start(&folder, Setup { limit_bytes: stored_segments(4), ..PLAIN });
    host.ask(&prompt(1, 16), 1);
    host.settle();
    let without_delete = 0x3;
    let open = |path: &PathBuf| File::options().read(true).share_mode(without_delete).open(path).expect("open");
    let scanners: Vec<File> = folder.files().iter().map(open).collect();

    for salt in 2..5 {
        host.ask(&prompt(salt, 16), 1);
        host.settle();
        assert_eq!(host.keeper().stored_bytes(), folder.bytes());
    }

    drop(scanners);
    assert!(folder.bytes() <= stored_segments(6), "{} bytes", folder.bytes());
}

#[test]
fn a_saved_file_that_cannot_be_read_for_now_still_counts_towards_the_limit() {
    let folder = Folder::new("unreadable");
    let long = prompt(1, 16);
    let expected = save_prompts(&folder, std::slice::from_ref(&long), 1);
    let mut host = Host::start(&folder, PLAIN);
    let scanners: Vec<File> = folder.files().iter().map(|path| File::open(path).expect("open")).collect();
    scanners.iter().for_each(|file| file.lock().expect("lock"));

    let answer = host.ask(&long, 1);

    assert_eq!(answer, expected[0]);
    assert!(host.keeper().counters().refused_files > 0);
    assert_eq!(host.keeper().stored_bytes(), folder.bytes());
}

#[test]
fn a_folder_that_turns_read_only_still_restores_and_never_stops_the_server() {
    let folder = Folder::new("read_only");
    let prompts = salted_prompts(2, 40);
    let expected = save_prompts(&folder, &prompts[..1], 20);
    let mut host = Host::start(&folder, PLAIN);
    let _read_only = ReadOnly::new(&folder.0);

    let restored = host.ask(&prompts[0], 20);
    let other = host.ask(&prompts[1], 20);
    host.settle();

    assert_eq!(restored, expected[0]);
    assert_eq!(host.restored(), 40);
    assert_eq!(other.len(), 20);
    assert!(host.keeper().counters().failed_writes > 0);
    assert_eq!(host.keeper().stored_bytes(), folder.bytes());
}

#[test]
fn a_restored_prompt_still_follows_its_grammar() {
    let folder = Folder::new("grammar");
    let saved = prompt(1, 40);
    save_prompts(&folder, std::slice::from_ref(&saved), 1);
    let schema = r#"{"type":"array","items":{"type":"boolean"},"minItems":5,"maxItems":9}"#;
    let ask = |folder: &Folder| {
        let mut host = Host::start(folder, PLAIN);
        let mut client = host.submit(request_with_schema(&saved, 60, schema));
        assert!(host.turn_until(SOON, |_| client.poll().is_finished()));
        (client.text, client.finish, host.restored())
    };

    let (text, finish, restored) = ask(&folder);

    assert_eq!(restored, 40);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(parse_json(&text).is_ok_and(|json| json.as_array().is_some_and(|items| items.len() >= 5)), "{text}");
    assert_eq!(text, ask(&Folder::new("grammar_alone")).0);
}

#[test]
fn held_requests_with_costly_grammars_do_not_all_start_in_one_step() {
    let folder = Folder::new("costly");
    let prompts = salted_prompts(24, 20);
    save_prompts(&folder, &prompts, 1);
    let mut host = Host::start(&folder, PLAIN);
    host.disk.set_stuck(true);
    let same = vec![r##"{"$ref":"#/$defs/flags"}"##; 49_000].join(",");
    let flags = r#"{"type":"array","items":{"type":"boolean"},"maxItems":4}"#;
    let wide = format!(r#"{{"$defs":{{"flags":{flags}}},"anyOf":[{same}]}}"#);
    let costly = request_with_schema(&prompts[0], 60, &wide);
    let ask = |prompt: &Vec<u32>| host.submit(CompletionRequest { prompt: Some(text_of(prompt)), ..costly.clone() });
    let mut clients: Vec<Client> = prompts.iter().map(ask).collect();

    let mut answered = vec![0];
    host.turn_until(SOON, |_| {
        answered.push(clients.iter_mut().filter_map(|client| client.poll().replied.as_ref()).count());
        clients.iter().all(Client::is_finished)
    });

    answered.dedup();
    assert!(clients.iter().all(|client| client.finish.as_deref() == Some("stop")), "every grammar is valid");
    assert!(answered.len() > 3, "{answered:?}");
}

const DRAFTED: Setup = Setup { drafter: 1, ..PLAIN };

fn save_beside_drafter(folder: &Folder, prompt: &[u32]) -> Vec<u32> {
    let mut host = Host::start(folder, DRAFTED);
    let answer = host.ask(prompt, 48);
    host.settle();
    answer
}

fn damage_every_file(folder: &Folder, change: impl Fn(&mut Vec<u8>)) {
    for path in folder.files() {
        let mut bytes = fs::read(&path).expect("read");
        change(&mut bytes);
        fs::write(&path, bytes).expect("write");
    }
}

#[test]
fn a_restarted_loop_restores_what_the_draft_model_knew_about_a_prompt() {
    let folder = Folder::new("beside_drafter");
    let saved = prompt(1, 40);
    let expected = save_beside_drafter(&folder, &saved);

    let mut host = Host::start(&folder, DRAFTED);
    let from_disk = host.ask(&saved, 48);
    let counters = host.serve.counters();

    assert_eq!(from_disk, expected);
    assert_eq!(host.restored(), 40);
    assert!(counters.prefill_rows <= 16, "{} rows were read again", counters.prefill_rows);
    assert!(host.serve.engine().drafted_blocks > 0);
    assert_eq!(counters.failed_drafts, 0, "the draft model knows the restored text");
    assert_eq!(counters.accepted_rows, counters.drafted_rows);
}

#[test]
fn prompts_saved_beside_another_draft_model_are_read_again_and_kept() {
    let folder = Folder::new("other_drafter");
    let saved = prompt(1, 40);
    let expected = save_beside_drafter(&folder, &saved);
    let files = folder.files().len();

    for drafter in [0, 2] {
        let mut host = Host::start(&folder, Setup { drafter, ..PLAIN });
        assert_eq!(host.keeper().counters().files_of_other_settings, files as u64);
        let answer = host.ask(&saved, 48);

        assert_eq!(answer, expected, "draft model {drafter}");
        assert_eq!((host.restored(), host.serve.counters().failed_drafts), (0, 0));
        drop(host);
        assert!(folder.files().len() >= files);
    }
    let mut host = Host::start(&folder, DRAFTED);
    host.ask(&saved, 1);
    assert_eq!(host.restored(), 40);
}

#[test]
fn damage_in_the_part_of_the_draft_model_is_noticed_and_the_text_is_read_again() {
    let folder = Folder::new("damaged_drafter");
    let saved = prompt(1, 40);
    let expected = save_beside_drafter(&folder, &saved);
    damage_every_file(&folder, |bytes| *bytes.last_mut().expect("a payload") ^= 1);

    let mut host = Host::start(&folder, DRAFTED);
    let answer = host.ask(&saved, 48);

    assert_eq!(answer, expected);
    assert_eq!((host.restored(), host.serve.counters().failed_drafts), (0, 0));
    assert!(host.keeper().counters().refused_files > 0);
}

#[test]
fn files_cut_short_before_the_start_are_counted_and_the_text_is_read_again() {
    let folder = Folder::new("cut_drafter");
    let saved = prompt(1, 40);
    let expected = save_beside_drafter(&folder, &saved);
    let files = folder.files().len();
    damage_every_file(&folder, |bytes| bytes.truncate(bytes.len() - BLOCK_BYTES));

    let mut host = Host::start(&folder, DRAFTED);

    assert_eq!(host.keeper().counters().refused_files, files as u64);
    assert_eq!(host.ask(&saved, 48), expected);
    assert_eq!((host.restored(), host.serve.counters().failed_drafts), (0, 0));
}
