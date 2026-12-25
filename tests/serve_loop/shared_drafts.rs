use super::*;

const PROMPTS: [&str; 9] = [
    "t10 t11 t12", "t20 t21 t22", "t30 t31", "t40 t41 t42 t43", "t15 t16 t17", "t25 t26 t27", "t35 t36", "t12 t22 t32", "t45 t46 t47",
];

struct Run {
    texts: Vec<(String, String)>,
    draft_passes: Vec<usize>,
    drafted_together: Vec<usize>,
    steps: u64,
    cost: f32,
}

fn run(users: usize, blocks: usize, set_up: impl FnOnce(&mut FakeEngine)) -> Run {
    let mut h = drafting_harness(blocks, 16, DraftConfig::STANDARD);
    h.serve.engine_mut().shares_drafts = true;
    set_up(h.serve.engine_mut());
    let clients = PROMPTS[..users].iter().map(|prompt| submit(&h.tx, request(prompt, 200))).collect();
    let texts = drain(&mut h, clients, 4000);
    assert_eq!(h.serve.engine().kv().active_blocks(), 0);
    let engine = h.serve.engine();
    Run {
        texts,
        draft_passes: engine.draft_passes.clone(),
        drafted_together: engine.drafted_by_seq.values().copied().collect(),
        steps: h.serve.counters().steps,
        cost: engine.spent,
    }
}

#[test]
fn users_who_share_a_draft_pass_get_the_text_they_get_without_drafts() {
    for users in 1..=9 {
        let plain = run(users, 256, |_| {});
        assert!(plain.draft_passes.is_empty());
        for right_guesses in [0, 1, 3, 6, 15] {
            let shared = run(users, 256, |engine| {
                engine.drafter_is_right = Some(true);
                engine.right_guesses = Some(right_guesses);
            });
            assert_eq!(shared.texts, plain.texts, "{users} users, {right_guesses} right guesses");
        }
    }
}

#[test]
fn right_drafts_of_a_shared_pass_save_steps_for_every_user() {
    for users in 2..=4 {
        let plain = run(users, 256, |_| {});
        let shared = run(users, 256, |engine| {
            engine.drafter_is_right = Some(true);
            engine.right_guesses = Some(7);
        });
        assert!(shared.draft_passes.contains(&users), "{users} users never shared a pass");
        assert!(shared.steps * 3 < plain.steps, "{users} users: {} steps against {}", shared.steps, plain.steps);
        assert!(shared.cost * 1.5 < plain.cost, "{users} users: {} against {}", shared.cost, plain.cost);
        let every_round = shared.steps as usize * 7 * 3 / 4;
        assert!(shared.drafted_together.iter().all(|&rows| rows >= every_round), "{:?} in {} steps", shared.drafted_together, shared.steps);
    }
}

#[test]
fn eight_users_share_two_draft_passes() {
    let plain = run(8, 256, |_| {});
    let shared = run(8, 256, |engine| (engine.drafter_is_right, engine.right_guesses) = (Some(true), Some(7)));
    assert!(shared.draft_passes.iter().filter(|&&users| users == 8).count() * 2 > shared.draft_passes.len());
    assert!(shared.steps * 2 < plain.steps, "{} steps against {}", shared.steps, plain.steps);
    assert!(shared.cost < plain.cost, "{} against {}", shared.cost, plain.cost);
}

#[test]
fn a_shared_drafter_that_misses_costs_next_to_nothing() {
    for users in 2..=8 {
        let plain = run(users, 256, |_| {});
        let shared = run(users, 256, |engine| engine.drafter_is_right = Some(false));
        assert_eq!(shared.texts, plain.texts);
        assert!(shared.draft_passes.contains(&users));
        assert!(shared.cost < plain.cost * 1.08, "{users} users: {} against {}", shared.cost, plain.cost);
    }
}

#[test]
fn a_failing_shared_drafter_costs_no_request_its_answer() {
    let plain = run(3, 256, |_| {});
    let failing = run(3, 256, |engine| (engine.drafter_is_right, engine.drafter_fails) = (Some(true), true));
    assert_eq!(failing.texts, plain.texts);
    assert!(!failing.draft_passes.is_empty());
}

#[test]
fn a_user_whose_draft_fails_leaves_the_drafts_of_the_others_alone() {
    let set_up = |engine: &mut FakeEngine| (engine.drafter_is_right, engine.right_guesses) = (Some(true), Some(7));
    let plain = run(3, 256, |_| {});
    let usual = run(3, 256, set_up).drafted_together.into_iter().min().unwrap();
    for unlucky in 0..3 {
        for is_refused in [false, true] {
            let run = run(3, 256, |engine| {
                set_up(engine);
                let seq = Some(unlucky as u64 + 1);
                if is_refused { engine.refuses = seq } else { engine.fails_for = seq }
            });
            assert_eq!(run.texts, plain.texts);
            let others = (0..3).filter(|&user| user != unlucky).map(|user| run.drafted_together[user]).min();
            assert!(others.unwrap() * 5 >= usual * 4, "{:?} against {usual}", run.drafted_together);
        }
    }
}

#[test]
fn shared_drafts_in_a_full_cache_keep_every_answer() {
    let plain = run(4, 256, |_| {});
    for blocks in [58, 54, 48, 40] {
        let shared = run(4, blocks, |engine| engine.drafter_is_right = Some(true));
        assert_eq!(shared.texts, plain.texts, "{blocks} blocks");
        assert!(shared.draft_passes.contains(&4), "{blocks} blocks: nobody drafted");
    }
}

#[test]
fn shared_drafts_never_take_a_request_past_its_token_limit() {
    let serve = |drafter_is_right: Option<bool>| {
        let mut h = drafting_harness(256, 8, DraftConfig::STANDARD);
        h.serve.engine_mut().shares_drafts = true;
        h.serve.engine_mut().drafter_is_right = drafter_is_right;
        let limited = PROMPTS.iter().zip([1, 2, 9, 40]);
        let clients = limited.map(|(prompt, limit)| submit(&h.tx, request(prompt, limit))).collect();
        drain(&mut h, clients, 2000)
    };
    assert_eq!(serve(Some(true)), serve(None));
}
