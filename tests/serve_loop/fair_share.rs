use super::*;

fn alone(prompt: &str, max_tokens: usize) -> (String, String) {
    let mut h = harness(32, 8);
    let client = submit(&h.tx, request(prompt, max_tokens));
    drain(&mut h, vec![client], 600).remove(0)
}

#[test]
fn a_request_that_made_room_for_another_still_gives_the_same_text() {
    let short_prompt = "t20".repeat(240);
    let mut h = harness(32, 8);
    let long = submit(&h.tx, request("t10t11", 480));
    h.serve.drain_commands(&h.rx);
    while h.serve.engine().kv().active_blocks() < 24 {
        h.serve.step();
    }

    let short = submit(&h.tx, request(&short_prompt, 8));
    h.serve.drain_commands(&h.rx);
    let reply = short.reply.try_recv().expect("reply");
    assert!(reply.is_ok(), "{reply:?}");
    for _ in 0..12 {
        h.serve.step();
    }
    assert_eq!(collect(&short), alone(&short_prompt, 8));
    assert_eq!(h.serve.batcher_stats().preemptions, 1);
    assert_eq!(drain(&mut h, vec![long], 600), [alone("t10t11", 480)]);
}
