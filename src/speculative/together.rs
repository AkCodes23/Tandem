use super::choice::{Curve, Speculator};
use super::costs::{PassCosts, PassSize};
use crate::model::dflash::DraftBlock;

const SHARED_SIZES: [usize; 5] = [0, 1, 3, 7, 15];

pub struct Member<'a> {
    pub drafter: &'a mut Speculator,
    pub history: &'a [u32],
    pub budget: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SharedLimits {
    pub rows: usize,
    pub users_per_pass: usize,
}

pub fn propose_together(
    mut members: Vec<Member<'_>>,
    limits: SharedLimits,
    costs: &PassCosts,
    run_model: impl FnOnce(&[usize]) -> Vec<Option<DraftBlock>>,
) -> Vec<Vec<u32>> {
    let (users, room) = (members.len(), limits.rows);
    if users == 0 {
        return Vec::new();
    }
    let tokens: usize = members.iter().map(|member| member.history.len()).sum();
    let plain = PassSize { rows: users, sequence_tokens: tokens, row_tokens: tokens };
    let plain_cost = costs.pass(plain);
    let positions: Vec<usize> = members.iter().map(|member| member.history.len()).collect();
    let pass_at = |drafted: usize, pos: usize| costs.pass(plain.with_draft(drafted, pos));
    let pace = usual_pace(&members).unwrap_or(users as f32 / plain_cost);
    let marginal = |user: usize, drafted: usize| pace * (pass_at(drafted, positions[user]) - plain_cost);

    let mut curves: Vec<Curve> =
        members.iter_mut().map(|member| member.drafter.copied(member.history, member.budget.min(room))).collect();
    let mut sizes = share_rows_by_user(&curves, room, marginal);
    let total_pass = |sizes: &[usize]| {
        let drafted: usize = sizes.iter().sum();
        let extra_rt: usize = sizes.iter().zip(&positions).map(|(&s, &pos)| s * pos).sum();
        costs.pass(PassSize { rows: users + drafted, sequence_tokens: tokens, row_tokens: tokens + extra_rt })
    };
    let asking: Vec<usize> = (0..users)
        .filter(|&at| members[at].budget > 0 && !members[at].drafter.has_proven_copy_beating_model(&curves[at], sizes[at]))
        .collect();
    let copies: Vec<f32> = curves.iter().zip(&sizes).map(|(curve, &size)| curve.kept(size).unwrap_or(0.0)).collect();
    let copied = (users as f32 + copies.iter().sum::<f32>()) / total_pass(&sizes);
    let avg_asking_pos = if asking.is_empty() {
        tokens / users
    } else {
        asking.iter().map(|&at| positions[at]).sum::<usize>() / asking.len()
    };
    let blocks = costs.blocks_in_passes(asking.len(), limits.users_per_pass);
    let asking_pass = |drafted: usize| pass_at(drafted, avg_asking_pos);
    let runs = !asking.is_empty() && room > 0 && model_is_due(&mut members, &copies, copied, room, blocks, asking_pass);
    if runs {
        for (&at, block) in asking.iter().zip(run_model(&asking)) {
            if let Some(block) = block {
                let modelled = members[at].drafter.modelled(block, members[at].budget.min(room));
                if modelled.is_surer_than(&curves[at], sizes[at]) {
                    curves[at] = modelled;
                }
            }
        }
        sizes = share_rows_by_user(&curves, room, marginal);
    }

    let cost = if runs { blocks } else { 0.0 } + total_pass(&sizes);
    let kept: Vec<f32> = curves.iter().zip(&sizes).map(|(curve, &size)| 1.0 + curve.kept(size).unwrap_or(0.0)).collect();
    let everyone: f32 = kept.iter().sum();
    let rounds = members.into_iter().zip(curves).zip(sizes.into_iter().zip(kept));
    rounds
        .map(|((member, curve), (size, kept))| member.drafter.begin_shared_round(curve, size, everyone - kept, cost))
        .collect()
}

fn usual_pace(members: &[Member<'_>]) -> Option<f32> {
    let known: Vec<f32> = members.iter().filter_map(|member| member.drafter.known_pace()).collect();
    (!known.is_empty()).then(|| known.iter().sum::<f32>() / known.len() as f32)
}

fn model_is_due(
    members: &mut [Member<'_>],
    copies: &[f32],
    copied: f32,
    room: usize,
    blocks: f32,
    pass: impl Fn(usize) -> f32,
) -> bool {
    let asks = |member: &Member<'_>| if member.budget > 0 { 1.0 } else { 0.0 };
    let wanted: f32 = members.iter().map(|member| asks(member) * member.drafter.usual_tokens()).sum();
    let fits = (room as f32 / wanted.max(1.0)).min(1.0).sqrt();
    let modelled = members.iter().map(|member| asks(member) * member.drafter.usual_kept() * fits);
    let kept: f32 = modelled.zip(copies).map(|(modelled, &copy)| modelled.max(copy)).sum();
    let drafted = (members.len() as f32 + kept) / (blocks + pass(room.min(wanted.round() as usize)));
    if drafted > copied {
        members.iter_mut().for_each(|member| member.drafter.stop_waiting());
        return true;
    }
    let is_due = members.iter_mut().fold(false, |is_due, member| member.drafter.waits_too_long() || is_due);
    if is_due {
        members.iter_mut().for_each(|member| member.drafter.wait_longer());
    }
    is_due
}

#[cfg(test)]
fn share_rows(curves: &[Curve], room: usize, price: impl Fn(usize) -> f32) -> Vec<usize> {
    share_rows_by_user(curves, room, |_, size| price(size))
}

fn share_rows_by_user(curves: &[Curve], room: usize, marginal_cost: impl Fn(usize, usize) -> f32) -> Vec<usize> {
    let users = curves.len();
    if users == 0 {
        return Vec::new();
    }
    let stride = room + 1;
    let mut dp = vec![f32::NEG_INFINITY; stride];
    dp[0] = 0.0;
    let mut next = vec![f32::NEG_INFINITY; stride];
    let mut choice = vec![0usize; users * stride];
    for (user, curve) in curves.iter().enumerate() {
        next.fill(f32::NEG_INFINITY);
        let row_offset = user * stride;
        for used in 0..=room {
            let value = dp[used];
            if !value.is_finite() {
                continue;
            }
            for size in SHARED_SIZES {
                let total = used + size;
                if total > room {
                    break;
                }
                let Some(kept) = curve.kept(size) else { break };
                let candidate = value + kept - marginal_cost(user, size);
                if candidate > next[total] {
                    next[total] = candidate;
                    choice[row_offset + total] = size;
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    let best_used = (0..=room)
        .filter(|&used| dp[used].is_finite())
        .max_by(|&a, &b| dp[a].total_cmp(&dp[b]))
        .unwrap_or(0);
    let mut sizes = vec![0usize; users];
    let mut rem = best_used;
    for user in (0..users).rev() {
        let size = choice[user * stride + rem];
        sizes[user] = size;
        rem -= size;
    }
    sizes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::DraftConfig;

    fn drafter() -> Speculator {
        Speculator::new(DraftConfig::STANDARD, false, true)
    }

    fn block(chance: f32) -> DraftBlock {
        DraftBlock { tokens: (900..915).collect(), chances: vec![chance; 15] }
    }

    fn curve(chance: f32) -> Curve {
        drafter().modelled(block(chance), 15)
    }

    fn fresh_text(user: usize) -> Vec<u32> {
        (0..50).map(|at| (user * 100 + at) as u32).collect()
    }

    fn drafts(chances: &[f32], budgets: &[usize], room: usize) -> Vec<usize> {
        let texts: Vec<Vec<u32>> = (0..chances.len()).map(fresh_text).collect();
        let mut drafters: Vec<Speculator> = chances.iter().map(|_| drafter()).collect();
        let members = drafters.iter_mut().zip(&texts).zip(budgets);
        let members = members.map(|((drafter, history), &budget)| Member { drafter, history, budget }).collect();
        let run = |asking: &[usize]| asking.iter().map(|&at| Some(block(chances[at]))).collect();
        let limits = SharedLimits { rows: room, users_per_pass: 4 };
        propose_together(members, limits, &PassCosts::new(false), run).iter().map(Vec::len).collect()
    }

    #[test]
    fn rows_are_shared_as_well_as_any_other_split() {
        let chances = [0.3, 0.6, 0.8, 0.9, 0.97];
        for a in chances {
            for b in chances {
                for room in [0, 2, 9, 16, 28] {
                    let curves = [curve(a), curve(b)];
                    let price = |rows: usize| 0.12 * rows as f32;
                    let value = |sizes: [usize; 2]| {
                        curves[0].kept(sizes[0]).unwrap() + curves[1].kept(sizes[1]).unwrap() - price(sizes[0] + sizes[1])
                    };
                    let shared = share_rows(&curves, room, price);
                    let splits = SHARED_SIZES.iter().flat_map(|&x| SHARED_SIZES.map(|y| [x, y]));
                    let best = splits.filter(|sizes| sizes[0] + sizes[1] <= room).map(value).fold(f32::MIN, f32::max);
                    assert!((value([shared[0], shared[1]]) - best).abs() < 1e-5, "{a} {b} {room}: {shared:?}");
                }
            }
        }
    }

    #[test]
    fn four_sure_users_fill_the_room_and_share_it_evenly() {
        assert_eq!(drafts(&[0.95; 4], &[15; 4], 28), [7; 4]);
    }

    #[test]
    fn a_sure_user_gets_the_rows_of_an_unsure_one() {
        let sizes = drafts(&[0.99, 0.2], &[15; 2], 18);
        assert!(sizes[0] == 15 && sizes[1] <= 3, "{sizes:?}");
    }

    #[test]
    fn a_sure_copy_is_kept_unless_the_model_is_surer() {
        let repeated: Vec<u32> = (0..200).map(|at| 100 + at % 20).collect();
        let copy: Vec<u32> = (0..15).map(|at| 100 + at).collect();
        let limits = SharedLimits { rows: 28, users_per_pass: 4 };
        for (chance, keeps_copy) in [(0.3, true), (0.999, false)] {
            let mut drafters: Vec<Speculator> = (0..4).map(|_| drafter()).collect();
            (0..40).for_each(|_| drafters[0].context.record(15, 15));
            let mut round = |first: usize, chance: f32, key: usize| {
                let texts: Vec<Vec<u32>> =
                    (0..4).map(|user| if user == 0 { repeated.clone() } else { fresh_text(user + key * 4) }).collect();
                let members = drafters.iter_mut().zip(&texts).skip(first);
                let members = members.map(|(drafter, history)| Member { drafter, history, budget: 15 }).collect();
                let mut runs = 0;
                let drafts = propose_together(members, limits, &PassCosts::new(false), |asking| {
                    runs += 1;
                    asking.iter().map(|_| Some(block(chance))).collect()
                });
                drafters[first..].iter_mut().zip(&drafts).for_each(|(drafter, draft)| drafter.record(draft.len(), draft.len()));
                (runs, drafts)
            };
            (0..12).for_each(|key| assert_eq!(round(1, 0.95, key).0, 1));
            let (runs, drafts) = round(0, chance, 20);
            assert_eq!(runs, 1);
            assert_eq!(copy.starts_with(&drafts[0]) && drafts[0].len() >= 7, keeps_copy, "{chance}: {drafts:?}");
        }
    }

    #[test]
    fn nobody_gets_more_than_its_budget() {
        assert_eq!(drafts(&[0.99; 3], &[15, 0, 2], 29), [15, 0, 1]);
        assert_eq!(drafts(&[0.99; 2], &[15; 2], 0), [0, 0]);
        assert!(drafts(&[], &[], 28).is_empty());
    }

    #[test]
    fn a_drafter_that_keeps_missing_is_asked_ever_more_rarely() {
        let costs = PassCosts::new(false);
        let mut drafters: Vec<Speculator> = (0..4).map(|_| drafter()).collect();
        let mut asked = Vec::new();
        for round in 0..400 {
            let texts: Vec<Vec<u32>> = (0..4).map(|user| fresh_text(user + round * 4)).collect();
            let members = drafters.iter_mut().zip(&texts);
            let members = members.map(|(drafter, history)| Member { drafter, history, budget: 15 }).collect();
            let limits = SharedLimits { rows: 28, users_per_pass: 4 };
            let drafts = propose_together(members, limits, &costs, |asking| {
                asked.push(round);
                asking.iter().map(|_| Some(block(0.9))).collect()
            });
            drafters.iter_mut().zip(&drafts).for_each(|(drafter, draft)| drafter.record(draft.len(), 0));
        }
        let late = asked.iter().filter(|&&round| round >= 200).count();
        assert!(late <= 4, "{late} of the last 200 rounds asked it, {asked:?}");
    }
}
