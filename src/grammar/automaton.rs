use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::frames::{Step, characters_left, leaf_step, only_byte};
use super::mask::Mask;
use super::node::{Field, Grammar, MAX_NESTING, Node, NodeId, UNBOUNDED};
use super::vocab::TokenVocab;

pub type StateId = u32;
type StackId = u32;

pub const DEAD: StateId = 0;
const EMPTY_STACK: StackId = 0;
const UNKNOWN: u32 = u32::MAX;
pub const MAX_STATES: usize = 20_000;
pub const MAX_STACKS: usize = 2_048;
const MAX_CACHED_MASK_TOKENS: usize = 2_000_000;
const FULL_BYTES: usize = 24 * 1024 * 1024;
const MOST_BYTES: usize = 2 * FULL_BYTES;
const FRAME_BYTES: usize = 64;
const STATE_BYTES: usize = 128;
const MOVES_BYTES: usize = 1024;
const TOO_MANY_STACKS: &str = "the output grammar has too many readings of the same text";
const TOO_MUCH_WORK: &str = "the output grammar is too costly to follow";

const OPEN: u64 = 0;
const CLOSE_EMPTY: u64 = 1;
const AFTER: u64 = 2;
const SEPARATOR: u64 = 3;

fn container_state(phase: u64, count: usize) -> u64 {
    (count as u64) << 8 | phase
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Frame {
    below: StackId,
    node: NodeId,
    state: u64,
    nesting: u32,
}

pub struct Automaton {
    grammar: Arc<Grammar>,
    vocab: Arc<TokenVocab>,
    frames: Vec<Frame>,
    frame_ids: HashMap<Frame, StackId>,
    states: Vec<Box<[StackId]>>,
    state_ids: HashMap<Box<[StackId]>, StateId>,
    moves: Vec<Option<Box<[u32; 256]>>>,
    masks: HashMap<StateId, Arc<Mask>>,
    cached_mask_tokens: usize,
    bytes: usize,
    allowance: usize,
    overrun: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Entry {
    node: NodeId,
    part: usize,
    below: StackId,
}

impl Automaton {
    pub fn new(grammar: Arc<Grammar>, vocab: Arc<TokenVocab>) -> Self {
        let bottom = Frame { below: EMPTY_STACK, node: NodeId::MAX, state: 0, nesting: 0 };
        let mut automaton = Self {
            grammar,
            vocab,
            frames: vec![bottom],
            frame_ids: HashMap::new(),
            states: Vec::new(),
            state_ids: HashMap::new(),
            moves: Vec::new(),
            masks: HashMap::new(),
            cached_mask_tokens: 0,
            bytes: 0,
            allowance: usize::MAX,
            overrun: None,
        };
        automaton.intern_state(Vec::new());
        automaton
    }

    pub fn vocab(&self) -> &Arc<TokenVocab> {
        &self.vocab
    }

    pub fn grammar(&self) -> &Arc<Grammar> {
        &self.grammar
    }

    pub fn start(&mut self, thinks_first: bool) -> StateId {
        let root = self.grammar.root(thinks_first);
        let mut stacks = Vec::new();
        let grammar = Arc::clone(&self.grammar);
        self.enter(&grammar, root, EMPTY_STACK, &mut stacks);
        self.settle(stacks)
    }

    pub fn is_full(&self) -> bool {
        self.states.len() >= MAX_STATES || self.bytes >= FULL_BYTES
    }

    pub fn weight(&self) -> usize {
        self.grammar.weight() + self.bytes + self.cached_mask_tokens * size_of::<u32>()
    }

    pub fn allow(&mut self, work: usize) {
        self.allowance = work;
        self.overrun = None;
    }

    pub fn allowance(&self) -> usize {
        self.allowance
    }

    pub fn left(&self) -> Result<usize, &'static str> {
        self.overrun.map_or(Ok(self.allowance), Err)
    }

    fn spend(&mut self, work: usize) -> bool {
        if self.overrun.is_none() && (work > self.allowance || self.bytes > MOST_BYTES) {
            self.overrun = Some(TOO_MUCH_WORK);
        }
        self.allowance = self.allowance.saturating_sub(work);
        self.overrun.is_none()
    }

    fn settle(&mut self, mut stacks: Vec<StackId>) -> StateId {
        stacks.sort_unstable();
        stacks.dedup();
        if stacks.len() > MAX_STACKS && self.overrun.is_none() {
            self.overrun = Some(TOO_MANY_STACKS);
        }
        match self.spend(stacks.len()) {
            true => self.intern_state(stacks),
            false => DEAD,
        }
    }

    pub fn fork(&self, state: StateId) -> (Self, StateId) {
        let mut copy = Self::new(Arc::clone(&self.grammar), Arc::clone(&self.vocab));
        let stacks = self.states[state as usize].iter().map(|&stack| copy.adopt(self, stack)).collect();
        let state = copy.intern_state(stacks);
        (copy, state)
    }

    fn adopt(&mut self, other: &Self, stack: StackId) -> StackId {
        let mut path = Vec::new();
        let mut at = stack;
        while at != EMPTY_STACK {
            path.push(other.frames[at as usize]);
            at = other.frames[at as usize].below;
        }
        path.into_iter().rev().fold(EMPTY_STACK, |below, frame| self.push(below, frame.node, frame.state))
    }

    pub fn can_stop(&self, state: StateId) -> bool {
        self.states[state as usize].first() == Some(&EMPTY_STACK)
    }

    pub fn is_finished(&self, state: StateId) -> bool {
        self.states[state as usize].as_ref() == [EMPTY_STACK]
    }

    pub fn step(&mut self, state: StateId, byte: u8) -> StateId {
        if let Some(moves) = &self.moves[state as usize]
            && moves[usize::from(byte)] != UNKNOWN
        {
            return moves[usize::from(byte)];
        }
        let next = self.compute_step(state, byte);
        if self.overrun.is_some() {
            return DEAD;
        }
        if self.moves[state as usize].is_none() {
            self.bytes += MOVES_BYTES;
        }
        let moves = self.moves[state as usize].get_or_insert_with(|| Box::new([UNKNOWN; 256]));
        moves[usize::from(byte)] = next;
        next
    }

    pub fn run(&mut self, state: StateId, bytes: &[u8]) -> StateId {
        bytes.iter().fold(state, |state, &byte| if state == DEAD { DEAD } else { self.step(state, byte) })
    }

    pub fn accepts(&mut self, state: StateId, token: u32) -> Option<StateId> {
        let vocab = Arc::clone(&self.vocab);
        if vocab.is_stop(token) {
            return self.can_stop(state).then_some(state);
        }
        match self.run(state, vocab.token_bytes(token)?) {
            DEAD => None,
            next => Some(next),
        }
    }

    pub fn mask(&mut self, state: StateId) -> Arc<Mask> {
        if let Some(mask) = self.masks.get(&state) {
            return Arc::clone(mask);
        }
        let mask = Arc::new(Mask::compute(self, state));
        if self.overrun.is_none() && self.cached_mask_tokens < MAX_CACHED_MASK_TOKENS {
            self.cached_mask_tokens += mask.tokens().len();
            self.masks.insert(state, Arc::clone(&mask));
        }
        mask
    }

    pub fn only_next_byte(&self, state: StateId) -> Option<u8> {
        let mut only = None;
        for &stack in &self.states[state as usize] {
            let byte = self.only_byte_of(stack)?;
            if only.is_some_and(|only| only != byte) {
                return None;
            }
            only = Some(byte);
        }
        only
    }

    fn only_byte_of(&self, stack: StackId) -> Option<u8> {
        if stack == EMPTY_STACK {
            return None;
        }
        let frame = self.frames[stack as usize];
        let count = (frame.state >> 8) as usize;
        match (self.grammar.node(frame.node), frame.state & 0xFF) {
            (Node::Object { .. }, OPEN) => Some(b'{'),
            (Node::Object { .. }, CLOSE_EMPTY) => Some(b'}'),
            (Node::Object { fields, extra }, AFTER) => {
                let left = &fields[count.min(fields.len())..];
                match (left.iter().any(|field| field.required), left.is_empty() && extra.is_none()) {
                    (true, _) => Some(b','),
                    (_, true) => Some(b'}'),
                    _ => None,
                }
            }
            (Node::Array { .. }, OPEN) => Some(b'['),
            (Node::Array { .. }, CLOSE_EMPTY) => Some(b']'),
            (Node::Array { .. }, SEPARATOR) => Some(b' '),
            (Node::Array { min, max, .. }, AFTER) => match (count < *min as usize, count >= *max as usize) {
                (true, _) => Some(b','),
                (_, true) => Some(b']'),
                _ => None,
            },
            (node, _) => only_byte(node, frame.state),
        }
    }

    pub fn string_room(&self, state: StateId) -> Option<(u32, StateParts)> {
        let mut room = None;
        let mut others = Vec::new();
        for &stack in &self.states[state as usize] {
            let left = match stack {
                EMPTY_STACK => None,
                _ => {
                    let frame = self.frames[stack as usize];
                    characters_left(self.grammar.node(frame.node), frame.state)
                }
            };
            match left {
                Some(left) => room = Some(room.map_or(left, |room: u32| room.max(left))),
                None => others.push(stack),
            }
        }
        room.map(|room| (room, StateParts(others)))
    }

    pub fn is_free_text(&self, state: StateId) -> bool {
        self.states[state as usize].iter().any(|&stack| {
            stack != EMPTY_STACK && *self.grammar.node(self.frames[stack as usize].node) == Node::Text
        })
    }

    pub fn state_of(&mut self, parts: StateParts) -> StateId {
        self.intern_state(parts.0)
    }

    fn intern_state(&mut self, mut stacks: Vec<StackId>) -> StateId {
        stacks.sort_unstable();
        stacks.dedup();
        let stacks = stacks.into_boxed_slice();
        if let Some(&id) = self.state_ids.get(&stacks) {
            return id;
        }
        let id = self.states.len() as StateId;
        self.bytes += STATE_BYTES + 2 * std::mem::size_of_val(&stacks[..]);
        self.states.push(stacks.clone());
        self.state_ids.insert(stacks, id);
        self.moves.push(None);
        id
    }

    fn push(&mut self, below: StackId, node: NodeId, state: u64) -> StackId {
        let nesting = self.frames[below as usize].nesting + u32::from(self.grammar.node(node).is_container());
        let frame = Frame { below, node, state, nesting };
        if let Some(&id) = self.frame_ids.get(&frame) {
            return id;
        }
        let id = self.frames.len() as StackId;
        self.bytes += FRAME_BYTES;
        self.frames.push(frame);
        self.frame_ids.insert(frame, id);
        id
    }

    fn compute_step(&mut self, state: StateId, byte: u8) -> StateId {
        let grammar = Arc::clone(&self.grammar);
        let mut out = Vec::new();
        for at in 0..self.states[state as usize].len() {
            let stack = self.states[state as usize][at];
            if stack != EMPTY_STACK && self.spend(1) {
                self.step_stack(&grammar, stack, byte, &mut out);
            }
        }
        self.settle(out)
    }

    fn step_stack(&mut self, grammar: &Grammar, stack: StackId, byte: u8, out: &mut Vec<StackId>) {
        let Frame { below, node, state, .. } = self.frames[stack as usize];
        match grammar.node(node) {
            Node::Object { fields, extra } => {
                self.step_object(grammar, (below, node, state), (fields, extra.as_ref()), byte, out);
            }
            Node::Array { item, min, max } => {
                self.step_array(grammar, (below, node, state), (*item, *min, *max), byte, out);
            }
            leaf => {
                let Step { next, done } = leaf_step(leaf, state, byte);
                if let Some(next) = next {
                    let stack = self.push(below, node, next);
                    out.push(stack);
                }
                if done {
                    self.leave(grammar, below, out);
                }
            }
        }
    }

    fn step_object(
        &mut self,
        grammar: &Grammar,
        (below, node, state): (StackId, NodeId, u64),
        (fields, extra): (&[Field], Option<&Field>),
        byte: u8,
        out: &mut Vec<StackId>,
    ) {
        let next = (state >> 8) as usize;
        let left = &fields[next.min(fields.len())..];
        let can_close = !left.iter().any(|field| field.required);
        let is_first = match (state & 0xFF, byte) {
            (OPEN, b'{') => {
                if can_close {
                    let empty = self.push(below, node, CLOSE_EMPTY);
                    out.push(empty);
                }
                true
            }
            (AFTER, b',') => false,
            (CLOSE_EMPTY, b'}') => return self.leave(grammar, below, out),
            (AFTER, b'}') if can_close => return self.leave(grammar, below, out),
            _ => return,
        };
        let key_of = |field: &Field| if is_first { field.first } else { field.later };
        for (ahead, field) in left.iter().enumerate() {
            let waiting = self.push(below, node, container_state(AFTER, next + ahead + 1));
            self.enter(grammar, key_of(field), waiting, out);
            if field.required {
                return;
            }
        }
        if let Some(extra) = extra {
            let waiting = self.push(below, node, container_state(AFTER, fields.len()));
            self.enter(grammar, key_of(extra), waiting, out);
        }
    }

    fn step_array(
        &mut self,
        grammar: &Grammar,
        (below, node, state): (StackId, NodeId, u64),
        (item, min, max): (NodeId, u32, u32),
        byte: u8,
        out: &mut Vec<StackId>,
    ) {
        let count = (state >> 8) as u32;
        match (state & 0xFF, byte) {
            (OPEN, b'[') if min == 0 => {
                let empty = self.push(below, node, CLOSE_EMPTY);
                out.push(empty);
            }
            (OPEN, b'[') | (SEPARATOR, b' ') => {}
            (CLOSE_EMPTY, b']') => return self.leave(grammar, below, out),
            (AFTER, b']') if count >= min => return self.leave(grammar, below, out),
            (AFTER, b',') if count < max => {
                let separator = self.push(below, node, container_state(SEPARATOR, count as usize));
                return out.push(separator);
            }
            _ => return,
        }
        if max > 0 {
            let count = if max == UNBOUNDED { (count + 1).min(min) } else { count + 1 };
            let waiting = self.push(below, node, container_state(AFTER, count as usize));
            self.enter(grammar, item, waiting, out);
        }
    }

    fn enter(&mut self, grammar: &Grammar, node: NodeId, below: StackId, out: &mut Vec<StackId>) {
        self.enter_all(grammar, vec![Entry { node, part: 0, below }], out);
    }

    fn leave(&mut self, grammar: &Grammar, below: StackId, out: &mut Vec<StackId>) {
        let waiting = self.resume(grammar, below, out);
        self.enter_all(grammar, waiting.into_iter().collect(), out);
    }

    fn enter_all(&mut self, grammar: &Grammar, mut waiting: Vec<Entry>, out: &mut Vec<StackId>) {
        let mut seen = HashSet::new();
        while let Some(entry) = waiting.pop() {
            if !self.spend(1) {
                return;
            }
            if !seen.insert(entry) {
                continue;
            }
            let Entry { node, part, below } = entry;
            if self.frames[below as usize].nesting.saturating_add(grammar.height(node)) > MAX_NESTING {
                continue;
            }
            match grammar.node(node) {
                Node::Pending => {}
                Node::Choice(options) => {
                    if self.spend(options.len()) {
                        waiting.extend(options.iter().map(|&node| Entry { node, part: 0, below }));
                    }
                }
                Node::Seq(parts) => match parts.get(part) {
                    None => waiting.extend(self.resume(grammar, below, out)),
                    Some(&last) if part + 1 == parts.len() => waiting.push(Entry { node: last, part: 0, below }),
                    Some(&next) => {
                        let below = self.push(below, node, part as u64 + 1);
                        waiting.push(Entry { node: next, part: 0, below });
                    }
                },
                leaf => {
                    let stack = self.push(below, node, OPEN);
                    out.push(stack);
                    if *leaf == Node::Text {
                        waiting.extend(self.resume(grammar, below, out));
                    }
                }
            }
        }
    }

    fn resume(&self, grammar: &Grammar, below: StackId, out: &mut Vec<StackId>) -> Option<Entry> {
        let frame = self.frames[below as usize];
        let is_part = below != EMPTY_STACK && matches!(grammar.node(frame.node), Node::Seq(_));
        if !is_part {
            out.push(below);
        }
        is_part.then_some(Entry { node: frame.node, part: frame.state as usize, below: frame.below })
    }
}

pub struct StateParts(Vec<StackId>);
