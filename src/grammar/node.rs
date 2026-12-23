pub type NodeId = u32;

pub const MARKER: u8 = 0xFF;
pub const MAX_NESTING: u32 = 30;
pub const TOO_LARGE: &str = "the schema is too large";
pub const UNBOUNDED: u32 = u32::MAX;
const IMPOSSIBLE: u32 = u32::MAX;
const MAX_NODES: usize = 60_000;
pub const MAX_EDGES: usize = 200_000;
const MAX_WORK: usize = 16_000_000;
const EDGE_BYTES: usize = 24;
pub const MAX_TEXT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub required: bool,
    pub first: NodeId,
    pub later: NodeId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    Pending,
    Bytes(Box<[u8]>),
    Literals(Vec<String>),
    Seq(Vec<NodeId>),
    Choice(Vec<NodeId>),
    Text,
    Str { min: u32, max: u32 },
    Key { avoid: Vec<String> },
    Integer { min: i64, max: i64 },
    Number,
    Object { fields: Vec<Field>, extra: Option<Field> },
    Array { item: NodeId, min: u32, max: u32 },
}

impl Node {
    pub fn is_container(&self) -> bool {
        matches!(self, Self::Object { .. } | Self::Array { .. })
    }

    fn needs(&self) -> Vec<NodeId> {
        match self {
            Self::Seq(parts) | Self::Choice(parts) => parts.clone(),
            Self::Object { fields, .. } => {
                fields.iter().filter(|field| field.required).map(|field| field.first).collect()
            }
            Self::Array { item, min, .. } if *min > 0 => vec![*item],
            _ => Vec::new(),
        }
    }

    fn edges(&self) -> usize {
        match self {
            Self::Seq(parts) | Self::Choice(parts) => parts.len(),
            Self::Object { fields, extra } => 2 * (fields.len() + usize::from(extra.is_some())),
            Self::Array { .. } => 1,
            Self::Key { avoid: texts } | Self::Literals(texts) => texts.len(),
            _ => 0,
        }
    }

    fn text_bytes(&self) -> usize {
        match self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Key { avoid: texts } | Self::Literals(texts) => texts.iter().map(String::len).sum(),
            _ => 0,
        }
    }

    fn can_match(&self) -> bool {
        match self {
            Self::Pending => false,
            Self::Choice(options) => !options.is_empty(),
            Self::Str { min, max } => min <= max,
            Self::Integer { min, max } => min <= max,
            Self::Array { min, max, .. } => min <= max,
            _ => true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grammar {
    nodes: Vec<Node>,
    heights: Vec<u32>,
    root: NodeId,
    after_thinking: NodeId,
    weight: usize,
}

impl Grammar {
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }

    pub fn weight(&self) -> usize {
        self.weight
    }

    pub fn height(&self, id: NodeId) -> u32 {
        self.heights[id as usize]
    }

    pub fn root(&self, thinks_first: bool) -> NodeId {
        if thinks_first { self.after_thinking } else { self.root }
    }
}

#[derive(Debug, Default)]
pub struct GrammarBuilder {
    nodes: Vec<Node>,
    edges: usize,
    text_bytes: usize,
    work: usize,
    is_full: bool,
}

impl GrammarBuilder {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.is_full
    }

    pub fn spend(&mut self, work: usize) {
        self.work = self.work.saturating_add(work);
        self.is_full |= self.work > MAX_WORK;
    }

    fn has_room_for(&mut self, node: &Node) -> bool {
        self.edges = self.edges.saturating_add(node.edges());
        self.text_bytes = self.text_bytes.saturating_add(node.text_bytes());
        self.is_full |=
            self.nodes.len() >= MAX_NODES || self.edges > MAX_EDGES || self.text_bytes > MAX_TEXT_BYTES;
        !self.is_full
    }

    pub fn add(&mut self, node: Node) -> NodeId {
        if self.has_room_for(&node) {
            self.nodes.push(node);
        }
        self.nodes.len().saturating_sub(1) as NodeId
    }

    pub fn fill(&mut self, id: NodeId, node: Node) {
        if self.has_room_for(&node) {
            self.nodes[id as usize] = node;
        }
    }

    pub fn bytes(&mut self, text: &str) -> NodeId {
        match text.is_empty() {
            true => self.add(Node::Seq(Vec::new())),
            false => self.add(Node::Bytes(text.as_bytes().into())),
        }
    }

    pub fn marker(&mut self, name: &str) -> NodeId {
        let bytes = std::iter::once(MARKER).chain(name.bytes()).collect();
        self.add(Node::Bytes(bytes))
    }

    pub fn seq(&mut self, parts: Vec<NodeId>) -> NodeId {
        self.add(Node::Seq(parts))
    }

    pub fn choice(&mut self, options: Vec<NodeId>) -> NodeId {
        self.add(Node::Choice(options))
    }

    pub fn is_always_object(&self, root: NodeId) -> bool {
        let mut seen = vec![false; self.nodes.len()];
        let mut waiting = vec![root];
        while let Some(id) = waiting.pop() {
            if std::mem::replace(&mut seen[id as usize], true) {
                continue;
            }
            match &self.nodes[id as usize] {
                Node::Object { .. } => {}
                Node::Bytes(bytes) if bytes.first() == Some(&b'{') => {}
                Node::Literals(texts) if texts.iter().all(|text| text.starts_with('{')) => {}
                Node::Choice(options) => waiting.extend(options),
                _ => return false,
            }
        }
        true
    }

    pub fn finish(mut self, root: NodeId) -> Result<Grammar, String> {
        if self.has_empty_cycle() {
            return Err("the schema refers to itself without adding any content".to_string());
        }
        let open = self.marker("<think>");
        let text = self.add(Node::Text);
        let close = self.marker("</think>");
        let gap = self.bytes("\n\n");
        let after_thinking = self.seq(vec![open, text, close, gap, root]);
        if self.is_full {
            return Err(TOO_LARGE.to_string());
        }
        let heights = self.heights();
        if heights[root as usize] > MAX_NESTING {
            return Err("no finite JSON document satisfies the schema".to_string());
        }
        self.drop_impossible_parts(&heights);
        let weight = self.nodes.len() * size_of::<Node>() + self.edges * EDGE_BYTES + self.text_bytes;
        Ok(Grammar { nodes: self.nodes, heights, root, after_thinking, weight })
    }

    fn has_empty_cycle(&self) -> bool {
        const OPEN: u8 = 1;
        const DONE: u8 = 2;
        let mut marks = vec![0u8; self.nodes.len()];
        for start in 0..self.nodes.len() {
            let mut path = vec![(start, 0usize)];
            while let Some((id, next)) = path.pop() {
                if next == 0 && marks[id] == DONE {
                    continue;
                }
                marks[id] = OPEN;
                let Node::Choice(options) = &self.nodes[id] else {
                    marks[id] = DONE;
                    continue;
                };
                let Some(&option) = options.get(next) else {
                    marks[id] = DONE;
                    continue;
                };
                path.push((id, next + 1));
                match marks[option as usize] {
                    OPEN => return true,
                    DONE => {}
                    _ => path.push((option as usize, 0)),
                }
            }
        }
        false
    }

    fn heights(&self) -> Vec<u32> {
        let mut heights = vec![IMPOSSIBLE; self.nodes.len()];
        let mut missing = Vec::with_capacity(self.nodes.len());
        let mut users: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];
        let (mut level, mut higher) = (Vec::new(), Vec::new());
        for (id, node) in self.nodes.iter().enumerate() {
            let needs = node.needs();
            let is_choice = matches!(node, Node::Choice(_));
            missing.push(if is_choice { needs.len().min(1) } else { needs.len() });
            needs.iter().for_each(|&needed| users[needed as usize].push(id as NodeId));
            if needs.is_empty() && node.can_match() {
                if node.is_container() { higher.push(id) } else { level.push(id) }
            }
        }
        for height in 0.. {
            while let Some(id) = level.pop() {
                heights[id] = height;
                for user in users[id].iter().map(|&user| user as usize) {
                    if missing[user] == 0 {
                        continue;
                    }
                    missing[user] -= 1;
                    if missing[user] == 0 && self.nodes[user].can_match() {
                        if self.nodes[user].is_container() { higher.push(user) } else { level.push(user) }
                    }
                }
            }
            if higher.is_empty() {
                break;
            }
            level = std::mem::take(&mut higher);
        }
        heights
    }

    fn drop_impossible_parts(&mut self, heights: &[u32]) {
        let possible = |id: NodeId| heights[id as usize] != IMPOSSIBLE;
        for node in &mut self.nodes {
            match node {
                Node::Choice(options) => options.retain(|&option| possible(option)),
                Node::Object { fields, extra } => {
                    fields.retain(|field| possible(field.first));
                    *extra = extra.take().filter(|field| possible(field.first));
                }
                Node::Array { item, max, .. } if !possible(*item) => *max = 0,
                _ => {}
            }
        }
    }
}
