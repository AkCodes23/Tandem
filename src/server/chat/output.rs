use super::{THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};

const CALL_HEAD: &str = "\n{\"name\": \"";
const CALL_ARGUMENTS: &str = "\", \"arguments\": {";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    CallStart { index: usize, name: String },
    Arguments { index: usize, text: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Thinking,
    Content,
    CallHead,
    Arguments { depth: usize, in_string: bool, is_escaped: bool },
    CallEnd,
}

#[derive(Debug)]
pub struct OutputParser {
    names: Vec<String>,
    phase: Phase,
    held: String,
    calls: usize,
    trims_start: bool,
}

impl OutputParser {
    pub fn new(names: Vec<String>) -> Self {
        Self { names, phase: Phase::Content, held: String::new(), calls: 0, trims_start: false }
    }

    pub fn calls(&self) -> usize {
        self.calls
    }

    pub fn is_mid_call(&self) -> bool {
        matches!(self.phase, Phase::Arguments { .. })
    }

    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        match self.phase {
            Phase::Thinking | Phase::Content => self.write(text, &mut out),
            Phase::CallHead => {
                self.held.push_str(text);
                self.read_head(&mut out);
            }
            Phase::Arguments { depth, in_string, is_escaped } => {
                self.read_arguments(text, (depth, in_string, is_escaped), &mut out);
            }
            Phase::CallEnd => {}
        }
        out
    }

    pub fn push_marker(&mut self, text: &str) -> Vec<Delta> {
        let known = [THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE];
        let Some(marker) = known.into_iter().find(|marker| text.ends_with(marker)) else {
            return self.push(text);
        };
        let mut out = self.push(&text[..text.len() - marker.len()]);
        match (marker, self.phase) {
            (THINK_OPEN, Phase::Content) => self.turn_to(Phase::Thinking),
            (THINK_CLOSE, Phase::Thinking) | (TOOL_CALL_CLOSE, Phase::CallEnd) => self.turn_to(Phase::Content),
            (TOOL_CALL_OPEN, Phase::Content) if !self.names.is_empty() => self.turn_to(Phase::CallHead),
            _ => out.extend(self.push(marker)),
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        let rest = std::mem::take(&mut self.held);
        let is_dropped = self.phase == Phase::CallHead || self.calls > 0 || rest.is_empty();
        if is_dropped { Vec::new() } else { vec![self.delta(rest)] }
    }

    fn turn_to(&mut self, phase: Phase) {
        self.phase = phase;
        self.held.clear();
        self.trims_start = true;
    }

    fn delta(&self, text: String) -> Delta {
        if self.phase == Phase::Thinking { Delta::Reasoning(text) } else { Delta::Content(text) }
    }

    fn write(&mut self, text: &str, out: &mut Vec<Delta>) {
        let text = if self.trims_start { text.trim_start_matches('\n') } else { text };
        if text.is_empty() {
            return;
        }
        self.trims_start = false;
        self.held.push_str(text);
        let ready: String = self.held.drain(..self.held.trim_end_matches('\n').len()).collect();
        if !ready.is_empty() {
            out.push(self.delta(ready));
        }
    }

    fn read_head(&mut self, out: &mut Vec<Delta>) {
        let opening = |name: &String| format!("{CALL_HEAD}{name}{CALL_ARGUMENTS}");
        let found = self.names.iter().find_map(|name| Some((name, self.held.strip_prefix(&opening(name))?)));
        if let Some((name, rest)) = found {
            let (name, rest) = (name.clone(), format!("{{{rest}"));
            out.push(Delta::CallStart { index: self.calls, name });
            self.calls += 1;
            self.held.clear();
            return self.read_arguments(&rest, (0, false, false), out);
        }
        if !self.names.iter().any(|name| opening(name).starts_with(&self.held)) {
            let text = format!("{TOOL_CALL_OPEN}{}", std::mem::take(&mut self.held));
            self.phase = Phase::Content;
            self.trims_start = false;
            self.write(&text, out);
        }
    }

    fn read_arguments(&mut self, text: &str, scan: (usize, bool, bool), out: &mut Vec<Delta>) {
        let (mut depth, mut in_string, mut is_escaped) = scan;
        let mut end = None;
        for (at, byte) in text.bytes().enumerate() {
            match byte {
                _ if is_escaped => is_escaped = false,
                b'\\' if in_string => is_escaped = true,
                b'"' => in_string = !in_string,
                b'{' | b'[' if !in_string => depth += 1,
                b'}' | b']' if !in_string => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                end = Some(at + 1);
                break;
            }
        }
        let text = &text[..end.unwrap_or(text.len())];
        if !text.is_empty() {
            out.push(Delta::Arguments { index: self.calls - 1, text: text.to_string() });
        }
        self.phase = match end {
            Some(_) => Phase::CallEnd,
            None => Phase::Arguments { depth, in_string, is_escaped },
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAGS: [&str; 4] = ["[think]", "[/think]", "[call]", "[/call]"];
    const MARKERS: [&str; 4] = [THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE];

    fn pieces(text: &str) -> Vec<(String, bool)> {
        let mut pieces = Vec::new();
        let mut rest = text;
        while let Some((at, tag)) = (0..4).filter_map(|tag| Some((rest.find(TAGS[tag])?, tag))).min() {
            pieces.push((rest[..at].to_string(), false));
            pieces.push((MARKERS[tag].to_string(), true));
            rest = &rest[at + TAGS[tag].len()..];
        }
        pieces.push((rest.to_string(), false));
        pieces
    }

    fn parsed(text: &str, chunk: usize, names: &[&str]) -> (Vec<Delta>, usize) {
        let mut parser = OutputParser::new(names.iter().map(|name| name.to_string()).collect());
        let mut deltas = Vec::new();
        for (piece, is_marker) in pieces(text) {
            if is_marker {
                deltas.extend(parser.push_marker(&piece));
                continue;
            }
            let characters: Vec<char> = piece.chars().collect();
            characters.chunks(chunk).for_each(|part| deltas.extend(parser.push(&part.iter().collect::<String>())));
        }
        deltas.extend(parser.finish());
        let mut merged: Vec<Delta> = Vec::new();
        for delta in deltas {
            match (merged.last_mut(), delta) {
                (Some(Delta::Content(all)), Delta::Content(more)) => all.push_str(&more),
                (Some(Delta::Reasoning(all)), Delta::Reasoning(more)) => all.push_str(&more),
                (Some(Delta::Arguments { text: all, .. }), Delta::Arguments { text: more, .. }) => all.push_str(&more),
                (_, delta) => merged.push(delta),
            }
        }
        (merged, parser.calls())
    }

    fn check(text: &str, names: &[&str], expected: &[Delta]) {
        for chunk in [1, 2, 3, 7, 1000] {
            assert_eq!(parsed(text, chunk, names).0, expected, "chunks of {chunk}: {text}");
        }
    }

    fn content(text: &str) -> Delta {
        Delta::Content(text.to_string())
    }

    fn reasoning(text: &str) -> Delta {
        Delta::Reasoning(text.to_string())
    }

    fn call(index: usize, name: &str, arguments: &str) -> [Delta; 2] {
        [Delta::CallStart { index, name: name.to_string() }, Delta::Arguments { index, text: arguments.to_string() }]
    }

    #[test]
    fn text_before_calls_and_every_call_are_split_out() {
        let first = r#"{"q": "a \"}</tool_call> {", "n": [1, {"x": {}}]}"#;
        let text = format!(
            "Let me look.\n\n[call]\n{{\"name\": \"find\", \"arguments\": {first}}}\n[/call]\n\
             [call]\n{{\"name\": \"find_all\", \"arguments\": {{}}}}\n[/call]"
        );
        let expected = [vec![content("Let me look.")], call(0, "find", first).to_vec(), call(1, "find_all", "{}").to_vec()];
        check(&text, &["find", "find_all"], &expected.concat());
    }

    #[test]
    fn a_quoted_call_is_text_unless_the_marker_token_opened_it() {
        let quoted = "The file says:\n\n<tool_call>\n{\"name\": \"find\", \"arguments\": {\"q\": 1}}\n</tool_call>\n";
        check(quoted, &["find"], &[content(quoted)]);
        assert_eq!(parsed(quoted, 3, &["find"]).1, 0);
    }

    #[test]
    fn a_marked_call_that_is_not_a_declared_object_call_becomes_text() {
        for body in ["\n{\"name\": \"other\", \"arguments\": {}}", "\n{\"name\": \"find\", \"arguments\": é}", "é"] {
            check(&format!("a [call]{body}"), &["find"], &[content(&format!("a <tool_call>{body}"))]);
        }
        check("a [call]b", &[], &[content("a <tool_call>b")]);
    }

    #[test]
    fn thinking_is_separated_from_the_answer() {
        check("[think]\nhm\n\nok\n[/think]\n\n{\"a\": 1}", &[], &[reasoning("hm\n\nok"), content("{\"a\": 1}")]);
        check("[think]\n\n[/think]\n\nhi\n", &["f"], &[content("hi\n")]);
        check("<think>x</think>", &[], &[content("<think>x</think>")]);
    }

    #[test]
    fn a_cut_call_keeps_its_arguments_and_a_cut_head_leaves_nothing() {
        let (deltas, calls) = parsed("[call]\n{\"name\": \"f\", \"arguments\": {\"a\": \"b", 3, &["f"]);
        assert_eq!((deltas, calls), (call(0, "f", "{\"a\": \"b").to_vec(), 1));
        check("Well.\n[call]\n{\"na", &["f"], &[content("Well.")]);
    }

    #[test]
    fn half_a_character_before_a_marker_stays_in_the_text() {
        let mut parser = OutputParser::new(vec!["f".to_string()]);
        assert_eq!(parser.push_marker("\u{FFFD}<tool_call>"), [content("\u{FFFD}")]);
        assert_eq!(parser.push("\n{\"name\": \"f\", \"arguments\": {}"), call(0, "f", "{}"));
    }
}
