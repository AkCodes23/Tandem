use crate::server::chat::{THINK_CLOSE, THINK_OPEN};

pub(super) struct StopTexts {
    stops: Vec<String>,
    held: String,
    matched: Option<String>,
    part: Part,
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Thought,
    BeforeAnswer,
    Answer,
}

impl StopTexts {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, held: String::new(), matched: None, part: Part::Answer }
    }

    pub fn starting_in_thought(self, is_in_thought: bool) -> Self {
        Self { part: if is_in_thought { Part::Thought } else { Part::Answer }, ..self }
    }

    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    pub fn pass_marker(&mut self, marker: &str) -> String {
        if marker.ends_with(THINK_OPEN) {
            self.part = Part::Thought;
        } else if marker.ends_with(THINK_CLOSE) {
            self.part = Part::BeforeAnswer;
        }
        self.release()
    }

    pub fn push(&mut self, text: String) -> (String, bool) {
        if self.matched.is_some() {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (text, false);
        }
        let skipped = match self.part {
            Part::Thought => return (text, false),
            Part::BeforeAnswer => text.len() - text.trim_start().len(),
            Part::Answer => 0,
        };
        if self.part == Part::BeforeAnswer && skipped == text.len() {
            return (text, false);
        }
        self.part = Part::Answer;
        let (lead, answer) = text.split_at(skipped);
        let (sent, is_hit) = self.scan(answer);
        (lead.to_string() + &sent, is_hit)
    }

    fn scan(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        let found = self.stops.iter().filter_map(|stop| Some((self.held.find(stop.as_str())?, stop))).min_by_key(|hit| hit.0);
        if let Some((at, stop)) = found {
            self.matched = Some(stop.clone());
            self.held.truncate(at);
            return (self.release(), true);
        }
        let kept = self.stops.iter().map(|stop| begun(&self.held, stop)).max().unwrap_or(0);
        let rest = self.held.split_off(self.held.len() - kept);
        (std::mem::replace(&mut self.held, rest), false)
    }

    pub fn release(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

fn begun(text: &str, stop: &str) -> usize {
    let starts = (1..stop.len()).rev().filter(|&end| stop.is_char_boundary(end));
    starts.into_iter().find(|&end| text.ends_with(&stop[..end])).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(stops: &[&str], pieces: &[&str]) -> (Vec<String>, bool) {
        let mut texts = StopTexts::new(stops.iter().map(|stop| stop.to_string()).collect());
        let mut sent = Vec::new();
        for piece in pieces {
            let (text, is_hit) = texts.push(piece.to_string());
            sent.push(text);
            if is_hit {
                return (sent, true);
            }
        }
        sent.push(texts.release());
        (sent, false)
    }

    #[test]
    fn text_is_cut_before_the_first_stop_even_across_pieces() {
        assert_eq!(cut(&["STOP"], &["one ST", "OP two"]).0.concat(), "one ");
        assert!(cut(&["STOP"], &["one ST", "OP two"]).1);
        assert_eq!(cut(&["two", "one"], &["zero one two"]).0.concat(), "zero ");
        assert_eq!(cut(&["\u{e9}t\u{e9}"], &["un ", "\u{e9}t", "\u{e9} chaud"]).0.concat(), "un ");
    }

    #[test]
    fn nothing_follows_a_stop() {
        let mut texts = StopTexts::new(vec!["STOP".to_string()]);
        assert_eq!(texts.push("one STOP".to_string()), ("one ".to_string(), true));
        assert_eq!(texts.push("\u{fffd}".to_string()), (String::new(), true));
        assert_eq!(texts.release(), "");
    }

    #[test]
    fn text_that_only_begins_like_a_stop_arrives_whole() {
        assert_eq!(cut(&["STOP"], &["ST", "ST", "OR"]), (vec!["".into(), "ST".into(), "STOR".into(), "".into()], false));
        assert_eq!(cut(&["STOP"], &["the ST"]), (vec!["the ".into(), "ST".into()], false));
        assert_eq!(cut(&[], &["STOP"]).0.concat(), "STOP");
    }

    #[test]
    fn a_marker_passes_whole_after_the_text_held_back_before_it() {
        let mut texts = StopTexts::new(vec![">>>".to_string()]);
        assert_eq!(texts.push("a >>".to_string()), ("a ".to_string(), false));
        assert_eq!(texts.pass_marker("<tool_call>"), ">>");
        assert_eq!(texts.push(">".to_string()), (String::new(), false));
        assert_eq!(texts.matched(), None);
    }

    #[test]
    fn stops_apply_to_the_answer_only() {
        let mut texts = StopTexts::new(vec!["\n\n".to_string()]);
        texts.pass_marker("<think>");
        assert_eq!(texts.push("one\n\ntwo".to_string()), ("one\n\ntwo".to_string(), false));
        assert_eq!(texts.pass_marker("</think>"), "");
        assert_eq!(texts.push("\n\n".to_string()), ("\n\n".to_string(), false));
        assert_eq!(texts.push("\n\nyes".to_string()), ("\n\nyes".to_string(), false));
        assert_eq!(texts.push("\n\nmore".to_string()), (String::new(), true));
        assert_eq!(texts.matched(), Some("\n\n"));
    }

    #[test]
    fn a_thought_that_the_prompt_opened_is_not_matched() {
        let mut texts = StopTexts::new(vec!["x".to_string()]).starting_in_thought(true);
        assert_eq!(texts.push("x".to_string()), ("x".to_string(), false));
        texts.pass_marker("</think>");
        assert_eq!(texts.push(" ax".to_string()), (" a".to_string(), true));
    }

}
