use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortContext {
    pub fits: usize,
    pub requested: usize,
    pub has_drafter: bool,
}

impl ShortContext {
    pub fn of(fits: usize, requested: usize, has_drafter: bool) -> Option<Self> {
        (fits < requested).then_some(Self { fits, requested, has_drafter })
    }

    pub fn explain(short: Option<Self>, refusal: String) -> String {
        match short {
            Some(short) => format!("{refusal}. {short}"),
            None => refusal,
        }
    }
}

impl fmt::Display for ShortContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { fits, requested, .. } = self;
        let how = if self.has_drafter { "without --draft-model and with --full-context" } else { "with --full-context" };
        write!(
            f,
            "{fits} of the {requested} tokens of context fit on the GPU beside the whole model. Start {how} to use all \
             {requested}, which may run some layers on the CPU"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_context_names_what_fits_and_the_option_that_changes_it() {
        assert_eq!(ShortContext::of(4096, 4096, false), None);
        let alone = ShortContext::of(25_056, 32_768, false).expect("short").to_string();
        for part in ["25056 of the 32768 tokens", "Start with --full-context", "use all 32768"] {
            assert!(alone.contains(part), "{part} is missing: {alone}");
        }
        let beside = ShortContext::of(25_056, 32_768, true).expect("short").to_string();
        assert!(beside.contains("without --draft-model and with --full-context"), "{beside}");
    }
}
