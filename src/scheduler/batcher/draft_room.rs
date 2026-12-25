use super::{ContinuousBatcher, StepPlan};

impl ContinuousBatcher {
    pub fn make_room_for_drafts(&mut self, plan: &mut StepPlan, drafted_rows: usize) {
        if plan.decode.is_empty() {
            return;
        }
        let prompt_rows: usize = plan.prefill.iter().map(|item| item.tokens.len()).sum();
        let too_many = (plan.row_count() + drafted_rows).saturating_sub(self.config.max_step_rows);
        let mut too_many = too_many.min(prompt_rows / 2);
        for item in plan.prefill.iter_mut().rev() {
            let postponed = too_many.min(item.tokens.len());
            if postponed == 0 {
                break;
            }
            too_many -= postponed;
            item.tokens.truncate(item.tokens.len() - postponed);
            item.is_final_chunk = false;
            if let Some(req) = self.active.iter_mut().find(|req| req.id == item.req_id) {
                req.prefilled_tokens = item.start_pos + item.tokens.len();
            }
        }
        plan.prefill.retain(|item| !item.tokens.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::{KvConfig, PagedKvManager};
    use crate::scheduler::BatcherConfig;
    use crate::tensor::DType;

    fn passes_to_read(step_rows: usize, writers: u32, prompt: usize, drafted_rows: usize) -> Vec<usize> {
        let shape = KvConfig { num_layers: 2, num_kv_heads: 2, head_dim: 64, dtype: DType::F16 };
        let mut kv = PagedKvManager::new(shape, 256).expect("cache");
        let config = BatcherConfig { max_step_rows: step_rows, max_batch_size: 8, ..BatcherConfig::default() };
        let mut batcher = ContinuousBatcher::new(config).expect("batcher");
        for writer in 0..writers {
            let tokens = vec![writer + 1; 5];
            let id = batcher.submit(tokens, 200, None, &mut kv).expect("writer");
            batcher.step_plan(&mut kv);
            batcher.record_token(id, 7, false, &mut kv).expect("first token");
        }
        let text: Vec<u32> = (100..100 + prompt as u32).collect();
        batcher.submit(text.clone(), 4, None, &mut kv).expect("prompt");
        let (mut passes, mut read) = (Vec::new(), Vec::new());
        while passes.len() < 200 {
            let mut plan = batcher.step_plan(&mut kv);
            batcher.make_room_for_drafts(&mut plan, drafted_rows);
            passes.push(plan.row_count() + drafted_rows);
            for item in &plan.prefill {
                assert_eq!(item.start_pos, read.len());
                read.extend_from_slice(&item.tokens);
            }
            if plan.prefill.iter().any(|item| item.is_final_chunk) {
                assert_eq!(read, text);
                return passes;
            }
        }
        panic!("the prompt was not read in 200 passes, {} of {prompt} tokens", read.len());
    }

    #[test]
    fn a_prompt_beside_drafts_is_read_whole_in_passes_of_the_usual_size() {
        assert_eq!(passes_to_read(256, 3, 900, 0), [256, 256, 256, 144]);
        assert_eq!(passes_to_read(256, 3, 900, 29), [256, 256, 256, 256, 36]);
    }

    #[test]
    fn a_prompt_that_fits_beside_the_drafts_loses_nothing() {
        assert_eq!(passes_to_read(256, 3, 224, 29), [256]);
        assert_eq!(passes_to_read(256, 3, 225, 29), [256, 33]);
    }

    #[test]
    fn drafts_that_fill_the_pass_do_not_stop_a_prompt() {
        for step_rows in [8, 16, 32, 40] {
            passes_to_read(step_rows, 4, 300, 28);
        }
    }
}
