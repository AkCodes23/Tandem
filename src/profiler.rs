#[derive(Debug, Clone, PartialEq)]
pub struct InferenceMetrics {
    pub model_arch: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub stop_reason: String,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub arena_vram_mib: f64,
    pub device_used_vram_mib: f64,
    pub peak_vram_mib: f64,
    pub vram_budget_mib: f64,
    pub kv_blocks_used: usize,
    pub kv_dtype: String,
    pub l2_window_mib: usize,
    pub free_os_ram_mib: f64,
}

impl InferenceMetrics {
    pub fn to_json(&self) -> String {
        format!(
            "{{\
\"model_arch\":\"{}\",\
\"prompt_tokens\":{},\
\"generated_tokens\":{},\
\"stop_reason\":\"{}\",\
\"ttft_ms\":{:.3},\
\"tpot_ms\":{:.3},\
\"prefill_tps\":{:.2},\
\"decode_tps\":{:.2},\
\"graph_captures\":{},\
\"graph_replays\":{},\
\"arena_vram_mib\":{:.2},\
\"device_used_vram_mib\":{:.2},\
\"peak_vram_mib\":{:.2},\
\"vram_budget_mib\":{:.2},\
\"kv_blocks_used\":{},\
\"kv_dtype\":\"{}\",\
\"l2_window_mib\":{},\
\"free_os_ram_mib\":{:.2}\
}}",
            json_escape(&self.model_arch),
            self.prompt_tokens,
            self.generated_tokens,
            json_escape(&self.stop_reason),
            self.ttft_ms,
            self.tpot_ms,
            self.prefill_tps,
            self.decode_tps,
            self.graph_captures,
            self.graph_replays,
            self.arena_vram_mib,
            self.device_used_vram_mib,
            self.peak_vram_mib,
            self.vram_budget_mib,
            self.kv_blocks_used,
            json_escape(&self.kv_dtype),
            self.l2_window_mib,
            self.free_os_ram_mib,
        )
    }
}

pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_metrics_to_valid_json_shape() {
        let m = InferenceMetrics {
            model_arch: "qwen2".to_string(),
            prompt_tokens: 5,
            generated_tokens: 32,
            stop_reason: "max_tokens".to_string(),
            ttft_ms: 12.345,
            tpot_ms: 4.567,
            prefill_tps: 405.02,
            decode_tps: 218.96,
            graph_captures: 1,
            graph_replays: 31,
            arena_vram_mib: 512.25,
            device_used_vram_mib: 1850.50,
            peak_vram_mib: 1850.50,
            vram_budget_mib: 5500.00,
            kv_blocks_used: 3,
            kv_dtype: "fp16".to_string(),
            l2_window_mib: 0,
            free_os_ram_mib: 8192.50,
        };
        let json = m.to_json();
        for key in [
            "\"model_arch\":\"qwen2\"",
            "\"prompt_tokens\":5",
            "\"generated_tokens\":32",
            "\"stop_reason\":\"max_tokens\"",
            "\"ttft_ms\":12.345",
            "\"tpot_ms\":4.567",
            "\"prefill_tps\":405.02",
            "\"decode_tps\":218.96",
            "\"graph_captures\":1",
            "\"graph_replays\":31",
            "\"arena_vram_mib\":512.25",
            "\"device_used_vram_mib\":1850.50",
            "\"peak_vram_mib\":1850.50",
            "\"vram_budget_mib\":5500.00",
            "\"kv_blocks_used\":3",
            "\"kv_dtype\":\"fp16\"",
            "\"l2_window_mib\":0",
            "\"free_os_ram_mib\":8192.50",
        ] {
            assert!(json.contains(key), "missing {key} in {json}");
        }
    }
}
