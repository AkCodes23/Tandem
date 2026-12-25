use std::env;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::thread;

use tandem::json::json_escape;
use tandem::model::{KvDType, StopReason};
use tandem::model::scratch::{MAX_BATCH_SEQS, MAX_LOGIT_ROWS};
use tandem::model::dflash::{DraftFile, DraftModel};
use tandem::prefix_store::{Opened, PromptKeeper, StoreOptions, fingerprint_around, store_key};
use tandem::scheduler::{AdmissionConfig, BatcherConfig, ContinuousBatcher, DEFAULT_DEADLINE_MS};
use tandem::server::http::SharedState;
use tandem::server::{
    ApiKey, ChannelBackend, EngineCommand, HttpServer, LoopConfig, ServeLoop, ServerConfig, served_addresses,
};
use tandem::speculative::{DEFAULT_MAX_DRAFT_TOKENS, DraftConfig};
use tandem::{
    BENCH_BW_PTX, BenchHwConfig, CudaContext, CudaGraphRunner, DEFAULT_BENCH_RUNS,
    DEFAULT_ENGINE_VRAM_CEILING_BYTES, DEFAULT_WDDM_RESERVE_BYTES, DeviceInfo, DeviceOrdinal,
    DeviceStepState, GenerateOptions, InferenceEngine, LaunchConfig, LoadedModel,
    MIN_WDDM_RESERVE_BYTES, SamplerConfig, SmokeReport, VramArena, VramBudget, VramRequest, format_bench_hw_json,
    format_bench_hw_text, inspect_gguf, query_device_info, run_hw_benchmarks, run_smoke_test,
};

const DEFAULT_SMOKE_COUNT: usize = 65_536;
const BYTES_PER_MIB: usize = 1024 * 1024;
const MIN_WAITING_REQUESTS: usize = 32;
const WAITING_REQUESTS_PER_SLOT: usize = 4;
const API_KEY_VARIABLE: &str = "TANDEM_API_KEY";
const SPARE_CONNECTIONS: usize = 24;
const DEFAULT_PROMPT_STORE_MIB: usize = 4096;


#[derive(Debug, Clone, PartialEq)]
enum CliCommand {
    Help,
    Info {
        ordinal: DeviceOrdinal,
        json: bool,
    },
    Smoke {
        ordinal: DeviceOrdinal,
        n: usize,
        json: bool,
    },
    BenchHw {
        ordinal: DeviceOrdinal,
        runs: usize,
        json: bool,
        skip_nvme: bool,
    },
    BenchGraph {
        ordinal: DeviceOrdinal,
        iters: usize,
        json: bool,
    },
    Inspect {
        path: String,
    },
    Run {
        ordinal: DeviceOrdinal,
        model: String,
        prompt: String,
        max_tokens: usize,
        ctx: Option<usize>,
        kv_dtype: Option<KvDType>,
        l2_window_mib: usize,
        gpu_layers: Option<usize>,
        vram_limit_mib: Option<usize>,
        vram_reserve_mib: usize,
        full_context: bool,
        draft_model: Option<String>,
        temp: f32,
        top_k: usize,
        top_p: f32,
        repeat_penalty: f32,
        seed: u64,
        draft_tokens: usize,
        json: bool,
    },
    Serve {
        ordinal: DeviceOrdinal,
        model: String,
        host: String,
        port: u16,
        max_batch: usize,
        deadline_ms: u64,
        ctx: usize,
        kv_dtype: Option<KvDType>,
        l2_window_mib: usize,
        gpu_layers: Option<usize>,
        vram_limit_mib: Option<usize>,
        vram_reserve_mib: usize,
        full_context: bool,
        draft_model: Option<String>,
        draft_tokens: usize,
        prompt_store: Option<StoreOptions>,
        api_key: Option<ApiKey>,
    },
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let command = match parse_args(&args) {
        Ok(cmd) => cmd,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{}", usage_text());
            return ExitCode::from(2);
        }
    };

    match command {
        CliCommand::Help => {
            println!("{}", usage_text());
            ExitCode::SUCCESS
        }
        CliCommand::Info { ordinal, json } => match query_device_info(ordinal) {
            Ok(info) => {
                if json {
                    println!("{}", format_info_json(&info));
                } else {
                    print!("{}", format_info_text(&info));
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        CliCommand::Smoke { ordinal, n, json } => match run_smoke_test(ordinal, n) {
            Ok(report) => {
                if json {
                    println!("{}", format_smoke_json(&report));
                } else {
                    println!("{}", format_smoke_text(&report));
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        CliCommand::BenchHw {
            ordinal,
            runs,
            json,
            skip_nvme,
        } => {
            let config = BenchHwConfig {
                ordinal,
                runs,
                skip_nvme,
                ..BenchHwConfig::default()
            };
            match run_hw_benchmarks(config) {
                Ok(report) => {
                    if json {
                        println!("{}", format_bench_hw_json(&report));
                    } else {
                        print!("{}", format_bench_hw_text(&report));
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        CliCommand::BenchGraph {
            ordinal,
            iters,
            json,
        } => match run_bench_graph(ordinal, iters) {
            Ok((line, json_line)) => {
                if json {
                    println!("{json_line}");
                } else {
                    println!("{line}");
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        CliCommand::Inspect { path } => match inspect_gguf(&path) {
            Ok((_gguf, summary)) => {
                print!("{}", summary.format_report());
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        CliCommand::Run {
            ordinal,
            model,
            prompt,
            max_tokens,
            ctx,
            kv_dtype,
            l2_window_mib,
            gpu_layers,
            vram_limit_mib,
            vram_reserve_mib,
            full_context,
            draft_model,
            temp,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            draft_tokens,
            json,
        } => {
            let sampler = SamplerConfig {
                temperature: temp,
                top_k,
                top_p,
                repeat_penalty,
                seed,
            };
            let draft = match draft_tokens {
                0 => DraftConfig::OFF,
                _ => DraftConfig::STANDARD,
            };
            let options = GenerateOptions {
                prompt,
                max_tokens,
                sampler,
                stop_on_eos: true,
                add_bos: None,
            };
            match run_inference(
                ordinal,
                &model,
                ctx,
                kv_dtype,
                l2_window_mib,
                gpu_layers,
                vram_request(vram_limit_mib, vram_reserve_mib, full_context),
                draft_model.as_deref(),
                &options,
                draft,
            ) {
                Ok((result, gpu_l, cpu_l, pcie_h2d, pcie_d2h, pcie_per_tok)) => {
                    if json {
                        let out = format!(
                            "{{\"text\":\"{}\",\"generated_token_ids\":{:?},\"prompt_token_ids\":{:?},\"gpu_layers\":{gpu_l},\"cpu_layers\":{cpu_l},\"pcie_h2d_bytes\":{pcie_h2d},\"pcie_d2h_bytes\":{pcie_d2h},\"pcie_bytes_per_token\":{pcie_per_tok:.1},\"speculative\":{{\"enabled\":{},\"rounds\":{},\"drafted\":{},\"accepted\":{},\"accept_rate_pct\":{:.2}}},\"metrics\":{}}}",
                            json_escape(&result.text),
                            result.generated_tokens,
                            result.prompt_tokens,
                            draft.is_enabled(),
                            result.draft.rounds,
                            result.draft.drafted,
                            result.draft.accepted,
                            result.draft.accept_rate_pct(),
                            result.metrics.to_json(),
                        );
                        println!("{out}");
                    } else {
                        println!("{}", result.text);
                        eprintln!(
                            "\n[tandem] arch={} kv={} l2_mib={} layers={gpu_l}gpu+{cpu_l}cpu pcie_act={pcie_per_tok:.0}B/tok prompt={} gen={} ttft={:.2}ms decode={:.2} tok/s captures={} replays={} arena_vram={:.2} MiB dev_vram={:.2} MiB kv_blocks={} spec={}/{} accepted ({:.1}%) over {} rounds",
                            result.metrics.model_arch,
                            result.metrics.kv_dtype,
                            result.metrics.l2_window_mib,
                            result.metrics.prompt_tokens,
                            result.metrics.generated_tokens,
                            result.metrics.ttft_ms,
                            result.metrics.decode_tps,
                            result.metrics.graph_captures,
                            result.metrics.graph_replays,
                            result.metrics.arena_vram_mib,
                            result.metrics.device_used_vram_mib,
                            result.metrics.kv_blocks_used,
                            result.draft.accepted,
                            result.draft.drafted,
                            result.draft.accept_rate_pct(),
                            result.draft.rounds,
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        CliCommand::Serve {
            ordinal,
            model,
            host,
            port,
            max_batch,
            deadline_ms,
            ctx,
            kv_dtype,
            l2_window_mib,
            gpu_layers,
            vram_limit_mib,
            vram_reserve_mib,
            full_context,
            draft_model,
            draft_tokens,
            prompt_store,
            api_key,
        } => match run_serve(
            ordinal,
            model,
            host,
            port,
            max_batch,
            deadline_ms,
            ctx,
            kv_dtype,
            l2_window_mib,
            gpu_layers,
            vram_request(vram_limit_mib, vram_reserve_mib, full_context),
            draft_model.as_deref(),
            draft_tokens,
            prompt_store,
            api_key,
        ) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
    }
}

fn parse_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let options = args.iter().filter(|argument| argument.starts_with('-'));
    parse_command(args)
        .map_err(|message| options.fold(message, |message, option| message.replace(option, option_name(option))))
}

fn parse_command(args: &[String]) -> std::result::Result<CliCommand, String> {
    let Some(first) = args.first() else {
        return Err("missing subcommand".to_string());
    };

    match first.as_str() {
        "--help" | "-h" | "help" => {
            if args.len() > 1 {
                return Err(format!("unexpected argument '{}'", args[1]));
            }
            Ok(CliCommand::Help)
        }
        "info" => parse_info_args(&args[1..]),
        "smoke" => parse_smoke_args(&args[1..]),
        "bench-hw" => parse_bench_hw_args(&args[1..]),
        "bench-graph" => parse_bench_graph_args(&args[1..]),
        "inspect" => {
            if args.len() != 2 || args[1].starts_with("--") {
                return Err("usage: tandem inspect <model.gguf>".to_string());
            }
            Ok(CliCommand::Inspect {
                path: args[1].clone(),
            })
        }
        "run" => parse_run_args(&args[1..]),
        "serve" => parse_serve_args(&args[1..]),
        other => Err(format!("unknown subcommand '{}'", option_name(other))),
    }
}

fn parse_info_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let mut json = false;
    let mut ordinal: u32 = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--device" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                ordinal = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --device value '{value}'"))?;
                i += 2;
            }
            "--help" | "-h" => return Ok(CliCommand::Help),
            other => return Err(format!("unknown option '{}' for 'info'", option_name(other))),
        }
    }
    Ok(CliCommand::Info {
        ordinal: DeviceOrdinal(ordinal),
        json,
    })
}

fn parse_smoke_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let mut json = false;
    let mut n = DEFAULT_SMOKE_COUNT;
    let mut ordinal: u32 = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--n" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --n".to_string())?;
                n = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --n value '{value}'"))?;
                if n == 0 {
                    return Err("--n must be greater than 0".to_string());
                }
                i += 2;
            }
            "--device" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                ordinal = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --device value '{value}'"))?;
                i += 2;
            }
            "--help" | "-h" => return Ok(CliCommand::Help),
            other => return Err(format!("unknown option '{}' for 'smoke'", option_name(other))),
        }
    }
    Ok(CliCommand::Smoke {
        ordinal: DeviceOrdinal(ordinal),
        n,
        json,
    })
}

fn parse_bench_hw_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let mut json = false;
    let mut skip_nvme = false;
    let mut runs = DEFAULT_BENCH_RUNS;
    let mut ordinal: u32 = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--skip-nvme" => {
                skip_nvme = true;
                i += 1;
            }
            "--runs" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --runs".to_string())?;
                runs = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --runs value '{value}'"))?;
                if runs == 0 {
                    return Err("--runs must be greater than 0".to_string());
                }
                i += 2;
            }
            "--device" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                ordinal = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --device value '{value}'"))?;
                i += 2;
            }
            "--help" | "-h" => return Ok(CliCommand::Help),
            other => return Err(format!("unknown option '{}' for 'bench-hw'", option_name(other))),
        }
    }
    Ok(CliCommand::BenchHw {
        ordinal: DeviceOrdinal(ordinal),
        runs,
        json,
        skip_nvme,
    })
}

fn parse_bench_graph_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let mut json = false;
    let mut iters: usize = 1000;
    let mut ordinal: u32 = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--iters" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --iters".to_string())?;
                iters = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value '{value}'"))?;
                if iters == 0 {
                    return Err("--iters must be greater than 0".to_string());
                }
                i += 2;
            }
            "--device" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                ordinal = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --device value '{value}'"))?;
                i += 2;
            }
            "--help" | "-h" => return Ok(CliCommand::Help),
            other => return Err(format!("unknown option '{}' for 'bench-graph'", option_name(other))),
        }
    }
    Ok(CliCommand::BenchGraph {
        ordinal: DeviceOrdinal(ordinal),
        iters,
        json,
    })
}

fn run_bench_graph(ordinal: DeviceOrdinal, iters: usize) -> tandem::Result<(String, String)> {
    const OPS_PER_GRAPH: usize = 200;
    const DELTA: f32 = 0.25;

    let ctx = CudaContext::new(ordinal)?;
    let budget = VramBudget::query(
        &ctx,
        DEFAULT_ENGINE_VRAM_CEILING_BYTES,
        DEFAULT_WDDM_RESERVE_BYTES,
    )?;
    let mut arena = VramArena::new(&ctx, &budget, 4096, 4096, 64 * 1024)?;
    let x_slice = arena.alloc_scratch(256 * 4)?;
    arena.copy_from_host_at(&ctx, x_slice.byte_offset, &[0u8; 256 * 4])?;

    let stream = ctx.create_stream()?;
    let module = ctx.load_ptx(BENCH_BW_PTX)?;
    let kernel = module.function("tiny_add_scalar")?;
    let launch_cfg = LaunchConfig::linear_1d(256, 256)?;

    let mut runner = CudaGraphRunner::new(&ctx)?;
    let mut x_ptr = x_slice.ptr.as_raw();
    let mut delta = DELTA;
    runner.capture(&stream, |s| {
        for _ in 0..OPS_PER_GRAPH {
            let mut params: [*mut std::ffi::c_void; 2] = [
                (&mut x_ptr as *mut u64).cast(),
                (&mut delta as *mut f32).cast(),
            ];
            // SAFETY: x_ptr points inside live arena scratchpad; delta is by-value scalar copied at capture.
            unsafe {
                kernel.launch(s, launch_cfg, &mut params)?;
            }
        }
        Ok(())
    })?;

    // Warmup
    let vram_before = ctx.mem_info()?.free_bytes;
    let mut times_ms = Vec::with_capacity(7);
    let step_state = DeviceStepState::default();
    for iter in 0..iters {
        arena.reset_scratch();
        let _ = arena.alloc_scratch(256 * 4)?;
        let mut st = step_state;
        st.pos = iter as u32;
        runner.update_step_state(&stream, &st)?;
        let t0 = std::time::Instant::now();
        // SAFETY: arena and module outlive stream sync.
        unsafe {
            runner.replay(&stream)?;
        }
        stream.synchronize()?;
        if iter >= iters.saturating_sub(7) {
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let vram_after = ctx.mem_info()?.free_bytes;
    let mut out_bytes = [0u8; 4];
    arena.copy_to_host_at(&ctx, x_slice.byte_offset, &mut out_bytes)?;
    let actual = f32::from_le_bytes(out_bytes);
    let expected = (iters as f32) * (OPS_PER_GRAPH as f32) * DELTA;
    if (actual - expected).abs() > 1e-2 {
        return Err(tandem::TandemError::verification_failed(
            "run_bench_graph",
            format!("expected {expected}, got {actual}"),
        ));
    }

    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = times_ms[times_ms.len() / 2];
    let stats = arena.stats();
    let vram_drift = vram_after as i128 - vram_before as i128;
    let line = format!(
        "BENCH_GRAPH_OK iters={iters} ops={OPS_PER_GRAPH} median_ms={median_ms:.4} captures={} replays={} alloc_count={} vram_drift_bytes={vram_drift} value={actual}",
        runner.captures(),
        runner.replays(),
        stats.alloc_count,
    );
    let json_line = format!(
        "{{\"status\":\"BENCH_GRAPH_OK\",\"iters\":{iters},\"ops\":{OPS_PER_GRAPH},\"median_ms\":{median_ms:.6},\"captures\":{},\"replays\":{},\"alloc_count\":{},\"vram_drift_bytes\":{vram_drift},\"actual\":{actual},\"expected\":{expected}}}",
        runner.captures(),
        runner.replays(),
        stats.alloc_count,
    );
    Ok((line, json_line))
}

fn waiting_limit(max_batch: usize) -> usize {
    max_batch.saturating_mul(WAITING_REQUESTS_PER_SLOT).max(MIN_WAITING_REQUESTS)
}

fn connection_limit(max_batch: usize) -> usize {
    max_batch + waiting_limit(max_batch) + SPARE_CONNECTIONS
}

fn parse_kv_dtype(value: &str) -> std::result::Result<Option<KvDType>, String> {
    if value.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    KvDType::parse_cli(value).map(Some)
}

fn parse_vram_limit(value: Option<&String>) -> std::result::Result<usize, String> {
    let value = value.ok_or_else(|| "missing value for --vram-limit-mib".to_string())?;
    value
        .parse::<usize>()
        .ok()
        .filter(|mib| *mib > 0 && mib.checked_mul(BYTES_PER_MIB).is_some())
        .ok_or_else(|| format!("invalid --vram-limit-mib value '{value}'"))
}

fn parse_vram_reserve(value: Option<&String>) -> std::result::Result<usize, String> {
    const LEAST_MIB: usize = MIN_WDDM_RESERVE_BYTES / BYTES_PER_MIB;
    let value = value.ok_or_else(|| "missing value for --vram-reserve-mib".to_string())?;
    value
        .parse::<usize>()
        .ok()
        .filter(|mib| *mib >= LEAST_MIB && mib.checked_mul(BYTES_PER_MIB).is_some())
        .ok_or_else(|| format!("invalid --vram-reserve-mib value '{value}', expected {LEAST_MIB} or more"))
}

fn vram_request(limit_mib: Option<usize>, reserve_mib: usize, full_context: bool) -> VramRequest {
    VramRequest {
        limit_bytes: limit_mib.map(|mib| mib * BYTES_PER_MIB),
        reserve_bytes: reserve_mib * BYTES_PER_MIB,
        full_context,
    }
}

fn parse_prompt_store(dir: Option<&String>, mib: usize) -> std::result::Result<StoreOptions, String> {
    let dir = dir
        .filter(|dir| !dir.is_empty() && !dir.starts_with("--"))
        .ok_or_else(|| "missing value for --prefix-cache-dir".to_string())?;
    Ok(StoreOptions { dir: PathBuf::from(dir), limit_bytes: (mib * BYTES_PER_MIB) as u64 })
}

fn parse_prompt_store_mib(value: Option<&String>) -> std::result::Result<usize, String> {
    let value = value.ok_or_else(|| "missing value for --prefix-cache-mib".to_string())?;
    value
        .parse::<usize>()
        .ok()
        .filter(|mib| *mib > 0 && mib.checked_mul(BYTES_PER_MIB).is_some())
        .ok_or_else(|| format!("invalid --prefix-cache-mib value '{value}'"))
}

fn option_name(argument: &str) -> &str {
    argument.split('=').next().unwrap_or_default()
}

fn draft_model_for(
    draft_model: Option<String>,
    draft_tokens: usize,
) -> std::result::Result<Option<String>, String> {
    match draft_model.is_some() && draft_tokens == 0 {
        true => Err("--draft-model and --no-draft cannot be used together".to_string()),
        false => Ok(draft_model),
    }
}

fn parse_run_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let mut ordinal: u32 = 0;
    let mut model: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 32;
    let mut ctx: Option<usize> = None;
    let mut kv_dtype: Option<KvDType> = None;
    let mut l2_window_mib: usize = 0;
    let mut gpu_layers: Option<usize> = None;
    let mut vram_limit_mib: Option<usize> = None;
    let mut vram_reserve_mib = DEFAULT_WDDM_RESERVE_BYTES / BYTES_PER_MIB;
    let mut full_context = false;
    let mut draft_model: Option<String> = None;
    let mut temp: f32 = 0.0;
    let mut top_k: usize = 40;
    let mut top_p: f32 = 0.95;
    let mut repeat_penalty: f32 = 1.0;
    let mut seed: u64 = SamplerConfig::default().seed;
    let mut draft_tokens = DEFAULT_MAX_DRAFT_TOKENS;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                let value = args
                    .get(i + 1)
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| "missing value for --model".to_string())?;
                model = Some(value.clone());
                i += 2;
            }
            "--prompt" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --prompt".to_string())?;
                prompt = Some(value.clone());
                i += 2;
            }
            "--max-tokens" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --max-tokens".to_string())?;
                max_tokens = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-tokens value '{value}'"))?;
                if max_tokens == 0 {
                    return Err("--max-tokens must be greater than 0".to_string());
                }
                i += 2;
            }
            "--ctx" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --ctx".to_string())?;
                let c = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ctx value '{value}'"))?;
                if c == 0 {
                    return Err("--ctx must be greater than 0".to_string());
                }
                ctx = Some(c);
                i += 2;
            }
            "--kv-dtype" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --kv-dtype".to_string())?;
                kv_dtype = parse_kv_dtype(value)?;
                i += 2;
            }
            "--l2-window-mib" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --l2-window-mib".to_string())?;
                l2_window_mib = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --l2-window-mib value '{value}'"))?;
                i += 2;
            }
            "--gpu-layers" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --gpu-layers".to_string())?;
                let n = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --gpu-layers value '{value}'"))?;
                gpu_layers = Some(n);
                i += 2;
            }
            "--vram-limit-mib" => {
                vram_limit_mib = Some(parse_vram_limit(args.get(i + 1))?);
                i += 2;
            }
            "--vram-reserve-mib" => {
                vram_reserve_mib = parse_vram_reserve(args.get(i + 1))?;
                i += 2;
            }
            "--draft-model" => {
                let path = args.get(i + 1).filter(|path| !path.is_empty() && !path.starts_with("--"));
                draft_model = Some(path.ok_or_else(|| "missing value for --draft-model".to_string())?.clone());
                i += 2;
            }
            "--temp" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --temp".to_string())?;
                temp = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --temp value '{value}'"))?;
                if !temp.is_finite() || temp < 0.0 {
                    return Err("--temp must be finite and >= 0".to_string());
                }
                i += 2;
            }
            "--top-k" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --top-k".to_string())?;
                top_k = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --top-k value '{value}'"))?;
                i += 2;
            }
            "--top-p" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --top-p".to_string())?;
                top_p = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --top-p value '{value}'"))?;
                if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                    return Err("--top-p must be in (0.0, 1.0]".to_string());
                }
                i += 2;
            }
            "--repeat-penalty" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --repeat-penalty".to_string())?;
                repeat_penalty = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --repeat-penalty value '{value}'"))?;
                if !repeat_penalty.is_finite() || repeat_penalty <= 0.0 {
                    return Err("--repeat-penalty must be finite and > 0".to_string());
                }
                i += 2;
            }
            "--seed" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --seed".to_string())?;
                seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value '{value}'"))?;
                i += 2;
            }
            "--full-context" => {
                full_context = true;
                i += 1;
            }
            "--no-draft" => {
                draft_tokens = 0;
                i += 1;
            }
            "--device" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                ordinal = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --device value '{value}'"))?;
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--help" | "-h" => return Ok(CliCommand::Help),
            other => return Err(format!("unknown option '{}' for 'run'", option_name(other))),
        }
    }

    let model = model.ok_or_else(|| "missing required --model <gguf>".to_string())?;
    let prompt = prompt.ok_or_else(|| "missing required --prompt <text>".to_string())?;

    Ok(CliCommand::Run {
        ordinal: DeviceOrdinal(ordinal),
        model,
        prompt,
        max_tokens,
        ctx,
        kv_dtype,
        l2_window_mib,
        gpu_layers,
        vram_limit_mib,
        vram_reserve_mib,
        full_context,
        draft_model: draft_model_for(draft_model, draft_tokens)?,
        temp,
        top_k,
        top_p,
        repeat_penalty,
        seed,
        draft_tokens,
        json,
    })
}

fn parse_serve_args(args: &[String]) -> std::result::Result<CliCommand, String> {
    let mut ordinal: u32 = 0;
    let mut model: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut max_batch: usize = 8;
    let mut deadline_ms = DEFAULT_DEADLINE_MS;
    let mut ctx: usize = 2048;
    let mut kv_dtype: Option<KvDType> = None;
    let mut l2_window_mib: usize = 0;
    let mut gpu_layers: Option<usize> = None;
    let mut vram_limit_mib: Option<usize> = None;
    let mut vram_reserve_mib = DEFAULT_WDDM_RESERVE_BYTES / BYTES_PER_MIB;
    let mut full_context = false;
    let mut draft_model: Option<String> = None;
    let mut draft_tokens = DEFAULT_MAX_DRAFT_TOKENS;
    let mut prompt_dir: Option<Option<&String>> = None;
    let mut prompt_mib = DEFAULT_PROMPT_STORE_MIB;
    let mut api_key = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                let value = args
                    .get(i + 1)
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| "missing value for --model".to_string())?;
                model = Some(value.clone());
                i += 2;
            }
            "--host" => {
                let value = args
                    .get(i + 1)
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| "missing value for --host".to_string())?;
                host = value.clone();
                i += 2;
            }
            "--port" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --port".to_string())?;
                port = value
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port value '{value}'"))?;
                i += 2;
            }
            "--max-batch" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --max-batch".to_string())?;
                max_batch = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-batch value '{value}'"))?;
                if max_batch == 0 {
                    return Err("--max-batch must be greater than 0".to_string());
                }
                i += 2;
            }
            "--deadline-ms" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --deadline-ms".to_string())?;
                deadline_ms = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --deadline-ms value '{value}'"))?;
                if deadline_ms == 0 {
                    return Err("--deadline-ms must be greater than 0".to_string());
                }
                i += 2;
            }
            "--ctx" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --ctx".to_string())?;
                ctx = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ctx value '{value}'"))?;
                if ctx == 0 {
                    return Err("--ctx must be greater than 0".to_string());
                }
                i += 2;
            }
            "--kv-dtype" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --kv-dtype".to_string())?;
                kv_dtype = parse_kv_dtype(value)?;
                i += 2;
            }
            "--l2-window-mib" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --l2-window-mib".to_string())?;
                l2_window_mib = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --l2-window-mib value '{value}'"))?;
                i += 2;
            }
            "--gpu-layers" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --gpu-layers".to_string())?;
                let n = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --gpu-layers value '{value}'"))?;
                gpu_layers = Some(n);
                i += 2;
            }
            "--vram-limit-mib" => {
                vram_limit_mib = Some(parse_vram_limit(args.get(i + 1))?);
                i += 2;
            }
            "--vram-reserve-mib" => {
                vram_reserve_mib = parse_vram_reserve(args.get(i + 1))?;
                i += 2;
            }
            "--draft-model" => {
                let path = args.get(i + 1).filter(|path| !path.is_empty() && !path.starts_with("--"));
                draft_model = Some(path.ok_or_else(|| "missing value for --draft-model".to_string())?.clone());
                i += 2;
            }
            "--device" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --device".to_string())?;
                ordinal = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --device value '{value}'"))?;
                i += 2;
            }
            "--api-key" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --api-key".to_string())?;
                api_key = Some(ApiKey::new(value)?);
                i += 2;
            }
            "--full-context" => {
                full_context = true;
                i += 1;
            }
            "--no-draft" => {
                draft_tokens = 0;
                i += 1;
            }
            "--prefix-cache-dir" => {
                prompt_dir = Some(args.get(i + 1));
                i += 2;
            }
            "--prefix-cache-mib" => {
                prompt_mib = parse_prompt_store_mib(args.get(i + 1))?;
                i += 2;
            }
            "--help" | "-h" => return Ok(CliCommand::Help),
            other => return Err(format!("unknown option '{}' for 'serve'", option_name(other))),
        }
    }

    let model = model.ok_or_else(|| "missing required --model <gguf>".to_string())?;
    Ok(CliCommand::Serve {
        ordinal: DeviceOrdinal(ordinal),
        model,
        host,
        port,
        max_batch,
        deadline_ms,
        ctx,
        kv_dtype,
        l2_window_mib,
        gpu_layers,
        vram_limit_mib,
        vram_reserve_mib,
        full_context,
        draft_model: draft_model_for(draft_model, draft_tokens)?,
        draft_tokens,
        prompt_store: prompt_dir.map(|dir| parse_prompt_store(dir, prompt_mib)).transpose()?,
        api_key,
    })
}

fn server_key(
    given: Option<ApiKey>,
    variable: std::result::Result<String, std::env::VarError>,
) -> tandem::Result<Option<ApiKey>> {
    let refused = |reason: &str| {
        tandem::TandemError::invalid_input("run_serve", format!("{API_KEY_VARIABLE}: {reason}"))
    };
    match (given, variable) {
        (None, Ok(key)) => ApiKey::new(&key).map(Some).map_err(|reason| refused(&reason)),
        (None, Err(std::env::VarError::NotUnicode(_))) => Err(refused("the value is not valid UTF-8")),
        (given, _) => Ok(given),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_serve(
    ordinal: DeviceOrdinal,
    model_path: String,
    host: String,
    port: u16,
    max_batch: usize,
    deadline_ms: u64,
    ctx_cap: usize,
    kv_dtype: Option<KvDType>,
    l2_window_mib: usize,
    gpu_layers: Option<usize>,
    vram: VramRequest,
    draft_model: Option<&str>,
    draft_tokens: usize,
    prompt_store: Option<StoreOptions>,
    api_key: Option<ApiKey>,
) -> tandem::Result<()> {
    let api_key = server_key(api_key, std::env::var(API_KEY_VARIABLE))?;
    let defaults = ServerConfig::default();
    let server_config = ServerConfig {
        bind_addr: format!("{host}:{port}"),
        api_key,
        max_deadline_ms: defaults.max_deadline_ms.max(deadline_ms),
        ..defaults
    };
    let addresses = served_addresses(&server_config)?;
    let listener = TcpListener::bind(&addresses[..]).map_err(|err| {
        tandem::TandemError::invalid_input(
            "run_serve",
            format!("failed to bind '{}': {err}", server_config.bind_addr),
        )
    })?;
    let model_id = std::path::Path::new(&model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tandem-model")
        .to_string();
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<tandem::Result<ServeReady>>(1);
    let shared = SharedState::default();
    let shared_for_engine = shared.clone();
    let _ctrl_guard = ConsoleCtrlGuard::install(cmd_tx.clone());

    let model_id_thread = model_id.clone();
    let model_path_thread = model_path.clone();
    let draft_model = draft_model.map(str::to_string);
    let engine_thread = thread::Builder::new()
        .name("tandem-cuda-engine".to_string())
        .spawn(move || {
            let built = build_serve_loop(
                ordinal,
                &model_path_thread,
                model_id_thread,
                max_batch,
                deadline_ms,
                ctx_cap,
                kv_dtype,
                l2_window_mib,
                gpu_layers,
                vram,
                draft_model.as_deref(),
                draft_tokens,
                prompt_store,
                shared_for_engine,
            );
            let mut serve_loop = match built {
                Ok((serve_loop, ready)) => {
                    let _ = ready_tx.send(Ok(ready));
                    serve_loop
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return Ok(());
                }
            };
            let outcome = serve_loop.run(&cmd_rx);
            if outcome.is_err() {
                std::mem::forget(serve_loop);
            }
            outcome
        })
        .map_err(|err| {
            tandem::TandemError::invalid_input(
                "run_serve",
                format!("failed to spawn CUDA engine thread: {err}"),
            )
        })?;

    let ready = ready_rx
        .recv()
        .map_err(|_| {
            tandem::TandemError::invalid_input("run_serve", "engine thread exited during startup")
        })??;

    let backend = Arc::new(ChannelBackend::new(cmd_tx).with_shared(shared));
    let server_config = ServerConfig { max_connections: connection_limit(ready.max_batch), ..server_config };
    let mut server = HttpServer::start_with_listener(server_config, listener, backend)?;

    eprintln!(
        "[tandem] serving model={model_id} ({}gpu+{}cpu kv={} kv_blocks={} ctx={} max_batch={} deadline_ms={deadline_ms}) at http://{}",
        ready.gpu_layers,
        ready.cpu_layers,
        ready.kv_dtype.as_str(),
        ready.kv_blocks,
        ready.max_context,
        ready.max_batch,
        server.local_addr()
    );

    let outcome = engine_thread.join();
    server.shutdown();
    outcome.unwrap_or_else(|_| {
        Err(tandem::TandemError::invalid_input("run_serve", "the engine thread stopped unexpectedly"))
    })
}

/// What the engine thread reports once the model is resident.
struct ServeReady {
    gpu_layers: usize,
    cpu_layers: usize,
    kv_dtype: KvDType,
    kv_blocks: usize,
    max_context: usize,
    max_batch: usize,
}

fn load_with_store(
    ordinal: DeviceOrdinal,
    model_path: &str,
    draft_model: Option<&str>,
    options: Option<&StoreOptions>,
    load: impl FnOnce(&CudaContext) -> tandem::Result<InferenceEngine>,
) -> tandem::Result<(InferenceEngine, Option<PromptKeeper<EngineCommand>>)> {
    let ctx = CudaContext::new(ordinal)?;
    let Some(options) = options else {
        return Ok((load(&ctx)?, None));
    };
    let drafter = draft_model.map(std::path::Path::new);
    let (engine, files) = fingerprint_around(std::path::Path::new(model_path), drafter, || load(&ctx))?;
    let opened = match files {
        Some(files) => store_key(files, &engine)
            .and_then(|key| PromptKeeper::open(&ctx, options, key))
            .unwrap_or_else(|err| Opened::Off(err.to_string())),
        None => Opened::Off("a model file could not be read, or it changed while it was loading".to_string()),
    };
    match opened {
        Opened::Ready(keeper) => Ok((engine, Some(keeper))),
        Opened::Off(reason) => {
            eprintln!("[tandem] prompts are not saved in this run: {reason}");
            Ok((engine, None))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_engine(
    ctx: &CudaContext,
    model_path: &str,
    ctx_tokens: Option<usize>,
    kv_dtype: Option<KvDType>,
    l2_window_mib: usize,
    gpu_layers: Option<usize>,
    vram: VramRequest,
    draft_model: Option<&str>,
) -> tandem::Result<InferenceEngine> {
    let file = draft_model.map(DraftFile::open).transpose()?;
    let model = LoadedModel::load_beside(ctx, model_path, ctx_tokens, vram, kv_dtype, gpu_layers, file.as_ref())?;
    if model.narrowed_by_drafter {
        eprintln!(
            "[tandem] the draft model leaves room for a q8_0 KV cache only, so answers can differ from a run without it. \
             --kv-dtype fp16 keeps 16 bits, but may need a smaller --ctx."
        );
    }
    if let Some(short) = model.short_context {
        eprintln!("[tandem] {short}.");
    }
    let drafter = file.map(|file| DraftModel::load(ctx, &file, &model)).transpose()?;
    InferenceEngine::with_drafter(ctx.clone(), model, drafter, l2_window_mib)
}

/// Loads the model on the calling thread and builds the serving loop around it.
#[allow(clippy::too_many_arguments)]
fn build_serve_loop(
    ordinal: DeviceOrdinal,
    model_path: &str,
    model_id: String,
    max_batch: usize,
    deadline_ms: u64,
    ctx_cap: usize,
    kv_dtype: Option<KvDType>,
    l2_window_mib: usize,
    gpu_layers: Option<usize>,
    vram: VramRequest,
    draft_model: Option<&str>,
    draft_tokens: usize,
    prompt_store: Option<StoreOptions>,
    shared: SharedState,
) -> tandem::Result<(ServeLoop<InferenceEngine, PromptKeeper<EngineCommand>>, ServeReady)> {
    let (engine, keeper) = load_with_store(ordinal, model_path, draft_model, prompt_store.as_ref(), |ctx| {
        build_engine(ctx, model_path, Some(ctx_cap), kv_dtype, l2_window_mib, gpu_layers, vram, draft_model)
    })?;
    // One row per sequence must fit in a forward pass, and each wants its own logits.
    let max_batch = max_batch.clamp(1, MAX_BATCH_SEQS.min(MAX_LOGIT_ROWS));
    let max_context = engine.config().max_context_length;
    let ready = ServeReady {
        gpu_layers: engine.gpu_layer_count(),
        cpu_layers: engine.cpu_layer_count(),
        kv_dtype: engine.kv_dtype(),
        kv_blocks: engine.total_kv_blocks(),
        max_context,
        max_batch,
    };
    let batcher = ContinuousBatcher::new(BatcherConfig {
        max_batch_size: max_batch,
        max_context,
        admission: AdmissionConfig {
            max_queue_depth: waiting_limit(max_batch),
            default_deadline_ms: deadline_ms,
            ..AdmissionConfig::default()
        },
        ..BatcherConfig::default()
    })?;
    let config = LoopConfig {
        model_id,
        add_bos: engine.config().add_bos_token,
        max_context,
        default_deadline_ms: deadline_ms,
        draft: if draft_tokens == 0 { DraftConfig::OFF } else { DraftConfig::STANDARD },
        ..LoopConfig::default()
    };
    Ok((ServeLoop::new(engine, batcher, config).with_keeper(keeper).with_shared(shared), ready))
}

#[cfg(windows)]
struct ConsoleCtrlGuard;

#[cfg(windows)]
mod console_ctrl {
    use std::sync::Mutex;
    use std::sync::mpsc::Sender;

    use tandem::server::EngineCommand;

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    const CTRL_CLOSE_EVENT: u32 = 2;
    const CTRL_SHUTDOWN_EVENT: u32 = 6;

    static SHUTDOWN_TX: Mutex<Option<Sender<EngineCommand>>> = Mutex::new(None);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn on_ctrl(ctrl_type: u32) -> i32 {
        if matches!(ctrl_type, CTRL_C_EVENT | CTRL_BREAK_EVENT | CTRL_CLOSE_EVENT | CTRL_SHUTDOWN_EVENT) {
            if let Ok(guard) = SHUTDOWN_TX.try_lock()
                && let Some(tx) = guard.as_ref()
            {
                let _ = tx.send(EngineCommand::Shutdown);
            }
            return 1;
        }
        0
    }

    pub fn install(tx: Sender<EngineCommand>) {
        if let Ok(mut guard) = SHUTDOWN_TX.lock() {
            *guard = Some(tx);
        }
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(on_ctrl), 1);
        }
    }

    pub fn uninstall() {
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(on_ctrl), 0);
        }
        if let Ok(mut guard) = SHUTDOWN_TX.lock() {
            *guard = None;
        }
    }
}

#[cfg(windows)]
impl ConsoleCtrlGuard {
    fn install(tx: mpsc::Sender<EngineCommand>) -> Self {
        console_ctrl::install(tx);
        Self
    }
}

#[cfg(windows)]
impl Drop for ConsoleCtrlGuard {
    fn drop(&mut self) {
        console_ctrl::uninstall();
    }
}

#[cfg(not(windows))]
struct ConsoleCtrlGuard;

#[cfg(not(windows))]
impl ConsoleCtrlGuard {
    fn install(_tx: mpsc::Sender<EngineCommand>) -> Self {
        Self
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inference(
    ordinal: DeviceOrdinal,
    model_path: &str,
    ctx_override: Option<usize>,
    kv_dtype: Option<KvDType>,
    l2_window_mib: usize,
    gpu_layers: Option<usize>,
    vram: VramRequest,
    draft_model: Option<&str>,
    options: &GenerateOptions,
    draft: DraftConfig,
) -> tandem::Result<(tandem::GenerateResult, usize, usize, u64, u64, f64)> {
    let ctx = CudaContext::new(ordinal)?;
    let mut engine = build_engine(
        &ctx, model_path, ctx_override, kv_dtype, l2_window_mib, gpu_layers, vram, draft_model,
    )?;
    let result = engine.generate_with(options, draft)?;
    if let (StopReason::ContextFull, Some(short)) = (result.stop_reason, engine.short_context()) {
        eprintln!("[tandem] the answer ended because the context is full. {short}.");
    }
    Ok((
        result,
        engine.gpu_layer_count(),
        engine.cpu_layer_count(),
        engine.pcie_traffic().h2d_bytes,
        engine.pcie_traffic().d2h_bytes,
        engine.pcie_traffic().bytes_per_token(),
    ))
}

fn usage_text() -> &'static str {
    "TANDEM Inference Engine\n\
\n\
Usage:\n\
  tandem info [--json] [--device <ordinal>]\n\
  tandem smoke [--n <count>] [--json] [--device <ordinal>]\n\
  tandem bench-hw [--runs <N>] [--json] [--device <ordinal>] [--skip-nvme]\n\
  tandem bench-graph [--iters <N>] [--json] [--device <ordinal>]\n\
  tandem inspect <model.gguf>\n\
  tandem run --model <gguf> --prompt <text> [--max-tokens N] [--ctx N] [--kv-dtype auto|fp16|q8_0] [--l2-window-mib N] [--gpu-layers N] [--vram-limit-mib N] [--vram-reserve-mib 512] [--full-context] [--draft-model <gguf>] [--temp F] [--top-k N] [--top-p F] [--repeat-penalty F] [--seed N] [--no-draft] [--device <ordinal>] [--json]\n\
  tandem serve --model <gguf> [--host 127.0.0.1] [--port 8080] [--max-batch 8] [--deadline-ms 600000] [--ctx 2048] [--kv-dtype auto|fp16|q8_0] [--l2-window-mib N] [--gpu-layers N] [--vram-limit-mib N] [--vram-reserve-mib 512] [--full-context] [--draft-model <gguf>] [--no-draft] [--prefix-cache-dir <dir>] [--prefix-cache-mib 4096] [--api-key KEY] [--device <ordinal>]\n\
  tandem --help\n\
\n\
A context that does not fit beside the whole model on the GPU is shortened to what fits, down to half of --ctx.\n\
--full-context keeps all of --ctx and runs layers on the CPU instead. --gpu-layers does the same.\n\
TANDEM_API_KEY sets the server key when --api-key is not given."
}

fn bytes_to_mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn format_info_text(info: &DeviceInfo) -> String {
    let l2_mib = info.l2_cache_bytes as f64 / (1024.0 * 1024.0);
    format!(
        "GPU[{}]: {}\n\
Compute Capability: {}.{}\n\
Multiprocessors (SMs): {}\n\
L2 Cache: {:.2} MiB ({} bytes)\n\
VRAM: {:.2} MiB free / {:.2} MiB total ({} / {} bytes)\n\
CUDA Driver Version: {}.{} (raw {})\n\
NVRTC Version: {}\n\
Max Threads/Block: {} | Warp Size: {} | Async Engines: {}\n\
Clocks: GPU {} kHz | Memory {} kHz ({}-bit bus) | PCI {:02x}:{:02x}\n",
        info.ordinal.index(),
        info.name,
        info.compute_capability_major,
        info.compute_capability_minor,
        info.multiprocessor_count,
        l2_mib,
        info.l2_cache_bytes,
        bytes_to_mib(info.free_vram_bytes),
        bytes_to_mib(info.total_vram_bytes),
        info.free_vram_bytes,
        info.total_vram_bytes,
        info.driver_version_major(),
        info.driver_version_minor(),
        info.driver_version,
        info.nvrtc_version,
        info.max_threads_per_block,
        info.warp_size,
        info.async_engine_count,
        info.clock_rate_khz,
        info.memory_clock_rate_khz,
        info.memory_bus_width_bits,
        info.pci_bus_id,
        info.pci_device_id,
    )
}

fn format_info_json(info: &DeviceInfo) -> String {
    format!(
        "{{\
\"ordinal\":{},\
\"name\":\"{}\",\
\"compute_capability\":\"{}.{}\",\
\"compute_capability_major\":{},\
\"compute_capability_minor\":{},\
\"multiprocessor_count\":{},\
\"l2_cache_bytes\":{},\
\"max_persisting_l2_cache_bytes\":{},\
\"max_threads_per_block\":{},\
\"warp_size\":{},\
\"clock_rate_khz\":{},\
\"memory_clock_rate_khz\":{},\
\"memory_bus_width_bits\":{},\
\"async_engine_count\":{},\
\"pci_bus_id\":{},\
\"pci_device_id\":{},\
\"free_vram_bytes\":{},\
\"total_vram_bytes\":{},\
\"driver_version\":{},\
\"driver_version_string\":\"{}.{}\",\
\"nvrtc_version\":\"{}\"\
}}",
        info.ordinal.index(),
        json_escape(&info.name),
        info.compute_capability_major,
        info.compute_capability_minor,
        info.compute_capability_major,
        info.compute_capability_minor,
        info.multiprocessor_count,
        info.l2_cache_bytes,
        info.max_persisting_l2_cache_bytes,
        info.max_threads_per_block,
        info.warp_size,
        info.clock_rate_khz,
        info.memory_clock_rate_khz,
        info.memory_bus_width_bits,
        info.async_engine_count,
        info.pci_bus_id,
        info.pci_device_id,
        info.free_vram_bytes,
        info.total_vram_bytes,
        info.driver_version,
        info.driver_version_major(),
        info.driver_version_minor(),
        info.nvrtc_version,
    )
}

fn format_smoke_text(report: &SmokeReport) -> String {
    format!(
        "SMOKE_OK n={} max_abs_diff={:.6e} elapsed_ms={:.4} device=\"{}\"",
        report.element_count,
        report.max_abs_diff,
        report.kernel_elapsed_ms,
        report.device_name,
    )
}

fn format_smoke_json(report: &SmokeReport) -> String {
    format!(
        "{{\
\"status\":\"SMOKE_OK\",\
\"ordinal\":{},\
\"device_name\":\"{}\",\
\"element_count\":{},\
\"max_abs_diff\":{:.6e},\
\"kernel_elapsed_ms\":{:.6},\
\"vram_free_before_bytes\":{},\
\"vram_free_after_bytes\":{}\
}}",
        report.ordinal.index(),
        json_escape(&report.device_name),
        report.element_count,
        report.max_abs_diff,
        report.kernel_elapsed_ms,
        report.vram_free_before_bytes,
        report.vram_free_after_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parses_valid_cli_commands() {
        assert_eq!(parse_args(&s(&["--help"])), Ok(CliCommand::Help));
        assert_eq!(
            parse_args(&s(&["info"])),
            Ok(CliCommand::Info {
                ordinal: DeviceOrdinal(0),
                json: false,
            })
        );
        assert_eq!(
            parse_args(&s(&["info", "--json", "--device", "1"])),
            Ok(CliCommand::Info {
                ordinal: DeviceOrdinal(1),
                json: true,
            })
        );
        assert_eq!(
            parse_args(&s(&["smoke"])),
            Ok(CliCommand::Smoke {
                ordinal: DeviceOrdinal(0),
                n: DEFAULT_SMOKE_COUNT,
                json: false,
            })
        );
        assert_eq!(
            parse_args(&s(&["smoke", "--n", "1023", "--json"])),
            Ok(CliCommand::Smoke {
                ordinal: DeviceOrdinal(0),
                n: 1023,
                json: true,
            })
        );
        assert_eq!(
            parse_args(&s(&["bench-hw"])),
            Ok(CliCommand::BenchHw {
                ordinal: DeviceOrdinal(0),
                runs: DEFAULT_BENCH_RUNS,
                json: false,
                skip_nvme: false,
            })
        );
        assert_eq!(
            parse_args(&s(&[
                "bench-hw",
                "--runs",
                "9",
                "--json",
                "--device",
                "1",
                "--skip-nvme",
            ])),
            Ok(CliCommand::BenchHw {
                ordinal: DeviceOrdinal(1),
                runs: 9,
                json: true,
                skip_nvme: true,
            })
        );
    }

    #[test]
    fn parses_run_command_defaults_and_overrides() {
        let base = s(&["run", "--model", "m.gguf", "--prompt", "hi"]);
        let Ok(CliCommand::Run { seed, draft_tokens, temp, .. }) = parse_args(&base) else {
            panic!("run should parse");
        };
        assert_eq!(seed, SamplerConfig::default().seed);
        assert_eq!(draft_tokens, DEFAULT_MAX_DRAFT_TOKENS);
        assert_eq!(temp, 0.0);

        let mut with_flags = base.clone();
        with_flags.extend(s(&["--seed", "77", "--no-draft"]));
        let Ok(CliCommand::Run { seed, draft_tokens, .. }) = parse_args(&with_flags) else {
            panic!("run should parse");
        };
        assert_eq!(seed, 77);
        assert_eq!(draft_tokens, 0);
    }

    #[test]
    fn a_draft_model_needs_a_path_and_drafting() {
        for base in [vec!["run", "--model", "m.gguf", "--prompt", "hi"], vec!["serve", "--model", "m.gguf"]] {
            let parse = |extra: &[&str]| parse_args(&s(&[&base[..], extra].concat()));
            let (Ok(CliCommand::Run { draft_model, .. }) | Ok(CliCommand::Serve { draft_model, .. })) =
                parse(&["--draft-model", "d.gguf"])
            else {
                panic!("{base:?} should parse");
            };
            assert_eq!(draft_model.as_deref(), Some("d.gguf"));
            assert!(parse(&["--draft-model"]).is_err());
            assert!(parse(&["--draft-model", "d.gguf", "--no-draft"]).is_err());
        }
    }

    #[test]
    fn rejects_invalid_cli_arguments() {
        assert!(parse_args(&s(&[])).is_err());
        assert!(parse_args(&s(&["unknown"])).is_err());
        assert!(parse_args(&s(&["info", "--bogus"])).is_err());
        assert!(parse_args(&s(&["smoke", "--n", "0"])).is_err());
        assert!(parse_args(&s(&["smoke", "--n", "abc"])).is_err());
        assert!(parse_args(&s(&["smoke", "--n"])).is_err());
        assert!(parse_args(&s(&["bench-hw", "--runs", "0"])).is_err());
        assert!(parse_args(&s(&["bench-hw", "--runs", "abc"])).is_err());
        assert!(parse_args(&s(&["bench-hw", "--runs"])).is_err());
        assert!(parse_args(&s(&["bench-hw", "--bogus"])).is_err());
        assert!(parse_args(&s(&["serve"])).is_err());
        assert!(parse_args(&s(&["serve", "--model", "m.gguf", "--max-batch", "0"])).is_err());
        assert!(parse_args(&s(&["serve", "--model", "m.gguf", "--deadline-ms", "0"])).is_err());
        assert!(parse_args(&s(&["serve", "--model", "m.gguf", "--ctx", "0"])).is_err());
        assert!(parse_args(&s(&["run", "--prompt", "hi"])).is_err());
        assert!(parse_args(&s(&["run", "--model", "m.gguf"])).is_err());
        let run = s(&["run", "--model", "m.gguf", "--prompt", "hi"]);
        let bad = |extra: &[&str]| {
            let mut args = run.clone();
            args.extend(s(extra));
            parse_args(&args)
        };
        assert!(bad(&["--seed"]).is_err());
        assert!(bad(&["--seed", "-1"]).is_err());
        assert!(bad(&["--draft-tokens", "8"]).is_err());
        assert!(bad(&["--temp", "-0.5"]).is_err());
        assert!(bad(&["--top-p", "0"]).is_err());
        assert!(bad(&["--repeat-penalty", "0"]).is_err());
        assert!(bad(&["--max-tokens", "0"]).is_err());
    }

    #[test]
    fn parses_serve_command_defaults_and_overrides() {
        assert_eq!(
            parse_args(&s(&["serve", "--model", "models/qwen.gguf"])),
            Ok(CliCommand::Serve {
                ordinal: DeviceOrdinal(0),
                model: "models/qwen.gguf".to_string(),
                host: "127.0.0.1".to_string(),
                port: 8080,
                max_batch: 8,
                deadline_ms: DEFAULT_DEADLINE_MS,
                ctx: 2048,
                kv_dtype: None,
                l2_window_mib: 0,
                gpu_layers: None,
                vram_limit_mib: None,
                vram_reserve_mib: 512,
                full_context: false,
                draft_model: None,
                draft_tokens: DEFAULT_MAX_DRAFT_TOKENS,
                prompt_store: None,
                api_key: None,
            })
        );
        assert_eq!(
            parse_args(&s(&[
                "serve",
                "--model",
                "m.gguf",
                "--host",
                "0.0.0.0",
                "--port",
                "18088",
                "--max-batch",
                "16",
                "--deadline-ms",
                "5000",
                "--ctx",
                "1024",
                "--api-key",
                "test-key",
                "--no-draft",
            ])),
            Ok(CliCommand::Serve {
                ordinal: DeviceOrdinal(0),
                model: "m.gguf".to_string(),
                host: "0.0.0.0".to_string(),
                port: 18088,
                max_batch: 16,
                deadline_ms: 5000,
                ctx: 1024,
                kv_dtype: None,
                l2_window_mib: 0,
                gpu_layers: None,
                vram_limit_mib: None,
                vram_reserve_mib: 512,
                full_context: false,
                draft_model: None,
                draft_tokens: 0,
                prompt_store: None,
                api_key: ApiKey::new("test-key").ok(),
            })
        );
    }

    #[test]
    fn parses_the_saved_prompt_folder_and_its_size_limit() {
        let store = |args: &[&str]| match parse_args(&s(&[&["serve", "--model", "m.gguf"], args].concat())) {
            Ok(CliCommand::Serve { prompt_store, .. }) => Ok(prompt_store),
            other => Err(format!("{other:?}")),
        };
        let options = |mib: u64| StoreOptions { dir: PathBuf::from("D:/prompts"), limit_bytes: mib << 20 };
        assert_eq!(store(&[]), Ok(None));
        assert_eq!(store(&["--prefix-cache-dir", "D:/prompts"]), Ok(Some(options(4096))));
        let limited = ["--prefix-cache-mib", "512", "--prefix-cache-dir", "D:/prompts"];
        assert_eq!(store(&limited), Ok(Some(options(512))));
        for bad in [&["--prefix-cache-dir"][..], &["--prefix-cache-dir", ""], &["--prefix-cache-mib", "0"]] {
            assert!(store(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_key_comes_from_the_flag_or_else_the_environment() {
        let unset = || Err(std::env::VarError::NotPresent);
        let flag = || ApiKey::new("from-flag").ok();
        let holds = |key: tandem::Result<Option<ApiKey>>, text: &str| key.unwrap() == ApiKey::new(text).ok();
        assert!(server_key(None, unset()).unwrap().is_none());
        assert!(holds(server_key(None, Ok("from-variable".to_string())), "from-variable"));
        assert!(holds(server_key(flag(), Ok("from-variable".to_string())), "from-flag"));
        let refused = server_key(None, Ok("hidden value".to_string())).err().unwrap().to_string();
        assert!(refused.contains("TANDEM_API_KEY") && !refused.contains("hidden"), "{refused}");
    }

    #[test]
    fn a_mistyped_key_option_does_not_print_the_key() {
        let refused = parse_args(&s(&["serve", "--model", "m.gguf", "--api-key=hidden-value"])).unwrap_err();
        assert_eq!(refused, "unknown option '--api-key' for 'serve'");
        let elsewhere: [&[&str]; 6] = [&[], &["run"], &["info"], &["smoke"], &["bench-hw"], &["bench-graph"]];
        for command in elsewhere {
            let refused = parse_args(&s(&[command, &["--api-key=hidden-value"]].concat())).unwrap_err();
            assert!(refused.contains("'--api-key'") && !refused.contains("hidden"), "{refused}");
        }
        let refused = parse_args(&s(&["serve", "--api-key", "hidden value"])).unwrap_err();
        assert!(!refused.contains("hidden"), "{refused}");
    }

    #[test]
    fn no_error_prints_a_key_joined_to_its_option() {
        let joined = "--api-key=Hidden-Value";
        let refused = [
            &["help", joined][..],
            &["inspect", joined],
            &["info", "--device", joined],
            &["run", "--model", joined, "--prompt", "p"],
            &["run", "--model", "m.gguf", "--prompt", "p", "--draft-model", joined],
            &["serve", "--model", joined],
            &["serve", "--model", "m.gguf", "--host", joined],
            &["serve", "--model", "m.gguf", "--draft-model", joined],
            &["serve", "--port", joined],
            &["serve", "--model", "m.gguf", "--kv-dtype", joined],
            &["run", "--model", "m.gguf", "--prompt", "p", "--kv-dtype", joined],
            &["serve", "--vram-limit-mib", joined],
            &["serve", "--vram-reserve-mib", joined],
            &["serve", "--model", "m.gguf", "--prefix-cache-dir", joined],
            &["serve", "--prefix-cache-mib", joined],
        ];
        for command in refused {
            let message = parse_args(&s(command)).expect_err(&command.join(" "));
            assert!(!message.to_lowercase().contains("hidden"), "{message}");
        }
        let prompt = parse_args(&s(&["run", "--model", "m.gguf", "--prompt", joined]));
        assert!(matches!(prompt, Ok(CliCommand::Run { prompt, .. }) if prompt == joined));
    }

    #[test]
    fn every_running_and_waiting_request_can_hold_a_connection() {
        for slots in [1, 8, 16, 32] {
            assert!(connection_limit(slots) > slots + waiting_limit(slots), "{slots} slots");
        }
    }

    #[test]
    fn parses_the_kv_cache_format() {
        let format = |value: &str| match parse_args(&s(&["serve", "--model", "m.gguf", "--kv-dtype", value])) {
            Ok(CliCommand::Serve { kv_dtype, .. }) => Ok(kv_dtype),
            other => Err(format!("{other:?}")),
        };
        assert_eq!(format("auto"), Ok(None));
        assert_eq!(format("fp16"), Ok(Some(KvDType::F16)));
        assert_eq!(format("q8_0"), Ok(Some(KvDType::Q8_0)));
        assert!(format("q4_0").is_err());
    }

    #[test]
    fn parses_the_vram_limit_for_run_and_serve() {
        let limit = |args: &[&str]| match parse_args(&s(args)) {
            Ok(CliCommand::Run { vram_limit_mib, .. } | CliCommand::Serve { vram_limit_mib, .. }) => Ok(vram_limit_mib),
            other => Err(format!("{other:?}")),
        };
        assert_eq!(limit(&["serve", "--model", "m.gguf", "--vram-limit-mib", "4096"]), Ok(Some(4096)));
        assert_eq!(limit(&["run", "--model", "m.gguf", "--prompt", "hi", "--vram-limit-mib", "4096"]), Ok(Some(4096)));
        assert_eq!(limit(&["run", "--model", "m.gguf", "--prompt", "hi"]), Ok(None));
        for bad in ["0", "-1", "lots", "99999999999999999"] {
            assert!(limit(&["serve", "--model", "m.gguf", "--vram-limit-mib", bad]).is_err(), "{bad}");
        }
    }

    #[test]
    fn run_and_serve_take_the_full_context_option() {
        let serve: &[&str] = &["serve", "--model", "m.gguf"];
        let run: &[&str] = &["run", "--model", "m.gguf", "--prompt", "hi"];
        for command in [serve, run] {
            let is_full = |extra: &[&str]| match parse_args(&s(&[command, extra].concat())) {
                Ok(CliCommand::Run { full_context, .. } | CliCommand::Serve { full_context, .. }) => full_context,
                other => panic!("{other:?}"),
            };
            assert!(!is_full(&[]));
            assert!(is_full(&["--full-context", "--ctx", "4096"]));
        }
        assert!(usage_text().matches("[--full-context]").count() == 2);
    }

    #[test]
    fn parses_the_vram_reserve_for_run_and_serve() {
        let serve: &[&str] = &["serve", "--model", "m.gguf"];
        let run: &[&str] = &["run", "--model", "m.gguf", "--prompt", "hi"];
        for command in [serve, run] {
            let reserve = |extra: &[&str]| match parse_args(&s(&[command, extra].concat())) {
                Ok(CliCommand::Run { vram_reserve_mib, .. } | CliCommand::Serve { vram_reserve_mib, .. }) => {
                    Ok(vram_reserve_mib)
                }
                Ok(other) => panic!("{other:?}"),
                Err(message) => Err(message),
            };
            assert_eq!(reserve(&[]), Ok(512));
            assert_eq!(reserve(&["--vram-reserve-mib", "64"]), Ok(64));
            assert_eq!(reserve(&["--vram-reserve-mib", "1024"]), Ok(1024));
            for bad in ["63", "0", "-1", "lots", "99999999999999999"] {
                assert!(reserve(&["--vram-reserve-mib", bad]).unwrap_err().contains("64 or more"), "{bad}");
            }
            assert!(reserve(&["--vram-reserve-mib"]).is_err());
        }
    }

    #[test]
    fn escapes_json_strings_safely() {
        assert_eq!(json_escape("RTX \"5050\"\\A\n"), "RTX \\\"5050\\\"\\\\A\\n");
    }
}
