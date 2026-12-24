mod agents;
pub mod chat;
pub mod engine_loop;
pub mod http;
pub mod prompt;
pub mod request;
mod response;
mod wire;

pub use crate::json::{JsonValue, parse_json};
pub use http::{
    ApiKey, ChannelBackend, ChatMessage, CompletionRequest, EngineBackend, EngineCommand, HealthSnapshot,
    HttpServer, ModelEntry, RejectInfo, ServerConfig, StreamEvent, SubmissionHandle, served_addresses,
};

pub use engine_loop::{
    FINISH_DEADLINE, FINISH_LENGTH, FINISH_STOP, LoopConfig, LoopCounters, ServeLoop, StepEngine,
};
pub use prompt::{build_prompt_tokens, fit_prompt};
pub use request::{THINKING_TOKENS, parse_completion_request};
