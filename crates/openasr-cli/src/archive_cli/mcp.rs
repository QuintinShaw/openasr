use anyhow::{Result, ensure};
use openasr_core::archive::{Archive, Query};
use serde_json::{Value, json};
use std::io::{BufRead, Read, Write};

const MAX_FRAME: u64 = 64 * 1024;
const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

#[derive(PartialEq)]
enum State {
    New,
    Initializing,
    Ready,
}

pub(super) fn serve(
    archive: &Archive,
    mut input: impl BufRead,
    mut output: impl Write,
) -> Result<()> {
    let mut state = State::New;
    let mut line = Vec::new();
    loop {
        line.clear();
        if input
            .by_ref()
            .take(MAX_FRAME + 1)
            .read_until(b'\n', &mut line)?
            == 0
        {
            return Ok(());
        }
        ensure!(line.len() as u64 <= MAX_FRAME, "MCP frame too large");
        let response = match serde_json::from_slice(&line) {
            Ok(request) => dispatch(archive, &mut state, request),
            Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
        };
        if let Some(reply) = response {
            serde_json::to_writer(&mut output, &reply)?;
            writeln!(output)?;
            output.flush()?;
        }
    }
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

fn dispatch(archive: &Archive, state: &mut State, request: Value) -> Option<Value> {
    let invalid = || Some(error(&Value::Null, -32600, "Invalid Request"));
    let Some(method) = request["method"].as_str() else {
        return invalid();
    };
    if request["jsonrpc"] != "2.0" {
        return invalid();
    }
    let Some(id) = request.get("id") else {
        if method == "notifications/initialized" && *state == State::Initializing {
            *state = State::Ready;
        }
        return None;
    };
    if !id.is_string() && !id.is_i64() && !id.is_u64() {
        return invalid();
    }
    let params = &request["params"];
    let bad_params = || Some(error(id, -32602, "Invalid params"));
    if request.get("params").is_some() && !params.is_object() {
        return bad_params();
    }
    let result = match method {
        "initialize" if *state == State::New => {
            let Some(version) = params["protocolVersion"].as_str() else {
                return bad_params();
            };
            let selected = if VERSIONS.contains(&version) {
                version
            } else {
                VERSIONS[0]
            };
            *state = State::Initializing;
            json!({"protocolVersion":selected,"capabilities":{"tools":{}},"serverInfo":{"name":"openasr-archive","version":env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        _ if *state != State::Ready => return Some(error(id, -32600, "Not initialized")),
        "tools/list" => json!({"tools":[
            tool("get_timeline","List overlapping archive segments",&[]),
            tool("search_memory","Search transcript text",&["keyword"]),
            tool("get_session","List segments in a session",&["session"]),
        ]}),
        "tools/call" => {
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !args.is_object() {
                return bad_params();
            }
            let Ok(query) = serde_json::from_value::<Query>(args) else {
                return bad_params();
            };
            match params["name"].as_str() {
                Some("get_timeline") => (),
                Some("search_memory")
                    if query.keyword.as_ref().is_some_and(|s| !s.trim().is_empty()) =>
                {
                    ()
                }
                Some("get_session")
                    if query.session.as_ref().is_some_and(|s| !s.trim().is_empty()) =>
                {
                    ()
                }
                _ => return bad_params(),
            }
            match archive.query(&query) {
                Ok(entries) => {
                    json!({"content":[{"type":"text","text":json!(entries).to_string()}]})
                }
                Err(_) => {
                    json!({"isError":true,"content":[{"type":"text","text":"Archive query failed"}]})
                }
            }
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}

fn tool(name: &str, description: &str, required: &[&str]) -> Value {
    json!({"name":name,"description":description,"annotations":{"readOnlyHint":true,"openWorldHint":false},"inputSchema":{
        "type":"object","additionalProperties":false,"required":required,"properties":{
            "start_ms":{"type":"integer","description":"Inclusive Unix milliseconds"},
            "end_ms":{"type":"integer","description":"Exclusive Unix milliseconds"},
            "keyword":{"type":"string"},"speaker":{"type":"string"},"session":{"type":"string"},"id":{"type":"string"},
            "track":{"type":"string","enum":["mic","system"]},"limit":{"type":"integer","minimum":1}
        }
    }})
}
