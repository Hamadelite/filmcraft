//! HTTPS providers for the auto-build pipeline: Groq prompt writing,
//! Pexels stock search, and AI image generation. Blocking calls intended to
//! run on a background job thread; progress is reported through callbacks.

use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use crate::net;
use crate::scenes::{self, Keys, SceneBlock};

const GROQ_URL: &str = "https://api.groq.com/openai/v1/chat/completions";
const GROQ_MODEL: &str = "openai/gpt-oss-20b";
const PEXELS_VIDEO_URL: &str = "https://api.pexels.com/videos/search";
const PEXELS_PHOTO_URL: &str = "https://api.pexels.com/v1/search";
const AGNES_URL: &str = "https://apihub.agnes-ai.com/v1/images/generations";

const GROQ_PROMPT_BACKOFF_MS: [u64; 3] = [0, 3000, 7000];
const AGNES_PACE_MS: [(&str, u64); 2] = [("1K", 3200), ("2K", 6500)];

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("network: {0}")]
    Net(String),
    #[error("{0}")]
    Api(String),
    #[error("missing API key: {0}")]
    MissingKey(&'static str),
    #[error("bad response: {0}")]
    BadResponse(String),
}

fn agent() -> ureq::Agent {
    net::agent(Duration::from_secs(300))
}

fn json_call(agent: &ureq::Agent, method: &str, url: &str, headers: &[(&str, String)], body: Option<&Value>) -> Result<Value, ProviderError> {
    let mut resp = if method == "GET" {
        let mut req = agent.get(url);
        for (k, v) in headers {
            req = req.header(*k, v.as_str());
        }
        req.call()
    } else {
        let mut req = agent.post(url);
        for (k, v) in headers {
            req = req.header(*k, v.as_str());
        }
        match body {
            Some(b) => req.send_json(b),
            None => req.send_empty(),
        }
    }
    .map_err(|e| ProviderError::Net(format!("{url}: {e}")))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| ProviderError::Net(format!("read body: {e}")))?;
    if !(200..300).contains(&status) {
        return Err(ProviderError::Api(format!("HTTP {status}: {}", text.chars().take(200).collect::<String>())));
    }
    serde_json::from_str(&text).map_err(|e| ProviderError::BadResponse(format!("{url}: {e}")))
}

/* ---------- Groq ---------- */

pub fn groq_chat(keys: &Keys, messages: &[Value], opts: Value) -> Result<String, ProviderError> {
    if keys.groq.trim().is_empty() {
        return Err(ProviderError::MissingKey("Groq"));
    }
    let mut body = json!({
        "model": GROQ_MODEL,
        "temperature": 0.2,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
        "messages": messages,
    });
    if let (Some(dst), Some(src)) = (body.as_object_mut(), opts.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    let agent = agent();
    let headers = vec![("authorization", format!("Bearer {}", keys.groq.trim())), ("content-type", "application/json".to_string())];
    let mut retried = false;
    loop {
        match json_call(&agent, "POST", GROQ_URL, &headers, Some(&body)) {
            Ok(j) => {
                return j
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .ok_or_else(|| ProviderError::BadResponse("Groq: no message content".into()));
            }
            Err(e) => {
                if !retried && e.to_string().contains("HTTP 429") {
                    retried = true;
                    std::thread::sleep(Duration::from_secs(3));
                    continue;
                }
                return Err(e);
            }
        }
    }
}

/// Robust JSON extraction: strip fences, outermost braces, repair truncation.
pub fn extract_json(raw: &str) -> Result<Value, ProviderError> {
    let s = raw.trim().trim_start_matches("```").trim_end_matches("```").trim();
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Ok(v);
    }
    if let (Some(a), Some(b)) = (s.find('{'), s.rfind('}'))
        && b > a
    {
        let t = &s[a..=b];
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            return Ok(v);
        }
        let cut = t.rfind('}').or_else(|| t.rfind(']')).unwrap_or(0);
        if cut > 0 {
            let mut repaired = t[..=cut].to_string();
            let (mut bal, mut bal_arr) = (0i32, 0i32);
            for ch in repaired.chars() {
                match ch {
                    '{' => bal += 1,
                    '}' => bal -= 1,
                    '[' => bal_arr += 1,
                    ']' => bal_arr -= 1,
                    _ => {}
                }
            }
            if bal_arr > 0 {
                repaired.push_str(&"]".repeat(bal_arr as usize));
            }
            if bal > 0 {
                repaired.push_str(&"}".repeat(bal as usize));
            }
            if let Ok(v) = serde_json::from_str::<Value>(&repaired) {
                return Ok(v);
            }
        }
    }
    Err(ProviderError::BadResponse(format!("unparseable JSON: {}", &s[..s.len().min(120)])))
}

#[derive(Clone, Debug)]
pub struct PromptProgress {
    pub done: usize,
    pub total: usize,
}

fn run_prompt_batch(keys: &Keys, blocks: &[SceneBlock], batch: &[usize], frag: &str) -> Option<Value> {
    let cap_data: Vec<Value> =
        batch.iter().enumerate().map(|(k, &bi)| json!({"i": k, "s": blocks[bi].s, "e": blocks[bi].e, "text": blocks[bi].text()})).collect();
    let prompt = format!(
        "You write detailed text-to-image prompts for an AI image generator (one image per scene of a video). \
         Below are timed blocks of a video transcript. For EACH block write ONE image prompt showing what the speaker is describing.\n\
         RULES:\n\
         - Lead with the SPECIFIC CONCRETE SUBJECT the speaker actually mentions; never genericize to \"person talking\" or \"abstract background\"\n\
         - Describe: subject, environment/setting, action or mood, lighting, camera angle (25-45 words)\n\
         - Never mention the art style or medium (no \"painting\", \"photo\", \"illustration\", \"realistic\", \"render\") — the style is appended separately and must not be contradicted\n\
         - No text, captions, watermarks or logos in the image; no gore; avoid brand names\n\
         - Write in plain descriptive English (the art style is appended separately)\n\
         Return STRICT JSON: {{\"lines\":[{{\"i\":0,\"prompt\":\"...\"}}]}}. No other text.\n\
         BLOCKS:\n{}",
        cap_data.iter().map(|l| format!("#{}: \"{}\"", l["i"], l["text"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("\n")
    );
    let mut drop_effort = false;
    for attempt in 0..GROQ_PROMPT_BACKOFF_MS.len() {
        std::thread::sleep(Duration::from_millis(GROQ_PROMPT_BACKOFF_MS[attempt]));
        let mut opts = json!({"temperature": 0.4, "max_tokens": 8000});
        if !drop_effort {
            opts["reasoning_effort"] = json!("low");
        }
        match groq_chat(keys, &[json!({"role": "user", "content": prompt})], opts) {
            Ok(raw) => match extract_json(&raw) {
                Ok(parsed) if parsed.get("lines").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) => {
                    return Some(parsed);
                }
                _ => {}
            },
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("reasoning_effort") {
                    drop_effort = true;
                }
                eprintln!("prompt batch attempt {} failed: {msg}", attempt + 1);
            }
        }
    }
    let _ = frag;
    None
}

/// One detailed image prompt per block via Groq (batches of 10, 4 workers,
/// backoff). Blocks Groq misses get a narration-derived fallback prompt.
pub fn prompts_for_blocks(
    keys: &Keys,
    blocks: &[SceneBlock],
    style_id: &str,
    custom_frag: &str,
    on_progress: impl FnMut(PromptProgress) + Send,
) -> Result<Vec<String>, ProviderError> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    const BATCH: usize = 10;
    let frag = scenes::style_frag(style_id, custom_frag);
    let batches: Vec<Vec<usize>> = blocks.iter().enumerate().map(|(i, _)| i).collect::<Vec<_>>().chunks(BATCH).map(|c| c.to_vec()).collect();
    let total_batches = batches.len();
    let results: Vec<Mutex<Option<Value>>> = (0..total_batches).map(|_| Mutex::new(None)).collect();
    let cursor = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let keys = Arc::new(keys.clone());
    let blocks = Arc::new(blocks.to_vec());
    let frag = Arc::new(frag);
    let batches = Arc::new(batches);
    let on_progress = Arc::new(Mutex::new(on_progress));

    std::thread::scope(|scope| {
        for _ in 0..total_batches.min(4) {
            let results = &results;
            let cursor = &cursor;
            let done = &done;
            let keys = Arc::clone(&keys);
            let blocks = Arc::clone(&blocks);
            let frag = Arc::clone(&frag);
            let batches = Arc::clone(&batches);
            let on_progress = Arc::clone(&on_progress);
            scope.spawn(move || {
                loop {
                    let bi = cursor.fetch_add(1, Ordering::Relaxed);
                    if bi >= total_batches {
                        break;
                    }
                    let parsed = run_prompt_batch(&keys, &blocks, &batches[bi], &frag);
                    if let Some(p) = parsed {
                        *results[bi].lock().unwrap() = Some(p);
                    }
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Ok(mut cb) = on_progress.lock() {
                        cb(PromptProgress { done: d, total: total_batches });
                    }
                }
            });
        }
    });

    // merge + fallback prompts
    let mut map: Vec<Option<String>> = vec![None; blocks.len()];
    for (bi, res) in results.iter().enumerate() {
        if let Some(parsed) = res.lock().unwrap().take()
            && let Some(lines) = parsed.get("lines").and_then(Value::as_array)
        {
            for ln in lines {
                let local = ln.get("i").and_then(Value::as_u64).map(|v| v as usize);
                let gi = local.and_then(|i| batches[bi].get(i).copied());
                if let (Some(gi), Some(prompt)) = (gi, ln.get("prompt").and_then(Value::as_str))
                    && !prompt.trim().is_empty()
                {
                    map[gi] = Some(prompt.trim().to_string());
                }
            }
        }
        for &gi in &batches[bi] {
            if map[gi].is_none() {
                let raw: String = blocks[gi]
                    .text()
                    .chars()
                    .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '.' | ',' | '\'' | '-'))
                    .collect::<String>()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(160)
                    .collect();
                map[gi] = Some(if raw.is_empty() {
                    "a compelling scene matching the narration, clear composition, evocative lighting".to_string()
                } else {
                    format!("Illustrate this moment: {raw}, clear composition, evocative lighting")
                });
            }
        }
    }
    // one prompt per block, in block order; style fragment appended verbatim
    Ok(map
        .into_iter()
        .map(|p| {
            let base = p.unwrap_or_default();
            if frag.is_empty() { base } else { format!("{base}, {}", frag.as_str()) }
        })
        .collect())
}

/* ---------- Pexels ---------- */

#[derive(Clone, Debug)]
pub struct StockHit {
    pub id: u64,
    pub dur: f64,
    pub url: String,
    pub thumb: Option<String>,
    pub user: Option<String>,
    pub photo: bool,
    pub w: u32,
    pub h: u32,
}

fn pick_fastest_mp4(files: &[Value]) -> Option<String> {
    let mut pool: Vec<&Value> = files.iter().filter(|f| f.get("file_type").and_then(Value::as_str) == Some("video/mp4") && f.get("link").is_some()).collect();
    let small: Vec<&Value> = pool.iter().filter(|f| f.get("width").and_then(Value::as_u64).unwrap_or(0) <= 960).copied().collect();
    if !small.is_empty() {
        pool = small;
    }
    pool.sort_by_key(|f| {
        let w = f.get("width").and_then(Value::as_u64).unwrap_or(0);
        let h = f.get("height").and_then(Value::as_u64).unwrap_or(1);
        w * h
    });
    pool.first().and_then(|f| f.get("link").and_then(Value::as_str).map(str::to_string))
}

pub fn pexels_video_search(keys: &Keys, query: &str) -> Result<Vec<StockHit>, ProviderError> {
    if keys.pexels.trim().is_empty() {
        return Err(ProviderError::MissingKey("Pexels"));
    }
    let page = 1 + (fastrand_page(5));
    let url = format!("{PEXELS_VIDEO_URL}?query={}&per_page=10&orientation=landscape&size=small&page={page}", urlenc(query));
    let agent = agent();
    let headers = vec![("authorization", keys.pexels.trim().to_string())];
    let j = json_call(&agent, "GET", &url, &headers, None)?;
    let mut out = Vec::new();
    for v in j.get("videos").and_then(Value::as_array).cloned().unwrap_or_default() {
        if let Some(u) = pick_fastest_mp4(v.get("video_files").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])) {
            out.push(StockHit {
                id: v.get("id").and_then(Value::as_u64).unwrap_or(0),
                dur: v.get("duration").and_then(Value::as_f64).unwrap_or(0.0),
                url: u,
                thumb: v.get("image").and_then(Value::as_str).map(str::to_string),
                user: v.pointer("/user/name").and_then(Value::as_str).map(str::to_string),
                photo: false,
                w: 0,
                h: 0,
            });
        }
    }
    Ok(out)
}

fn pick_photo(photo: &Value) -> Option<(String, u32, u32)> {
    let srcs = photo.get("src")?;
    for k in ["large2x", "large", "landscape", "original"] {
        if let Some(u) = srcs.get(k).and_then(Value::as_str) {
            return Some((
                u.to_string(),
                photo.get("width").and_then(Value::as_u64).unwrap_or(0) as u32,
                photo.get("height").and_then(Value::as_u64).unwrap_or(0) as u32,
            ));
        }
    }
    None
}

pub fn pexels_photo_search(keys: &Keys, query: &str) -> Result<Vec<StockHit>, ProviderError> {
    if keys.pexels.trim().is_empty() {
        return Err(ProviderError::MissingKey("Pexels"));
    }
    let page = 1 + fastrand_page(4);
    let url = format!("{PEXELS_PHOTO_URL}?query={}&per_page=15&orientation=landscape&page={page}", urlenc(query));
    let agent = agent();
    let headers = vec![("authorization", keys.pexels.trim().to_string())];
    let j = json_call(&agent, "GET", &url, &headers, None)?;
    let mut out = Vec::new();
    for p in j.get("photos").and_then(Value::as_array).cloned().unwrap_or_default() {
        if let Some((u, w, h)) = pick_photo(&p) {
            out.push(StockHit {
                id: p.get("id").and_then(Value::as_u64).unwrap_or(0),
                dur: 0.0,
                thumb: p.pointer("/src/medium").and_then(Value::as_str).map(str::to_string),
                url: u,
                user: p.get("photographer").and_then(Value::as_str).map(str::to_string),
                photo: true,
                w,
                h,
            });
        }
    }
    Ok(out)
}

fn fastrand_page(n: u64) -> u64 {
    // cheap entropy without adding a rand dep: nanos + pid
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() as u64).unwrap_or(0);
    (nanos ^ (std::process::id() as u64).wrapping_mul(2654435761)) % n
}

fn urlenc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/* ---------- image generation ---------- */

/// Download `url` to `dest`, following redirects. Returns bytes written.
pub fn download_to_file(agent: &ureq::Agent, url: &str, dest: &Path) -> Result<u64, ProviderError> {
    let mut resp = agent.get(url).call().map_err(|e| ProviderError::Net(format!("{url}: {e}")))?;
    // ureq follows redirects by default (up to 10)
    let mut f = std::fs::File::create(dest).map_err(|e| ProviderError::Net(format!("create {}: {e}", dest.display())))?;
    let mut n = 0u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        match resp.body_mut().as_reader().read(&mut buf) {
            Ok(0) => break,
            Ok(m) => {
                f.write_all(&buf[..m]).map_err(|e| ProviderError::Net(format!("write: {e}")))?;
                n += m as u64;
            }
            Err(e) => return Err(ProviderError::Net(format!("read {url}: {e}"))),
        }
    }
    Ok(n)
}

/// Generate one image. Returns PNG/JPEG bytes. Retries rotate through the
/// key pool on 429/5xx; other errors fail immediately.
pub fn generate_image(keys: &Keys, prompt: &str, ratio: &str, size: &str, model: &str) -> Result<(Vec<u8>, String), ProviderError> {
    let valid_keys: Vec<&str> = keys.image_keys.iter().map(|k| k.trim()).filter(|k| !k.is_empty()).collect();
    if valid_keys.is_empty() {
        return Err(ProviderError::MissingKey("image generation"));
    }
    let ratio = match ratio {
        "1:1" | "3:4" | "4:3" | "16:9" | "9:16" | "2:3" | "3:2" | "21:9" => ratio,
        _ => "16:9",
    };
    let pace = AGNES_PACE_MS.iter().find(|(k, _)| *k == size).map(|(_, v)| *v).unwrap_or(6500);
    static NEXT_START: AtomicUsize = AtomicUsize::new(0);
    static KEY_IDX: AtomicUsize = AtomicUsize::new(0);
    let agent = agent();
    let mut last_err: Option<ProviderError> = None;
    for attempt in 0..5u32 {
        // pace request starts
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as usize).unwrap_or(0);
        let start = now.max(NEXT_START.load(Ordering::Relaxed));
        NEXT_START.store(start + pace as usize, Ordering::Relaxed);
        let wait = start.saturating_sub(now);
        if wait > 0 {
            std::thread::sleep(Duration::from_millis(wait as u64));
        }
        let key = valid_keys[KEY_IDX.fetch_add(1, Ordering::Relaxed) % valid_keys.len()];
        let body = json!({
            "model": model,
            "prompt": prompt,
            "size": size,
            "ratio": ratio,
            "return_base64": true,
        });
        let headers = vec![("authorization", format!("Bearer {key}")), ("content-type", "application/json".to_string())];
        match json_call(&agent, "POST", AGNES_URL, &headers, Some(&body)) {
            Ok(j) => {
                let item = j.pointer("/data/0").cloned().unwrap_or(Value::Null);
                if let Some(b64) = item.get("b64_json").and_then(Value::as_str) {
                    let bytes = base64_decode::decode(b64).map_err(|e| ProviderError::BadResponse(format!("base64: {e}")))?;
                    let mime = item.get("mime_type").and_then(Value::as_str).unwrap_or("image/png").to_string();
                    return Ok((bytes, mime));
                }
                if let Some(u) = item.get("url").and_then(Value::as_str) {
                    // download the image
                    let mut resp = agent.get(u).call().map_err(|e| ProviderError::Net(format!("image url: {e}")))?;
                    let mut bytes = Vec::new();
                    resp.body_mut().as_reader().read_to_end(&mut bytes).map_err(|e| ProviderError::Net(format!("image read: {e}")))?;
                    return Ok((bytes, "image/png".to_string()));
                }
                return Err(ProviderError::BadResponse("image API returned no image data".into()));
            }
            Err(e) => {
                let msg = e.to_string();
                let retryable = msg.contains("HTTP 429") || msg.contains("HTTP 5");
                last_err = Some(e);
                if !retryable {
                    break;
                }
                std::thread::sleep(Duration::from_secs(1 << attempt));
            }
        }
    }
    Err(last_err.unwrap_or_else(|| ProviderError::Api("image generation failed".into())))
}

mod base64_decode {
    /// Minimal standard-base64 decoder (no extra dep).
    pub fn decode(input: &str) -> Result<Vec<u8>, String> {
        const T: [i8; 256] = {
            let mut t = [-1i8; 256];
            let mut i = 0u8;
            while i < 26 {
                t[(b'A' + i) as usize] = i as i8;
                t[(b'a' + i) as usize] = (i + 26) as i8;
                i += 1;
            }
            let mut j = 0u8;
            while j < 10 {
                t[(b'0' + j) as usize] = (j + 52) as i8;
                j += 1;
            }
            t[b'+' as usize] = 62;
            t[b'/' as usize] = 63;
            t
        };
        let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        let mut out = Vec::with_capacity(clean.len() * 3 / 4);
        let mut acc = 0u32;
        let mut nbits = 0u32;
        for &b in &clean {
            if b == b'=' {
                break;
            }
            let v = T[b as usize];
            if v < 0 {
                return Err(format!("invalid base64 byte {b}"));
            }
            acc = (acc << 6) | v as u32;
            nbits += 6;
            if nbits >= 8 {
                nbits -= 8;
                out.push((acc >> nbits) as u8);
            }
        }
        Ok(out)
    }
}
