//! Auto-build: turn the sequence transcript into a timed scene track.
//!
//! | command | does |
//! |---|---|
//! | `autobuild.status` | preferences + last run state for the panel |
//! | `autobuild.setPrefs` | store panel choices and API keys |
//! | `autobuild.run` | transcribe → scene blocks → captions → provider job → place scenes |
//! | `autobuild.retry` | regenerate only the failed scenes of the last run |
//! | `autobuild.cancel` | stop the running auto-build job |
//!
//! The provider work (prompt writing, stock search, image generation, downloads)
//! runs on a background [`Job`] so the UI stays responsive; [`poll`] applies the
//! finished plan to the timeline on the UI thread, like Scene Edit Detection.
//!
//! Media modes: `ai-image` (LLM-written prompts → AI images), `nature-video`
//! and `nature-image` (curated stock queries → stock footage/photos).

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{Value, json};

use filmcraft_project::ItemId;
use filmcraft_time::{TICKS_PER_SECOND, Tick};

use crate::commands::{CommandSpec, always, bad, bool_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/* ---------- preferences (stored in Preferences::auto_build) ---------- */

/// Per-scene outcome in the last run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneStatus {
    Pending,
    Ok,
    Fail,
}

/// Everything a retry needs from a finished (or partial) run.
#[derive(Clone, Debug)]
pub struct LastRun {
    pub mode: String,
    pub blocks: Vec<filmcraft_autobuild::SceneBlock>,
    /// Groq-written prompt per block index (`None` until written).
    pub prompts: Vec<Option<String>>,
    pub statuses: Vec<SceneStatus>,
    /// Track the scenes were placed on (created on first apply).
    pub scene_track: Option<u64>,
    pub style_id: String,
    pub custom_frag: String,
    pub model: String,
    pub size: String,
    pub ratio: String,
    pub image_count: u64,
    pub captions: bool,
}

/// A downloaded/generated file waiting to be imported and placed.
#[derive(Clone, Debug)]
pub struct PlannedItem {
    /// Index into `LastRun::blocks`.
    pub block: usize,
    pub path: PathBuf,
    /// Stock video reuse: source in-point in seconds.
    pub src_in: f64,
}

/// A running or finished provider job whose plan still has to be applied.
pub struct PendingBuild {
    pub job: u64,
    pub seq: ItemId,
    /// `Session::document_epoch` when the job started.
    pub epoch: u64,
    pub plan: Arc<Mutex<Option<Vec<PlannedItem>>>>,
    pub last: Arc<Mutex<LastRun>>,
}

/* ---------- helpers ---------- */

fn tick_secs(t: Tick) -> f64 {
    t.0 as f64 / TICKS_PER_SECOND as f64
}

fn prefs(s: &Session) -> crate::autosave::AutoBuildPrefs {
    s.prefs.auto_build.clone()
}

fn keys_from(p: &crate::autosave::AutoBuildPrefs) -> filmcraft_autobuild::Keys {
    filmcraft_autobuild::Keys {
        groq: p.groq_key.clone(),
        pexels: p.pexels_key.clone(),
        image_keys: p.image_keys_text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect(),
    }
}

fn ensure_transcript(s: &mut Session) -> Result<()> {
    if !crate::transcript::sequence_words(s).is_empty() {
        return Ok(());
    }
    s.execute("transcript.generate", json!({"diarize": true}))?;
    if crate::transcript::sequence_words(s).is_empty() {
        return Err(EngineError::Other("transcription produced no words — check the sequence has audible speech".into()));
    }
    Ok(())
}

fn current_blocks(s: &Session) -> Vec<filmcraft_autobuild::SceneBlock> {
    let words: Vec<filmcraft_autobuild::Word> = crate::transcript::sequence_words(s)
        .iter()
        .map(|w| filmcraft_autobuild::Word { text: w.text.clone(), start: tick_secs(w.start), end: tick_secs(w.end), speaker: w.speaker.clone() })
        .collect();
    let lines = filmcraft_autobuild::words_to_lines(&words);
    filmcraft_autobuild::build_scene_blocks(&lines)
}

fn mode_of(p: &crate::autosave::AutoBuildPrefs, params: &Value) -> String {
    str_p(params, "mode").map(str::to_string).or_else(|| (!p.mode.is_empty()).then(|| p.mode.clone())).unwrap_or_else(|| "ai-image".into())
}

/* ---------- the provider job (runs on a worker thread; no Session access) ---------- */

/// Everything the provider worker needs, bundled so the job signature stays small.
struct ProviderSpec {
    mode: String,
    blocks: Arc<Vec<filmcraft_autobuild::SceneBlock>>,
    targets: Vec<usize>,
    keys: filmcraft_autobuild::Keys,
    style_id: String,
    custom_frag: String,
    model: String,
    size: String,
    ratio: String,
    last: Arc<Mutex<LastRun>>,
    out: Arc<Mutex<Option<Vec<PlannedItem>>>>,
    prog: Arc<filmcraft_export::Progress>,
}

#[cfg(feature = "auto-build")]
fn provider_job(spec: ProviderSpec) {
    let ProviderSpec { mode, blocks, targets, keys, style_id, custom_frag, model, size, ratio, last, out, prog } = spec;
    use filmcraft_autobuild::providers as prov;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let cancelled = || prog.cancel.load(Ordering::Relaxed);
    let workdir = std::env::temp_dir().join(format!("filmcraft-autobuild-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&workdir);
    let is_ai = mode == "ai-image";
    let is_photo = mode == "nature-image";

    // stock placements: search unique queries, pick one fresh hit per block
    let mut placements: BTreeMap<usize, (prov::StockHit, f64)> = BTreeMap::new();
    if !is_ai {
        let queries: &[&str] = if is_photo { filmcraft_autobuild::NATURE_IMAGE_QUERIES } else { filmcraft_autobuild::NATURE_VIDEO_QUERIES };
        let rot = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() as usize).unwrap_or(0)) % queries.len();
        let q_of: Vec<String> = targets.iter().map(|&i| queries[(i + rot) % queries.len()].to_string()).collect();
        let unique: Vec<String> = {
            let mut v: Vec<String> = q_of.clone();
            v.sort();
            v.dedup();
            v
        };
        prog.total.store(unique.len() as u64, Ordering::Relaxed);
        *lock(&prog.status) = format!("Searching stock ({} queries)…", unique.len());
        let cache: Arc<Mutex<BTreeMap<String, Vec<prov::StockHit>>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let cursor = AtomicUsize::new(0);
        let searched = AtomicUsize::new(0);
        let searcher: fn(&filmcraft_autobuild::Keys, &str) -> std::result::Result<Vec<prov::StockHit>, prov::ProviderError> =
            if is_photo { prov::pexels_photo_search } else { prov::pexels_video_search };
        std::thread::scope(|scope| {
            for _ in 0..8.min(unique.len().max(1)) {
                let cache = Arc::clone(&cache);
                let cursor = &cursor;
                let searched = &searched;
                let prog = Arc::clone(&prog);
                let keys = keys.clone();
                let unique = &unique;
                scope.spawn(move || {
                    loop {
                        if cancelled() {
                            return;
                        }
                        let i = cursor.fetch_add(1, Ordering::Relaxed);
                        if i >= unique.len() {
                            return;
                        }
                        let q = &unique[i];
                        let hits = searcher(&keys, q).unwrap_or_default();
                        cache.lock().unwrap_or_else(PoisonError::into_inner).insert(q.clone(), hits);
                        let d = searched.fetch_add(1, Ordering::Relaxed) + 1;
                        prog.done.store(d as u64, Ordering::Relaxed);
                        *lock(&prog.status) = format!("Searching stock: \"{q}\" ({d}/{})", unique.len());
                    }
                });
            }
        });
        if cancelled() {
            return;
        }
        // pick one fresh hit per target block; reuse pool with rotated trim
        let cache = lock(&cache);
        let mut used: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut pool: Vec<prov::StockHit> = Vec::new();
        let mut reuse = 0usize;
        for (k, &bi) in targets.iter().enumerate() {
            let q = &q_of[k];
            let hits = cache.get(q).cloned().unwrap_or_default();
            let chosen = hits.iter().find(|h| !used.contains(&h.id)).cloned();
            if let Some(h) = chosen {
                used.insert(h.id);
                pool.push(h.clone());
                placements.insert(bi, (h, 0.0));
            } else if !pool.is_empty() {
                let src = &pool[reuse % pool.len()];
                let off = ((reuse * 3) as f64) % (src.dur.max(4.0) - 3.0).max(1.0);
                placements.insert(bi, (src.clone(), off));
                reuse += 1;
            }
        }
    }

    // AI-image prompts for blocks that don't have one yet
    if is_ai {
        let need: Vec<usize> = targets.iter().copied().filter(|&i| lock(&last).prompts.get(i).and_then(|p| p.as_ref()).is_none()).collect();
        if !need.is_empty() {
            let sub: Vec<filmcraft_autobuild::SceneBlock> = need.iter().map(|&i| blocks[i].clone()).collect();
            *lock(&prog.status) = format!("Writing image prompts ({})…", need.len());
            match prov::prompts_for_blocks(&keys, &sub, &style_id, &custom_frag, |p| {
                prog.done.store(p.done as u64, Ordering::Relaxed);
                prog.total.store(p.total as u64, Ordering::Relaxed);
                *lock(&prog.status) = format!("Writing prompts: batch {}/{}", p.done, p.total);
            }) {
                Ok(prompts) => {
                    let mut l = lock(&last);
                    for (k, &bi) in need.iter().enumerate() {
                        l.prompts[bi] = prompts.get(k).cloned();
                    }
                }
                Err(e) => {
                    *lock(&prog.status) = format!("Prompt writing failed: {e} — using fallback prompts");
                    let mut l = lock(&last);
                    for &bi in &need {
                        let raw = blocks[bi].text();
                        l.prompts[bi] = Some(if raw.is_empty() {
                            "a compelling scene matching the narration".to_string()
                        } else {
                            format!("Illustrate this moment: {raw}")
                        });
                    }
                }
            }
        }
    }
    if cancelled() {
        return;
    }

    // work items: (block index, prompt or stock hit)
    enum Work {
        Ai { block: usize, prompt: String },
        Stock { block: usize, hit: prov::StockHit, src_in: f64 },
    }
    let mut work: Vec<Work> = Vec::new();
    for &bi in &targets {
        if is_ai {
            if let Some(p) = lock(&last).prompts.get(bi).and_then(|p| p.clone()) {
                work.push(Work::Ai { block: bi, prompt: p });
            }
        } else if let Some((h, off)) = placements.get(&bi) {
            work.push(Work::Stock { block: bi, hit: h.clone(), src_in: *off });
        }
    }
    prog.total.store(work.len() as u64, Ordering::Relaxed);
    prog.done.store(0, Ordering::Relaxed);
    let cursor = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let produced: Arc<Mutex<Vec<PlannedItem>>> = Arc::new(Mutex::new(Vec::new()));
    let statuses = Arc::new(Mutex::new(Vec::<(usize, SceneStatus)>::new()));
    let concurrency = if is_ai { 3 } else { 4 };
    std::thread::scope(|scope| {
        for _ in 0..concurrency.min(work.len().max(1)) {
            let cursor = &cursor;
            let done = &done;
            let produced = Arc::clone(&produced);
            let statuses = Arc::clone(&statuses);
            let prog = Arc::clone(&prog);
            let keys = keys.clone();
            let work = &work;
            let workdir = workdir.clone();
            let (model, size, ratio) = (model.clone(), size.clone(), ratio.clone());
            scope.spawn(move || {
                loop {
                    if cancelled() {
                        return;
                    }
                    let i = cursor.fetch_add(1, Ordering::Relaxed);
                    if i >= work.len() {
                        return;
                    }
                    let w = &work[i];
                    let r: std::result::Result<PathBuf, String> = (|| match w {
                        Work::Ai { block, prompt } => {
                            let (bytes, mime) = prov::generate_image(&keys, prompt, &ratio, &size, &model).map_err(|e| e.to_string())?;
                            let ext = if mime.contains("jpeg") { "jpg" } else { "png" };
                            let f = workdir.join(format!("scene-{block}.{ext}"));
                            std::fs::write(&f, &bytes).map_err(|e| e.to_string())?;
                            Ok(f)
                        }
                        Work::Stock { block, hit, .. } => {
                            let ext = if hit.photo { "jpg" } else { "mp4" };
                            let f = workdir.join(format!("stock-{block}.{ext}"));
                            if !f.exists() {
                                let agent = filmcraft_autobuild::net::agent(std::time::Duration::from_secs(300));
                                prov::download_to_file(&agent, &hit.url, &f).map_err(|e| e.to_string())?;
                            }
                            Ok(f)
                        }
                    })();
                    match r {
                        Ok(path) => {
                            let (block, src_in) = match w {
                                Work::Ai { block, .. } => (*block, 0.0),
                                Work::Stock { block, src_in, .. } => (*block, *src_in),
                            };
                            produced.lock().unwrap_or_else(PoisonError::into_inner).push(PlannedItem { block, path, src_in });
                            statuses.lock().unwrap_or_else(PoisonError::into_inner).push((block, SceneStatus::Ok));
                        }
                        Err(e) => {
                            let block = match w {
                                Work::Ai { block, .. } | Work::Stock { block, .. } => *block,
                            };
                            statuses.lock().unwrap_or_else(PoisonError::into_inner).push((block, SceneStatus::Fail));
                            eprintln!("auto-build scene {block} failed: {e}");
                        }
                    }
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    prog.done.store(d as u64, Ordering::Relaxed);
                    *lock(&prog.status) = format!("Generating scenes {d}/{}", work.len());
                }
            });
        }
    });

    // fold statuses back into LastRun
    {
        let mut l = lock(&last);
        for (bi, st) in statuses.lock().unwrap_or_else(PoisonError::into_inner).iter() {
            l.statuses[*bi] = *st;
        }
    }
    *lock(&out) = Some(produced.lock().unwrap_or_else(PoisonError::into_inner).clone());
}

#[cfg(not(feature = "auto-build"))]
fn provider_job(spec: ProviderSpec) {
    let _ =
        (&spec.mode, &spec.blocks, &spec.targets, &spec.keys, &spec.style_id, &spec.custom_frag, &spec.model, &spec.size, &spec.ratio, &spec.last, &spec.out);
    *lock(&spec.prog.status) = "auto-build providers are not available in this build".into();
    let _ = filmcraft_export::Report::default();
}

/* ---------- commands ---------- */

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    let p = prefs(s);
    let last = s.auto_build_last.as_ref().map(|l| {
        let l = lock(l);
        json!({
            "mode": l.mode,
            "total": l.blocks.len(),
            "ok": l.statuses.iter().filter(|x| **x == SceneStatus::Ok).count(),
            "failed": l.statuses.iter().filter(|x| **x == SceneStatus::Fail).count(),
            "pending": l.statuses.iter().filter(|x| **x == SceneStatus::Pending).count(),
        })
    });
    Ok(json!({
        "prefs": {
            "mode": p.mode, "styleId": p.style_id, "customFrag": p.custom_frag,
            "model": p.model, "size": p.size, "ratio": p.ratio,
            "imageCount": p.image_count, "captions": p.captions,
            "hasGroq": !p.groq_key.is_empty(), "hasPexels": !p.pexels_key.is_empty(),
            "imageKeys": p.image_keys_text.lines().filter(|l| !l.trim().is_empty()).count(),
        },
        "available": cfg!(feature = "auto-build"),
        "running": s.auto_build_jobs.iter().any(|j| {
            s.jobs.iter().find(|jj| jj.id == j.job).is_some_and(|jj| !jj.result.lock().unwrap_or_else(PoisonError::into_inner).is_some())
        }),
        "last": last,
    }))
}

fn set_prefs_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let mut next = s.prefs.clone();
    {
        let ab = &mut next.auto_build;
        if let Some(v) = str_p(p, "mode") {
            ab.mode = v.to_string();
        }
        if let Some(v) = str_p(p, "styleId") {
            ab.style_id = v.to_string();
        }
        if let Some(v) = str_p(p, "customFrag") {
            ab.custom_frag = v.to_string();
        }
        if let Some(v) = str_p(p, "model") {
            ab.model = v.to_string();
        }
        if let Some(v) = str_p(p, "size") {
            ab.size = v.to_string();
        }
        if let Some(v) = str_p(p, "ratio") {
            ab.ratio = v.to_string();
        }
        if let Some(v) = u64_p(p, "imageCount") {
            ab.image_count = v.min(500);
        }
        if let Some(v) = bool_p(p, "captions") {
            ab.captions = v;
        }
        if let Some(v) = str_p(p, "groqKey") {
            ab.groq_key = v.to_string();
        }
        if let Some(v) = str_p(p, "pexelsKey") {
            ab.pexels_key = v.to_string();
        }
        if let Some(v) = str_p(p, "imageKeys") {
            ab.image_keys_text = v.to_string();
        }
    }
    s.set_prefs(next).map_err(|e| EngineError::Other(format!("saving preferences: {e}")))?;
    Ok(json!({"ok": true}))
}

struct Prepared {
    last: Arc<Mutex<LastRun>>,
    blocks: Vec<filmcraft_autobuild::SceneBlock>,
    targets: Vec<usize>,
}

fn prepare(s: &mut Session, params: &Value, retry: bool) -> Result<Prepared> {
    has_seq(s).map_err(EngineError::Other)?;
    let p = prefs(s);
    let mode = mode_of(&p, params);
    if !matches!(mode.as_str(), "ai-image" | "nature-video" | "nature-image") {
        return Err(bad("autobuild.run", "`mode` must be ai-image, nature-video or nature-image"));
    }
    if !cfg!(feature = "auto-build") {
        return Err(EngineError::Other("auto-build is not available in this build".into()));
    }
    ensure_transcript(s)?;

    let (last, blocks, targets) = if retry {
        let last = s.auto_build_last.clone().ok_or_else(|| EngineError::Other("no previous auto-build run".into()))?;
        let targets = {
            let l = lock(&last);
            if l.mode != mode {
                return Err(EngineError::Other("the last run used a different media mode".into()));
            }
            let idx: Vec<usize> = l.statuses.iter().enumerate().filter(|(_, st)| **st != SceneStatus::Ok).map(|(i, _)| i).collect();
            if idx.is_empty() {
                return Err(EngineError::Other("nothing to retry — every scene succeeded".into()));
            }
            idx
        };
        {
            let mut l = lock(&last);
            for &i in &targets {
                l.statuses[i] = SceneStatus::Pending;
            }
        }
        let blocks = lock(&last).blocks.clone();
        (last, blocks, targets)
    } else {
        let mut blocks = current_blocks(s);
        let image_count = u64_p(params, "imageCount").unwrap_or(p.image_count);
        if image_count > 0 && mode != "nature-video" {
            let (spread, _) = filmcraft_autobuild::spread_blocks_for_count(&blocks, image_count as usize);
            blocks = spread;
        }
        let last = Arc::new(Mutex::new(LastRun {
            mode: mode.clone(),
            blocks: blocks.clone(),
            prompts: vec![None; blocks.len()],
            statuses: vec![SceneStatus::Pending; blocks.len()],
            scene_track: None,
            style_id: str_p(params, "styleId").unwrap_or(p.style_id.as_str()).to_string(),
            custom_frag: str_p(params, "customFrag").unwrap_or(p.custom_frag.as_str()).to_string(),
            model: str_p(params, "model").unwrap_or(p.model.as_str()).to_string(),
            size: str_p(params, "size").unwrap_or(p.size.as_str()).to_string(),
            ratio: str_p(params, "ratio").unwrap_or(p.ratio.as_str()).to_string(),
            image_count,
            captions: bool_p(params, "captions").unwrap_or(p.captions),
        }));
        s.auto_build_last = Some(last.clone());
        let targets: Vec<usize> = (0..blocks.len()).collect();
        (last, blocks, targets)
    };

    if !retry
        && lock(&last).captions
        && let Err(e) = s.execute("transcript.createCaptions", json!({"maxChars": 42}))
    {
        s.toast(format!("Auto-build: captions skipped ({e})"));
    }
    Ok(Prepared { last, blocks, targets })
}

/// Spawn the provider job for a prepared run. Shared by `autobuild.run` and
/// `autobuild.retry`.
fn spawn_build(s: &mut Session, prep: Prepared) -> Result<Value> {
    let Prepared { last, blocks, targets } = prep;
    let (mode, keys, style_id, custom_frag, model, size, ratio, _image_count) = {
        let l = lock(&last);
        (l.mode.clone(), keys_from(&prefs(s)), l.style_id.clone(), l.custom_frag.clone(), l.model.clone(), l.size.clone(), l.ratio.clone(), l.image_count)
    };
    let n = targets.len();
    let job = {
        let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        crate::Job { id, label: format!("Auto-build ({mode}, {n} scenes)"), progress: Default::default(), result: Default::default() }
    };
    let out: Arc<Mutex<Option<Vec<PlannedItem>>>> = Arc::new(Mutex::new(None));
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let run_last = last.clone();
    let run_out = out.clone();
    let run_blocks: Arc<Vec<filmcraft_autobuild::SceneBlock>> = Arc::new(blocks);
    let run = move || {
        let t0 = web_time::Instant::now();
        provider_job(ProviderSpec {
            mode,
            blocks: run_blocks,
            targets,
            keys,
            style_id,
            custom_frag,
            model,
            size,
            ratio,
            last: run_last,
            out: run_out,
            prog: prog.clone(),
        });
        let secs = t0.elapsed().as_secs_f64();
        let r = if prog.cancel.load(std::sync::atomic::Ordering::Relaxed) {
            Err("stopped".to_string())
        } else {
            Ok(filmcraft_export::Report { path: String::new(), frames: 0, seconds: secs, bytes: 0, render_fps: 0.0, ..Default::default() })
        };
        *lock(&res) = Some(r);
        prog.finished.store(true, std::sync::atomic::Ordering::Relaxed);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    let id = job.id;
    s.jobs.push(job);
    s.auto_build_jobs.push(PendingBuild { job: id, seq: s.state.active_sequence.unwrap_or(ItemId(0)), epoch: s.document_epoch, plan: out, last: last.clone() });
    std::thread::Builder::new().name("filmcraft-autobuild".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    Ok(json!({"job": id, "scenes": n}))
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let prep = prepare(s, p, false)?;
    spawn_build(s, prep)
}

fn retry(s: &mut Session, _: &Value) -> Result<Value> {
    // reuse the last run's mode
    let mode = s.auto_build_last.as_ref().map(|l| lock(l).mode.clone()).unwrap_or_default();
    let prep = prepare(s, &json!({"mode": mode}), true)?;
    spawn_build(s, prep)
}

fn cancel(s: &mut Session, _: &Value) -> Result<Value> {
    let Some(pj) = s.auto_build_jobs.last() else {
        return Err(EngineError::Other("no auto-build job is running".into()));
    };
    if let Some(j) = s.jobs.iter().find(|j| j.id == pj.job) {
        j.progress.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        return Ok(json!({"cancelling": pj.job}));
    }
    Err(EngineError::Other("the auto-build job already finished".into()))
}

/// Apply finished provider jobs to the timeline. Called from
/// [`Session::poll_persistence`] once per UI frame.
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.auto_build_jobs.len() {
        let job_id = s.auto_build_jobs[i].job;
        let job = s.jobs.iter().find(|j| j.id == job_id);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let pj = s.auto_build_jobs.remove(i);
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if cancelled {
            continue; // pending/failed scenes stay retryable via autobuild.retry
        }
        if pj.epoch != s.document_epoch {
            s.error_toast("autobuild.run", "Auto-build: the project was replaced; nothing was changed");
            continue;
        }
        let plan = lock(&pj.plan).take();
        let Some(items) = plan else { continue };
        if let Err(e) = apply_plan(s, &pj.last, items) {
            s.error_toast("autobuild.run", format!("Auto-build: {e}"));
        }
    }
}

fn apply_plan(s: &mut Session, last: &Arc<Mutex<LastRun>>, items: Vec<PlannedItem>) -> Result<()> {
    if items.is_empty() {
        s.toast("Auto-build produced no media");
        return Ok(());
    }
    // scene track: reuse or create on top of the video tracks
    let mut track_id = lock(last).scene_track;
    if track_id.is_none() {
        let r = s.execute("sequence.addTracks", json!({"video": 1, "videoAfter": "first"}))?;
        let ids = r.get("video").and_then(Value::as_array).cloned().unwrap_or_default();
        track_id = ids.last().and_then(Value::as_u64);
        if let Some(t) = track_id {
            lock(last).scene_track = Some(t);
        }
    }
    let Some(track) = track_id else {
        return Err(EngineError::Other("could not create a scene track".into()));
    };

    // import all files in one call (order preserved)
    let paths: Vec<String> = items.iter().map(|it| it.path.to_string_lossy().to_string()).collect();
    let imp = s.execute("file.import", json!({"paths": paths}))?;
    let item_ids: Vec<u64> = imp.get("items").and_then(Value::as_array).cloned().unwrap_or_default().iter().filter_map(Value::as_u64).collect();
    if item_ids.len() < items.len() {
        s.toast(format!("Auto-build: {} of {} files imported", item_ids.len(), items.len()));
    }

    let blocks = lock(last).blocks.clone();
    let mut placed = 0usize;
    let mut failed = 0usize;
    for (k, it) in items.iter().enumerate() {
        let Some(item) = item_ids.get(k).copied() else {
            failed += 1;
            lock(last).statuses[it.block] = SceneStatus::Fail;
            continue;
        };
        let b = &blocks[it.block];
        let dur = (b.e - b.s).max(0.5);
        let r = s.execute(
            "timeline.place",
            json!({
                "item": item,
                "track": track,
                "seconds": b.s,
                "sourceIn": {"seconds": it.src_in},
                "duration": {"seconds": dur},
                "audio": false,
            }),
        );
        match r {
            Ok(_) => {
                placed += 1;
                lock(last).statuses[it.block] = SceneStatus::Ok;
            }
            Err(e) => {
                failed += 1;
                lock(last).statuses[it.block] = SceneStatus::Fail;
                eprintln!("auto-build place scene {} failed: {e}", it.block);
            }
        }
    }
    s.toast(format!("Auto-build: {placed} scenes placed{}", if failed > 0 { format!(", {failed} failed") } else { String::new() }));
    Ok(())
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "autobuild.status",
            label: "Auto-build Status",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: status,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "autobuild.setPrefs",
            label: "Set Auto-build Preferences",
            menu: &[],
            shortcut: None,
            params: r#"{"mode":str?,"styleId":str?,"customFrag":str?,"model":str?,"size":str?,"ratio":str?,"imageCount":n?,"captions":bool?,"groqKey":str?,"pexelsKey":str?,"imageKeys":str?}"#,
            enabled: always,
            run: set_prefs_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "autobuild.run",
            label: "Auto-build Everything",
            menu: &[],
            shortcut: None,
            params: r#"{"mode":str?,"styleId":str?,"customFrag":str?,"model":str?,"size":str?,"ratio":str?,"imageCount":n?,"captions":bool?,"wait":bool?}"#,
            enabled: has_seq,
            run,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "autobuild.retry",
            label: "Retry Failed Auto-build Scenes",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: has_seq,
            run: retry,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "autobuild.cancel",
            label: "Cancel Auto-build",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: cancel,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}
