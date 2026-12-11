//! Scene-block math and prompt payloads, ported from the ClipCut auto-build
//! pipeline. Times are seconds (f64); the engine converts to/from `Tick`.

use serde::{Deserialize, Serialize};

/// One transcript line (already grouped from words).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Line {
    pub s: f64,
    pub e: f64,
    pub text: String,
}

/// One transcript word, seconds.
#[derive(Clone, Debug)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<String>,
}

/// A timed scene block: `s..e` seconds covered by one generated/stock visual.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneBlock {
    pub s: f64,
    pub e: f64,
    pub texts: Vec<String>,
}

impl SceneBlock {
    pub fn text(&self) -> String {
        self.texts.join(" ")
    }
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// Group words into caption-like lines: break on speaker change, a gap over
/// 1.5 s, or ~80 accumulated characters.
pub fn words_to_lines(words: &[Word]) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    let mut cur: Option<Line> = None;
    let mut cur_speaker: Option<String> = None;
    for w in words {
        let text = w.text.trim();
        if text.is_empty() {
            continue;
        }
        let need_new = match &cur {
            None => true,
            Some(c) => cur_speaker != w.speaker || w.start - c.e > 1.5 || c.text.len() + text.len() + 1 > 80,
        };
        if need_new {
            if let Some(c) = cur.take() {
                lines.push(c);
            }
            cur = Some(Line { s: w.start, e: w.end, text: text.to_string() });
            cur_speaker = w.speaker.clone();
        } else if let Some(c) = cur.as_mut() {
            c.e = w.end;
            c.text.push(' ');
            c.text.push_str(text);
        }
    }
    if let Some(c) = cur {
        lines.push(c);
    }
    lines
}

/// Group lines into scene blocks. Blocks grow with audio length: ~8 s for
/// short clips up to ~18 s for long ones, hard-capped at 150 blocks.
pub fn build_scene_blocks(lines: &[Line]) -> Vec<SceneBlock> {
    let total = lines.last().map(|l| l.e).unwrap_or(0.0);
    let target = clamp(8.0 + total / 60.0 * 0.25, 8.0, 18.0);
    const MAX_BLOCKS: usize = 150;
    let est_blocks = (total / target).ceil().max(1.0) as usize;
    let block_len = if est_blocks > MAX_BLOCKS { total / MAX_BLOCKS as f64 } else { target };

    let mut blocks: Vec<SceneBlock> = Vec::new();
    let mut cur: Option<SceneBlock> = None;
    for l in lines {
        match cur.as_mut() {
            None => {
                cur = Some(SceneBlock { s: l.s, e: l.e, texts: vec![l.text.clone()] });
            }
            Some(c) => {
                let span = l.e - c.s;
                let cur_words = c.text().len();
                if span >= block_len || cur_words > 300 {
                    c.e = l.s; // end at the next line's start (no overlap)
                    blocks.push(cur.take().unwrap());
                    cur = Some(SceneBlock { s: l.s, e: l.e, texts: vec![l.text.clone()] });
                } else {
                    c.e = l.e;
                    c.texts.push(l.text.clone());
                }
            }
        }
    }
    if let Some(c) = cur {
        blocks.push(c);
    }
    blocks
}

/// Spread blocks to an exact image count: merge neighbours when fewer blocks
/// than wanted, split the longest when more. Returns (blocks, changed).
pub fn spread_blocks_for_count(blocks: &[SceneBlock], count: usize) -> (Vec<SceneBlock>, bool) {
    if count == 0 || blocks.is_empty() {
        return (blocks.to_vec(), false);
    }
    let mut out = blocks.to_vec();
    let mut changed = false;
    // Merge: combine adjacent blocks until count reached.
    while out.len() > count {
        // merge the pair with the smallest combined span
        let mut best = 0;
        let mut best_span = f64::INFINITY;
        for i in 0..out.len() - 1 {
            let span = out[i + 1].e - out[i].s;
            if span < best_span {
                best_span = span;
                best = i;
            }
        }
        let next = out.remove(best + 1);
        let cur = out.get_mut(best).unwrap();
        cur.e = next.e;
        cur.texts.extend(next.texts);
        changed = true;
    }
    // Split: halve the longest block until count reached.
    while out.len() < count {
        let mut longest = 0;
        let mut best_len = 0.0f64;
        for (i, b) in out.iter().enumerate() {
            let l = b.e - b.s;
            if l > best_len {
                best_len = l;
                longest = i;
            }
        }
        let b = out.remove(longest);
        let mid = (b.s + b.e) / 2.0;
        // split texts at the midpoint by cumulative char position
        let total_chars: usize = b.texts.iter().map(|t| t.len() + 1).sum();
        let mut acc = 0usize;
        let mut split_at = b.texts.len() / 2;
        for (i, t) in b.texts.iter().enumerate() {
            acc += t.len() + 1;
            if acc as f64 / total_chars.max(1) as f64 >= 0.5 {
                split_at = i + 1;
                break;
            }
        }
        let split_at = split_at.clamp(1, b.texts.len().saturating_sub(1).max(1));
        let mut texts2 = b.texts.clone();
        let tail: Vec<String> = texts2.split_off(split_at.min(texts2.len()));
        out.insert(longest, SceneBlock { s: mid, e: b.e, texts: tail });
        out.insert(longest, SceneBlock { s: b.s, e: mid, texts: texts2 });
        changed = true;
    }
    (out, changed)
}

/// One image-style preset: `frag` is appended verbatim to every prompt.
#[derive(Clone, Copy, Debug)]
pub struct ImageStyle {
    pub id: &'static str,
    pub label: &'static str,
    pub frag: &'static str,
}

pub const AI_IMAGE_STYLES: &[ImageStyle] = &[
    ImageStyle { id: "photo", label: "Photorealistic", frag: "photorealistic, ultra-detailed, natural lighting, 50mm lens, shallow depth of field" },
    ImageStyle {
        id: "cinematic",
        label: "Cinematic film still",
        frag: "cinematic film still, dramatic lighting, anamorphic lens, shallow depth of field, color graded, 35mm film",
    },
    ImageStyle {
        id: "oil",
        label: "Oil painting",
        frag: "classical oil painting, rich impasto brushstrokes, canvas texture, rembrandt lighting, museum quality",
    },
    ImageStyle { id: "watercolor", label: "Watercolor", frag: "delicate watercolor painting, soft washes, wet-on-wet blending, paper texture, gentle palette" },
    ImageStyle { id: "digital", label: "Digital art", frag: "polished digital art, vibrant colors, dramatic composition, trending on artstation" },
    ImageStyle { id: "render3d", label: "3D render", frag: "high-end 3D render, octane render, soft studio lighting, subsurface scattering, 8k" },
    ImageStyle { id: "anime", label: "Anime", frag: "anime key visual, cel shading, expressive, studio-quality lineart, vibrant colors" },
    ImageStyle { id: "comic", label: "Comic book", frag: "bold comic book art, ink outlines, halftone shading, dynamic composition" },
    ImageStyle { id: "sketch", label: "Pencil sketch", frag: "detailed graphite pencil sketch, fine hatching, soft shading, sketchbook paper" },
    ImageStyle { id: "concept", label: "Concept art", frag: "epic concept art, matte painting, vast scale, atmospheric perspective, film production quality" },
    ImageStyle { id: "cyberpunk", label: "Cyberpunk neon", frag: "cyberpunk, neon-lit, rain-slick streets, holographic glow, moody atmosphere" },
    ImageStyle { id: "retro", label: "Vintage retro", frag: "vintage 1970s retro aesthetic, faded warm tones, grainy analog film look" },
    ImageStyle { id: "fantasy", label: "Fantasy art", frag: "high fantasy illustration, magical atmosphere, glowing light, intricate detail" },
    ImageStyle {
        id: "vector",
        label: "Minimalist vector",
        frag: "minimalist flat vector illustration, bold geometric shapes, limited palette, clean negative space",
    },
    ImageStyle { id: "popart", label: "Pop art", frag: "pop art style, bold ben-day dots, vivid primary colors, warhol-inspired" },
    ImageStyle { id: "impression", label: "Impressionist", frag: "impressionist painting, loose visible brushstrokes, dappled sunlight, monet-like palette" },
    ImageStyle { id: "studio", label: "Studio photography", frag: "professional studio photography, softbox lighting, seamless backdrop, crisp clarity" },
    ImageStyle {
        id: "documentary",
        label: "Documentary photo",
        frag: "documentary photography, candid, natural light, photojournalistic realism, slight grain",
    },
    ImageStyle { id: "dark", label: "Dark & moody", frag: "dark moody atmosphere, low-key lighting, deep shadows, chiaroscuro, desaturated palette" },
    ImageStyle { id: "bright", label: "Bright & airy", frag: "bright airy aesthetic, soft pastel palette, golden hour glow, dreamy diffused light" },
    ImageStyle { id: "pixel", label: "Pixel art", frag: "detailed pixel art, 16-bit retro game style, crisp pixels, limited palette" },
    ImageStyle { id: "noir", label: "Film noir", frag: "black-and-white film noir, hard shadows, venetian-blind lighting, high contrast, 1940s mood" },
    ImageStyle { id: "custom", label: "Custom style", frag: "" },
];

/// `frag` for a style id; `custom` uses the user-supplied fragment.
pub fn style_frag(style_id: &str, custom_frag: &str) -> String {
    let s = AI_IMAGE_STYLES.iter().find(|s| s.id == style_id).unwrap_or(&AI_IMAGE_STYLES[1]);
    if s.id == "custom" { custom_frag.trim().to_string() } else { s.frag.to_string() }
}

pub const NATURE_VIDEO_QUERIES: &[&str] = &[
    "aerial forest",
    "mountain landscape",
    "ocean waves",
    "waterfall",
    "sunset sky",
    "river stream",
    "green leaves",
    "clouds timelapse",
    "bird flying",
    "forest path",
    "lake reflection",
    "desert dunes",
    "rain forest",
    "flower field",
    "snow peaks",
    "northern lights",
    "beach aerial",
    "misty valley",
    "bamboo forest",
    "starry night sky",
    "autumn leaves",
    "spring blossom",
    "coral reef",
    "canyon",
    "island aerial",
];

pub const NATURE_IMAGE_QUERIES: &[&str] = &[
    "forest landscape",
    "mountain peak",
    "ocean horizon",
    "waterfall long exposure",
    "golden sunset field",
    "wild river",
    "macro green leaf",
    "dramatic clouds",
    "bird in flight",
    "woodland path",
    "alpine lake",
    "sand dunes desert",
    "tropical rainforest",
    "wildflower meadow",
    "snowy summit",
    "aurora borealis",
    "aerial beach",
    "foggy valley",
    "bamboo grove",
    "milky way stars",
    "autumn forest",
    "cherry blossom",
    "underwater coral",
    "grand canyon",
    "palm island",
];

/// API credentials entered by the user (never shipped defaults).
#[derive(Clone, Debug, Default)]
pub struct Keys {
    pub groq: String,
    pub pexels: String,
    /// Image-generation keys; requests rotate round-robin so the effective
    /// rate limit is keys × per-key RPM.
    pub image_keys: Vec<String>,
}

impl Keys {
    pub fn image_key_count(&self) -> usize {
        self.image_keys.iter().filter(|k| !k.trim().is_empty()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(s: f64, e: f64, t: &str) -> Line {
        Line { s, e, text: t.into() }
    }

    #[test]
    fn blocks_cover_the_timeline_without_gaps() {
        let lines: Vec<Line> = (0..40).map(|i| line(i as f64 * 2.0, i as f64 * 2.0 + 1.8, "hello world")).collect();
        let blocks = build_scene_blocks(&lines);
        assert!(!blocks.is_empty());
        assert!(blocks.len() <= 150);
        for w in blocks.windows(2) {
            assert!((w[0].e - w[1].s).abs() < 1e-6, "gap/overlap between blocks");
        }
        assert!(blocks[0].s <= 0.001);
    }

    #[test]
    fn words_group_into_lines() {
        let words = vec![
            Word { text: "hello".into(), start: 0.0, end: 0.4, speaker: Some("1".into()) },
            Word { text: "world".into(), start: 0.5, end: 0.9, speaker: Some("1".into()) },
            Word { text: "again".into(), start: 3.0, end: 3.4, speaker: Some("2".into()) },
        ];
        let lines = words_to_lines(&words);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "hello world");
        assert_eq!(lines[1].text, "again");
    }

    #[test]
    fn spread_merges_and_splits() {
        let blocks = vec![
            SceneBlock { s: 0.0, e: 5.0, texts: vec!["a".into()] },
            SceneBlock { s: 5.0, e: 10.0, texts: vec!["b".into()] },
            SceneBlock { s: 10.0, e: 15.0, texts: vec!["c".into()] },
        ];
        let (merged, ch) = spread_blocks_for_count(&blocks, 2);
        assert!(ch);
        assert_eq!(merged.len(), 2);
        let (split, ch2) = spread_blocks_for_count(&blocks, 5);
        assert!(ch2);
        assert_eq!(split.len(), 5);
    }

    #[test]
    fn style_frag_appends_custom() {
        assert!(style_frag("custom", "chalkboard illustration").contains("chalkboard"));
        assert!(style_frag("photo", "").contains("photorealistic"));
        assert!(style_frag("nope", "").contains("film still"));
    }
}
