//! Animated terminal splash for the Feather CLI — `feather up`.
//!
//! A faithful port of `feather_db/splash.py`, so `cargo install feather-db-cli`
//! and `pip install feather-db` open on the same picture. Pure `std`: no colour
//! crate, no terminal crate, no signal handling. 24-bit colour where the
//! terminal advertises it (`COLORTERM=truecolor`), a 256-colour cube otherwise,
//! and plain text when stdout is not a tty, so piping the output stays readable.
//!
//! Themes:
//!   `tide`      the default — sunset over four parallax bands of swell
//!   `sundown`   the sun actually sets across the loop
//!   `noel`      fairy-lit palms and snow over live surf
//!   `horizon`   almost nothing moves; wordmark, a rule, one foam line
//!
//! The motion model is deliberate: the wordmark wipes in over ~1.1 s with a
//! travelling specular highlight, boot lines land every 0.45 s, and the ambient
//! loop afterwards mixes incommensurable frequencies so it never visibly repeats.
//!
//! Deliberately NOT ported from the Python: hiding the cursor. Python restores
//! it from a SIGINT handler; with no handler here a Ctrl-C mid-animation would
//! leave the user's cursor invisible until they ran `reset`. The cursor simply
//! parks at the end of the last drawn row instead.

use std::io::{IsTerminal, Write};
use std::sync::OnceLock;
use std::time::Duration;

pub const COLS: i32 = 92;
pub const ROWS: i32 = 24;

pub const THEMES: [&str; 4] = ["horizon", "noel", "sundown", "tide"];

const WORDMARK: [&str; 6] = [
    "███████╗███████╗ █████╗ ████████╗██╗  ██╗███████╗██████╗ ",
    "██╔════╝██╔════╝██╔══██╗╚══██╔══╝██║  ██║██╔════╝██╔══██╗",
    "█████╗  █████╗  ███████║   ██║   ███████║█████╗  ██████╔╝",
    "██╔══╝  ██╔══╝  ██╔══██║   ██║   ██╔══██║██╔══╝  ██╔══██╗",
    "██║     ███████╗██║  ██║   ██║   ██║  ██║███████╗██║  ██║",
    "╚═╝     ╚══════╝╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝",
];

type Rgb = (f64, f64, f64);

const SUNSET: [Rgb; 4] = [(74., 20., 140.), (199., 44., 128.), (255., 107., 53.), (255., 196., 97.)];
const FUSION: [Rgb; 4] = [(46., 32., 120.), (199., 44., 128.), (255., 120., 60.), (242., 193., 78.)];
const DAWN: [Rgb; 4] = [(38., 46., 96.), (196., 110., 140.), (250., 168., 110.), (255., 226., 170.)];
const MONOC: [Rgb; 4] = [(108., 122., 140.), (160., 176., 192.), (214., 226., 238.), (244., 249., 255.)];

const WATER: [Rgb; 4] = [(40., 120., 186.), (70., 160., 205.), (110., 196., 218.), (150., 220., 232.)];
const NIGHT_WATER: [Rgb; 4] = [(36., 110., 170.), (80., 166., 200.), (128., 206., 220.), (160., 226., 236.)];

const TEXT: Rgb = (236., 238., 245.);
const DIM: Rgb = (124., 133., 150.);
const OK: Rgb = (122., 226., 178.);
const SAND: Rgb = (214., 184., 140.);
const FOAM: Rgb = (226., 240., 246.);

const BOOT: [(&str, &str); 4] = [
    ("engine", "hnsw · bm25 · hybrid score fusion"),
    ("memory", "heat · decay · supersession"),
    ("format", "v10 append-only · time travel"),
    ("safety", "origin tiers · datamarked recall"),
];
const STATS: &str = "1,301 tests green   ·   0.42 MB per save   ·   10 readers, one copy";
const SUBTITLE: &str = "the living context engine   ·   v0.22";

const RESET: &str = "\x1b[0m";

fn truecolor() -> bool {
    matches!(std::env::var("COLORTERM").as_deref(), Ok("truecolor") | Ok("24bit"))
}

fn fg(key: (i32, i32, i32)) -> String {
    let (r, g, b) = (key.0.clamp(0, 255), key.1.clamp(0, 255), key.2.clamp(0, 255));
    if truecolor() {
        format!("\x1b[38;2;{r};{g};{b}m")
    } else {
        format!("\x1b[38;5;{}m", 16 + 36 * (r * 5 / 255) + 6 * (g * 5 / 255) + (b * 5 / 255))
    }
}

fn lerp(a: Rgb, b: Rgb, t: f64) -> Rgb {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t)
}

fn ramp(stops: &[Rgb], t: f64) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    let u = t * (stops.len() - 1) as f64;
    let i = (u as usize).min(stops.len() - 2);
    lerp(stops[i], stops[i + 1], u - i as f64)
}

fn mul(c: Rgb, k: f64) -> Rgb {
    (c.0 * k, c.1 * k, c.2 * k)
}

fn bar(ch: char, n: i32) -> String {
    std::iter::repeat(ch).take(n.max(0) as usize).collect()
}

/// A character grid with per-cell colour.
pub struct Term {
    cols: i32,
    rows: i32,
    color: bool,
    ch: Vec<Vec<char>>,
    co: Vec<Vec<Rgb>>,
}

impl Term {
    pub fn new(cols: i32, rows: i32, color: bool) -> Self {
        Term {
            cols,
            rows,
            color,
            ch: vec![vec![' '; cols.max(0) as usize]; rows.max(0) as usize],
            co: vec![vec![DIM; cols.max(0) as usize]; rows.max(0) as usize],
        }
    }

    fn write(&mut self, x: i32, y: i32, s: &str, col: Rgb, over: bool) {
        if y < 0 || y >= self.rows {
            return;
        }
        for (i, c) in s.chars().enumerate() {
            let xx = x + i as i32;
            if xx >= 0 && xx < self.cols && (over || c != ' ') {
                self.ch[y as usize][xx as usize] = c;
                self.co[y as usize][xx as usize] = col;
            }
        }
    }

    fn put(&mut self, x: i32, y: i32, s: &str, col: Rgb) {
        self.write(x, y, s, col, false)
    }

    fn put_over(&mut self, x: i32, y: i32, s: &str, col: Rgb) {
        self.write(x, y, s, col, true)
    }

    fn mid(&mut self, y: i32, s: &str, col: Rgb) {
        let n = s.chars().count() as i32;
        self.put(((self.cols - n) / 2).max(0), y, s, col);
    }

    fn blank(&self, x: i32, y: i32) -> bool {
        y >= 0 && y < self.rows && x >= 0 && x < self.cols && self.ch[y as usize][x as usize] == ' '
    }

    pub fn render(&self) -> String {
        if !self.color {
            return self
                .ch
                .iter()
                .map(|r| r.iter().collect::<String>().trim_end().to_string())
                .collect::<Vec<_>>()
                .join("\n");
        }
        let mut out: Vec<String> = Vec::with_capacity(self.rows as usize);
        for y in 0..self.rows as usize {
            let mut line = String::new();
            let mut cur: Option<(i32, i32, i32)> = None;
            for x in 0..self.cols as usize {
                let c = self.ch[y][x];
                if c == ' ' {
                    if cur.is_some() {
                        line.push_str(RESET);
                        cur = None;
                    }
                    line.push(' ');
                    continue;
                }
                let (r, g, b) = self.co[y][x];
                let key = (r as i32, g as i32, b as i32);
                if cur != Some(key) {
                    line.push_str(&fg(key));
                    cur = Some(key);
                }
                line.push(c);
            }
            line.push_str(RESET);
            line.push_str("\x1b[K");
            out.push(line);
        }
        out.join("\n")
    }
}

// ── scene pieces ────────────────────────────────────────────────────────────

fn wordmark(t_: &mut Term, x: i32, y: i32, stops: &[Rgb], t: f64, reveal: f64) {
    let w = WORDMARK[0].chars().count();
    let upto = (w as f64 * reveal) as usize;
    for (r, row) in WORDMARK.iter().enumerate() {
        for (c, chr) in row.chars().enumerate() {
            if chr == ' ' || c >= upto {
                continue;
            }
            let base = ramp(stops, c as f64 / (w - 1) as f64);
            let shine = ((c as f64 / w as f64) * 6.0 - t * 2.4).sin();
            let b = 1.0 + 0.32 * shine.max(0.0).powi(3);
            let mut buf = [0u8; 4];
            t_.put(x + c as i32, y + r as i32, chr.encode_utf8(&mut buf),
                   mul(base, b * (1.0 - 0.06 * r as f64)));
        }
    }
}

fn boot_block(t_: &mut Term, x: i32, y: i32, n: usize) {
    for (i, line) in BOOT.iter().enumerate().take(n) {
        let (name, detail) = *line;
        let row = y + i as i32;
        t_.put(x, row, "◆", OK);
        t_.put(x + 2, row, name, TEXT);
        t_.put(x + 11, row, detail, DIM);
        t_.put(x + 47, row, "ready", OK);
    }
}


/// Parallax swell: each band runs at its own rate, so the sea has depth.
fn water(t_: &mut Term, y0: i32, rows: i32, stops: &[Rgb], t: f64, left: i32, right: i32, speed: f64) {
    for r in 0..rows {
        let y = y0 + r;
        if y < 0 || y >= t_.rows {
            continue;
        }
        let rf = r as f64;
        let sp = (0.55 + rf * 0.42) * speed;
        let col = mul(ramp(stops, 0.3 + rf * 0.19), 1.0 - 0.10 * rf);
        let mut buf = String::new();
        for x in left..right {
            let xf = x as f64;
            let p = (xf * 0.25 - t * 1.6 * sp + rf * 1.5).sin() * 0.6
                + (xf * 0.09 + t * 0.7 * sp + rf * 0.8).sin() * 0.4;
            buf.push(if p > 0.42 { '≈' } else if p > -0.1 { '~' } else if p > -0.5 { '-' } else { ' ' });
        }
        t_.put(left, y, &buf, col);
    }
}

/// The waterline runs up the sand and drags back.
fn foam(t_: &mut Term, y: i32, t: f64, left: i32, right: i32, col: Rgb) {
    let adv = (t * 0.42).sin() * 0.5 + 0.5;
    let mut buf = String::new();
    for x in left..right {
        let n = (x as f64 * 0.33 + t * 0.9).sin() * 0.5 + 0.5;
        buf.push(if n < adv * 0.85 { '▁' } else { ' ' });
    }
    t_.put(left, y, &buf, mul(col, 0.55 + 0.45 * adv));
}

fn sun_reflection(t_: &mut Term, cx: i32, y0: i32, rows: i32, t: f64, col: Rgb) {
    for r in 0..rows {
        let w = 1 + r;
        let shade = 0.35 + 0.40 * (t * 2.1 + r as f64 * 1.3).sin().abs();
        let off = ((t * 1.4 + r as f64).sin() * 1.2).round() as i32;
        t_.put(cx - w + off, y0 + r, &bar('░', w * 2 + 1), mul(col, shade));
    }
}

fn palm(t_: &mut Term, bx: i32, by: i32, t: f64, ph: f64, lit: bool) {
    let sway = (t * 0.85 + ph).sin() * 0.6 + (t * 1.9 + ph * 2.0).sin() * 0.35;
    let s = (sway * 1.6).round() as i32;
    let frond: Rgb = (64., 166., 100.);
    t_.put(bx - 5 + s, by - 5, "\\\\\\  ///", frond);
    t_.put(bx - 4 + s, by - 4, "\\\\ //", frond);
    t_.put(bx - 2 + s, by - 3, "\\|/", frond);
    t_.put(bx + s, by - 3, "o", (255., 196., 97.));
    for i in 0..3 {
        let lean = (sway * (2 - i) as f64 * 0.7).round() as i32;
        t_.put(bx + lean, by - 2 + i, "│", (152., 114., 82.));
    }
    if lit {
        let pal: [Rgb; 4] = [(255., 95., 95.), (255., 215., 95.), (130., 235., 160.), (150., 185., 255.)];
        for (i, (dx, dy)) in [(-4, -5), (-1, -5), (2, -5), (-3, -4), (1, -4), (3, -3)].iter().enumerate() {
            let p = (t * 3.1 + i as f64 * 1.7).sin();
            if p > -0.2 {
                t_.put(bx + dx + s, by + dy, "*", mul(pal[i % 4], 0.5 + 0.5 * p.max(0.0)));
            }
        }
    }
}

fn pine(t_: &mut Term, bx: i32, by: i32, t: f64, ph: f64) {
    for (i, row) in ["▲", "▲▲▲", "▲▲▲▲▲"].iter().enumerate() {
        let n = row.chars().count() as i32;
        t_.put(bx - n / 2, by - 4 + i as i32, row, (36., 130., 78.));
    }
    t_.put(bx, by - 1, "║", (120., 86., 56.));
    t_.put(bx, by - 5, "★", mul((242., 193., 78.), 0.5 + 0.5 * (t * 4.0 + ph).sin()));
    let pal: [Rgb; 3] = [(222., 64., 74.), (242., 200., 92.), (150., 185., 255.)];
    for (i, (dx, dy)) in [(0, -3), (-1, -2), (1, -2), (-2, -2)].iter().enumerate() {
        if (t * 2.4 + i as f64 * 2.1 + ph).sin() > -0.35 {
            t_.put(bx + dx, by + dy, "o", pal[i % 3]);
        }
    }
}

/// A Lehmer generator seeded at 99 — the same sequence the Python uses, so the
/// snow and stars fall in the same places in both ports.
fn particles() -> &'static Vec<[f64; 4]> {
    static P: OnceLock<Vec<[f64; 4]>> = OnceLock::new();
    P.get_or_init(|| {
        let mut s: u64 = 99;
        let mut out = Vec::with_capacity(180);
        for _ in 0..180 {
            let mut vals = [0.0f64; 4];
            for v in vals.iter_mut() {
                s = (s * 16807) % 2147483647;
                *v = s as f64 / 2147483647.0;
            }
            out.push(vals);
        }
        out
    })
}

fn snow(t_: &mut Term, t: f64, n: usize, keep: (i32, i32), margin: i32, col: Rgb) {
    let glyphs = ['*', '·', '✦', '\''];
    for (i, f) in particles().iter().take(n).enumerate() {
        let cols = t_.cols as f64;
        let x = ((f[0] * cols + (t * 0.5 + f[3] * 9.0).sin() * 2.5 + cols).rem_euclid(cols)) as i32;
        let y = ((f[1] + t * 0.035 * (0.3 + f[2])).rem_euclid(1.0) * (t_.rows - 3) as f64) as i32;
        if y >= keep.0 && y <= keep.1 && x >= margin && x <= t_.cols - margin {
            continue;
        }
        if !t_.blank(x, y) {
            continue;
        }
        let mut buf = [0u8; 4];
        t_.put(x, y, glyphs[i & 3].encode_utf8(&mut buf), mul(col, 0.45 + 0.45 * f[2]));
    }
}

fn stars(t_: &mut Term, t: f64, rows: i32, n: usize) {
    for f in particles().iter().take(n) {
        let x = (f[0] * t_.cols as f64) as i32;
        let y = (f[1] * rows as f64) as i32;
        if !t_.blank(x, y) {
            continue;
        }
        let g = if f[2] > 0.8 { "✦" } else { "·" };
        t_.put(x, y, g, mul((200., 215., 245.), 0.30 + 0.5 * (t * 1.2 + f[3] * 9.0).sin().abs()));
    }
}

fn intro(t_: &mut Term, t: f64, stops: &[Rgb], sub: &str, tag: &str, tag_col: Rgb) {
    let w = t_.cols;
    let x = (w - WORDMARK[0].chars().count() as i32) / 2;
    wordmark(t_, x, 2, stops, t, (t / 1.1).powf(0.75).min(1.0));
    if t > 1.00 {
        t_.mid(8, sub, TEXT);
    }
    if t > 1.15 && !tag.is_empty() {
        t_.mid(9, tag, tag_col);
    }
    let landed = if t < 1.25 { 0 } else { ((t - 1.25) / 0.45) as usize + 1 };
    boot_block(t_, (w - 52) / 2, 11, landed);
}

// ── themes ──────────────────────────────────────────────────────────────────
//
// Each scene hoists the grid size into `w`/`h` first. Rust's two-phase borrows
// cover `t_.put(t_.cols - 14, ..)` (a method call) but NOT `water(t_, .., t_.cols - 2, ..)`
// (a plain call, where the reborrow for argument 1 is live while argument 7 reads
// `t_`), so the hoist is load-bearing, not style.

fn scene_tide(t_: &mut Term, t: f64) {
    let (w, h) = (t_.cols, t_.rows);
    stars(t_, t, 2, 26);
    intro(t_, t, &SUNSET, SUBTITLE, "sunset over the arabian sea", (255., 196., 97.));
    let sand = h - 4;
    t_.put(w - 14, sand - 8, "▄▄▄", ramp(&SUNSET, 0.88));
    t_.put(w - 14, sand - 7, "███", ramp(&SUNSET, 0.88));
    sun_reflection(t_, w - 13, sand - 4, 4, t, ramp(&SUNSET, 0.80));
    water(t_, sand - 4, 4, &WATER, t, 2, w - 2, 1.0);
    foam(t_, sand - 1, t, 2, w - 2, FOAM);
    t_.put(0, sand, &bar('▁', w), SAND);
    t_.mid(h - 1, STATS, DIM);
}

fn scene_sundown(t_: &mut Term, t: f64) {
    let (w, h) = (t_.cols, t_.rows);
    let k = (t * 0.22).sin() * 0.5 + 0.5;
    let sky: Vec<Rgb> = (0..4).map(|i| lerp(SUNSET[i], DAWN[i], k)).collect();
    for y in 0..2 {
        t_.put_over(0, y, &bar('·', w), mul(ramp(&sky, 0.1 + y as f64 * 0.1), 0.4));
    }
    intro(t_, t, &sky, SUBTITLE, "goa  ·  december", ramp(&sky, 0.9));
    let sand = h - 4;
    let sy = sand - 9 + (k * 4.0).round() as i32;
    t_.put(w - 20, sy, "▄▄▄▄▄", ramp(&sky, 0.92));
    t_.put(w - 20, sy + 1, "█████", ramp(&sky, 0.92));
    sun_reflection(t_, w - 18, sand - 4, 4, t, ramp(&sky, 0.85));
    water(t_, sand - 4, 4, &NIGHT_WATER, t, 2, w - 2, 0.8);
    foam(t_, sand - 1, t, 2, w - 2, FOAM);
    t_.put(0, sand, &bar('▁', w), SAND);
    t_.mid(h - 1, STATS, DIM);
}

fn scene_noel(t_: &mut Term, t: f64) {
    let (w, h) = (t_.cols, t_.rows);
    intro(t_, t, &FUSION, SUBTITLE, "christmas on the beach  ·  goa", (122., 226., 178.));
    let sand = h - 4;
    water(t_, sand - 3, 3, &NIGHT_WATER, t, 24, w - 24, 0.85);
    foam(t_, sand - 1, t, 24, w - 24, FOAM);
    palm(t_, 9, sand, t, 0.0, true);
    pine(t_, w - 22, sand, t, 0.6);
    palm(t_, w - 10, sand, t, 2.1, true);
    t_.put(0, sand, &bar('▁', w), SAND);
    snow(t_, t, 70, (2, 15), 13, (226., 240., 252.));
    t_.mid(h - 1, STATS, DIM);
}

fn scene_horizon(t_: &mut Term, t: f64) {
    let (w, h) = (t_.cols, t_.rows);
    let x = (w - WORDMARK[0].chars().count() as i32) / 2;
    wordmark(t_, x, 4, &MONOC, t, (t / 1.1).powf(0.75).min(1.0));
    if t > 1.0 {
        t_.put(x, 11, &bar('─', 57), (58., 66., 80.));
    }
    if t > 1.1 {
        t_.put(x, 12, "the living context engine", TEXT);
        t_.put(x + 52, 12, "v0.22", DIM);
    }
    if t > 1.3 {
        t_.put(x, 14, "embedded · single file · no server", DIM);
    }
    let sand = h - 4;
    t_.put(w - 18, sand - 5, "▄▄▄", (210., 190., 170.));
    t_.put(0, sand - 3, &bar('─', w), (48., 56., 70.));
    foam(t_, sand - 1, t, 2, w - 2, (150., 170., 190.));
    t_.put(0, sand, &bar('▁', w), (92., 88., 84.));
}


fn scene(theme: &str) -> Option<fn(&mut Term, f64)> {
    match theme {
        "tide" => Some(scene_tide),
        "sundown" => Some(scene_sundown),
        "noel" => Some(scene_noel),
        "horizon" => Some(scene_horizon),
        _ => None,
    }
}

/// Render one frame as a string. Useful for tests and for screenshots.
pub fn frame(theme: &str, t: f64, cols: i32, rows: i32, color: bool) -> String {
    let mut term = Term::new(cols, rows, color);
    if let Some(f) = scene(theme) {
        f(&mut term, t);
    }
    term.render()
}

fn env_cols() -> Option<i32> {
    std::env::var("COLUMNS").ok()?.trim().parse::<i32>().ok()
}

/// `feather up` — animate, then leave the final frame on screen.
pub fn run(
    theme: &str,
    statik: bool,
    seconds: f64,
    fps: f64,
    no_color: bool,
    cols: Option<i32>,
) -> Result<(), String> {
    if scene(theme).is_none() {
        return Err(format!("unknown theme {theme:?} — try one of: {}", THEMES.join(", ")));
    }
    let tty = std::io::stdout().is_terminal();
    let color = !no_color && tty && std::env::var_os("NO_COLOR").is_none();
    let cols = cols.or_else(env_cols).unwrap_or(COLS).clamp(72, 110);

    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    // Not a tty: one frame, no escapes, no sleeping — `feather up > shot.txt`
    // and `feather up | less` both stay readable.
    if statik || !tty {
        writeln!(out, "{}", frame(theme, 2.4, cols, ROWS, color)).map_err(|e| e.to_string())?;
        return out.flush().map_err(|e| e.to_string());
    }

    let fps = fps.max(1.0);
    let dt = 1.0 / fps;
    let frames = ((seconds.max(0.0) * fps) as i64).max(1);
    write!(out, "\x1b[2J").map_err(|e| e.to_string())?;
    for i in 0..frames {
        write!(out, "\x1b[H{}", frame(theme, i as f64 * dt, cols, ROWS, color))
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
        std::thread::sleep(Duration::from_secs_f64(dt));
    }
    writeln!(out, "{RESET}").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}

/// What bare `feather` prints: the splash as a still, then the commands. No
/// animation and no sleeping, so it stays usable as the thing you run to
/// remember the flags.
pub fn banner() -> Result<(), String> {
    let tty = std::io::stdout().is_terminal();
    let color = tty && std::env::var_os("NO_COLOR").is_none();
    let cols = env_cols().unwrap_or(COLS).clamp(72, 110);
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    writeln!(out, "{}", frame("tide", 2.4, cols, ROWS, color)).map_err(|e| e.to_string())?;
    writeln!(
        out,
        "\n  new · add · search · link · erase · up        feather <command> --help\n"
    )
    .map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMES: [f64; 10] = [0.0, 0.3, 0.9, 1.1, 1.26, 1.7, 2.4, 7.0, 41.3, 600.0];

    fn strip_ansi(s: &str) -> String {
        let mut out = String::new();
        let mut it = s.chars().peekable();
        while let Some(c) = it.next() {
            if c != '\x1b' {
                out.push(c);
                continue;
            }
            if it.peek() == Some(&'[') {
                it.next();
                for c2 in it.by_ref() {
                    if c2.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        }
        out
    }

    /// An index that walks off the grid as the scene animates is the failure
    /// that actually happens, and it happens at one time in one theme.
    #[test]
    fn frame_is_exactly_the_grid() {
        for theme in THEMES {
            for t in TIMES {
                let f = frame(theme, t, 92, 24, false);
                let rows: Vec<&str> = f.split('\n').collect();
                assert_eq!(rows.len(), 24, "{theme}@{t}: {} rows", rows.len());
                for r in rows {
                    assert!(r.chars().count() <= 92, "{theme}@{t}: row of {} overflows 92", r.chars().count());
                }
            }
        }
    }

    #[test]
    fn narrow_and_wide_terminals() {
        for cols in [72, 80, 92, 110] {
            for theme in THEMES {
                for r in frame(theme, 2.4, cols, 24, false).split('\n') {
                    assert!(r.chars().count() <= cols as usize, "{theme}@{cols}");
                }
            }
        }
    }

    #[test]
    fn colour_frame_decolourises_to_the_same_grid() {
        for theme in THEMES {
            let plain = frame(theme, 2.4, 92, 24, false);
            let stripped = strip_ansi(&frame(theme, 2.4, 92, 24, true));
            let a: Vec<&str> = stripped.split('\n').map(|r| r.trim_end()).collect();
            let b: Vec<&str> = plain.split('\n').map(|r| r.trim_end()).collect();
            assert_eq!(a, b, "{theme}");
        }
    }

    #[test]
    fn no_colour_frame_has_no_escapes() {
        assert!(!frame("tide", 2.4, 92, 24, false).contains('\x1b'));
    }

    /// The intro wipe must actually wipe: less ink early, full ink later.
    #[test]
    fn wordmark_reveals_then_completes() {
        let early = frame("tide", 0.25, 92, 24, false).matches('█').count();
        let late = frame("tide", 2.4, 92, 24, false).matches('█').count();
        assert!(early > 0 && early < late, "early={early} late={late}");
    }

    #[test]
    fn boot_lines_land_one_by_one() {
        assert_eq!(frame("tide", 1.0, 92, 24, false).matches("ready").count(), 0);
        assert_eq!(frame("tide", 3.5, 92, 24, false).matches("ready").count(), 4);
    }

    #[test]
    fn every_theme_is_reachable_and_draws_something() {
        for theme in THEMES {
            assert!(scene(theme).is_some(), "{theme}");
            assert!(!frame(theme, 2.4, 92, 24, false).trim().is_empty(), "{theme}");
        }
    }

    #[test]
    fn an_unknown_theme_is_an_error_not_a_blank_screen() {
        assert!(scene("goa").is_none());
        assert!(run("goa", true, 0.0, 30.0, true, None).is_err());
    }

    /// The Lehmer stream is shared with the Python port; if it drifts, snow and
    /// stars stop falling in the same places and the two splashes diverge.
    #[test]
    fn particle_stream_matches_the_python_seed() {
        let p = particles();
        assert_eq!(p.len(), 180);
        // s0 = 99 * 16807 % 2147483647 = 1663893
        assert!((p[0][0] - 1663893.0 / 2147483647.0).abs() < 1e-15, "{}", p[0][0]);
        assert!(p.iter().all(|f| f.iter().all(|v| *v >= 0.0 && *v < 1.0)));
    }
}
