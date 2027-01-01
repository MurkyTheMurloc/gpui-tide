// Modified by Longbridge for gpui-fast.
//! Frame timing written to a file for benchmarks.
//!
//! Set `GPUI_FRAME_STATS=<path>` before launch and every platform frame request ("tick") appends
//! one `F` line to that file, with an `S` summary line once a second. The header line gives the
//! wall-clock time that `F` timestamps count from, so a runner can cut a measurement window.
//! With the variable unset the recorder never exists and every hook reduces to one load of an
//! initialised `LazyLock`.
//!
//! All hooks run on the thread that drives frames. Phase times nest as follows: `tick` covers the
//! whole frame request, `draw` covers render, prepaint, layout, paint and finish, and `present`
//! covers acquire, encode and queue_present. `layout` is taffy's `compute_layout`, which runs
//! inside prepaint, so the recorded prepaint excludes it.

use std::{
    fmt::Write as _,
    fs::OpenOptions,
    io::{BufWriter, Write as _},
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};

use crate::FrameRequestSource;

/// The environment variable that names the output file.
pub const ENV_VAR: &str = "GPUI_FRAME_STATS";

/// A timed part of a frame. See the module docs for how the phases nest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Phase {
    /// The whole platform frame request, from callback entry to return.
    Tick,
    /// `on_next_frame` callbacks run before drawing, which is where animations step.
    Callbacks,
    /// `Window::draw` as a whole.
    Draw,
    /// Root `request_layout`, which renders every dirty view and builds the taffy tree.
    Render,
    /// Everything between request_layout and paint, including layout.
    Prepaint,
    /// Taffy layout, including text measurement callbacks.
    Layout,
    /// Root paint, deferred draws and overlays.
    Paint,
    /// `PlatformWindow::draw`, the renderer's whole share of the frame.
    Present,
    /// Waiting for a swapchain image in `get_current_texture`.
    Acquire,
    /// Writing instance data, encoding passes and submitting them.
    Encode,
    /// `Queue::present`, which hands the image to the compositor.
    QueuePresent,
}

const PHASES: usize = 11;

/// Column names of an `F` line, in order.
const COLUMNS: &str = "t_ms src drew presented tick_us callbacks_us render_us layout_us \
                       prepaint_us paint_us finish_us acquire_us encode_us queue_present_us \
                       present_other_us gap_us";

static RECORDER: LazyLock<Option<Mutex<Recorder>>> = LazyLock::new(|| {
    let path = std::env::var_os(ENV_VAR)?;
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .inspect_err(|error| eprintln!("frame_stats: cannot open {path:?}: {error}"))
        .ok()?;
    let mut out = BufWriter::new(file);
    let now = Instant::now();
    let unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    let _ = writeln!(
        out,
        "# pid {} epoch_unix_ms {unix_ms} columns: {COLUMNS}",
        std::process::id()
    );
    Some(Mutex::new(Recorder {
        out,
        epoch: now,
        frame: Frame::default(),
        depth: 0,
        last_present: None,
        last_layout: None,
        second: Second::new(now),
    }))
});

/// The open output and the frame being accumulated.
struct Recorder {
    out: BufWriter<std::fs::File>,
    epoch: Instant,
    frame: Frame,
    /// Nesting depth of ticks, so a re-entrant request does not cut the outer frame short.
    depth: u32,
    last_present: Option<Instant>,
    last_layout: Option<crate::fast::stats::LayoutStats>,
    second: Second,
}

/// Accumulated times and flags of one tick.
#[derive(Default)]
struct Frame {
    phases: [Duration; PHASES],
    native: bool,
    drew: bool,
    presented: bool,
    gap: Option<Duration>,
}

/// Counters for the one-second summary line.
struct Second {
    start: Instant,
    ticks: u32,
    native: u32,
    drawn: u32,
    presented: u32,
    drawn_ticks: Vec<u32>,
    gaps: Vec<u32>,
    phase_sums: [Duration; PHASES],
    layout_latest: Option<crate::fast::stats::LayoutStats>,
    renderer: Option<(usize, usize, usize)>,
    wp_presented: u32,
    wp_discarded: u32,
    wp_zero_copy: u32,
    wp_refresh_ns: u32,
    wp_latencies_us: Vec<u32>,
}

impl Second {
    fn new(start: Instant) -> Self {
        Self {
            start,
            ticks: 0,
            native: 0,
            drawn: 0,
            presented: 0,
            drawn_ticks: Vec::with_capacity(256),
            gaps: Vec::with_capacity(256),
            phase_sums: [Duration::ZERO; PHASES],
            layout_latest: None,
            renderer: None,
            wp_presented: 0,
            wp_discarded: 0,
            wp_zero_copy: 0,
            wp_refresh_ns: 0,
            wp_latencies_us: Vec::with_capacity(256),
        }
    }
}

/// Starts timing a whole frame request and finishes it when dropped. Construct one at the top
/// of the platform's frame request handler so early returns are counted too.
#[must_use]
pub struct Tick(Option<Instant>);

impl Tick {
    /// Begins a tick, or returns an inert guard when stats are off.
    pub fn begin(source: FrameRequestSource) -> Self {
        let Some(recorder) = recorder() else {
            return Self(None);
        };
        let mut recorder = recorder.lock().unwrap_or_else(|e| e.into_inner());
        recorder.depth += 1;
        // The frame was reset when the last tick finished. A present made between ticks, such as
        // a held frame going out just before this request, stays with it.
        if recorder.depth == 1 {
            recorder.frame.native = source == FrameRequestSource::NativeCallback;
        }
        Self(Some(Instant::now()))
    }
}

impl Drop for Tick {
    fn drop(&mut self) {
        let Some(start) = self.0 else {
            return;
        };
        let Some(recorder) = recorder() else {
            return;
        };
        let mut recorder = recorder.lock().unwrap_or_else(|e| e.into_inner());
        recorder.depth = recorder.depth.saturating_sub(1);
        if recorder.depth == 0 {
            recorder.frame.phases[Phase::Tick as usize] += start.elapsed();
            recorder.finish_tick();
        }
    }
}

/// Whether `GPUI_FRAME_STATS` is set and its file opened.
#[inline]
pub fn enabled() -> bool {
    recorder().is_some()
}

/// The current time when stats are on, for a later [`record`].
#[inline]
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Adds the time since `since` to `phase` of the current frame. `None` is a no-op.
#[inline]
pub fn record(phase: Phase, since: Option<Instant>) {
    let Some(since) = since else {
        return;
    };
    let elapsed = since.elapsed();
    if let Some(recorder) = recorder() {
        let mut recorder = recorder.lock().unwrap_or_else(|e| e.into_inner());
        recorder.frame.phases[phase as usize] += elapsed;
    }
}

/// Marks that the current tick drew a new frame.
#[inline]
pub fn mark_drawn() {
    if let Some(recorder) = recorder() {
        recorder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frame
            .drew = true;
    }
}

/// Marks that the renderer handed an image to the compositor during the current tick.
#[inline]
pub fn mark_presented() {
    if let Some(recorder) = recorder() {
        let now = Instant::now();
        let mut recorder = recorder.lock().unwrap_or_else(|e| e.into_inner());
        recorder.frame.presented = true;
        recorder.frame.gap = recorder.last_present.map(|last| now - last);
        recorder.last_present = Some(now);
    }
}

/// Records cumulative layout/shaping counters for the current one-second summary window.
#[inline]
pub(crate) fn record_layout_stats(stats: crate::fast::stats::LayoutStats) {
    if let Some(recorder) = recorder() {
        let mut recorder = recorder.lock().unwrap_or_else(|e| e.into_inner());
        if recorder.last_layout.is_none() {
            recorder.last_layout = Some(stats);
        }
        recorder.second.layout_latest = Some(stats);
    }
}

/// Records renderer atlas page/tile counts and `SceneGlobals` slot capacity for the
/// current one-second summary window.
#[inline]
pub fn record_renderer_stats(atlas_pages: usize, atlas_tiles: usize, globals_capacity: usize) {
    if let Some(recorder) = recorder() {
        recorder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .second
            .renderer = Some((atlas_pages, atlas_tiles, globals_capacity));
    }
}

/// Records a Wayland `wp_presentation_feedback` presentation sample.
#[inline]
pub fn record_presentation(latency_us: u64, refresh_ns: u32, zero_copy: bool) {
    if let Some(recorder) = recorder() {
        let mut recorder = recorder.lock().unwrap_or_else(|e| e.into_inner());
        recorder.second.wp_presented += 1;
        if zero_copy {
            recorder.second.wp_zero_copy += 1;
        }
        if refresh_ns > 0 {
            recorder.second.wp_refresh_ns = refresh_ns;
        }
        recorder
            .second
            .wp_latencies_us
            .push(latency_us.min(u32::MAX as u64) as u32);
    }
}

/// Records a Wayland `wp_presentation_feedback` discarded frame.
#[inline]
pub fn record_presentation_discarded() {
    if let Some(recorder) = recorder() {
        recorder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .second
            .wp_discarded += 1;
    }
}

#[inline]
fn recorder() -> Option<&'static Mutex<Recorder>> {
    RECORDER.as_ref()
}

impl Recorder {
    fn finish_tick(&mut self) {
        let now = Instant::now();
        let frame = std::mem::take(&mut self.frame);
        let us = |phase: Phase| frame.phases[phase as usize].as_micros() as u64;
        let layout = us(Phase::Layout);
        let prepaint = us(Phase::Prepaint).saturating_sub(layout);
        let finish = us(Phase::Draw)
            .saturating_sub(us(Phase::Render) + us(Phase::Prepaint) + us(Phase::Paint));
        let present_other = us(Phase::Present)
            .saturating_sub(us(Phase::Acquire) + us(Phase::Encode) + us(Phase::QueuePresent));
        let gap = frame.gap.map_or(0, |gap| gap.as_micros() as u64);
        let _ = writeln!(
            self.out,
            "F {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
            (now - self.epoch).as_millis(),
            match frame.native {
                true => "n",
                false => "l",
            },
            frame.drew as u8,
            frame.presented as u8,
            us(Phase::Tick),
            us(Phase::Callbacks),
            us(Phase::Render),
            layout,
            prepaint,
            us(Phase::Paint),
            finish,
            us(Phase::Acquire),
            us(Phase::Encode),
            us(Phase::QueuePresent),
            present_other,
            gap,
        );

        let second = &mut self.second;
        second.ticks += 1;
        second.native += frame.native as u32;
        second.drawn += frame.drew as u32;
        second.presented += frame.presented as u32;
        if frame.drew {
            second.drawn_ticks.push(us(Phase::Tick) as u32);
        }
        if frame.presented && gap > 0 {
            second.gaps.push(gap as u32);
        }
        for (sum, phase) in second.phase_sums.iter_mut().zip(frame.phases) {
            *sum += phase;
        }
        if now - second.start >= Duration::from_secs(1) {
            self.write_second(now);
        }
    }

    fn write_second(&mut self, now: Instant) {
        let second = std::mem::replace(&mut self.second, Second::new(now));
        let prev_layout = self.last_layout;
        if let Some(latest) = second.layout_latest {
            self.last_layout = Some(latest);
        }
        let line = format_second_line(self.epoch, now, second, prev_layout);
        let _ = writeln!(self.out, "{line}");
        let _ = self.out.flush();
    }
}

fn format_second_line(
    epoch: Instant,
    now: Instant,
    second: Second,
    prev_layout: Option<crate::fast::stats::LayoutStats>,
) -> String {
    let span = (now - second.start).as_secs_f64().max(f64::EPSILON);
    let mut ticks = second.drawn_ticks;
    let mut gaps = second.gaps;
    ticks.sort_unstable();
    gaps.sort_unstable();
    let ms = |v: u32| v as f64 / 1000.0;
    let drawn = second.drawn.max(1) as f64;
    let mean = |phase: Phase| second.phase_sums[phase as usize].as_secs_f64() * 1000.0 / drawn;
    let mut line = String::new();
    let _ = write!(
        line,
        "S {:.1} ticks {} native {} drawn {} presented {} fps {:.1} \
         tick_ms p50 {:.2} p95 {:.2} p99 {:.2} max {:.2} gap_ms p50 {:.2} p95 {:.2} max {:.2} \
         per_drawn_ms tick {:.2} cb {:.2} render {:.2} layout {:.2} prepaint {:.2} paint {:.2} \
         present {:.2} acquire {:.2} encode {:.2} queue_present {:.2}",
        (now - epoch).as_secs_f64(),
        second.ticks,
        second.native,
        second.drawn,
        second.presented,
        second.presented as f64 / span,
        ms(percentile(&ticks, 50)),
        ms(percentile(&ticks, 95)),
        ms(percentile(&ticks, 99)),
        ms(ticks.last().copied().unwrap_or(0)),
        ms(percentile(&gaps, 50)),
        ms(percentile(&gaps, 95)),
        ms(gaps.last().copied().unwrap_or(0)),
        mean(Phase::Tick),
        mean(Phase::Callbacks),
        mean(Phase::Render),
        mean(Phase::Layout),
        mean(Phase::Prepaint) - mean(Phase::Layout),
        mean(Phase::Paint),
        mean(Phase::Present),
        mean(Phase::Acquire),
        mean(Phase::Encode),
        mean(Phase::QueuePresent),
    );
    if let Some(latest) = second.layout_latest {
        let base = prev_layout.unwrap_or_default();
        let _ = write!(
            line,
            " layout nodes_new {} nodes_reused {} style_writes {} measures {} lines_shaped {} \
             views_built {} views_reused {} layer_comp {} layer_repaint {} tiles_dirty {} \
             layer_demoted {}",
            latest.nodes_created.saturating_sub(base.nodes_created),
            latest.nodes_reused.saturating_sub(base.nodes_reused),
            latest.style_writes.saturating_sub(base.style_writes),
            latest.measure_calls.saturating_sub(base.measure_calls),
            latest.lines_shaped.saturating_sub(base.lines_shaped),
            latest.views_built.saturating_sub(base.views_built),
            latest.views_reused.saturating_sub(base.views_reused),
            latest
                .layer_frames_composited
                .saturating_sub(base.layer_frames_composited),
            latest
                .layer_frames_repainted
                .saturating_sub(base.layer_frames_repainted),
            latest.tiles_dirtied.saturating_sub(base.tiles_dirtied),
            latest.layers_demoted.saturating_sub(base.layers_demoted),
        );
    }
    if let Some((atlas_pages, atlas_tiles, globals_cap)) = second.renderer {
        let _ = write!(
            line,
            " gpu atlas_pages {} atlas_tiles {} globals_cap {}",
            atlas_pages, atlas_tiles, globals_cap
        );
    }
    if second.wp_presented > 0 || second.wp_discarded > 0 {
        let mut latencies = second.wp_latencies_us;
        latencies.sort_unstable();
        let _ = write!(
            line,
            " wp_present ok {} discarded {} zero_copy {} refresh_ms {:.2} \
             latency_ms p50 {:.2} p95 {:.2} max {:.2}",
            second.wp_presented,
            second.wp_discarded,
            second.wp_zero_copy,
            second.wp_refresh_ns as f64 / 1_000_000.0,
            ms(percentile(&latencies, 50)),
            ms(percentile(&latencies, 95)),
            ms(latencies.last().copied().unwrap_or(0)),
        );
    }
    line
}

/// The nearest-rank percentile of an ascending slice, or zero when it is empty.
fn percentile(sorted: &[u32], pct: usize) -> u32 {
    match sorted.len() {
        0 => 0,
        len => sorted[((len * pct).div_ceil(100)).saturating_sub(1).min(len - 1)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_line_includes_layout_deltas_gpu_gauges_and_wp_presentation() {
        let epoch = Instant::now();
        let mut second = Second::new(epoch);
        second.ticks = 60;
        second.drawn = 60;
        second.presented = 60;
        let prev = crate::LayoutStats {
            nodes_created: 10,
            nodes_reused: 100,
            lines_shaped: 5,
            layer_frames_composited: 20,
            ..Default::default()
        };
        second.layout_latest = Some(crate::LayoutStats {
            nodes_created: 13,
            nodes_reused: 160,
            style_writes: 7,
            measure_calls: 4,
            lines_shaped: 8,
            views_built: 2,
            views_reused: 58,
            layer_frames_composited: 50,
            layer_frames_repainted: 1,
            tiles_dirtied: 2,
            layers_demoted: 0,
            ..Default::default()
        });
        second.renderer = Some((3, 412, 16));
        second.wp_presented = 58;
        second.wp_discarded = 2;
        second.wp_zero_copy = 40;
        second.wp_refresh_ns = 6_944_444;
        second.wp_latencies_us = vec![4_500, 6_000, 8_200];

        let line = format_second_line(epoch, epoch + Duration::from_secs(1), second, Some(prev));
        assert!(line.contains("layout nodes_new 3 nodes_reused 60 style_writes 7 measures 4 lines_shaped 3 views_built 2 views_reused 58 layer_comp 30 layer_repaint 1 tiles_dirty 2 layer_demoted 0"), "{line}");
        assert!(line.contains("gpu atlas_pages 3 atlas_tiles 412 globals_cap 16"), "{line}");
        assert!(line.contains("wp_present ok 58 discarded 2 zero_copy 40 refresh_ms 6.94 latency_ms p50 6.00 p95 8.20 max 8.20"), "{line}");
    }
}
