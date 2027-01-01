// Modified by Longbridge for gpui-fast.
//! Wayland `wp_presentation` / `wp_presentation_feedback` binding for `GPUI_FRAME_STATS`.
//!
//! When `GPUI_FRAME_STATS` is unset, `request_feedback` is a single `LazyLock` check
//! and sends zero protocol requests. When enabled and the compositor advertises
//! `wp_presentation`, each committed frame requests a `wp_presentation_feedback`
//! object and reports compositor scanout latency, refresh interval, and zero-copy
//! flags to `gpui::frame_stats`.

use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};
use std::time::Instant;

use wayland_backend::protocol::WEnum;
use wayland_client::globals::GlobalList;
use wayland_client::protocol::wl_surface;
use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols::wp::presentation_time::client::{
    wp_presentation,
    wp_presentation_feedback::{self, Kind},
};

use crate::linux::WaylandClientStatePtr;

const CLOCK_UNSET: u32 = u32::MAX;

#[derive(Clone)]
pub(crate) struct PresentationState {
    protocol: Option<wp_presentation::WpPresentation>,
    clock_id: Arc<AtomicU32>,
}

pub(crate) struct FeedbackData {
    committed_at: Instant,
    committed_clock_ns: Option<(u32, u64)>,
    clock_id: Arc<AtomicU32>,
}

pub(crate) fn bind(
    globals: &GlobalList,
    qh: &QueueHandle<WaylandClientStatePtr>,
) -> PresentationState {
    let clock_id = Arc::new(AtomicU32::new(CLOCK_UNSET));
    let protocol = globals.bind(qh, 1..=2, clock_id.clone()).ok();
    PresentationState { protocol, clock_id }
}

pub(crate) fn request_feedback(
    state: &PresentationState,
    qh: &QueueHandle<WaylandClientStatePtr>,
    surface: &wl_surface::WlSurface,
) {
    if !gpui::frame_stats::enabled() {
        return;
    }
    let Some(protocol) = &state.protocol else {
        return;
    };
    let cid = state.clock_id.load(Ordering::Relaxed);
    let committed_clock_ns = (cid != CLOCK_UNSET)
        .then(|| read_clock_ns(cid).map(|ns| (cid, ns)))
        .flatten();
    let _feedback = protocol.feedback(
        surface,
        qh,
        FeedbackData {
            committed_at: Instant::now(),
            committed_clock_ns,
            clock_id: state.clock_id.clone(),
        },
    );
}

fn read_clock_ns(clock_id: u32) -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid mutable `libc::timespec` pointer and `clock_gettime` only writes to it.
    let rc = unsafe { libc::clock_gettime(clock_id as libc::clockid_t, &mut ts) };
    if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return None;
    }
    (ts.tv_sec as u64)
        .checked_mul(1_000_000_000)?
        .checked_add(ts.tv_nsec as u64)
}

pub(crate) fn compute_latency_us(
    committed_clock_ns: Option<(u32, u64)>,
    current_clock_id: Option<u32>,
    tv_sec_hi: u32,
    tv_sec_lo: u32,
    tv_nsec: u32,
    fallback_elapsed_us: u64,
) -> u64 {
    if let (Some((cid, start_ns)), Some(cur_cid)) = (committed_clock_ns, current_clock_id)
        && cid == cur_cid
    {
        let secs = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
        if let Some(presented_ns) = secs
            .checked_mul(1_000_000_000)
            .and_then(|s| s.checked_add(u64::from(tv_nsec)))
        {
            return presented_ns.saturating_sub(start_ns) / 1_000;
        }
    }
    fallback_elapsed_us
}

impl Dispatch<wp_presentation::WpPresentation, Arc<AtomicU32>> for WaylandClientStatePtr {
    fn event(
        _: &mut Self,
        _: &wp_presentation::WpPresentation,
        event: wp_presentation::Event,
        clock_id: &Arc<AtomicU32>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            clock_id.store(clk_id, Ordering::Relaxed);
        }
    }
}

impl Dispatch<wp_presentation_feedback::WpPresentationFeedback, FeedbackData>
    for WaylandClientStatePtr
{
    fn event(
        _: &mut Self,
        _: &wp_presentation_feedback::WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        data: &FeedbackData,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                refresh,
                flags,
                ..
            } => {
                let raw_cid = data.clock_id.load(Ordering::Relaxed);
                let current_cid = (raw_cid != CLOCK_UNSET).then_some(raw_cid);
                let latency_us = compute_latency_us(
                    data.committed_clock_ns,
                    current_cid,
                    tv_sec_hi,
                    tv_sec_lo,
                    tv_nsec,
                    data.committed_at.elapsed().as_micros() as u64,
                );
                let zero_copy = match flags {
                    WEnum::Value(kind) => kind.contains(Kind::ZeroCopy),
                    WEnum::Unknown(raw) => (raw & u32::from(Kind::ZeroCopy)) != 0,
                };
                gpui::frame_stats::record_presentation(latency_us, refresh, zero_copy);
            }
            wp_presentation_feedback::Event::Discarded => {
                gpui::frame_stats::record_presentation_discarded();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_latency_uses_matching_compositor_clock_and_falls_back_cleanly() {
        let start_ns = 100u64 * 1_000_000_000 + 250_000_000;
        let latency = compute_latency_us(Some((1, start_ns)), Some(1), 0, 100, 256_500_000, 99_999);
        assert_eq!(latency, 6_500);

        // High 32-bit seconds preserved and underflow saturates to 0.
        let high_start = (1u64 << 32) * 1_000_000_000 + 5_000_000;
        let latency_high = compute_latency_us(Some((1, high_start)), Some(1), 1, 0, 8_200_000, 0);
        assert_eq!(latency_high, 3_200);
        let underflow = compute_latency_us(Some((1, start_ns)), Some(1), 0, 100, 200_000_000, 42);
        assert_eq!(underflow, 0);

        // Mismatched or absent clock falls back to Instant::elapsed().
        let fallback = compute_latency_us(None, Some(1), 0, 100, 256_500_000, 7_123);
        assert_eq!(fallback, 7_123);
        let mismatch = compute_latency_us(Some((1, start_ns)), Some(4), 0, 100, 256_500_000, 7_456);
        assert_eq!(mismatch, 7_456);
    }
}
