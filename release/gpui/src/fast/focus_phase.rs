// Modified by Longbridge for gpui-fast.
//! Notifications sent while a window runs its focus listeners.
//!
//! Upstream ignores a notification for scheduling while a window draws:
//! the view goes on the window's dirty list for the next frame, but the
//! window is not marked dirty and observers are not told. During prepaint
//! and paint that keeps a view that notifies as it paints from drawing
//! frame after frame. The focus listeners run later, once the frame is
//! drawn and swapped in, as `DrawPhase::Focus`: what a view changes
//! and notifies there (a menu closing on blur, a field showing it has the
//! focus) is not in the frame just drawn, and with no frame asked for it
//! stayed off the screen until something else drew the window. A focus
//! listener runs only when the focus moved between two frames, so a
//! notification from one costs one frame, not one per frame.

use crate::{App, Window, window::DrawPhase};

/// Whether a view notified during `phase` marks its window dirty and tells
/// its observers, as a notification outside drawing does.
pub(crate) fn schedules_frame(phase: DrawPhase) -> bool {
    matches!(phase, DrawPhase::None | DrawPhase::Focus)
}

/// Records the entities the frame just drawn read as the ones its window
/// tracks, before the focus listeners run. A view drawn for the first time
/// in this frame and notified by a focus listener (a field created and
/// focused at once) then reaches the window, which otherwise starts
/// tracking it only after the listeners ran and drops the notification.
/// What the listeners read is not tracked: it was not drawn, and the next
/// frame begins by clearing what was read.
pub(crate) fn record_drawn_entities(window: &mut Window, cx: &mut App) {
    window.record_entities_accessed(cx);
}
