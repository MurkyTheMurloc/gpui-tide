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

use crate::window::DrawPhase;

/// Whether a view notified during `phase` marks its window dirty and tells
/// its observers, as a notification outside drawing does.
pub(crate) fn schedules_frame(phase: DrawPhase) -> bool {
    matches!(phase, DrawPhase::None | DrawPhase::Focus)
}
