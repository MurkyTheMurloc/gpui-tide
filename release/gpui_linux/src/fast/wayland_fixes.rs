//! Wayland clipboard, keyboard, pointer-gesture, and key-repeat fixes for `gpui_linux`.
//!
//! Kept in `fast/` so upstream Wayland files only hold one-line hooks.

use std::os::fd::{AsRawFd, OwnedFd};

use calloop::{LoopHandle, RegistrationToken, timer::Timer, timer::TimeoutAction};
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1;
use xkbcommon::xkb;

/// Puts a Wayland clipboard / drag-and-drop transfer pipe into non-blocking mode so a
/// stalled receiver with a full kernel pipe buffer cannot deadlock the UI event loop.
pub(crate) fn set_nonblocking(fd: &OwnedFd) -> bool {
    let raw = fd.as_raw_fd();
    // SAFETY: `raw` is a live owned file descriptor; F_GETFL/F_SETFL have no pointer arguments.
    let flags = unsafe { libc::fcntl(raw, libc::F_GETFL) };
    if flags < 0 {
        return false;
    }
    if (flags & libc::O_NONBLOCK) != 0 {
        return true;
    }
    // SAFETY: `raw` is valid and `flags | O_NONBLOCK` only adds the non-blocking status flag.
    unsafe { libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK) >= 0 }
}

/// Updates XKB modifier state when a keymap is loaded, returning `(old_layout, modifiers, capslock)`.
pub(crate) fn apply_modifiers(
    keymap: &mut Option<xkb::State>,
    mods_depressed: u32,
    mods_latched: u32,
    mods_locked: u32,
    group: u32,
    modifiers_from_xkb: fn(&xkb::State) -> gpui::Modifiers,
    capslock_from_xkb: fn(&xkb::State) -> gpui::Capslock,
) -> Option<(u32, gpui::Modifiers, gpui::Capslock)> {
    let keymap_state = keymap.as_mut()?;
    let old_layout = keymap_state.serialize_layout(xkb::STATE_LAYOUT_EFFECTIVE);
    keymap_state.update_mask(mods_depressed, mods_latched, mods_locked, 0, 0, group);
    Some((
        old_layout,
        modifiers_from_xkb(keymap_state),
        capslock_from_xkb(keymap_state),
    ))
}

/// Returns a shared reference to the XKB keymap state when initialized, preventing panics if
/// `wl_keyboard.key` arrives before a valid `wl_keyboard.keymap`.
pub(crate) fn keymap_ref(keymap: &Option<xkb::State>) -> Option<&xkb::State> {
    keymap.as_ref()
}

/// Destroys a previous pinch gesture proxy before replacing or dropping it.
pub(crate) fn destroy_pinch_gesture(
    pinch_gesture: &mut Option<zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1>,
) {
    if let Some(pinch_gesture) = pinch_gesture.take() {
        pinch_gesture.destroy();
    }
}

/// Tracks the currently registered key-repeat `calloop` timer so it can be cancelled
/// immediately on the next key press, key release, or keyboard leave.
#[derive(Default)]
pub(crate) struct RepeatTimer {
    token: Option<RegistrationToken>,
}

/// Cancels any active key-repeat timer on `loop_handle`.
pub(crate) fn cancel_repeat_timer(loop_handle: &LoopHandle<'static, ()>, timer: &mut RepeatTimer) {
    if let Some(token) = timer.token.take() {
        loop_handle.remove(token);
    }
}

/// Cancels any active key-repeat timer on `loop_handle` and returns whether a new timer
/// should be scheduled (`rate > 0`).
pub(crate) fn prepare_repeat_timer(
    loop_handle: &LoopHandle<'static, ()>,
    slot: &mut RepeatTimer,
    rate: u32,
) -> bool {
    cancel_repeat_timer(loop_handle, slot);
    rate > 0
}

/// Stores the `RegistrationToken` of a newly registered key-repeat timer.
pub(crate) fn record_repeat_timer(slot: &mut RepeatTimer, token: RegistrationToken) {
    slot.token = Some(token);
}

#[cfg(test)]
pub(crate) fn replace_repeat_timer<F>(
    loop_handle: &LoopHandle<'static, ()>,
    slot: &mut RepeatTimer,
    rate: u32,
    timer: Timer,
    callback: F,
) where
    F: FnMut(std::time::Instant, &mut (), &mut ()) -> TimeoutAction + 'static,
{
    if !prepare_repeat_timer(loop_handle, slot, rate) {
        return;
    }
    if let Ok(token) = loop_handle.insert_source(timer, callback) {
        record_repeat_timer(slot, token);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::fs::File;
    use std::io::{ErrorKind, Read, Write};
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::rc::Rc;
    use std::time::Duration;

    use calloop::{EventLoop, Interest, Mode, PostAction, generic::Generic, timer::Timer, timer::TimeoutAction};

    use super::{
        RepeatTimer, apply_modifiers, cancel_repeat_timer, keymap_ref, replace_repeat_timer,
        set_nonblocking,
    };

    fn make_pipe() -> (OwnedFd, OwnedFd) {
        let mut fds = [0i32; 2];
        // SAFETY: `fds` is a valid 2-element i32 array for `pipe(2)`.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: `pipe(2)` returned two freshly created owned file descriptors.
        unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
    }

    #[test]
    fn nonblocking_pipe_does_not_deadlock_event_loop_when_reader_stalls() {
        let (read_fd, write_fd) = make_pipe();
        assert!(set_nonblocking(&write_fd));

        // Payload well above Linux's default 64 KiB pipe capacity.
        let payload: Vec<u8> = (0..(256 * 1024)).map(|i| (i % 251) as u8).collect();
        let expected = payload.clone();

        let mut event_loop: EventLoop<'static, ()> = EventLoop::try_new().unwrap();
        let handle = event_loop.handle();
        let done = Rc::new(Cell::new(false));
        let done_cb = done.clone();

        let mut written = 0usize;
        handle
            .insert_source(
                Generic::new(File::from(write_fd), Interest::WRITE, Mode::Level),
                move |_, file, _| {
                    // SAFETY: `file` is exclusively owned by this callback for writing.
                    let file = unsafe { file.get_mut() };
                    loop {
                        match file.write(&payload[written..]) {
                            Ok(n) if written + n == payload.len() => {
                                written += n;
                                done_cb.set(true);
                                break Ok(PostAction::Remove);
                            }
                            Ok(0) => break Ok(PostAction::Remove),
                            Ok(n) => written += n,
                            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                                break Ok(PostAction::Continue);
                            }
                            Err(_) => break Ok(PostAction::Remove),
                        }
                    }
                },
            )
            .unwrap();

        // Dispatch while reader is NOT draining: must return promptly instead of deadlocking.
        let start = std::time::Instant::now();
        event_loop.dispatch(Some(Duration::from_millis(20)), &mut ()).unwrap();
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "event loop blocked on stalled clipboard pipe"
        );
        assert!(!done.get(), "256 KiB should not finish without draining reader");

        // Now drain the reader in chunks while pumping the event loop.
        let mut reader = File::from(read_fd);
        let mut received = Vec::with_capacity(expected.len());
        let mut buf = [0u8; 16 * 1024];
        while !done.get() {
            let n = reader.read(&mut buf).unwrap();
            received.extend_from_slice(&buf[..n]);
            event_loop.dispatch(Some(Duration::from_millis(10)), &mut ()).unwrap();
        }
        // Drain any bytes still buffered in the pipe after writer closed.
        reader.read_to_end(&mut received).unwrap();
        assert_eq!(received, expected);
    }

    #[test]
    fn missing_keymap_returns_none_without_panicking() {
        let mut keymap = None;
        assert!(keymap_ref(&keymap).is_none());
        assert!(
            apply_modifiers(
                &mut keymap,
                0,
                0,
                0,
                0,
                |_| gpui::Modifiers::default(),
                |_| gpui::Capslock::default(),
            )
            .is_none()
        );
    }

    #[test]
    fn replace_repeat_timer_cancels_previous_and_skips_zero_rate() {
        let mut event_loop: EventLoop<'static, ()> = EventLoop::try_new().unwrap();
        let handle = event_loop.handle();
        let mut slot = RepeatTimer::default();

        let first_fired = Rc::new(Cell::new(0u32));
        let second_fired = Rc::new(Cell::new(0u32));

        let f1 = first_fired.clone();
        replace_repeat_timer(
            &handle,
            &mut slot,
            16,
            Timer::from_duration(Duration::from_millis(10)),
            move |_, _, _| {
                f1.set(f1.get() + 1);
                TimeoutAction::Drop
            },
        );
        assert!(slot.token.is_some());

        // Replacing immediately cancels the first timer before it can fire.
        let f2 = second_fired.clone();
        replace_repeat_timer(
            &handle,
            &mut slot,
            16,
            Timer::from_duration(Duration::from_millis(15)),
            move |_, _, _| {
                f2.set(f2.get() + 1);
                TimeoutAction::Drop
            },
        );

        event_loop.dispatch(Some(Duration::from_millis(40)), &mut ()).unwrap();
        assert_eq!(first_fired.get(), 0, "cancelled repeat timer must not fire");
        assert_eq!(second_fired.get(), 1, "replacement repeat timer must fire once");

        // Zero rate cancels any timer and registers nothing.
        let zero_fired = Rc::new(Cell::new(0u32));
        let fz = zero_fired.clone();
        replace_repeat_timer(
            &handle,
            &mut slot,
            0,
            Timer::from_duration(Duration::from_millis(5)),
            move |_, _, _| {
                fz.set(fz.get() + 1);
                TimeoutAction::Drop
            },
        );
        assert!(slot.token.is_none());
        event_loop.dispatch(Some(Duration::from_millis(20)), &mut ()).unwrap();
        assert_eq!(zero_fired.get(), 0, "rate == 0 must not schedule a timer");

        // Explicit cancel removes a pending timer.
        let third_fired = Rc::new(Cell::new(0u32));
        let f3 = third_fired.clone();
        replace_repeat_timer(
            &handle,
            &mut slot,
            16,
            Timer::from_duration(Duration::from_millis(10)),
            move |_, _, _| {
                f3.set(f3.get() + 1);
                TimeoutAction::Drop
            },
        );
        cancel_repeat_timer(&handle, &mut slot);
        assert!(slot.token.is_none());
        event_loop.dispatch(Some(Duration::from_millis(30)), &mut ()).unwrap();
        assert_eq!(third_fired.get(), 0, "explicitly cancelled timer must not fire");
    }
}
