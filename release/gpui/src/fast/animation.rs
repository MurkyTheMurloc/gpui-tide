// Modified by Longbridge for gpui-fast.
//! Animation progress helpers.

use std::time::Duration;

/// Advances `animation_ix`/`start` when a oneshot step completes, returning
/// `(delta, done)` while guarding `duration.is_zero()` against `NaN`.
pub(crate) fn step(
    animations: &[crate::Animation],
    elapsed: Duration,
    animation_ix: &mut usize,
    start: &mut std::time::Instant,
    now: std::time::Instant,
) -> (f32, bool) {
    let ix = *animation_ix;
    let (delta, done, advance) = step_progress(
        elapsed,
        animations[ix].duration,
        animations[ix].oneshot,
        ix >= animations.len() - 1,
    );
    if advance {
        *start = now;
        *animation_ix += 1;
    }
    (delta, done)
}

/// Compute the normalized animation progress `delta` in `[0.0, 1.0]`, whether
/// the animation sequence has finished, and whether to advance to the next
/// animation in the chain.
///
/// Guards `duration.is_zero()` so `elapsed / duration` never produces `NaN`
/// (`0.0 / 0.0`) or `inf % 1.0` (`NaN`) for zero-duration animations.
pub(crate) fn step_progress(
    elapsed: Duration,
    duration: Duration,
    oneshot: bool,
    is_last: bool,
) -> (f32, bool, bool) {
    if duration.is_zero() {
        return if oneshot {
            (1.0, is_last, !is_last)
        } else {
            (0.0, false, false)
        };
    }

    let mut delta = elapsed.as_secs_f32() / duration.as_secs_f32();
    let mut done = false;
    let mut advance = false;
    if delta > 1.0 {
        if oneshot {
            if is_last {
                done = true;
            } else {
                advance = true;
            }
            delta = 1.0;
        } else {
            delta %= 1.0;
        }
    }
    (delta, done, advance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_duration_oneshot_finishes_without_nan() {
        let (delta, done, advance) = step_progress(Duration::ZERO, Duration::ZERO, true, true);
        assert!(delta.is_finite());
        assert_eq!(delta, 1.0);
        assert!(done);
        assert!(!advance);

        let (delta, done, advance) =
            step_progress(Duration::from_millis(50), Duration::ZERO, true, false);
        assert!(delta.is_finite());
        assert_eq!(delta, 1.0);
        assert!(!done);
        assert!(advance);
    }

    #[test]
    fn zero_duration_looping_stays_finite() {
        for elapsed in [Duration::ZERO, Duration::from_millis(16)] {
            let (delta, done, advance) = step_progress(elapsed, Duration::ZERO, false, true);
            assert!(delta.is_finite());
            assert_eq!(delta, 0.0);
            assert!(!done);
            assert!(!advance);
        }
    }

    #[test]
    fn positive_duration_matches_normal_progression() {
        let (delta, done, advance) =
            step_progress(Duration::from_millis(50), Duration::from_millis(100), true, true);
        assert!((delta - 0.5).abs() < 1e-6);
        assert!(!done);
        assert!(!advance);

        let (delta, done, advance) =
            step_progress(Duration::from_millis(150), Duration::from_millis(100), false, true);
        assert!((delta - 0.5).abs() < 1e-6);
        assert!(!done);
        assert!(!advance);
    }
}
