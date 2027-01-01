// Modified by Longbridge for gpui-fast.
//! Logging abstraction layer.
//!
//! Provides macros that dispatch to either the [`log`](https://docs.rs/log)
//! or [`tracing`](https://docs.rs/tracing) crate depending on which feature
//! is enabled. If both features are enabled simultaneously (for example via
//! Cargo feature unification), `tracing` takes precedence so messages are
//! never emitted twice.
//!
//! | Feature    | Backend         | Default |
//! |------------|-----------------|---------|
//! | `log`      | `log` crate     | yes     |
//! | `tracing`  | `tracing` crate | no      |
//!
//! # Available macros
//!
//! - `trace_log!` — finest-grained diagnostic output.
//! - `debug_log!` — information useful for debugging.
//! - `info_log!` — general informational messages.
//! - `warn_log!` — potentially harmful situations.
//! - `error_log!` — error events that might still allow the app to continue.
//!
//! All macros accept `format!`-style arguments:
//!
//! ```ignore
//! use gpui_navigator::{trace_log, debug_log, info_log, warn_log, error_log};
//!
//! trace_log!("Entering resolve for path '{}'", path);
//! debug_log!("Navigating to route: {}", path);
//! info_log!("Navigation complete");
//! warn_log!("Guard returned unexpected value");
//! error_log!("Failed to resolve route: {}", err);
//! ```

/// Emit a **trace**-level log message.
///
/// Dispatches to `tracing::trace!` if the `tracing` feature is enabled,
/// otherwise to `log::trace!` when `log` is enabled.
#[macro_export]
macro_rules! trace_log {
    ($($arg:tt)*) => {
        #[cfg(feature = "tracing")]
        ::tracing::trace!($($arg)*);
        #[cfg(all(feature = "log", not(feature = "tracing")))]
        ::log::trace!($($arg)*);
    };
}

/// Emit a **debug**-level log message.
///
/// Dispatches to `tracing::debug!` if the `tracing` feature is enabled,
/// otherwise to `log::debug!` when `log` is enabled.
#[macro_export]
macro_rules! debug_log {
    ($($arg:tt)*) => {
        #[cfg(feature = "tracing")]
        ::tracing::debug!($($arg)*);
        #[cfg(all(feature = "log", not(feature = "tracing")))]
        ::log::debug!($($arg)*);
    };
}

/// Emit an **info**-level log message.
///
/// Dispatches to `tracing::info!` if the `tracing` feature is enabled,
/// otherwise to `log::info!` when `log` is enabled.
#[macro_export]
macro_rules! info_log {
    ($($arg:tt)*) => {
        #[cfg(feature = "tracing")]
        ::tracing::info!($($arg)*);
        #[cfg(all(feature = "log", not(feature = "tracing")))]
        ::log::info!($($arg)*);
    };
}

/// Emit a **warn**-level log message.
///
/// Dispatches to `tracing::warn!` if the `tracing` feature is enabled,
/// otherwise to `log::warn!` when `log` is enabled.
#[macro_export]
macro_rules! warn_log {
    ($($arg:tt)*) => {
        #[cfg(feature = "tracing")]
        ::tracing::warn!($($arg)*);
        #[cfg(all(feature = "log", not(feature = "tracing")))]
        ::log::warn!($($arg)*);
    };
}

/// Emit an **error**-level log message.
///
/// Dispatches to `tracing::error!` if the `tracing` feature is enabled,
/// otherwise to `log::error!` when `log` is enabled.
#[macro_export]
macro_rules! error_log {
    ($($arg:tt)*) => {
        #[cfg(feature = "tracing")]
        ::tracing::error!($($arg)*);
        #[cfg(all(feature = "log", not(feature = "tracing")))]
        ::log::error!($($arg)*);
    };
}
