// Modified by Longbridge for gpui-fast.
//! Nested route resolution
//!
//! This module provides functionality for resolving child routes in nested routing scenarios.
//! The cache functionality has been moved to the `cache` module (available with `cache` feature).
//!
//! # Path Normalization (T053)
//!
//! All path operations in this module use consistent normalization to handle various path formats:
//!
//! ## Normalization Rules
//!
//! 1. **Empty paths** are normalized to `"/"` (root)
//! 2. **Leading slashes** are ensured (e.g., `"dashboard"` → `"/dashboard"`)
//! 3. **Trailing slashes** are removed (except for root: `"/"`)
//! 4. **Multiple slashes** are collapsed to single slash (e.g., `"//dashboard"` → `"/dashboard"`)
//! 5. **Root variations** (`"/"`, `"//"`, `""`) all normalize to `"/"`
//!
//! ## Examples
//!
//! ```ignore
//! // All these paths resolve to the same route:
//! navigate("/dashboard");
//! navigate("dashboard");
//! navigate("/dashboard/");
//! navigate("//dashboard");
//!
//! // Root path variations:
//! navigate("/");     // Root
//! navigate("");      // Also root
//! navigate("//");    // Also root
//! ```
//!
//! ## Implementation
//!
//! Path normalization is performed by the [`normalize_path()`] function, which returns
//! `Cow<str>` to avoid allocations when paths are already normalized. This is critical
//! for performance in hot paths like route resolution.

use crate::route::Route;
use crate::{trace_log, warn_log, RouteParams};
use std::borrow::Cow;
use std::sync::Arc;

/// Strip leading and trailing slashes from a route path segment.
///
/// This pattern appears throughout the codebase. Centralizing it ensures
/// consistency and makes call sites more readable.
#[inline]
pub(crate) fn trim_slashes(path: &str) -> &str {
    path.trim_start_matches('/').trim_end_matches('/')
}

/// Maximum recursion depth for nested routes (T031 - User Story 3)
///
/// Prevents infinite loops and stack overflow in deeply nested route hierarchies.
/// Configured for 10 levels to support complex applications while maintaining safety.
const MAX_RECURSION_DEPTH: usize = 10;

/// Resolved child route information
///
/// Contains the matched child route and merged parameters from parent and child.
pub type ResolvedChildRoute = (Arc<Route>, RouteParams);

/// Normalize a path for consistent comparison
///
/// Ensures paths have a leading slash and no trailing slash (unless root).
/// Returns `Cow<str>` to avoid allocation when path is already normalized.
///
/// # Examples
///
/// ```
/// use gpui_navigator::normalize_path;
///
/// assert_eq!(normalize_path("/dashboard"), "/dashboard");
/// assert_eq!(normalize_path("dashboard"), "/dashboard");
/// assert_eq!(normalize_path("/dashboard/"), "/dashboard");
/// assert_eq!(normalize_path("/"), "/");
/// assert_eq!(normalize_path(""), "/");
/// ```
#[must_use]
pub fn normalize_path(path: &'_ str) -> Cow<'_, str> {
    // Handle empty path -> "/"
    if path.is_empty() {
        return Cow::Borrowed("/");
    }

    // Handle already-normalized root
    if path == "/" {
        return Cow::Borrowed(path);
    }

    // Already normalized: leading slash, no trailing slash, no consecutive slashes
    if path.starts_with('/') && !path.ends_with('/') && !path.contains("//") {
        return Cow::Borrowed(path);
    }

    // Collapse duplicate slashes and ensure a single leading slash without trailing slash
    let mut normalized = String::with_capacity(path.len() + 1);
    for segment in path.split('/').filter(|s| !s.is_empty()) {
        normalized.push('/');
        normalized.push_str(segment);
    }

    if normalized.is_empty() {
        Cow::Borrowed("/")
    } else {
        Cow::Owned(normalized)
    }
}

/// Extract parameter name from a route path segment
///
/// Strips leading ':' and any type constraints like `:id<i32>` -> `id`.
/// Returns `Cow<str>` to avoid allocation when no constraint exists.
///
/// # Examples
///
/// ```
/// use gpui_navigator::extract_param_name;
///
/// assert_eq!(extract_param_name(":id"), "id");
/// assert_eq!(extract_param_name(":id<i32>"), "id");
/// assert_eq!(extract_param_name(":user_id<uuid>"), "user_id");
/// ```
#[must_use]
pub fn extract_param_name(segment: &'_ str) -> Cow<'_, str> {
    let without_colon = segment.trim_start_matches(':');

    // Check for constraint delimiter '<'
    without_colon.find(['<', '{']).map_or_else(
        || Cow::Borrowed(without_colon),
        |pos| Cow::Owned(without_colon[..pos].to_string()),
    )
}

/// Resolve a child route with recursion depth tracking (T031)
///
/// Public wrapper that starts recursion depth tracking at 0.
/// Delegates segment, parameter, constraint, query-string, and multi-segment
/// matching to [`crate::matcher`] so behavior matches the main match-stack
/// resolver.
#[must_use]
pub fn resolve_child_route(
    parent_route: &Arc<Route>,
    current_path: &str,
    parent_params: &RouteParams,
    outlet_name: Option<&str>,
) -> Option<ResolvedChildRoute> {
    let normalized_current = if current_path.is_empty() {
        "/"
    } else {
        current_path
    };

    let all_segments = crate::matcher::segments(normalized_current)?;
    let parent_trimmed = trim_slashes(&parent_route.config.path);

    let remaining = if parent_trimmed.is_empty() || parent_trimmed.starts_with(':') {
        all_segments.as_slice()
    } else {
        let (consumed, _) = crate::matcher::match_prefix_captures(parent_trimmed, &all_segments)?;
        &all_segments[consumed..]
    };

    resolve_child_segments(parent_route, remaining, parent_params, outlet_name, 0)
}

/// Internal segment-based recursive child resolver with recursion depth tracking (T031).
fn resolve_child_segments(
    parent_route: &Arc<Route>,
    remaining: &[&str],
    parent_params: &RouteParams,
    outlet_name: Option<&str>,
    depth: usize,
) -> Option<ResolvedChildRoute> {
    if depth >= MAX_RECURSION_DEPTH {
        warn_log!(
            "Maximum recursion depth ({}) exceeded while resolving segments {:?} from parent '{}'",
            MAX_RECURSION_DEPTH,
            remaining,
            parent_route.config.path
        );
        return None;
    }

    let children = if let Some(name) = outlet_name {
        if let Some(named_children) = parent_route.get_named_children(name) {
            trace_log!(
                "Using named outlet '{}' with {} children",
                name,
                named_children.len()
            );
            named_children
        } else {
            let available_outlets: Vec<&str> = parent_route.named_outlet_names();
            if available_outlets.is_empty() {
                warn_log!(
                    "Named outlet '{}' not found in route '{}'. No named outlets are defined for this route.",
                    name,
                    parent_route.config.path
                );
            } else {
                warn_log!(
                    "Named outlet '{}' not found in route '{}'. Available named outlets: {:?}",
                    name,
                    parent_route.config.path,
                    available_outlets
                );
            }
            return None;
        }
    } else {
        parent_route.get_children()
    };

    if children.is_empty() {
        trace_log!("No children found for outlet {:?}", outlet_name);
        return None;
    }

    if remaining.is_empty() {
        return find_index_route(children, parent_params.clone());
    }

    for child in children {
        let child_path = trim_slashes(&child.config.path);

        if child_path.is_empty() {
            if let Some(found) =
                resolve_child_segments(child, remaining, parent_params, outlet_name, depth + 1)
            {
                return Some(found);
            }
            continue;
        }

        let Some((consumed, captured)) =
            crate::matcher::match_prefix_captures(child_path, remaining)
        else {
            continue;
        };

        let mut combined_params = parent_params.clone();
        for (name, value) in captured {
            #[cfg(debug_assertions)]
            if parent_params.contains(name) {
                warn_log!(
                    "Parameter collision: child route '{}' shadows parent parameter '{}' (parent value: '{}', child value: '{}')",
                    child.config.path,
                    name,
                    parent_params.get(name).map_or("<none>", String::as_str),
                    value
                );
            }
            combined_params.insert(name, value);
        }

        let after = &remaining[consumed..];
        if after.is_empty() {
            return Some((Arc::clone(child), combined_params));
        }

        if let Some(found) =
            resolve_child_segments(child, after, &combined_params, outlet_name, depth + 1)
        {
            return Some(found);
        }
    }

    None
}

/// Find an index route (default child route when no specific child is selected)
///
/// T037: Prioritize index routes (empty path "") when no exact child match.
/// An index route serves as the default content when navigating to a parent path.
///
/// # Priority Order
///
/// 1. Empty path ("") - highest priority, explicit index route
/// 2. Path "index" - alternative naming convention
///
/// # Examples
///
/// ```ignore
/// // Define index route
/// Route::new("/dashboard", |_, _, _| {
///     div().child(render_router_outlet(...))
/// })
/// .children(vec![
///     Route::new("", |_, _, _| div().child("Overview")).into(),  // Index route
///     Route::new("settings", |_, _, _| div().child("Settings")).into(),
/// ]);
///
/// // Navigate to "/dashboard" → renders Overview (index route)
/// // Navigate to "/dashboard/settings" → renders Settings
/// ```
fn find_index_route(children: &[Arc<Route>], params: RouteParams) -> Option<ResolvedChildRoute> {
    trace_log!("find_index_route: searching {} children", children.len());

    // T037: Prioritize index routes
    // Single pass: check both empty path (priority 1) and "index" (priority 2)
    let mut index_fallback: Option<&Arc<Route>> = None;

    for child in children {
        let child_path = child.config.path.trim_matches('/');

        if child_path.is_empty() {
            trace_log!(
                "find_index_route: found index route with empty path '{}'",
                child.config.path
            );
            return Some((Arc::clone(child), params));
        }

        if child_path == "index" && index_fallback.is_none() {
            index_fallback = Some(child);
        }
    }

    if let Some(child) = index_fallback {
        trace_log!(
            "find_index_route: found index route with path 'index' (original: '{}')",
            child.config.path
        );
        return Some((Arc::clone(child), params));
    }

    trace_log!(
        "find_index_route: no index route found among {} children",
        children.len()
    );
    None
}

/// Build the full path for a child route
///
/// Combines parent and child paths into a complete route path.
///
/// Returns `Cow<str>` to avoid unnecessary allocations when possible.
/// Uses borrowed string when no modification is needed.
///
/// # Example
///
/// ```
/// use gpui_navigator::build_child_path;
///
/// let full_path = build_child_path("/dashboard", "settings");
/// assert_eq!(full_path, "/dashboard/settings");
/// ```
#[must_use]
pub fn build_child_path<'a>(parent_path: &'a str, child_path: &'a str) -> Cow<'a, str> {
    // CRITICAL: Don't normalize empty child paths - they represent index routes
    // Normalizing "" to "/" would make the child have the same path as parent, causing infinite recursion

    // For empty child path (index route), return the parent path as-is
    if child_path.is_empty() {
        return normalize_path(parent_path);
    }

    // For non-empty paths, normalize them
    let parent_normalized = normalize_path(parent_path);
    let child_normalized = normalize_path(child_path);

    let parent = parent_normalized.trim_matches('/');
    let child = child_normalized.trim_matches('/');

    if parent.is_empty() {
        // T052: Root path handling - when parent is root ("/"), child becomes the full path
        child_normalized
    } else {
        // Combine parent and child
        Cow::Owned(format!("/{parent}/{child}"))
    }
}
