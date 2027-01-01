// Modified by Longbridge for gpui-fast.
//! Route resolution via Match Stack
//!
//! # Architecture
//!
//! Instead of each `RouterOutlet` independently searching the route tree at render time,
//! we resolve the **entire chain of matched routes once** when navigation occurs.
//!
//! The result is a `MatchStack` — an ordered list of `MatchEntry` items, one per nesting level.
//! Each `RouterOutlet` simply reads its entry by depth index.
//!
//! # Example
//!
//! Given routes:
//! ```text
//! /              (root layout)
//!   dashboard    (has children)
//!     ""         (index → overview)
//!     settings   (has children)
//!       profile  (leaf)
//!     :id        (param leaf)
//! ```
//!
//! For path `/dashboard/settings/profile`, the match stack is:
//! ```text
//! [0] Route("/")          params={}                 ← router_view renders this
//! [1] Route("dashboard")  params={}                 ← outlet depth 1
//! [2] Route("settings")   params={}                 ← outlet depth 2
//! [3] Route("profile")    params={}                 ← outlet depth 3
//! ```
//!
//! For path `/dashboard/42`:
//! ```text
//! [0] Route("/")          params={}                 ← router_view renders this
//! [1] Route("dashboard")  params={}                 ← outlet depth 1
//! [2] Route(":id")        params={id: "42"}         ← outlet depth 2
//! ```
//!
//! # Depth Tracking
//!
//! Outlets discover their depth via a thread-local counter:
//! - `router_view()` resets depth to 0, renders `match_stack[0]`
//! - Each outlet sets depth = `parent_depth` + 1 and renders `match_stack[depth]`
//! - Works for both functional (`render_router_outlet`) and entity (`RouterOutlet`) APIs

use crate::matcher;
use crate::nested::trim_slashes;
use crate::route::Route;
use crate::{debug_log, trace_log, warn_log, RouteParams};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

// ============================================================================
// Depth Tracking (thread-local, PARENT_DEPTH approach)
// ============================================================================
//
// # Why not NESTING counter?
//
// GPUI renders Entity<T> **after** the parent builder returns — NOT inline.
// `Route::component()` returns `Entity<T>.into_any_element()` as a blueprint;
// GPUI calls `T::render()` later during layout/paint.
//
// This means any save/restore pattern (enter/exit with NESTING counter)
// breaks: by the time child `RouterOutlet::render()` runs, the parent
// already called `exit_outlet()` and the counter is reset.
//
// # Solution: PARENT_DEPTH
//
// A single thread-local `Option<usize>`:
// - `None` → next outlet is ROOT → depth = 0
// - `Some(d)` → next outlet is CHILD of depth `d` → depth = d + 1
//
// Each outlet:
// 1. Reads PARENT_DEPTH to determine its own depth
// 2. Sets PARENT_DEPTH = Some(my_depth) before `route.build()`
// 3. Does NOT restore PARENT_DEPTH after build
//
// This works because GPUI renders depth-first: when child `T::render()` runs,
// PARENT_DEPTH still holds the value set by its parent outlet.
//
// # Render flow
//
// ```text
// NestedDemoApp::render()                   PARENT_DEPTH=None
//   └─ .child(self.outlet.clone())
//      // GPUI calls RouterOutlet::render()
//      RouterOutlet::render()
//        PARENT_DEPTH=None → ROOT → my_depth=0
//        set PARENT_DEPTH=Some(0)
//        route.build() → Entity<DashboardLayout>.into_any_element()
//        (no restore!)
//
//      // GPUI processes element tree, calls DashboardLayout::render()
//      DashboardLayout::render()            PARENT_DEPTH=Some(0)
//        .child(outlet.clone())
//        // GPUI calls child RouterOutlet::render()
//        RouterOutlet::render()
//          PARENT_DEPTH=Some(0) → CHILD → my_depth=1
//          set PARENT_DEPTH=Some(1)
//          route.build() → AnalyticsPage
//          stack.at_depth(1) → Route("analytics")
// ```

thread_local! {
    /// Depth of the parent outlet that last called `route.build()`, scoped by
    /// `Option<gpui::WindowId>` so interleaved renders across multiple windows
    /// never overwrite each other's outlet depth.
    ///
    /// `None` key is used by legacy windowless helpers (`enter_outlet`, etc.).
    static PARENT_DEPTH: RefCell<HashMap<Option<gpui::WindowId>, Option<usize>>> =
        RefCell::new(HashMap::new());
}

fn enter_outlet_keyed(key: Option<gpui::WindowId>) -> usize {
    PARENT_DEPTH.with(|map| {
        let mut map = map.borrow_mut();
        let parent = map.get(&key).copied().flatten();
        let my_depth = parent.map_or(0, |d| d + 1);
        map.insert(key, Some(my_depth));
        my_depth
    })
}

fn set_parent_depth_keyed(key: Option<gpui::WindowId>, depth: usize) {
    PARENT_DEPTH.with(|map| {
        map.borrow_mut().insert(key, Some(depth));
    });
}

fn reset_outlet_depth_keyed(key: Option<gpui::WindowId>) {
    PARENT_DEPTH.with(|map| {
        map.borrow_mut().insert(key, None);
    });
}

fn current_outlet_depth_keyed(key: Option<gpui::WindowId>) -> usize {
    PARENT_DEPTH.with(|map| {
        map.borrow()
            .get(&key)
            .copied()
            .flatten()
            .map_or(0, |d| d + 1)
    })
}

fn current_parent_depth_keyed(key: Option<gpui::WindowId>) -> Option<usize> {
    PARENT_DEPTH.with(|map| map.borrow().get(&key).copied().flatten())
}

/// Discover the depth for a NEW outlet rendering for the first time.
///
/// Returns `my_depth` — the match stack index this outlet should render.
///
/// - If `PARENT_DEPTH` is `None`: this is ROOT → depth = 0
/// - If `PARENT_DEPTH` is `Some(d)`: this is CHILD → depth = d + 1
///
/// Also sets `PARENT_DEPTH = Some(my_depth)` so that child outlets
/// created inside this outlet's builder get the correct depth.
///
/// This should only be called ONCE per outlet (on first render).
/// After that, use `set_parent_depth()` with the saved depth.
pub fn enter_outlet() -> usize {
    enter_outlet_keyed(None)
}

/// Window-scoped variant of [`enter_outlet`] that isolates depth tracking per window.
pub fn enter_outlet_in(window_id: gpui::WindowId) -> usize {
    enter_outlet_keyed(Some(window_id))
}

/// Set `PARENT_DEPTH` to `depth` so child outlets see the correct parent.
///
/// Called by outlets that already know their depth (from a previous render).
/// This ensures that child outlets created via `enter_outlet()` or
/// rendered as deferred Entity components get `depth + 1`.
pub fn set_parent_depth(depth: usize) {
    set_parent_depth_keyed(None, depth);
}

/// Window-scoped variant of [`set_parent_depth`].
pub fn set_parent_depth_in(window_id: gpui::WindowId, depth: usize) {
    set_parent_depth_keyed(Some(window_id), depth);
}

/// Reset outlet tracking state to "no parent".
///
/// Called by `router_view()` at the start of a render cycle,
/// or between render passes to ensure clean state.
pub fn reset_outlet_depth() {
    reset_outlet_depth_keyed(None);
}

/// Window-scoped variant of [`reset_outlet_depth`].
pub fn reset_outlet_depth_in(window_id: gpui::WindowId) {
    reset_outlet_depth_keyed(Some(window_id));
}

/// Remove stored outlet depth state for a closed window.
pub(crate) fn clear_window_outlet_depth(window_id: gpui::WindowId) {
    PARENT_DEPTH.with(|map| {
        map.borrow_mut().remove(&Some(window_id));
    });
}

/// Get current outlet depth without modifying state. Used by named outlets.
#[must_use]
pub fn current_outlet_depth() -> usize {
    current_outlet_depth_keyed(None)
}

/// Window-scoped variant of [`current_outlet_depth`].
#[must_use]
pub fn current_outlet_depth_in(window_id: gpui::WindowId) -> usize {
    current_outlet_depth_keyed(Some(window_id))
}

/// Get the raw parent depth value (for debugging/testing).
pub fn current_parent_depth() -> Option<usize> {
    current_parent_depth_keyed(None)
}

/// Window-scoped variant of [`current_parent_depth`].
#[must_use]
pub fn current_parent_depth_in(window_id: gpui::WindowId) -> Option<usize> {
    current_parent_depth_keyed(Some(window_id))
}

// ============================================================================
// Match Stack
// ============================================================================

/// A single entry in the route match stack.
///
/// Represents one level of the route hierarchy that matched the current path.
#[derive(Debug, Clone)]
pub struct MatchEntry {
    /// The matched route at this level
    pub route: Arc<Route>,
    /// Accumulated params (includes all params from parent levels + this level)
    pub params: RouteParams,
    /// Depth in the hierarchy (0 = root/top-level route)
    pub depth: usize,
    /// Cumulative number of path segments consumed from the root through this entry.
    ///
    /// Cached during resolution so named outlets can slice remaining segments in O(1)
    /// without re-matching ancestor patterns.
    pub consumed_segments: usize,
}

/// The full resolved route chain for the current path.
///
/// Built once per navigation, consumed by outlets during rendering.
/// Backed by an `Arc<[MatchEntry]>` so cloning (for example into `previous_stack`
/// or rollback snapshots) is an O(1) reference-count increment.
#[derive(Debug, Clone)]
pub struct MatchStack {
    entries: Arc<[MatchEntry]>,
}

impl Default for MatchStack {
    fn default() -> Self {
        Self::new()
    }
}

impl MatchStack {
    /// Create an empty match stack.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Arc::from([]),
        }
    }

    fn from_entries(entries: Vec<MatchEntry>) -> Self {
        Self {
            entries: Arc::from(entries),
        }
    }

    /// Return the entry at `depth`, or `None` if out of range.
    #[must_use]
    pub fn at_depth(&self, depth: usize) -> Option<&MatchEntry> {
        self.entries.get(depth)
    }

    /// Return the root (depth 0) entry, or `None` if the stack is empty.
    #[must_use]
    pub fn root(&self) -> Option<&MatchEntry> {
        self.entries.first()
    }

    /// Return the leaf (deepest) entry, or `None` if the stack is empty.
    #[must_use]
    pub fn leaf(&self) -> Option<&MatchEntry> {
        self.entries.last()
    }

    /// Return the total number of matched levels in the stack.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no routes matched the path.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return the maximum depth (0-indexed), or `None` if the stack is empty.
    #[must_use]
    pub fn max_depth(&self) -> Option<usize> {
        self.entries.len().checked_sub(1)
    }

    /// Return all entries as a slice (ordered root → leaf).
    #[must_use]
    pub fn entries(&self) -> &[MatchEntry] {
        &self.entries
    }

    /// Return the accumulated params at the deepest matched level.
    #[must_use]
    pub fn params(&self) -> RouteParams {
        self.leaf().map(|e| e.params.clone()).unwrap_or_default()
    }

    /// Return `true` if the stack contains an entry at the given `depth`.
    #[must_use]
    pub fn has_depth(&self, depth: usize) -> bool {
        depth < self.entries.len()
    }

    /// Return a multi-line human-readable representation (debug builds only).
    #[cfg(debug_assertions)]
    #[must_use]
    pub fn debug_string(&self) -> String {
        if self.entries.is_empty() {
            return "MatchStack: (empty)".to_string();
        }

        let mut lines = vec!["MatchStack:".to_string()];
        for entry in self.entries.iter() {
            let indent = "  ".repeat(entry.depth);
            let params_str = if entry.params.is_empty() {
                String::new()
            } else {
                format!(
                    " params={{{}}}",
                    entry
                        .params
                        .iter()
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            lines.push(format!(
                "{}[{}] Route(\"{}\"){}",
                indent, entry.depth, entry.route.config.path, params_str
            ));
        }
        lines.join("\n")
    }
}

// ============================================================================
// Resolution Algorithm
// ============================================================================

/// Maximum nesting depth to prevent infinite recursion
const MAX_DEPTH: usize = 16;

/// Resolve the full match stack for a given path against the route tree.
///
/// This is called once per navigation and produces a `MatchStack` that
/// outlets consume during rendering.
///
/// # Algorithm
///
/// 1. Split path into segments: `/dashboard/settings/profile` → `["dashboard", "settings", "profile"]`
/// 2. Try each top-level route against the first segment(s)
/// 3. On match, consume segments and recurse into children
/// 4. At each level, push a `MatchEntry` into the stack
/// 5. When segments exhausted, try index route (empty path child)
///
/// # Examples
///
/// ```ignore
/// use gpui_navigator::resolve::resolve_match_stack;
///
/// let stack = resolve_match_stack(&routes, "/dashboard/settings/profile");
/// assert_eq!(stack.len(), 4); // root, dashboard, settings, profile
/// ```
#[must_use]
pub fn resolve_match_stack(routes: &[Arc<Route>], path: &str) -> MatchStack {
    let Some(segments) = matcher::segments(path) else {
        warn_log!("Rejected invalid path '{}'", path);
        return MatchStack::new();
    };

    let mut entries = Vec::new();
    resolve_recursive(routes, &segments, 0, 0, &RouteParams::new(), &mut entries);
    let stack = MatchStack::from_entries(entries);

    if stack.is_empty() {
        warn_log!("No route matched path '{}'", path);
    } else {
        debug_log!(
            "Resolved path '{}' → {} levels: [{}]",
            path,
            stack.len(),
            stack
                .entries()
                .iter()
                .map(|e| format!("\"{}\"", e.route.config.path))
                .collect::<Vec<_>>()
                .join(" → ")
        );
    }

    stack
}

/// Recursive route matching with backtracking.
///
/// Returns `true` if a complete match was found (all segments consumed or
/// a valid leaf/index route was reached).
#[allow(clippy::too_many_lines)]
fn resolve_recursive(
    routes: &[Arc<Route>],
    remaining: &[&str],
    consumed_so_far: usize,
    depth: usize,
    inherited_params: &RouteParams,
    entries: &mut Vec<MatchEntry>,
) -> bool {
    // Safety: prevent infinite recursion
    if depth >= MAX_DEPTH {
        warn_log!(
            "Maximum route nesting depth ({}) exceeded. Check for circular routes.",
            MAX_DEPTH
        );
        return false;
    }

    for route in routes {
        let route_path = trim_slashes(&route.config.path);

        trace_log!(
            "Trying route '{}' at depth {} ({} remaining segments)",
            route_path,
            depth,
            remaining.len()
        );

        // === Try to match this route's segments ===

        // Case 1: Route has an empty path (index/layout route)
        if route_path.is_empty() {
            // Empty-path route with children = layout route (matches anything)
            // Empty-path route without children = index route (matches only when no segments left)
            if remaining.is_empty() {
                // No segments left → this is an index/layout match
                entries.push(MatchEntry {
                    route: Arc::clone(route),
                    params: inherited_params.clone(),
                    depth,
                    consumed_segments: consumed_so_far,
                });

                // If layout with children, try to resolve index child
                if !route.children.is_empty() {
                    try_index_route(
                        &route.children,
                        consumed_so_far,
                        depth + 1,
                        inherited_params,
                        entries,
                    );
                }
                return true;
            }

            // Segments remain and route has children → layout route wrapping children
            if !route.children.is_empty() {
                entries.push(MatchEntry {
                    route: Arc::clone(route),
                    params: inherited_params.clone(),
                    depth,
                    consumed_segments: consumed_so_far,
                });

                if resolve_recursive(
                    &route.children,
                    remaining,
                    consumed_so_far,
                    depth + 1,
                    inherited_params,
                    entries,
                ) {
                    return true;
                }

                // Children didn't match → backtrack
                entries.pop();
            }

            continue;
        }

        // Case 2: Route has path segments → match before cloning inherited params
        let Some((consumed, captured)) = matcher::match_prefix_captures(route_path, remaining)
        else {
            continue;
        };

        let mut params = inherited_params.clone();
        for (name, value) in captured {
            params.insert(name, value);
        }

        // Segments matched! Push entry.
        let total_consumed = consumed_so_far + consumed;
        let after = &remaining[consumed..];

        trace_log!(
            "Matched route '{}' at depth {}, params: {:?}",
            route_path,
            depth,
            params.all()
        );

        entries.push(MatchEntry {
            route: Arc::clone(route),
            params: params.clone(),
            depth,
            consumed_segments: total_consumed,
        });

        if after.is_empty() {
            // All segments consumed
            if !route.children.is_empty() {
                // Has children → try to resolve index child
                try_index_route(&route.children, total_consumed, depth + 1, &params, entries);
            }
            return true;
        }

        // More segments remain → recurse into children
        if !route.children.is_empty()
            && resolve_recursive(
                &route.children,
                after,
                total_consumed,
                depth + 1,
                &params,
                entries,
            )
        {
            return true;
        }

        // No children matched (or no children) → backtrack
        trace_log!(
            "Backtracking from route '{}' at depth {}",
            route_path,
            depth
        );
        entries.pop();
    }

    false
}

/// Try to find and push an index route (empty path or "index" path child).
///
/// Called when all path segments are consumed but the current route has children.
/// This ensures navigating to `/dashboard` renders the default child.
fn try_index_route(
    children: &[Arc<Route>],
    consumed_so_far: usize,
    depth: usize,
    params: &RouteParams,
    entries: &mut Vec<MatchEntry>,
) {
    if depth >= MAX_DEPTH {
        warn_log!(
            "Maximum route nesting depth ({}) exceeded while resolving index route.",
            MAX_DEPTH
        );
        return;
    }

    // Priority 1: Empty path child
    for child in children {
        let child_path = trim_slashes(&child.config.path);

        if child_path.is_empty() {
            trace_log!("Index route (empty path) resolved at depth {}", depth);
            entries.push(MatchEntry {
                route: Arc::clone(child),
                params: params.clone(),
                depth,
                consumed_segments: consumed_so_far,
            });

            // Recursively check if index route also has children with index
            if !child.children.is_empty() {
                try_index_route(&child.children, consumed_so_far, depth + 1, params, entries);
            }
            return;
        }
    }

    // Priority 2: "index" named child
    for child in children {
        let child_path = trim_slashes(&child.config.path);

        if child_path == "index" {
            trace_log!("Index route ('index') resolved at depth {}", depth);
            entries.push(MatchEntry {
                route: Arc::clone(child),
                params: params.clone(),
                depth,
                consumed_segments: consumed_so_far,
            });
            return;
        }
    }

    trace_log!(
        "No index route among {} children at depth {}",
        children.len(),
        depth
    );
}

// ============================================================================
// Named Outlet Resolution
// ============================================================================

/// Resolve a named outlet at a given depth.
///
/// Named outlets use `Route::named_children` instead of `Route::children`.
/// The match stack doesn't include named outlet entries — they are resolved
/// on demand by the named outlet during rendering.
///
/// Returns the first matching child from the named outlet's children.
#[must_use]
pub fn resolve_named_outlet(
    match_stack: &MatchStack,
    outlet_depth: usize,
    outlet_name: &str,
    current_path: &str,
) -> Option<(Arc<Route>, RouteParams)> {
    // The parent route is at outlet_depth - 1 in the stack
    let parent_depth = outlet_depth.checked_sub(1)?;
    let parent_entry = match_stack.at_depth(parent_depth)?;

    // Get named children for this outlet
    let named_children = parent_entry.route.get_named_children(outlet_name)?;

    if named_children.is_empty() {
        return None;
    }

    // For named outlets, slice remaining path segments in O(1) using the cached count
    let all_segments = matcher::segments(current_path)?;
    let remaining = &all_segments[parent_entry.consumed_segments.min(all_segments.len())..];

    let params = &parent_entry.params;

    // Prefer a child that matches the remaining path, then fall back to the index child
    for child in named_children {
        let child_path = trim_slashes(&child.config.path);
        if child_path.is_empty() {
            continue;
        }
        if let Some((_, captured)) = matcher::match_prefix_captures(child_path, remaining) {
            let mut child_params = params.clone();
            for (name, value) in captured {
                child_params.insert(name, value);
            }
            return Some((Arc::clone(child), child_params));
        }
    }

    named_children
        .iter()
        .find(|child| trim_slashes(&child.config.path).is_empty())
        .map(|child| (Arc::clone(child), params.clone()))
}

// Tests moved to tests/unit/resolve.rs to avoid compiler stack overflow
// when compiling all tests in a single compilation unit.
