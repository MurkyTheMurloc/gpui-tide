// Modified by Longbridge for gpui-fast.
//! Router context integration for GPUI.
//!
//! This module provides the global router state management through GPUI's
//! context system. It contains three key types:
//!
//! - [`GlobalRouter`] — the central routing object stored as a GPUI `Global`.
//!   It owns the [`RouterState`](crate::RouterState), the route registry,
//!   and orchestrates the full navigation pipeline (guards → middleware →
//!   navigation → middleware).
//!
//! - [`Navigator`] — a convenience API with static methods
//!   (`Navigator::push`, `Navigator::pop`, …) that read/write the
//!   `GlobalRouter` through `cx`.
//!
//! - [`NavigatorHandle`] — returned by [`Navigator::of(cx)`](Navigator::of),
//!   enables fluent chained navigation calls.
//!
//! # Initialization
//!
//! Use [`init_router`] to set up the global router before any navigation:
//!
//! ```ignore
//! use gpui_navigator::{init_router, Route};
//!
//! init_router(cx, |router| {
//!     router.add_route(Route::new("/", |_, _cx, _params| gpui::div()));
//! });
//! ```

use crate::error::{ErrorHandlers, NavigationResult};
use crate::history::{HistoryEntry, HistoryState};
use crate::lifecycle::NavigationAction;
use crate::resolve::{resolve_match_stack, MatchStack};
use crate::route::NamedRouteRegistry;
#[cfg(feature = "transition")]
use crate::transition::Transition;
use crate::{
    debug_log, error_log, info_log, trace_log, warn_log, IntoRoute, QueryParams, Route,
    RouteParams, RouterState,
};
use gpui::{AnyView, App, BorrowAppContext, Global, Window, WindowId};
use std::borrow::BorrowMut;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

/// Maximum redirect depth to prevent infinite redirect loops.
const MAX_REDIRECT_DEPTH: usize = 5;

/// Default number of cached component views before LRU eviction kicks in.
pub const DEFAULT_COMPONENT_CACHE_CAPACITY: usize = 128;

// ============================================================================
// NavigationRequest
// ============================================================================

/// Request for navigation.
///
/// Contains information about the navigation being performed, passed to guards
/// and middleware so they can inspect the source and destination.
///
/// # Example
///
/// ```
/// use gpui_navigator::NavigationRequest;
///
/// let request = NavigationRequest::new("/dashboard".to_string());
/// assert_eq!(request.to, "/dashboard");
/// ```
#[derive(Clone)]
#[must_use]
pub struct NavigationRequest {
    /// The path we're navigating from (if any)
    pub from: Option<String>,

    /// The path we're navigating to
    pub to: String,

    /// Route parameters extracted from the path
    pub params: RouteParams,
}

impl NavigationRequest {
    /// Create a new navigation request.
    pub fn new(to: String) -> Self {
        Self {
            from: None,
            to,
            params: RouteParams::new(),
        }
    }

    /// Create a navigation request with a source path.
    pub fn with_from(to: String, from: String) -> Self {
        Self {
            from: Some(from),
            to,
            params: RouteParams::new(),
        }
    }

    /// Set route parameters.
    pub fn with_params(mut self, params: RouteParams) -> Self {
        self.params = params;
        self
    }
}

impl std::fmt::Debug for NavigationRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NavigationRequest")
            .field("from", &self.from)
            .field("to", &self.to)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

// ============================================================================
// GlobalRouter
// ============================================================================

/// Global router state accessible from any component.
///
/// This is the central routing object stored as a GPUI global. It holds the
/// navigation state, route registry, and orchestrates the navigation pipeline
/// (guards -> middleware -> navigation -> middleware).
#[derive(Clone)]
pub struct GlobalRouter {
    /// Owning window when stored inside [`WindowRouters`], or `None` for the
    /// process-wide `GlobalRouter` singleton.
    window_id: Option<WindowId>,
    state: RouterState,
    /// Pre-resolved route chain for the current path.
    /// Built once per navigation, consumed by outlets during render.
    match_stack: MatchStack,
    /// Previous match stack — used for transition exit animations.
    #[cfg(feature = "transition")]
    previous_stack: Option<MatchStack>,
    /// Cached departing component views snapshotted before `keep_alive(false)`
    /// eviction, keyed by depth, so exit transitions render the leaving page
    /// without resurrecting it into `component_cache`.
    #[cfg(feature = "transition")]
    previous_exit_views: HashMap<usize, AnyView>,
    named_routes: NamedRouteRegistry,
    /// Transition override stored behind interior mutability so `RouterOutlet::render`
    /// never calls `update_global::<GlobalRouter>` and nested outlets don't steal it.
    #[cfg(feature = "transition")]
    transitions: Rc<RefCell<TransitionSlot>>,
    /// Cache for component entities created by `Route::component()`.
    /// Stored behind interior mutability so `Route::component*` caching during
    /// `render()` never triggers `update_global::<GlobalRouter>` notifications.
    component_cache: Rc<RefCell<ComponentCacheStore>>,
    /// Custom error handlers for 404 and navigation errors.
    error_handlers: ErrorHandlers,
    /// Theme colors used by built-in fallback pages (404, loading, error) and `router_link`.
    default_page_theme: crate::widgets::DefaultPageTheme,
    /// Navigation waiting on async guards.
    pending: Option<PendingNavigation>,
    /// Id source for pending navigations.
    nav_seq: u64,
    /// Incremented on every completed navigation.
    change_seq: u64,
    /// The last completed navigation.
    last_change: Option<crate::RouteChangeEvent>,
    /// Flip slide transitions when navigating back.
    #[cfg(feature = "transition")]
    reverse_transitions_on_back: bool,
}

impl GlobalRouter {
    /// Create a new global router with empty state and no registered routes.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new router scoped to a specific GPUI window.
    #[must_use]
    pub fn new_for_window(window_id: WindowId) -> Self {
        Self {
            window_id: Some(window_id),
            ..Self::default()
        }
    }

    /// Return the owning window ID if this router is window-scoped, or `None`
    /// for the global singleton router.
    #[must_use]
    pub const fn window_id(&self) -> Option<WindowId> {
        self.window_id
    }

    /// Get the pre-resolved match stack for the current path.
    ///
    /// Outlets call this during render to find their route by depth index.
    /// The stack is built once per navigation, so this is O(1).
    #[must_use]
    pub const fn match_stack(&self) -> &MatchStack {
        &self.match_stack
    }

    /// Get the previous match stack (for transition animations).
    #[cfg(feature = "transition")]
    #[must_use]
    pub const fn previous_stack(&self) -> Option<&MatchStack> {
        self.previous_stack.as_ref()
    }

    /// Snapshotted departing component view at `depth`, if any.
    #[cfg(feature = "transition")]
    #[must_use]
    pub(crate) fn previous_exit_view(&self, depth: usize) -> Option<AnyView> {
        self.previous_exit_views.get(&depth).cloned()
    }

    /// Re-resolve the match stack after routes change.
    fn re_resolve(&mut self) {
        self.match_stack = resolve_match_stack(self.state.routes(), self.state.current_path());
    }

    /// Register a route and re-resolve the match stack.
    ///
    /// If the route has a [`name`](crate::route::RouteConfig::name), it is
    /// also registered in the [`NamedRouteRegistry`] for URL generation via
    /// [`url_for`](Self::url_for).
    pub fn add_route(&mut self, route: Route) {
        info_log!("Registered route '{}'", route.config.path);
        warn_shadowed(self.state.routes(), &route);
        self.register_names(&route, "");
        self.state.add_route(route);
        // Re-resolve match stack after adding routes
        self.re_resolve();
    }

    /// Register the names of `route` and its (named-outlet) children, using
    /// each route's full path so `url_for` works for nested routes too.
    fn register_names(&mut self, route: &Route, parent_path: &str) {
        let full_path = crate::nested::build_child_path(parent_path, &route.config.path);
        let full_path = crate::nested::normalize_path(&full_path).into_owned();
        if let Some(name) = &route.config.name {
            debug_log!("Route name '{}' → '{}'", name, full_path);
            self.named_routes.register(name.clone(), full_path.clone());
        }
        for child in route
            .children
            .iter()
            .chain(route.named_children.values().flatten())
        {
            self.register_names(child, &full_path);
        }
    }

    // ========================================================================
    // Navigation pipeline
    // ========================================================================

    /// Navigate to a path, running the full guard/middleware pipeline.
    ///
    /// Pipeline:
    /// 1. Collect guards from matched route (+ ancestors)
    /// 2. Check guards — if any denies/redirects, navigation is blocked
    /// 3. Run `before_navigation` middleware
    /// 4. Perform actual navigation
    /// 5. Run `after_navigation` middleware
    pub fn push(&mut self, path: String, cx: &App) -> NavigationResult {
        self.navigate_with_pipeline(NavIntent::new(path, NavigateOp::Push), cx, 0)
    }

    /// Replace current path, running the full guard/middleware pipeline.
    pub fn replace(&mut self, path: String, cx: &App) -> NavigationResult {
        self.navigate_with_pipeline(NavIntent::new(path, NavigateOp::Replace), cx, 0)
    }

    /// Go back in history, checking guards on the target route.
    pub fn back(&mut self, cx: &App) -> Option<NavigationResult> {
        let target = self.state.peek_back_path()?.to_string();
        Some(self.navigate_with_pipeline(NavIntent::new(target, NavigateOp::Back), cx, 0))
    }

    /// Go forward in history, checking guards on the target route.
    pub fn forward(&mut self, cx: &App) -> Option<NavigationResult> {
        let target = self.state.peek_forward_path()?.to_string();
        Some(self.navigate_with_pipeline(NavIntent::new(target, NavigateOp::Forward), cx, 0))
    }

    /// Push a new path with associated [`HistoryState`] data, running the full pipeline.
    ///
    /// Allows attaching arbitrary state (scroll position, form data, typed values)
    /// to the history entry. The state is only stored if the navigation lands on
    /// `path`; it is dropped when a guard redirects elsewhere.
    pub fn push_with_state(
        &mut self,
        path: String,
        state: HistoryState,
        cx: &App,
    ) -> NavigationResult {
        let mut intent = NavIntent::new(path, NavigateOp::Push);
        intent.state = Some(state);
        self.navigate_with_pipeline(intent, cx, 0)
    }

    /// Replace current path with associated [`HistoryState`] data, running the full pipeline.
    pub fn replace_with_state(
        &mut self,
        path: String,
        state: HistoryState,
        cx: &App,
    ) -> NavigationResult {
        let mut intent = NavIntent::new(path, NavigateOp::Replace);
        intent.state = Some(state);
        self.navigate_with_pipeline(intent, cx, 0)
    }

    /// Capture the navigation history, e.g. to persist it on quit.
    #[must_use]
    pub fn history_snapshot(&self) -> crate::history::HistorySnapshot {
        crate::history::HistorySnapshot::of(self.state.history())
    }

    /// Restore a history snapshot and show its current entry.
    ///
    /// Guards and lifecycle hooks are not run (this restores a previous
    /// session rather than navigating). Returns `false` and changes nothing
    /// if the snapshot is empty or its cursor is out of range.
    pub fn restore_history(&mut self, snapshot: crate::history::HistorySnapshot) -> bool {
        if !self.state.restore_history(snapshot) {
            return false;
        }
        self.cancel_pending();
        #[cfg(feature = "transition")]
        {
            self.previous_stack = None;
            self.previous_exit_views.clear();
        }
        self.re_resolve();
        true
    }

    /// Return the current [`HistoryEntry`] (path + optional state data).
    #[must_use]
    pub fn current_entry(&self) -> &HistoryEntry {
        self.state.current_entry()
    }

    /// Core navigation method that runs the full pipeline.
    ///
    /// Pipeline:
    /// 1. Resolve the target path into a match stack
    /// 2. Guards of every matched level (sync, then async → `Pending`)
    /// 3. `can_deactivate` on every level being left (leaf first)
    /// 4. `on_exit` on every level being left (leaf first)
    /// 5. `before_navigation` middleware of the target levels
    /// 6. History update + match stack swap
    /// 7. `on_enter` on every level being entered (root first); a deny rolls
    ///    the navigation back
    /// 8. `after_navigation` middleware of the target levels
    fn navigate_with_pipeline(
        &mut self,
        intent: NavIntent,
        cx: &App,
        redirect_depth: usize,
    ) -> NavigationResult {
        let mut already_exited = Vec::new();
        self.navigate_with_pipeline_inner(intent, cx, redirect_depth, &mut already_exited)
    }

    #[allow(clippy::too_many_lines)]
    fn navigate_with_pipeline_inner(
        &mut self,
        intent: NavIntent,
        cx: &App,
        redirect_depth: usize,
        already_exited: &mut Vec<Arc<Route>>,
    ) -> NavigationResult {
        let path = intent.path.clone();
        if redirect_depth >= MAX_REDIRECT_DEPTH {
            #[cfg(feature = "transition")]
            self.clear_pending_transition();
            reenter_exited(already_exited, cx, self.current_path(), &path);
            error_log!(
                "Redirect loop detected (depth {}) navigating to '{}'",
                redirect_depth,
                path
            );
            return NavigationResult::Blocked {
                reason: format!("Redirect loop detected (depth {redirect_depth}): target '{path}'"),
                redirect: None,
            };
        }

        // Any new navigation supersedes one that is waiting on async guards.
        if !intent.resumed {
            self.cancel_pending();
        }

        let from = self.current_path().to_string();
        info_log!("Navigation {:?}: '{}' → '{}'", intent.op, from, path);

        let target_stack = resolve_match_stack(self.state.routes(), &path);

        // Build request — used by guards, lifecycle hooks, and middleware
        let request = NavigationRequest::with_from(path.clone(), from.clone())
            .with_params(target_stack.params());

        // Step 1: Run guards
        #[cfg(feature = "guard")]
        {
            match Self::run_guards(&target_stack, cx, &request) {
                NavigationAction::Continue => {}
                NavigationAction::Deny { reason } => {
                    #[cfg(feature = "transition")]
                    self.clear_pending_transition();
                    reenter_exited(already_exited, cx, &from, &path);
                    warn_log!("Navigation to '{}' blocked: {}", path, reason);
                    return NavigationResult::Blocked {
                        reason,
                        redirect: None,
                    };
                }
                NavigationAction::Redirect { to, reason } => {
                    debug_log!(
                        "Guard redirecting from '{}' to '{}': {:?}",
                        path,
                        to,
                        reason
                    );
                    return self.navigate_with_pipeline_inner(
                        intent.redirect(to),
                        cx,
                        redirect_depth + 1,
                        already_exited,
                    );
                }
            }

            if !intent.resumed {
                if let Some(work) = Self::start_first_async_guard(&target_stack, cx, &request) {
                    debug_log!(
                        "Navigation to '{}' waits on async guard(s) ({} remaining after first)",
                        path,
                        work.remaining_guards.len()
                    );
                    self.nav_seq += 1;
                    self.pending = Some(PendingNavigation {
                        id: self.nav_seq,
                        intent,
                        redirect_depth,
                        work: Rc::new(RefCell::new(Some(work))),
                        task: Rc::new(RefCell::new(None)),
                    });
                    return NavigationResult::Pending { path };
                }
            }
        }

        // Levels that stay mounted are shared; everything below them is left/entered.
        let common = common_prefix_len(&self.match_stack, &target_stack);

        // Step 2: Check if the levels being left allow deactivation (leaf first)
        match self.run_lifecycle_can_deactivate(common, cx) {
            NavigationAction::Continue => {}
            NavigationAction::Deny { reason } => {
                #[cfg(feature = "transition")]
                self.clear_pending_transition();
                reenter_exited(already_exited, cx, &from, &path);
                warn_log!(
                    "Lifecycle can_deactivate blocked leaving '{}': {}",
                    from,
                    reason
                );
                return NavigationResult::Blocked {
                    reason,
                    redirect: None,
                };
            }
            NavigationAction::Redirect { to, .. } => {
                return self.navigate_with_pipeline_inner(
                    intent.redirect(to),
                    cx,
                    redirect_depth + 1,
                    already_exited,
                );
            }
        }

        // Step 3: Run on_exit on the levels being left (leaf first), skipping any
        // route already exited earlier in this redirect chain.
        let mut exit_action = NavigationAction::Continue;
        for entry in self.match_stack.entries()[common..].iter().rev() {
            if already_exited.iter().any(|r| r.id() == entry.route.id()) {
                continue;
            }
            if let Some(ref lifecycle) = entry.route.lifecycle {
                let action = lifecycle.on_exit(cx);
                match action {
                    NavigationAction::Continue => already_exited.push(Arc::clone(&entry.route)),
                    NavigationAction::Redirect { .. } => {
                        already_exited.push(Arc::clone(&entry.route));
                        exit_action = action;
                        break;
                    }
                    other => {
                        exit_action = other;
                        break;
                    }
                }
            }
        }
        match exit_action {
            NavigationAction::Continue => {}
            NavigationAction::Deny { reason } => {
                #[cfg(feature = "transition")]
                self.clear_pending_transition();
                reenter_exited(already_exited, cx, &from, &path);
                warn_log!("Lifecycle on_exit blocked leaving '{}': {}", from, reason);
                return NavigationResult::Blocked {
                    reason,
                    redirect: None,
                };
            }
            NavigationAction::Redirect { to, .. } => {
                return self.navigate_with_pipeline_inner(
                    intent.redirect(to),
                    cx,
                    redirect_depth + 1,
                    already_exited,
                );
            }
        }

        // Step 4: Run before middleware
        #[cfg(feature = "middleware")]
        Self::run_middleware_before(&target_stack, cx, &request);

        // Record a lightweight undo delta only when an entering route has a real on_enter hook
        // (skips rollback bookkeeping for `can_leave`-only routes).
        let entering_has_enter_hooks = target_stack.entries()[common..]
            .iter()
            .any(|entry| {
                entry
                    .route
                    .lifecycle
                    .as_ref()
                    .is_some_and(|l| l.has_enter_hook())
            });

        let release_after = self.departing_non_keep_alive(common);

        // Step 5: Perform actual navigation + swap in the resolved match stack
        let (event, rollback) = match self.perform_navigation_undoable(
            &intent,
            target_stack.clone(),
            entering_has_enter_hooks,
        ) {
            Ok(ok) => ok,
            Err(result) => {
                #[cfg(feature = "middleware")]
                Self::run_middleware_after(&target_stack, cx, &request);
                #[cfg(feature = "transition")]
                self.clear_pending_transition();
                reenter_exited(already_exited, cx, &from, &path);
                return result;
            }
        };

        // Step 6: Run on_enter on the levels being entered (root first)
        let mut entered_routes: Vec<Arc<Route>> = Vec::new();
        let mut enter_action = NavigationAction::Continue;
        for entry in &self.match_stack.entries()[common..] {
            if let Some(ref lifecycle) = entry.route.lifecycle {
                let action = lifecycle.on_enter(cx, &request);
                match action {
                    NavigationAction::Continue => entered_routes.push(Arc::clone(&entry.route)),
                    other => {
                        enter_action = other;
                        break;
                    }
                }
            }
        }
        match enter_action {
            NavigationAction::Continue => {}
            NavigationAction::Deny { reason } => {
                #[cfg(feature = "transition")]
                self.clear_pending_transition();
                warn_log!(
                    "Lifecycle on_enter denied entry to '{}': {}",
                    event.to,
                    reason
                );
                for route in entered_routes.iter().rev() {
                    if let Some(ref lifecycle) = route.lifecycle {
                        let _ = lifecycle.on_exit(cx);
                    }
                }
                if let Some(rollback) = rollback {
                    self.apply_rollback(rollback);
                }
                reenter_exited(already_exited, cx, &from, &event.to);
                #[cfg(feature = "middleware")]
                Self::run_middleware_after(&target_stack, cx, &request);
                return NavigationResult::Blocked {
                    reason,
                    redirect: None,
                };
            }
            NavigationAction::Redirect { to, .. } => {
                for route in entered_routes.iter().rev() {
                    if let Some(ref lifecycle) = route.lifecycle {
                        let _ = lifecycle.on_exit(cx);
                    }
                }
                if let Some(rollback) = rollback {
                    self.apply_rollback(rollback);
                }
                #[cfg(feature = "middleware")]
                Self::run_middleware_after(&target_stack, cx, &request);
                return self.navigate_with_pipeline_inner(
                    intent.redirect(to),
                    cx,
                    redirect_depth + 1,
                    already_exited,
                );
            }
        }

        // If a redirect landed back on routes that exited earlier in this chain, re-enter them.
        let kept_ids: Vec<u64> = self.match_stack.entries()[..common]
            .iter()
            .map(|e| e.route.id())
            .collect();
        for route in already_exited.iter().rev() {
            if kept_ids.contains(&route.id()) {
                if let Some(ref lifecycle) = route.lifecycle {
                    let _ = lifecycle.on_enter(cx, &request);
                }
            }
        }

        // Step 7: Run after middleware
        #[cfg(feature = "middleware")]
        Self::run_middleware_after(&self.match_stack, cx, &request);

        self.finalize_navigation(release_after, event.clone());

        info_log!(
            "Navigation complete: '{}' (stack depth: {})",
            event.to,
            self.match_stack.len()
        );
        NavigationResult::Success { path: event.to }
    }

    fn finalize_navigation(
        &mut self,
        release_after: Vec<(u64, String)>,
        event: crate::RouteChangeEvent,
    ) {
        for (route_id, route_path) in release_after {
            let dropped = self.evict_route_components(route_id);
            if dropped > 0 {
                debug_log!(
                    "Released {} component(s) of '{}' (id={})",
                    dropped,
                    route_path,
                    route_id
                );
            }
        }
        self.change_seq += 1;
        #[cfg(feature = "transition")]
        self.promote_pending_transition(self.change_seq);
        self.last_change = Some(event);
    }

    // ========================================================================
    // Navigation execution
    // ========================================================================

    /// Perform the actual history mutation, cache clear, and match stack swap,
    /// returning a lightweight rollback delta when `record_rollback` is true.
    fn perform_navigation_undoable(
        &mut self,
        intent: &NavIntent,
        target_stack: MatchStack,
        record_rollback: bool,
    ) -> Result<(crate::RouteChangeEvent, Option<NavigationRollback>), NavigationResult> {
        #[cfg(feature = "transition")]
        let old_previous_stack = if record_rollback {
            self.previous_stack.clone()
        } else {
            None
        };
        #[cfg(feature = "transition")]
        let old_previous_exit_views = if record_rollback {
            self.previous_exit_views.clone()
        } else {
            HashMap::new()
        };

        let path = intent.path.clone();
        let (event, history_undo) = if record_rollback {
            let (ev, undo) = match intent.op {
                NavigateOp::Push => self.state.push_undoable(path, intent.state.clone()),
                NavigateOp::Replace => self.state.replace_undoable(path, intent.state.clone()),
                NavigateOp::Back => self.state.back_undoable().ok_or_else(|| {
                    error_log!("back() returned None after peek succeeded");
                    NavigationResult::Error(crate::error::NavigationError::NavigationFailed {
                        message: "History back failed unexpectedly".into(),
                    })
                })?,
                NavigateOp::Forward => self.state.forward_undoable().ok_or_else(|| {
                    error_log!("forward() returned None after peek succeeded");
                    NavigationResult::Error(crate::error::NavigationError::NavigationFailed {
                        message: "History forward failed unexpectedly".into(),
                    })
                })?,
            };
            (ev, Some(undo))
        } else {
            let ev = match (intent.op, intent.state.clone()) {
                (NavigateOp::Push, None) => self.state.push(path),
                (NavigateOp::Push, Some(state)) => self.state.push_with_state(path, state),
                (NavigateOp::Replace, None) => self.state.replace(path),
                (NavigateOp::Replace, Some(state)) => self.state.replace_with_state(path, state),
                (NavigateOp::Back, _) => self.state.back().ok_or_else(|| {
                    error_log!("back() returned None after peek succeeded");
                    NavigationResult::Error(crate::error::NavigationError::NavigationFailed {
                        message: "History back failed unexpectedly".into(),
                    })
                })?,
                (NavigateOp::Forward, _) => self.state.forward().ok_or_else(|| {
                    error_log!("forward() returned None after peek succeeded");
                    NavigationResult::Error(crate::error::NavigationError::NavigationFailed {
                        message: "History forward failed unexpectedly".into(),
                    })
                })?,
            };
            (ev, None)
        };

        #[cfg(feature = "transition")]
        {
            self.previous_exit_views.clear();
            for entry in self.match_stack.entries() {
                if let Some(view) = self.page_view(entry) {
                    self.previous_exit_views.insert(entry.depth, view);
                }
            }
            self.previous_stack = Some(self.match_stack.clone());
        }

        let old_match_stack = std::mem::replace(&mut self.match_stack, target_stack);
        let rollback = history_undo.map(|history| NavigationRollback {
            history,
            match_stack: old_match_stack,
            #[cfg(feature = "transition")]
            previous_stack: old_previous_stack,
            #[cfg(feature = "transition")]
            previous_exit_views: old_previous_exit_views,
        });
        Ok((event, rollback))
    }

    fn apply_rollback(&mut self, rollback: NavigationRollback) {
        self.state.apply_undo(rollback.history);
        self.match_stack = rollback.match_stack;
        #[cfg(feature = "transition")]
        {
            self.previous_stack = rollback.previous_stack;
            self.previous_exit_views = rollback.previous_exit_views;
        }
    }

    // ========================================================================
    // Async guards
    // ========================================================================

    /// Return all guards across `target_stack` sorted parent-before-child by
    /// `(depth, Reverse(priority))`, so parent guards (such as an `AuthGuard`
    /// on `/dashboard`) always run before child guards regardless of child priority.
    #[cfg(feature = "guard")]
    fn ordered_guards(target_stack: &MatchStack) -> Vec<(Arc<Route>, usize)> {
        let mut guards: Vec<(usize, std::cmp::Reverse<i32>, Arc<Route>, usize)> = target_stack
            .entries()
            .iter()
            .flat_map(|entry| {
                entry.route.guards.iter().enumerate().map(move |(idx, guard)| {
                    (
                        entry.depth,
                        std::cmp::Reverse(guard.priority()),
                        Arc::clone(&entry.route),
                        idx,
                    )
                })
            })
            .collect();
        guards.sort_by_key(|(depth, priority, _, _)| (*depth, *priority));
        guards
            .into_iter()
            .map(|(_, _, route, idx)| (route, idx))
            .collect()
    }

    /// Lazily start only the first async guard in `(depth, Reverse(priority))`
    /// order; remaining guards are only invoked after prior futures return
    /// `Continue`.
    #[cfg(feature = "guard")]
    fn start_first_async_guard(
        target_stack: &MatchStack,
        cx: &App,
        request: &NavigationRequest,
    ) -> Option<PendingAsyncWork> {
        let ordered = Self::ordered_guards(target_stack);
        let mut iter = ordered.into_iter();
        while let Some((route, idx)) = iter.next() {
            if let Some(first_future) = route.guards[idx].check_async(cx, request) {
                return Some(PendingAsyncWork {
                    first_future,
                    remaining_guards: iter.collect(),
                    request: request.clone(),
                });
            }
        }
        None
    }

    /// Drop a navigation that is waiting on async guards, immediately cancelling
    /// its spawned `gpui::Task<()>` and dropping any in-flight future.
    fn cancel_pending(&mut self) {
        if let Some(pending) = self.pending.take() {
            debug_log!("Cancelling pending navigation to '{}'", pending.intent.path);
            let _ = RefCell::borrow_mut(&pending.task).take();
            #[cfg(feature = "guard")]
            let _ = RefCell::borrow_mut(&pending.work).take();
        }
    }

    /// Path of the navigation currently waiting on async guards, if any.
    #[must_use]
    pub fn pending_path(&self) -> Option<&str> {
        self.pending.as_ref().map(|p| p.intent.path.as_str())
    }

    /// Return `true` while a navigation is waiting on async guards.
    #[must_use]
    pub const fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Take the lazy async guard work of the pending navigation to be driven by the caller.
    #[cfg(feature = "guard")]
    fn take_pending_work(&self) -> Option<(u64, PendingAsyncWork)> {
        let pending = self.pending.as_ref()?;
        let work = RefCell::borrow_mut(&pending.work).take()?;
        Some((pending.id, work))
    }

    /// Attach the spawned `gpui::Task<()>` to the pending navigation so
    /// [`cancel_pending`](Self::cancel_pending) cancels it immediately on drop.
    #[cfg(feature = "guard")]
    fn attach_pending_task(&self, id: u64, task: gpui::Task<()>) {
        if let Some(pending) = self.pending.as_ref().filter(|p| p.id == id) {
            *RefCell::borrow_mut(&pending.task) = Some(task);
        }
    }

    // ========================================================================
    // Lifecycle hooks
    // ========================================================================

    /// Run `can_deactivate` on every level being left, leaf first.
    fn run_lifecycle_can_deactivate(&self, common: usize, cx: &App) -> NavigationAction {
        for entry in self.match_stack.entries()[common..].iter().rev() {
            if let Some(ref lifecycle) = entry.route.lifecycle {
                let page = self.page_view(entry);
                let action = lifecycle.can_deactivate_page(cx, page.as_ref());
                if !matches!(action, NavigationAction::Continue) {
                    return action;
                }
            }
        }
        NavigationAction::Continue
    }

    /// Collect and run guards for the target path.
    ///
    /// Guards are taken from every level of the target's match stack and sorted
    /// by `(depth, Reverse(priority))` so parent guards (e.g. an `AuthGuard` on
    /// `/dashboard`) always run before child guards regardless of child priority.
    #[cfg(feature = "guard")]
    fn run_guards(
        target_stack: &MatchStack,
        cx: &App,
        request: &NavigationRequest,
    ) -> NavigationAction {
        let mut guards: Vec<(usize, std::cmp::Reverse<i32>, &dyn crate::guards::RouteGuard)> =
            target_stack
                .entries()
                .iter()
                .flat_map(|entry| {
                    entry.route.guards.iter().map(move |guard| {
                        (
                            entry.depth,
                            std::cmp::Reverse(guard.priority()),
                            guard.as_ref(),
                        )
                    })
                })
                .collect();

        // Sort parent-before-child, then highest priority first within each level.
        guards.sort_by_key(|(depth, priority, _)| (*depth, *priority));

        debug_log!("Collected {} guards for '{}'", guards.len(), request.to);

        // Check each guard — first non-Continue result wins
        for (_, _, guard) in guards {
            let result = guard.check(cx, request);
            trace_log!(
                "Guard '{}' (priority {}) → {:?}",
                guard.name(),
                guard.priority(),
                result
            );
            if !matches!(result, NavigationAction::Continue) {
                debug_log!(
                    "Guard '{}' blocked navigation to '{}'",
                    guard.name(),
                    request.to
                );
                return result;
            }
        }

        NavigationAction::Continue
    }

    /// Middleware of every level of `stack`, with their priorities.
    #[cfg(feature = "middleware")]
    fn collect_middleware(stack: &MatchStack) -> Vec<&dyn crate::middleware::RouteMiddleware> {
        stack
            .entries()
            .iter()
            .flat_map(|entry| entry.route.middleware.iter().map(AsRef::as_ref))
            .collect()
    }

    /// Run `before_navigation` on all middleware attached to the target levels.
    #[cfg(feature = "middleware")]
    fn run_middleware_before(target_stack: &MatchStack, cx: &App, request: &NavigationRequest) {
        let mut middleware = Self::collect_middleware(target_stack);

        // Sort by priority (higher first for before)
        middleware.sort_by_key(|mw| std::cmp::Reverse(mw.priority()));

        debug_log!(
            "Running {} before-middleware for '{}'",
            middleware.len(),
            request.to
        );
        for mw in middleware {
            trace_log!(
                "Middleware '{}' before_navigation for '{}'",
                mw.name(),
                request.to
            );
            mw.before_navigation(cx, request);
        }
    }

    /// Run `after_navigation` on all middleware attached to the target levels.
    #[cfg(feature = "middleware")]
    fn run_middleware_after(target_stack: &MatchStack, cx: &App, request: &NavigationRequest) {
        let mut middleware = Self::collect_middleware(target_stack);

        // Sort by priority ascending for after (reverse of before — stack-like)
        middleware.sort_by_key(|mw| mw.priority());

        debug_log!(
            "Running {} after-middleware for '{}'",
            middleware.len(),
            request.to
        );
        for mw in middleware {
            trace_log!(
                "Middleware '{}' after_navigation for '{}'",
                mw.name(),
                request.to
            );
            mw.after_navigation(cx, request);
        }
    }

    // ========================================================================
    // Named routes
    // ========================================================================

    /// Navigate to a named route, resolving the URL from `params`.
    ///
    /// Returns `None` if the name is not registered.
    pub fn push_named(
        &mut self,
        name: &str,
        params: &RouteParams,
        cx: &App,
    ) -> Option<NavigationResult> {
        let url = if let Some(url) = self.named_routes.url_for(name, params) {
            debug_log!("Named route '{}' resolved to '{}'", name, url);
            url
        } else {
            warn_log!("Named route '{}' not found in registry", name);
            return None;
        };
        Some(self.push(url, cx))
    }

    /// Generate a URL for a named route by substituting `params` into its pattern.
    ///
    /// Returns `None` if the name is not registered.
    #[must_use]
    pub fn url_for(&self, name: &str, params: &RouteParams) -> Option<String> {
        self.named_routes.url_for(name, params)
    }

    // ========================================================================
    // Accessors
    // ========================================================================

    /// Return the current navigation path (including any query string).
    #[must_use]
    pub fn current_path(&self) -> &str {
        self.state.current_path()
    }

    /// Query parameters of the current location.
    #[must_use]
    pub fn current_query(&self) -> QueryParams {
        QueryParams::from_location(self.state.current_path())
    }

    /// Get current route match (with caching, requires mutable).
    pub fn current_match(&mut self) -> Option<crate::RouteMatch> {
        self.state.current_match()
    }

    /// Get current route match (immutable, no caching).
    #[must_use]
    pub fn current_match_immutable(&self) -> Option<crate::RouteMatch> {
        self.state.current_match_immutable()
    }

    /// Get the current matched Route.
    #[must_use]
    pub fn current_route(&self) -> Option<&Arc<crate::route::Route>> {
        self.state.current_route()
    }

    /// Check if can go back.
    #[must_use]
    pub const fn can_go_back(&self) -> bool {
        self.state.can_go_back()
    }

    /// Check if can go forward.
    #[must_use]
    pub const fn can_go_forward(&self) -> bool {
        self.state.can_go_forward()
    }

    /// Get mutable state reference.
    pub const fn state_mut(&mut self) -> &mut RouterState {
        &mut self.state
    }

    /// Get state reference.
    #[must_use]
    pub const fn state(&self) -> &RouterState {
        &self.state
    }

    // ========================================================================
    // Error handlers
    // ========================================================================

    /// Set custom error handlers for 404 and navigation errors.
    pub fn set_error_handlers(&mut self, handlers: ErrorHandlers) {
        self.error_handlers = handlers;
    }

    /// Get a reference to the current error handlers.
    pub const fn error_handlers(&self) -> &ErrorHandlers {
        &self.error_handlers
    }

    /// Set the theme colors used by built-in fallback pages (404, loading, error).
    pub const fn set_default_page_theme(&mut self, theme: crate::widgets::DefaultPageTheme) {
        self.default_page_theme = theme;
    }

    /// Get the current theme colors used by built-in fallback pages.
    #[must_use]
    pub const fn default_page_theme(&self) -> crate::widgets::DefaultPageTheme {
        self.default_page_theme
    }

    // ========================================================================
    // Component cache
    // ========================================================================

    /// Get a cached component view by key, marking it as recently used in O(1).
    #[must_use]
    pub fn get_cached_component(&self, key: &str) -> Option<AnyView> {
        RefCell::borrow_mut(&self.component_cache).get(self.window_id, key)
    }

    /// Get a cached component view scoped to `window_id`, marking it as
    /// recently used in O(1). Prevents sharing window-bound entities across windows.
    #[must_use]
    pub(crate) fn get_cached_component_for_window(
        &self,
        window_id: WindowId,
        key: &str,
    ) -> Option<AnyView> {
        RefCell::borrow_mut(&self.component_cache).get(Some(window_id), key)
    }

    /// Store a component view in the cache, evicting the least recently used
    /// entry in O(1) if the cache is full.
    pub fn cache_component(&mut self, key: String, view: AnyView) {
        RefCell::borrow_mut(&self.component_cache).insert(self.window_id, None, None, key, view);
    }

    /// Store a component view owned by a specific `Route` instance and window
    /// via interior mutability so `render()` never triggers `update_global`.
    pub(crate) fn cache_route_component_for_window(
        &self,
        window_id: WindowId,
        route_id: u64,
        route_path: &str,
        key: String,
        view: AnyView,
    ) {
        RefCell::borrow_mut(&self.component_cache).insert(
            Some(window_id),
            Some(route_id),
            Some(route_path.to_string()),
            key,
            view,
        );
    }

    /// Set how many component views are kept alive (default
    /// [`DEFAULT_COMPONENT_CACHE_CAPACITY`]). Shrinking evicts the least
    /// recently used views right away in O(1) per entry.
    pub fn set_component_cache_capacity(&mut self, capacity: usize) {
        RefCell::borrow_mut(&self.component_cache).set_capacity(capacity);
    }

    /// Number of cached component views.
    #[must_use]
    pub fn component_cache_len(&self) -> usize {
        RefCell::borrow(&self.component_cache).len()
    }

    /// Drop the cached component views belonging to the exact route instance `route_id`.
    pub(crate) fn evict_route_components(&mut self, route_id: u64) -> usize {
        RefCell::borrow_mut(&self.component_cache).evict_route(route_id)
    }

    /// Drop the cached component views of the route registered at `route_path`
    /// (for example `"/users/:id"` or a child path like `"settings"`), so the
    /// next visit builds a fresh page. Returns how many views were dropped.
    pub fn evict_components(&mut self, route_path: &str) -> usize {
        RefCell::borrow_mut(&self.component_cache).evict_by_path(route_path)
    }

    /// Drop every cached component view.
    pub fn clear_component_cache(&mut self) {
        RefCell::borrow_mut(&self.component_cache).clear();
    }

    /// The cached page view rendered for a match-stack entry, looked up by
    /// exact `(window_id, route_id, component_type_id, params)`.
    fn page_view(&self, entry: &crate::resolve::MatchEntry) -> Option<AnyView> {
        let type_id = entry.route.component_type_id?;
        let params = entry.route.component_uses_params.then_some(&entry.params);
        let key = crate::route::component_cache_key(entry.route.id(), type_id, params);
        RefCell::borrow(&self.component_cache).peek_for_window(self.window_id, &key)
    }

    /// Route IDs and paths of the levels being left that opted out of caching
    /// with [`Route::keep_alive(false)`](crate::Route::keep_alive).
    fn departing_non_keep_alive(&self, common: usize) -> Vec<(u64, String)> {
        self.match_stack.entries()[common..]
            .iter()
            .filter(|entry| !entry.route.is_keep_alive())
            .map(|entry| (entry.route.id(), entry.route.config.path.clone()))
            .collect()
    }

    // ========================================================================
    // Route change events
    // ========================================================================

    /// The last completed navigation, if any.
    #[must_use]
    pub const fn last_change(&self) -> Option<&crate::RouteChangeEvent> {
        self.last_change.as_ref()
    }

    /// Counter incremented on every completed navigation.
    #[must_use]
    pub const fn change_count(&self) -> u64 {
        self.change_seq
    }

    // ========================================================================
    // Transitions
    // ========================================================================

    /// Set transition for the next navigation.
    #[cfg(feature = "transition")]
    pub fn set_next_transition(&mut self, transition: Transition) {
        RefCell::borrow_mut(&self.transitions).pending = Some(transition);
    }

    /// Set transition for the next navigation without notifying `GlobalRouter`
    /// observers ahead of the navigation itself.
    #[cfg(feature = "transition")]
    fn set_pending_transition(&self, transition: Transition) {
        RefCell::borrow_mut(&self.transitions).pending = Some(transition);
    }

    /// Clear any unconsumed pending transition (e.g. when a navigation is blocked).
    #[cfg(feature = "transition")]
    fn clear_pending_transition(&self) {
        RefCell::borrow_mut(&self.transitions).pending = None;
    }

    /// Promote the pending one-shot transition onto the completed `change_seq`.
    #[cfg(feature = "transition")]
    fn promote_pending_transition(&self, change_seq: u64) {
        let mut slot = RefCell::borrow_mut(&self.transitions);
        slot.active_for_change = slot.pending.take().map(|t| (change_seq, t));
    }

    /// Read the one-shot transition override for the most recently completed
    /// navigation, without mutating `GlobalRouter` or stealing it from sibling
    /// or nested outlets.
    #[cfg(feature = "transition")]
    #[must_use]
    pub(crate) fn active_transition_override(&self) -> Option<Transition> {
        let slot = RefCell::borrow(&self.transitions);
        if let Some((seq, ref transition)) = slot.active_for_change {
            if seq == self.change_seq {
                return Some(transition.clone());
            }
        }
        None
    }

    /// Get and consume the pending next transition override.
    #[cfg(feature = "transition")]
    pub fn take_next_transition(&mut self) -> Option<Transition> {
        RefCell::borrow_mut(&self.transitions).pending.take()
    }

    /// Mirror slide transitions when navigating back (default `true`), so a
    /// page that slid in from the right slides back out to the right.
    #[cfg(feature = "transition")]
    pub const fn set_reverse_transitions_on_back(&mut self, reverse: bool) {
        self.reverse_transitions_on_back = reverse;
    }

    /// Whether the last navigation went back and transitions should be mirrored.
    #[cfg(feature = "transition")]
    #[must_use]
    pub fn is_navigating_back(&self) -> bool {
        self.reverse_transitions_on_back
            && self
                .last_change
                .as_ref()
                .is_some_and(|event| event.direction == crate::NavigationDirection::Back)
    }

    /// Check if there's a transition override set for the next navigation.
    #[cfg(feature = "transition")]
    #[must_use]
    pub fn has_next_transition(&self) -> bool {
        RefCell::borrow(&self.transitions).pending.is_some()
    }

    /// Clear transition override.
    #[cfg(feature = "transition")]
    pub fn clear_next_transition(&mut self) {
        let mut slot = RefCell::borrow_mut(&self.transitions);
        slot.pending = None;
        slot.active_for_change = None;
    }

    /// Navigate with a specific transition.
    #[cfg(feature = "transition")]
    pub fn push_with_transition(
        &mut self,
        path: String,
        transition: Transition,
        cx: &App,
    ) -> NavigationResult {
        self.set_next_transition(transition);
        self.push(path, cx)
    }

    /// Replace with a specific transition.
    #[cfg(feature = "transition")]
    pub fn replace_with_transition(
        &mut self,
        path: String,
        transition: Transition,
        cx: &App,
    ) -> NavigationResult {
        self.set_next_transition(transition);
        self.replace(path, cx)
    }
}

impl Default for GlobalRouter {
    fn default() -> Self {
        Self {
            window_id: None,
            state: RouterState::new(),
            match_stack: MatchStack::new(),
            #[cfg(feature = "transition")]
            previous_stack: None,
            #[cfg(feature = "transition")]
            previous_exit_views: HashMap::new(),
            named_routes: NamedRouteRegistry::new(),
            #[cfg(feature = "transition")]
            transitions: Rc::new(RefCell::new(TransitionSlot::default())),
            component_cache: Rc::new(RefCell::new(ComponentCacheStore::new(
                DEFAULT_COMPONENT_CACHE_CAPACITY,
            ))),
            error_handlers: ErrorHandlers::new(),
            default_page_theme: crate::widgets::DefaultPageTheme::default(),
            pending: None,
            nav_seq: 0,
            change_seq: 0,
            last_change: None,
            #[cfg(feature = "transition")]
            reverse_transitions_on_back: true,
        }
    }
}

impl Global for GlobalRouter {}

/// Registry holding independent per-window [`GlobalRouter`] instances, keyed by
/// [`WindowId`].
#[derive(Default)]
pub(crate) struct WindowRouters {
    routers: HashMap<WindowId, GlobalRouter>,
}

impl WindowRouters {
    pub(crate) fn get(&self, window_id: WindowId) -> Option<&GlobalRouter> {
        self.routers.get(&window_id)
    }

    fn get_mut(&mut self, window_id: WindowId) -> Option<&mut GlobalRouter> {
        self.routers.get_mut(&window_id)
    }
}

impl Global for WindowRouters {}

/// Identifies whether a navigation/render operation targets the process-wide
/// [`GlobalRouter`] or a window-scoped router inside [`WindowRouters`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RouterScope {
    Global,
    Window(WindowId),
}

fn resolve_scope(cx: &App, window_id: WindowId) -> RouterScope {
    if cx
        .try_global::<WindowRouters>()
        .is_some_and(|wr| wr.routers.contains_key(&window_id))
    {
        RouterScope::Window(window_id)
    } else {
        RouterScope::Global
    }
}

fn with_scope_router<R>(
    cx: &App,
    scope: RouterScope,
    f: impl FnOnce(&GlobalRouter) -> R,
) -> Option<R> {
    match scope {
        RouterScope::Global => cx.try_global::<GlobalRouter>().map(f),
        RouterScope::Window(wid) => cx
            .try_global::<WindowRouters>()
            .and_then(|wr| wr.get(wid))
            .map(f),
    }
}

fn update_scope_router<R>(
    cx: &mut App,
    scope: RouterScope,
    f: impl FnOnce(&mut GlobalRouter) -> R,
) -> Option<R> {
    match scope {
        RouterScope::Global => {
            cx.try_global::<GlobalRouter>()?;
            Some(cx.update_global::<GlobalRouter, _>(|router, _| f(router)))
        }
        RouterScope::Window(wid) => {
            if !cx
                .try_global::<WindowRouters>()
                .is_some_and(|wr| wr.routers.contains_key(&wid))
            {
                return None;
            }
            cx.update_global::<WindowRouters, _>(|wr, _| wr.get_mut(wid).map(f))
        }
    }
}

// ============================================================================
// Navigation operation type
// ============================================================================

/// Internal enum for the kind of navigation to perform after pipeline checks.
#[derive(Debug, Clone, Copy)]
enum NavigateOp {
    Push,
    Replace,
    Back,
    Forward,
}

/// A navigation request as it moves through the pipeline.
#[derive(Debug, Clone)]
struct NavIntent {
    path: String,
    op: NavigateOp,
    state: Option<HistoryState>,
    /// Set when resuming after async guards, so they are not run again.
    resumed: bool,
}

impl NavIntent {
    const fn new(path: String, op: NavigateOp) -> Self {
        Self {
            path,
            op,
            state: None,
            resumed: false,
        }
    }

    /// The intent to follow when a guard or hook redirects to `to`.
    ///
    /// A replace stays a replace (so the redirect doesn't add a history entry);
    /// push, back and forward become a push of the redirect target.
    const fn redirect(&self, to: String) -> Self {
        let op = match self.op {
            NavigateOp::Replace => NavigateOp::Replace,
            NavigateOp::Push | NavigateOp::Back | NavigateOp::Forward => NavigateOp::Push,
        };
        Self::new(to, op)
    }
}

#[cfg(feature = "guard")]
struct PendingAsyncWork {
    first_future: crate::guards::GuardFuture,
    remaining_guards: Vec<(Arc<Route>, usize)>,
    request: NavigationRequest,
}

/// A navigation waiting on async guards.
#[derive(Clone)]
struct PendingNavigation {
    id: u64,
    intent: NavIntent,
    redirect_depth: usize,
    #[cfg(feature = "guard")]
    work: Rc<RefCell<Option<PendingAsyncWork>>>,
    task: Rc<RefCell<Option<gpui::Task<()>>>>,
}

/// Lightweight delta restored when an `on_enter` hook denies or redirects.
struct NavigationRollback {
    history: crate::history::HistoryUndo,
    match_stack: MatchStack,
    #[cfg(feature = "transition")]
    previous_stack: Option<MatchStack>,
    #[cfg(feature = "transition")]
    previous_exit_views: HashMap<usize, AnyView>,
}

/// One-shot transition override tied to `change_seq` so outlets read it without
/// `update_global` and without stealing it from nested/sibling outlets.
#[cfg(feature = "transition")]
#[derive(Default)]
struct TransitionSlot {
    pending: Option<Transition>,
    active_for_change: Option<(u64, Transition)>,
}

/// Key for cached component views, partitioned by `Option<WindowId>` so two
/// windows never share window-bound entities or `FocusHandle`s.
type ComponentCacheKey = (Option<WindowId>, String);

/// Interior-mutable O(1) LRU component cache store.
struct ComponentCacheStore {
    entries: HashMap<ComponentCacheKey, CachedComponent>,
    capacity: usize,
    lru: ComponentLru,
}

impl ComponentCacheStore {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity: capacity.max(1),
            lru: ComponentLru::default(),
        }
    }

    fn get(&mut self, window_id: Option<WindowId>, key: &str) -> Option<AnyView> {
        let lookup = (window_id, key.to_string());
        let cached = self.entries.get(&lookup)?;
        let slot = cached.slot;
        let view = cached.view.clone();
        self.lru.touch(slot);
        Some(view)
    }

    fn peek_for_window(&self, window_id: Option<WindowId>, key: &str) -> Option<AnyView> {
        if let Some(cached) = self.entries.get(&(window_id, key.to_string())) {
            return Some(cached.view.clone());
        }
        if window_id.is_none() {
            return self
                .entries
                .iter()
                .find(|((_, k), _)| k == key)
                .map(|(_, cached)| cached.view.clone());
        }
        None
    }

    fn insert(
        &mut self,
        window_id: Option<WindowId>,
        route_id: Option<u64>,
        route_path: Option<String>,
        key: String,
        view: AnyView,
    ) {
        let full_key = (window_id, key);
        if let Some(existing) = self.entries.get_mut(&full_key) {
            existing.view = view;
            if route_id.is_some() {
                existing.route_id = route_id;
            }
            if route_path.is_some() {
                existing.route_path = route_path;
            }
            let slot = existing.slot;
            self.lru.touch(slot);
            return;
        }

        let cap = self.capacity.max(1);
        while self.entries.len() >= cap {
            let Some(oldest) = self.lru.pop_lru() else {
                break;
            };
            trace_log!("Evicting cached component '{:?}'", oldest);
            self.entries.remove(&oldest);
        }

        let slot = self.lru.push_mru(full_key.clone());
        self.entries.insert(
            full_key,
            CachedComponent {
                view,
                slot,
                route_id,
                route_path,
            },
        );
    }

    fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity.max(1);
        while self.entries.len() > self.capacity {
            let Some(oldest) = self.lru.pop_lru() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn evict_route(&mut self, route_id: u64) -> usize {
        let keys: Vec<(ComponentCacheKey, usize)> = self
            .entries
            .iter()
            .filter(|(_, cached)| cached.route_id == Some(route_id))
            .map(|(k, cached)| (k.clone(), cached.slot))
            .collect();
        let dropped = keys.len();
        for (key, slot) in keys {
            self.entries.remove(&key);
            self.lru.remove(slot);
        }
        dropped
    }

    fn evict_by_path(&mut self, route_path: &str) -> usize {
        let prefix = component_key_prefix(route_path);
        let keys: Vec<(ComponentCacheKey, usize)> = self
            .entries
            .iter()
            .filter(|((_, key), cached)| {
                cached.route_path.as_deref() == Some(route_path) || key.starts_with(&prefix)
            })
            .map(|(k, cached)| (k.clone(), cached.slot))
            .collect();
        let dropped = keys.len();
        for (key, slot) in keys {
            self.entries.remove(&key);
            self.lru.remove(slot);
        }
        dropped
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
    }
}

/// A cached component view plus its O(1) LRU slot and route ownership metadata.
#[derive(Clone)]
struct CachedComponent {
    view: AnyView,
    slot: usize,
    route_id: Option<u64>,
    route_path: Option<String>,
}

/// Node in the arena-backed doubly-linked list tracking component cache recency.
#[derive(Clone)]
struct LruNode {
    key: ComponentCacheKey,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) doubly-linked-list LRU order tracker (safe Rust, zero `unsafe`).
#[derive(Clone, Default)]
struct ComponentLru {
    nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl ComponentLru {
    fn push_mru(&mut self, key: ComponentCacheKey) -> usize {
        let node = LruNode {
            key,
            prev: None,
            next: self.head,
        };
        let slot = if let Some(reused) = self.free.pop() {
            self.nodes[reused] = Some(node);
            reused
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(node));
            idx
        };
        if let Some(old_head) = self.head {
            if let Some(head_node) = self.nodes[old_head].as_mut() {
                head_node.prev = Some(slot);
            }
        } else {
            self.tail = Some(slot);
        }
        self.head = Some(slot);
        slot
    }

    fn touch(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        let (prev, next) = match self.nodes.get(slot).and_then(Option::as_ref) {
            Some(node) => (node.prev, node.next),
            None => return,
        };
        if let Some(p) = prev {
            if let Some(p_node) = self.nodes[p].as_mut() {
                p_node.next = next;
            }
        }
        if let Some(n) = next {
            if let Some(n_node) = self.nodes[n].as_mut() {
                n_node.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(old_head) = self.head {
            if let Some(h_node) = self.nodes[old_head].as_mut() {
                h_node.prev = Some(slot);
            }
        }
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = self.head;
        }
        self.head = Some(slot);
        if self.tail.is_none() {
            self.tail = Some(slot);
        }
    }

    fn remove(&mut self, slot: usize) -> Option<ComponentCacheKey> {
        let node = self.nodes.get_mut(slot)?.take()?;
        if let Some(p) = node.prev {
            if let Some(p_node) = self.nodes[p].as_mut() {
                p_node.next = node.next;
            }
        } else {
            self.head = node.next;
        }
        if let Some(n) = node.next {
            if let Some(n_node) = self.nodes[n].as_mut() {
                n_node.prev = node.prev;
            }
        } else {
            self.tail = node.prev;
        }
        self.free.push(slot);
        Some(node.key)
    }

    fn pop_lru(&mut self) -> Option<ComponentCacheKey> {
        let tail = self.tail?;
        self.remove(tail)
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.free.clear();
        self.head = None;
        self.tail = None;
    }
}

/// Log a warning when `route` (or one of its children) can never match
/// because an earlier sibling's pattern already covers it.
fn warn_shadowed(siblings: &[Arc<Route>], route: &Route) {
    for earlier in siblings {
        if crate::matcher::shadows(&earlier.config.path, &route.config.path) {
            warn_log!(
                "Route '{}' is unreachable: the earlier route '{}' matches every path it does. \
                 Register the more specific route first.",
                route.config.path,
                earlier.config.path
            );
        }
    }
    for (i, child) in route.children.iter().enumerate() {
        warn_shadowed(&route.children[..i], child);
    }
}

/// Number of leading levels two match stacks share (same route, same params).
fn common_prefix_len(current: &MatchStack, target: &MatchStack) -> usize {
    current
        .entries()
        .iter()
        .zip(target.entries())
        .take_while(|(a, b)| Arc::ptr_eq(&a.route, &b.route) && a.params == b.params)
        .count()
}

/// Cache-key prefix of every component view created for `route_path`.
fn component_key_prefix(route_path: &str) -> String {
    format!("route:{route_path}:")
}

// ============================================================================
// UseRouter trait
// ============================================================================

/// Trait for accessing the global router from context.
pub trait UseRouter {
    /// Get reference to global router.
    fn router(&self) -> &GlobalRouter;

    /// Update global router.
    fn update_router<F, R>(&mut self, f: F) -> R
    where
        F: FnOnce(&mut GlobalRouter, &mut App) -> R;
}

impl UseRouter for App {
    fn router(&self) -> &GlobalRouter {
        self.global::<GlobalRouter>()
    }

    fn update_router<F, R>(&mut self, f: F) -> R
    where
        F: FnOnce(&mut GlobalRouter, &mut Self) -> R,
    {
        self.update_global(f)
    }
}

// ============================================================================
// init_router
// ============================================================================

/// Initialize global router with routes.
///
/// # Example
///
/// ```ignore
/// use gpui_navigator::{init_router, Route};
///
/// init_router(cx, |router| {
///     router.add_route(Route::new("/", |_, _cx, _params| gpui::div()));
///     router.add_route(Route::new("/users/:id", |_, _cx, _params| gpui::div()));
/// });
/// ```
pub fn init_router<F>(cx: &mut App, configure: F)
where
    F: FnOnce(&mut GlobalRouter),
{
    let mut router = GlobalRouter::new();
    configure(&mut router);
    cx.set_global(router);
}

/// Initialize an isolated router for a specific GPUI [`Window`].
///
/// Each window initialized via `init_window_router` gets its own independent
/// history, match stack, pending async navigation, transition state, and
/// component cache. Widgets rendered inside `window` (`RouterView`,
/// `RouterOutlet`, `render_router_outlet`, `Route::component*`,
/// `with_mouse_navigation`) automatically resolve to this window's router.
pub fn init_window_router<F>(window: &Window, cx: &mut App, configure: F)
where
    F: FnOnce(&mut GlobalRouter),
{
    init_router_for_window(window.window_handle().window_id(), cx, configure);
}

/// Initialize an isolated router for a specific [`WindowId`].
pub fn init_router_for_window<F>(window_id: WindowId, cx: &mut App, configure: F)
where
    F: FnOnce(&mut GlobalRouter),
{
    let mut router = GlobalRouter::new_for_window(window_id);
    configure(&mut router);
    if !cx.has_global::<WindowRouters>() {
        cx.set_global(WindowRouters::default());
    }
    cx.update_global::<WindowRouters, _>(|wr, _| {
        wr.routers.insert(window_id, router);
    });
}

/// Remove the window-scoped router and clean up tracked routed views and
/// outlet depth state for a closed window.
pub fn remove_window_router(window_id: WindowId, cx: &mut App) -> Option<GlobalRouter> {
    crate::resolve::clear_window_outlet_depth(window_id);
    ROUTED_VIEWS.with(|map| {
        map.borrow_mut().remove(&RouterScope::Window(window_id));
    });
    if !cx.has_global::<WindowRouters>() {
        return None;
    }
    cx.update_global::<WindowRouters, _>(|wr, _| wr.routers.remove(&window_id))
}

/// Non-panicking lookup of the process-wide [`GlobalRouter`].
#[must_use]
pub fn try_router(cx: &App) -> Option<&GlobalRouter> {
    cx.try_global::<GlobalRouter>()
}

/// Non-panicking lookup of the router active for `window_id`: returns that
/// window's isolated router if initialized via [`init_window_router`], or
/// falls back to the process-wide [`GlobalRouter`].
#[must_use]
pub fn try_router_for_window(cx: &App, window_id: WindowId) -> Option<&GlobalRouter> {
    if let Some(router) = cx
        .try_global::<WindowRouters>()
        .and_then(|wr| wr.get(window_id))
    {
        return Some(router);
    }
    cx.try_global::<GlobalRouter>()
}

/// Navigate to a path using the global router and refresh routed views.
pub fn navigate(cx: &mut App, path: impl Into<String>) {
    let _ = drive_navigation_intent(cx, NavIntent::new(path.into(), NavigateOp::Push));
}

/// Return the current path from the global router.
pub fn current_path(cx: &App) -> String {
    cx.try_global::<GlobalRouter>()
        .map_or_else(String::new, |r| r.current_path().to_string())
}

// ============================================================================
// NavigatorHandle & WindowNavigatorHandle
// ============================================================================

/// Handle returned by [`Navigator::of`] for fluent chained navigation.
///
/// Each method consumes and returns `self`, allowing patterns like:
///
/// ```ignore
/// Navigator::of(cx)
///     .push("/users")
///     .push("/users/42");
/// ```
#[must_use]
pub struct NavigatorHandle<'a, C: BorrowAppContext> {
    cx: &'a mut C,
}

impl<C: BorrowAppContext + BorrowMut<App>> NavigatorHandle<'_, C> {
    /// Navigate to a new path.
    pub fn push(self, route: impl IntoRoute) -> Self {
        Navigator::push(self.cx, route);
        self
    }

    /// Replace current path without adding to history.
    pub fn replace(self, route: impl IntoRoute) -> Self {
        Navigator::replace(self.cx, route);
        self
    }

    /// Go back to the previous route.
    pub fn pop(self) -> Self {
        Navigator::back(self.cx);
        self
    }

    /// Go forward in history.
    pub fn forward(self) -> Self {
        Navigator::forward(self.cx);
        self
    }
}

/// Handle returned by [`Navigator::of_window`] for fluent window-scoped navigation.
#[must_use]
pub struct WindowNavigatorHandle<'a, C: BorrowAppContext> {
    window_id: WindowId,
    cx: &'a mut C,
}

impl<C: BorrowAppContext + BorrowMut<App>> WindowNavigatorHandle<'_, C> {
    /// Navigate to a new path in this window.
    pub fn push(self, route: impl IntoRoute) -> Self {
        Navigator::push_for_window(self.window_id, self.cx, route);
        self
    }

    /// Replace current path without adding to history in this window.
    pub fn replace(self, route: impl IntoRoute) -> Self {
        Navigator::replace_for_window(self.window_id, self.cx, route);
        self
    }

    /// Go back to the previous route in this window.
    pub fn pop(self) -> Self {
        Navigator::back_for_window(self.window_id, self.cx);
        self
    }

    /// Go forward in history in this window.
    pub fn forward(self) -> Self {
        Navigator::forward_for_window(self.window_id, self.cx);
        self
    }
}

// ============================================================================
// Navigator
// ============================================================================

/// Navigation API for convenient route navigation.
///
/// Provides static methods for navigation operations:
/// - `Navigator::push(cx, "/path")` — Navigate to a new page
/// - `Navigator::pop(cx)` — Go back to previous page
/// - `Navigator::replace(cx, "/path")` — Replace current page
///
/// All navigation methods run the full pipeline (guards, middleware).
///
/// # Example
///
/// ```ignore
/// use gpui_navigator::Navigator;
///
/// Navigator::push(cx, "/users/123");
/// Navigator::pop(cx);
/// Navigator::replace(cx, "/login");
/// ```
pub struct Navigator;

impl Navigator {
    /// Get a [`NavigatorHandle`] for chained navigation calls.
    pub const fn of<C: BorrowAppContext + BorrowMut<App>>(cx: &mut C) -> NavigatorHandle<'_, C> {
        NavigatorHandle { cx }
    }

    /// Get a [`WindowNavigatorHandle`] for chained navigation calls targeting `window_id`.
    pub const fn of_window<C: BorrowAppContext + BorrowMut<App>>(
        window_id: WindowId,
        cx: &mut C,
    ) -> WindowNavigatorHandle<'_, C> {
        WindowNavigatorHandle { window_id, cx }
    }

    /// Non-panicking lookup of the current path on the global router.
    #[must_use]
    pub fn try_current_path(cx: &App) -> Option<String> {
        cx.try_global::<GlobalRouter>()
            .map(|r| r.current_path().to_string())
    }

    /// Navigate to a new path in `window` (using its window-scoped router if
    /// initialized, otherwise falling back to the global router).
    pub fn push_in(
        window: &Window,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) {
        let _ = Self::try_push_for_window(window.window_handle().window_id(), cx, route);
    }

    /// Navigate to a new path in `window` and return the pipeline's [`NavigationResult`].
    pub fn try_push_in(
        window: &Window,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) -> NavigationResult {
        Self::try_push_for_window(window.window_handle().window_id(), cx, route)
    }

    /// Navigate to a new path in the router for `window_id`.
    pub fn push_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) {
        let _ = Self::try_push_for_window(window_id, cx, route);
    }

    /// Navigate to a new path in the router for `window_id` and return the pipeline result.
    pub fn try_push_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) -> NavigationResult {
        let app = cx.borrow_mut();
        let scope = resolve_scope(app, window_id);
        let descriptor = route.into_route();
        drive_navigation_intent_for(app, scope, NavIntent::new(descriptor.path, NavigateOp::Push), 0)
    }

    /// Replace the current path in `window`.
    pub fn replace_in(
        window: &Window,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) {
        let _ = Self::try_replace_for_window(window.window_handle().window_id(), cx, route);
    }

    /// Replace the current path in `window` and return the pipeline's [`NavigationResult`].
    pub fn try_replace_in(
        window: &Window,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) -> NavigationResult {
        Self::try_replace_for_window(window.window_handle().window_id(), cx, route)
    }

    /// Replace the current path in the router for `window_id`.
    pub fn replace_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) {
        let _ = Self::try_replace_for_window(window_id, cx, route);
    }

    /// Replace the current path in the router for `window_id` and return the pipeline result.
    pub fn try_replace_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) -> NavigationResult {
        let app = cx.borrow_mut();
        let scope = resolve_scope(app, window_id);
        let descriptor = route.into_route();
        drive_navigation_intent_for(
            app,
            scope,
            NavIntent::new(descriptor.path, NavigateOp::Replace),
            0,
        )
    }

    /// Go back in `window`'s history.
    pub fn back_in(window: &Window, cx: &mut (impl BorrowAppContext + BorrowMut<App>)) {
        let _ = Self::try_back_for_window(window.window_handle().window_id(), cx);
    }

    /// Alias for [`back_in`](Self::back_in).
    pub fn pop_in(window: &Window, cx: &mut (impl BorrowAppContext + BorrowMut<App>)) {
        Self::back_in(window, cx);
    }

    /// Go back in `window`'s history and return the result, or `None` at start of history.
    pub fn try_back_in(
        window: &Window,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) -> Option<NavigationResult> {
        Self::try_back_for_window(window.window_handle().window_id(), cx)
    }

    /// Go back in the history of `window_id`.
    pub fn back_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) {
        let _ = Self::try_back_for_window(window_id, cx);
    }

    /// Go back in the history of `window_id` and return the result, or `None` at start of history.
    pub fn try_back_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) -> Option<NavigationResult> {
        let app = cx.borrow_mut();
        let scope = resolve_scope(app, window_id);
        let target = with_scope_router(app, scope, |r| {
            r.state.peek_back_path().map(str::to_string)
        })??;
        Some(drive_navigation_intent_for(
            app,
            scope,
            NavIntent::new(target, NavigateOp::Back),
            0,
        ))
    }

    /// Go forward in `window`'s history.
    pub fn forward_in(window: &Window, cx: &mut (impl BorrowAppContext + BorrowMut<App>)) {
        let _ = Self::try_forward_for_window(window.window_handle().window_id(), cx);
    }

    /// Go forward in `window`'s history and return the result, or `None` at end of history.
    pub fn try_forward_in(
        window: &Window,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) -> Option<NavigationResult> {
        Self::try_forward_for_window(window.window_handle().window_id(), cx)
    }

    /// Go forward in the history of `window_id`.
    pub fn forward_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) {
        let _ = Self::try_forward_for_window(window_id, cx);
    }

    /// Go forward in the history of `window_id` and return the result, or `None` at end of history.
    pub fn try_forward_for_window(
        window_id: WindowId,
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) -> Option<NavigationResult> {
        let app = cx.borrow_mut();
        let scope = resolve_scope(app, window_id);
        let target = with_scope_router(app, scope, |r| {
            r.state.peek_forward_path().map(str::to_string)
        })??;
        Some(drive_navigation_intent_for(
            app,
            scope,
            NavIntent::new(target, NavigateOp::Forward),
            0,
        ))
    }

    /// Return the current path for `window` (non-panicking).
    #[must_use]
    pub fn current_path_in(window: &Window, cx: &App) -> Option<String> {
        Self::current_path_for_window(window.window_handle().window_id(), cx)
    }

    /// Return the current path for `window_id` (non-panicking).
    #[must_use]
    pub fn current_path_for_window(window_id: WindowId, cx: &App) -> Option<String> {
        try_router_for_window(cx, window_id).map(|r| r.current_path().to_string())
    }

    /// Return the current route params for `window_id`.
    #[must_use]
    pub fn params_for_window(window_id: WindowId, cx: &App) -> RouteParams {
        try_router_for_window(cx, window_id)
            .map(|r| r.match_stack().params())
            .unwrap_or_default()
    }

    /// Return the current query params for `window_id`.
    #[must_use]
    pub fn query_for_window(window_id: WindowId, cx: &App) -> QueryParams {
        try_router_for_window(cx, window_id)
            .map(GlobalRouter::current_query)
            .unwrap_or_default()
    }

    /// Return whether `window_id`'s history can go back.
    #[must_use]
    pub fn can_go_back_for_window(window_id: WindowId, cx: &App) -> bool {
        try_router_for_window(cx, window_id).is_some_and(GlobalRouter::can_go_back)
    }

    /// Return whether `window_id`'s history can go forward.
    #[must_use]
    pub fn can_go_forward_for_window(window_id: WindowId, cx: &App) -> bool {
        try_router_for_window(cx, window_id).is_some_and(GlobalRouter::can_go_forward)
    }

    /// Return whether `window_id`'s router has a pending async navigation.
    #[must_use]
    pub fn is_pending_for_window(window_id: WindowId, cx: &App) -> bool {
        try_router_for_window(cx, window_id).is_some_and(GlobalRouter::is_pending)
    }

    /// Navigate to a new path.
    ///
    /// Use [`try_push`](Self::try_push) to learn whether a guard blocked it.
    pub fn push(cx: &mut (impl BorrowAppContext + BorrowMut<App>), route: impl IntoRoute) {
        let _ = Self::try_push(cx, route);
    }

    /// Navigate to a new path and return the pipeline's [`NavigationResult`].
    ///
    /// The result is [`NavigationResult::Pending`] while async guards run;
    /// the navigation then completes (or is blocked) on its own.
    pub fn try_push(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) -> NavigationResult {
        let descriptor = route.into_route();
        debug_log!("Navigator::push: pushing path '{}'", descriptor.path);
        drive_navigation_intent(cx.borrow_mut(), NavIntent::new(descriptor.path, NavigateOp::Push))
    }

    /// Replace current path without adding to history.
    pub fn replace(cx: &mut (impl BorrowAppContext + BorrowMut<App>), route: impl IntoRoute) {
        let _ = Self::try_replace(cx, route);
    }

    /// Replace the current path and return the pipeline's [`NavigationResult`].
    pub fn try_replace(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
    ) -> NavigationResult {
        let descriptor = route.into_route();
        drive_navigation_intent(
            cx.borrow_mut(),
            NavIntent::new(descriptor.path, NavigateOp::Replace),
        )
    }

    /// Push a new path with associated [`HistoryState`] data.
    pub fn push_with_state(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
        state: HistoryState,
    ) {
        let descriptor = route.into_route();
        let mut intent = NavIntent::new(descriptor.path, NavigateOp::Push);
        intent.state = Some(state);
        let _ = drive_navigation_intent(cx.borrow_mut(), intent);
    }

    /// Replace current path with associated [`HistoryState`] data.
    pub fn replace_with_state(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
        state: HistoryState,
    ) {
        let descriptor = route.into_route();
        let mut intent = NavIntent::new(descriptor.path, NavigateOp::Replace);
        intent.state = Some(state);
        let _ = drive_navigation_intent(cx.borrow_mut(), intent);
    }

    /// Return the current [`HistoryEntry`] (path + optional state).
    pub fn current_entry(cx: &App) -> HistoryEntry {
        cx.global::<GlobalRouter>().current_entry().clone()
    }

    /// Go back to the previous route.
    pub fn pop(cx: &mut (impl BorrowAppContext + BorrowMut<App>)) {
        let _ = Self::try_back(cx);
    }

    /// Alias for [`pop`](Navigator::pop).
    pub fn back(cx: &mut (impl BorrowAppContext + BorrowMut<App>)) {
        Self::pop(cx);
    }

    /// Go back and return the pipeline's result, or `None` at the start of history.
    pub fn try_back(cx: &mut (impl BorrowAppContext + BorrowMut<App>)) -> Option<NavigationResult> {
        let app = cx.borrow_mut();
        let target = app
            .try_global::<GlobalRouter>()?
            .state
            .peek_back_path()?
            .to_string();
        Some(drive_navigation_intent(
            app,
            NavIntent::new(target, NavigateOp::Back),
        ))
    }

    /// Go forward in history.
    pub fn forward(cx: &mut (impl BorrowAppContext + BorrowMut<App>)) {
        let _ = Self::try_forward(cx);
    }

    /// Go forward and return the pipeline's result, or `None` at the end of history.
    pub fn try_forward(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
    ) -> Option<NavigationResult> {
        let app = cx.borrow_mut();
        let target = app
            .try_global::<GlobalRouter>()?
            .state
            .peek_forward_path()?
            .to_string();
        Some(drive_navigation_intent(
            app,
            NavIntent::new(target, NavigateOp::Forward),
        ))
    }

    /// Get current path (including any query string).
    pub fn current_path(cx: &App) -> String {
        cx.global::<GlobalRouter>().current_path().to_string()
    }

    /// Query parameters of the current location (`/users?page=2` → `page=2`).
    pub fn query(cx: &App) -> QueryParams {
        cx.global::<GlobalRouter>().current_query()
    }

    /// Route parameters of the deepest matched route.
    pub fn params(cx: &App) -> RouteParams {
        cx.global::<GlobalRouter>().match_stack().params()
    }

    /// Return `true` while a navigation waits on async guards.
    pub fn is_pending(cx: &App) -> bool {
        cx.global::<GlobalRouter>().is_pending()
    }

    /// Check if can go back.
    pub fn can_pop(cx: &App) -> bool {
        cx.global::<GlobalRouter>().can_go_back()
    }

    /// Alias for [`can_pop`](Navigator::can_pop).
    pub fn can_go_back(cx: &App) -> bool {
        Self::can_pop(cx)
    }

    /// Check if can go forward.
    pub fn can_go_forward(cx: &App) -> bool {
        cx.global::<GlobalRouter>().can_go_forward()
    }

    /// Navigate to a named route with parameters.
    pub fn push_named(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        name: &str,
        params: &RouteParams,
    ) {
        let _ = Self::try_push_named(cx, name, params);
    }

    /// Navigate to a named route and return the pipeline's result, or `None`
    /// if the name is unknown or a parameter is missing.
    pub fn try_push_named(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        name: &str,
        params: &RouteParams,
    ) -> Option<NavigationResult> {
        let app = cx.borrow_mut();
        let url = app.global::<GlobalRouter>().url_for(name, params)?;
        debug_log!("Named route '{}' resolved to '{}'", name, url);
        Some(drive_navigation_intent(
            app,
            NavIntent::new(url, NavigateOp::Push),
        ))
    }

    /// Generate URL for a named route.
    pub fn url_for(cx: &App, name: &str, params: &RouteParams) -> Option<String> {
        cx.global::<GlobalRouter>().url_for(name, params)
    }

    /// Set transition for the next navigation.
    #[cfg(feature = "transition")]
    pub fn set_next_transition(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        transition: Transition,
    ) {
        cx.borrow_mut()
            .global::<GlobalRouter>()
            .set_pending_transition(transition);
    }

    /// Navigate with a specific transition.
    #[cfg(feature = "transition")]
    pub fn push_with_transition(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
        transition: Transition,
    ) {
        let descriptor = route.into_route();
        let app = cx.borrow_mut();
        app.global::<GlobalRouter>()
            .set_pending_transition(transition);
        let _ = drive_navigation_intent(app, NavIntent::new(descriptor.path, NavigateOp::Push));
    }

    /// Replace with a specific transition.
    #[cfg(feature = "transition")]
    pub fn replace_with_transition(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        route: impl IntoRoute,
        transition: Transition,
    ) {
        let descriptor = route.into_route();
        let app = cx.borrow_mut();
        app.global::<GlobalRouter>()
            .set_pending_transition(transition);
        let _ = drive_navigation_intent(app, NavIntent::new(descriptor.path, NavigateOp::Replace));
    }

    /// Push named route with a specific transition.
    #[cfg(feature = "transition")]
    pub fn push_named_with_transition(
        cx: &mut (impl BorrowAppContext + BorrowMut<App>),
        name: &str,
        params: &RouteParams,
        transition: Transition,
    ) {
        let app = cx.borrow_mut();
        let Some(url) = app.global::<GlobalRouter>().url_for(name, params) else {
            return;
        };
        app.global::<GlobalRouter>()
            .set_pending_transition(transition);
        let _ = drive_navigation_intent(app, NavIntent::new(url, NavigateOp::Push));
    }
}

// ============================================================================
// Navigation driver
// ============================================================================

/// Drive a navigation intent without holding `update_global::<GlobalRouter>`
/// across user callbacks (guards, lifecycle hooks, middleware), so callbacks
/// can freely read `Navigator::current_path(cx)` / `cx.global::<GlobalRouter>()`
/// without panicking. Also skips `update_global` and `redraw_routed_views` when
/// navigation is blocked without mutating state.
#[allow(clippy::too_many_lines)]
fn drive_navigation_intent(cx: &mut App, intent: NavIntent) -> NavigationResult {
    drive_navigation_intent_for(cx, RouterScope::Global, intent, 0)
}

fn reenter_exited(already_exited: &mut Vec<Arc<Route>>, cx: &App, to: &str, from: &str) {
    if already_exited.is_empty() {
        return;
    }
    let req = NavigationRequest::with_from(to.to_string(), from.to_string());
    for route in already_exited.drain(..).rev() {
        if let Some(ref lifecycle) = route.lifecycle {
            let _ = lifecycle.on_enter(cx, &req);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn drive_navigation_intent_for(
    cx: &mut App,
    scope: RouterScope,
    mut intent: NavIntent,
    mut redirect_depth: usize,
) -> NavigationResult {
    let mut already_exited: Vec<Arc<Route>> = Vec::new();
    loop {
        let path = intent.path.clone();
        if redirect_depth >= MAX_REDIRECT_DEPTH {
            #[cfg(feature = "transition")]
            let _ = with_scope_router(cx, scope, GlobalRouter::clear_pending_transition);
            let current = with_scope_router(cx, scope, |r| r.current_path().to_string())
                .unwrap_or_default();
            reenter_exited(&mut already_exited, cx, &current, &path);
            error_log!(
                "Redirect loop detected (depth {}) navigating to '{}'",
                redirect_depth,
                path
            );
            return NavigationResult::Blocked {
                reason: format!("Redirect loop detected (depth {redirect_depth}): target '{path}'"),
                redirect: None,
            };
        }

        if !intent.resumed && with_scope_router(cx, scope, GlobalRouter::is_pending).unwrap_or(false)
        {
            let _ = update_scope_router(cx, scope, GlobalRouter::cancel_pending);
        }

        // Snapshot read-only inputs for this attempt, then drop the global borrow
        // before running any guard/lifecycle/middleware callbacks.
        let Some((from, target_stack, common, leaving)) = with_scope_router(cx, scope, |router| {
            let from = router.current_path().to_string();
            info_log!("Navigation {:?}: '{}' → '{}'", intent.op, from, path);
            let target_stack = resolve_match_stack(router.state.routes(), &path);
            let common = common_prefix_len(&router.match_stack, &target_stack);
            let leaving: Vec<(Arc<Route>, Option<AnyView>)> = router.match_stack.entries()[common..]
                .iter()
                .rev()
                .map(|entry| (Arc::clone(&entry.route), router.page_view(entry)))
                .collect();
            (from, target_stack, common, leaving)
        }) else {
            return NavigationResult::Blocked {
                reason: "Router is not initialized".to_string(),
                redirect: None,
            };
        };

        let request = NavigationRequest::with_from(path.clone(), from.clone())
            .with_params(target_stack.params());

        // Step 1: Sync + async guards (router is readable in `cx`)
        #[cfg(feature = "guard")]
        {
            match GlobalRouter::run_guards(&target_stack, cx, &request) {
                NavigationAction::Continue => {}
                NavigationAction::Deny { reason } => {
                    #[cfg(feature = "transition")]
                    let _ = with_scope_router(cx, scope, GlobalRouter::clear_pending_transition);
                    reenter_exited(&mut already_exited, cx, &from, &path);
                    warn_log!("Navigation to '{}' blocked: {}", path, reason);
                    return NavigationResult::Blocked {
                        reason,
                        redirect: None,
                    };
                }
                NavigationAction::Redirect { to, reason } => {
                    debug_log!(
                        "Guard redirecting from '{}' to '{}': {:?}",
                        path,
                        to,
                        reason
                    );
                    intent = intent.redirect(to);
                    redirect_depth += 1;
                    continue;
                }
            }

            if !intent.resumed {
                if let Some(work) = GlobalRouter::start_first_async_guard(&target_stack, cx, &request)
                {
                    debug_log!(
                        "Navigation to '{}' waits on async guard(s) ({} remaining after first)",
                        path,
                        work.remaining_guards.len()
                    );
                    let _ = update_scope_router(cx, scope, |router| {
                        router.nav_seq += 1;
                        router.pending = Some(PendingNavigation {
                            id: router.nav_seq,
                            intent,
                            redirect_depth,
                            work: Rc::new(RefCell::new(Some(work))),
                            task: Rc::new(RefCell::new(None)),
                        });
                    });
                    drive_pending_navigation_for(cx, scope);
                    redraw_routed_views_for(cx, scope);
                    return NavigationResult::Pending { path };
                }
            }
        }

        // Step 2: can_deactivate (leaf first, router readable)
        let mut deactivate_action = NavigationAction::Continue;
        for (route, page) in &leaving {
            if already_exited.iter().any(|r| r.id() == route.id()) {
                continue;
            }
            if let Some(ref lifecycle) = route.lifecycle {
                let action = lifecycle.can_deactivate_page(cx, page.as_ref());
                if !matches!(action, NavigationAction::Continue) {
                    deactivate_action = action;
                    break;
                }
            }
        }
        match deactivate_action {
            NavigationAction::Continue => {}
            NavigationAction::Deny { reason } => {
                #[cfg(feature = "transition")]
                let _ = with_scope_router(cx, scope, GlobalRouter::clear_pending_transition);
                reenter_exited(&mut already_exited, cx, &from, &path);
                warn_log!(
                    "Lifecycle can_deactivate blocked leaving '{}': {}",
                    from,
                    reason
                );
                return NavigationResult::Blocked {
                    reason,
                    redirect: None,
                };
            }
            NavigationAction::Redirect { to, .. } => {
                intent = intent.redirect(to);
                redirect_depth += 1;
                continue;
            }
        }

        // Step 3: on_exit (leaf first, router readable)
        let mut exit_action = NavigationAction::Continue;
        for (route, _) in &leaving {
            if already_exited.iter().any(|r| r.id() == route.id()) {
                continue;
            }
            if let Some(ref lifecycle) = route.lifecycle {
                let action = lifecycle.on_exit(cx);
                match action {
                    NavigationAction::Continue => already_exited.push(Arc::clone(route)),
                    NavigationAction::Redirect { .. } => {
                        already_exited.push(Arc::clone(route));
                        exit_action = action;
                        break;
                    }
                    other => {
                        exit_action = other;
                        break;
                    }
                }
            }
        }
        match exit_action {
            NavigationAction::Continue => {}
            NavigationAction::Deny { reason } => {
                #[cfg(feature = "transition")]
                let _ = with_scope_router(cx, scope, GlobalRouter::clear_pending_transition);
                reenter_exited(&mut already_exited, cx, &from, &path);
                warn_log!("Lifecycle on_exit blocked leaving '{}': {}", from, reason);
                return NavigationResult::Blocked {
                    reason,
                    redirect: None,
                };
            }
            NavigationAction::Redirect { to, .. } => {
                intent = intent.redirect(to);
                redirect_depth += 1;
                continue;
            }
        }

        // Step 4: before middleware (router readable)
        #[cfg(feature = "middleware")]
        GlobalRouter::run_middleware_before(&target_stack, cx, &request);

        // Step 5: Perform history + match_stack mutation inside a short update_global
        let entering_routes: Vec<Arc<Route>> = target_stack.entries()[common..]
            .iter()
            .map(|entry| Arc::clone(&entry.route))
            .collect();
        let entering_has_enter_hooks = entering_routes.iter().any(|route| {
            route
                .lifecycle
                .as_ref()
                .is_some_and(|lifecycle| lifecycle.has_enter_hook())
        });

        let Some(mutation) = update_scope_router(cx, scope, |router| {
            let release_after = router.departing_non_keep_alive(common);
            match router.perform_navigation_undoable(
                &intent,
                target_stack.clone(),
                entering_has_enter_hooks,
            ) {
                Ok((event, rollback)) => Ok((event, rollback, release_after)),
                Err(result) => Err(result),
            }
        }) else {
            return NavigationResult::Blocked {
                reason: "Router is not initialized".to_string(),
                redirect: None,
            };
        };
        let (event, rollback, release_after) = match mutation {
            Ok(ok) => ok,
            Err(result) => {
                #[cfg(feature = "middleware")]
                GlobalRouter::run_middleware_after(&target_stack, cx, &request);
                #[cfg(feature = "transition")]
                let _ = with_scope_router(cx, scope, GlobalRouter::clear_pending_transition);
                reenter_exited(&mut already_exited, cx, &from, &path);
                return result;
            }
        };

        // Step 6: on_enter (root first, router readable and already at new path)
        let mut entered_routes: Vec<Arc<Route>> = Vec::new();
        let mut enter_action = NavigationAction::Continue;
        for route in &entering_routes {
            if let Some(ref lifecycle) = route.lifecycle {
                let action = lifecycle.on_enter(cx, &request);
                match action {
                    NavigationAction::Continue => entered_routes.push(Arc::clone(route)),
                    other => {
                        enter_action = other;
                        break;
                    }
                }
            }
        }
        match enter_action {
            NavigationAction::Continue => {}
            NavigationAction::Deny { reason } => {
                warn_log!(
                    "Lifecycle on_enter denied entry to '{}': {}",
                    event.to,
                    reason
                );
                for route in entered_routes.iter().rev() {
                    if let Some(ref lifecycle) = route.lifecycle {
                        let _ = lifecycle.on_exit(cx);
                    }
                }
                let _ = update_scope_router(cx, scope, |router| {
                    #[cfg(feature = "transition")]
                    router.clear_pending_transition();
                    if let Some(rollback) = rollback {
                        router.apply_rollback(rollback);
                    }
                });
                reenter_exited(&mut already_exited, cx, &from, &event.to);
                #[cfg(feature = "middleware")]
                GlobalRouter::run_middleware_after(&target_stack, cx, &request);
                return NavigationResult::Blocked {
                    reason,
                    redirect: None,
                };
            }
            NavigationAction::Redirect { to, .. } => {
                for route in entered_routes.iter().rev() {
                    if let Some(ref lifecycle) = route.lifecycle {
                        let _ = lifecycle.on_exit(cx);
                    }
                }
                let _ = update_scope_router(cx, scope, |router| {
                    if let Some(rollback) = rollback {
                        router.apply_rollback(rollback);
                    }
                });
                #[cfg(feature = "middleware")]
                GlobalRouter::run_middleware_after(&target_stack, cx, &request);
                intent = intent.redirect(to);
                redirect_depth += 1;
                continue;
            }
        }

        // If a redirect landed back on routes that exited earlier in this chain, re-enter them.
        if !already_exited.is_empty() {
            let kept_ids: Vec<u64> = target_stack.entries()[..common]
                .iter()
                .map(|e| e.route.id())
                .collect();
            for route in already_exited.iter().rev() {
                if kept_ids.contains(&route.id()) {
                    if let Some(ref lifecycle) = route.lifecycle {
                        let _ = lifecycle.on_enter(cx, &request);
                    }
                }
            }
        }

        // Step 7: after middleware (router readable)
        #[cfg(feature = "middleware")]
        GlobalRouter::run_middleware_after(&target_stack, cx, &request);

        // Step 8: Finalize eviction, transition promotion, and change event
        let final_path = event.to.clone();
        let _ = update_scope_router(cx, scope, |router| {
            router.finalize_navigation(release_after, event);
        });
        redraw_routed_views_for(cx, scope);

        info_log!(
            "Navigation complete: '{}' (stack depth: {})",
            final_path,
            with_scope_router(cx, scope, |r| r.match_stack.len()).unwrap_or(0)
        );
        return NavigationResult::Success { path: final_path };
    }
}

thread_local! {
    /// The views that drew routed content since the last navigation, grouped by
    /// router scope so navigating Window A only notifies Window A's views.
    static ROUTED_VIEWS: RefCell<HashMap<RouterScope, std::collections::HashSet<gpui::EntityId>>> =
        RefCell::default();
}

/// Notes that the view `view` drew routed content for the global router, so
/// the next global navigation draws it again.
pub fn note_routed_view(view: gpui::EntityId) {
    ROUTED_VIEWS.with(|views| {
        views
            .borrow_mut()
            .entry(RouterScope::Global)
            .or_default()
            .insert(view);
    });
}

/// Notes that the view `view` drew routed content inside `window_id`, so the
/// next navigation affecting `window_id` draws it again without waking other windows.
pub fn note_routed_view_in(window_id: WindowId, view: gpui::EntityId) {
    ROUTED_VIEWS.with(|views| {
        views
            .borrow_mut()
            .entry(RouterScope::Window(window_id))
            .or_default()
            .insert(view);
    });
}

/// Draws what a navigation in `scope` changed without notifying unrelated windows.
fn redraw_routed_views_for(cx: &mut App, scope: RouterScope) {
    let to_notify: Vec<gpui::EntityId> = ROUTED_VIEWS.with(|views| {
        let mut map = views.borrow_mut();
        match scope {
            RouterScope::Window(wid) => map
                .remove(&RouterScope::Window(wid))
                .map(|set| set.into_iter().collect())
                .unwrap_or_default(),
            RouterScope::Global => {
                // Notify global-scoped views AND window views that do not have
                // an isolated window router (i.e., windows using GlobalRouter).
                let isolated: std::collections::HashSet<WindowId> = cx
                    .try_global::<WindowRouters>()
                    .map(|wr| wr.routers.keys().copied().collect())
                    .unwrap_or_default();
                let mut result = Vec::new();
                let keys: Vec<RouterScope> = map
                    .keys()
                    .copied()
                    .filter(|k| match k {
                        RouterScope::Global => true,
                        RouterScope::Window(wid) => !isolated.contains(wid),
                    })
                    .collect();
                for k in keys {
                    if let Some(set) = map.remove(&k) {
                        result.extend(set);
                    }
                }
                result
            }
        }
    });

    for view in to_notify {
        cx.notify(view);
    }
}

/// Spawn the pending navigation's async guards lazily one-by-one on the
/// foreground executor and store the `gpui::Task<()>` on `PendingNavigation` so
/// cancelling or superseding the navigation drops the in-flight future.
#[cfg(feature = "guard")]
fn drive_pending_navigation_for(cx: &App, scope: RouterScope) {
    let Some((id, work)) = with_scope_router(cx, scope, GlobalRouter::take_pending_work).flatten()
    else {
        return;
    };
    let task = cx.spawn(async move |cx| {
        let mut action = work.first_future.await;
        if matches!(action, NavigationAction::Continue) {
            for (route, guard_idx) in work.remaining_guards {
                let next = cx.update(|cx| {
                    let is_current = with_scope_router(cx, scope, |r| {
                        r.pending.as_ref().is_some_and(|p| p.id == id)
                    })
                    .unwrap_or(false);
                    if !is_current {
                        return None;
                    }
                    route
                        .guards
                        .get(guard_idx)
                        .and_then(|guard| guard.check_async(cx, &work.request))
                });
                if let Some(future) = next {
                    action = future.await;
                    if !matches!(action, NavigationAction::Continue) {
                        break;
                    }
                }
            }
        }
        cx.update(|cx| {
            // Skip update_global and redraw_routed_views entirely if superseded.
            let is_current = with_scope_router(cx, scope, |r| {
                r.pending.as_ref().is_some_and(|p| p.id == id)
            })
            .unwrap_or(false);
            if !is_current {
                debug_log!("Async guard result for superseded navigation ignored");
                return;
            }
            let pending = update_scope_router(cx, scope, |router| router.pending.take()).flatten();
            let Some(pending) = pending else {
                return;
            };
            // Sync guards are re-checked on resume so state mutations that
            // happened while awaiting async guards are respected.
            match action {
                NavigationAction::Continue => {
                    let mut intent = pending.intent;
                    intent.resumed = true;
                    let _ =
                        drive_navigation_intent_for(cx, scope, intent, pending.redirect_depth);
                }
                NavigationAction::Deny { reason } => {
                    #[cfg(feature = "transition")]
                    let _ = with_scope_router(cx, scope, GlobalRouter::clear_pending_transition);
                    warn_log!(
                        "Async guard blocked navigation to '{}': {}",
                        pending.intent.path,
                        reason
                    );
                    // Notify routed views that `is_pending()` flipped from true to false.
                    redraw_routed_views_for(cx, scope);
                }
                NavigationAction::Redirect { to, .. } => {
                    let _ = drive_navigation_intent_for(
                        cx,
                        scope,
                        pending.intent.redirect(to),
                        pending.redirect_depth + 1,
                    );
                }
            }
        });
    });
    let _ = with_scope_router(cx, scope, |r| r.attach_pending_task(id, task));
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
#[allow(clippy::needless_pass_by_ref_mut)]
mod tests {
    use super::*;
    use gpui::{AppContext as _, IntoElement, ParentElement as _, TestAppContext};

    #[gpui::test]
    fn test_nav_push(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/users", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/users/:id", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        let initial_path = cx.read(Navigator::current_path);
        assert_eq!(initial_path, "/");

        cx.update(|cx| Navigator::push(cx, "/users"));
        assert_eq!(cx.read(Navigator::current_path), "/users");

        cx.update(|cx| Navigator::push(cx, "/users/123"));
        assert_eq!(cx.read(Navigator::current_path), "/users/123");
    }

    #[gpui::test]
    fn test_nav_back_forward(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/page1", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/page2", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        cx.update(|cx| {
            Navigator::push(cx, "/page1");
            Navigator::push(cx, "/page2");
        });

        assert_eq!(cx.read(Navigator::current_path), "/page2");
        assert!(cx.read(Navigator::can_pop));

        cx.update(Navigator::pop);
        assert_eq!(cx.read(Navigator::current_path), "/page1");
        assert!(cx.read(Navigator::can_pop));
        assert!(cx.read(Navigator::can_go_forward));

        cx.update(Navigator::forward);
        assert_eq!(cx.read(Navigator::current_path), "/page2");
        assert!(!cx.read(Navigator::can_go_forward));
    }

    #[gpui::test]
    fn test_nav_replace(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/login", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/home", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        cx.update(|cx| {
            Navigator::push(cx, "/login");
            Navigator::replace(cx, "/home");
        });

        assert_eq!(cx.read(Navigator::current_path), "/home");

        cx.update(Navigator::pop);
        assert_eq!(cx.read(Navigator::current_path), "/");
    }

    #[gpui::test]
    fn test_nav_can_go_back_boundaries(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        assert!(!cx.read(Navigator::can_pop));

        cx.update(|cx| Navigator::push(cx, "/page1"));
        assert!(cx.read(Navigator::can_pop));

        cx.update(Navigator::pop);
        assert!(!cx.read(Navigator::can_pop));
    }

    #[gpui::test]
    fn test_nav_multiple_pushes(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/step1", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/step2", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/step3", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        cx.update(|cx| {
            Navigator::push(cx, "/step1");
            Navigator::push(cx, "/step2");
            Navigator::push(cx, "/step3");
        });

        assert_eq!(cx.read(Navigator::current_path), "/step3");

        cx.update(Navigator::pop);
        assert_eq!(cx.read(Navigator::current_path), "/step2");

        cx.update(Navigator::pop);
        assert_eq!(cx.read(Navigator::current_path), "/step1");

        cx.update(Navigator::pop);
        assert_eq!(cx.read(Navigator::current_path), "/");
    }

    #[gpui::test]
    fn test_nav_with_route_parameters(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/users/:id", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new(
                    "/posts/:id/comments/:commentId",
                    |_, _cx, _params| gpui::div().into_any_element(),
                ));
            });
        });

        cx.update(|cx| Navigator::push(cx, "/users/42"));
        assert_eq!(cx.read(Navigator::current_path), "/users/42");

        cx.update(|cx| Navigator::push(cx, "/posts/123/comments/456"));
        assert_eq!(cx.read(Navigator::current_path), "/posts/123/comments/456");
    }

    #[gpui::test]
    fn test_navigator_of_style(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/home", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/profile", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        cx.update(|cx| {
            let _ = Navigator::of(cx).push("/home");
        });
        assert_eq!(cx.read(Navigator::current_path), "/home");

        cx.update(|cx| {
            let _ = Navigator::of(cx).push("/profile").pop();
        });
        assert_eq!(cx.read(Navigator::current_path), "/home");

        cx.update(|cx| {
            let _ = Navigator::of(cx).replace("/profile");
        });
        assert_eq!(cx.read(Navigator::current_path), "/profile");

        assert!(cx.read(Navigator::can_pop));
        cx.update(|cx| {
            let _ = Navigator::of(cx).pop();
        });
        assert_eq!(cx.read(Navigator::current_path), "/");
        assert!(!cx.read(Navigator::can_pop));
    }

    #[gpui::test]
    fn test_string_into_route(cx: &mut TestAppContext) {
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(Route::new("/home", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        cx.update(|cx| Navigator::push(cx, "/home"));
        assert_eq!(cx.read(Navigator::current_path), "/home");

        cx.update(|cx| Navigator::push(cx, String::from("/home")));
        assert_eq!(cx.read(Navigator::current_path), "/home");
    }

    // ========================================================================
    // Guard integration tests
    // ========================================================================

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_guard_blocks_navigation(cx: &mut TestAppContext) {
        use crate::AuthGuard;

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(
                    Route::new("/protected", |_, _cx, _params| {
                        gpui::div().into_any_element()
                    })
                    .guard(AuthGuard::new(|_| false, "/login")),
                );
                router.add_route(Route::new("/login", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        // Guard should redirect to /login
        cx.update(|cx| Navigator::push(cx, "/protected"));

        // We end up at /login (redirect), not /protected
        assert_eq!(cx.read(Navigator::current_path), "/login");
    }

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_guard_allows_navigation(cx: &mut TestAppContext) {
        use crate::AuthGuard;

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(
                    Route::new("/dashboard", |_, _cx, _params| {
                        gpui::div().into_any_element()
                    })
                    .guard(AuthGuard::new(|_| true, "/login")),
                );
            });
        });

        cx.update(|cx| Navigator::push(cx, "/dashboard"));
        assert_eq!(cx.read(Navigator::current_path), "/dashboard");
    }

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_guard_denies_navigation(cx: &mut TestAppContext) {
        use crate::guard_fn;

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(
                    Route::new("/forbidden", |_, _cx, _params| {
                        gpui::div().into_any_element()
                    })
                    .guard(guard_fn(|_, _| NavigationAction::deny("No access"))),
                );
            });
        });

        cx.update(|cx| Navigator::push(cx, "/forbidden"));
        // Navigation was blocked, path should remain at "/"
        assert_eq!(cx.read(Navigator::current_path), "/");
    }

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_parent_guard_blocks_child(cx: &mut TestAppContext) {
        use crate::AuthGuard;

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(
                    Route::new("/dashboard", |_, _cx, _params| {
                        gpui::div().into_any_element()
                    })
                    .guard(AuthGuard::new(|_| false, "/login"))
                    .child(
                        Route::new("settings", |_, _cx, _params| gpui::div().into_any_element())
                            .into(),
                    ),
                );
                router.add_route(Route::new("/login", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
            });
        });

        // Guard on /dashboard should also block /dashboard/settings
        cx.update(|cx| Navigator::push(cx, "/dashboard/settings"));
        assert_eq!(cx.read(Navigator::current_path), "/login");
    }

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_redirect_loop_protection(cx: &mut TestAppContext) {
        use crate::guard_fn;

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                // /a redirects to /b, /b redirects to /a — infinite loop
                router.add_route(
                    Route::new("/a", |_, _cx, _params| gpui::div().into_any_element())
                        .guard(guard_fn(|_, _| NavigationAction::redirect("/b"))),
                );
                router.add_route(
                    Route::new("/b", |_, _cx, _params| gpui::div().into_any_element())
                        .guard(guard_fn(|_, _| NavigationAction::redirect("/a"))),
                );
            });
        });

        // Should not infinite loop — stays at "/"
        cx.update(|cx| Navigator::push(cx, "/a"));
        // Path stays at "/" because the redirect loop is detected and blocked
        assert_eq!(cx.read(Navigator::current_path), "/");
    }

    // ========================================================================
    // Middleware integration tests
    // ========================================================================

    #[gpui::test]
    #[cfg(feature = "middleware")]
    fn test_middleware_runs_during_navigation(cx: &mut TestAppContext) {
        use crate::middleware_fn;
        use std::sync::{Arc, Mutex};

        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let before_calls = calls.clone();
        let after_calls = calls.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::new("/", |_, _cx, _params| {
                    gpui::div().into_any_element()
                }));
                router.add_route(
                    Route::new("/page", |_, _cx, _params| gpui::div().into_any_element())
                        .middleware(middleware_fn(
                            move |_cx, req| {
                                before_calls
                                    .lock()
                                    .unwrap()
                                    .push(format!("before:{}", req.to));
                            },
                            move |_cx, req| {
                                after_calls
                                    .lock()
                                    .unwrap()
                                    .push(format!("after:{}", req.to));
                            },
                        )),
                );
            });
        });

        cx.update(|cx| Navigator::push(cx, "/page"));
        assert_eq!(cx.read(Navigator::current_path), "/page");

        let log = calls.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0], "before:/page");
        assert_eq!(log[1], "after:/page");
        drop(log);
    }

    // ========================================================================
    // SID-1906: Component cache isolation, O(1) LRU, can_leave, exit non-resurrection
    // ========================================================================

    #[test]
    fn test_component_cache_key_separates_routes_and_special_param_values() {
        let mut p1 = RouteParams::new();
        p1.insert("a".to_string(), "1&b=2".to_string());
        let mut p2 = RouteParams::new();
        p2.insert("a".to_string(), "1".to_string());
        p2.insert("b".to_string(), "2".to_string());

        let tid = std::any::TypeId::of::<()>();
        let k1 = crate::route::component_cache_key(1, tid, Some(&p1));
        let k2 = crate::route::component_cache_key(1, tid, Some(&p2));
        assert_ne!(k1, k2, "length-prefixed param keys must not collide on &/=");

        let k_route_a = crate::route::component_cache_key(1, tid, None);
        let k_route_b = crate::route::component_cache_key(2, tid, None);
        assert_ne!(k_route_a, k_route_b, "distinct routes sharing a path must not collide");
    }

    #[gpui::test]
    fn test_nested_sibling_routes_same_path_isolated_and_no_cross_eviction(cx: &mut TestAppContext) {
        use gpui::{Context, Render, Window};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SettingsPage {
            owner: &'static str,
        }
        impl Render for SettingsPage {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child(self.owner)
            }
        }

        struct Shell;
        impl Render for Shell {
            fn render(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
                crate::router_view(window, cx)
            }
        }

        let user_builds = Arc::new(AtomicUsize::new(0));
        let org_builds = Arc::new(AtomicUsize::new(0));
        let ub = user_builds.clone();
        let ob = org_builds.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(
                    Route::new("/users", |window, cx, _| {
                        crate::render_router_outlet(window, cx, None)
                    })
                    .child(
                        Route::component("settings", move || {
                            ub.fetch_add(1, Ordering::SeqCst);
                            SettingsPage { owner: "users" }
                        })
                        .keep_alive(false)
                        .into(),
                    ),
                );
                router.add_route(
                    Route::new("/orgs", |window, cx, _| {
                        crate::render_router_outlet(window, cx, None)
                    })
                    .child(
                        Route::component("settings", move || {
                            ob.fetch_add(1, Ordering::SeqCst);
                            SettingsPage { owner: "orgs" }
                        })
                        .keep_alive(true)
                        .into(),
                    ),
                );
            });
        });

        let window = cx.add_window(|_, _| Shell);
        cx.update(|cx| Navigator::push(cx, "/orgs/settings"));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(org_builds.load(Ordering::SeqCst), 1);

        cx.update(|cx| Navigator::push(cx, "/users/settings"));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(user_builds.load(Ordering::SeqCst), 1);
        assert_eq!(
            cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()),
            2,
            "sibling routes sharing path 'settings' must cache distinct entities"
        );

        // Leaving /users/settings (keep_alive=false) must NOT evict /orgs/settings (keep_alive=true).
        cx.update(|cx| Navigator::push(cx, "/orgs/settings"));
        assert_eq!(
            cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()),
            1,
            "only /users/settings should be evicted"
        );
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(
            org_builds.load(Ordering::SeqCst),
            1,
            "/orgs/settings entity must survive /users/settings eviction"
        );
    }

    #[gpui::test]
    fn test_component_lru_evicts_least_recently_used_in_o1(cx: &mut TestAppContext) {
        use gpui::{Context, Render, Window};

        struct Dummy;
        impl Render for Dummy {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div()
            }
        }

        cx.update(|cx| {
            init_router(cx, |router| {
                router.set_component_cache_capacity(2);
            });
            let v1: AnyView = cx.new(|_| Dummy).into();
            let v2: AnyView = cx.new(|_| Dummy).into();
            let v3: AnyView = cx.new(|_| Dummy).into();

            cx.update_global::<GlobalRouter, _>(|router, _| {
                router.cache_component("a".to_string(), v1);
                router.cache_component("b".to_string(), v2);
                // Touch "a" so "b" becomes LRU
                assert!(router.get_cached_component("a").is_some());
                router.cache_component("c".to_string(), v3);
                assert!(router.get_cached_component("a").is_some());
                assert!(router.get_cached_component("c").is_some());
                assert!(router.get_cached_component("b").is_none());
            });
        });
    }

    #[gpui::test]
    #[cfg(feature = "transition")]
    fn test_keep_alive_false_not_resurrected_during_exit_transition(cx: &mut TestAppContext) {
        use crate::Transition;
        use gpui::{Context, Render, Window};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct EphemeralPage;
        impl Render for EphemeralPage {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child("ephemeral")
            }
        }

        struct Shell {
            outlet: gpui::Entity<crate::RouterOutlet>,
        }
        impl Render for Shell {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child(self.outlet.clone())
            }
        }

        let builds = Arc::new(AtomicUsize::new(0));
        let b = builds.clone();
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(
                    Route::component("/ephemeral", move || {
                        b.fetch_add(1, Ordering::SeqCst);
                        EphemeralPage
                    })
                    .keep_alive(false)
                    .transition(Transition::fade(200)),
                );
                router.add_route(
                    Route::view("/other", || gpui::div().child("other").into_any_element())
                        .transition(Transition::fade(200)),
                );
            });
            Navigator::push(cx, "/ephemeral");
        });

        let window = cx.add_window(|_, cx| Shell {
            outlet: cx.new(|_| crate::RouterOutlet::new()),
        });
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert_eq!(cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()), 1);

        // Navigate away: component evicted, transition renders exit element without resurrecting.
        cx.update(|cx| Navigator::push(cx, "/other"));
        assert_eq!(cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()), 0);
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "exit transition must not re-create evicted keep_alive(false) component"
        );
        assert_eq!(
            cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()),
            0,
            "exit transition must not re-insert evicted keep_alive(false) component into cache"
        );
    }

    // ========================================================================
    // SID-1907: Re-entrancy safety, zero update_global in render/blocked/no-op
    // ========================================================================

    #[gpui::test]
    #[cfg(all(feature = "guard", feature = "middleware"))]
    fn test_callbacks_can_read_global_router_without_reentrancy_panic(cx: &mut TestAppContext) {
        use crate::{guard_fn, middleware_fn, NavigationAction, RouteLifecycle};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ReadingLifecycle(Arc<AtomicUsize>);
        impl RouteLifecycle for ReadingLifecycle {
            fn on_enter(&self, cx: &App, _req: &NavigationRequest) -> NavigationAction {
                assert_eq!(Navigator::current_path(cx), "/target");
                self.0.fetch_add(1, Ordering::SeqCst);
                NavigationAction::Continue
            }
            fn on_exit(&self, cx: &App) -> NavigationAction {
                assert_eq!(Navigator::current_path(cx), "/");
                self.0.fetch_add(1, Ordering::SeqCst);
                NavigationAction::Continue
            }
            fn can_deactivate(&self, cx: &App) -> NavigationAction {
                assert_eq!(Navigator::current_path(cx), "/");
                self.0.fetch_add(1, Ordering::SeqCst);
                NavigationAction::Continue
            }
        }

        let reads = Arc::new(AtomicUsize::new(0));
        let r_guard = reads.clone();
        let r_before = reads.clone();
        let r_after = reads.clone();
        let r_home = reads.clone();
        let r_target = reads.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(
                    Route::view("/", || gpui::div().into_any_element())
                        .lifecycle(ReadingLifecycle(r_home)),
                );
                router.add_route(
                    Route::view("/target", || gpui::div().into_any_element())
                        .guard(guard_fn(move |cx, _| {
                            assert_eq!(Navigator::current_path(cx), "/");
                            r_guard.fetch_add(1, Ordering::SeqCst);
                            NavigationAction::Continue
                        }))
                        .middleware(middleware_fn(
                            move |cx, _| {
                                assert_eq!(Navigator::current_path(cx), "/");
                                r_before.fetch_add(1, Ordering::SeqCst);
                            },
                            move |cx, _| {
                                assert_eq!(Navigator::current_path(cx), "/target");
                                r_after.fetch_add(1, Ordering::SeqCst);
                            },
                        ))
                        .lifecycle(ReadingLifecycle(r_target)),
                );
            });
        });

        let result = cx.update(|cx| Navigator::try_push(cx, "/target"));
        assert!(result.is_success());
        assert_eq!(reads.load(Ordering::SeqCst), 6);
    }

    #[gpui::test]
    #[cfg(all(feature = "guard", feature = "transition"))]
    fn test_no_global_notifications_on_render_blocked_or_noop_and_stale_transition_cleared(
        cx: &mut TestAppContext,
    ) {
        use crate::{guard_fn, NavigationAction, Transition};
        use gpui::{Context, Render, Window};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SimplePage;
        impl Render for SimplePage {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child("page")
            }
        }

        struct Shell {
            outlet: gpui::Entity<crate::RouterOutlet>,
        }
        impl Render for Shell {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child(self.outlet.clone())
            }
        }

        let notifications = Arc::new(AtomicUsize::new(0));
        let n_obs = notifications.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::component("/", || SimplePage));
                router.add_route(
                    Route::view("/blocked", || gpui::div().into_any_element())
                        .guard(guard_fn(|_, _| NavigationAction::deny("nope"))),
                );
                router.add_route(Route::view("/allowed", || gpui::div().into_any_element()));
            });
            cx.observe_global::<GlobalRouter>(move |_| {
                n_obs.fetch_add(1, Ordering::SeqCst);
            })
            .detach();
        });

        let window = cx.add_window(|_, cx| Shell {
            outlet: cx.new(|_| crate::RouterOutlet::new()),
        });

        // Rendering + caching Route::component("/") must NOT trigger update_global::<GlobalRouter>.
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(
            notifications.load(Ordering::SeqCst),
            0,
            "caching a component during render must not notify GlobalRouter observers"
        );

        // No-op back() at start of history must NOT notify GlobalRouter observers.
        let back_res = cx.update(Navigator::try_back);
        assert!(back_res.is_none());
        assert_eq!(notifications.load(Ordering::SeqCst), 0);

        // Setting next_transition + blocked navigation must NOT notify observers
        // and MUST clear the stale pending transition.
        cx.update(|cx| Navigator::set_next_transition(cx, Transition::fade(250)));
        let blocked = cx.update(|cx| Navigator::try_push(cx, "/blocked"));
        assert!(blocked.is_blocked());
        assert_eq!(
            notifications.load(Ordering::SeqCst),
            0,
            "blocked navigation must not notify GlobalRouter observers"
        );
        assert!(
            !cx.read(|cx| cx.global::<GlobalRouter>().has_next_transition()),
            "blocked navigation must clear pending transition"
        );

        // Subsequent navigation without explicit transition must NOT inherit the cleared one.
        let ok = cx.update(|cx| Navigator::try_push(cx, "/allowed"));
        assert!(ok.is_success());
        assert!(cx.read(|cx| cx.global::<GlobalRouter>().active_transition_override().is_none()));
    }

    // ========================================================================
    // SID-1908: Lifecycle pipeline consistency, delta rollback & bounded cache
    // ========================================================================

    #[gpui::test]
    #[cfg(feature = "middleware")]
    fn test_on_exit_redirect_and_on_enter_deny_unwind_and_paired_middleware(
        cx: &mut TestAppContext,
    ) {
        use crate::{middleware_fn, NavigationAction, RouteLifecycle};
        use std::sync::Mutex;

        struct ScriptedLifecycle {
            name: &'static str,
            log: Arc<Mutex<Vec<String>>>,
            enter_action: fn() -> NavigationAction,
            exit_action: fn() -> NavigationAction,
        }
        impl RouteLifecycle for ScriptedLifecycle {
            fn on_enter(&self, _: &App, _: &NavigationRequest) -> NavigationAction {
                self.log.lock().unwrap().push(format!("enter:{}", self.name));
                (self.enter_action)()
            }
            fn on_exit(&self, _: &App) -> NavigationAction {
                self.log.lock().unwrap().push(format!("exit:{}", self.name));
                (self.exit_action)()
            }
            fn can_deactivate(&self, _: &App) -> NavigationAction {
                NavigationAction::Continue
            }
        }

        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let l1 = log.clone();
        let l2 = log.clone();
        let l3 = log.clone();
        let l4 = log.clone();
        let l_before = log.clone();
        let l_after = log.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(
                    Route::view("/", || gpui::div().into_any_element()).lifecycle(
                        ScriptedLifecycle {
                            name: "home",
                            log: l1,
                            enter_action: || NavigationAction::Continue,
                            exit_action: || NavigationAction::Continue,
                        },
                    ),
                );
                router.add_route(
                    Route::view("/exit-redir", || gpui::div().into_any_element()).lifecycle(
                        ScriptedLifecycle {
                            name: "exit-redir",
                            log: l2,
                            enter_action: || NavigationAction::Continue,
                            exit_action: || NavigationAction::redirect("/landed"),
                        },
                    ),
                );
                router.add_route(Route::view("/landed", || gpui::div().into_any_element()));
                router.add_route(
                    Route::view("/parent", || gpui::div().into_any_element())
                        .lifecycle(ScriptedLifecycle {
                            name: "parent",
                            log: l3,
                            enter_action: || NavigationAction::Continue,
                            exit_action: || NavigationAction::Continue,
                        })
                        .middleware(middleware_fn(
                            move |_, req| l_before.lock().unwrap().push(format!("before:{}", req.to)),
                            move |_, req| l_after.lock().unwrap().push(format!("after:{}", req.to)),
                        ))
                        .child(
                            Route::view("deny", || gpui::div().into_any_element())
                                .lifecycle(ScriptedLifecycle {
                                    name: "deny",
                                    log: l4,
                                    enter_action: || NavigationAction::deny("denied child"),
                                    exit_action: || NavigationAction::Continue,
                                })
                                .into(),
                        ),
                );
            });
        });

        // 1. on_enter deny on child must unwind parent's on_enter, re-enter home,
        //    roll back history, AND run paired after_navigation!
        let res = cx.update(|cx| Navigator::try_push(cx, "/parent/deny"));
        assert!(res.is_blocked());
        assert_eq!(cx.read(Navigator::current_path), "/");
        assert!(!cx.read(Navigator::can_go_back));
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "exit:home",
                "before:/parent/deny",
                "enter:parent",
                "enter:deny",
                "exit:parent",
                "enter:home",
                "after:/parent/deny",
            ]
        );

        // 2. on_exit Redirect must redirect cleanly without looping.
        log.lock().unwrap().clear();
        cx.update(|cx| Navigator::push(cx, "/exit-redir"));
        let res = cx.update(|cx| Navigator::try_push(cx, "/"));
        assert!(res.is_success());
        assert_eq!(cx.read(Navigator::current_path), "/landed");
    }

    #[gpui::test]
    fn test_on_enter_redirect_on_back_preserves_history_slot_and_evicts_non_keep_alive(
        cx: &mut TestAppContext,
    ) {
        use crate::{NavigationAction, RouteLifecycle};
        use gpui::{Context, Render, Window};

        struct RedirectOnEnter;
        impl RouteLifecycle for RedirectOnEnter {
            fn on_enter(&self, _: &App, _: &NavigationRequest) -> NavigationAction {
                NavigationAction::redirect("/fallback")
            }
            fn on_exit(&self, _: &App) -> NavigationAction {
                NavigationAction::Continue
            }
            fn can_deactivate(&self, _: &App) -> NavigationAction {
                NavigationAction::Continue
            }
        }

        struct Ephemeral;
        impl Render for Ephemeral {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child("ephemeral")
            }
        }
        struct Shell;
        impl Render for Shell {
            fn render(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
                crate::router_view(window, cx)
            }
        }

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::view("/", || gpui::div().into_any_element()));
                router.add_route(
                    Route::view("/a", || gpui::div().into_any_element())
                        .lifecycle(RedirectOnEnter),
                );
                router.add_route(Route::component("/b", || Ephemeral).keep_alive(false));
                router.add_route(Route::view("/fallback", || gpui::div().into_any_element()));
            });
            // Seed history: "/" -> "/a" (bypassing on_enter via restore) -> "/b"
            let snap = crate::HistorySnapshot {
                entries: vec![
                    HistoryEntry::new("/".into()),
                    HistoryEntry::new("/a".into()),
                    HistoryEntry::new("/b".into()),
                ],
                current: 2,
            };
            cx.update_global::<GlobalRouter, _>(|r, _| {
                assert!(r.restore_history(snap));
            });
        });

        let window = cx.add_window(|_, _| Shell);
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()), 1);

        // Going back to "/a" triggers on_enter Redirect("/fallback"):
        // History must roll back from "/a" to "/b" before pushing "/fallback",
        // preserving "/a" in history slot 1 and "/b" in slot 2, AND evicting "/b"!
        let res = cx.update(Navigator::try_back);
        assert!(res.is_some_and(|r| r.is_success()));
        assert_eq!(cx.read(Navigator::current_path), "/fallback");
        let paths: Vec<String> = cx.read(|cx| {
            cx.global::<GlobalRouter>()
                .state()
                .history()
                .entries()
                .iter()
                .map(|e| e.path.clone())
                .collect()
        });
        assert_eq!(paths, vec!["/", "/a", "/b", "/fallback"]);
        assert_eq!(
            cx.read(|cx| cx.global::<GlobalRouter>().component_cache_len()),
            0,
            "departing keep_alive(false) route '/b' must be evicted on on_enter redirect"
        );
    }

    #[test]
    fn test_router_state_match_cache_is_bounded() {
        let mut state = RouterState::new();
        state.add_route(Route::view("/items/:id", || gpui::div().into_any_element()));
        for i in 0..400 {
            state.replace(format!("/items/{i}"));
            let m = state.current_match().expect("should match");
            assert_eq!(m.params.get("id").map(String::as_str), Some(i.to_string().as_str()));
        }
        // Cache stayed bounded (never grew to 400).
        let snap_len = state.cache_len();
        assert!(snap_len <= 256, "cache grew past cap: {snap_len}");
    }

    // ========================================================================
    // SID-1910: Guard order (parent before child), async task cancel & laziness
    // ========================================================================

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_parent_guard_runs_before_higher_priority_child_guard(cx: &mut TestAppContext) {
        use crate::{AuthGuard, NavigationAction, RouteGuard};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct HighPriorityChildGuard(Arc<AtomicBool>);
        impl RouteGuard for HighPriorityChildGuard {
            fn check(&self, _: &App, _: &NavigationRequest) -> NavigationAction {
                self.0.store(true, Ordering::SeqCst);
                NavigationAction::Continue
            }
            fn priority(&self) -> i32 {
                999 // Higher than AuthGuard (100), but on a child route!
            }
        }

        let child_ran = Arc::new(AtomicBool::new(false));
        let child_flag = child_ran.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::view("/", || gpui::div().into_any_element()));
                router.add_route(Route::view("/login", || gpui::div().into_any_element()));
                router.add_route(
                    Route::view("/dashboard", || gpui::div().into_any_element())
                        .guard(AuthGuard::new(|_| false, "/login"))
                        .child(
                            Route::view("secret", || gpui::div().into_any_element())
                                .guard(HighPriorityChildGuard(child_flag))
                                .into(),
                        ),
                );
            });
        });

        let res = cx.update(|cx| Navigator::try_push(cx, "/dashboard/secret"));
        assert!(res.is_success());
        assert_eq!(cx.read(Navigator::current_path), "/login");
        assert!(
            !child_ran.load(Ordering::SeqCst),
            "parent AuthGuard must run before child guard regardless of child priority"
        );
    }

    #[gpui::test]
    #[cfg(feature = "guard")]
    fn test_async_guard_cancellation_drops_future_and_runs_lazily(cx: &mut TestAppContext) {
        use crate::{async_guard_fn, NavigationAction};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct DropWatch(Arc<AtomicBool>);
        impl Drop for DropWatch {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_in_fut = dropped.clone();
        let second_started = Arc::new(AtomicUsize::new(0));
        let second_flag = second_started.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::view("/", || gpui::div().into_any_element()));
                router.add_route(Route::view("/other", || gpui::div().into_any_element()));
                // Route with a pending async guard that never resolves on its own
                router.add_route(
                    Route::view("/slow", || gpui::div().into_any_element()).guard(
                        async_guard_fn(move |_, _| {
                            let guard_drop = DropWatch(dropped_in_fut.clone());
                            async move {
                                let _keep = guard_drop;
                                std::future::pending::<()>().await;
                                NavigationAction::Continue
                            }
                        }),
                    ),
                );
                // Route with two async guards: first denies immediately, second must NEVER start
                router.add_route(
                    Route::view("/lazy", || gpui::div().into_any_element())
                        .guard(async_guard_fn(|_, _| async {
                            NavigationAction::deny("first failed")
                        }))
                        .guard(async_guard_fn(move |_, _| {
                            second_flag.fetch_add(1, Ordering::SeqCst);
                            async { NavigationAction::Continue }
                        })),
                );
            });
        });

        // 1. Start slow async navigation, then supersede with /other -> future must be dropped!
        let res = cx.update(|cx| Navigator::try_push(cx, "/slow"));
        assert!(res.is_pending());
        assert!(!dropped.load(Ordering::SeqCst));
        cx.update(|cx| Navigator::push(cx, "/other"));
        cx.run_until_parked();
        assert!(
            dropped.load(Ordering::SeqCst),
            "cancelling/superseding a pending navigation must drop its spawned Task and future"
        );

        // 2. Lazy sequential execution: first async guard denies -> second check_async never runs.
        let res = cx.update(|cx| Navigator::try_push(cx, "/lazy"));
        assert!(res.is_pending());
        cx.run_until_parked();
        assert_eq!(cx.read(Navigator::current_path), "/other");
        assert_eq!(
            second_started.load(Ordering::SeqCst),
            0,
            "second async guard must not be invoked when the first async guard denies"
        );
    }

    #[gpui::test]
    fn test_multi_window_routers_and_component_caches_are_isolated(cx: &mut TestAppContext) {
        use std::sync::{Arc, Mutex};

        struct EditorPage {
            id_log: Arc<Mutex<Vec<(gpui::WindowId, gpui::EntityId)>>>,
            focus: gpui::FocusHandle,
            recorded: bool,
        }

        impl gpui::Render for EditorPage {
            fn render(
                &mut self,
                window: &mut gpui::Window,
                cx: &mut gpui::Context<'_, Self>,
            ) -> impl IntoElement {
                if !self.recorded {
                    self.recorded = true;
                    self.id_log
                        .lock()
                        .unwrap()
                        .push((window.window_handle().window_id(), cx.entity_id()));
                }
                let _ = &self.focus;
                gpui::div().child("editor")
            }
        }

        struct WindowShell;
        impl gpui::Render for WindowShell {
            fn render(
                &mut self,
                window: &mut gpui::Window,
                cx: &mut gpui::Context<'_, Self>,
            ) -> impl IntoElement {
                crate::widgets::router_view(window, cx)
            }
        }

        // Before any router is initialized, fallible APIs return None instead of panicking
        assert_eq!(cx.read(Navigator::try_current_path), None);
        assert!(cx.read(|cx| try_router(cx).is_none()));
        assert!(Route::try_new("//invalid", |_, _, _| gpui::div().into_any_element()).is_err());
        assert!(Route::try_view("/valid", || gpui::div().into_any_element()).is_ok());

        let log_a = Arc::new(Mutex::new(Vec::new()));
        let log_b = Arc::new(Mutex::new(Vec::new()));

        let win_a = cx.add_window(|_, _| WindowShell);
        let win_b = cx.add_window(|_, _| WindowShell);
        let wid_a = win_a.window_id();
        let wid_b = win_b.window_id();
        assert_ne!(wid_a, wid_b);

        let log_a_clone = Arc::clone(&log_a);
        let log_b_clone = Arc::clone(&log_b);
        cx.update(|cx| {
            init_router_for_window(wid_a, cx, |router| {
                router.add_route(Route::view("/", || gpui::div().child("home-a").into_any_element()));
                router.add_route(Route::component_with_context(
                    "/editor",
                    move |_window, cx| EditorPage {
                        id_log: Arc::clone(&log_a_clone),
                        focus: cx.focus_handle(),
                        recorded: false,
                    },
                ));
                router.add_route(Route::view("/a-only", || gpui::div().into_any_element()));
            });
            init_router_for_window(wid_b, cx, |router| {
                router.add_route(Route::view("/", || gpui::div().child("home-b").into_any_element()));
                router.add_route(Route::component_with_context(
                    "/editor",
                    move |_window, cx| EditorPage {
                        id_log: Arc::clone(&log_b_clone),
                        focus: cx.focus_handle(),
                        recorded: false,
                    },
                ));
                router.add_route(Route::view("/b-only", || gpui::div().into_any_element()));
            });
        });

        // Navigate Window A and Window B independently
        cx.update(|cx| {
            let _ = Navigator::of_window(wid_a, cx)
                .push("/editor")
                .push("/a-only");
            Navigator::push_for_window(wid_b, cx, "/editor");
        });

        assert_eq!(
            cx.read(|cx| Navigator::current_path_for_window(wid_a, cx)),
            Some("/a-only".to_string())
        );
        assert_eq!(
            cx.read(|cx| Navigator::current_path_for_window(wid_b, cx)),
            Some("/editor".to_string())
        );

        // Going back in Window A moves A to /editor without affecting Window B's history
        cx.update(|cx| Navigator::back_for_window(wid_a, cx));
        assert_eq!(
            cx.read(|cx| Navigator::current_path_for_window(wid_a, cx)),
            Some("/editor".to_string())
        );
        assert!(cx.read(|cx| Navigator::can_go_forward_for_window(wid_a, cx)));
        assert!(!cx.read(|cx| Navigator::can_go_forward_for_window(wid_b, cx)));

        // Draw both windows on "/editor": each must get its own distinct EntityId & FocusHandle
        let _ = cx.update_window(win_a.into(), |_, window, cx| window.draw(cx).clear(cx));
        let _ = cx.update_window(win_b.into(), |_, window, cx| window.draw(cx).clear(cx));

        let ids_a = log_a.lock().unwrap().clone();
        let ids_b = log_b.lock().unwrap().clone();
        assert_eq!(ids_a.len(), 1);
        assert_eq!(ids_b.len(), 1);
        assert_eq!(ids_a[0].0, wid_a);
        assert_eq!(ids_b[0].0, wid_b);
        assert_ne!(
            ids_a[0].1, ids_b[0].1,
            "windows must never share cached component entities or FocusHandles"
        );

        // Interleaved outlet depth tracking across windows stays isolated
        crate::resolve::reset_outlet_depth_in(wid_a);
        crate::resolve::reset_outlet_depth_in(wid_b);
        assert_eq!(crate::resolve::enter_outlet_in(wid_a), 0);
        assert_eq!(crate::resolve::enter_outlet_in(wid_a), 1);
        assert_eq!(crate::resolve::enter_outlet_in(wid_b), 0);
        assert_eq!(crate::resolve::current_parent_depth_in(wid_a), Some(1));
        assert_eq!(crate::resolve::current_parent_depth_in(wid_b), Some(0));

        // Cleanup removes Window B's router without touching Window A
        let removed = cx.update(|cx| remove_window_router(wid_b, cx));
        assert!(removed.is_some());
        assert_eq!(
            cx.read(|cx| Navigator::current_path_for_window(wid_a, cx)),
            Some("/editor".to_string())
        );
        assert_eq!(
            cx.read(|cx| Navigator::current_path_for_window(wid_b, cx)),
            None
        );
    }

    #[gpui::test]
    fn test_shared_global_router_still_isolates_component_cache_per_window(cx: &mut TestAppContext) {
        use std::sync::{Arc, Mutex};

        struct SharedRoutePage {
            seen: Arc<Mutex<Vec<(gpui::WindowId, gpui::EntityId)>>>,
            recorded: bool,
        }
        impl gpui::Render for SharedRoutePage {
            fn render(
                &mut self,
                window: &mut gpui::Window,
                cx: &mut gpui::Context<'_, Self>,
            ) -> impl IntoElement {
                if !self.recorded {
                    self.recorded = true;
                    self.seen
                        .lock()
                        .unwrap()
                        .push((window.window_handle().window_id(), cx.entity_id()));
                }
                gpui::div()
            }
        }
        struct Shell;
        impl gpui::Render for Shell {
            fn render(
                &mut self,
                window: &mut gpui::Window,
                cx: &mut gpui::Context<'_, Self>,
            ) -> impl IntoElement {
                crate::widgets::router_view(window, cx)
            }
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(Route::component("/", move || SharedRoutePage {
                    seen: Arc::clone(&seen_clone),
                    recorded: false,
                }));
            });
        });

        let w1 = cx.add_window(|_, _| Shell);
        let w2 = cx.add_window(|_, _| Shell);
        let _ = cx.update_window(w1.into(), |_, window, cx| window.draw(cx).clear(cx));
        let _ = cx.update_window(w2.into(), |_, window, cx| window.draw(cx).clear(cx));

        let entries = seen.lock().unwrap().clone();
        assert_eq!(entries.len(), 2);
        assert_ne!(entries[0].0, entries[1].0);
        assert_ne!(
            entries[0].1, entries[1].1,
            "even under a shared GlobalRouter, component_cache must be partitioned by WindowId"
        );
    }
}
