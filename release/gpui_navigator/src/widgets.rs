// Modified by Longbridge for gpui-fast.
//! Router widgets for rendering routes.
//!
//! This module provides the GPUI components that turn a matched route tree
//! into rendered UI:
//!
//! - [`RouterView`] / [`router_view`] — renders the **root** matched route
//!   (depth 0). Place this once in your top-level layout.
//! - [`RouterOutlet`] / [`router_outlet`] — renders the **child** route at
//!   the next nesting depth. Nest these inside route builders to compose
//!   parent-child layouts.
//! - [`RouterLink`] / [`router_link`] — clickable navigation link with
//!   optional active-state styling.
//! - [`DefaultPages`] — configurable fallback pages (404, loading, error).
//!
//! # Architecture (`MatchStack`)
//!
//! Instead of each outlet independently searching the route tree at render
//! time, [`GlobalRouter`] resolves a
//! [`MatchStack`](crate::resolve::MatchStack) **once per navigation**. Each
//! outlet reads its entry by depth index — **O(1) per outlet**.
//!
//! ```text
//! Navigation → resolve_match_stack() → [depth 0, depth 1, depth 2, …]
//!                                         ↑          ↑          ↑
//!                                     RouterView  Outlet#1   Outlet#2
//! ```

use crate::context::{try_router_for_window, GlobalRouter};
use crate::resolve::{
    current_outlet_depth_in, enter_outlet_in, reset_outlet_depth_in, resolve_named_outlet,
    set_parent_depth_in,
};
use crate::{debug_log, trace_log};
#[allow(clippy::wildcard_imports)]
use gpui::*;

#[cfg(feature = "transition")]
use crate::transition::Transition;

#[cfg(feature = "transition")]
use gpui::{Animation, AnimationExt};

// ============================================================================
// RouterOutlet (MatchStack-based — no RefCell)
// ============================================================================

/// Outlet component that renders the matched child route at this nesting depth.
///
/// # How it works
///
/// 1. On navigation, `GlobalRouter` resolves a `MatchStack` — an ordered list
///    of matched routes from root to leaf.
/// 2. `RouterView` resets the depth counter to 0 and renders `match_stack[0]`.
/// 3. Each `RouterOutlet` claims the next depth and renders `match_stack[depth]`.
///
/// This is O(1) per outlet instead of the previous O(n) tree search.
pub struct RouterOutlet {
    /// Optional outlet name (for named outlets like "sidebar")
    name: Option<String>,
    /// Cached depth in the match stack. Computed once on first render via
    /// `enter_outlet()`, then reused on subsequent renders via `set_parent_depth()`.
    /// This avoids the thread-local `PARENT_DEPTH` growing stale between GPUI frames.
    depth: Option<usize>,
    /// Tracks the last rendered route ID & params at `self.depth` so child
    /// navigations do not re-animate unchanged parent outlets.
    #[cfg(feature = "transition")]
    last_match: Option<(u64, crate::RouteParams)>,
    /// Animation counter for unique animation IDs
    #[cfg(feature = "transition")]
    animation_counter: u32,
    /// Transition currently being animated (persists across render frames)
    #[cfg(feature = "transition")]
    active_transition: Option<Transition>,
    /// When the current animation started
    #[cfg(feature = "transition")]
    transition_start: Option<std::time::Instant>,
    /// Cached enter/exit animation element IDs, updated once per transition
    /// start to avoid per-frame `format!` allocations.
    #[cfg(feature = "transition")]
    animation_ids: Option<(SharedString, SharedString)>,
}

impl Clone for RouterOutlet {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            depth: self.depth,
            #[cfg(feature = "transition")]
            last_match: self.last_match.clone(),
            #[cfg(feature = "transition")]
            animation_counter: self.animation_counter,
            #[cfg(feature = "transition")]
            active_transition: self.active_transition.clone(),
            #[cfg(feature = "transition")]
            transition_start: self.transition_start,
            #[cfg(feature = "transition")]
            animation_ids: self.animation_ids.clone(),
        }
    }
}

impl RouterOutlet {
    /// Create a new default outlet
    #[must_use]
    pub const fn new() -> Self {
        Self {
            name: None,
            depth: None,
            #[cfg(feature = "transition")]
            last_match: None,
            #[cfg(feature = "transition")]
            animation_counter: 0,
            #[cfg(feature = "transition")]
            active_transition: None,
            #[cfg(feature = "transition")]
            transition_start: None,
            #[cfg(feature = "transition")]
            animation_ids: None,
        }
    }

    /// Create a named outlet
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            depth: None,
            #[cfg(feature = "transition")]
            last_match: None,
            #[cfg(feature = "transition")]
            animation_counter: 0,
            #[cfg(feature = "transition")]
            active_transition: None,
            #[cfg(feature = "transition")]
            transition_start: None,
            #[cfg(feature = "transition")]
            animation_ids: None,
        }
    }
}

impl Default for RouterOutlet {
    fn default() -> Self {
        Self::new()
    }
}

impl RouterOutlet {
    /// Render a named outlet (separate from the enter/exit depth tracking).
    fn render_named(&self, window: &mut Window, cx: &mut Context<'_, Self>) -> AnyElement {
        let name = self.name.as_deref().unwrap_or("");
        let window_id = window.window_handle().window_id();

        // Only read the router here: writing a global while drawing makes
        // retained-mode GPUI rebuild every view that reads it on the next frame.
        let resolved = {
            let Some(router) = try_router_for_window(cx, window_id) else {
                trace_log!("RouterOutlet: No router found for window {:?}", window_id);
                return div().into_any_element();
            };

            let resolved = resolve_named_outlet(
                router.match_stack(),
                current_outlet_depth_in(window_id),
                name,
                router.current_path(),
            );
            if resolved.is_none() {
                trace_log!("Named outlet '{}': no matching route", name);
            }
            resolved
        };

        let Some((route, params)) = resolved else {
            return div().into_any_element();
        };

        route.build(window, cx, &params).unwrap_or_else(|| {
            div()
                .child(format!("Route '{}' has no builder", route.config.path))
                .into_any_element()
        })
    }

    /// Apply transition animation, managing animation state across frames.
    ///
    /// Transitions trigger only when the route or params matched at `my_depth`
    /// change (not when a child outlet navigates). `Transition::None`, zero
    /// duration (`duration_ms == 0`), and `cx.reduce_motion()` clear any active
    /// transition immediately and skip building the exit element.
    #[cfg(feature = "transition")]
    fn apply_transition(
        &mut self,
        element: AnyElement,
        transition: &Transition,
        current_match: (u64, crate::RouteParams),
        my_depth: usize,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let matched_changed = self
            .last_match
            .as_ref()
            .is_some_and(|prev| *prev != current_match);
        let animated = !transition.is_none()
            && !transition.duration().is_zero()
            && !cx.reduce_motion();

        if matched_changed {
            self.last_match = Some(current_match);

            if !animated {
                self.clear_active_transition();
                return element;
            }

            self.animation_counter = self.animation_counter.wrapping_add(1);
            let outlet_tag = self.name.as_deref().unwrap_or("default");
            let enter_id =
                SharedString::from(format!("outlet_enter_{outlet_tag}_{}", self.animation_counter));
            let exit_id =
                SharedString::from(format!("outlet_exit_{outlet_tag}_{}", self.animation_counter));
            debug_log!(
                "RouterOutlet depth {}: starting {:?} (counter={})",
                my_depth,
                transition,
                self.animation_counter
            );
            self.active_transition = Some(transition.clone());
            self.transition_start = Some(std::time::Instant::now());
            self.animation_ids = Some((enter_id.clone(), exit_id.clone()));

            let exit_element = build_exit_element(my_depth, window, cx);
            return render_with_transition(element, exit_element, transition, enter_id, exit_id);
        }

        // Animation still in progress — keep returning the wrapper unless reduced motion is on
        if let (Some(active), Some(start)) = (&self.active_transition, self.transition_start) {
            if !cx.reduce_motion() && !active.duration().is_zero() && start.elapsed() < active.duration() {
                let (enter_id, exit_id) = self.animation_ids.clone().unwrap_or_else(|| {
                    let outlet_tag = self.name.as_deref().unwrap_or("default");
                    (
                        SharedString::from(format!(
                            "outlet_enter_{outlet_tag}_{}",
                            self.animation_counter
                        )),
                        SharedString::from(format!(
                            "outlet_exit_{outlet_tag}_{}",
                            self.animation_counter
                        )),
                    )
                });
                let exit_element = build_exit_element(my_depth, window, cx);
                return render_with_transition(element, exit_element, active, enter_id, exit_id);
            }
            self.clear_active_transition();
        }

        self.last_match = Some(current_match);
        element
    }

    #[cfg(feature = "transition")]
    fn clear_active_transition(&mut self) {
        self.active_transition = None;
        self.transition_start = None;
        self.animation_ids = None;
    }
}

/// Create a cached `RouterOutlet` that persists across renders
pub fn router_outlet<V>(
    window: &mut Window,
    cx: &mut Context<'_, V>,
    key: impl Into<String>,
) -> impl IntoElement {
    window.use_keyed_state(ElementId::Name(key.into().into()), cx, |_, _| {
        RouterOutlet::new()
    })
}

/// Create a cached named `RouterOutlet`
pub fn router_outlet_named<V>(
    window: &mut Window,
    cx: &mut Context<'_, V>,
    key: impl Into<String>,
    name: impl Into<String>,
) -> impl IntoElement {
    window.use_keyed_state(ElementId::Name(key.into().into()), cx, move |_, _| {
        RouterOutlet::named(name)
    })
}

impl Render for RouterOutlet {
    fn render(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
        let window_id = window.window_handle().window_id();
        crate::context::note_routed_view_in(window_id, cx.entity_id());
        // Named outlets don't use enter/exit — they resolve separately
        if self.name.is_some() {
            return self.render_named(window, cx);
        }

        // Default outlet: determine depth (scoped per WindowId).
        let my_depth = if let Some(d) = self.depth {
            set_parent_depth_in(window_id, d);
            d
        } else {
            let d = enter_outlet_in(window_id);
            self.depth = Some(d);
            d
        };

        // Extract data from the window's router (falling back to global) without
        // mutating globals during render.
        let resolved = {
            let Some(router) = try_router_for_window(cx, window_id) else {
                trace_log!("RouterOutlet: No router found for window {:?}", window_id);
                return div().into_any_element();
            };

            let stack = router.match_stack();

            let Some(entry) = stack.at_depth(my_depth) else {
                trace_log!(
                    "RouterOutlet depth {}: no entry in match stack (stack len={})",
                    my_depth,
                    stack.len()
                );
                return div().into_any_element();
            };

            debug_log!(
                "RouterOutlet depth {}: rendering route '{}' with {} params",
                my_depth,
                entry.route.config.path,
                entry.params.len()
            );

            // Priority: GlobalRouter override for this change > TransitionConfig override_next > route default
            #[cfg(feature = "transition")]
            let transition = {
                let transition = router
                    .active_transition_override()
                    .unwrap_or_else(|| entry.route.transition.active().clone());
                Some(if router.is_navigating_back() {
                    transition.reversed()
                } else {
                    transition
                })
            };
            #[cfg(not(feature = "transition"))]
            let transition = None::<()>;

            (
                std::sync::Arc::clone(&entry.route),
                entry.params.clone(),
                transition,
            )
        }; // router borrow ends here

        #[allow(clippy::used_underscore_binding)]
        let (route, params, _transition) = resolved;

        // Build the route component. PARENT_DEPTH is already set to Some(my_depth),
        // so any RouterOutlet rendered inside this builder (even deferred by GPUI)
        // will correctly get depth = my_depth + 1.
        let element = route.build(window, cx, &params).unwrap_or_else(|| {
            div()
                .child(format!("Route '{}' has no builder", route.config.path))
                .into_any_element()
        });

        // Apply transition animation if applicable
        #[cfg(feature = "transition")]
        if let Some(transition) = _transition {
            let current_match = (route.id(), params);
            return self.apply_transition(
                element,
                &transition,
                current_match,
                my_depth,
                window,
                cx,
            );
        }

        element
    }
}

/// Build exit content from the previous match stack (old route at same depth).
///
/// For `Route::component*` routes, returns the snapshotted departing `AnyView`
/// captured before `keep_alive(false)` eviction so exit transitions render the
/// actual leaving page without resurrecting evicted entities into the cache.
#[cfg(feature = "transition")]
fn build_exit_element(depth: usize, window: &mut Window, cx: &mut App) -> Option<AnyElement> {
    let window_id = window.window_handle().window_id();
    let resolved = {
        let router = try_router_for_window(cx, window_id)?;
        if let Some(view) = router.previous_exit_view(depth) {
            return Some(view.into_any_element());
        }
        let prev = router.previous_stack()?;
        let entry = prev.at_depth(depth)?;
        if entry.route.component_type_id.is_some() {
            return None;
        }
        (std::sync::Arc::clone(&entry.route), entry.params.clone())
    };
    let (route, params) = resolved;
    route.build(window, cx, &params)
}

/// Render content with a cross-transition animation (enter + exit).
///
/// When `exit_content` is provided, both old and new content are rendered
/// in a stacked container, each animated with the transition's style:
/// - **Fade**: old fades out (1→0), new fades in (0→1)
/// - **Slide Left**: old slides out left, new slides in from right
/// - **Slide Right**: old slides out right, new slides in from left
/// - **Slide Up/Down**: same pattern on the vertical axis
/// - **Custom**: the user's enter/exit styles
#[cfg(feature = "transition")]
fn render_with_transition(
    enter_content: AnyElement,
    exit_content: Option<AnyElement>,
    transition: &Transition,
    enter_id: SharedString,
    exit_id: SharedString,
) -> AnyElement {
    let Some((enter_style, exit_style)) = transition.styles() else {
        return enter_content;
    };

    let mut animation = Animation::new(transition.duration());
    if let Some(easing) = transition.easing() {
        animation = animation.with_easing(easing);
    }
    let layer = || div().absolute().top_0().left_0().w_full().h_full();

    let mut container = div().relative().w_full().h_full().overflow_hidden();

    // Exit layer: old content animates out
    if let Some(exit) = exit_content {
        container = container.child(layer().child(exit).with_animation(
            exit_id,
            animation.clone(),
            move |this, delta| exit_style(this, delta.clamp(0.0, 1.0)),
        ));
    }

    // Enter layer: new content animates in (styled at progress 0 before the first frame)
    let initial = enter_style(layer().child(enter_content), 0.0);
    container
        .child(
            initial.with_animation(enter_id, animation, move |this, delta| {
                enter_style(this, delta.clamp(0.0, 1.0))
            }),
        )
        .into_any_element()
}

// ============================================================================
// render_router_outlet — Functional API
// ============================================================================

/// Render the child route at the next nesting depth.
///
/// This is the functional equivalent of `RouterOutlet`. Use it inside
/// route builders to render child content.
///
/// # Arguments
///
/// - `name`: `None` for default outlet, `Some("sidebar")` for named outlet
pub fn render_router_outlet(window: &mut Window, cx: &mut App, name: Option<&str>) -> AnyElement {
    let window_id = window.window_handle().window_id();
    crate::context::note_routed_view_in(window_id, window.current_view());
    // Named outlet: resolve separately (no enter/exit)
    if let Some(name) = name {
        // Read-only, as in `RouterOutlet::render_named`.
        let resolved = {
            let Some(router) = try_router_for_window(cx, window_id) else {
                return div().into_any_element();
            };

            let resolved = resolve_named_outlet(
                router.match_stack(),
                current_outlet_depth_in(window_id),
                name,
                router.current_path(),
            );
            if resolved.is_none() {
                trace_log!("render_router_outlet: named outlet '{}' not found", name);
            }
            resolved
        };

        let Some((route, params)) = resolved else {
            return div().into_any_element();
        };

        return route
            .build(window, cx, &params)
            .unwrap_or_else(|| div().into_any_element());
    }

    // Default outlet: window-scoped PARENT_DEPTH determines depth automatically
    let my_depth = enter_outlet_in(window_id);

    let resolved = {
        let Some(router) = try_router_for_window(cx, window_id) else {
            return div().into_any_element();
        };

        let stack = router.match_stack();

        let Some(entry) = stack.at_depth(my_depth) else {
            trace_log!(
                "render_router_outlet: no entry at depth {} (stack len={})",
                my_depth,
                stack.len()
            );
            return div().into_any_element();
        };

        (std::sync::Arc::clone(&entry.route), entry.params.clone())
    }; // router borrow ends here

    let (route, params) = resolved;

    route
        .build(window, cx, &params)
        .unwrap_or_else(|| div().into_any_element())
}

// ============================================================================
// RouterView — top-level route renderer
// ============================================================================

/// Component that renders the root-level matched route (depth 0).
///
/// Use this as the top-level entry point in your window's `Render` impl.
/// Child routes are rendered by [`RouterOutlet`] instances nested inside
/// route builders.
pub struct RouterView;

impl Default for RouterView {
    fn default() -> Self {
        Self
    }
}

impl RouterView {
    /// Create a new `RouterView`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Render for RouterView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
        router_view(window, cx)
    }
}

/// Functional `RouterView` — renders the top-level matched route (depth 0).
///
/// Resets outlet tracking to "no parent" and then calls `enter_outlet()` to
/// render `match_stack[0]`. Child outlets inside the builder will see
/// `PARENT_DEPTH = Some(0)` and render at depth 1, 2, 3...
pub fn router_view<V: 'static>(window: &mut Window, cx: &mut Context<'_, V>) -> AnyElement {
    let window_id = window.window_handle().window_id();
    crate::context::note_routed_view_in(window_id, cx.entity_id());
    // Reset to "no parent" for this window — ensures router_view always starts as root
    reset_outlet_depth_in(window_id);

    // Extract data from router, then drop borrow
    let resolved = {
        let Some(router) = try_router_for_window(cx, window_id) else {
            return div().child("No router configured").into_any_element();
        };

        let stack = router.match_stack();

        let Some(root_entry) = stack.root() else {
            let current_path = router.current_path().to_string();
            let theme = router.default_page_theme();
            // Try custom not-found handler first, fall back to built-in themed page
            if let Some(element) = router.error_handlers().render_not_found(cx, &current_path) {
                return element;
            }
            return default_not_found_page(&current_path, theme).into_any_element();
        };

        debug_log!(
            "router_view: rendering root route '{}', stack depth={}",
            root_entry.route.config.path,
            stack.len()
        );

        (
            std::sync::Arc::clone(&root_entry.route),
            root_entry.params.clone(),
        )
    }; // router borrow ends here

    let (route, params) = resolved;

    // enter_outlet_in: PARENT_DEPTH[window_id]=None → depth=0, sets Some(0)
    let _my_depth = enter_outlet_in(window_id);

    route
        .build(window, cx, &params)
        .unwrap_or_else(|| div().child("Root route has no builder").into_any_element())
}

// ============================================================================
// RouterLink
// ============================================================================

use crate::Navigator;

/// A clickable link component that navigates to a route on click.
///
/// Supports optional active-state styling via [`active_class`](Self::active_class).
///
/// # Examples
///
/// ```ignore
/// RouterLink::new("/settings")
///     .child("Settings")
///     .active_class(|div| div.text_color(gpui::rgb(0x21_96_f3)))
///     .build(cx)
/// ```
#[must_use]
pub struct RouterLink {
    /// Target route path
    path: SharedString,
    /// Optional custom styling when link is active
    active_class: Option<Box<dyn Fn(Div) -> Div>>,
    /// How the current path is compared with `path`
    active_match: ActiveMatch,
    /// Child elements
    children: Vec<AnyElement>,
}

/// How a [`RouterLink`] decides that it is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ActiveMatch {
    /// Active only on exactly the link's path (query string and trailing slash ignored).
    #[default]
    Exact,
    /// Also active on any path below the link's path, e.g. `/settings`
    /// is active on `/settings/profile`. Useful for sidebar sections.
    Prefix,
}

/// Return `true` if a link to `target` counts as active at `current`.
///
/// Query strings, fragments and leading/trailing slashes are ignored.
///
/// ```
/// use gpui_navigator::{is_link_active, ActiveMatch};
///
/// assert!(is_link_active("/users?page=2", "/users", ActiveMatch::Exact));
/// assert!(is_link_active("/settings/profile", "/settings", ActiveMatch::Prefix));
/// assert!(!is_link_active("/settingsx", "/settings", ActiveMatch::Prefix));
/// ```
#[must_use]
pub fn is_link_active(current: &str, target: &str, mode: ActiveMatch) -> bool {
    let current = crate::matcher::path_only(current).trim_matches('/');
    let target = crate::matcher::path_only(target).trim_matches('/');
    match mode {
        ActiveMatch::Exact => current == target,
        ActiveMatch::Prefix => {
            target.is_empty()
                || current == target
                || current
                    .strip_prefix(target)
                    .is_some_and(|rest| rest.starts_with('/'))
        }
    }
}

impl RouterLink {
    /// Create a new `RouterLink` to the specified path
    pub fn new(path: impl Into<SharedString>) -> Self {
        Self {
            path: path.into(),
            active_class: None,
            active_match: ActiveMatch::Exact,
            children: Vec::new(),
        }
    }

    /// Choose how the link decides it is active (default [`ActiveMatch::Exact`]).
    pub const fn active_match(mut self, mode: ActiveMatch) -> Self {
        self.active_match = mode;
        self
    }

    /// Add a child element
    pub fn child(mut self, child: impl IntoElement) -> Self {
        self.children.push(child.into_any_element());
        self
    }

    /// Set custom styling for when this link is active (current route)
    pub fn active_class(mut self, style: impl Fn(Div) -> Div + 'static) -> Self {
        self.active_class = Some(Box::new(style));
        self
    }

    /// Build the link element with the given context.
    ///
    /// Clicks automatically navigate the link's own window when it has a
    /// window-scoped router. For multi-window active-state styling, prefer
    /// [`build_in`](Self::build_in).
    #[must_use]
    pub fn build<V: 'static>(self, cx: &Context<'_, V>) -> Div {
        crate::context::note_routed_view(cx.entity_id());
        let current_path = Navigator::try_current_path(cx).unwrap_or_default();
        self.build_with_current(&current_path, cx)
    }

    /// Build the link element scoped to `window`, reading active state from
    /// `window`'s router and notifying only `window` on navigation.
    #[must_use]
    pub fn build_in<V: 'static>(self, window: &Window, cx: &Context<'_, V>) -> Div {
        crate::context::note_routed_view_in(window.window_handle().window_id(), cx.entity_id());
        let current_path = Navigator::current_path_in(window, cx).unwrap_or_default();
        self.build_with_current(&current_path, cx)
    }

    fn build_with_current<V: 'static>(self, current_path: &str, cx: &Context<'_, V>) -> Div {
        let path = self.path.clone();
        let is_active = is_link_active(current_path, &path, self.active_match);

        // Navigate on release, like a button: a press that is dragged away
        // and released elsewhere does not navigate.
        let mut link = div().cursor_pointer().on_mouse_up(
            MouseButton::Left,
            cx.listener(move |_view, _event, window, cx| {
                Navigator::push_in(window, cx, path.to_string());
            }),
        );

        if is_active {
            if let Some(active_fn) = self.active_class {
                link = active_fn(link);
            }
        }

        for child in self.children {
            link = link.child(child);
        }

        link
    }
}

/// Create a simple text link with built-in active-state color.
///
/// For more control (custom children, styling), use [`RouterLink`] directly.
/// For multi-window active state, use [`router_link_in`].
pub fn router_link<V: 'static>(
    cx: &Context<'_, V>,
    path: impl Into<SharedString>,
    label: impl Into<SharedString>,
) -> Div {
    let path_str: SharedString = path.into();
    let label_str: SharedString = label.into();
    crate::context::note_routed_view(cx.entity_id());
    let theme = cx
        .try_global::<GlobalRouter>()
        .map(GlobalRouter::default_page_theme)
        .unwrap_or_default();
    let current_path = Navigator::try_current_path(cx).unwrap_or_default();
    let is_active = is_link_active(&current_path, &path_str, ActiveMatch::Exact);

    div()
        .cursor_pointer()
        .text_color(if is_active {
            theme.link_active
        } else {
            theme.link_inactive
        })
        .hover(move |this| this.text_color(theme.link_active))
        .child(label_str)
        .on_mouse_up(
            MouseButton::Left,
            cx.listener(move |_view, _event, window, cx| {
                Navigator::push_in(window, cx, path_str.to_string());
            }),
        )
}

/// Window-scoped variant of [`router_link`] that reads active state and theme
/// from `window`'s router.
pub fn router_link_in<V: 'static>(
    window: &Window,
    cx: &Context<'_, V>,
    path: impl Into<SharedString>,
    label: impl Into<SharedString>,
) -> Div {
    let window_id = window.window_handle().window_id();
    let path_str: SharedString = path.into();
    let label_str: SharedString = label.into();
    crate::context::note_routed_view_in(window_id, cx.entity_id());
    let theme = try_router_for_window(cx, window_id)
        .map(GlobalRouter::default_page_theme)
        .unwrap_or_default();
    let current_path = Navigator::current_path_in(window, cx).unwrap_or_default();
    let is_active = is_link_active(&current_path, &path_str, ActiveMatch::Exact);

    div()
        .cursor_pointer()
        .text_color(if is_active {
            theme.link_active
        } else {
            theme.link_inactive
        })
        .hover(move |this| this.text_color(theme.link_active))
        .child(label_str)
        .on_mouse_up(
            MouseButton::Left,
            cx.listener(move |_view, _event, window, cx| {
                Navigator::push_in(window, cx, path_str.to_string());
            }),
        )
}

// ============================================================================
// Default Pages System
// ============================================================================

/// Theme palette for built-in fallback pages (404, loading, error) and `router_link`.
///
/// Applications such as ViDesktop can populate this from their active Stylix /
/// `vi-ui` theme via [`GlobalRouter::set_default_page_theme`] or
/// [`DefaultPages::with_theme`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefaultPageTheme {
    /// Page background color.
    pub background: Hsla,
    /// Primary heading text color.
    pub heading: Hsla,
    /// Body / detail text color.
    pub body: Hsla,
    /// Secondary / muted caption text color.
    pub muted: Hsla,
    /// Active and hover color for [`router_link`].
    pub link_active: Hsla,
    /// Inactive color for [`router_link`].
    pub link_inactive: Hsla,
}

impl Default for DefaultPageTheme {
    fn default() -> Self {
        Self {
            background: rgb(0x1e_1e_1e).into(),
            heading: rgb(0xff_ff_ff).into(),
            body: rgb(0xcc_cc_cc).into(),
            muted: rgb(0x88_88_88).into(),
            link_active: rgb(0x21_96_f3).into(),
            link_inactive: rgb(0x33_33_33).into(),
        }
    }
}

/// Configurable fallback pages for 404, loading, and error states.
///
/// Register custom renderers, customize built-in colors with [`with_theme`](Self::with_theme),
/// or fall back to the built-in minimalist pages.
///
/// # Examples
///
/// ```ignore
/// DefaultPages::new()
///     .with_not_found(|| gpui::div().child("Custom 404").into_any_element())
///     .with_error(|msg| gpui::div().child(msg.to_string()).into_any_element())
/// ```
#[must_use]
pub struct DefaultPages {
    /// Custom 404 not found page builder
    pub not_found: Option<Box<dyn Fn() -> AnyElement + Send + Sync>>,
    /// Custom loading page builder
    pub loading: Option<Box<dyn Fn() -> AnyElement + Send + Sync>>,
    /// Custom error page builder
    #[allow(clippy::type_complexity)]
    pub error: Option<Box<dyn Fn(&str) -> AnyElement + Send + Sync>>,
    /// Color palette used by the built-in fallback pages.
    pub theme: DefaultPageTheme,
}

impl DefaultPages {
    /// Create new default pages configuration with built-in defaults
    pub fn new() -> Self {
        Self {
            not_found: None,
            loading: None,
            error: None,
            theme: DefaultPageTheme::default(),
        }
    }

    /// Override the color palette used by built-in fallback pages.
    pub const fn with_theme(mut self, theme: DefaultPageTheme) -> Self {
        self.theme = theme;
        self
    }

    /// Set custom 404 not found page
    pub fn with_not_found<F>(mut self, builder: F) -> Self
    where
        F: Fn() -> AnyElement + Send + Sync + 'static,
    {
        self.not_found = Some(Box::new(builder));
        self
    }

    /// Set custom loading page
    pub fn with_loading<F>(mut self, builder: F) -> Self
    where
        F: Fn() -> AnyElement + Send + Sync + 'static,
    {
        self.loading = Some(Box::new(builder));
        self
    }

    /// Set custom error page
    pub fn with_error<F>(mut self, builder: F) -> Self
    where
        F: Fn(&str) -> AnyElement + Send + Sync + 'static,
    {
        self.error = Some(Box::new(builder));
        self
    }

    /// Render 404 not found page (custom or default)
    #[must_use]
    pub fn render_not_found(&self) -> AnyElement {
        self.not_found.as_ref().map_or_else(
            || default_not_found_page("", self.theme).into_any_element(),
            |b| b(),
        )
    }

    /// Render loading page (custom or default)
    #[must_use]
    pub fn render_loading(&self) -> AnyElement {
        self.loading.as_ref().map_or_else(
            || default_loading_page(self.theme).into_any_element(),
            |b| b(),
        )
    }

    /// Render error page (custom or default)
    #[must_use]
    pub fn render_error(&self, message: &str) -> AnyElement {
        self.error.as_ref().map_or_else(
            || default_error_page(message, self.theme).into_any_element(),
            |b| b(message),
        )
    }
}

impl Default for DefaultPages {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Built-in Default Pages
// ============================================================================

/// Built-in minimalist 404 page
fn default_not_found_page(path: &str, theme: DefaultPageTheme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .size_full()
        .bg(theme.background)
        .p_8()
        .gap_6()
        .child(
            div()
                .text_3xl()
                .font_weight(FontWeight::BOLD)
                .text_color(theme.heading)
                .child("404 — Page Not Found"),
        )
        .child(
            div()
                .text_base()
                .text_color(theme.body)
                .child(format!("No route matches: {path}")),
        )
}

/// Built-in minimalist loading page
fn default_loading_page(theme: DefaultPageTheme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .size_full()
        .bg(theme.background)
        .gap_4()
        .child(
            div()
                .text_xl()
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.heading)
                .child("Loading..."),
        )
        .child(
            div()
                .text_sm()
                .text_color(theme.muted)
                .child("Please wait"),
        )
}

/// Built-in minimalist error page
fn default_error_page(message: &str, theme: DefaultPageTheme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .size_full()
        .bg(theme.background)
        .p_8()
        .gap_6()
        .child(
            div()
                .text_2xl()
                .font_weight(FontWeight::BOLD)
                .text_color(theme.heading)
                .child("Something Went Wrong"),
        )
        .child(
            div()
                .text_base()
                .text_color(theme.body)
                .text_center()
                .max_w(px(500.))
                .line_height(relative(1.6))
                .child(message.to_string()),
        )
}

// ============================================================================
// Debug panel
// ============================================================================

/// A small read-only panel showing the router's state, for development.
///
/// Lists the current location, the matched route at every depth with its
/// parameters, the history with the cursor marked, any navigation waiting on
/// async guards, and the component cache size. Drop it anywhere in a view:
///
/// ```no_run
/// use gpui::prelude::*;
/// use gpui::*;
/// use gpui_navigator::{router_debug_panel, router_view};
///
/// struct AppShell;
///
/// impl Render for AppShell {
///     fn render(&mut self, window: &mut Window, cx: &mut Context<'_, Self>) -> impl IntoElement {
///         div()
///             .size_full()
///             .child(router_view(window, cx))
///             .when(cfg!(debug_assertions), |this| this.child(router_debug_panel(cx)))
///     }
/// }
/// ```
pub fn router_debug_panel(cx: &App) -> Div {
    render_debug_panel_for(cx.try_global::<GlobalRouter>())
}

/// Window-scoped variant of [`router_debug_panel`] showing the state of
/// `window`'s router (falling back to the global router).
pub fn router_debug_panel_in(window: &Window, cx: &App) -> Div {
    render_debug_panel_for(try_router_for_window(cx, window.window_handle().window_id()))
}

fn render_debug_panel_for(router: Option<&GlobalRouter>) -> Div {
    let panel = div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .text_xs()
        .font_family("monospace")
        .bg(rgba(0x0000_00cc))
        .text_color(rgb(0x00e0_e0e0));

    let Some(router) = router else {
        return panel.child("router: not initialized");
    };

    let mut panel = panel.child(format!("location: {}", router.current_path()));
    if let Some(pending) = router.pending_path() {
        panel = panel.child(format!("pending: {pending} (async guards)"));
    }

    panel = panel.child("match stack:");
    let stack = router.match_stack();
    if stack.is_empty() {
        panel = panel.child("  (no match → not found page)");
    }
    for entry in stack.entries() {
        let mut params: Vec<_> = entry
            .params
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        params.sort();
        let params = if params.is_empty() {
            String::new()
        } else {
            format!("  {{{}}}", params.join(", "))
        };
        panel = panel.child(format!(
            "  [{}] {}{}",
            entry.depth,
            if entry.route.config.path.is_empty() {
                "(index)"
            } else {
                &entry.route.config.path
            },
            params
        ));
    }

    let snapshot = router.history_snapshot();
    panel = panel.child(format!("history ({}):", snapshot.entries.len()));
    for (i, entry) in snapshot.entries.iter().enumerate() {
        let marker = if i == snapshot.current { "▶" } else { " " };
        panel = panel.child(format!(" {marker} {}", entry.path));
    }

    panel.child(format!("cached pages: {}", router.component_cache_len()))
}

#[cfg(test)]
mod tests {
    use super::RouterOutlet;

    #[test]
    fn test_outlet_creation() {
        let outlet = RouterOutlet::default();
        assert!(outlet.name.is_none());

        let named = RouterOutlet::named("sidebar");
        assert_eq!(named.name.as_deref(), Some("sidebar"));
    }

    #[test]
    fn test_outlet_name() {
        let outlet = RouterOutlet::new();
        assert!(outlet.name.is_none());

        let named = RouterOutlet::named("main");
        assert_eq!(named.name, Some("main".to_string()));
    }

    #[gpui::test]
    #[cfg(feature = "transition")]
    fn test_transition_none_and_zero_duration_clear_state_and_skip_exit_build(
        cx: &mut gpui::TestAppContext,
    ) {
        use crate::{init_router, Navigator, Route, Transition};
        use gpui::{AppContext as _, Context, IntoElement, ParentElement as _, Render, Window};
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        struct Shell {
            outlet: gpui::Entity<RouterOutlet>,
        }
        impl Render for Shell {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child(self.outlet.clone())
            }
        }

        let a_builds = Arc::new(AtomicUsize::new(0));
        let b_builds = Arc::new(AtomicUsize::new(0));
        let a_cnt = a_builds.clone();
        let b_cnt = b_builds.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(
                    Route::new("/a", move |_, _, _| {
                        a_cnt.fetch_add(1, Ordering::SeqCst);
                        gpui::div().child("a").into_any_element()
                    })
                    .transition(Transition::fade(300)),
                );
                router.add_route(
                    Route::new("/b", move |_, _, _| {
                        b_cnt.fetch_add(1, Ordering::SeqCst);
                        gpui::div().child("b").into_any_element()
                    })
                    .transition(Transition::fade(300)),
                );
                router.add_route(
                    Route::view("/none", || gpui::div().child("none").into_any_element())
                        .transition(Transition::None),
                );
                router.add_route(
                    Route::view("/zero", || gpui::div().child("zero").into_any_element())
                        .transition(Transition::fade(0)),
                );
            });
            Navigator::push(cx, "/a");
        });

        let outlet = cx.new(|_| RouterOutlet::new());
        let outlet_handle = outlet.clone();
        let window = cx.add_window(move |_, _| Shell {
            outlet: outlet_handle,
        });

        // Initial render at /a
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert_eq!(a_builds.load(Ordering::SeqCst), 1);

        // /a -> /b starts an active fade transition (builds /a once as exit)
        cx.update(|cx| Navigator::push(cx, "/b"));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert!(outlet.read_with(cx, |o, _| o.active_transition.is_some()));
        let b_before_none = b_builds.load(Ordering::SeqCst);

        // Mid-animation navigate to /none (Transition::None): must clear active_transition
        // AND skip build_exit_element (b_builds must NOT increment!).
        cx.update(|cx| Navigator::push(cx, "/none"));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert!(
            outlet.read_with(cx, |o, _| o.active_transition.is_none() && o.transition_start.is_none()),
            "Transition::None must clear in-flight active_transition"
        );
        assert_eq!(
            b_builds.load(Ordering::SeqCst),
            b_before_none,
            "Transition::None must skip build_exit_element"
        );

        // Navigate to /zero (duration_ms == 0): must not panic with NaN and must clear state.
        cx.update(|cx| Navigator::push(cx, "/zero"));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert!(outlet.read_with(cx, |o, _| o.active_transition.is_none()));
    }

    #[gpui::test]
    #[cfg(feature = "transition")]
    fn test_child_navigation_does_not_reanimate_parent_outlet(cx: &mut gpui::TestAppContext) {
        use crate::{init_router, Navigator, Route, Transition};
        use gpui::{AppContext as _, Context, IntoElement, ParentElement as _, Render, Window};

        struct Shell {
            parent_outlet: gpui::Entity<RouterOutlet>,
        }
        impl Render for Shell {
            fn render(&mut self, _: &mut Window, _: &mut Context<'_, Self>) -> impl IntoElement {
                gpui::div().child(self.parent_outlet.clone())
            }
        }

        let child_outlet = cx.new(|_| RouterOutlet::new());
        let child_for_route = child_outlet.clone();

        cx.update(|cx| {
            init_router(cx, |router| {
                router.add_route(
                    Route::new("/dashboard", move |_, _, _| {
                        gpui::div().child(child_for_route.clone()).into_any_element()
                    })
                    .transition(Transition::fade(300))
                    .child(
                        Route::view("a", || gpui::div().child("a").into_any_element())
                            .transition(Transition::fade(300))
                            .into(),
                    )
                    .child(
                        Route::view("b", || gpui::div().child("b").into_any_element())
                            .transition(Transition::fade(300))
                            .into(),
                    ),
                );
            });
            Navigator::push(cx, "/dashboard/a");
        });

        let parent_outlet = cx.new(|_| RouterOutlet::new());
        let parent_handle = parent_outlet.clone();
        let window = cx.add_window(move |_, _| Shell {
            parent_outlet: parent_handle,
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert!(parent_outlet.read_with(cx, |o, _| o.active_transition.is_none()));
        assert!(child_outlet.read_with(cx, |o, _| o.active_transition.is_none()));

        // Switch child route /dashboard/a -> /dashboard/b:
        // Child outlet animates; parent outlet stays untouched (no re-animation!).
        cx.update(|cx| Navigator::push(cx, "/dashboard/b"));
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();
        assert!(
            parent_outlet.read_with(cx, |o, _| o.active_transition.is_none()),
            "parent outlet must NOT re-animate when only a child route changes"
        );
        assert!(
            child_outlet.read_with(cx, |o, _| o.active_transition.is_some()),
            "child outlet should animate when switching sibling child routes"
        );
    }
}
