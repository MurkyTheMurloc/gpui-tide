//! Tests of notifications sent while a window runs its focus listeners. See
//! [`crate::fast::focus_phase`].

use std::{cell::Cell, rc::Rc};

use crate::{
    Context, FocusHandle, InteractiveElement as _, IntoElement, ParentElement as _, Render,
    Styled as _, TestAppContext, Window, WindowHandle, div, px,
};

/// A field that notes in its focus listener that it was focused, and shows
/// what it noted in `shown` as it renders.
struct Field {
    handle: FocusHandle,
    focused: bool,
    shown: Rc<Cell<bool>>,
}

impl Render for Field {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.shown.set(self.focused);
        div()
            .size_full()
            .child(div().w(px(50.)).h(px(50.)).track_focus(&self.handle))
    }
}

/// A window holding a [`Field`], and what it last showed.
fn field(cx: &mut TestAppContext) -> (WindowHandle<Field>, Rc<Cell<bool>>) {
    let shown = Rc::new(Cell::new(false));
    let window = cx.add_window({
        let shown = shown.clone();
        move |window, cx| {
            let handle = cx.focus_handle();
            cx.on_focus(&handle, window, |field: &mut Field, _, cx| {
                field.focused = true;
                cx.notify();
            })
            .detach();
            Field {
                handle,
                focused: false,
                shown,
            }
        }
    });
    window
        .update(cx, |_, window, _| window.activate_window())
        .unwrap();
    cx.executor().run_until_parked();
    (window, shown)
}

fn focus(cx: &mut TestAppContext, window: WindowHandle<Field>) {
    window
        .update(cx, |field, window, cx| {
            let handle = field.handle.clone();
            window.focus(&handle, cx);
        })
        .unwrap();
    cx.executor().run_until_parked();
}

/// A view that changes and notifies itself in a focus listener, which runs
/// after the frame showing the new focus was drawn, is drawn again: the
/// window does not keep showing it as it was before the listener ran.
#[crate::test]
fn a_view_notified_by_a_focus_listener_is_drawn_again(cx: &mut TestAppContext) {
    let (window, shown) = field(cx);
    focus(cx, window);
    assert!(
        shown.get(),
        "the frame after the focus listener shows what it changed"
    );
}

/// An observer of a view notified in a focus listener hears of it.
#[crate::test]
fn an_observer_hears_a_view_notified_by_a_focus_listener(cx: &mut TestAppContext) {
    let (window, _) = field(cx);
    let heard = Rc::new(Cell::new(0));
    let entity = window.update(cx, |_, _, cx| cx.entity()).unwrap();
    let _observing = cx.update({
        let heard = heard.clone();
        move |cx| cx.observe(&entity, move |_, _| heard.set(heard.get() + 1))
    });
    focus(cx, window);
    assert_eq!(heard.get(), 1);
}
