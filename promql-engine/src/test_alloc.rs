//! The allocator of the unit tests, which can tell what a call asked for.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Watching;

#[global_allocator]
static WATCHING: Watching = Watching;

thread_local! {
    /// The most this thread may ask for at once, and the most it did.
    static LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    /// What it has more than it had, and the most that was.
    static HELD: Cell<isize> = const { Cell::new(0) };
    static MOST: Cell<isize> = const { Cell::new(0) };
}

// SAFETY: every call goes to `System` as it came, or is refused.
unsafe impl GlobalAlloc for Watching {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.set(LARGEST.get().max(layout.size()));
        if layout.size() > LIMIT.get() {
            return std::ptr::null_mut();
        }
        HELD.set(HELD.get() + layout.size() as isize);
        MOST.set(MOST.get().max(HELD.get()));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.set(HELD.get() - layout.size() as isize);
        System.dealloc(at, layout)
    }
}

/// Run `f`, and the largest allocation it asked for on this thread. One of more
/// than `limit` ends the process: a test must not take gigabytes to fail.
pub(crate) fn largest<T>(limit: usize, f: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.set(0);
    LIMIT.set(limit);
    let out = f();
    LIMIT.set(usize::MAX);
    (out, LARGEST.get())
}

/// Run `f`, and the most bytes this thread had at once beyond those before.
pub(crate) fn most<T>(f: impl FnOnce() -> T) -> (T, usize) {
    HELD.set(0);
    MOST.set(0);
    let out = f();
    (out, MOST.get() as usize)
}

/// Run `f`, and how much more this thread has after it than before.
pub(crate) fn kept<T>(f: impl FnOnce() -> T) -> (T, usize) {
    HELD.set(0);
    let out = f();
    (out, HELD.get().max(0) as usize)
}
