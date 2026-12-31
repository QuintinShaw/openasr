use super::{env_var_truthy, ffi};
use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_int, c_void},
    io::Write,
    sync::Once,
};

/// Opt the CLI process into warning/error output. Call once at startup before
/// spawning native work: ggml's callback is global, not per backend. Library
/// hosts retain ggml's default unless they explicitly opt in.
pub fn configure_cli_logging() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        if !env_var_truthy("OPENASR_LOG_GGML_BACKEND_INIT") {
            // SAFETY: static callback, no borrowed state or user data.
            unsafe { ffi::ggml_log_set(log_message, std::ptr::null_mut()) };
        }
    });
}

fn visible(level: c_int) -> bool {
    // Fragments from one worker must not inherit a different worker's severity.
    thread_local! { static PREVIOUS: Cell<bool> = const { Cell::new(false) }; }
    PREVIOUS
        .try_with(|previous| {
            if level != ffi::GGML_LOG_LEVEL_CONT {
                previous.set(matches!(
                    level,
                    ffi::GGML_LOG_LEVEL_WARN | ffi::GGML_LOG_LEVEL_ERROR
                ));
            }
            previous.get()
        })
        .unwrap_or(false)
}

unsafe extern "C" fn log_message(level: c_int, text: *const c_char, _: *mut c_void) {
    if visible(level) && !text.is_null() {
        // SAFETY: ggml supplies a NUL-terminated string for the callback's duration.
        let bytes = unsafe { CStr::from_ptr(text) }.to_bytes();
        let _ = std::io::stderr().lock().write_all(bytes);
    }
}

#[test]
fn continuations_follow_the_last_level_on_the_same_thread() {
    use ffi::{GGML_LOG_LEVEL_CONT as CONT, GGML_LOG_LEVEL_ERROR as ERROR};
    assert!(!visible(2));
    assert!(!visible(CONT));
    assert!(visible(ERROR));
    assert!(!std::thread::spawn(|| visible(CONT)).join().unwrap());
    assert!(visible(CONT));
    assert!(visible(CONT));
    assert!(!visible(1));
    assert!(!visible(CONT));
}
