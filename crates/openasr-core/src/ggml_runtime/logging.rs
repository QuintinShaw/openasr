use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_int, c_void},
    io::Write,
    sync::Once,
};

const GGML_LOG_LEVEL_WARN: c_int = 3;
const GGML_LOG_LEVEL_ERROR: c_int = 4;
const GGML_LOG_LEVEL_CONT: c_int = 5;

unsafe extern "C" {
    fn ggml_log_set(
        callback: unsafe extern "C" fn(c_int, *const c_char, *mut c_void),
        data: *mut c_void,
    );
}

/// Opt the CLI process into warning/error output. Call once at startup before
/// spawning native work: ggml's callback is global, not per backend. Library
/// hosts retain ggml's default unless they explicitly opt in.
pub fn configure_cli_logging() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        if !crate::stage_timing::diagnostics().graph {
            // SAFETY: static callback, no borrowed state or user data.
            unsafe { ggml_log_set(log_message, std::ptr::null_mut()) };
        }
    });
}

fn visible(level: c_int) -> bool {
    // Fragments from one worker must not inherit a different worker's severity.
    thread_local! { static PREVIOUS: Cell<bool> = const { Cell::new(false) }; }
    PREVIOUS
        .try_with(|previous| {
            if level != GGML_LOG_LEVEL_CONT {
                previous.set(matches!(level, GGML_LOG_LEVEL_WARN | GGML_LOG_LEVEL_ERROR));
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
fn graph_diagnostics_controls_native_logging() {
    type Callback = unsafe extern "C" fn(c_int, *const c_char, *mut c_void);
    unsafe extern "C" {
        fn ggml_log_get(callback: *mut Option<Callback>, data: *mut *mut c_void);
    }
    unsafe extern "C" fn sentinel(_: c_int, _: *const c_char, _: *mut c_void) {}
    const CHILD: &str = "OPENASR_LOGGING_TEST_CHILD";
    if let Some(expected) = std::env::var_os(CHILD) {
        // The callback is process-global; this branch only runs in a child process.
        unsafe { ggml_log_set(sentinel, std::ptr::null_mut()) };
        configure_cli_logging();
        let mut callback: Option<Callback> = None;
        let mut data = std::ptr::null_mut();
        unsafe { ggml_log_get(&mut callback, &mut data) };
        let retained =
            callback.is_some_and(|callback| std::ptr::fn_addr_eq(callback, sentinel as Callback));
        assert_eq!(retained, expected == "graph");
        return;
    }
    for (categories, expected) in [("", "quiet"), ("timing", "quiet"), ("graph", "graph")] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ggml_runtime::logging::graph_diagnostics_controls_native_logging",
                "--nocapture",
            ])
            .env(CHILD, expected)
            .env("OPENASR_DIAGNOSTICS", categories)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}

#[test]
fn continuations_follow_the_last_level_on_the_same_thread() {
    use {GGML_LOG_LEVEL_CONT as CONT, GGML_LOG_LEVEL_ERROR as ERROR};
    assert!(!visible(2));
    assert!(!visible(CONT));
    assert!(visible(ERROR));
    assert!(!std::thread::spawn(|| visible(CONT)).join().unwrap());
    assert!(visible(CONT));
    assert!(visible(CONT));
    assert!(!visible(1));
    assert!(!visible(CONT));
}
