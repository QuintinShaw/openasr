//! Bind helper lifetimes to the CLI, including on cancellation or a driver abort.
use anyhow::Result;
use std::ptr::null;
use windows_sys::Win32::{
    Foundation::CloseHandle,
    System::{
        JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        },
        Threading::GetCurrentProcess,
    },
};

fn job_error(context: &str) -> anyhow::Error {
    anyhow::anyhow!("{context}: {}", std::io::Error::last_os_error())
}

pub(crate) fn contain_children() -> Result<()> {
    // SAFETY: null security attributes/name request a private Job Object.
    let handle = unsafe { CreateJobObjectW(null(), null()) };
    if handle.is_null() {
        return Err(job_error("could not create CLI Job Object"));
    }
    let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: `limits` has the exact structure required by the selected
    // information class and remains alive for the call.
    let configured = unsafe {
        SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            std::mem::size_of_val(&limits) as u32,
        )
    };
    if configured == 0 {
        // This process has not been assigned yet, so closing on setup
        // failure cannot terminate it.
        unsafe { CloseHandle(handle) };
        return Err(job_error("could not configure Job Object kill-on-close"));
    }
    // SAFETY: GetCurrentProcess is a valid pseudo-handle for assignment.
    let assigned = unsafe { AssignProcessToJobObject(handle, GetCurrentProcess()) };
    if assigned == 0 {
        unsafe { CloseHandle(handle) };
        return Err(job_error("could not assign CLI to its Job Object"));
    }
    // The OS must close this handle at process exit. Closing it now would kill the caller too.
    Ok(())
}
