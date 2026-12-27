//! Optional CPU plugin queries. No direct references to symbols absent in older plugins.
use super::ffi;
use std::ffi::{CStr, c_void};
use std::ptr::NonNull;

#[derive(Default)]
#[repr(C)]
struct Init {
    size: u32,
    reserved: u32,
    temporary: usize,
    context: usize,
    object: usize,
    retained: usize,
    peak: usize,
}

#[derive(Default)]
#[repr(C)]
struct Context {
    size: u32,
    reserved: u32,
    context: usize,
    aligned: usize,
    buffer: usize,
    total: usize,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct Graph {
    size: u32,
    threads: u32,
    pub before: usize,
    pub after: usize,
    replacement: usize,
    delta: usize,
    temporary: usize,
    pool: usize,
    pub transient: usize,
    peak: usize,
}

type InitQuery = unsafe extern "C" fn(*mut Init) -> bool;
type ContextQuery = unsafe extern "C" fn(ffi::GgmlInitParams, *mut Context) -> bool;
type GraphQuery = unsafe extern "C" fn(*mut c_void, *const c_void, *mut Graph) -> bool;

// SAFETY: device belongs to a loaded CPU registry. Its proc names are versioned.
unsafe fn proc(
    device: ffi::GgmlBackendDevRaw,
    name: &CStr,
) -> Result<NonNull<c_void>, &'static str> {
    if device.is_null() {
        return Err("missing CPU device");
    }
    let reg = unsafe { ffi::ggml_backend_dev_backend_reg(device) };
    if reg.is_null() {
        return Err("missing CPU registry");
    }
    NonNull::new(unsafe { ffi::ggml_backend_reg_get_proc_address(reg, name.as_ptr()) })
        .ok_or("CPU plugin lacks allocation requirements v1")
}

type BaseBufferCapability = unsafe extern "C" fn() -> bool;

fn require_atomic_buffer(capability: Option<BaseBufferCapability>) -> Result<(), &'static str> {
    let atomic = capability.ok_or("CPU base lacks failure-atomic buffer allocation")?;
    // This versioned query accepts no arguments and has no lifetime state.
    if !unsafe { atomic() } {
        return Err("CPU base does not guarantee failure-atomic buffer allocation");
    }
    Ok(())
}

unsafe fn require_base_buffer(
    lookup: unsafe extern "C" fn(*mut c_void, *const std::ffi::c_char) -> *mut c_void,
) -> Result<(), &'static str> {
    // Only the base library owns buffer construction. A new plugin loading
    // successfully is not evidence that an older base refunds the payload
    // when allocating the buffer control object fails.
    let base = unsafe {
        lookup(
            std::ptr::null_mut(),
            c"ggml_backend_cpu_buffer_failure_atomic_v1".as_ptr(),
        )
    };
    require_atomic_buffer(
        NonNull::new(base).map(|p| unsafe {
            std::mem::transmute::<*mut c_void, BaseBufferCapability>(p.as_ptr())
        }),
    )
}

pub(super) unsafe fn init(device: ffi::GgmlBackendDevRaw) -> Result<usize, &'static str> {
    unsafe { require_base_buffer(ffi::ggml_backend_reg_get_proc_address)? };
    let query = unsafe { proc(device, c"ggml_backend_cpu_init_requirements_v1")? };
    unsafe { proc(device, c"ggml_context_allocation_requirements_v1")? };
    unsafe { proc(device, c"ggml_backend_cpu_graph_requirements_v1")? };
    unsafe { proc(device, c"ggml_cpu_buffer_control_bytes_v1")? };
    unsafe { proc(device, c"ggml_cpu_threadpool_requirements_v1")? };
    let query: InitQuery = unsafe { std::mem::transmute(query.as_ptr()) };
    let mut q = Init {
        size: size_of::<Init>() as u32,
        ..Default::default()
    };
    if !unsafe { query(&mut q) }
        || q.size as usize != size_of::<Init>()
        || q.reserved != 0
        || q.temporary == 0
        || q.context == 0
        || q.object == 0
        || q.context.checked_add(q.object) != Some(q.retained)
        || q.peak != q.retained.max(q.temporary)
        || q.peak != q.retained
    {
        return Err("invalid CPU initialization requirements");
    }
    Ok(q.retained)
}

pub(super) unsafe fn buffer_control(backend: NonNull<c_void>) -> Result<usize, &'static str> {
    let device = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let query = unsafe { proc(device, c"ggml_cpu_buffer_control_bytes_v1")? };
    let query: unsafe extern "C" fn() -> usize = unsafe { std::mem::transmute(query.as_ptr()) };
    match unsafe { query() } {
        0 => Err("invalid CPU buffer control size"),
        bytes => Ok(bytes),
    }
}

pub(super) unsafe fn context(
    backend: NonNull<c_void>,
    params: ffi::GgmlInitParams,
) -> Result<usize, &'static str> {
    let device = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let query = unsafe { proc(device, c"ggml_context_allocation_requirements_v1")? };
    let query: ContextQuery = unsafe { std::mem::transmute(query.as_ptr()) };
    let mut q = Context {
        size: size_of::<Context>() as u32,
        ..Default::default()
    };
    if !unsafe { query(params, &mut q) }
        || q.size as usize != size_of::<Context>()
        || q.reserved != 0
        || q.context == 0
        || q.aligned < params.mem_size
        || q.buffer != q.aligned
        || q.context.checked_add(q.buffer) != Some(q.total)
    {
        return Err("invalid CPU context requirements");
    }
    Ok(q.total)
}

pub(super) unsafe fn graph(
    backend: NonNull<c_void>,
    graph: NonNull<c_void>,
) -> Result<Graph, &'static str> {
    let device = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let query = unsafe { proc(device, c"ggml_backend_cpu_graph_requirements_v1")? };
    let query: GraphQuery = unsafe { std::mem::transmute(query.as_ptr()) };
    let mut q = Graph {
        size: size_of::<Graph>() as u32,
        ..Default::default()
    };
    if !unsafe { query(backend.as_ptr(), graph.as_ptr(), &mut q) }
        || q.size as usize != size_of::<Graph>()
        || q.threads == 0
        || q.temporary == 0
        || q.pool == 0
        || q.transient != q.temporary.max(q.pool)
        || q.after.checked_sub(q.before) != Some(q.delta)
        || q.replacement != (if q.delta == 0 { 0 } else { q.after })
        || q.delta
            .checked_add(q.transient)
            .map(|v| v.max(q.replacement))
            != Some(q.peak)
    {
        return Err("invalid CPU graph requirements");
    }
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_base_cannot_borrow_atomic_buffer_support_from_plugin() {
        unsafe extern "C" fn supported() -> bool {
            true
        }
        unsafe extern "C" fn lookup(reg: *mut c_void, _: *const std::ffi::c_char) -> *mut c_void {
            if reg.is_null() {
                std::ptr::null_mut()
            } else {
                supported as *mut c_void
            }
        }
        assert_eq!(
            unsafe { require_base_buffer(lookup) },
            Err("CPU base lacks failure-atomic buffer allocation")
        );
    }

    #[test]
    fn bounded_cpu_requires_positive_base_capability_even_with_new_plugin() {
        unsafe extern "C" fn refused() -> bool {
            false
        }
        unsafe extern "C" fn supported() -> bool {
            true
        }
        assert!(require_atomic_buffer(None).is_err());
        assert!(require_atomic_buffer(Some(refused)).is_err());
        assert!(require_atomic_buffer(Some(supported)).is_ok());
    }
}
