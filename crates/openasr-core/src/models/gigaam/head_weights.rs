//! Owned head tensors: raw ggml handles never cross this module's boundary.
use crate::ggml_runtime::{
    GgmlCpuGraphRunner, GgmlCpuTensor, GgmlStaticTensor, GgmlStaticTensorArena,
};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MatrixType {
    F32,
    F16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Matrix {
        width: usize,
        rows: usize,
        dtype: MatrixType,
    },
    Vector(usize),
}
// Two RNNT heads each have six matrices and five vectors; CTC is smaller.
const MAX_HEAD_ENTRIES: usize = 2 * (6 + 5);

struct Entry {
    name: crate::models::system_memory_owner::SystemMemoryOwner<String>,
    tensor: GgmlStaticTensor,
    shape: Shape,
}
// The containing actor must drop this arena before its shared runner.
pub(super) struct HeadWeights {
    arena: GgmlStaticTensorArena,
    entries: crate::models::system_memory_owner::SystemMemoryOwner<Vec<Entry>>,
}
// Borrowing keeps the runner alive while the arena is built or dropped on failure.
pub(super) struct HeadWeightBuilder<'a> {
    arena: GgmlStaticTensorArena,
    _runner: &'a RefCell<GgmlCpuGraphRunner>,
    entries: crate::models::system_memory_owner::SystemMemoryOwner<Vec<Entry>>,
    #[cfg(test)]
    pending: Vec<Vec<u8>>,
}
impl<'a> HeadWeightBuilder<'a> {
    pub(super) fn new(runner: &'a RefCell<GgmlCpuGraphRunner>) -> Result<Self, String> {
        let arena = runner
            .try_borrow()
            .map_err(|_| "GigaAM shared runner already in use".to_string())?
            .start_static_tensor_arena(1024 * 1024)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            arena,
            _runner: runner,
            entries: super::graph_host::admit_graph_host_vec(
                "gigaam.head.entries",
                MAX_HEAD_ENTRIES,
            )?,
            #[cfg(test)]
            pending: Vec::new(),
        })
    }
    #[cfg(test)]
    pub(super) fn matrix(
        &mut self,
        name: &str,
        width: usize,
        rows: usize,
        dtype: MatrixType,
        bytes: Vec<u8>,
    ) -> Result<(), String> {
        let len = width
            .checked_mul(rows)
            .and_then(|n| {
                n.checked_mul(match dtype {
                    MatrixType::F32 => 4,
                    MatrixType::F16 => 2,
                })
            })
            .ok_or("matrix size overflow")?;
        if name.is_empty()
            || self.entries.iter().any(|entry| entry.name.as_str() == name)
            || width == 0
            || rows == 0
            || bytes.len() != len
        {
            return Err("invalid GigaAM matrix metadata or payload".into());
        }
        self.matrix_descriptor(name, width, rows, dtype)?;
        self.pending.push(bytes);
        Ok(())
    }
    pub(super) fn matrix_descriptor(
        &mut self,
        name: &str,
        width: usize,
        rows: usize,
        dtype: MatrixType,
    ) -> Result<(), String> {
        if name.is_empty()
            || self.entries.iter().any(|entry| entry.name.as_str() == name)
            || width == 0
            || rows == 0
            || width
                .checked_mul(rows)
                .and_then(|n| {
                    n.checked_mul(match dtype {
                        MatrixType::F32 => 4,
                        MatrixType::F16 => 2,
                    })
                })
                .is_none()
        {
            return Err("invalid GigaAM matrix metadata".into());
        }
        let tensor = match dtype {
            MatrixType::F32 => self
                .arena
                .new_tensor_2d_f32(width, rows, "GigaAM head matrix"),
            MatrixType::F16 => self
                .arena
                .new_tensor_2d_f16(width, rows, "GigaAM head matrix"),
        }
        .map_err(|e| e.to_string())?;
        let name = super::graph_host::admit_graph_host_string("gigaam.head.name", name)?;
        super::graph_host::push_admitted(
            &mut self.entries,
            Entry {
                name,
                tensor,
                shape: Shape::Matrix { width, rows, dtype },
            },
            MAX_HEAD_ENTRIES,
        )?;
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn vector(
        &mut self,
        name: &str,
        width: usize,
        bytes: Vec<u8>,
    ) -> Result<(), String> {
        let len = width.checked_mul(4).ok_or("vector size overflow")?;
        if name.is_empty()
            || self.entries.iter().any(|entry| entry.name.as_str() == name)
            || width == 0
            || bytes.len() != len
        {
            return Err("invalid GigaAM vector metadata or payload".into());
        }
        self.vector_descriptor(name, width)?;
        self.pending.push(bytes);
        Ok(())
    }
    pub(super) fn vector_descriptor(&mut self, name: &str, width: usize) -> Result<(), String> {
        if name.is_empty()
            || self.entries.iter().any(|entry| entry.name.as_str() == name)
            || width == 0
            || width.checked_mul(4).is_none()
        {
            return Err("invalid GigaAM vector metadata".into());
        }
        let tensor = self
            .arena
            .new_tensor_1d_f32(width, "GigaAM head vector")
            .map_err(|e| e.to_string())?;
        let name = super::graph_host::admit_graph_host_string("gigaam.head.name", name)?;
        super::graph_host::push_admitted(
            &mut self.entries,
            Entry {
                name,
                tensor,
                shape: Shape::Vector(width),
            },
            MAX_HEAD_ENTRIES,
        )?;
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn finish(mut self) -> Result<HeadWeights, String> {
        if self.pending.len() != self.entries.len() {
            return Err("GigaAM head staged payload count mismatch".into());
        }
        for (entry, bytes) in self.entries.iter().zip(&self.pending) {
            self.arena
                .set_bytes_slice(entry.tensor, bytes, "GigaAM head weight")
                .map_err(|e| e.to_string())?;
        }
        Ok(HeadWeights {
            arena: self.arena,
            entries: self.entries,
        })
    }
    /// All descriptors exist before the first native upload. The callback
    /// reads each payload from the original preflight mapping; no head-sized
    /// staging copy is retained.
    pub(super) fn finish_from_source(
        mut self,
        mut upload: impl FnMut(&str, &mut GgmlStaticTensorArena, GgmlStaticTensor) -> Result<(), String>,
    ) -> Result<HeadWeights, String> {
        #[cfg(test)]
        if !self.pending.is_empty() {
            return Err("mixed GigaAM head construction modes".into());
        }
        for entry in self.entries.iter() {
            if crate::ggml_runtime::thread_job_cancel_requested() {
                return Err("GigaAM head upload canceled".into());
            }
            upload(&entry.name, &mut self.arena, entry.tensor)?;
        }
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM head upload canceled".into());
        }
        Ok(HeadWeights {
            arena: self.arena,
            entries: self.entries,
        })
    }
}
impl HeadWeights {
    pub(super) fn require_runner(
        &self,
        runner: &RefCell<GgmlCpuGraphRunner>,
    ) -> Result<(), String> {
        let runner = runner
            .try_borrow()
            .map_err(|_| "GigaAM shared runner already in use".to_string())?;
        if !self.arena.belongs_to_runner(&runner) {
            return Err("GigaAM head weights belong to another runner".into());
        }
        Ok(())
    }

    /// Add admitted host descriptors and native arena leases.
    pub(super) fn add_host_cache_weight(
        &self,
        weight: &mut crate::models::system_memory_owner::NestedHostCacheWeight,
    ) -> Result<(), String> {
        weight.add_owner(&self.entries)?;
        for entry in self.entries.iter() {
            weight.add_owner(&entry.name)?;
        }
        self.arena.add_host_cache_weight(weight)?;
        Ok(())
    }

    /// Diagnostic Vec/String capacities already covered by their own leases;
    /// do not add them again to a surrounding runtime-owner quote.
    #[cfg(test)]
    pub(super) fn entry_capacity_bytes(&self) -> Result<u64, String> {
        let mut capacity = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        capacity.add_vec(&self.entries, "GigaAM head entries")?;
        for entry in self.entries.iter() {
            capacity.add_string(&entry.name, "GigaAM head name")?;
        }
        Ok(capacity.finish())
    }
    pub(super) fn matrix(&self, name: &str, width: usize, rows: usize) -> Result<usize, String> {
        let i = self
            .entries
            .iter()
            .position(|entry| entry.name.as_str() == name)
            .ok_or_else(|| format!("missing GigaAM tensor {name}"))?;
        match self.entries[i].shape {
            Shape::Matrix {
                width: w, rows: r, ..
            } if w == width && r == rows => Ok(i),
            _ => Err(format!("invalid GigaAM matrix shape/type {name}")),
        }
    }
    pub(super) fn vector(&self, name: &str, width: usize) -> Result<usize, String> {
        let i = self
            .entries
            .iter()
            .position(|entry| entry.name.as_str() == name)
            .ok_or_else(|| format!("missing GigaAM tensor {name}"))?;
        if self.entries[i].shape != Shape::Vector(width) {
            return Err(format!("invalid GigaAM vector shape/type {name}"));
        }
        Ok(i)
    }
    #[cfg(test)]
    pub(super) fn matrix_type(&self, name: &str) -> Option<MatrixType> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.name.as_str() == name)?;
        match entry.shape {
            Shape::Matrix { dtype, .. } => Some(dtype),
            Shape::Vector(_) => None,
        }
    }
    pub(super) fn tensor(&self, index: usize) -> GgmlCpuTensor<'_> {
        self.arena.graph_tensor(self.entries[index].tensor)
    }
}
