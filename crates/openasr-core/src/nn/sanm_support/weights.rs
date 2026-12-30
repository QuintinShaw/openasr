//! The common `enc.blk.*` / `tp.blk.*` SAN-M tensor layout.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SanmWeightStorage {
    Arena,
    Mapped,
}

impl SanmWeightStorage {
    pub(crate) fn is_mapped(self) -> bool {
        self == Self::Mapped
    }
}

// Keep loader order, names, and the memory planner's residency classification
// in one inventory. The caller owns admission and chooses whether to read or
// only look up a mapped weight; the four projections stay mapped in the graph.
macro_rules! sanm_layer_weights {
    ($($field:ident => ($suffix:literal, $storage:ident)),+ $(,)?) => {
        #[derive(Debug, Clone)]
        pub(crate) struct SanmLayerWeights<T> {
            $(pub $field: T,)+
        }

        impl<T> SanmLayerWeights<T> {
            pub(crate) fn load<E>(
                scope: &str,
                layer: usize,
                mut load: impl FnMut(&str, SanmWeightStorage) -> Result<T, E>,
            ) -> Result<Self, E> {
                let prefix = format!("{scope}.{layer}");
                Ok(Self {
                    $($field: load(&format!("{prefix}.{}", $suffix), SanmWeightStorage::$storage)?,)+
                })
            }

            pub(crate) fn for_each_mapped_mut(&mut self, mut visit: impl FnMut(&mut T)) {
                $(if SanmWeightStorage::$storage.is_mapped() {
                    visit(&mut self.$field);
                })+
            }
        }

        pub(crate) fn sanm_layer_tensor_names(
            scope: &str,
            layer: usize,
        ) -> impl Iterator<Item = (String, SanmWeightStorage)> + use<> {
            let prefix = format!("{scope}.{layer}");
            [$(($suffix, SanmWeightStorage::$storage),)+].into_iter().map(move |(suffix, storage)| {
                (format!("{prefix}.{suffix}"), storage)
            })
        }
    };
}

sanm_layer_weights! {
    attn_norm_weight => ("attn.norm.weight", Arena),
    attn_norm_bias => ("attn.norm.bias", Arena),
    attn_qkv_weight => ("attn.qkv.weight", Mapped),
    attn_qkv_bias => ("attn.qkv.bias", Arena),
    attn_out_weight => ("attn.out.weight", Mapped),
    attn_out_bias => ("attn.out.bias", Arena),
    attn_fsmn_weight => ("attn.fsmn.weight", Arena),
    ffn_norm_weight => ("ffn.norm.weight", Arena),
    ffn_norm_bias => ("ffn.norm.bias", Arena),
    ffn_up_weight => ("ffn.up.weight", Mapped),
    ffn_up_bias => ("ffn.up.bias", Arena),
    ffn_down_weight => ("ffn.down.weight", Mapped),
    ffn_down_bias => ("ffn.down.bias", Arena),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loader_and_memory_plan_agree_on_the_four_mapped_projections() {
        let mut loaded = Vec::new();
        let weights = SanmLayerWeights::load("tp.blk", 2, |name, storage| {
            loaded.push((name.to_owned(), storage));
            Ok::<_, std::convert::Infallible>(name.to_owned())
        })
        .unwrap();
        assert!(sanm_layer_tensor_names("tp.blk", 2).eq(loaded.iter().cloned()));
        assert_eq!(loaded.len(), 13);
        let mapped: Vec<_> = loaded
            .iter()
            .filter(|(_, storage)| *storage == SanmWeightStorage::Mapped)
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(
            mapped,
            [
                "tp.blk.2.attn.qkv.weight",
                "tp.blk.2.attn.out.weight",
                "tp.blk.2.ffn.up.weight",
                "tp.blk.2.ffn.down.weight",
            ]
        );
        assert_eq!(weights.attn_qkv_weight, mapped[0]);
        assert_eq!(weights.ffn_down_weight, mapped[3]);
    }
}
