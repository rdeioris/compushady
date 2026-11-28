//! What each slot of a pipeline holds (core side), so recorded commands know their accesses.

use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::ResourceImpl;
use crate::types::BindingClass;

#[derive(Clone, Default)]
pub(crate) struct BindingTable {
    slots: HashMap<(BindingClass, u32), Arc<dyn ResourceImpl>>,
}

impl BindingTable {
    pub fn new(cbv: &[Arc<dyn ResourceImpl>], srv: &[Arc<dyn ResourceImpl>], uav: &[Arc<dyn ResourceImpl>]) -> Self {
        let mut t = Self::default();
        for (class, list) in [(BindingClass::Cbv, cbv), (BindingClass::Srv, srv), (BindingClass::Uav, uav)] {
            for (i, r) in list.iter().enumerate() {
                t.slots.insert((class, i as u32), r.clone());
            }
        }
        t
    }

    pub fn set(&mut self, class: BindingClass, slot: u32, r: Arc<dyn ResourceImpl>) {
        self.slots.insert((class, slot), r);
    }

    pub fn iter(&self) -> impl Iterator<Item = (BindingClass, u32, &Arc<dyn ResourceImpl>)> {
        self.slots.iter().map(|((c, s), r)| (*c, *s, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ResourceInfo;
    use crate::copy::ResolvedCopy;
    use crate::types::HeapType;
    use std::any::Any;

    struct Dummy(ResourceInfo);

    impl ResourceImpl for Dummy {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn info(&self) -> &ResourceInfo {
            &self.0
        }
        fn write(&self, _offset: u64, _data: &[u8]) -> crate::Result<()> {
            unimplemented!()
        }
        fn read(&self, _offset: u64, _out: &mut [u8]) -> crate::Result<()> {
            unimplemented!()
        }
        fn copy_to(&self, _dst: &dyn ResourceImpl, _copy: &ResolvedCopy) -> crate::Result<()> {
            unimplemented!()
        }
    }

    /// A dummy resource told apart from the others by its size.
    fn dummy(size: u64) -> Arc<dyn ResourceImpl> {
        Arc::new(Dummy(ResourceInfo { texture: None, buffer: None, size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default }))
    }

    #[test]
    fn set_replaces_a_slot() {
        let mut t = BindingTable::new(&[dummy(1)], &[], &[dummy(2)]);
        t.set(BindingClass::Uav, 0, dummy(3));
        let mut entries: Vec<_> = t.iter().map(|(c, s, r)| (c, s, r.info().size)).collect();
        entries.sort_by_key(|e| e.2);
        assert_eq!(entries, vec![(BindingClass::Cbv, 0, 1), (BindingClass::Uav, 0, 3)]);
    }
}
