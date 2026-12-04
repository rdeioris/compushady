//! What each slot of a pipeline holds (core side), so recorded commands know their accesses.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::{RecordedBindings, ResourceImpl};
use crate::types::BindingClass;

/// Shared between the pipeline and the commands that recorded it: a snapshot is a reference
/// count, and a `set` after one copies the slots.
#[derive(Clone, Default)]
pub(crate) struct BindingTable {
    slots: Arc<HashMap<(BindingClass, u32), Arc<dyn ResourceImpl>>>,
    /// The holes the pipeline was created with: slots no resource of the shader has.
    holes: Arc<Vec<(BindingClass, u32)>>,
}

impl BindingTable {
    /// The slots of `cbv`, `srv` and `uav`, holes (`None`) left empty.
    pub fn new(cbv: &[Option<Arc<dyn ResourceImpl>>], srv: &[Option<Arc<dyn ResourceImpl>>], uav: &[Option<Arc<dyn ResourceImpl>>]) -> Self {
        let mut slots = HashMap::new();
        let mut holes = Vec::new();
        for (class, list) in [(BindingClass::Cbv, cbv), (BindingClass::Srv, srv), (BindingClass::Uav, uav)] {
            for (i, r) in list.iter().enumerate() {
                match r {
                    Some(r) => {
                        slots.insert((class, i as u32), r.clone());
                    }
                    None => holes.push((class, i as u32)),
                }
            }
        }
        Self { slots: Arc::new(slots), holes: Arc::new(holes) }
    }

    pub fn set(&mut self, class: BindingClass, slot: u32, r: Arc<dyn ResourceImpl>) {
        Arc::make_mut(&mut self.slots).insert((class, slot), r);
    }

    pub fn iter(&self) -> impl Iterator<Item = (BindingClass, u32, &Arc<dyn ResourceImpl>)> {
        self.slots.iter().map(|((c, s), r)| (*c, *s, r))
    }
}

/// A pipeline's binding table and a stamp that changes with every bind: a command list reuses
/// the last snapshot it took while the stamp is the one it was taken at, instead of taking the
/// lock and copying again. Stamps are unique in the process, so equal stamps also mean the same
/// pipeline.
pub(crate) struct Bindings {
    table: Mutex<BindingTable>,
    stamp: AtomicU64,
}

/// What a command records of a pipeline's bindings: frozen in the backend, and as the tracker
/// sees them, with the stamp they were taken at.
#[derive(Clone)]
pub(crate) struct Snapshot {
    pub stamp: u64,
    pub recorded: RecordedBindings,
    pub table: BindingTable,
}

fn next_stamp() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Bindings {
    pub fn new(table: BindingTable) -> Self {
        Self { table: Mutex::new(table), stamp: AtomicU64::new(next_stamp()) }
    }

    /// The stamp now: a bind that returned before this call has changed it.
    pub fn stamp(&self) -> u64 {
        self.stamp.load(Ordering::Acquire)
    }

    /// The bindings now, with `recorded` freezing the backend's under the table lock (so that
    /// the backend and the table agree).
    pub fn snapshot(&self, recorded: impl FnOnce() -> RecordedBindings) -> Snapshot {
        let table = self.table.lock().unwrap();
        Snapshot { stamp: self.stamp.load(Ordering::Relaxed), recorded: recorded(), table: table.clone() }
    }

    /// What slot `slot` of `class` holds now (`None`: nothing, or a hole).
    pub fn get(&self, class: BindingClass, slot: u32) -> Option<Arc<dyn ResourceImpl>> {
        self.table.lock().unwrap().slots.get(&(class, slot)).cloned()
    }

    /// Bind `r` with `backend` (the backend's own bind) under the table lock, and change the stamp.
    pub fn bind(&self, class: BindingClass, index: u32, r: &Arc<dyn ResourceImpl>, backend: impl FnOnce() -> crate::Result<()>) -> crate::Result<()> {
        let mut table = self.table.lock().unwrap();
        if table.holes.contains(&(class, index)) {
            let letter = match class {
                BindingClass::Cbv => 'b',
                BindingClass::Srv => 't',
                BindingClass::Uav => 'u',
                BindingClass::Sampler => 's',
            };
            return Err(crate::Error::Value(format!("{letter}{index} is a hole: no resource of the shader is there (the compiler dropped an unused one), nothing can be bound to it")));
        }
        let result = backend();
        if result.is_ok() {
            table.set(class, index, r.clone());
        }
        // Even after an error: the backend may have changed something.
        self.stamp.store(next_stamp(), Ordering::Release);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ResourceInfo;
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
    }

    /// A dummy resource told apart from the others by its size.
    fn dummy(size: u64) -> Arc<dyn ResourceImpl> {
        Arc::new(Dummy(ResourceInfo { texture: None, buffer: None, size, heap_size: size, row_pitch: 0, heap_type: HeapType::Default }))
    }

    #[test]
    fn set_replaces_a_slot() {
        let mut t = BindingTable::new(&[Some(dummy(1))], &[None], &[Some(dummy(2))]);
        t.set(BindingClass::Uav, 0, dummy(3));
        let mut entries: Vec<_> = t.iter().map(|(c, s, r)| (c, s, r.info().size)).collect();
        entries.sort_by_key(|e| e.2);
        assert_eq!(entries, vec![(BindingClass::Cbv, 0, 1), (BindingClass::Uav, 0, 3)]);
    }
}
