//! Stretches of neighbouring nodes that a `Runner` gives to the GPU, each compiled as a small
//! `Session` for the shapes of one run and kept for the next.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::cpu::Room;
use super::runner::{Graph, Scope};
use super::stretch::{Key, Prepared, Refused, Stop, Stretch, Takes, prepare, takes, work};
use super::value::{Array, Value, count};
use super::{ElementType, Session};
use crate::{Buffer, BufferDesc, CopyRegion, Device, Error, Fence, HeapType, Result};

/// The most nodes of a stretch: it is looked for again after every node that is refused.
const MOST_NODES: usize = 1024;
/// The compiled islands kept for one first node: one for each set of shapes.
const MOST_KEPT: usize = 4;
/// After this many runs in a row that found no compiled island, there are no more tries.
const MOST_MISSES: u32 = 8;
/// The compiled islands of one set of shapes that wait for a run: more were for as many threads. A
/// loop uses three: what one has made is read by the next one, and a value from outside stays where
/// the first pass has put it. One in another loop can use more, and as many are then kept.
const MOST_IDLE: usize = 3;
const NO_ROOM: &str = "more memory than the run may take";
pub(super) const NOTHING: &str = "nothing to compute on the GPU";
const NEW_SHAPES: &str = "its shapes change with every run, or what a session needs as constants";

/// A value of a run: in the memory of the CPU, on the GPU, or both. Its clones share them.
#[derive(Clone)]
pub(crate) struct Slot {
    cpu: Arc<OnceLock<Value>>,
    gpu: Arc<Mutex<Option<Held>>>,
    /// What `fits` has found.
    fits: Arc<OnceLock<bool>>,
    /// The same in every run: an initializer, or what a Constant gives. An island has it built in,
    /// and does not look at it again.
    pub fixed: bool,
}

/// A tensor in a buffer of an island, which lives as long as something reads it.
#[derive(Clone)]
struct Held {
    buffer: Buffer,
    element_type: ElementType,
    shape: Vec<usize>,
    /// Where the CPU reads it, of what an island has made: the rest is on the CPU too.
    readback: Option<Buffer>,
    _island: Arc<Lent>,
}

impl From<Value> for Slot {
    fn from(value: Value) -> Slot {
        Slot {
            cpu: Arc::new(OnceLock::from(value)),
            gpu: Arc::default(),
            fits: Arc::default(),
            fixed: false,
        }
    }
}

impl Slot {
    pub fn fixed(value: Value) -> Slot {
        Slot {
            fixed: true,
            ..Slot::from(value)
        }
    }

    /// The value as an If gives it: the other branch gives another one.
    pub fn of_this_run(self) -> Slot {
        if !self.fixed {
            return self;
        }
        // Not with the place on the GPU, which would outlive the run.
        Slot {
            gpu: Arc::default(),
            fixed: false,
            ..self
        }
    }

    /// The value, which `Gpu::fetch` has brought to the CPU if it was not there.
    pub fn value(&self) -> &Value {
        self.cpu.get().expect("fetched before it is read")
    }

    /// The value, which is copied only if something else has this slot too.
    pub fn into_value(self) -> Value {
        match Arc::try_unwrap(self.cpu) {
            Ok(cell) => cell.into_inner().expect("fetched before it is read"),
            Err(shared) => shared.get().expect("fetched before it is read").clone(),
        }
    }

    /// The memory of a copy of the value: tensors, all that the GPU has, share their elements.
    pub fn bytes_of_copy(&self) -> u64 {
        self.cpu.get().map_or(0, Value::bytes_of_copy)
    }

    pub fn bytes(&self) -> u64 {
        match (self.cpu.get(), &*self.gpu.lock().unwrap()) {
            (Some(value), _) => value.bytes(),
            (None, Some(held)) => {
                let size = super::value::element_size(held.element_type).unwrap_or(8);
                count(&held.shape).unwrap_or(0) as u64 * size as u64
            }
            (None, None) => 0,
        }
    }

    /// The type and the shape, of a tensor.
    pub fn tensor(&self) -> Option<(ElementType, Vec<usize>)> {
        if let Some(value) = self.cpu.get() {
            let array = value.array()?;
            return Some((array.element_type(), array.shape().to_vec()));
        }
        let held = self.gpu.lock().unwrap();
        held.as_ref().map(|h| (h.element_type, h.shape.clone()))
    }

    /// Whether it is a tensor of this type and shape.
    pub fn is(&self, kind: ElementType, shape: &[usize]) -> bool {
        if let Some(value) = self.cpu.get() {
            let array = value.array();
            return array.is_some_and(|a| a.element_type() == kind && a.shape() == shape);
        }
        let held = self.gpu.lock().unwrap();
        (held.as_ref()).is_some_and(|h| h.element_type == kind && h.shape == shape)
    }

    pub fn on_cpu(&self) -> Option<&Array> {
        self.cpu.get()?.array()
    }

    pub fn only_on_gpu(&self) -> bool {
        self.cpu.get().is_none()
    }

    /// Whether a buffer of 32-bit integers holds it. One that is on the GPU came from such a buffer.
    pub fn fits(&self) -> bool {
        *self.fits.get_or_init(|| {
            let array = self.on_cpu();
            let array = array.filter(|a| a.element_type() == ElementType::Int64);
            let bytes = array.and_then(Array::bytes).unwrap_or_default();
            let mut numbers = bytes.as_chunks::<8>().0.iter();
            numbers.all(|v| i32::try_from(i64::from_le_bytes(*v)).is_ok())
        })
    }
}

/// A compiled island and the buffers it is written and read through, made by its first run.
struct Compiled {
    session: Session,
    uploads: Vec<Upload>,
    /// For each output of the session.
    readbacks: Vec<Option<Buffer>>,
    /// Of its last submission.
    fence: Option<Fence>,
}

/// For an input of a session.
struct Upload {
    /// It is read for more than its shape.
    data: bool,
    buffer: Option<Buffer>,
}

/// What the nodes from a place to before `end` became for one set of shapes.
struct Entry {
    id: u64,
    end: usize,
    key: Key,
    /// The input that kept out the node at `end`: without it there is more to take.
    stop: Option<(String, Stop)>,
    what: What,
}

impl Entry {
    fn matches(&self, scope: &Scope) -> bool {
        let holds = |(name, stop): &(String, Stop)| scope.get(name).is_some_and(|s| stop.holds(s));
        self.key.matches(scope) && self.stop.as_ref().is_none_or(holds)
    }
}

enum What {
    /// These nodes run on the CPU.
    Cpu(String),
    Gpu {
        /// The outputs of the session, and their types in the model.
        outputs: Vec<(String, ElementType)>,
        /// Outputs that shapes and constants gave when it was compiled.
        known: Vec<(String, Array)>,
        takes: Takes,
        /// Worth it also when all that it reads is on the CPU.
        works: bool,
        /// Those no run uses now, and how many are kept: a run has used so many at once.
        idle: Vec<Compiled>,
        most: usize,
    },
}

#[derive(Default)]
struct Place {
    /// The last one used is the last.
    entries: Vec<Entry>,
    misses: Misses,
    /// Why no session takes the first node itself, by what it reads.
    refused: Vec<(Key, String)>,
    refusals: Misses,
}

/// Runs in a row that found nothing kept. Those that were under way when one was counted are not
/// counted too: they could not have found what it left.
#[derive(Default)]
struct Misses {
    count: u32,
    until: u64,
}

impl Misses {
    fn add(&mut self, islands: &Islands, run: u64) {
        if run > self.until {
            self.count = self.count.saturating_add(1);
            self.until = islands.runs.load(Ordering::Relaxed);
        }
    }

    fn too_many(&self) -> bool {
        self.count >= MOST_MISSES
    }
}

impl Place {
    fn refuse(&mut self, key: Key, why: String) {
        if self.refused.len() == MOST_KEPT {
            self.refused.remove(0);
        }
        self.refused.push((key, why));
    }
}

/// The islands of a `Runner`, by the number of their first node.
pub(crate) struct Islands {
    device: Device,
    least_work: u64,
    places: Mutex<HashMap<usize, Place>>,
    /// How many runs have started, and how many entries there were.
    runs: AtomicU64,
    entries: AtomicU64,
    /// How many sessions were compiled.
    pub compiled: AtomicU64,
    /// How many nodes were looked at to find them.
    #[cfg(test)]
    pub walked: AtomicU64,
}

/// An island in use by a run, which gives it back.
struct Lent {
    compiled: Option<Compiled>,
}

/// The islands during one run.
pub(crate) struct Gpu<'a> {
    islands: &'a Islands,
    block: bool,
    /// The bytes of the buffers that this run has in use.
    held: Cell<u64>,
    lent: RefCell<Vec<Loan>>,
    /// The number of the run, or of the pass of a loop that it is in: each is counted as a run.
    run: Cell<u64>,
    /// The CPU has begun to read what is on the GPU, and not ended.
    reading: Cell<bool>,
}

/// An island in use, the place and the number of its entry, and what its buffers take.
struct Loan {
    place: usize,
    id: u64,
    bytes: u64,
    lent: Arc<Lent>,
}

/// The nodes before this one stay on the CPU, and why.
type Stay = (usize, String);

/// An island to run: the number of its entry, and the nodes up to `end`.
struct Found {
    id: u64,
    end: usize,
    built: Built,
}

/// What earlier runs have found about a place.
enum Kept {
    Nothing,
    Ready(Box<Found>),
    /// An entry, whose islands are all in use, and its end.
    Busy(u64, usize),
    Cpu(Stay),
    /// Too many runs in a row had other shapes.
    Changing,
}

/// What became of the nodes up to `end`.
pub(crate) struct Island<'g> {
    pub end: usize,
    /// What they computed; `None` if they are for the CPU.
    pub made: Option<Vec<(&'g str, Slot)>>,
    /// Why they are for the CPU.
    pub why: String,
}

struct Built {
    outputs: Vec<(String, ElementType)>,
    known: Vec<(String, Array)>,
    takes: Takes,
    /// `None` too when there is nothing to compute, or no room for it.
    compiled: Option<Compiled>,
}

/// What an entry of a place has, if it is still there.
fn entry(places: &mut HashMap<usize, Place>, place: usize, id: u64) -> Option<&mut What> {
    let entries = &mut places.get_mut(&place)?.entries;
    let entry = entries.iter_mut().find(|entry| entry.id == id);
    entry.map(|entry| &mut entry.what)
}

impl Islands {
    pub fn new(device: Device, least_work: u64) -> Islands {
        Islands {
            device,
            least_work,
            places: Mutex::default(),
            runs: AtomicU64::new(0),
            entries: AtomicU64::new(0),
            compiled: AtomicU64::new(0),
            #[cfg(test)]
            walked: AtomicU64::new(0),
        }
    }

    /// The places, also after a panic of a thread that had them: nothing is left half done there.
    fn places(&self) -> MutexGuard<'_, HashMap<usize, Place>> {
        self.places.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Forgets what was compiled, also what a run has in use: that is not given back.
    pub fn forget(&self) {
        let old = std::mem::take(&mut *self.places());
        drop(old);
    }

    fn next_run(&self) -> u64 {
        self.runs.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn start(&self, block: bool) -> Gpu<'_> {
        Gpu {
            islands: self,
            block,
            held: Cell::new(0),
            lent: RefCell::default(),
            run: Cell::new(self.next_run()),
            reading: Cell::new(false),
        }
    }

    /// Keeps an island for the next one who asks, or drops it. Not if a value still holds it, or if
    /// it is of an entry that is no more.
    fn give_back(&self, loan: Loan, reading: bool) {
        let Ok(Lent {
            compiled: Some(mut compiled),
        }) = Arc::try_unwrap(loan.lent)
        else {
            return;
        };
        // A buffer that a browser still maps, for a run that was dropped, is lost.
        if reading {
            compiled.readbacks.iter_mut().for_each(|b| *b = None);
        }
        // It keeps the buffers of the islands before it.
        compiled.fence.take_if(|fence| fence.is_done());
        // An island that is not kept is dropped after the lock, which is younger.
        let mut places = self.places();
        if let Some(What::Gpu { idle, most, .. }) = entry(&mut places, loan.place, loan.id)
            && idle.len() < *most
        {
            idle.push(compiled);
        }
    }

    /// Keeps as many islands of an entry as a run has in use now.
    fn keep_idle(&self, place: usize, id: u64, count: usize) {
        if let Some(What::Gpu { most, .. }) = entry(&mut self.places(), place, id) {
            *most = count.max(*most);
        }
    }

    /// Compiles a stretch, if that takes at most `free` bytes. `Ok(Err)` is a reason that holds
    /// for all of it.
    fn compile(
        &self,
        graph: &Graph,
        stretch: &Stretch,
        free: u64,
    ) -> std::result::Result<std::result::Result<Built, String>, Refused> {
        let Prepared {
            graph: lowered,
            storage,
            outputs,
            known,
        } = prepare(graph, stretch)?;
        let takes = takes(&lowered, &storage, stretch, &outputs, &known);
        let mut built = Built {
            outputs,
            known,
            takes,
            compiled: None,
        };
        if built.outputs.is_empty() {
            return Ok(Ok(built));
        }
        let work = work(&lowered);
        if work < self.least_work {
            // Other shapes of the same elements are no work, and no reason for the nodes after them.
            if work == 0 {
                return Ok(Err(NOTHING.into()));
            }
            return Ok(Err(format!("too little work for the GPU: {work}")));
        }
        if built.takes.all() > free {
            return Ok(Ok(built));
        }
        lowered.at.set(None);
        let session = Session::compile(&self.device, &lowered, &storage);
        let session = match session {
            Ok(session) => session,
            Err(why @ Error::DeviceLost { .. }) => return Err(Refused { at: None, why }),
            Err(why) => {
                return Err(Refused {
                    at: lowered.at.get(),
                    why,
                });
            }
        };
        self.compiled.fetch_add(1, Ordering::Relaxed);
        let data = |name: &str| stretch.data.contains(name);
        let uploads = session.inputs().map(|(name, _)| Upload {
            data: data(name),
            buffer: None,
        });
        built.compiled = Some(Compiled {
            uploads: uploads.collect(),
            readbacks: session.outputs().map(|_| None).collect(),
            fence: None,
            session,
        });
        Ok(Ok(built))
    }
}

impl Gpu<'_> {
    /// Runs the nodes from `start` on that the GPU can take together, or says which cannot.
    pub fn island<'g>(
        &self,
        graph: &'g Graph,
        start: usize,
        scope: &Scope,
        room: &Room,
    ) -> Result<Island<'g>> {
        let cpu = |(end, why): Stay| Island {
            end,
            made: None,
            why,
        };
        // Of all nodes, and before anything is lowered: this refusal names none of them.
        if let Err(why) = super::session::has_compute(&self.islands.device) {
            return Ok(cpu((graph.nodes.len(), why.to_string())));
        }
        let free = room.left.get().saturating_sub(self.held.get());
        let place = graph.first + start;
        let kept = self.look_up(place, start, scope, free);
        let new = !matches!(kept, Kept::Ready(_));
        let found = match kept {
            Kept::Ready(found) => Ok(*found),
            Kept::Cpu(stay) => Err(stay),
            Kept::Changing => {
                let mut stretch = Stretch::new(start);
                self.grow(&mut stretch, graph, scope, start + MOST_NODES);
                Err(match stretch.end == start {
                    true => (start + 1, stretch.why),
                    false => (stretch.end, NEW_SHAPES.into()),
                })
            }
            Kept::Busy(id, end) => self.search(graph, start, scope, free, Some((id, end)))?,
            Kept::Nothing => self.search(graph, start, scope, free, None)?,
        };
        let Found { id, end, built } = match found {
            Ok(found) => found,
            Err(stay) => return Ok(cpu(stay)),
        };

        // The names, and whether it is a Constant that makes the value.
        let names: HashMap<&str, (&'g str, bool)> = (graph.nodes[start..end].iter())
            .flat_map(|node| node.outputs.iter().map(move |name| (name, node)))
            .map(|(name, node)| (name.as_str(), (name.as_str(), node.op == "Constant")))
            .collect();
        let mut made: Vec<(&'g str, Slot)> = Vec::new();
        for (name, array) in built.known {
            let (name, constant) = names[name.as_str()];
            let slot = if constant { Slot::fixed } else { Slot::from };
            made.push((name, slot(array.into())));
        }
        if let Some(compiled) = built.compiled {
            let lent = match self.run(compiled, scope) {
                Ok(lent) => lent,
                Err(why @ Error::DeviceLost { .. }) => return Err(why),
                Err(why) => return Ok(cpu((end, why.to_string()))),
            };
            let held = self.held.get().saturating_add(built.takes.buffers);
            self.held.set(held);
            let compiled = lent.compiled.as_ref().expect("given back at the end");
            let outputs = compiled.session.outputs().zip(&compiled.readbacks);
            for ((name, tensor), readback) in outputs {
                let (_, element_type) = (built.outputs.iter())
                    .find(|(n, _)| n == name)
                    .expect("asked for");
                let held = Held {
                    buffer: tensor.buffer().clone(),
                    element_type: *element_type,
                    shape: tensor.shape().to_vec(),
                    readback: readback.clone(),
                    _island: lent.clone(),
                };
                let slot = Slot {
                    cpu: Arc::default(),
                    gpu: Arc::new(Mutex::new(Some(held))),
                    fits: Arc::default(),
                    fixed: false,
                };
                made.push((names[name].0, slot));
            }
            self.lent.borrow_mut().push(Loan {
                place,
                id,
                bytes: built.takes.buffers,
                lent: lent.clone(),
            });
            if new {
                let lent = self.lent.borrow();
                let count = lent.iter().filter(|loan| loan.id == id).count();
                self.islands.keep_idle(place, id, count);
            }
        }
        Ok(Island {
            end,
            made: Some(made),
            why: String::new(),
        })
    }

    /// How many islands are in use, for a loop that begins: see [`next_pass`](Self::next_pass).
    pub fn in_use(&self) -> usize {
        self.lent.borrow().len()
    }

    /// Between two passes of a loop: gives back the islands that were lent since there were
    /// `before` of them and whose values nothing holds any more.
    pub async fn next_pass(&self, before: usize) -> Result<()> {
        self.run.set(self.islands.next_run());
        let mut at = before;
        loop {
            let fence = {
                let lent = self.lent.borrow();
                let used = |loan: &Loan| Arc::strong_count(&loan.lent) > 1;
                while lent.get(at).is_some_and(used) {
                    at += 1;
                }
                let Some(loan) = lent.get(at) else {
                    return Ok(());
                };
                let compiled = loan.lent.compiled.as_ref();
                compiled.and_then(|compiled| compiled.fence.clone())
            };
            // The next pass writes into the buffers that this work reads. To wait for it also keeps
            // a loop from being ahead of the GPU by more than a pass or two. The island is lent
            // until then: a run that fails here, or is dropped, gives it back with the others.
            if let Some(fence) = fence {
                match self.block {
                    true => Device::finish(fence)?,
                    false => fence.await?,
                }
            }
            let loan = self.lent.borrow_mut().remove(at);
            self.held.set(self.held.get().saturating_sub(loan.bytes));
            self.islands.give_back(loan, false);
        }
    }

    fn grow<'g>(&self, stretch: &mut Stretch<'g>, graph: &'g Graph, scope: &Scope, end: usize) {
        #[cfg(test)]
        let before = stretch.end;
        stretch.grow(graph, scope, end.min(graph.nodes.len()));
        #[cfg(test)]
        {
            let walked = stretch.end - before + usize::from(!stretch.why.is_empty());
            (self.islands.walked).fetch_add(walked as u64, Ordering::Relaxed);
        }
    }

    /// Remembers that no session takes the node at `start` with what it reads now.
    fn refuse(&self, graph: &Graph, start: usize, scope: &Scope, why: String) -> Stay {
        let mut alone = Stretch::new(start);
        self.grow(&mut alone, graph, scope, start + 1);
        if alone.end == start {
            return (start + 1, alone.why);
        }
        let mut places = self.islands.places();
        let here = places.entry(graph.first + start).or_default();
        if !here.refused.iter().any(|(key, _)| key.matches(scope)) {
            here.refuse(alone.key(), why.clone());
            here.refusals.add(self.islands, self.run.get());
        }
        (start + 1, why)
    }

    /// What earlier runs have found about the nodes from a place on. It reads no more than what
    /// those nodes do: a run costs in proportion to the model.
    fn look_up(&self, place: usize, start: usize, scope: &Scope, free: u64) -> Kept {
        let mut places = self.islands.places();
        let Some(here) = places.get_mut(&place) else {
            return Kept::Nothing;
        };
        if let Some((_, why)) = here.refused.iter().find(|(key, _)| key.matches(scope)) {
            // The count of those in a row stays: a loop that grows meets some of them in every run.
            return Kept::Cpu((start + 1, why.clone()));
        }
        let Some(at) = here.entries.iter().rposition(|e| e.matches(scope)) else {
            return if here.refusals.too_many() {
                Kept::Cpu((start + 1, NEW_SHAPES.into()))
            } else if here.misses.too_many() {
                Kept::Changing
            } else {
                Kept::Nothing
            };
        };
        // Not after too many: a loop comes to the same few shapes in every run, and to others.
        if !here.misses.too_many() {
            here.misses.count = 0;
        }
        here.refusals.count = 0;
        here.entries[at..].rotate_left(1);
        let entry = here.entries.last_mut().unwrap();
        let (id, end) = (entry.id, entry.end);
        let mut inputs = entry.key.inputs.iter().map(|(name, ..)| name.as_str());
        match &mut entry.what {
            What::Cpu(why) => Kept::Cpu((end, why.clone())),
            What::Gpu { works, .. } if !*works && !inputs.any(|n| scope.only_on_gpu(n)) => {
                Kept::Cpu((end, NOTHING.into()))
            }
            What::Gpu { takes, .. } if takes.all() > free => Kept::Cpu((end, NO_ROOM.into())),
            What::Gpu {
                outputs,
                known,
                takes,
                idle,
                ..
            } => {
                let compiled = idle.pop();
                if compiled.is_none() && !outputs.is_empty() {
                    return Kept::Busy(id, end);
                }
                let built = Built {
                    outputs: outputs.clone(),
                    known: known.clone(),
                    takes: *takes,
                    compiled,
                };
                Kept::Ready(Box::new(Found { id, end, built }))
            }
        }
    }

    /// Finds how many of the nodes from `start` on a session takes, and compiles them. `kept` is
    /// an entry that says so already, and its end.
    fn search(
        &self,
        graph: &Graph,
        start: usize,
        scope: &Scope,
        free: u64,
        mut kept: Option<(u64, usize)>,
    ) -> Result<std::result::Result<Found, Stay>> {
        let mut stretch = Stretch::new(start);
        let most = graph.nodes.len().min(start + MOST_NODES);
        let mut end = kept.map_or(most, |(_, end)| end);
        // A node that is refused is mostly near: a part four times as long each time is tried
        // before the whole is compiled.
        let mut part = if kept.is_some() { end - start } else { 1 };
        // A session has refused what came after, and has to say yes to the rest.
        let mut shorter = false;
        let (worth, what) = loop {
            self.grow(&mut stretch, graph, scope, end.min(start + part));
            if stretch.end == start {
                return Ok(Err((start + 1, stretch.why)));
            }
            let whole = stretch.end == end || !stretch.why.is_empty();
            let mut inputs = stretch.inputs.iter().map(|(name, ..)| *name);
            let worth = stretch.works() || inputs.any(|name| scope.only_on_gpu(name));
            if whole && !worth && !shorter {
                return Ok(Err((stretch.end, NOTHING.into())));
            }
            let refused = if whole {
                let free = if worth { free } else { 0 };
                match self.islands.compile(graph, &stretch, free) {
                    Ok(what) => break (worth, what),
                    Err(refused) => refused,
                }
            } else {
                part *= 4;
                match worth.then(|| prepare(graph, &stretch)) {
                    Some(Err(refused)) if refused.at.is_some() => refused,
                    _ => continue,
                }
            };
            match refused.why {
                Error::DeviceLost { .. } => return Err(refused.why),
                // There may be memory for it in the next run.
                Error::Buffer(why) | Error::Heap(why) => return Ok(Err((stretch.end, why))),
                _ => {}
            }
            let why = refused.why.to_string();
            let nodes = stretch.end - start;
            if nodes == 1 {
                return Ok(Err(self.refuse(graph, start, scope, why)));
            }
            // Without a node to blame, the first half. The one that is blamed may only be too much
            // on top of those before it: it is tried by itself when the run comes to it.
            let count = refused.at.unwrap_or(nodes / 2).clamp(1, nodes - 1);
            (end, part, shorter, kept) = (start + count, count, true, None);
            stretch = Stretch::new(start);
        };
        let id = match kept {
            Some((id, _)) => id,
            None => self.keep(graph.first + start, &stretch, scope, &what),
        };
        let end = stretch.end;
        Ok(match what {
            Err(why) => Err((end, why)),
            Ok(_) if !worth => Err((end, NOTHING.into())),
            Ok(built) if built.takes.all() > free => Err((end, NO_ROOM.into())),
            Ok(built) => Ok(Found { id, end, built }),
        })
    }

    /// Keeps what became of a stretch for later runs. Returns the number of the entry.
    fn keep(
        &self,
        place: usize,
        stretch: &Stretch,
        scope: &Scope,
        what: &std::result::Result<Built, String>,
    ) -> u64 {
        // Dropped after the lock: to drop a session can wait for the GPU.
        let _old;
        let mut places = self.islands.places();
        let here = places.entry(place).or_default();
        // Another run may have been sooner.
        let same = |e: &&Entry| e.end == stretch.end && e.matches(scope);
        if let Some(entry) = here.entries.iter().find(same) {
            return entry.id;
        }
        here.misses.add(self.islands, self.run.get());
        here.refusals.count = 0;
        if here.entries.len() == MOST_KEPT {
            _old = here.entries.remove(0);
        }
        let id = self.islands.entries.fetch_add(1, Ordering::Relaxed);
        here.entries.push(Entry {
            id,
            end: stretch.end,
            key: stretch.key(),
            stop: stretch.stop.map(|(name, stop)| (name.to_string(), stop)),
            what: match what {
                Err(why) => What::Cpu(why.clone()),
                Ok(built) => What::Gpu {
                    outputs: built.outputs.clone(),
                    known: built.known.clone(),
                    takes: built.takes,
                    works: stretch.works(),
                    idle: vec![],
                    most: MOST_IDLE,
                },
            },
        });
        id
    }

    /// Fills the inputs of a session and submits it. All that can fail comes before that, also the
    /// buffers its outputs are read through: the CPU can still take over then.
    fn run(&self, mut compiled: Compiled, scope: &Scope) -> Result<Arc<Lent>> {
        let device = &self.islands.device;
        // Of a run that failed or was dropped, or whose values nobody read: the others were waited
        // for. It may still read what is written here.
        if let Some(fence) = compiled.fence.take() {
            Device::finish(fence)?;
        }
        let mut list = device.create_command_list()?;
        let mut written = Vec::new();
        let Compiled {
            session,
            uploads,
            readbacks,
            ..
        } = &mut compiled;
        for ((_, tensor), readback) in session.outputs().zip(readbacks) {
            if readback.is_none() {
                *readback = Some(device.create_buffer(BufferDesc {
                    size: tensor.buffer().size(),
                    heap_type: HeapType::Readback,
                    ..Default::default()
                })?);
            }
        }
        for ((name, tensor), upload) in session.inputs().zip(uploads) {
            if !upload.data {
                continue;
            }
            let slot = scope.get(name).expect("read by the stretch");
            if let Some(held) = &*slot.gpu.lock().unwrap() {
                list.copy(&held.buffer, tensor.buffer(), &CopyRegion::default())?;
                continue;
            }
            let array = slot.on_cpu().expect("a tensor on one of the two");
            let narrow: Vec<u8>;
            let bytes = match array.element_type() {
                ElementType::Int64 => {
                    let numbers = array.to_vec::<i64>()?;
                    narrow = (numbers.iter())
                        .flat_map(|v| (*v as i32).to_le_bytes())
                        .collect();
                    &narrow
                }
                ElementType::Bool => {
                    narrow = (array.to_vec::<bool>()?.iter())
                        .flat_map(|v| f32::from(*v).to_le_bytes())
                        .collect();
                    &narrow
                }
                _ => array.bytes().expect("no strings"),
            };
            let staging = match &mut upload.buffer {
                Some(staging) => staging,
                none => none.insert(device.create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    heap_type: HeapType::Upload,
                    ..Default::default()
                })?),
            };
            staging.upload(bytes, 0)?;
            list.copy(staging, tensor.buffer(), &CopyRegion::default())?;
            written.push((
                slot,
                tensor.buffer().clone(),
                array.element_type(),
                array.shape().to_vec(),
            ));
        }
        session.record(&mut list)?;
        compiled.fence = Some(device.submit(list)?);
        let lent = Arc::new(Lent {
            compiled: Some(compiled),
        });
        // Another island that reads them copies them on the GPU.
        for (slot, buffer, element_type, shape) in written {
            *slot.gpu.lock().unwrap() = Some(Held {
                buffer,
                element_type,
                shape,
                readback: None,
                _island: lent.clone(),
            });
        }
        Ok(lent)
    }

    /// Brings values to the CPU, those that are not there.
    pub async fn fetch(&self, slots: impl Iterator<Item = &Slot>) -> Result<()> {
        let device = &self.islands.device;
        let mut waiting: Vec<(&Slot, Held)> = Vec::new();
        let mut list = None;
        for slot in slots {
            let same = |(other, _): &(&Slot, Held)| Arc::ptr_eq(&other.cpu, &slot.cpu);
            if slot.cpu.get().is_some() || waiting.iter().any(same) {
                continue;
            }
            let held = slot
                .gpu
                .lock()
                .unwrap()
                .clone()
                .expect("a value is somewhere");
            let list = match &mut list {
                Some(list) => list,
                None => list.insert(device.create_command_list()?),
            };
            let readback = held.readback.as_ref().expect("made by an island");
            list.copy(&held.buffer, readback, &CopyRegion::default())?;
            waiting.push((slot, held));
        }
        let Some(list) = list else {
            return Ok(());
        };
        self.reading.set(true);
        let fence = device.submit(list)?;
        if self.block {
            Device::finish(fence)?;
        } else {
            fence.await?;
        }
        for (slot, held) in waiting {
            let staging = held.readback.as_ref().expect("as above");
            let bytes = match self.block {
                true => staging.readback(0, 0)?,
                false => staging.readback_async(0, 0).await?,
            };
            let bytes = match held.element_type {
                ElementType::Int64 => (bytes.as_chunks::<4>().0.iter())
                    .flat_map(|v| i64::from(i32::from_le_bytes(*v)).to_le_bytes())
                    .collect(),
                ElementType::Bool => (bytes.as_chunks::<4>().0.iter())
                    .map(|v| u8::from(f32::from_le_bytes(*v) != 0.0))
                    .collect(),
                _ => bytes,
            };
            let array = Array::from_bytes(held.element_type, &held.shape, bytes)?;
            slot.cpu.set(array.into()).expect("empty until now");
        }
        self.reading.set(false);
        Ok(())
    }
}

impl Drop for Gpu<'_> {
    /// Gives the islands back for the next run. By now no value of the run is on the GPU.
    fn drop(&mut self) {
        for loan in self.lent.get_mut().drain(..) {
            self.islands.give_back(loan, self.reading.get());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copy::ResolvedCopy;
    use crate::fake::fake;
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::{Model, Runner, RunnerOptions, proto};

    fn graph(b: &ModelBuilder) -> Graph {
        let file = b.build();
        Graph::new(&proto::parse_model(&file).unwrap().graph, 13).unwrap()
    }

    fn floats(shape: &[usize]) -> Slot {
        let data = vec![1.0f32; shape.iter().product()];
        Slot::from(Value::from(Array::new(shape, &data).unwrap()))
    }

    /// `run` with the graph's inputs, each of this shape.
    fn with_scope<T>(graph: &Graph, shape: &[usize], run: impl FnOnce(&Scope) -> T) -> T {
        run(&graph.scope(vec![floats(shape)], None))
    }

    fn free(bytes: u64) -> Room {
        Room::new(bytes)
    }

    fn relu() -> ModelBuilder {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        b.node("Relu", &["x"], &["y"], &[]);
        b
    }

    #[test]
    fn a_stretch_is_at_most_so_long() {
        let (device, _) = fake(None);
        let islands = Islands::new(device, u64::MAX);
        let mut b = ModelBuilder::new(13);
        let names: Vec<String> = (0..=2 * MOST_NODES).map(|i| format!("v{i}")).collect();
        b.input("v0", &[-1]).output(names.last().unwrap(), &[-1]);
        for pair in names.windows(2) {
            b.node("Relu", &[&pair[0]], &[&pair[1]], &[]);
        }
        let graph = graph(&b);
        with_scope(&graph, &[2], |scope| {
            let gpu = islands.start(true);
            let end = |start| {
                gpu.island(&graph, start, scope, &free(1 << 20))
                    .unwrap()
                    .end
            };
            assert_eq!(end(0), MOST_NODES);
        });
    }

    /// The nodes of a function of the model can be of another one than those around them.
    #[test]
    fn an_island_is_of_one_operator_set() {
        let (device, _) = fake(None);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("d", &[-1]);
        for pair in ["x", "a", "b", "c", "d"].windows(2) {
            b.node("Relu", &[pair[0]], &[pair[1]], &[]);
        }
        let mut graph = graph(&b);
        (graph.nodes[2].opset, graph.nodes[3].opset) = (18, 18);
        let islands = Islands::new(device, 0);
        with_scope(&graph, &[2], |scope| {
            let mut stretch = Stretch::new(0);
            stretch.grow(&graph, scope, 4);
            assert_eq!(stretch.end, 2);
            assert!(stretch.why.contains("operator set"), "{}", stretch.why);
            let gpu = islands.start(true);
            let first = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
            assert_eq!((first.end, first.made.is_some()), (2, true));
        });
        // From the value that the first one gives.
        let mut scope = graph.scope(vec![floats(&[2])], None);
        scope.set("b", floats(&[2]));
        let gpu = islands.start(true);
        let next = gpu.island(&graph, 2, &scope, &free(1 << 20)).unwrap();
        assert_eq!((next.end, next.made.is_some()), (4, true));
    }

    /// A damaged file has such nodes.
    #[test]
    fn nodes_without_inputs_are_no_island() {
        let (device, _) = fake(None);
        for op in ["CastLike", "Sqrt", "Where", "Cast", "Concat"] {
            let mut b = ModelBuilder::new(18);
            b.input("x", &[-1]).output("y", &[-1]).output("z", &[-1]);
            b.node("Relu", &["x"], &["z"], &[]);
            b.node(op, &[], &["y"], &[Attr::Int("to", 1)]);
            let error = runner(&b, &device).run(&ones(2)).unwrap_err();
            assert!(error.to_string().contains(op), "{error}");
        }
    }

    #[test]
    fn few_islands_wait_after_many_runs_at_once() {
        let (device, _) = fake(None);
        let graph = graph(&relu());
        let islands = Islands::new(device, 0);
        with_scope(&graph, &[2], |scope| {
            let runs: Vec<Gpu> = (0..4).map(|_| islands.start(true)).collect();
            for gpu in &runs {
                let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
                assert!(island.made.is_some(), "{}", island.why);
            }
            // The input's copy on the GPU is of the last of them.
            drop(scope.get("x").unwrap().gpu.lock().unwrap().take());
        });
        let places = islands.places();
        let What::Gpu { idle, .. } = &places[&0].entries[0].what else {
            panic!("on the CPU")
        };
        assert_eq!(idle.len(), MOST_IDLE);
    }

    #[test]
    fn a_panic_elsewhere_does_not_stop_the_islands() {
        let (device, _) = fake(None);
        let islands = Islands::new(device, 0);
        std::thread::scope(|scope| {
            let thread = scope.spawn(|| {
                let _places = islands.places.lock().unwrap();
                panic!("on purpose, with the lock");
            });
            assert!(thread.join().is_err());
        });
        assert!(islands.places.is_poisoned());
        let graph = graph(&relu());
        with_scope(&graph, &[2], |scope| {
            let gpu = islands.start(true);
            let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
            assert!(island.made.is_some());
        });
    }

    #[test]
    fn a_lost_device_is_an_error_of_the_run() {
        let (device, log) = fake(None);
        let model = Model::load(&relu().build()).unwrap();
        let options = RunnerOptions::default().device(&device).gpu_work(0);
        let runner = Runner::new(&model, options).unwrap();
        log.lock().unwrap().lose_on_submit = true;
        let x = Array::new(&[1], &[1.0f32]).unwrap();
        let error = runner.run(&[("x", x.into())]).unwrap_err();
        assert!(matches!(error, Error::DeviceLost { .. }), "{error}");
    }

    /// The model on the fake device.
    fn runner(b: &ModelBuilder, device: &Device) -> Runner {
        let options = RunnerOptions::default().device(device).gpu_work(0);
        Runner::new(&Model::load(&b.build()).unwrap(), options).unwrap()
    }

    fn ones(length: usize) -> [(&'static str, Value); 1] {
        [(
            "x",
            Array::new(&[length], &vec![1.0f32; length]).unwrap().into(),
        )]
    }

    #[test]
    fn what_is_forgotten_is_compiled_again() {
        let (device, _) = fake(None);
        let graph = graph(&relu());
        let islands = Islands::new(device, 0);
        with_scope(&graph, &[2], |scope| {
            for compiled in 1..=2 {
                let gpu = islands.start(true);
                let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
                assert!(island.made.is_some(), "{}", island.why);
                assert_eq!(islands.compiled.load(Ordering::Relaxed), compiled);
                // With the island in use.
                islands.forget();
                drop(island);
                drop(gpu);
                assert!(islands.places().is_empty());
            }
        });
    }

    /// Runs without memory of this kind, and then one with it: no failure is kept.
    fn without_memory(heap: HeapType) {
        let (device, log) = fake(None);
        let runner = runner(&relu(), &device);
        for run in 0..=10 {
            let fails = run < 10;
            log.lock().unwrap().fail_buffers = fails.then_some(heap);
            let x = ones(2);
            let made = runner.run(&x);
            let made = made.unwrap_or_else(|e| panic!("run {run}: {e}"));
            let node = &runner.report()[0];
            if fails {
                assert_eq!(node.place, crate::onnx::Place::Cpu);
                assert!(node.why.contains("out of memory"), "{}", node.why);
                assert_eq!(made[0].1, x[0].1);
            } else {
                assert_eq!(node.place, crate::onnx::Place::Gpu, "{}", node.why);
            }
        }
    }

    #[test]
    fn no_memory_to_write_through() {
        without_memory(HeapType::Upload);
    }

    #[test]
    fn no_memory_to_read_through() {
        without_memory(HeapType::Readback);
    }

    #[test]
    fn no_memory_on_the_gpu() {
        without_memory(HeapType::Default);
    }

    #[test]
    fn an_island_that_fails_gives_its_room_back() {
        for heap in [HeapType::Upload, HeapType::Readback] {
            let (device, log) = fake(None);
            let graph = graph(&relu());
            let islands = Islands::new(device, 0);
            log.lock().unwrap().fail_buffers = Some(heap);
            with_scope(&graph, &[2], |scope| {
                let gpu = islands.start(true);
                let room = free(1 << 20);
                let island = gpu.island(&graph, 0, scope, &room).unwrap();
                assert!(island.made.is_none());
                assert_eq!((gpu.held.get(), room.left.get()), (0, 1 << 20));
                assert!(gpu.lent.borrow().is_empty());
            });
        }
    }

    /// In a browser the buffer stays mapped then, and the next run could not copy to it.
    #[test]
    fn a_read_that_is_dropped_loses_its_buffer() {
        for pending in [false, true] {
            let (device, log) = fake(None);
            let runner = runner(&relu(), &device);
            log.lock().unwrap().pending = pending;
            let x = ones(2);
            {
                let run = std::pin::pin!(runner.run_async(&x));
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                assert_eq!(run.poll(&mut context).is_pending(), pending);
            }
            let places = runner.islands().unwrap().places();
            let What::Gpu { idle, .. } = &places[&0].entries[0].what else {
                panic!("on the CPU")
            };
            assert_eq!(idle.len(), 1);
            assert_eq!(idle[0].readbacks[0].is_none(), pending);
        }
    }

    /// Nodes that a stretch takes and a session does not, each before `after`, if there is one.
    fn refused(count: usize, after: Option<&str>) -> ModelBuilder {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).output("y", &[-1]);
        let mut last = String::from("x");
        for i in 0..count {
            let (a, c) = (format!("a{i}"), format!("c{i}"));
            b.node("Max", &[&last, "x", "x"], &[&a], &[]);
            last = a;
            if let Some(op) = after {
                b.node(op, &[&last], &[&c], &[]);
                last = c;
            }
        }
        b.node("Relu", &[&last], &["y"], &[]);
        b
    }

    #[test]
    fn a_run_looks_at_each_node_few_times() {
        let (device, _) = fake(None);
        for (b, nodes) in [(refused(300, None), 301), (refused(100, Some("Relu")), 201)] {
            let runner = runner(&b, &device);
            let walked = || {
                let islands = runner.islands().unwrap();
                islands.walked.swap(0, Ordering::Relaxed)
            };
            runner.run(&ones(2)).unwrap();
            let first = walked();
            runner.run(&ones(2)).unwrap();
            let later = walked();
            assert!(later <= nodes, "{later} in a later run of {nodes} nodes");
            assert!(
                first <= 10 * nodes,
                "{first} in the first run of {nodes} nodes"
            );
        }
    }

    #[test]
    fn nothing_is_looked_at_without_compute_shaders() {
        let (device, log) = fake(None);
        log.lock().unwrap().no_compute = true;
        let branch = |op, name| {
            let mut b = ModelBuilder::new(13);
            b.output(name, &[-1, 2]);
            b.node(op, &["a"], &[name], &[]);
            b
        };
        let (then, other) = (branch("Relu", "r"), branch("Tanh", "n"));
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1, 2]).output("y", &[-1, 2]);
        b.bools("yes", &[], &[true]);
        b.floats("w", &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        b.node("Gemm", &["x", "w"], &["a"], &[]);
        let graphs = [
            Attr::Graph("then_branch", &then),
            Attr::Graph("else_branch", &other),
        ];
        b.node("If", &["yes"], &["c"], &graphs);
        b.node("Gemm", &["c", "w"], &["y"], &[]);
        let runner = runner(&b, &device);
        for _ in 0..2 {
            let x = Array::new(&[1, 2], &[1.0f32, 1.0]).unwrap();
            let y = runner.run(&[("x", x.into())]).unwrap();
            let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap();
            assert_eq!(y, [22.0, 32.0]);
            let islands = runner.islands().unwrap();
            assert_eq!(islands.walked.load(Ordering::Relaxed), 0);
            let report = runner.report();
            let ran = report.iter().filter(|n| n.operator != "Tanh");
            for node in ran {
                assert_eq!(node.place, crate::onnx::Place::Cpu);
                assert!(node.why.contains("no compute shaders"), "{node:?}");
            }
        }
    }

    /// The copies of 5 floats are those of the mask: x and the outputs have 10.
    #[test]
    fn a_mask_of_two_nodes_is_uploaded_once() {
        let (device, log) = fake(None);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 5]).input_of("mask", 9, Some(&[5]));
        b.output("y", &[2, 5]).output("z", &[2, 5]);
        b.floats("low", &[], &[-1.0]);
        b.node("Where", &["mask", "x", "low"], &["y"], &[]);
        b.node("Where", &["mask", "low", "x"], &["z"], &[]);
        let runner = runner(&b, &device);
        let x = Array::new(&[2, 5], &[1.0f32; 10]).unwrap();
        let mask = Array::new(&[5], &[true, false, true, false, true]).unwrap();
        for run in 1..=2 {
            let given = [("x", x.clone().into()), ("mask", mask.clone().into())];
            runner.run(&given).unwrap();
            for node in &runner.report() {
                assert_eq!(node.place, crate::onnx::Place::Gpu, "{node:?}");
            }
            let copies = &log.lock().unwrap().copies;
            let of_mask = |copy: &&ResolvedCopy| {
                matches!(copy, ResolvedCopy::BufferToBuffer { size: 20, .. })
            };
            let masks = copies.iter().filter(of_mask);
            assert_eq!(masks.count(), run);
        }
        assert_eq!(runner.compiled(), 1);
    }

    #[test]
    fn a_batch_runs_on_the_gpu() {
        let (device, _) = fake(None);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[3, 2, 1, 3]).output("y", &[-1; 4]);
        b.floats("w", &[1, 2, 1, 1], &[1.0, 10.0]);
        b.node("Conv", &["x", "w"], &["a"], &[]);
        b.node("GlobalAveragePool", &["a"], &["y"], &[]);
        let runner = runner(&b, &device);
        let x = Array::new(&[3, 2, 1, 3], &[1.0f32; 18]).unwrap();
        runner.run(&[("x", x.into())]).unwrap();
        let report = runner.report();
        assert_eq!(report.len(), 2);
        for node in &report {
            assert_eq!(node.place, crate::onnx::Place::Gpu, "{node:?}");
        }
    }

    /// A session refuses more planes than a dispatch has layers.
    #[test]
    fn an_island_ends_the_refusals_in_a_row() {
        for again in [false, true] {
            let (device, _) = fake(None);
            let mut b = ModelBuilder::new(13);
            b.input("x", &[-1, 1, -1, 2]).output("y", &[-1, 1, -1, 1]);
            b.node(
                "MaxPool",
                &["x"],
                &["y"],
                &[Attr::Ints("kernel_shape", &[1, 2])],
            );
            let runner = runner(&b, &device);
            let on_gpu = |batch: usize, height: usize| {
                let shape = [batch, 1, height, 2];
                let x = Array::new(&shape, &vec![1.0f32; batch * height * 2]).unwrap();
                runner.run(&[("x", x.into())]).unwrap();
                runner.report()[0].place == crate::onnx::Place::Gpu
            };
            if again {
                assert!(on_gpu(1, 2));
            }
            assert!((2..=8).all(|more| !on_gpu(65535 + more, 2)));
            assert!(on_gpu(1, 2));
            assert!((9..=11).all(|more| !on_gpu(65535 + more, 2)));
            assert!(on_gpu(1, 3), "again {again}");
        }
    }

    /// As a loop that grows does in every run.
    #[test]
    fn a_kept_refusal_gives_no_more_tries() {
        let (device, _) = fake(None);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1, 1, 1, 2]).output("y", &[-1, 1, 1, 1]);
        let kernel = [Attr::Ints("kernel_shape", &[1, 2])];
        b.node("MaxPool", &["x"], &["y"], &kernel);
        let runner = runner(&b, &device);
        let walked = || {
            for batch in 65537..=65548 {
                let x = Array::new(&[batch, 1, 1, 2], &vec![1.0f32; batch * 2]).unwrap();
                runner.run(&[("x", x.into())]).unwrap();
            }
            let islands = runner.islands().unwrap();
            islands.walked.swap(0, Ordering::Relaxed)
        };
        assert!(walked() > 0);
        // The last four of the eight that were tried are kept, and the others are not tried.
        assert_eq!([walked(), walked()], [0, 0]);
    }

    #[test]
    fn runs_that_start_together_are_one_miss() {
        let (device, _) = fake(None);
        let graph = graph(&relu());
        let islands = Islands::new(device, 0);
        let runs: Vec<Gpu> = (0..12).map(|_| islands.start(true)).collect();
        let made = |gpu: &Gpu, length: usize| {
            with_scope(&graph, &[length], |scope| {
                let island = gpu.island(&graph, 0, scope, &free(1 << 20)).unwrap();
                island.made.is_some()
            })
        };
        for (length, gpu) in runs.iter().enumerate() {
            assert!(made(gpu, length + 1), "of length {}", length + 1);
        }
        drop(runs);
        assert!(made(&islands.start(true), 100));
    }

    /// A model of a Loop of `n` passes from `x` on, whose body starts as every body does.
    fn looped(outputs: &[&str], nodes: impl FnOnce(&mut ModelBuilder)) -> ModelBuilder {
        let mut inner = ModelBuilder::new(21);
        inner.input("i", &[]).input("on", &[]).input("s", &[-1]);
        inner.output("on", &[]).output("next", &[-1]);
        nodes(&mut inner);
        let mut b = ModelBuilder::new(21);
        b.input("x", &[-1]).input_of("n", 7, None);
        for name in outputs.iter().filter(|name| !name.is_empty()) {
            b.output_of(name, 1, None);
        }
        let body = [Attr::Graph("body", &inner)];
        b.node("Loop", &["n", "", "x"], outputs, &body);
        b
    }

    fn passes(n: i64) -> [(&'static str, Value); 2] {
        let [x] = ones(2);
        [x, ("n", Array::new(&[], &[n]).unwrap().into())]
    }

    /// How many islands of all places wait for a run.
    fn idle(runner: &Runner) -> usize {
        let places = runner.islands().unwrap().places();
        let entries = places.values().flat_map(|place| &place.entries);
        let idle = entries.map(|entry| match &entry.what {
            What::Gpu { idle, .. } => idle.len(),
            What::Cpu(_) => 0,
        });
        idle.sum()
    }

    /// The last pass of `n` + 1 fails, on the CPU and without a look at what is on the GPU.
    fn failing() -> ModelBuilder {
        looped(&["last"], |inner| {
            inner.node("Exp", &["s"], &["next"], &[]);
            inner.ints("three", &[1], &[3]);
            inner.node("Sub", &["three", "i"], &["left"], &[]);
            let zero = Attr::Tensor("value", &[1], 11, &[0; 8]);
            inner.node("ConstantOfShape", &["left"], &["zeros"], &[zero]);
        })
    }

    #[test]
    fn a_run_that_fails_gives_its_islands_back() {
        let (device, _) = fake(None);
        let runner = runner(&failing(), &device);
        runner.run(&passes(4)).unwrap();
        let (compiled, waiting) = (runner.compiled(), idle(&runner));
        assert_eq!((compiled, waiting), (3, 3));
        for _ in 0..3 {
            let error = runner.run(&passes(100)).unwrap_err();
            assert!(error.to_string().contains("ConstantOfShape"), "{error}");
            assert_eq!((runner.compiled(), idle(&runner)), (compiled, waiting));
        }
        runner.run(&passes(4)).unwrap();
        assert_eq!(runner.compiled(), compiled);
    }

    #[test]
    fn nothing_is_written_while_work_reads_it() {
        let (device, log) = fake(None);
        // The run fails after its island was submitted, and nobody waits for that.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1]).input_of("n", 7, None);
        b.output("y", &[-1]).output_of("z", 11, None);
        b.node("Relu", &["x"], &["y"], &[]);
        let zero = Attr::Tensor("value", &[1], 11, &[0; 8]);
        b.node("ConstantOfShape", &["n"], &["z"], &[zero]);
        let runner = runner(&b, &device);
        log.lock().unwrap().pending = true;
        let [x] = ones(2);
        let wrong = [x, ("n", Array::new(&[1], &[-1i64]).unwrap().into())];
        for run in 1..=4 {
            runner.run(&wrong).unwrap_err();
            // One submission a run: that of the run before was waited for, this one was not.
            let (submitted, completed) = {
                let log = log.lock().unwrap();
                (log.values[0], log.completed[0])
            };
            assert_eq!((submitted, completed), (run, run - 1));
            assert_eq!((runner.compiled(), idle(&runner)), (1, 1));
        }
    }

    #[test]
    fn a_run_that_is_dropped_between_two_passes_loses_nothing() {
        let (device, log) = fake(None);
        let b = looped(&["last"], |inner| {
            inner.node("Exp", &["s"], &["next"], &[]);
        });
        let runner = runner(&b, &device);
        runner.run(&passes(5)).unwrap();
        assert_eq!((runner.compiled(), idle(&runner)), (3, 3));
        log.lock().unwrap().pending = true;
        for _ in 0..3 {
            let before = log.lock().unwrap().submitted.len();
            {
                let x = passes(5);
                let run = std::pin::pin!(runner.run_async(&x));
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(run.poll(&mut context).is_pending());
            }
            // The island of the first pass has x, that of the second goes back.
            let made = log.lock().unwrap().submitted.len() - before;
            assert!((1..5).contains(&made), "{made}");
            assert_eq!(idle(&runner), 3);
            runner.run(&passes(5)).unwrap();
            assert_eq!((runner.compiled(), idle(&runner)), (3, 3));
        }
    }

    /// The copies of a run: `x` to the GPU, a state to the next pass, and what the CPU reads.
    #[test]
    fn what_a_node_leaves_out_stays_on_the_gpu() {
        let copies = |b: &ModelBuilder, inputs: &[(&str, Value)]| {
            let (device, log) = fake(None);
            let runner = runner(b, &device);
            runner.run(inputs).unwrap();
            assert!(runner.compiled() > 0);
            log.lock().unwrap().copies.len()
        };
        let two = |inner: &mut ModelBuilder| {
            inner.node("Exp", &["s"], &["next"], &[]);
            inner.node("Sigmoid", &["s"], &["more"], &[]);
            inner.output("more", &[-1]);
        };
        for (outputs, wanted) in [
            (&["last", "all"][..], 5 + 1 + 5),
            (&["last"], 5 + 1),
            (&["last", ""], 5 + 1),
            (&["", "all"], 5 + 5),
        ] {
            let found = copies(&looped(outputs, two), &passes(5));
            assert_eq!(found, wanted, "Loop {outputs:?}");
        }

        // A batch of 2, and 3 elements: 6 passes. An element goes to the GPU in each.
        let scan = |opset: i64, outputs: &[&str]| {
            let mut inner = ModelBuilder::new(opset);
            inner.input("s", &[-1]).input("e", &[-1]);
            inner.output("next", &[-1]).output("more", &[-1]);
            inner.node("Mul", &["s", "e"], &["next"], &[]);
            inner.node("Sigmoid", &["next"], &["more"], &[]);
            let mut b = ModelBuilder::new(opset);
            b.input_of("s", 1, None).input_of("x", 1, None);
            for name in outputs.iter().filter(|name| !name.is_empty()) {
                b.output_of(name, 1, None);
            }
            let attributes = [Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
            let inputs = if opset < 9 {
                &["", "s", "x"][..]
            } else {
                &["s", "x"]
            };
            b.node("Scan", inputs, outputs, &attributes);
            b
        };
        let zeros = |shape: &[usize]| -> Value {
            let zeros = vec![0.0f32; shape.iter().product()];
            Array::new(shape, &zeros).unwrap().into()
        };
        let whole = [("s", zeros(&[4])), ("x", zeros(&[6, 4]))];
        for (outputs, wanted) in [
            (&["last", "all"][..], 12 + 1 + 6),
            (&["last"], 12 + 1),
            (&["", "all"], 12 + 6),
        ] {
            let found = copies(&scan(9, outputs), &whole);
            assert_eq!(found, wanted, "Scan {outputs:?}");
        }
        // The last state of each part goes to the CPU, not those before it.
        let batch = [("s", zeros(&[2, 4])), ("x", zeros(&[2, 3, 4]))];
        for (outputs, wanted) in [
            (&["last", "all"][..], 12 + 2 + 6),
            (&["last"], 12 + 2),
            (&["", "all"], 12 + 6),
        ] {
            let found = copies(&scan(8, outputs), &batch);
            assert_eq!(found, wanted, "Scan of set 8 {outputs:?}");
        }

        let mut inner = ModelBuilder::new(21);
        inner.input("e", &[-1]);
        inner.output("one", &[-1]).output("two", &[-1]);
        inner.node("Exp", &["e"], &["one"], &[]);
        inner.node("Sigmoid", &["e"], &["two"], &[]);
        let sequence = [("q", Value::Sequence(vec![zeros(&[4]); 3]))];
        for (outputs, wanted) in [
            (&["y", "z"][..], 3 + 6),
            (&["y"], 3 + 3),
            (&["", "z"], 3 + 3),
        ] {
            let mut b = ModelBuilder::new(21);
            b.input_of("q", 0, None);
            for name in outputs.iter().filter(|name| !name.is_empty()) {
                b.output_of(name, 0, None);
            }
            let body = [Attr::Graph("body", &inner)];
            b.node("SequenceMap", &["q"], outputs, &body);
            assert_eq!(copies(&b, &sequence), wanted, "SequenceMap {outputs:?}");
        }
    }
}
