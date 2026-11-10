//! LOCAL (Atlas): a large surface over host pages rendered in an optimal image kept across command
//! buffers, under the live switch `surface_lazy` (default off).
//!
//! `host_rt_in_place` renders the macOS desktop and a Simulator's display surface straight into
//! their pages as a linear image, where a pass costs far more than into an optimal one (a whole
//! 3200x1800 surface blended, Arrow Lake: 5.1 ms against 1.5). The plain shadow (`shadow.rs`) pays
//! instead a copy in and a keep and merge at every command buffer, and WindowServer's command
//! buffers hold about one pass each: the copies cost more than the linear image.
//!
//! Under the switch a texture over a surface's plane of at least `surface_lazy_min_texels`
//! (default 2,000,000) texels is a shadow ([`takes_surface`]), and three things change for it:
//!
//! - **No copy in where the image still holds the bytes.** An encoder's end leaves the image's
//!   standing ([`Lazy::stand`]), as `shadow::ShadowCarry` leaves it to the command buffer's later
//!   encoders; a later command buffer's encoder takes it ([`Lazy::take`]), so it copies in nothing,
//!   where nothing wrote the bytes since. Every write a command records of them, through anything
//!   else over them (`shadow::ShadowCopies::meets`, an alias of the same pages too) drops it
//!   ([`note_writes`]), as do a remap of host pages and a CPU write through a texture
//!   ([`remapped`], [`cpu_wrote`]).
//! - **No keep and merge.** Its copy back writes the rectangle the commands wrote in, where their
//!   scissors bound it, or every texel. A CPU write inside that rectangle while the command buffer
//!   runs is lost, where the merge keeps it: the guest's CPU does not write a surface it renders
//!   into at the same time.
//! - **Copy back as ever: at each encoder's end**, in the command buffer, so before its completion
//!   reaches the guest. So the guest's CPU, a screenshot, ScreenCaptureKit and the display read the
//!   pages as they read them shadowed or in place, at every command buffer's completion, and a
//!   later command's read through another import is ordered after the copy by the tracker.
//!
//! **What it does not see either**, this switch alone: another texture's copy back in an unordered
//! encoder, until the next resync. `surface_lazy_scoped` and `surface_lazy_present` see it
//! ([`note_copy_back`]).
//!
//! **What it cannot see**: a write of the guest's CPU into the pages between command buffers, which
//! reaches the host through no call. Metal shows it to a later command buffer. Here the image misses
//! it until the next copy in: at least every `surface_lazy_resync_ms` (default 250, 0 never) a
//! surface's next encoder takes no standing and copies in as the plain shadow does.
//!
//! The switch is read as a texture is made and as an encoder ends: a texture keeps its form.
//!
//! **Command buffers encoded out of order**: a standing is taken only from a command buffer already
//! committed ([`committed`]), whose commands Metal orders before the taker's.
//!
//! **What refuses a standing** is on stderr every [`REPORT_MS`] ms while a surface is lazy, by
//! reason and by surface ([`report`]), so a capture names the cause of each copy in.
//!
//! **Under the switch `surface_lazy_scoped`** (default off) a remap or a CPU write through a texture
//! drops the standing of the surfaces over those pages alone ([`remapped`], [`cpu_wrote`]). Off, each
//! moves [`EPOCH`], which drops every surface's standing whatever the pages or the texture: a
//! guest's upload into any texture and any Mach VM call that reports pages.
//!
//! **Under the switch `surface_lazy_present`** (default off) a surface the display presented once
//! ([`presented`]; every lazy surface under `surface_lazy_present_all`) copies back only when
//! something needs its bytes. Its encoders leave what they wrote ahead in the image ([`Pending`]),
//! the rectangle bounding their writes where their scissors bound them, every texel else. Each of
//! these copies it back, once, in a command buffer of its own ([`Lazy::flush`]):
//!
//! - **A present**, after the command buffer that wrote last is committed ([`after_commit`]).
//! - **A command buffer that uses the bytes**, through any other import or a blit of the texture
//!   itself, or copies them in: before its commit ([`met_by`]), where the commit-order tracker
//!   orders the copy after the writers committed before it and before that command buffer. Its
//!   summaries hold every use the encoders recorded, the host memory's among them.
//! - **A later encoder of the writer's own command buffer**, as it opens, inside it
//!   ([`deferred_by`]): the commit-time copy would run after that encoder.
//! - **A CPU read or write through a texture** over the pages, which waits for it ([`cpu_reads`],
//!   [`cpu_wrote`]).
//! - **The clock**: `surface_lazy_present_max_ms` (default 100) after the first write left ahead, on
//!   a thread of its own ([`flush_due`]), so nothing stays stale past it after the guest goes idle.
//!
//! Each moves only what committed command buffers wrote: a write stays out of every copy back
//! until its commit returns, as a copy back recorded before it runs before it.
//!
//! **Two textures' images over one surface** each learn of the other's writes from its copy back,
//! so neither leaves any ahead once both are registered: the counts' `shared`. A draw that samples
//! the surface it renders is no such pair: it reads a copy of the image (`texture/usage_shadow.rs`).
//!
//! **Who can read stale bytes**, each for at most that bound and only of a surface left ahead: the
//! guest's CPU through its own mapping of the pages, which reaches the host through no call, and a
//! host reader of the pages that goes through no command buffer, and a shader that reaches the
//! pages through addresses alone, with no use of them named, as an untracked resource may. Under
//! the switch a CPU write into
//! the pages that lies inside the rectangle is overwritten by the copy back, where
//! `surface_lazy` alone keeps it unless a command buffer runs meanwhile.
//!
//! **A texture released while ahead** is not copied back where nothing else holds its image: its
//! pages may be another surface's by then. Where they are not, a mapped surface's completed writes
//! go missing here: this switch's stale bytes. `shadow_coherent.rs` keeps them until the unmap.
//!
//! **Under the switch `surface_coherent`** the surface's pages trap instead (`shadow_coherent.rs`):
//! no clock, no copy back at a present or a later encoder, and exact news of a CPU write.

use super::command_buffer::CommandBuffer;
use super::device::Device;
use super::queue::CommandQueue;
use super::resource::ResourceKey;
use super::shadow::{bounding, CopyCause, ShadowCopies, ShadowCopy, Step};
use super::shadow_coherent::{count, Coherent, Fallback, Layout, Reader, SyncBy};
use super::tracker::{Summary, Use, UseRange};
use crate::exit_guard;
use std::any::Any;
use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

/// The live switch.
const SWITCH: &str = "surface_lazy";
const DEFAULT_MIN_TEXELS: u64 = 2_000_000;
const DEFAULT_RESYNC_MS: u64 = 250;
/// The live switch that drops a standing by the pages written (the module docs).
const SCOPED: &str = "surface_lazy_scoped";
/// The live switch that leaves a displayed surface's writes ahead in its image (the module docs).
const PRESENT: &str = "surface_lazy_present";
/// With [`PRESENT`]: every lazy surface, presented or not.
const PRESENT_ALL: &str = "surface_lazy_present_all";
/// How long a write stays ahead at most, unless nothing reads it.
const DEFAULT_PRESENT_MAX_MS: u64 = 100;
/// How often the counts go to stderr while a surface is lazy.
const REPORT_MS: u64 = 2000;
/// The committed command buffers remembered: an older one's standing is not taken.
const COMMITTED_KEPT: usize = 256;

/// Moved on by what may have written any surface's bytes without a command.
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// Whether any surface is registered: every hook returns at once while none is.
static ANY: AtomicBool = AtomicBool::new(false);
static TAKEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static RESYNCS: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// The takes refused, by [`Refused`]: the first test each failed.
static REFUSED_BY: [AtomicU64; Refused::COUNT] = [const { AtomicU64::new(0) }; Refused::COUNT];
/// The copies in made of lazy surfaces, by [`CopyCause`]: first, beyond held, changed, bounded.
static IN_BY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// How many surfaces hold writes ahead in their images: every hook returns at once while none does.
static AHEAD: AtomicUsize = AtomicUsize::new(0);
static DEFERRED: AtomicU64 = AtomicU64::new(0);
/// LOCAL (Atlas): own copies back a copy in skipped ([`BesideWrite::own`]).
static OWN_BACKS_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// The copies back not left ahead, a second texture's image lying over the same pages.
static SHARED: AtomicU64 = AtomicU64::new(0);
static FLUSHES: AtomicU64 = AtomicU64::new(0);
static FLUSHED_WHOLE: AtomicU64 = AtomicU64::new(0);
static FLUSHED_TEXELS: AtomicU64 = AtomicU64::new(0);
static DISCARDED: AtomicU64 = AtomicU64::new(0);
/// Textures that bound a surface's image (`surface_twin.rs`).
static TWINS: AtomicU64 = AtomicU64::new(0);
/// Readers made first that became their surface's first shadow (`surface_twin.rs`).
static READERS_FIRST: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PRESENTS_UNMATCHED: AtomicU64 = AtomicU64::new(0);
/// LOCAL (Atlas): standings cleared because their command buffer was dropped uncommitted ([`dropped`]).
static DROPPED_STANDINGS: AtomicU64 = AtomicU64::new(0);
/// Milliseconds since the first report's chance at the last report.
static REPORTED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The surface whose own copy back this thread records: neither a write that drops its standing
    /// nor a use that asks for a copy back.
    static OWN: Cell<*const Lazy> = const { Cell::new(std::ptr::null()) };
    /// LOCAL (Atlas): the surface whose plain copy back of its own image this thread records
    /// ([`Lazy::own_back`]).
    static OWN_BACK: Cell<*const Lazy> = const { Cell::new(std::ptr::null()) };
}

/// Why a take found no standing it could use.
#[derive(Clone, Copy)]
enum Refused {
    /// None stood: the surface's first use, or an encoder's end left the image not holding the truth
    /// ([`Lazy::fall`]). Not among [`REFUSED`]'s.
    NoStanding,
    /// An encoder's end that used the image came between ([`ShadowCopies::touched`]).
    Touched,
    /// A write of the truth came between ([`note_writes`], [`remapped`], [`cpu_wrote`]).
    Written,
    /// [`EPOCH`] moved.
    Epoch,
    /// The standing is the taker's own command buffer's.
    OwnBuffer,
    /// The standing's command buffer is not committed.
    Uncommitted,
}

impl Refused {
    const COUNT: usize = 6;
}

fn registry() -> &'static RwLock<Vec<Weak<Lazy>>> {
    static ALL: OnceLock<RwLock<Vec<Weak<Lazy>>>> = OnceLock::new();
    ALL.get_or_init(RwLock::default)
}

fn committed_ids() -> &'static Mutex<VecDeque<u64>> {
    static IDS: OnceLock<Mutex<VecDeque<u64>>> = OnceLock::new();
    IDS.get_or_init(Mutex::default)
}

/// LOCAL (Atlas): live `surface_lazy_open_ids` (default off): whether a standing's command buffer
/// committed is asked of the command buffers that left a standing and have not committed or gone
/// yet, exactly, instead of the last [`COMMITTED_KEPT`] committed. Those let a standing go stale
/// after 256 commits of every process, a fraction of a second with several Sims and the desktop,
/// so a surface idle that long (the desktop's, a triple buffer's) copied its whole bytes in again
/// as `uncommitted` (2026-11-08 loadlab: 57564 such, 64802 whole copies in).
const OPEN_IDS: &str = "surface_lazy_open_ids";
/// The open command buffers kept at most: past it the exact answer is given up for good.
const OPEN_KEPT: usize = 1 << 16;
static OPEN_OVERFLOW: AtomicBool = AtomicBool::new(false);

fn open_ids() -> &'static Mutex<HashSet<u64>> {
    static IDS: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    IDS.get_or_init(Mutex::default)
}

fn open_exact() -> bool {
    crate::live::on(OPEN_IDS, false) && !OPEN_OVERFLOW.load(Ordering::Relaxed)
}

/// Whether the command buffer `id`, whose encoder left a standing, has committed (or gone).
fn was_committed(id: u64) -> bool {
    if open_exact() {
        !open_ids().lock().unwrap().contains(&id)
    } else {
        committed_ids().lock().unwrap().contains(&id)
    }
}

/// Note an encoder of the command buffer `id` left a standing while it encodes.
fn note_open(id: u64) {
    if !crate::live::on(OPEN_IDS, false) || committed_ids().lock().unwrap().contains(&id) {
        return;
    }
    let mut open = open_ids().lock().unwrap();
    if open.len() >= OPEN_KEPT {
        OPEN_OVERFLOW.store(true, Ordering::Relaxed);
        return;
    }
    open.insert(id);
}

/// LOCAL (Atlas): the command buffer `id` went without a commit. A standing its encoders left
/// stands for writes that never ran, so it goes: with `surface_lazy_open_ids` the open set is what
/// says a standing's command buffer has not committed, and taking `id` out of it alone would read as
/// committed, and a later encoder would skip the copy in it needs. A committed command buffer left
/// the set at its commit, so only one dropped uncommitted looks through the surfaces.
pub(crate) fn dropped(id: u64) {
    if !open_ids().lock().unwrap().remove(&id) {
        return;
    }
    for lazy in surfaces() {
        let mut stood = lazy.stood.lock().unwrap();
        if stood.is_some_and(|stood| stood.id == id) {
            *stood = None;
            DROPPED_STANDINGS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// LOCAL (Atlas): the command buffers committed whose last batch the scheduler has not planned
/// yet ([`planned`]), and the last [`PLANNED_KEPT`] that it planned.
#[derive(Default)]
struct Plans {
    unplanned: HashSet<u64>,
    planned: VecDeque<u64>,
    /// Of those not planned to their end, the end of the parts planned (`batch_range(..).end`).
    through: HashMap<u64, usize>,
}

/// How a write through another import of a command buffer's parts before `part` stands against a
/// held batch going now ([`ordered`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// The scheduler planned every part it lies in: the tracker orders a copy planned now after it.
    Before,
    /// Committed, its part not planned: held for an event the batch going now is not ordered
    /// after, so Metal orders the write after the batch too.
    Held,
    /// Not committed (or its encoder still open): nothing orders it before the batch.
    Uncommitted,
    /// Past what is remembered: not known.
    Unknown,
}

/// The planned command buffers remembered: an older one counts as not planned ([`was_planned`]).
const PLANNED_KEPT: usize = 4096;

fn plans() -> &'static Mutex<Plans> {
    static PLANS: OnceLock<Mutex<Plans>> = OnceLock::new();
    PLANS.get_or_init(Mutex::default)
}

/// LOCAL (Atlas): the scheduler planned the last batch of the command buffer of identity `id`
/// (`command_buffer/submit.rs`): a copy back planned after this is ordered after all of its work.
/// Under the scheduler's lock, one short lock of its own.
pub(crate) fn planned(id: u64) {
    let mut plans = plans().lock().unwrap();
    plans.through.remove(&id);
    if plans.unplanned.remove(&id) {
        if plans.planned.len() == PLANNED_KEPT {
            plans.planned.pop_front();
        }
        plans.planned.push_back(id);
    }
}

/// LOCAL (Atlas): the scheduler planned the parts of the command buffer `id` before `end`, a batch
/// that does not end it (`command_buffer/submit.rs`).
pub(crate) fn planned_through(id: u64, end: usize) {
    let mut plans = plans().lock().unwrap();
    if plans.unplanned.contains(&id) {
        let through = plans.through.entry(id).or_insert(0);
        *through = (*through).max(end);
    }
}

/// How a write of the command buffer `id` in its parts before `part` (`usize::MAX`: its encoder
/// is open) stands against the batch going now.
pub(crate) fn ordered(id: u64, part: usize) -> Order {
    let plans = plans().lock().unwrap();
    if plans.unplanned.contains(&id) {
        return match plans.through.get(&id).is_some_and(|&through| through >= part) {
            true => Order::Before,
            false => Order::Held,
        };
    }
    if plans.planned.contains(&id) {
        return Order::Before;
    }
    drop(plans);
    match committed_ids().lock().unwrap().contains(&id) {
        true => Order::Unknown,
        false => Order::Uncommitted,
    }
}

/// LOCAL (Atlas): whether the scheduler planned any part of the command buffer `id`, which has a
/// batch it has not planned ([`planned_through`]).
pub(crate) fn parts_planned(id: u64) -> bool {
    (plans().lock().unwrap().through.get(&id)).is_some_and(|&through| through > 0)
}

/// Whether the command buffer `id` was committed and has a batch the scheduler has not planned.
pub(crate) fn unplanned(id: u64) -> bool {
    plans().lock().unwrap().unplanned.contains(&id)
}

/// Whether a texture over host pages of `width` and `texels` stays a shadow to render lazily
/// (`host_rt.rs`): `surface_lazy_min_width` (default none) keeps a narrow surface, a Simulator's
/// portrait display among them, out, as it is made and whatever is presented later.
pub(crate) fn takes_surface(width: u32, texels: u64) -> bool {
    let wide = crate::live::get("surface_lazy_min_width")
        .and_then(|v| v.parse().ok())
        .is_none_or(|min: u32| width >= min);
    // LOCAL (Atlas): `surface_lazy_max_texels` (default none) keeps a larger surface out, the
    // desktop's among them: its encoders' scissors span the screen, so each copies back the whole
    // surface, where a Simulator's display copies back what it drew (2026-11-07 loadlab).
    let small = crate::live::get("surface_lazy_max_texels")
        .and_then(|v| v.parse().ok())
        .is_none_or(|max: u64| texels <= max);
    crate::live::on(SWITCH, false)
        && wide
        && small
        && texels
            >= crate::live::get("surface_lazy_min_texels")
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_MIN_TEXELS)
}

/// Every surface registered, none held while the caller works.
fn surfaces() -> Vec<Arc<Lazy>> {
    (registry().read().unwrap().iter())
        .filter_map(Weak::upgrade)
        .collect()
}

/// Where a standing's stale texels and the guest's writes join.
fn bounding_stale(a: Option<[u32; 4]>, b: Option<[u32; 4]>) -> Option<[u32; 4]> {
    match (a, b) {
        (Some(_), Some(_)) => bounding(a, b),
        (a, None) => a,
        (None, b) => b,
    }
}

/// Whether two ranges of host addresses share a byte.
fn meet(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Note a change of the pages under `bytes` without a command (`Device::host_range_remapped`).
pub(crate) fn remapped(bytes: Range<usize>) {
    if !ANY.load(Ordering::Relaxed) {
        return;
    }
    if !crate::live::on(SCOPED, false) {
        EPOCH.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for lazy in surfaces() {
        if lazy.over(&bytes) {
            // The surface's mapping stays while a texture holds it: what is done still lands.
            if let Some(coherent) = lazy.coherent() {
                coherent.abandon();
            }
            lazy.plain.fetch_add(1, Ordering::Relaxed);
            lazy.written.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Note a CPU write through a texture over the host bytes `bytes`, `None` for one over none: a
/// surface over them that holds writes ahead copies them back first, so the CPU's write stays.
pub(crate) fn cpu_wrote(bytes: impl Fn() -> Option<Range<usize>>) {
    if !ANY.load(Ordering::Relaxed) {
        return;
    }
    cpu_reads(&bytes);
    if !crate::live::on(SCOPED, false) {
        EPOCH.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let Some(bytes) = bytes() else {
        return;
    };
    for lazy in surfaces() {
        if lazy.over(&bytes) {
            lazy.plain.fetch_add(1, Ordering::Relaxed);
            lazy.written.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The guest's CPU wrote the pages under `lazy`, the one image over them that traps: the others
/// have only this to tell them, and with no clock their images would keep the old bytes.
pub(crate) fn guest_wrote(lazy: &Lazy) {
    let Some(pages) = &lazy.pages else {
        return;
    };
    for other in surfaces() {
        if !std::ptr::eq(Arc::as_ptr(&other), lazy) && other.over(pages) {
            other.plain.fetch_add(1, Ordering::Relaxed);
            other.written.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Before a CPU read through a texture over the host bytes `bytes`: each surface over them that
/// holds writes ahead copies them back, which this waits for.
pub(crate) fn cpu_reads(bytes: impl Fn() -> Option<Range<usize>>) {
    if !ahead() {
        return;
    }
    let Some(bytes) = bytes() else {
        return;
    };
    for lazy in surfaces() {
        if lazy.over(&bytes) {
            if let Some(flush) = lazy.flush(SyncBy::CpuRead) {
                let _ = flush.wait_until_completed();
            }
        }
    }
}

/// Note that the display presents the surface over the host bytes `bytes`: it leaves its writes
/// ahead from now on, and those it holds are copied back now, or once their last writer commits.
pub(crate) fn presented(bytes: impl Fn() -> Option<Range<usize>>) {
    if !ANY.load(Ordering::Relaxed) || !crate::live::on(PRESENT, false) {
        return;
    }
    let bytes = bytes();
    let mut matched = false;
    for lazy in surfaces() {
        if bytes.as_ref().is_some_and(|bytes| lazy.over(bytes)) {
            matched = true;
            lazy.displayed.store(true, Ordering::Relaxed);
            lazy.presents.fetch_add(1, Ordering::Relaxed);
            // What traps needs no copy back for the display, which samples its image or its pages.
            if lazy.coherent().is_none() {
                lazy.flush_once_committed();
            }
        }
    }
    let count = if matched { &PRESENTS } else { &PRESENTS_UNMATCHED };
    count.fetch_add(1, Ordering::Relaxed);
}

/// The surface whose image the display may sample instead of the pages of `bytes`, under
/// `surface_coherent`: a present copies nothing then. `Some` only where its image holds a standing
/// a command buffer can take (the module docs), and it stays ordered through its own key.
pub(crate) fn display_image(bytes: &Range<usize>) -> Option<Hold> {
    if !ANY.load(Ordering::Relaxed) {
        return None;
    }
    let lazy = surfaces().into_iter().find(|lazy| lazy.over(bytes))?;
    let coherent = lazy.coherent()?;
    let takes = coherent.presented() && lazy.standing_committed() && !lazy.beside_another();
    let owner = || lazy.owners.lock().unwrap().iter().find_map(Weak::upgrade);
    takes.then(owner).flatten()
}

/// A command buffer completed, before its handlers: its writes in images trap from here.
pub(crate) fn completing(id: u64) {
    if ANY.load(Ordering::Relaxed) {
        planned(id);
    }
    if !crate::shadow_coherent::surfaces_tracked() {
        return;
    }
    for lazy in surfaces() {
        if let Some(coherent) = lazy.coherent() {
            coherent.completing(id);
        }
    }
}

/// Associate the records left by the ended encoder with its last recorded part.
pub(crate) fn coherent_parts_recorded(id: u64, end: usize) {
    if crate::shadow_coherent::surfaces_tracked() {
        for lazy in surfaces() {
            if let Some(coherent) = lazy.coherent() {
                coherent.parts_recorded(id, end);
            }
        }
    }
}

/// A batch's parts are complete; later parts of its command buffer may still be waiting.
pub(crate) fn completing_parts(id: u64, parts: std::ops::Range<usize>) {
    if crate::shadow_coherent::surfaces_tracked() {
        for lazy in surfaces() {
            if let Some(coherent) = lazy.coherent() {
                coherent.completing_parts(id, parts.clone());
            }
        }
    }
}

pub(crate) fn failed(id: u64) {
    // Its batches will never be planned: it must not stay in `unplanned` (whose bound clears all).
    planned(id);
    if crate::shadow_coherent::surfaces_tracked() {
        for lazy in surfaces() {
            if let Some(coherent) = lazy.coherent() {
                coherent.failed(id);
            }
        }
    }
}

/// Whether any surface is lazy, one atomic read: while none is, a commit does nothing here.
pub(crate) fn active() -> bool {
    ANY.load(Ordering::Relaxed)
}

/// Note the command buffer of identity `id` committed.
pub(crate) fn committed(id: u64) {
    open_ids().lock().unwrap().remove(&id);
    let mut ids = committed_ids().lock().unwrap();
    if ids.len() == COMMITTED_KEPT {
        ids.pop_front();
    }
    ids.push_back(id);
    drop(ids);
    // Before its commit hands its batches to the scheduler: none is planned yet.
    let mut plans = plans().lock().unwrap();
    // A command buffer whose batches never reach the scheduler (a commit refused) stays here:
    // bounded, the oldest is lost first, which counts it planned.
    if plans.unplanned.len() >= PLANNED_KEPT {
        plans.unplanned.clear();
        plans.through.clear();
    }
    plans.unplanned.insert(id);
}

/// Note a recorded command with `uses` (the host memory's among them) of the command buffer `id`
/// (`shadow::ShadowCarry::id`): each of its writes of a surface's truth drops that surface's
/// standing. A surface's own copy back counts too: its encoder's end reads the count after it
/// ([`Lazy::stand`]). LOCAL (Atlas): a trapping surface keeps each, for a held batch whose
/// encoder took its standing before ([`Beside`], [`late_copy_in`]).
pub(super) fn note_writes(uses: &[Use<ResourceKey>], id: u64, noted: &mut Noted) {
    if !ANY.load(Ordering::Relaxed) {
        return;
    }
    let all = registry().read().unwrap();
    for used in uses.iter().filter(|used| !used.write.is_empty()) {
        for lazy in all.iter().filter_map(Weak::upgrade) {
            if lazy.meets(used) && !lazy.own_thread() {
                let count = lazy.written.fetch_add(1, Ordering::Relaxed) + 1;
                // LOCAL (Atlas) diagnostic: who writes a lazy surface's bytes beside its image,
                // where `M2V_BESIDE_LOG` is set (the first 60, with the recording's frames).
                if lazy.coherent().is_some() && std::env::var_os("M2V_BESIDE_LOG").is_some() {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 60 {
                        eprintln!(
                            "m2v-beside: surface {:?} {}x{} cb {id:#x} use {:?} | {}",
                            lazy.pages.as_ref().map(|p| p.start),
                            lazy.size[0],
                            lazy.size[1],
                            used,
                            std::backtrace::Backtrace::force_capture()
                                .to_string()
                                .lines()
                                .filter(|l| l.contains("metal2vulkan_runtime::"))
                                .map(str::trim)
                                .take(10)
                                .collect::<Vec<_>>()
                                .join(" < "),
                        );
                    }
                }
                if lazy.note_beside(count, id, used) {
                    noted.push((Arc::downgrade(&lazy), count));
                } else {
                    lazy.plain.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// LOCAL (Atlas): the writes [`note_writes`] kept ([`Beside`]) of an encoder whose parts are not
/// all recorded yet: their surface and count, for [`parts_recorded`].
pub(crate) type Noted = Vec<(Weak<Lazy>, u64)>;

/// LOCAL (Atlas): the encoders that made the writes `noted` recorded all their parts before
/// `end` (`command_buffer::State::recorded`): each write lies in a part before it.
/// `id`: their command buffer's identity.
pub(crate) fn parts_recorded(noted: &mut Noted, id: u64, end: usize) {
    for (lazy, count) in noted.drain(..) {
        if let Some(lazy) = lazy.upgrade() {
            lazy.beside_recorded(count, id, end);
        }
    }
}

/// Note a copy back recorded past [`note_writes`]: a command of an unordered encoder. A standing of
/// another texture's image over the bytes must drop with it, which `surface_lazy` alone leaves to
/// the next resync: the new switches close that.
pub(crate) fn note_copy_back(uses: &[Use<ResourceKey>], id: u64, noted: &mut Noted) {
    if ANY.load(Ordering::Relaxed)
        && (crate::live::on(SCOPED, false) || crate::live::on(PRESENT, false))
    {
        note_writes(uses, id, noted);
    }
}

/// Whether any surface holds writes ahead in its image, one atomic read.
pub(crate) fn ahead() -> bool {
    AHEAD.load(Ordering::Relaxed) > 0
}

/// The surfaces to copy back before the commit of a command buffer whose encoders' uses are
/// `summaries`, its buffers lying over the host bytes `bytes`: each that committed writes of lie
/// ahead and that it uses the bytes of (the module docs). A copy in is such a use, so its command
/// buffer's own writes wait for its commit. The bytes find a reader on another device, whose keys
/// are its own.
pub(crate) fn met_by(summaries: &[&Summary<ResourceKey>], bytes: &[Range<usize>]) -> Vec<Arc<Lazy>> {
    let mut met = Vec::new();
    // Most surfaces stay ahead for good where the pages trap: their keys rule most of them out.
    let keys: HashSet<ResourceKey> = (summaries.iter())
        .flat_map(|s| s.lazy_uses().map(|used| used.key))
        .collect();
    for lazy in surfaces() {
        let keyed = lazy.truth.get().is_some_and(|(key, alias, _)| {
            keys.contains(key) || alias.is_some_and(|alias| keys.contains(&alias))
        });
        let over = || bytes.iter().any(|bytes| lazy.over(bytes));
        if !keyed && !over() {
            continue;
        }
        let settled = (lazy.pending.lock().unwrap().as_ref())
            .is_some_and(|left| left.settled.is_some());
        if !keyed {
            if settled && !lazy.own_thread() {
                met.push(lazy);
            }
            continue;
        }
        // An untracked use counts: the tracker orders nothing by it, but its reads are the
        // pages' all the same, and a trapping surface has no clock to bring them later.
        let used = || (summaries.iter()).any(|s| s.lazy_uses().any(|u| lazy.meets(u)));
        if settled && !lazy.own_thread() && used() {
            let tracked = || (summaries.iter()).any(|s| s.all_uses().iter().any(|u| lazy.meets(u)));
            if !tracked() {
                count(Fallback::MetUntracked);
            }
            met.push(lazy);
        }
    }
    met
}

/// After the commit of the command buffer of identity `id`: a copy back of what it wrote may run,
/// and the presents that waited for it do.
pub(crate) fn after_commit(id: u64) {
    if !ahead() {
        return;
    }
    for lazy in surfaces() {
        let moved = (lazy.pending.lock().unwrap().as_mut()).is_some_and(|left| left.committed(id));
        if let Some(coherent) = lazy.coherent() {
            coherent.committed(id);
            continue;
        }
        let wants =
            lazy.flush_after
                .compare_exchange(id, 0, Ordering::Relaxed, Ordering::Relaxed);
        // A texture that came beside it while this command buffer was open reads the copy back.
        if wants.is_ok() || (moved && lazy.beside_another()) {
            lazy.flush(SyncBy::GpuReader);
        }
    }
}

/// What earlier encoders of the command buffer of identity `id` left ahead, for the encoder opening
/// now to copy back: each surface, its copy and what it holds until the copy completes.
pub(crate) fn deferred_by(id: u64) -> Vec<(Arc<Lazy>, ShadowCopy, Vec<Hold>)> {
    let mut left = Vec::new();
    for lazy in surfaces() {
        // A command that meets its bytes copies them back itself ([`met_by_command`]).
        if lazy.coherent().is_some() {
            continue;
        }
        let mut pending = lazy.pending.lock().unwrap();
        let Some(ahead) = pending.as_mut() else {
            continue;
        };
        let Some(at) = ahead.open.iter().position(|(open, _)| *open == id) else {
            continue;
        };
        let (_, area) = ahead.open.swap_remove(at);
        let copy = copy_back_of(ahead.copies.clone(), area);
        let holds = ahead.holds.clone();
        if ahead.settled.is_none() && ahead.open.is_empty() {
            *pending = None;
            drop(pending);
            lazy.left_behind();
        } else {
            drop(pending);
        }
        left.push((lazy, copy, holds));
    }
    left
}

/// What the command buffer `id`'s encoders left ahead, for a copy back before it signals a shared
/// event, whose CPU waiter reads the pages once it is signalled: `None` where they left nothing.
/// A surface that does not trap copies back as the copies' encoder opens ([`deferred_by`]); one
/// that traps keeps its record, which the copy repeats, so its pages trap again at completion.
pub(crate) fn signalled_by<M>(id: u64) -> Option<Vec<(Arc<Lazy>, ShadowCopy<M>, Vec<Hold>)>> {
    let mut copies = Vec::new();
    let mut any = false;
    for lazy in surfaces() {
        let pending = lazy.pending.lock().unwrap();
        let Some(ahead) = pending.as_ref() else {
            continue;
        };
        let Some((_, area)) = ahead.open.iter().find(|(open, _)| *open == id) else {
            continue;
        };
        any = true;
        if lazy.coherent().is_some() {
            let copy = copy_back_of(ahead.copies.clone(), *area);
            let holds = ahead.holds.clone();
            drop(pending);
            copies.push((lazy, copy, holds));
        }
    }
    any.then_some(copies)
}

/// The copy in a held batch of the command buffer `id` takes as it goes, of a trapping surface
/// an encoder of it took the standing of after a wait for a shared event (`shadow::LateCopies`):
/// what the guest's CPU wrote since that encoding, before the signal, one copy per rectangle
/// ([`Coherent::taking_late`](super::shadow_coherent)). None where it wrote nothing, or the
/// surface no longer traps.
/// `left`: an earlier encoder of it left writes ahead in the image before the wait.
///
/// LOCAL (Atlas), the fourth path: with them, what other command buffers wrote of the bytes
/// through another import (a buffer over the pages, another texture's copy back) after the
/// encoder took the standing (`written`, [`Lazy::written`] then), where the scheduler planned
/// that command buffer before this batch: the tracker orders the copy after its write, as Metal
/// orders it before the batch through the event the batch waited for. A write whose part is not
/// planned yet is ordered after the batch, by Metal too, and left ([`Lazy::beside_since`]).
pub(crate) fn late_copy_in(
    copies: &Arc<ShadowCopies>,
    id: u64,
    left: bool,
    written: u64,
) -> Vec<ShadowCopy> {
    let Some(lazy) = copies.lazy.as_ref() else {
        return Vec::new();
    };
    let Some(coherent) = lazy.coherent() else {
        return Vec::new();
    };
    let mut areas = coherent.taking_late(id, left, copies.cuts());
    let beside = lazy.beside_since(written, id, coherent);
    areas.extend(coherent.taking_beside(id, left, beside));
    let list: Vec<ShadowCopy> = (areas.into_iter())
        .map(|area| ShadowCopy {
            copies: Arc::clone(copies),
            step: Step::Into,
            kept: false,
            area: Some(area),
            cause: Some(CopyCause::Bounded),
            moves: None,
        })
        .collect();
    let texels = list.iter().map(ShadowCopy::texels_copied_in).sum();
    if !list.is_empty() {
        lazy.copied_in(CopyCause::Bounded, texels);
    }
    list
}

/// LOCAL (Atlas): the copies a batch of the command buffer `id` planned after its commit (it waited
/// for an event), its parts' uses `uses`, takes of the trapping surfaces whose bytes they meet
/// ([`Coherent::before_late_batch`]): its commit's copy back ([`met_by`]) covered what ran then,
/// and what completed or went since lies before the batch too: the copies back, with what each
/// holds until it completes. Under the scheduler's lock; nothing waits.
pub(crate) fn before_late_batch<'a>(
    id: u64,
    uses: impl Fn() -> Vec<&'a Use<ResourceKey>>,
) -> Vec<(ShadowCopy, Vec<Hold>)> {
    let mut before = Vec::new();
    if !ahead() {
        return before;
    }
    let uses = uses();
    for lazy in surfaces() {
        let Some(coherent) = lazy.coherent() else {
            continue;
        };
        if lazy.own_thread() || !uses.iter().any(|used| lazy.meets(used)) {
            continue;
        }
        let late = coherent.before_late_batch(id, lazy.writes_of(id, &uses));
        let left = (lazy.pending.lock().unwrap().as_ref())
            .map(|left| (left.settled, left.copies.clone(), left.holds.clone()));
        if let Some((mark, _)) = late.flush {
            match &left {
                Some((Some(area), held, holds)) => {
                    let copy: ShadowCopy = copy_back_of(held.clone(), *area);
                    coherent.flush_recorded(copy.texels_back() * 4);
                    FLUSHES.fetch_add(1, Ordering::Relaxed);
                    FLUSHED_TEXELS.fetch_add(copy.texels_back(), Ordering::Relaxed);
                    before.push((copy, holds.clone()));
                }
                _ => {
                    count(Fallback::FlushNothingLeft);
                    coherent.late_batch_failed(id, mark);
                }
            }
        }
    }
    before
}

/// LOCAL (Atlas): the copies in the batch of the command buffer `id` going now takes first, of
/// each trapping surface a late batch's copy back kept a record of it for
/// ([`Coherent::before_late_batch`]): what other command buffers wrote through other imports
/// since, in parts the scheduler planned (path 4's `Lazy::beside_since`, `Coherent::taking_beside`).
/// Its record's landing at completion then carries them. Under the scheduler's lock.
pub(crate) fn owed_copies_in(id: u64) -> Vec<ShadowCopy> {
    let mut list = Vec::new();
    if !crate::shadow_coherent::owes_copies_in() {
        return list;
    }
    for lazy in surfaces() {
        let Some(coherent) = lazy.coherent() else {
            continue;
        };
        let Some(since) = coherent.take_owed_in(id) else {
            continue;
        };
        let held = (lazy.pending.lock().unwrap().as_ref()).map(|left| left.copies.clone());
        let Some(Ok(copies)) = held.map(|held| held.downcast::<ShadowCopies>()) else {
            count(Fallback::PlanLeftPlanned);
            continue;
        };
        let beside = lazy.beside_since(since, id, coherent);
        let areas = coherent.taking_beside(id, false, beside);
        if areas.is_empty() {
            continue;
        }
        count(Fallback::PlanOwedCopyIn);
        let mut texels = 0;
        for area in areas {
            let copy = ShadowCopy {
                copies: Arc::clone(&copies),
                step: Step::Into,
                kept: false,
                area: Some(area),
                cause: Some(CopyCause::Bounded),
                moves: None,
            };
            texels += copy.texels_copied_in();
            list.push(copy);
        }
        lazy.copied_in(CopyCause::Bounded, texels);
    }
    list
}

/// The copies back a command of the command buffer `id` needs before it, its uses `uses`: of what
/// that command buffer's earlier encoders left ahead in a trapping surface whose bytes it meets.
/// The record stays, whose texels the copy repeats, so what the record holds lasts the copy.
pub(super) fn met_by_command<M>(
    id: u64,
    uses: &[Use<ResourceKey>],
    shares: impl Fn(&ShadowCopies) -> bool,
) -> Vec<ShadowCopy<M>> {
    let mut copies = Vec::new();
    for lazy in surfaces() {
        if lazy.coherent().is_none() {
            continue;
        }
        let pending = lazy.pending.lock().unwrap();
        let Some(ahead) = pending.as_ref() else {
            continue;
        };
        let Some((_, area)) = ahead.open.iter().find(|(open, _)| *open == id) else {
            continue;
        };
        let shared = ahead.copies.downcast_ref::<ShadowCopies>().is_some_and(&shares);
        if shared || uses.iter().any(|used| lazy.meets(used)) {
            copies.push(copy_back_of(ahead.copies.clone(), *area));
        }
    }
    copies
}

/// The copies back the clock asks for (the module docs): whether any surface holds writes ahead.
fn flush_due(max: Duration) -> bool {
    let mut any = false;
    for lazy in surfaces() {
        // Nothing stale here but what the traps answer, while they do.
        if let Some(coherent) = lazy.coherent() {
            if crate::live::on("surface_coherent", false) {
                any |= lazy.ahead.load(Ordering::Relaxed);
                continue;
            }
            coherent.abandon();
        }
        let due = (lazy.pending.lock().unwrap().as_ref()).map(|left| {
            let waited = left.since.elapsed();
            waited >= max && (left.settled.is_some() || waited >= max * 4)
        });
        any |= due.is_some();
        if due == Some(true) {
            let Some(_section) = exit_guard::enter() else {
                return false;
            };
            exit_guard::lowering_program_calls(|| lazy.flush(SyncBy::Unmap));
        }
    }
    any
}

/// The thread of the clock, started with the first write left ahead.
fn start_clock() -> Option<std::thread::Thread> {
    static CLOCK: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    CLOCK
        .get_or_init(|| {
            let builder = std::thread::Builder::new().name("m2v-surface-clock".into());
            let run = || loop {
                if exit_guard::closed() {
                    return;
                }
                let max = (crate::live::get("surface_lazy_present_max_ms"))
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(DEFAULT_PRESENT_MAX_MS)
                    .max(1);
                match flush_due(Duration::from_millis(max)) {
                    true => std::thread::sleep(Duration::from_millis(max.div_ceil(4)).min(exit_guard::WAKE)),
                    false => std::thread::park_timeout(exit_guard::WAKE),
                }
            };
            let thread = exit_guard::spawn(builder, run).ok()?;
            Some(thread.thread().clone())
        })
        .clone()
}

/// The counts by reason and by surface, on stderr at most every [`REPORT_MS`] ms.
fn report() {
    static START: OnceLock<Instant> = OnceLock::new();
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let last = REPORTED.load(Ordering::Relaxed);
    if now < last + REPORT_MS
        || REPORTED
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
    let (taken, refused, resyncs) = counts();
    let by = REFUSED_BY.each_ref().map(read);
    let copied = IN_BY.each_ref().map(read);
    eprintln!(
        "surface_lazy: taken {taken} refused {refused} resyncs {resyncs} | refused: touched {} \
         written {} epoch {} own {} uncommitted {} no-standing {} | in: first {} beyond-held {} \
         changed {} bounded {} | ahead: deferred {} shared {} flushes {} whole {} texels {} \
         discarded {} presents {} unmatched {} twins {} readers-first {} own-backs-skipped {} \
         dropped-standings {}",
        by[Refused::Touched as usize],
        by[Refused::Written as usize],
        by[Refused::Epoch as usize],
        by[Refused::OwnBuffer as usize],
        by[Refused::Uncommitted as usize],
        by[Refused::NoStanding as usize],
        copied[0],
        copied[1],
        copied[2],
        copied[3],
        read(&DEFERRED),
        read(&SHARED),
        read(&FLUSHES),
        read(&FLUSHED_WHOLE),
        read(&FLUSHED_TEXELS),
        read(&DISCARDED),
        read(&PRESENTS),
        read(&PRESENTS_UNMATCHED),
        read(&TWINS),
        read(&READERS_FIRST),
        read(&OWN_BACKS_SKIPPED),
        read(&DROPPED_STANDINGS),
    );
    eprintln!("coherent_writer_wins: yielded {}", super::shadow_coherent::YIELDED.load(Ordering::Relaxed));
    // LOCAL (Atlas, lab diagnostics): why the large shadows' copies back were recorded.
    for (lazy, name) in [(1usize, "lazy"), (0, "plain")] {
        let parts: Vec<String> = (0..12)
            .filter_map(|w| {
                let n = super::shadow::BACK_WHY[lazy][w].load(Ordering::Relaxed);
                let t = super::shadow::BACK_WHY_TEXELS[lazy][w].load(Ordering::Relaxed);
                (n > 0).then(|| format!("{} {n}/{}M", super::shadow::BACK_WHY_NAMES[w], t / 1_000_000))
            })
            .collect();
        if !parts.is_empty() {
            eprintln!("copy_back_why {name}: {}", parts.join(" "));
        }
    }
    for (large, name) in [(1usize, ">=1M"), (0, "<1M")] {
        let parts: Vec<String> = (0..4)
            .filter_map(|w| {
                let n = super::shadow::BACK_SITE[large][w].load(Ordering::Relaxed);
                let t = super::shadow::BACK_SITE_TEXELS[large][w].load(Ordering::Relaxed);
                (n > 0).then(|| format!("{} {n}/{}M", super::shadow::BACK_SITE_NAMES[w], t / 1_000_000))
            })
            .collect();
        if !parts.is_empty() {
            eprintln!("copy_back_site {name}: {}", parts.join(" "));
        }
    }
    for lazy in surfaces().iter().take(16) {
        eprintln!(
            "surface_lazy:   {:p} {:#x} {}x{} displayed {} taken {} refused {} in {} presents {} \
             coherent {}/{} defer-no {:?}",
            Arc::as_ptr(lazy),
            lazy.pages.as_ref().map_or(0, |pages| pages.start),
            lazy.size[0],
            lazy.size[1],
            lazy.displayed.load(Ordering::Relaxed),
            read(&lazy.taken),
            read(&lazy.refused),
            read(&lazy.copied_in),
            read(&lazy.presents),
            lazy.coherent.get().is_some(),
            lazy.coherent().is_some(),
            lazy.defer_no.each_ref().map(read),
        );
    }
}

/// A texture bound a surface's image (`surface_twin.rs`).
pub(crate) fn twin_bound() {
    TWINS.fetch_add(1, Ordering::Relaxed);
}

/// A lazy surface's reader made first became its first shadow (`surface_twin.rs`).
pub(crate) fn reader_first() {
    READERS_FIRST.fetch_add(1, Ordering::Relaxed);
}

/// The counts so far, for a lane or a stderr line: standings taken, refused, and resyncs.
pub fn counts() -> (u64, u64, u64) {
    (
        TAKEN.load(Ordering::Relaxed),
        REFUSED.load(Ordering::Relaxed),
        RESYNCS.load(Ordering::Relaxed),
    )
}

/// What an encoder's end left of the image.
#[derive(Clone, Copy)]
struct Stood {
    /// The command buffer's identity (`shadow::ShadowCarry::id`).
    id: u64,
    /// `ShadowCopies::touched` as the encoder left it.
    touched: u64,
    held: Option<[u32; 4]>,
    stale: Option<[u32; 4]>,
    written: u64,
    /// [`Lazy::plain`] as the encoder left it.
    plain: u64,
    epoch: u64,
}

/// What a copy back holds until it completes: its image and its bytes. Also the shape of [`Lazy`]'s
/// queue, device and copies: named, they lie past the compiler's depth for `Send` and `Sync`, in
/// this crate and in every crate that uses it.
pub(crate) type Hold = Arc<dyn Any + Send + Sync>;

/// What a surface's encoders left ahead in its image: its bytes hold none of it yet.
struct Pending {
    /// The rectangle bounding what committed command buffers wrote, `Some(None)` for every texel:
    /// what a copy back moves. `None` for nothing yet.
    settled: Option<Option<[u32; 4]>>,
    /// What each command buffer not committed wrote: no copy back can run after it yet, and one
    /// over its texels would write what the image holds without it, undefined if it copied none
    /// in. Moved to `settled` once its commit returns ([`after_commit`]), not at [`committed`],
    /// which notes a commit about to be made.
    open: Vec<(u64, Option<[u32; 4]>)>,
    /// When the first of them was left, or the last copy back that left some.
    since: Instant,
    /// The `Arc<ShadowCopies>` to copy back.
    copies: Hold,
    holds: Vec<Hold>,
}

impl Pending {
    /// Note that the command buffer of identity `id` committed: whether it wrote here.
    fn committed(&mut self, id: u64) -> bool {
        let Some(at) = self.open.iter().position(|(open, _)| *open == id) else {
            return false;
        };
        let (_, area) = self.open.swap_remove(at);
        self.settled = Some(match self.settled {
            Some(settled) => bounding(settled, area),
            None => area,
        });
        true
    }
}

/// A copy back of `area` of `copies`, as an encoder's end makes it.
fn copy_back_of<M>(copies: Hold, area: Option<[u32; 4]>) -> ShadowCopy<M> {
    ShadowCopy {
        copies: copies.downcast().expect("a surface's copies"),
        step: Step::Back,
        kept: false,
        area,
        cause: None,
        moves: None,
    }
}

/// The writes left ahead so far, for a lane.
#[derive(Clone, Copy, Debug, Default)]
pub struct AheadCounts {
    /// The copies back encoders left for later.
    pub deferred: u64,
    /// The copies back made of them.
    pub flushes: u64,
    /// Of those, the ones of every texel.
    pub whole: u64,
    /// The texels those copies moved.
    pub texels: u64,
    /// The copies dropped, their texture gone.
    pub discarded: u64,
    /// The textures that bound a surface's image (`surface_twin.rs`).
    pub twins: u64,
}

/// The counts of writes left ahead so far.
pub fn ahead_counts() -> AheadCounts {
    let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
    AheadCounts {
        deferred: read(&DEFERRED),
        flushes: read(&FLUSHES),
        whole: read(&FLUSHED_WHOLE),
        texels: read(&FLUSHED_TEXELS),
        discarded: read(&DISCARDED),
        twins: read(&TWINS),
    }
}

/// LOCAL (Atlas): the writes of a trapping surface's bytes through another import, by the
/// [`Lazy::written`] count each made, for a held batch's copy in (`late_copy_in`): the last
/// [`BESIDE_KEPT`], each with its command buffer's identity (0: not known) and rectangle (`None`:
/// every texel), and the count the last one let go reached.
///
/// Each write is kept as a [`BesideWrite`]; one of the same command buffer's open encoder right
/// after another joins it, its rectangle the two's bounding one: the pages hold the truth over all
/// of it as the copy in reads them (it syncs what is done first, and refuses what runs).
#[derive(Default)]
struct Beside {
    writes: VecDeque<BesideWrite>,
    lost: u64,
}

#[derive(Clone, Copy)]
struct BesideWrite {
    /// The [`Lazy::written`] count it made (the last, of joined ones).
    count: u64,
    id: u64,
    /// The end of its command buffer's parts it lies before; `usize::MAX` while its encoder is
    /// open ([`parts_recorded`]).
    part: usize,
    area: Option<[u32; 4]>,
    copied: bool,
    /// LOCAL (Atlas): every write joined in it was the surface's own plain copy back of its image
    /// ([`Lazy::own_back`]): its bytes hold what the image holds, so no copy in needs them.
    own: bool,
}

const BESIDE_KEPT: usize = 256;

/// One surface's standing.
pub(crate) struct Lazy {
    /// LOCAL (Atlas, lab diagnostics): `defer`'s refusals by exit (not presented, beside
    /// another, keeps gone, no queue, the traps refused).
    defer_no: [AtomicU64; 5],
    /// LOCAL (Atlas): its surface stopped trapping for another image over it
    /// (`surface_coherent_writer_wins`): the standing it kept while the pages trapped is not
    /// trusted, and its next take copies the whole image in.
    yielded: std::sync::atomic::AtomicBool,
    truth: OnceLock<(ResourceKey, Option<ResourceKey>, UseRange)>,
    written: AtomicU64,
    /// LOCAL (Atlas): the writes counted in [`Lazy::written`] that left no [`Beside`] entry
    /// (CPU writes, remaps, writes it did not keep): an ordered take may not pass over them.
    plain: AtomicU64,
    /// LOCAL (Atlas): [`Beside`], of a trapping surface.
    beside: Mutex<Beside>,
    stood: Mutex<Option<Stood>>,
    resynced: Mutex<Instant>,
    /// The [`Device`] its queue comes from.
    device: Hold,
    /// The host addresses of its pages; `None` where they lie in none now.
    pages: Option<Range<usize>>,
    /// Its width and height, for the counts.
    size: [u32; 2],
    /// The display presented it ([`presented`]).
    displayed: AtomicBool,
    /// Weakly, what its copies back hold ([`Lazy::keeps`]), set as its texture is made.
    keeps: OnceLock<[Weak<dyn Any + Send + Sync>; 2]>,
    pending: Mutex<Option<Pending>>,
    /// `pending` holds one, one atomic read.
    ahead: AtomicBool,
    /// The identity of the command buffer to copy back after the commit of, 0 for none.
    flush_after: AtomicU64,
    /// The [`CommandQueue`] of its copies back, made with its first write left ahead.
    queue: OnceLock<Hold>,
    taken: AtomicU64,
    refused: AtomicU64,
    copied_in: AtomicU64,
    presents: AtomicU64,
    /// Its trap coherence (`shadow_coherent.rs`), where the texture's image takes it.
    coherent: OnceLock<Arc<Coherent>>,
    /// Weakly, the textures the display may sample instead of the pages ([`display_image`]): its
    /// own, and those that bind its image (`surface_twin.rs`).
    owners: Mutex<Vec<Weak<dyn Any + Send + Sync>>>,
}

impl Lazy {
    /// LOCAL (Atlas, DEEP-GPU): the [`Device`] its queue comes from.
    pub(crate) fn device(&self) -> Option<&Device> {
        self.device.downcast_ref::<Device>()
    }

    /// The state of a new shadow of `size` and `texels` texels of `device` with `surface` as its
    /// backing over the host addresses `pages`, where the switch takes it.
    pub(super) fn of(
        device: &Device,
        surface: bool,
        pages: impl FnOnce() -> Option<Range<usize>>,
        size: [u32; 2],
        texels: u64,
    ) -> Option<Arc<Lazy>> {
        (surface && takes_surface(size[0], texels))
            .then(|| Lazy::new(Arc::new(device.clone()), pages(), size))
    }

    /// A surface of `size` over the host addresses `pages`, its queue from `device`.
    fn new(device: Hold, pages: Option<Range<usize>>, size: [u32; 2]) -> Arc<Lazy> {
        Arc::new(Lazy {
            defer_no: Default::default(),
            yielded: Default::default(),
            truth: OnceLock::new(),
            written: AtomicU64::new(0),
            plain: AtomicU64::new(0),
            beside: Mutex::default(),
            stood: Mutex::new(None),
            resynced: Mutex::new(Instant::now()),
            device,
            pages,
            size,
            displayed: AtomicBool::new(false),
            keeps: OnceLock::new(),
            pending: Mutex::new(None),
            ahead: AtomicBool::new(false),
            flush_after: AtomicU64::new(0),
            queue: OnceLock::new(),
            taken: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            copied_in: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            coherent: OnceLock::new(),
            owners: Mutex::new(Vec::new()),
        })
    }

    /// Its pages trap, through `read` of its image, laid out as `layout`.
    pub(crate) fn traps(self: &Arc<Self>, layout: Layout, read: Reader) {
        let _ = self.coherent.set(Coherent::new(layout, read, Arc::downgrade(self)));
    }

    /// The texture over it, the display's way to its image.
    pub(crate) fn owned_by(&self, texture: Weak<dyn Any + Send + Sync>) {
        let mut owners = self.owners.lock().unwrap();
        owners.retain(|owner| owner.strong_count() > 0);
        owners.push(texture);
    }

    /// Its trap coherence, while it holds: `None` where it never traps or no longer does.
    pub(crate) fn coherent(&self) -> Option<&Arc<Coherent>> {
        self.coherent.get().filter(|coherent| coherent.is_live())
    }

    /// LOCAL (Atlas): its surface gave its pages up to another image ([`Lazy::yielded`]).
    pub(crate) fn forget_standing(&self) {
        self.yielded.store(true, Ordering::Relaxed);
    }

    /// LOCAL (Atlas, lab diagnostics): the takes of its standing so far.
    pub(crate) fn size_and_taken(&self) -> ([u32; 2], u64) {
        (self.size, self.taken.load(Ordering::Relaxed))
    }

    /// Whether its image must stay whole: a trapping surface's copies back are any rectangle.
    pub(super) fn whole_image(&self) -> bool {
        self.coherent.get().is_some_and(|coherent| coherent.is_live())
    }

    /// Whether it writes back keeping and merging, a CPU write having come lately.
    pub(super) fn wants_merge(&self) -> bool {
        self.coherent().is_some_and(|coherent| coherent.wants_merge())
    }

    /// Whether a standing stands, from a command buffer already committed.
    fn standing_committed(&self) -> bool {
        let stood = *self.stood.lock().unwrap();
        stood.is_some_and(|stood| was_committed(stood.id))
    }

    /// `settled` is what ran and is not in the pages, and whether any record stays at all.
    pub(crate) fn settled_coherently(&self, settled: Option<[u32; 4]>, records: bool) {
        let mut pending = self.pending.lock().unwrap();
        let Some(left) = pending.as_mut() else {
            return;
        };
        left.settled = settled.map(Some);
        if !records {
            *pending = None;
            drop(pending);
            self.left_behind();
        }
    }

    /// Note what its copies back hold, weakly: its image, and the bytes its texture lies over.
    pub(crate) fn keeps(&self, image: Weak<dyn Any + Send + Sync>, bytes: Weak<dyn Any + Send + Sync>) {
        let _ = self.keeps.set([image, bytes]);
    }

    fn meets(&self, used: &Use<ResourceKey>) -> bool {
        self.truth.get().is_some_and(|(key, alias, range)| {
            (used.key == *key || Some(used.key) == *alias) && used.range.overlaps(range)
        })
    }

    /// Whether its pages meet the host addresses `bytes`.
    fn over(&self, bytes: &Range<usize>) -> bool {
        self.pages.as_ref().is_some_and(|pages| meet(pages, bytes))
    }

    /// Whether this thread records this surface's own copy back.
    pub(super) fn own_thread(&self) -> bool {
        OWN.with(Cell::get) == std::ptr::from_ref(self)
    }

    /// LOCAL (Atlas): mark this thread as recording a plain copy back of this surface's own image
    /// until the mark drops: still a write of its bytes for every count and plan, but one a later
    /// copy in skips ([`BesideWrite::own`]).
    pub(crate) fn own_back(&self) -> impl Drop {
        struct OwnBack(*const Lazy);
        impl Drop for OwnBack {
            fn drop(&mut self) {
                OWN_BACK.with(|own| own.set(self.0));
            }
        }
        OwnBack(OWN_BACK.with(|own| own.replace(std::ptr::from_ref(self))))
    }

    /// Mark this thread as recording its own copy back until the mark drops.
    pub(crate) fn own(&self) -> impl Drop {
        struct Own(*const Lazy);
        impl Drop for Own {
            fn drop(&mut self) {
                OWN.with(|own| own.set(self.0));
            }
        }
        Own(OWN.with(|own| own.replace(std::ptr::from_ref(self))))
    }

    /// Note a copy in of its bytes for `cause`.
    pub(super) fn copied_in(&self, cause: CopyCause, texels: u64) {
        if let Some(coherent) = self.coherent() {
            coherent.copied_in(texels);
        }
        let at = match cause {
            CopyCause::First => 0,
            CopyCause::BeyondHeld => 1,
            CopyCause::Changed(_) => 2,
            CopyCause::Bounded => 3,
        };
        IN_BY[at].fetch_add(1, Ordering::Relaxed);
        self.copied_in.fetch_add(1, Ordering::Relaxed);
    }

    /// Leave what an encoder of the command buffer of identity `id` wrote inside `area`, `None` for
    /// anywhere, ahead in the image: whether it does, else its copy back goes as ever.
    pub(super) fn defer(
        self: &Arc<Self>,
        copies: &Arc<ShadowCopies>,
        truth: (ResourceKey, Option<ResourceKey>, UseRange),
        area: Option<[u32; 4]>,
        id: u64,
    ) -> bool {
        let coherent = self.coherent();
        if coherent.is_none()
            && (!crate::live::on(PRESENT, false)
                || !(self.displayed.load(Ordering::Relaxed) || crate::live::on(PRESENT_ALL, false)))
        {
            count(Fallback::LazyDeferNotPresent);
            self.defer_no[0].fetch_add(1, Ordering::Relaxed); // LOCAL (Atlas): diagnostics
            return false;
        }
        // What it leaves ahead only hooks that find it can bring back, standing or not.
        self.register(truth);
        // Another texture's image over these pages learns of a write through the copy back.
        if self.beside_another() {
            SHARED.fetch_add(1, Ordering::Relaxed);
            count(Fallback::LazyDeferBeside);
            self.defer_no[1].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let Some(holds) = self.keeps.get() else {
            count(Fallback::LazyDeferKeepsGone);
            self.defer_no[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let holds: Option<Vec<Hold>> = holds.iter().map(Weak::upgrade).collect();
        let Some(holds) = holds else {
            count(Fallback::LazyDeferKeepsGone);
            self.defer_no[2].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if self.queue.get().is_none() {
            let device = self.device.downcast_ref::<Device>();
            let Some(queue) = device.and_then(|d| d.new_command_queue().ok()) else {
                count(Fallback::LazyDeferNoQueue);
                self.defer_no[3].fetch_add(1, Ordering::Relaxed);
                return false;
            };
            let _ = self.queue.set(Arc::new(queue));
        }
        // Its record is what a trap copies: no page, no deferring.
        if coherent.is_some_and(|coherent| !coherent.defers(id, area)) {
            self.defer_no[4].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut pending = self.pending.lock().unwrap();
        match &mut *pending {
            Some(left) => match left.open.iter_mut().find(|(open, _)| *open == id) {
                Some((_, wrote)) => *wrote = bounding(*wrote, area),
                None => left.open.push((id, area)),
            },
            None => {
                *pending = Some(Pending {
                    settled: None,
                    open: vec![(id, area)],
                    since: Instant::now(),
                    copies: copies.clone(),
                    holds,
                });
                drop(pending);
                self.ahead.store(true, Ordering::Relaxed);
                if AHEAD.fetch_add(1, Ordering::Relaxed) == 0 {
                    if let Some(clock) = start_clock() {
                        clock.unpark();
                    }
                }
            }
        }
        DEFERRED.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Whether another registered texture's image lies over its pages.
    fn beside_another(self: &Arc<Self>) -> bool {
        let beside = |other: &Arc<Lazy>| {
            !Arc::ptr_eq(other, self)
                && (self.pages.as_ref()).is_some_and(|pages| other.over(pages))
        };
        surfaces().iter().any(beside)
    }

    /// `pending` was emptied.
    fn left_behind(&self) {
        self.ahead.store(false, Ordering::Relaxed);
        AHEAD.fetch_sub(1, Ordering::Relaxed);
    }

    /// Copy what it holds ahead back now, or once its last writer commits ([`after_commit`]).
    fn flush_once_committed(self: &Arc<Self>) {
        let pending = self.pending.lock().unwrap();
        let Some(left) = pending.as_ref() else {
            return;
        };
        if let Some((last, _)) = left.open.last() {
            self.flush_after.store(*last, Ordering::Relaxed);
            return;
        }
        drop(pending);
        self.flush(SyncBy::GpuReader);
    }

    /// Copy what committed command buffers left ahead back, in a command buffer of its own,
    /// committed before this returns: that command buffer, where one was made. Nothing is copied
    /// over the pages of a texture nothing else holds (the module docs); a copy that cannot be
    /// recorded stays for the next asker.
    pub(crate) fn flush(self: &Arc<Self>, by: SyncBy) -> Option<CommandBuffer> {
        // What is done goes on the CPU: a copy back is for what runs, which it is ordered after.
        let coherent = self.coherent().cloned();
        let through = match &coherent {
            Some(coherent) => Some(coherent.before_flush(by)?),
            None => None,
        };
        let left = (self.pending.lock().unwrap().as_ref())
            .map(|left| (left.settled, left.copies.clone(), left.holds.clone()));
        // What ran may have completed and been synced since `before_flush` marked the copy in
        // flight: the mark must go with it, or the surface's unmap answers busy for good and every
        // wait for a settled surface runs to its bound.
        let Some((area, copies, holds)) = left else {
            if let Some(coherent) = &coherent {
                count(Fallback::FlushNothingLeft);
                coherent.flush_failed();
            }
            return None;
        };
        // The image's: `Pending`'s and this one, where neither texture nor command holds it. A
        // trapping surface's pages stay the guest's until its unmap, whatever texture went.
        if coherent.is_none() && holds.first().is_some_and(|image| Arc::strong_count(image) <= 2) {
            *self.pending.lock().unwrap() = None;
            self.left_behind();
            DISCARDED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let Some(area) = area else {
            if let Some(coherent) = &coherent {
                coherent.flush_failed();
            }
            return None;
        };
        let _own = self.own();
        let copy: ShadowCopy = copy_back_of(copies, area);
        let texels = copy.texels_back();
        let flush = (|| {
            let queue = self.queue.get()?.downcast_ref::<CommandQueue>()?;
            let command_buffer = queue.command_buffer().ok()?;
            let mut encoder = command_buffer.blit_command_encoder().ok()?;
            encoder.surface_copy_back(&copy, holds);
            encoder.end_encoding().ok()?;
            if let (Some(coherent), Some((mark, through))) = (&coherent, through) {
                let done = coherent.clone();
                let handler = Box::new(move |_: &CommandBuffer| done.flushed(mark, through));
                command_buffer.add_completed_handler(handler).ok()?;
            }
            command_buffer.commit().ok()?;
            Some(command_buffer)
        })();
        let Some(flush) = flush else {
            eprintln!("surface_lazy: a copy back was not recorded");
            if let Some(coherent) = &coherent {
                coherent.flush_failed();
            }
            return None;
        };
        if let Some(coherent) = &coherent {
            coherent.flush_recorded(texels * 4);
            FLUSHES.fetch_add(1, Ordering::Relaxed);
            FLUSHED_TEXELS.fetch_add(texels, Ordering::Relaxed);
            return Some(flush);
        }
        self.settle(area);
        FLUSHES.fetch_add(1, Ordering::Relaxed);
        FLUSHED_TEXELS.fetch_add(texels, Ordering::Relaxed);
        FLUSHED_WHOLE.fetch_add(u64::from(area.is_none()), Ordering::Relaxed);
        Some(flush)
    }

    /// `area` is back in the bytes, and nothing else unless more came since it was read, which
    /// the next copy back repeats it with.
    fn settle(&self, area: Option<[u32; 4]>) {
        let mut pending = self.pending.lock().unwrap();
        let Some(left) = pending.as_mut() else {
            return;
        };
        if left.settled == Some(area) {
            left.settled = None;
        }
        left.since = Instant::now();
        if left.settled.is_none() && left.open.is_empty() {
            *pending = None;
            drop(pending);
            self.left_behind();
        }
    }

    /// Make it one of the surfaces every hook looks through, its truth `truth`.
    fn register(self: &Arc<Self>, truth: (ResourceKey, Option<ResourceKey>, UseRange)) {
        if self.truth.set(truth).is_ok() {
            let mut all = registry().write().unwrap();
            all.retain(|lazy| lazy.strong_count() > 0);
            all.push(Arc::downgrade(self));
            ACTIVE.store(all.len(), Ordering::Relaxed);
            ANY.store(true, Ordering::Relaxed);
        }
    }

    /// Leave the image's standing: `id`'s encoder ended with the image holding the truth, inside
    /// `held` where given, stale inside `stale`. Its own copies back are behind it.
    pub(super) fn stand(
        self: &Arc<Self>,
        (key, alias, range): (ResourceKey, Option<ResourceKey>, UseRange),
        id: u64,
        touched: u64,
        held: Option<[u32; 4]>,
        stale: Option<[u32; 4]>,
    ) {
        self.register((key, alias, range));
        note_open(id);
        *self.stood.lock().unwrap() = Some(Stood {
            id,
            touched,
            held,
            stale,
            written: self.written.load(Ordering::Relaxed),
            plain: self.plain.load(Ordering::Relaxed),
            epoch: EPOCH.load(Ordering::Relaxed),
        });
    }

    /// Whether an encoder of the command buffer of identity `id` left writes ahead in its image,
    /// not committed yet.
    pub(super) fn left_open_by(&self, id: u64) -> bool {
        (self.pending.lock().unwrap().as_ref())
            .is_some_and(|left| left.open.iter().any(|(open, _)| *open == id))
    }

    /// The encoder's end left the image not holding the truth.
    pub(super) fn fall(&self) {
        *self.stood.lock().unwrap() = None;
    }

    /// Where the image stands for an encoder that met `touched`, of a command buffer of identity
    /// `id`: `Some((held, stale, deferred, written))` where it can reuse the standing (the
    /// module docs). `written` belongs to this particular take, not to a shared last-take slot.
    ///
    /// LOCAL (Atlas): with `waited` (the command buffer waits for a shared event before this
    /// encoder, `shadow::LateCopies`), a trapping surface's standing its own earlier encoder left
    /// is taken too, as a carried one would be, and its copy in waits for the batch to go: a copy
    /// in of the pages now would replace what those encoders left ahead, which the pages lack, and
    /// the batch's copy in takes what the CPU wrote, keeping the rest
    /// (`shadow_coherent::Coherent::taking_late`).
    pub(super) fn take(
        &self,
        id: u64,
        touched: u64,
        waited: bool,
    ) -> Option<(Option<[u32; 4]>, Option<[u32; 4]>, bool, u64)> {
        // Tracked from here: nothing its copy in reads can change unseen.
        let coherent = self.coherent().filter(|coherent| coherent.tracks());
        if coherent.is_none() {
            self.seal_beside();
        }
        if let Some(coherent) = coherent.filter(|_| waited) {
            coherent.late_noted(id);
        }
        let own = waited && coherent.is_some() && self.stood_by(id);
        let ordered = coherent.is_some_and(|coherent| coherent.needs_ordered_take(id));
        let taken = self.take_standing(id, touched, coherent.is_some(), own, ordered);
        let deferred = taken.is_some() && ordered;
        match coherent {
            Some(_) if own || deferred => taken.map(|(held, stale, written)| (held, stale, deferred, written)),
            Some(coherent) => {
                let stale = coherent.taking(id, taken.is_none());
                taken.map(|(held, was, written)| (held, bounding_stale(was, stale), false, written))
            }
            None => taken.map(|(held, stale, written)| (held, stale, false, written)),
        }
    }

    /// The surface beside it that traps gets its pages held: writes it took with no trap are news.
    fn seal_beside(&self) {
        let Some(pages) = &self.pages else {
            return;
        };
        if !crate::shadow_coherent::surfaces_tracked() {
            return;
        }
        for other in surfaces() {
            if other.over(pages) && other.coherent().is_some_and(|coherent| coherent.seal()) {
                guest_wrote(&other);
            }
        }
    }

    /// LOCAL (Atlas): a write `used` of its bytes through another import by the command buffer
    /// `id` made the [`Lazy::written`] count `count` ([`Beside`]): kept where it traps.
    fn note_beside(&self, count: u64, id: u64, used: &Use<ResourceKey>) -> bool {
        let Some(coherent) = self.coherent() else {
            return false;
        };
        let area = match (self.truth.get(), &used.range) {
            (Some((_, _, UseRange::Bytes(truth))), UseRange::Bytes(bytes)) => {
                let from = bytes.start.max(truth.start) - truth.start;
                let to = bytes.end.min(truth.end).saturating_sub(truth.start);
                coherent.area_of_bytes(from, to)
            }
            _ => None,
        };
        let own = OWN_BACK.with(Cell::get) == std::ptr::from_ref(self);
        let mut beside = self.beside.lock().unwrap();
        if let Some(last) = beside.writes.back_mut() {
            if last.id == id && last.part == usize::MAX {
                last.count = count;
                last.own &= own;
                last.area = match (last.area, area) {
                    (Some(_), Some(_)) => bounding(last.area, area),
                    _ => None,
                };
                return true;
            }
        }
        if beside.writes.len() == BESIDE_KEPT {
            if let Some(gone) = beside.writes.pop_front() {
                beside.lost = beside.lost.max(gone.count);
            }
        }
        beside.writes.push_back(BesideWrite { count, id, part: usize::MAX, area, copied: false, own });
        true
    }

    /// LOCAL (Atlas): what the command buffer `id`, its uses `uses`, wrote of its bytes through
    /// other imports, as [`Beside`] kept it.
    fn writes_of(&self, id: u64, uses: &[&Use<ResourceKey>]) -> crate::shadow_coherent::Writes {
        use crate::shadow_coherent::Writes;
        if !uses.iter().any(|used| !used.write.is_empty() && self.meets(used)) {
            return Writes::None;
        }
        let beside = self.beside.lock().unwrap();
        match (beside.writes.iter()).filter(|write| write.id == id).map(|write| write.count).min() {
            // A joined entry's count is its last write's: the one before it is past its first.
            Some(count) => {
                let before = (beside.writes.iter())
                    .take_while(|write| write.count < count)
                    .map(|write| write.count)
                    .last();
                Writes::Since(before.unwrap_or(beside.lost))
            }
            None => Writes::Unknown,
        }
    }

    /// LOCAL (Atlas): the write that made `count` lies in its command buffer's parts before `end`.
    fn beside_recorded(&self, count: u64, id: u64, end: usize) {
        let mut beside = self.beside.lock().unwrap();
        // Joined writes share one entry, whose count is the last's: the first at or past `count`
        // (another's where that one was let go of).
        if let Some(write) = beside.writes.iter_mut().find(|write| write.count >= count) {
            if write.id == id && write.part == usize::MAX {
                write.part = end;
            }
        }
    }

    /// LOCAL (Atlas): the rectangles written through other imports after the count `written` by
    /// command buffers other than `id` in parts the scheduler planned ([`late_copy_in`]): the
    /// tracker orders the copy after those, as Metal orders them before the batch. The others are
    /// ordered after the batch by Metal too, and left, counted by why ([`ordered`]); one let go of
    /// before it was looked at is not known ([`Fallback::LateBesideUnplanned`]).
    fn beside_since(&self, written: u64, id: u64, coherent: &Coherent) -> Vec<[u32; 4]> {
        if self.written.load(Ordering::Relaxed) == written {
            return Vec::new();
        }
        let mut beside = self.beside.lock().unwrap();
        let mut unknown = beside.lost > written;
        let (mut held, mut uncommitted) = (false, false);
        let mut areas: Vec<[u32; 4]> = Vec::new();
        for write in beside.writes.iter_mut() {
            if write.count <= written || write.id == id || write.copied {
                continue;
            }
            // LOCAL (Atlas): the image's own copy back: copying it in would put those texels, or
            // older pages, over what the image holds (live `surface_coherent_own_back`).
            if write.own {
                write.copied = true;
                OWN_BACKS_SKIPPED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            match ordered(write.id, write.part) {
                Order::Before => {}
                Order::Held => {
                    held = true;
                    continue;
                }
                Order::Uncommitted => {
                    uncommitted = true;
                    continue;
                }
                Order::Unknown => {
                    unknown = true;
                    continue;
                }
            }
            let area = write.area.unwrap_or_else(|| coherent.whole());
            write.copied = true;
            if !areas.contains(&area) {
                areas.push(area);
            }
        }
        // One count of each per copy in.
        for (left, why) in [
            (held, Fallback::LateBesideHeld),
            (uncommitted, Fallback::LateBesideUncommitted),
            (unknown, Fallback::LateBesideUnplanned),
        ] {
            if left {
                count(why);
            }
        }
        areas
    }

    /// LOCAL (Atlas): every write of its bytes since `stood` was taken is kept in [`Beside`], for
    /// a held batch's late copy in to take: none is a plain one, and none fell out of the list.
    fn beside_covers(&self, stood: &Stood) -> bool {
        stood.plain == self.plain.load(Ordering::Relaxed)
            && self.beside.lock().unwrap().lost <= stood.written
    }

    /// Whether its standing is one an encoder of the command buffer `id` left.
    fn stood_by(&self, id: u64) -> bool {
        (*self.stood.lock().unwrap()).is_some_and(|stood| stood.id == id)
    }

    fn take_standing(
        &self,
        id: u64,
        touched: u64,
        tracked: bool,
        own: bool,
        ordered: bool,
    ) -> Option<(Option<[u32; 4]>, Option<[u32; 4]>, u64)> {
        report();
        if self.yielded.swap(false, Ordering::Relaxed) {
            *self.stood.lock().unwrap() = None;
        }
        let Some(stood) = *self.stood.lock().unwrap() else {
            REFUSED_BY[Refused::NoStanding as usize].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let refused = if stood.touched != touched {
            Some(Refused::Touched)
        } else if stood.written != self.written.load(Ordering::Relaxed)
            && !(ordered && self.beside_covers(&stood))
        {
            Some(Refused::Written)
        } else if stood.epoch != EPOCH.load(Ordering::Relaxed) {
            Some(Refused::Epoch)
        } else if stood.id == id && !own {
            Some(Refused::OwnBuffer)
        } else if own {
            None
        } else if !was_committed(stood.id) {
            Some(Refused::Uncommitted)
        } else {
            None
        };
        if let Some(refused) = refused {
            REFUSED.fetch_add(1, Ordering::Relaxed);
            REFUSED_BY[refused as usize].fetch_add(1, Ordering::Relaxed);
            self.refused.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let every = crate::live::get("surface_lazy_resync_ms")
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_RESYNC_MS);
        // Writes left ahead would be lost to a copy in, and a copy back goes over the bytes anyway.
        // Where the pages trap, a write is news, and no clock need look.
        if every > 0 && !tracked && !self.ahead.load(Ordering::Relaxed) {
            let mut resynced = self.resynced.lock().unwrap();
            if resynced.elapsed().as_millis() as u64 >= every {
                *resynced = Instant::now();
                let resyncs = RESYNCS.fetch_add(1, Ordering::Relaxed) + 1;
                if resyncs % 40 == 1 {
                    let (taken, refused, resyncs) = counts();
                    eprintln!("surface_lazy: taken {taken} refused {refused} resyncs {resyncs}");
                }
                return None;
            }
        }
        TAKEN.fetch_add(1, Ordering::Relaxed);
        self.taken.fetch_add(1, Ordering::Relaxed);
        Some((stood.held, stood.stale, stood.written))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A surface the command buffer `id`'s encoder left standing, as [`Lazy::stand`] leaves it.
    fn left_standing_by(id: u64) -> Arc<Lazy> {
        let lazy = Lazy::new(Arc::new(()), None, [64, 64]);
        registry().write().unwrap().push(Arc::downgrade(&lazy));
        note_open(id);
        *lazy.stood.lock().unwrap() =
            Some(Stood { id, touched: 0, held: None, stale: None, written: 0, plain: 0, epoch: 0 });
        lazy
    }

    /// With `surface_lazy_open_ids`, a command buffer dropped without a commit takes its standings
    /// with it: they stand for writes that never ran, and must not read as committed.
    #[test]
    fn a_command_buffer_dropped_uncommitted_takes_its_standing_with_it() {
        crate::live::set(OPEN_IDS, Some("1"));
        // Identities no command buffer of the test process takes (`ShadowCarry::id` counts up).
        let (kept, gone) = (u64::MAX - 21, u64::MAX - 22);
        let committed_one = left_standing_by(kept);
        let dropped_one = left_standing_by(gone);
        assert!(!committed_one.standing_committed());
        assert!(!dropped_one.standing_committed());
        committed(kept);
        dropped(kept);
        dropped(gone);
        assert!(committed_one.standing_committed());
        assert!(dropped_one.stood.lock().unwrap().is_none());
        assert!(!dropped_one.standing_committed());
    }
}
