//! LOCAL (Atlas): a lazy surface (`shadow_lazy.rs`) whose pages trap, under the live switch
//! `surface_coherent` (default off) and with a [`Pages`] installed: QEMU's census view
//! (`accel/kvm/census.c` in Reims' QEMU), or a lane's. Installed by nothing and switched off,
//! nothing here runs.
//!
//! A surface's writes stay in its optimal image, where nothing copies them, until something
//! touches their pages: the display samples the image itself, so no present copies either. Each
//! page of a tracked surface is:
//!
//! - **held**: write-protected, the page and the image agree; reads pass, a write traps.
//! - **armed**: poisoned, the image is ahead; any access of the guest, in any mode, traps first.
//! - **open**: the guest's CPU wrote it, and the image is stale there ([`State::guest`]).
//! - **frozen**: an open page poisoned, while a sync merges into it.
//!
//! **A write's record** goes open (recording), running (committed), done (completed).
//! [`completing`] runs before the command buffer's completed handlers, so a page is armed before
//! the guest can learn the work ended. A read before that may read the older bytes, as Metal lets
//! it: nothing promises a command's writes to the CPU before its completion.
//!
//! **A sync** ([`Coherent::sync_done`]) copies every done rectangle at once on the host
//! (`VK_EXT_host_image_copy`), so the first trap in a surface brings all of it, then holds the
//! pages. It queues no GPU work and waits for none, and its lock is never held across a GPU wait.
//! A running record stays out of it: its pages stay as they are until it completes and arms them.
//! So a sync moves only completed work, and may tear with a write still in flight over the same
//! texels (the image's bytes are then partly new): that is a read racing a running command, which
//! Metal leaves undefined too, and the running record, still pending, syncs those texels again
//! once it completes. Completed work is never lost: a batch's writes are visible to the host at
//! its completion (`tracker.rs`), and the record is dropped only after its copy.
//!
//! **A CPU write** never loses to a sync. The write stops before it lands, and opens the whole
//! surface: a CPU writer covers it page by page, and each page would cost a probe of every surface.
//! So each page's snapshot is what the guest overwrote: a later sync over the open pages keeps
//! every texel that differs from it ([`Coherent::merge`]). A GPU copy back over an open page cannot merge, so
//! [`Coherent::before_flush`] waits for the records, a bounded time, and syncs on the CPU; past
//! the bound it counts `overwrite_risk`. Writing also demotes the surface to the shadow's own keep
//! and merge.
//!
//! **One image over a surface traps.** A second texture over its pages stays lazy, and its copies
//! back keep the pages; a trap reaches the first alone, which tells the rest
//! ([`shadow_lazy::guest_wrote`](super::shadow_lazy::guest_wrote)), and before such a texture reads,
//! pages open to the guest are held ([`Coherent::seal`]).
//!
//! **The next command's copy in** takes the open pages' rectangle alone, and holds them first, so
//! a later write opens them again ([`Coherent::taking`]).
//!
//! **Adaptive**: each surface keeps a [`Ledger`] of what trapping spent (arms, syncs, holds, traps
//! and the GPU copies it still needed) against what the copies back it left undone would have. A
//! surface that spends more over [`MIN_SYNCS`] syncs goes back to a copy back per encoder for
//! `surface_coherent_hold_s` seconds, doubling to [`HOLD_MAX_S`] while it keeps coming back.
//! Nothing here asks who read it: a window a compositor samples each frame costs a sync with no
//! trap at all ([`SyncBy::GpuReader`]), and pays the same as a CPU reader that traps.
//!
//! **Unmap** ([`unmapping`]) syncs, while the pages are still the guest's, and lets go of what
//! pending writes hold; a surface with work running answers busy, as any surface with a command
//! running over it does. Nothing is pooled across surfaces: each image is its texture's.
//!
//! The report ([`report`]) gives per surface what detection, sync and fetch cost per present,
//! beside what the copies they replace would have.

use super::shadow::bounding;
use super::shadow_lazy::Lazy;
use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

/// A surface with no GPU: every step a texture's command buffers make, for a boot test on a guest
/// that can run no Metal (`rvg_coherent_rehearse`). `read` stands in for the image.
pub struct Rehearsal(Arc<Coherent>);

impl Rehearsal {
    pub fn new(layout: Layout, read: Reader) -> Rehearsal {
        Rehearsal(Coherent::new(layout, read, Weak::new()))
    }

    /// Whether the surface traps.
    pub fn track(&self) -> bool {
        self.0.tracks()
    }

    /// One command buffer `id` over `area`, its running as long as `running`, and with `take` the
    /// next use of the image: whether the surface still lives.
    pub fn frame(&self, id: u64, area: [u32; 4], running: Duration, take: bool) -> bool {
        if self.0.defers(id, Some(area)) {
            self.0.committed(id);
            std::thread::sleep(running);
            self.0.completing(id);
        }
        if let Some(stale) = take.then(|| self.0.taking(0, false)).flatten() {
            self.0.copied_in(texels(stale));
        }
        self.0.presented();
        self.0.is_live()
    }
}

/// The live switch.
const SWITCH: &str = "surface_coherent";
/// The display samples a surface's image instead of its pages.
const DISPLAY: &str = "surface_coherent_display";
pub(crate) const PAGE: u64 = 4096;
const HOLD_MAX_S: u64 = 30;
/// Armed rectangles kept separately before the arm cache is cleared.
const RECORDS: usize = 8;
const PROBE_GIVEN_UP: Duration = Duration::from_millis(1);
const DEFAULT_WAIT_MS: u64 = 50;
/// The rectangles a late copy in takes of the texels the guest changed, at most
/// ([`Coherent::taking_late`]).
const LATE_RECTS: usize = 64;
/// The closed surfaces' lines kept between reports.
const ENDED_KEPT: usize = 256;
/// A GPU copy of a surface, per MiB: 2.97 ms for 5.76 Mtexels of 4 bytes (`STUDY-virt.md`).
const DEFAULT_COPY_NS_PER_MIB: u64 = 135_000;
/// Syncs a [`Ledger`] needs to judge: a surface's first frame pays for tracking it.
const MIN_SYNCS: u32 = 2;
/// A ledger halves this often, so a surface's record follows what it does now.
const LEDGER_SPAN: Duration = Duration::from_secs(1);

/// What marks a surface's pages. Addresses are the surface's own mapping's, whole pages, ascending,
/// one surface to a call; each call comes under the surface's lock, which [`fault`] takes.
pub trait Pages: Send + Sync {
    /// The pages of `[start, start + len)` held from now on, as one range of their own: whether
    /// they can be. Pages of the same mapping outside it stay unmarked (a plane beside, the
    /// allocation's tail past the rows), and a range over one tracked already is refused.
    fn track(&self, start: u64, len: u64) -> bool;
    /// Every marker off the range [`track`](Self::track) gave that holds `start`; nothing else.
    fn untrack(&self, start: u64);
    /// Held pages armed: the next access traps. Others stay. The pages a CPU read as their
    /// markers moved come back, still held: no trap comes for them, so the caller syncs them now.
    /// They hold no write: a held page is read-only, and a write to it traps first (QEMU's census
    /// since 76860f1918, "held pages are read-only").
    fn arm(&self, pages: &[u64]) -> Vec<u64>;
    /// Armed pages, and open ones with `open_too`, held; the pages a CPU may have reached as the
    /// markers moved come back.
    fn hold(&self, pages: &[u64], open_too: bool) -> Vec<u64>;
    /// A write in flight, whose page the host has not been told, made to name it: held pages armed
    /// and armed pages writable, so its rerun traps with its address. What [`arm`](Self::arm)
    /// leaves cannot do that: a write to a read-only page fails before it reaches the marker.
    /// Returns what `arm` returns.
    fn probe(&self, pages: &[u64]) -> Vec<u64>;
    /// Held pages opened to the guest's writes.
    fn open(&self, pages: &[u64]);
    /// Open pages poisoned, while a sync merges into them.
    fn freeze(&self, pages: &[u64]);
    /// Frozen pages open again.
    fn thaw(&self, pages: &[u64]);
}

static PAGES: RwLock<Option<Arc<dyn Pages>>> = RwLock::new(None);

/// A silent fallback or a host access the surfaces' traps answer, counted process-wide
/// ([`fallback_counts`]): a run counts each, where nothing else says it happened.
#[derive(Clone, Copy)]
pub(crate) enum Fallback {
    /// A surface's first use found another live surface over its pages: it never traps, and its
    /// texture copies back per encoder ([`Coherent::tracks`]).
    ClosedByOverlap,
    /// The marks refused the surface, or the switch was off at its first use.
    ClosedByMarks,
    /// A surface whose texture went was synced and untracked for a new one over its pages.
    RetiredDead,
    /// A fault named no surface's range: the marks there went ([`fault`]).
    OrphanFault,
    /// [`Coherent::defers`] said no: the surface no longer traps.
    DeferClosed,
    /// Said no: demoted, copying back per encoder for now.
    DeferEager,
    /// Said no: a CPU write came within the hold, and it keeps and merges.
    DeferWrote,
    /// `shadow_lazy`'s `defer` said no: no traps, and not presented under `surface_lazy_present`.
    LazyDeferNotPresent,
    /// Said no: another texture's image lies over the pages (`shadow_lazy`'s `SHARED`).
    LazyDeferBeside,
    /// Said no: what its copies back hold went.
    LazyDeferKeepsGone,
    /// Said no: no queue for its copies back.
    LazyDeferNoQueue,
    /// A surface was demoted.
    Demotion,
    /// A host reader outside any command buffer (Reims' video and scaler) read surface bytes.
    HostRead,
    /// Of those, the reads a trapping surface lay under, which it synced first.
    HostReadSynced,
    /// A host writer outside any command buffer wrote surface bytes.
    HostWrite,
    /// Of those, the writes a trapping surface lay under, which it took as a CPU write.
    HostWriteOpened,
    /// A copy back (`shadow_lazy`'s `flush`) found nothing left to copy after its surface had
    /// marked a copy in flight: it is unmarked now, where it once stayed marked for good.
    FlushNothingLeft,
    /// A command buffer met a surface's bytes through an untracked use alone (`met_by`).
    MetUntracked,
    /// An event signal kept while a surface held writes its pages did not show yet: seen at its
    /// completion turn alone (`event_timeline.rs`).
    SignalBehindArm,
    /// A held batch went with a copy in of what the CPU wrote after its encoders took the image's
    /// standing ([`Coherent::taking_late`]).
    LateCopyIn,
    /// Of those, the copies in made while another command buffer's write over the rectangle still
    /// ran, whose texels the copy may lose: the submission waits for nothing.
    LateCopyInBusy,
    /// A GPU copy back (`shadow_lazy`'s `flush`) left a running record out of what it moved: its
    /// command buffer had batches the scheduler had not planned yet (held for an event), which
    /// the copy is not ordered after, so the record lands at its completion as ever
    /// ([`Coherent::before_flush`]).
    FlushHeldBack,
    /// A held batch's copy in took a rectangle another command buffer wrote through another
    /// import after the batch's encoder took the image's standing, ordered before the batch by
    /// the tracker (`shadow_lazy::late_copy_in`).
    LateBeside,
    /// Such a write not known as the batch went (let go of, [`BESIDE_KEPT`] later, or its command
    /// buffer past what is remembered): the copy leaves it, which may be stale.
    ///
    /// [`BESIDE_KEPT`]: super::shadow_lazy
    LateBesideUnplanned,
    /// Such a write in a part of its committed command buffer the scheduler had not planned as
    /// the batch went (held for an event): Metal orders it after the batch, and the copy leaves it.
    LateBesideHeld,
    /// Such a write of a command buffer not committed as the batch went: nothing orders it before
    /// the batch, and the copy leaves it.
    LateBesideUncommitted,
    /// A batch planned after its command buffer's commit (it waited for an event) meets the
    /// surface's bytes: what completed since the commit's copy back synced first, on the CPU
    /// ([`Coherent::before_late_batch`]).
    PlanSync,
    /// Such a batch: a copy back of what runs, planned, recorded at the batch's start.
    PlanCopyBack,
    /// Such a batch: a record held for an event kept for its completion (its next batch copies in
    /// what the batch wrote, [`PlanOwedCopyIn`](Self::PlanOwedCopyIn)), or open snapshots met by a
    /// batch writing nothing of the bytes: exact.
    PlanLeft,
    /// Such a batch writing the bytes through other imports in a way the surface did not keep, with
    /// a record held, or with open snapshots (no copy back may meet those without a wait): a
    /// record's landing may cover the write. The gate is 0.
    PlanLeftPlanned,
    /// A held record's next batch copied in other imports' writes since a late batch that kept it.
    PlanOwedCopyIn,
}

const FALLBACKS: usize = Fallback::PlanOwedCopyIn as usize + 1;

/// LOCAL (Atlas): entries of [`State::owed_in`] over every surface, one atomic read for a batch.
static OWED_IN: AtomicU64 = AtomicU64::new(0);

/// LOCAL (Atlas): whether any command buffer owes a copy in at its next batch.
pub(crate) fn owes_copies_in() -> bool {
    OWED_IN.load(Ordering::Relaxed) > 0
}
static FALLBACK: [AtomicU64; FALLBACKS] = [const { AtomicU64::new(0) }; FALLBACKS];
/// The late copies in's compares of snapshot pages, every surface's ([`Coherent::taking_late`]):
/// how many, and their ns in all and at most. Under the scheduler's lock, so the VM's smoke check
/// reads them ([`report`]'s first line).
static LATE_COMPARES: AtomicU64 = AtomicU64::new(0);
static LATE_COMPARE_NS: AtomicU64 = AtomicU64::new(0);
static LATE_COMPARE_NS_MAX: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// LOCAL (Atlas): whether the shadow use being planned on this thread writes its texture
    /// ([`as_writer`]), read by [`Coherent::tracks`] under `surface_coherent_writer_wins`.
    static WRITER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// LOCAL (Atlas): run `f` (a shadow entry's planning, which may track a surface) as a use that
/// writes the texture or not.
pub(crate) fn as_writer<R>(writes: bool, f: impl FnOnce() -> R) -> R {
    let before = WRITER.with(|w| w.replace(writes));
    let out = f();
    WRITER.with(|w| w.set(before));
    out
}

/// LOCAL (Atlas): owners that yielded their pages to a writer (`surface_coherent_writer_wins`).
pub(crate) static YIELDED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn count(what: Fallback) {
    FALLBACK[what as usize].fetch_add(1, Ordering::Relaxed);
}

/// `signals` kept event signals of a batch go behind the arm ([`unarmed`]).
pub(crate) fn count_signals_behind_arm(signals: usize) {
    FALLBACK[Fallback::SignalBehindArm as usize].fetch_add(signals as u64, Ordering::Relaxed);
}

/// The process's counts of what [`Fallback`] names, in `WorkCounts::coherent`: every device's
/// counts show the same, as surfaces trap across devices. Not part of the API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoherentFallbackCounts {
    /// Surfaces that never trapped: another live one lay over their pages.
    pub closed_by_overlap: u64,
    /// Surfaces that never trapped: the marks refused them, or the switch was off.
    pub closed_by_marks: u64,
    /// Surfaces whose texture went, synced and untracked for a new texture over their pages.
    pub retired_dead: u64,
    /// Faults that named no surface's range.
    pub orphan_faults: u64,
    /// Encoders' ends that copied back: their surface no longer traps.
    pub defer_refused_closed: u64,
    /// Encoders' ends that copied back: their surface was demoted.
    pub defer_refused_eager: u64,
    /// Encoders' ends that copied back: a CPU write came within the hold.
    pub defer_refused_wrote: u64,
    /// Lazy encoders' ends that copied back: no traps, not presented.
    pub lazy_defer_refused_not_present: u64,
    /// Lazy encoders' ends that copied back: another image over the pages.
    pub lazy_defer_refused_beside: u64,
    /// Lazy encoders' ends that copied back: what its copies hold went.
    pub lazy_defer_refused_keeps_gone: u64,
    /// Lazy encoders' ends that copied back: no queue.
    pub lazy_defer_refused_no_queue: u64,
    /// Demotions, every surface's.
    pub demotions: u64,
    /// Host reads of surface bytes outside any command buffer.
    pub host_reads: u64,
    /// Of those, over a trapping surface, which synced first.
    pub host_reads_synced: u64,
    /// Host writes of surface bytes outside any command buffer.
    pub host_writes: u64,
    /// Of those, over a trapping surface, taken as a CPU write.
    pub host_writes_opened: u64,
    /// Copies back that found nothing left after marking a copy in flight.
    pub flush_nothing_left: u64,
    /// Command buffers that met a surface through an untracked use alone.
    pub met_untracked: u64,
    /// Event signals seen at their completion turn alone, as a surface held writes its pages did
    /// not show yet when they were submitted (`event_timeline.rs`).
    pub signals_behind_arm: u64,
    /// Held batches that went with a copy in of what the CPU wrote after their encoders took the
    /// image's standing: a write before the signal a batch waited for.
    pub late_copies_in: u64,
    /// Of those, the ones made while another command buffer's write over the rectangle ran.
    pub late_copies_in_busy: u64,
    /// GPU copies back that left a running record out: its command buffer had batches unplanned.
    pub flushes_held_back: u64,
    /// Held batches' copies in of a rectangle another command buffer wrote through another
    /// import after the standing was taken.
    pub late_beside: u64,
    /// Copies in that left such a write not known (let go of, or past what is remembered).
    pub late_beside_unplanned: u64,
    /// Copies in that left such a write in a part its committed command buffer had not planned:
    /// ordered after the batch.
    pub late_beside_held: u64,
    /// Copies in that left such a write of a command buffer not committed: ordered after it.
    pub late_beside_uncommitted: u64,
    /// Batches planned after their commit that met a surface with records done: synced first.
    pub plan_syncs: u64,
    /// Such batches that carried a copy back of what ran, planned.
    pub plan_copies_back: u64,
    /// Such batches that kept a held record (owed a copy in), or met open snapshots writing nothing.
    pub plan_left: u64,
    /// Such batches whose writes may be covered by a record's landing (gate 0).
    pub plan_left_planned: u64,
    /// Held records' next batches that copied in what a late batch wrote.
    pub plan_owed_copies_in: u64,
}

/// The counts of [`CoherentFallbackCounts`] so far.
pub fn fallback_counts() -> CoherentFallbackCounts {
    let read = |what: Fallback| FALLBACK[what as usize].load(Ordering::Relaxed);
    CoherentFallbackCounts {
        closed_by_overlap: read(Fallback::ClosedByOverlap),
        closed_by_marks: read(Fallback::ClosedByMarks),
        retired_dead: read(Fallback::RetiredDead),
        orphan_faults: read(Fallback::OrphanFault),
        defer_refused_closed: read(Fallback::DeferClosed),
        defer_refused_eager: read(Fallback::DeferEager),
        defer_refused_wrote: read(Fallback::DeferWrote),
        lazy_defer_refused_not_present: read(Fallback::LazyDeferNotPresent),
        lazy_defer_refused_beside: read(Fallback::LazyDeferBeside),
        lazy_defer_refused_keeps_gone: read(Fallback::LazyDeferKeepsGone),
        lazy_defer_refused_no_queue: read(Fallback::LazyDeferNoQueue),
        demotions: read(Fallback::Demotion),
        host_reads: read(Fallback::HostRead),
        host_reads_synced: read(Fallback::HostReadSynced),
        host_writes: read(Fallback::HostWrite),
        host_writes_opened: read(Fallback::HostWriteOpened),
        flush_nothing_left: read(Fallback::FlushNothingLeft),
        met_untracked: read(Fallback::MetUntracked),
        signals_behind_arm: read(Fallback::SignalBehindArm),
        late_copies_in: read(Fallback::LateCopyIn),
        late_copies_in_busy: read(Fallback::LateCopyInBusy),
        flushes_held_back: read(Fallback::FlushHeldBack),
        late_beside: read(Fallback::LateBeside),
        late_beside_unplanned: read(Fallback::LateBesideUnplanned),
        late_beside_held: read(Fallback::LateBesideHeld),
        late_beside_uncommitted: read(Fallback::LateBesideUncommitted),
        plan_syncs: read(Fallback::PlanSync),
        plan_copies_back: read(Fallback::PlanCopyBack),
        plan_left: read(Fallback::PlanLeft),
        plan_left_planned: read(Fallback::PlanLeftPlanned),
        plan_owed_copies_in: read(Fallback::PlanOwedCopyIn),
    }
}

/// The last words of the surfaces that went since the last report.
fn ended() -> &'static Mutex<Vec<String>> {
    static ENDED: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    ENDED.get_or_init(Mutex::default)
}

/// Every tracked surface, by which a fault finds its own.
fn all() -> &'static RwLock<Vec<Arc<Coherent>>> {
    static ALL: OnceLock<RwLock<Vec<Arc<Coherent>>>> = OnceLock::new();
    ALL.get_or_init(RwLock::default)
}

/// Install what marks the pages (one call at start, a lane's `None` after).
pub fn set_pages(pages: Option<Arc<dyn Pages>>) {
    *PAGES.write().unwrap() = pages;
}

fn pages() -> Option<Arc<dyn Pages>> {
    PAGES.read().unwrap().clone()
}

/// Whether a surface made now traps.
pub(crate) fn enabled() -> bool {
    crate::live::on(SWITCH, false) && PAGES.read().unwrap().is_some()
}

fn knob(name: &str, default: u64) -> u64 {
    crate::live::get(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Copies an image's rectangle `[x0, y0, x1, y1)` to bytes laid out in rows of the given texels,
/// on the host: whether it did.
pub type Reader = Box<dyn Fn([u32; 4], *mut u8, u32) -> bool + Send + Sync>;

/// A surface's texels in host pages.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// The host address of the first texel's byte.
    pub base: u64,
    pub row: u64,
    pub texel: u64,
    pub width: u32,
    pub height: u32,
}

impl Layout {
    fn whole(&self) -> [u32; 4] {
        [0, 0, self.width, self.height]
    }

    fn first_page(&self) -> u64 {
        self.base & !(PAGE - 1)
    }

    fn end(&self) -> u64 {
        (self.base + self.row * u64::from(self.height)).next_multiple_of(PAGE)
    }

    /// The pages `area`'s texels lie in, ascending.
    fn pages_of(&self, area: [u32; 4]) -> Vec<u64> {
        let [x0, y0, x1, y1] = area;
        let mut found = Vec::new();
        if x0 >= x1 || y0 >= y1 {
            return found;
        }
        let (x0, x1) = (u64::from(x0) * self.texel, u64::from(x1) * self.texel);
        let mut last = None;
        for y in u64::from(y0)..u64::from(y1) {
            let row = self.base + y * self.row;
            let (first, end) = ((row + x0) & !(PAGE - 1), row + x1);
            let mut page = first;
            while page < end {
                if last.is_none_or(|last| page > last) {
                    found.push(page);
                    last = Some(page);
                }
                page += PAGE;
            }
        }
        found
    }

    /// The rectangle of every texel of the row-spans `page` holds any byte of.
    fn area_of(&self, page: u64) -> Option<[u32; 4]> {
        let start = page.max(self.base) - self.base;
        let end = (page + PAGE).checked_sub(self.base)?.min(self.row * u64::from(self.height));
        (start < end).then(|| {
            let (y0, y1) = (start / self.row, (end - 1) / self.row + 1);
            let (x0, x1) = match y1 - y0 {
                1 => (
                    (start % self.row / self.texel).min(u64::from(self.width)),
                    ((end - 1) % self.row / self.texel + 1).min(u64::from(self.width)),
                ),
                _ => (0, u64::from(self.width)),
            };
            [x0 as u32, y0 as u32, x1 as u32, y1 as u32]
        })
    }

    fn at(&self, x: u32, y: u32) -> u64 {
        self.base + u64::from(y) * self.row + u64::from(x) * self.texel
    }
}

/// The rectangle bounding both, where either may be none (`bounding` wants both).
fn joined(a: Option<[u32; 4]>, b: Option<[u32; 4]>) -> Option<[u32; 4]> {
    match (a, b) {
        (Some(_), Some(_)) => bounding(a, b),
        (a, None) => a,
        (None, b) => b,
    }
}

fn meet(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

fn holds(outer: [u32; 4], inner: [u32; 4]) -> bool {
    outer[0] <= inner[0] && outer[1] <= inner[1] && inner[2] <= outer[2] && inner[3] <= outer[3]
}

fn texels(area: [u32; 4]) -> u64 {
    u64::from(area[2] - area[0]) * u64::from(area[3] - area[1])
}

/// One write left in the image.
#[derive(Clone, Copy, Debug)]
struct Record {
    /// The command buffer's identity (`shadow::ShadowCarry::id`).
    id: u64,
    /// Experimental: stable identity of this encoder's write group, unique within the surface.
    /// Tickets must use this identity rather than the legacy commit-order sequence.
    #[allow(dead_code)]
    write_id: u64,
    /// Its place among records committed: what a GPU copy back moved it by.
    seq: u64,
    /// Encoder parts through which this write was recorded; MAX until the encoder ends.
    part_end: usize,
    area: [u32; 4],
}

/// What made a sync run.
#[derive(Clone, Copy)]
pub(crate) enum SyncBy {
    /// The guest's CPU reached an armed page.
    Trap,
    /// A command buffer uses the bytes through another import (`shadow_lazy::met_by`).
    GpuReader,
    /// A CPU read through a texture over the pages (`shadow_lazy::cpu_reads`).
    CpuRead,
    /// A copy in reads the pages ([`Coherent::taking`]).
    CopyIn,
    /// An arm a vCPU beat.
    Refused,
    /// Demoted: its writes go now and at each completion.
    Demotion,
    /// The surface leaves.
    Unmap,
    /// A host outside any command buffer reads the pages ([`host_reads`]).
    HostRead,
}

const SYNC_BY: [&str; 8] =
    ["trap", "gpu_read", "cpu_read", "copy_in", "refused", "demotion", "unmap", "host_read"];

/// What trapping spent lately against what the copies it replaced would have, in ns.
#[derive(Default)]
struct Ledger {
    spent: u64,
    saved: u64,
    syncs: u32,
    since: Option<Instant>,
}

/// One surface's counts.
#[derive(Default)]
struct Counts {
    presents: AtomicU64,
    defers: AtomicU64,
    /// Bytes the encoders left ahead: what a copy back per encoder would have moved.
    deferred_bytes: AtomicU64,
    traps: AtomicU64,
    writes: AtomicU64,
    unique_pages: AtomicU64,
    regions: AtomicU64,
    bytes_detiled: AtomicU64,
    /// Whole syncs: `copy_ns`, `hold_ns` and what lies between.
    sync_ns: AtomicU64,
    sync_by: [AtomicU64; SYNC_BY.len()],
    /// The bytes' copy alone.
    copy_ns: AtomicU64,
    track_ns: AtomicU64,
    /// The [`Ledger`]'s two sides, never halved.
    spent_ns: AtomicU64,
    saved_ns: AtomicU64,
    trap_ns: AtomicU64,
    trap_ns_max: AtomicU64,
    timed: AtomicU64,
    arm_ns: AtomicU64,
    arms: AtomicU64,
    hold_ns: AtomicU64,
    demotions: AtomicU64,
    eager: AtomicU64,
    merges: AtomicU64,
    came: AtomicU64,
    refused_reads: AtomicU64,
    flushes: AtomicU64,
    flushed_bytes: AtomicU64,
    copy_ins: AtomicU64,
    copy_in_bytes: AtomicU64,
    probes: AtomicU64,
    overwrite_risk: AtomicU64,
    sync_errors: AtomicU64,
    /// Held batches' copies in of what the CPU wrote ([`Coherent::taking_late`]), and of those
    /// the ones counted busy.
    late_copies: AtomicU64,
    late_busy: AtomicU64,
    /// Of the late copies in, the ones that compared the open pages with their snapshots under
    /// the scheduler's lock, and what the compares took, in all and at most.
    late_compares: AtomicU64,
    late_compare_ns: AtomicU64,
    late_compare_ns_max: AtomicU64,
    /// Rectangles held batches copied in that other imports wrote ([`Coherent::taking_beside`]).
    late_beside: AtomicU64,
    /// LOCAL (Atlas) diagnostic: `overwrite_risk` by site: 0 a trap's write over an unsettled copy
    /// (`wrote`), 1 a taking over an unsettled copy or a held record (`taking`), 2 `taking_late`
    /// with a copy back in flight or owed, 3 `taking_late` behind a record without a cut compare,
    /// 4 `taking_late` whole after the compare, 5 `taking_beside`, 6 a sync over an unsettled copy.
    risk_by: [AtomicU64; 8],
}

#[derive(Default)]
struct State {
    /// The surface's pages are marked.
    tracked: bool,
    /// Not trapping any more: the switch went off, a fuse, a reset, an unmap.
    closed: bool,
    open: Vec<Record>,
    running: Vec<Record>,
    done: Vec<Record>,
    /// Records of a sequence up to this went back by a GPU copy that completed.
    flushed_to: u64,
    /// A GPU copy back in flight, up to this sequence: 0 for none.
    flushing: u64,
    seq: u64,
    /// Last identity allocated; never reused while this surface exists.
    next_write_id: u64,
    /// Rectangles whose pages are armed: nothing to do for what one holds.
    armed: Vec<[u32; 4]>,
    /// A probe armed every held page: the next fault holds them again.
    /// Probes whose write has not named its page yet, and when the last began. A probe of another
    /// surface's write leaves this one's count up, and `PROBE_GIVEN_UP` ends it.
    probing: u32,
    probed_at: Option<Instant>,
    /// Where the guest's CPU wrote, which the image misses.
    guest: Option<[u32; 4]>,
    /// Each open page, as it was before the guest's write.
    snapshots: BTreeMap<u64, Box<[u8]>>,
    /// LOCAL (Atlas): a copy of `guest`/`snapshots` kept for a held batch that is pending
    /// (an entry in `owed`), so its `taking_late` still finds them after a later command
    /// buffer's encoder took the image's standing (`Coherent::taking`).
    held_guest: Option<[u32; 4]>,
    /// LOCAL (Atlas): command buffers whose encoder took this surface after a wait for a shared
    /// event (a late note, `shadow::LateCopies`), until their late copy in is made: a held
    /// batch may leave no record (it only reads, or its defer was refused), and a later
    /// command buffer's `taking` must still keep the guest area for it.
    late_waiters: Vec<u64>,
    held_snapshots: BTreeMap<u64, Box<[u8]>>,
    /// The pages of `snapshots` are open: a write reaches them with no trap.
    opened: bool,
    frozen: Vec<u64>,
    /// When the last write was: the surface keeps and merges for the hold after it.
    wrote_at: Option<Instant>,
    /// Copies back per frame until then.
    eager_until: Option<Instant>,
    /// The last time out's end: a surface back soon after it stays out longer.
    out_until: Option<Instant>,
    hold_s: u64,
    ledger: Ledger,
    /// The last sync's time, which a trap's own time holds.
    synced_ns: u64,
    seen: HashSet<u64>,
    /// LOCAL (Atlas): copies back recorded in a batch ([`Coherent::before_late_batch`]): the
    /// command buffer, the mark and the sequence covered, for its completion.
    owed: Vec<(u64, u64, u64)>,
    /// LOCAL (Atlas): records of a sequence a copy back covered (`flushed_to` past them) that it
    /// left, held for an event: they land at their completion still ([`Coherent::before_late_batch`]).
    kept: Vec<u64>,
    /// LOCAL (Atlas): the command buffers of those records, each with the [`Lazy`] write count
    /// after which what other command buffers wrote through other imports goes into the image at
    /// the start of its next batch (`shadow_lazy::owed_copies_in`).
    owed_in: Vec<(u64, u64)>,
}

/// LOCAL (Atlas): what a batch planned after its commit takes of a trapping surface
/// ([`Coherent::before_late_batch`]).
#[derive(Default)]
pub(crate) struct LateBatch {
    /// A copy back to record at its start: its mark and the sequence it covers.
    pub(crate) flush: Option<(u64, u64)>,
}

/// LOCAL (Atlas): what a batch planned after its commit wrote of a trapping surface's bytes
/// through other imports ([`Coherent::before_late_batch`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Writes {
    /// Nothing.
    None,
    /// Writes kept by the surface (`shadow_lazy`'s `Beside`), the first making this count.
    Since(u64),
    /// Writes it did not keep.
    Unknown,
}

/// A surface's trap coherence, beside its [`Lazy`].
pub(crate) struct Coherent {
    state: Mutex<State>,
    /// Tells [`Coherent::wait_settled`] a record moved.
    moved: Condvar,
    layout: Layout,
    read: Reader,
    lazy: Weak<Lazy>,
    counts: Counts,
    made: Instant,
}

impl Coherent {
    pub(crate) fn new(layout: Layout, read: Reader, lazy: Weak<Lazy>) -> Arc<Coherent> {
        Arc::new(Coherent {
            state: Mutex::default(),
            moved: Condvar::new(),
            layout,
            read,
            lazy,
            counts: Counts::default(),
            made: Instant::now(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether it still answers for its pages.
    pub(crate) fn is_live(&self) -> bool {
        !self.lock().closed
    }

    pub(crate) fn range(&self) -> Range<u64> {
        self.layout.first_page()..self.layout.end()
    }

    fn all_pages(&self) -> Vec<u64> {
        (self.range().step_by(PAGE as usize)).collect()
    }

    /// Whether the surface traps now, tracking it at its first use: its pages are held before any
    /// copy in reads them, so nothing the guest writes after that goes unseen.
    pub(crate) fn tracks(self: &Arc<Self>) -> bool {
        let mut state = self.lock();
        if state.closed {
            return false;
        }
        if state.tracked {
            return true;
        }
        let range = self.range();
        let meets = |one: &Arc<Coherent>| {
            let other = one.range();
            range.start < other.end && other.start < range.end
        };
        // A surface over these pages whose texture went keeps what it left ahead in its image,
        // and its traps would bring that over what this one's copies write: it lands in the pages
        // first and lets them go. Neither lock of `all` is held meanwhile, as `close` takes it.
        let dead: Vec<Arc<Coherent>> = (all().read().unwrap().iter())
            .filter(|one| meets(one) && one.lazy.strong_count() == 0)
            .cloned()
            .collect();
        for one in dead {
            one.retire();
        }
        // LOCAL (Atlas): live `surface_coherent_writer_wins` (default off). Two textures over one
        // surface race to trap its pages at their first use; where the one that won never left a
        // write ahead and has nothing running, and this use writes, it yields the pages to this
        // one, as a dead surface's image retires above: the writer's copies back per encoder are
        // what the trap saves. The yielding image goes on lazy alone, copying in when it is used.
        if WRITER.with(std::cell::Cell::get) && crate::live::on("surface_coherent_writer_wins", false) {
            let owners: Vec<Arc<Coherent>> = (all().read().unwrap().iter())
                .filter(|one| meets(one) && one.lazy.strong_count() > 0)
                .cloned()
                .collect();
            for one in owners {
                if one.try_yield() {
                    YIELDED.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        // One image traps per surface: a trap reaches one, and that one would untrack the pages
        // from under another. Any other stays lazy, its copies back keeping the pages.
        {
            let mut list = all().write().unwrap();
            if list.iter().any(meets) {
                // LOCAL (Atlas, lab diagnostics): who tracks second over pages another traps.
                static SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SHOWN.fetch_add(1, Ordering::Relaxed) < 8 {
                    let other = list.iter().find(|one| meets(one)).map(|one| {
                        let lazy = one.lazy.upgrade();
                        (one.range(), lazy.map(|l| (Arc::as_ptr(&l), l.size_and_taken())))
                    });
                    let me = self.lazy.upgrade().map(|l| (Arc::as_ptr(&l), l.size_and_taken()));
                    eprintln!(
                        "m2v-overlap-closed: me {:?} {:?} age {:?} other {:?}\n{}",
                        range, me, self.made.elapsed(), other,
                        std::backtrace::Backtrace::force_capture()
                    );
                }
                state.closed = true;
                count(Fallback::ClosedByOverlap);
                return false;
            }
            list.push(self.clone());
        }
        let live = crate::live::on(SWITCH, false);
        let start = Instant::now();
        let marked = pages().is_some_and(|p| live && p.track(range.start, range.end - range.start));
        if !marked {
            let me = Arc::as_ptr(self);
            all().write().unwrap().retain(|other| !std::ptr::eq(Arc::as_ptr(other), me));
            state.closed = true;
            count(Fallback::ClosedByMarks);
            return false;
        }
        state.tracked = true;
        let spent = start.elapsed().as_nanos() as u64;
        self.counts.track_ns.fetch_add(spent, Ordering::Relaxed);
        self.charge(&mut state, spent);
        true
    }

    /// Whether it writes back as a shadow keeping and merging: a CPU write came lately.
    pub(crate) fn wants_merge(&self) -> bool {
        let state = self.lock();
        state.tracked && !state.closed && state.wrote_at.is_some_and(|at| at.elapsed() < self.hold())
    }

    fn hold(&self) -> Duration {
        Duration::from_secs(knob("surface_coherent_hold_s", 2))
    }

    /// Whether an encoder of `id` leaves `area` ahead; if so it is recorded.
    pub(crate) fn defers(&self, id: u64, area: Option<[u32; 4]>) -> bool {
        let mut state = self.lock();
        if state.closed || !state.tracked {
            count(Fallback::DeferClosed);
            return false;
        }
        let now = Instant::now();
        match state.eager_until {
            Some(until) if now < until => {
                self.counts.eager.fetch_add(1, Ordering::Relaxed);
                count(Fallback::DeferEager);
                return false;
            }
            Some(_) => {
                state.eager_until = None;
                state.ledger = Ledger::default();
            }
            None => {}
        }
        if state.wrote_at.is_some_and(|at| at.elapsed() < self.hold()) {
            count(Fallback::DeferWrote);
            return false;
        }
        let whole = self.layout.whole();
        let area = area.unwrap_or(whole);
        match state.open.iter_mut().find(|record| record.id == id && record.part_end == usize::MAX) {
            Some(record) => {
                let joined = bounding(Some(record.area), Some(area));
                record.area = joined.unwrap_or(whole);
            }
            None => {
                state.next_write_id = state.next_write_id.checked_add(1)
                    .expect("coherent write identity exhausted");
                let write_id = state.next_write_id;
                state.open.push(Record { id, write_id, seq: 0, part_end: usize::MAX, area });
            }
        }
        self.counts.defers.fetch_add(1, Ordering::Relaxed);
        let bytes = texels(area) * self.layout.texel;
        self.counts.deferred_bytes.fetch_add(bytes, Ordering::Relaxed);
        let saved = self.by_gpu(bytes);
        state.ledger.saved += saved;
        self.counts.saved_ns.fetch_add(saved, Ordering::Relaxed);
        true
    }

    /// What a GPU copy of `bytes` costs.
    fn by_gpu(&self, bytes: u64) -> u64 {
        let per_mib = knob("surface_coherent_copy_ns_per_mib", DEFAULT_COPY_NS_PER_MIB);
        ((u128::from(bytes) * u128::from(per_mib)) >> 20) as u64
    }

    fn charge(&self, state: &mut State, ns: u64) {
        state.ledger.spent += ns;
        self.counts.spent_ns.fetch_add(ns, Ordering::Relaxed);
    }

    /// A sync ended: a surface that costs more than the copies it replaces goes back to them.
    fn judge(&self, state: &mut State) {
        let now = Instant::now();
        state.ledger.syncs += 1;
        if now.duration_since(*state.ledger.since.get_or_insert(now)) >= LEDGER_SPAN {
            state.ledger.spent /= 2;
            state.ledger.saved /= 2;
            state.ledger.since = Some(now);
            state.seen.clear();
        }
        let ledger = &state.ledger;
        if ledger.syncs >= MIN_SYNCS
            && ledger.spent > ledger.saved
            && state.eager_until.is_none()
            && knob("surface_coherent_demote", 1) != 0
        {
            self.demote(state, now);
        }
    }

    fn demote(&self, state: &mut State, now: Instant) {
        let first = knob("surface_coherent_hold_s", 2).max(1);
        state.hold_s = match state.out_until {
            Some(until) if now < until + Duration::from_secs(state.hold_s.max(first)) => {
                (state.hold_s * 2).clamp(first, HOLD_MAX_S)
            }
            _ => first,
        };
        let until = now + Duration::from_secs(state.hold_s);
        state.eager_until = Some(until);
        state.out_until = Some(until);
        state.ledger = Ledger::default();
        self.counts.demotions.fetch_add(1, Ordering::Relaxed);
        count(Fallback::Demotion);
        // What is pending goes now, and what is running at its completion.
        self.sync_done(state, SyncBy::Demotion);
    }

    /// The commit of `id` returned: its record may go back by a copy ordered after it.
    pub(crate) fn committed(&self, id: u64) {
        let mut state = self.lock();
        while let Some(at) = state.open.iter().position(|record| record.id == id) {
            let mut record = state.open.remove(at);
            state.seq += 1;
            record.seq = state.seq;
            state.running.push(record);
        }
        self.settle_pending(&state);
    }

    /// Attach the completed encoder's parts to the records it left during encoding.
    pub(crate) fn parts_recorded(&self, id: u64, end: usize) {
        let mut state = self.lock();
        for record in &mut state.open {
            if record.id == id && record.part_end == usize::MAX {
                record.part_end = end;
            }
        }
    }

    /// Publish only writes from submitted parts whose batch has completed.
    pub(crate) fn completing_parts(&self, id: u64, parts: std::ops::Range<usize>) {
        let mut state = self.lock();
        let belongs = |record: &Record| record.id == id
            && record.part_end > parts.start && record.part_end <= parts.end;
        while let Some(at) = state.running.iter().position(&belongs) {
            let record = state.running.remove(at);
            if record.seq > state.flushed_to || state.kept.contains(&record.seq) {
                self.finish_record(&mut state, record);
            }
            self.moved.notify_all();
        }
        // Completion can beat the post-commit bookkeeping.
        while let Some(at) = state.open.iter().position(&belongs) {
            let mut record = state.open.remove(at);
            state.seq += 1;
            record.seq = state.seq;
            self.finish_record(&mut state, record);
            self.moved.notify_all();
        }
        self.settle_pending(&state);
    }

    /// Drop uncompleted records after a failed command buffer; never publish future writes.
    pub(crate) fn failed(&self, id: u64) {
        let mut state = self.lock();
        state.late_waiters.retain(|&waiter| waiter != id);
        let lost: Vec<u64> = state.running.iter().filter(|record| record.id == id)
            .map(|record| record.seq).collect();
        state.open.retain(|record| record.id != id);
        state.running.retain(|record| record.id != id);
        state.kept.retain(|seq| !lost.contains(seq));
        state.owed.retain(|owed| owed.0 != id);
        let owed_before = state.owed_in.len();
        state.owed_in.retain(|owed| owed.0 != id);
        OWED_IN.fetch_sub((owed_before - state.owed_in.len()) as u64, Ordering::Relaxed);
        self.moved.notify_all();
        self.settle_pending(&state);
    }

    /// The command buffer `id` is done, before anything tells the guest: its pages trap from here.
    pub(crate) fn completing(&self, id: u64) {
        let mut state = self.lock();
        state.late_waiters.retain(|&waiter| waiter != id);
        // LOCAL (Atlas): a copy back its batch carried landed with it.
        if state.owed.iter().any(|owed| owed.0 == id) {
            let (mine, kept): (Vec<_>, Vec<_>) = state.owed.iter().partition(|owed| owed.0 == id);
            state.owed = kept;
            drop(state);
            // Mark 0: a copy back of `flushing` may share the mark, and stays in flight.
            for (_, _, through) in mine {
                self.flushed(0, through);
            }
            state = self.lock();
        }
        while let Some(found) = match state.running.iter().position(|record| record.id == id) {
            Some(at) => Some(state.running.swap_remove(at)),
            // Its commit has not returned yet.
            None => (state.open.iter().position(|record| record.id == id)).map(|at| {
                let mut record = state.open.swap_remove(at);
                state.seq += 1;
                record.seq = state.seq;
                record
            }),
        } {
            let record = found;
            if record.seq > state.flushed_to || state.kept.contains(&record.seq) {
                self.finish_record(&mut state, record);
            }
            self.moved.notify_all();
        }
        self.settle_pending(&state);
    }

    fn finish_record(&self, state: &mut State, record: Record) {
        if state.closed || !state.tracked {
            return;
        }
        // Experimental: retain each identity until its write is actually settled. Bounding
        // rectangles here discarded identities needed for exact copy-back accounting.
        state.done.push(record);
        if state.done.len() > RECORDS {
            // Join the records no copy back left behind: the join's seq is the latest, so a
            // copy back drops it only once it covered all of them (`flushed`).
            let kept = std::mem::take(&mut state.kept);
            let (keep, join): (Vec<Record>, Vec<Record>) =
                std::mem::take(&mut state.done).into_iter().partition(|r| kept.contains(&r.seq));
            state.kept = kept;
            state.done = keep;
            if let Some(first) = join.first().copied() {
                let joined = join.iter().skip(1).fold(first, |mut joined, other| {
                    joined.area = bounding(Some(joined.area), Some(other.area)).unwrap_or(joined.area);
                    joined.seq = joined.seq.max(other.seq);
                    joined.part_end = joined.part_end.max(other.part_end);
                    joined.id = 0;
                    joined
                });
                state.done.push(joined);
            }
        }
        let Some(pages_mark) = pages() else {
            return;
        };
        if state.eager_until.is_some_and(|until| Instant::now() < until) {
            self.sync_done(state, SyncBy::Demotion);
            return;
        }
        if state.armed.iter().any(|armed| holds(*armed, record.area)) {
            return;
        }
        let start = Instant::now();
        let list = self.layout.pages_of(record.area);
        let refused = pages_mark.arm(&list);
        // A page the guest wrote takes the rectangle too, by the merge.
        let open: Vec<u64> = (state.snapshots.keys())
            .filter(|page| list.binary_search(page).is_ok())
            .copied()
            .collect();
        if !open.is_empty() {
            pages_mark.freeze(&open);
            state.frozen.extend(open);
            state.frozen.sort_unstable();
            state.frozen.dedup();
        }
        if state.armed.len() == RECORDS {
            state.armed.clear();
        }
        state.armed.push(record.area);
        let spent = start.elapsed().as_nanos() as u64;
        self.counts.arm_ns.fetch_add(spent, Ordering::Relaxed);
        self.counts.arms.fetch_add(1, Ordering::Relaxed);
        self.charge(state, spent);
        // No trap comes for these: the sync is now, before anyone hears of this completion. A
        // refused page was being read, and it stays held, read-only: it holds no write for the
        // image to take. Taking it as the guest's would copy the page's bytes in over a record
        // still running there (`taking_late`'s overwrite_risk, risk_by 3).
        if !refused.is_empty() {
            self.sync_done(state, SyncBy::Refused);
            self.note_refused(&refused);
        }
    }

    /// Copy every done rectangle into the pages, and hold them.
    fn sync_done(&self, state: &mut State, by: SyncBy) {
        if state.done.is_empty() {
            self.thaw_all(state);
            return;
        }
        let Some(pages_mark) = pages() else {
            return;
        };
        let start = Instant::now();
        let done = std::mem::take(&mut state.done);
        state.kept.retain(|seq| !done.iter().any(|record| record.seq == *seq));
        // Collapse only the copy operation, after taking the complete set of identities. A
        // pending ticket still needs individual records until this point.
        let mut areas = Vec::new();
        for record in &done {
            if areas.len() >= RECORDS {
                let joined = areas.drain(..).fold(Some(record.area), |area, other| {
                    bounding(area, Some(other))
                });
                areas.push(joined.unwrap_or(record.area));
            } else {
                areas.push(record.area);
            }
        }
        let mut list = Vec::new();
        for area in areas {
            let copying = Instant::now();
            let moved = match state.snapshots.is_empty() {
                true => self.detile(area),
                false => self.merge(state, &pages_mark, area),
            };
            self.counts.copy_ns.fetch_add(copying.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if !moved {
                self.counts.sync_errors.fetch_add(1, Ordering::Relaxed);
                eprintln!("surface_coherent: a sync of {area:?} failed");
            }
            self.counts.regions.fetch_add(1, Ordering::Relaxed);
            let bytes = texels(area) * self.layout.texel;
            self.counts.bytes_detiled.fetch_add(bytes, Ordering::Relaxed);
            list.extend(self.layout.pages_of(area));
        }
        self.counts.sync_by[by as usize].fetch_add(1, Ordering::Relaxed);
        list.sort_unstable();
        list.dedup();
        self.thaw_all(state);
        let held = Instant::now();
        let came = pages_mark.hold(&list, false);
        self.counts.hold_ns.fetch_add(held.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.note_came(state, came);
        state.armed.clear();
        let spent = start.elapsed().as_nanos() as u64;
        self.counts.sync_ns.fetch_add(spent, Ordering::Relaxed);
        self.charge(state, spent);
        state.synced_ns = spent;
        self.settle_pending(state);
        self.judge(state);
    }

    /// Pages an arm or a probe left held because a CPU read them: counted, nothing more.
    fn note_refused(&self, refused: &[u64]) {
        self.counts.refused_reads.fetch_add(refused.len() as u64, Ordering::Relaxed);
    }

    /// A page the guest reached as its markers moved may hold a write: the image takes it again.
    fn note_came(&self, state: &mut State, came: Vec<u64>) {
        self.counts.came.fetch_add(came.len() as u64, Ordering::Relaxed);
        for page in came {
            if let Some(area) = self.layout.area_of(page) {
                state.guest = Some(match state.guest {
                    Some(guest) => bounding(Some(guest), Some(area)).unwrap_or(guest),
                    None => area,
                });
            }
        }
    }

    fn thaw_all(&self, state: &mut State) {
        if !state.frozen.is_empty() {
            if let Some(pages_mark) = pages() {
                pages_mark.thaw(&state.frozen);
            }
            state.frozen.clear();
        }
    }

    fn detile(&self, area: [u32; 4]) -> bool {
        let to = self.layout.at(area[0], area[1]) as *mut u8;
        (self.read)(area, to, (self.layout.row / self.layout.texel) as u32)
    }

    /// `area` into the pages, keeping what the guest wrote in open pages: every texel of them that
    /// differs from the page's snapshot. Those pages stay frozen meanwhile, and the snapshot takes
    /// the texels the sync moved.
    fn merge(&self, state: &mut State, pages_mark: &Arc<dyn Pages>, area: [u32; 4]) -> bool {
        let [x0, y0, x1, y1] = area;
        let texel = self.layout.texel as usize;
        let (width, height) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let row = width * texel;
        let mut scratch = vec![0u8; row * height];
        if !(self.read)(area, scratch.as_mut_ptr(), width as u32) {
            return false;
        }
        let list = self.layout.pages_of(area);
        let opened: Vec<u64> = (state.snapshots.keys())
            .filter(|page| list.binary_search(page).is_ok() && !state.frozen.contains(page))
            .copied()
            .collect();
        pages_mark.freeze(&opened);
        state.frozen.extend(&opened);
        state.frozen.sort_unstable();
        self.counts.merges.fetch_add(1, Ordering::Relaxed);
        for (y, line) in (y0..y1).zip(scratch.chunks_exact(row)) {
            for (x, source) in (x0..x1).zip(line.chunks_exact(texel)) {
                let at = self.layout.at(x, y);
                // SAFETY: `at` lies in the surface's mapping, whole texels of it; the guest's CPU
                // does not reach a frozen page, and a page with no snapshot is armed or held.
                unsafe {
                    let bytes = std::slice::from_raw_parts_mut(at as *mut u8, texel);
                    let page = at & !(PAGE - 1);
                    let offset = (at - page) as usize;
                    match state.snapshots.get_mut(&page) {
                        Some(snapshot) => {
                            let was = &mut snapshot[offset..(offset + texel).min(PAGE as usize)];
                            // A device's DMA goes on through a frozen page: a texel changes as a
                            // whole here, or stays what it wrote.
                            let same = if let (0, Ok(new), Ok(old)) = (
                                at % 4 + (texel as u64 ^ 4),
                                <[u8; 4]>::try_from(&source[..was.len()]),
                                <[u8; 4]>::try_from(&*was),
                            ) {
                                let word = (at as *mut u32).cast::<AtomicU32>();
                                (*word).compare_exchange(
                                    u32::from_ne_bytes(old),
                                    u32::from_ne_bytes(new),
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                ).is_ok()
                            } else if bytes[..was.len()] == *was {
                                bytes[..was.len()].copy_from_slice(&source[..was.len()]);
                                true
                            } else {
                                false
                            };
                            if same {
                                was.copy_from_slice(&source[..was.len()]);
                            }
                        }
                        None => bytes.copy_from_slice(source),
                    }
                }
            }
        }
        true
    }

    /// Wait, with the lock let go, until no GPU copy back runs and, with `area`, no record it
    /// overlaps does, or the bound: whether none does. The caller stopped a vCPU or an encoder, and
    /// nothing it holds blocks the GPU.
    fn wait_settled<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        area: Option<[u32; 4]>,
        skip_held: bool,
    ) -> (MutexGuard<'a, State>, bool) {
        let until = Instant::now() + Duration::from_millis(knob("surface_coherent_wait_ms", DEFAULT_WAIT_MS));
        // LOCAL (Atlas, DEEP-GPU): while it waits, no submission group is kept, so a record held
        // in one goes now and is seen complete at its own end, not after later batches
        // (`command_buffer::HostWait`, VM-A's review of grouped submissions).
        let mut host_wait = None;
        loop {
            // With `skip_held`, a record held for an event is not waited for: on the command
            // thread (an encoder's take, a reader's copy back) its signal comes from the guest
            // later, so a wait only stalls. A host reader on another thread waits (the signal may
            // be on its way). Callers that copy over a held record's area count the risk.
            let overlaps = |area| (state.running.iter()).any(|record| {
                meet(record.area, area) && !(skip_held && Self::held_for_event(&state, record.id))
            });
            let busy = state.flushing != 0 || !state.owed.is_empty() || area.is_some_and(overlaps);
            if !busy {
                return (state, true);
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return (state, false);
            }
            if host_wait.is_none() {
                // The scheduler is woken without this surface's lock held (its submissions take
                // it, `before_flush`), and what is busy is looked at again after.
                drop(state);
                let lazy = self.lazy.upgrade();
                host_wait = Some(super::command_buffer::HostWait::begin(lazy.as_deref().and_then(Lazy::device)));
                state = self.lock();
                continue;
            }
            let (guard, _) = self.moved.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }

    /// The guest touched `page`.
    fn fault(&self, page: u64, write: bool) {
        let mut state = self.lock();
        if !state.tracked {
            return;
        }
        self.counts.traps.fetch_add(1, Ordering::Relaxed);
        if state.seen.insert(page) {
            self.counts.unique_pages.fetch_add(1, Ordering::Relaxed);
        }
        self.sync_done(&mut state, SyncBy::Trap);
        let mark = pages();
        // Another vCPU's probe may be about to rerun on these pages: only the last of them, which
        // lets it name its page, ends the probing.
        let over = state.probed_at.is_some_and(|at| at.elapsed() >= PROBE_GIVEN_UP);
        if state.probing > 0 && (over || (write && state.probing == 1)) {
            state.probing = 0;
            state.probed_at = None;
            if let Some(mark) = &mark {
                let came = mark.hold(&self.all_pages(), false);
                self.note_came(&mut state, came);
            }
            state.armed.clear();
        } else if write {
            state.probing = state.probing.saturating_sub(1);
        }
        if !write {
            if let Some(mark) = &mark {
                let came = mark.hold(&[page], false);
                self.note_came(&mut state, came);
            }
            return;
        }
        self.counts.writes.fetch_add(1, Ordering::Relaxed);
        self.wrote(state, mark);
    }

    /// A CPU write is about to land in the pages, the guest's or a host's: the whole surface opens
    /// and the image takes what changes, as the module docs say.
    fn wrote(&self, state: MutexGuard<'_, State>, mark: Option<Arc<dyn Pages>>) {
        // A running write needs no wait: the merge at its completion keeps this one. A GPU copy
        // back already on its way cannot merge.
        let (settled, clear) = self.wait_settled(state, None, false);
        let mut state = settled;
        self.sync_done(&mut state, SyncBy::Trap);
        if !clear {
            self.counts.overwrite_risk.fetch_add(1, Ordering::Relaxed);
            self.counts.risk_by[0].fetch_add(1, Ordering::Relaxed);
        }
        state.guest = Some(self.layout.whole());
        state.wrote_at = Some(Instant::now());
        let start = Instant::now();
        let every = self.all_pages();
        if let Some(mark) = &mark {
            mark.hold(&every, false);
        }
        for page in &every {
            if !state.snapshots.contains_key(page) {
                // SAFETY: the page lies in the surface's mapping; held, no guest write reaches it.
                let was = unsafe { std::slice::from_raw_parts(*page as *const u8, PAGE as usize) };
                state.snapshots.insert(*page, was.into());
            }
        }
        if let Some(mark) = &mark {
            mark.open(&every);
        }
        state.opened = true;
        self.charge(&mut state, start.elapsed().as_nanos() as u64);
        drop(state);
        if let Some(lazy) = self.lazy.upgrade() {
            super::shadow_lazy::guest_wrote(&lazy);
        }
    }

    /// A host outside any command buffer is about to read the pages (Reims' video encoder,
    /// scaler, JPEG): what is done goes there first, and a write still running, which the guest
    /// may have heard of by a shared event, is waited for a bounded time and goes too.
    fn host_reads(&self) {
        let state = self.lock();
        if !state.tracked {
            return;
        }
        count(Fallback::HostReadSynced);
        let mut state = state;
        self.sync_done(&mut state, SyncBy::HostRead);
        if !state.running.is_empty() {
            let (settled, _) = self.wait_settled(state, Some(self.layout.whole()), false);
            state = settled;
            self.sync_done(&mut state, SyncBy::HostRead);
        }
    }

    /// A host outside any command buffer is about to write the pages (Reims' video decoder,
    /// scaler, JPEG): as a CPU write of the whole surface, so the next copy in takes it.
    fn host_writes(&self) {
        let state = self.lock();
        if !state.tracked {
            return;
        }
        count(Fallback::HostWriteOpened);
        self.counts.writes.fetch_add(1, Ordering::Relaxed);
        self.wrote(state, pages());
    }

    /// Its texture went, and another texture over the pages is about to track them: everything
    /// done lands in the pages, and a write still running is waited for a bounded time, then the
    /// marks go. What runs past the bound reaches the image alone, as for any surface untracked.
    fn retire(&self) {
        let mut state = self.lock();
        if !state.tracked {
            return;
        }
        self.sync_done(&mut state, SyncBy::Unmap);
        if !state.running.is_empty() {
            let (settled, _) = self.wait_settled(state, Some(self.layout.whole()), false);
            state = settled;
            self.sync_done(&mut state, SyncBy::Unmap);
        }
        count(Fallback::RetiredDead);
        self.close(&mut state, true);
    }

    /// LOCAL (Atlas): give its pages up to another image over them that writes
    /// (`surface_coherent_writer_wins`): only where it never left a write ahead and has nothing
    /// running, so its image holds nothing the pages lack; what it settled lands as `retire`'s.
    fn try_yield(&self) -> bool {
        let mut state = self.lock();
        if !state.tracked || state.closed {
            return false;
        }
        // Anything it holds that the pages lack, or the pages hold that its image lacks, keeps it.
        let busy = !state.running.is_empty() || !state.open.is_empty() || state.flushing != 0
            || !state.owed.is_empty() || !state.owed_in.is_empty();
        if self.counts.defers.load(Ordering::Relaxed) > 0 || busy || state.guest.is_some() {
            return false;
        }
        self.sync_done(&mut state, SyncBy::Unmap);
        self.close(&mut state, true);
        drop(state);
        if let Some(lazy) = self.lazy.upgrade() {
            lazy.forget_standing();
        }
        true
    }

    /// Another image over the surface is about to read it: open pages held, so it reads all the
    /// guest wrote and the next write traps. Whether any was open.
    pub(crate) fn seal(&self) -> bool {
        let mut state = self.lock();
        if !state.tracked || !std::mem::take(&mut state.opened) {
            return false;
        }
        let list: Vec<u64> = state.snapshots.keys().copied().collect();
        if let Some(mark) = pages() {
            let came = mark.hold(&list, true);
            self.note_came(&mut state, came);
        }
        true
    }

    pub(crate) fn needs_ordered_take(&self, id: u64) -> bool {
        let state = self.lock();
        Self::other_held(&state, id)
    }

    /// Another command buffer than `id` is held for an event with work on this surface: a
    /// running record, or a late note still to be made.
    fn other_held(state: &State, id: u64) -> bool {
        (state.running.iter().map(|record| record.id).chain(state.late_waiters.iter().copied()))
            .any(|other| other != id && super::shadow_lazy::unplanned(other))
    }

    /// The command buffer `id` waits for a shared event before work on this surface, its batch
    /// not planned: it completes only after the guest signals. (`unplanned` alone also holds a
    /// command buffer just committed that the scheduler has not reached yet.)
    fn held_for_event(state: &State, id: u64) -> bool {
        state.late_waiters.contains(&id) && super::shadow_lazy::unplanned(id)
    }

    /// LOCAL (Atlas): an encoder of the command buffer `id` took this surface after a wait for
    /// a shared event: its batch makes a late copy in ([`taking_late`](Self::taking_late)).
    pub(crate) fn late_noted(&self, id: u64) {
        let mut state = self.lock();
        if !state.late_waiters.contains(&id) {
            state.late_waiters.push(id);
        }
    }

    /// An encoder is about to use the image: where the guest wrote is stale in it, and comes back
    /// for this command's copy in. With no standing (`whole`) the copy in reads every texel. The
    /// pages hold everything done first, and are held before the copy in can read them.
    pub(crate) fn taking(&self, id: u64, whole: bool) -> Option<[u32; 4]> {
        let mut state = self.lock();
        if !state.tracked {
            return None;
        }
        if !whole && state.guest.is_none() {
            return None;
        }
        let mut stale = state.guest;
        if whole {
            stale = Some(self.layout.whole());
        }
        if let Some(area) = stale {
            // The copy in runs after what is running here, and reads pages that lack it: a running
            // write's texels must reach the pages first. Over no CPU write, a refused standing's
            // copy back (`shadow_lazy::met_by`) does that without a wait.
            if !state.snapshots.is_empty() {
                let (settled, clear) = self.wait_settled(state, Some(area), true);
                state = settled;
                let held_over = (state.running.iter()).any(|record| {
                    record.id != id && meet(record.area, area)
                        && Self::held_for_event(&state, record.id)
                });
                if !clear || held_over {
                    self.counts.overwrite_risk.fetch_add(1, Ordering::Relaxed);
                    self.counts.risk_by[1].fetch_add(1, Ordering::Relaxed);
                }
            }
            // LOCAL (Atlas): if a held batch is still pending for this surface (an entry in
            // `owed`, or a copy back in flight), keep a copy of the guest area and snapshots for
            // its `taking_late`, which runs later, after this encoder took the standing. Without
            // this the held batch finds `guest == None` and copies nothing in, and a CPU write
            // that lands before its signal is lost from the image.
            // A held batch is a command buffer that committed and still runs: its record is in
            // `running` (another one's, since this encoder is not committed yet). Its late note
            // needs the guest area and the snapshots this encoder is about to take.
            let held_pending = !state.owed.is_empty()
                || state.flushing != 0
                || state.running.iter().any(|record| record.id != id)
                || state.late_waiters.iter().any(|&other| other != id);
            if held_pending {
                // Move, not clone: `wrote` already copied every page into `snapshots`, and a
                // surface can be many megabytes.
                // Done records reach the pages first, merged against the snapshots, so a CPU
                // write under a done record's rectangle survives (`take_guest` does the same).
                self.sync_done(&mut state, SyncBy::CopyIn);
                let list: Vec<u64> = state.snapshots.keys().copied().collect();
                state.held_guest = joined(state.held_guest, state.guest);
                for (page, snapshot) in std::mem::take(&mut state.snapshots) {
                    state.held_snapshots.entry(page).or_insert(snapshot);
                }
                if let Some(mark) = pages() {
                    let came = mark.hold(&list, true);
                    state.guest = None;
                    self.note_came(&mut state, came);
                }
                state.opened = false;
            } else {
                state.held_guest = None;
                state.held_snapshots.clear();
                self.take_guest(&mut state);
            }
            if whole {
                state.guest = None;
            }
        }
        stale
    }

    /// The pages hold everything done, then the open ones are held: the copy in about to read
    /// them reads all the guest wrote, and its next write traps.
    fn take_guest(&self, state: &mut State) {
        self.sync_done(state, SyncBy::CopyIn);
        let list: Vec<u64> = state.snapshots.keys().copied().collect();
        if let Some(mark) = pages() {
            let came = mark.hold(&list, true);
            state.guest = None;
            self.note_came(state, came);
        }
        state.snapshots.clear();
        state.opened = false;
    }

    /// A held batch of the command buffer `id` is about to go, whose encoders took the image's
    /// standing as they were encoded ([`taking`](Self::taking)): where the guest's CPU wrote
    /// since, before the signal the batch waited for, the rectangles its copy in takes, recorded
    /// at the batch's start (`command_buffer/submit.rs`). Called under the scheduler's lock, it
    /// waits for no record. Where a write the pages lack meets the guest's rectangle, a record of
    /// any command buffer still open or running (another one's in flight, or an earlier encoder
    /// of this one that left its writes ahead), a copy of the rectangle would put the pages'
    /// older bytes over it in the image. So then the rectangles are the texels the CPU changed
    /// alone: each open page against its snapshot, after the pages are held, so no write lands
    /// past the compare. A texel both wrote is a race Metal leaves undefined too. Counted as busy
    /// (`overwrite_risk`, [`Fallback::LateCopyInBusy`]) is what that cannot cover: a GPU copy
    /// back in flight, a page the guest reached with no snapshot, a shadow whose copy in is not
    /// cut to a rectangle (`cut` false), or changes too scattered for [`LATE_RECTS`].
    ///
    /// The command buffer's own record (`id`) counts only where an earlier encoder of it left
    /// writes ahead before the wait (`left`): the rest of its writes run after the copy.
    pub(crate) fn taking_late(&self, id: u64, left: bool, cut: bool) -> Vec<[u32; 4]> {
        let mut state = self.lock();
        state.late_waiters.retain(|&waiter| waiter != id);
        if !state.tracked || state.closed {
            return Vec::new();
        }
        // LOCAL (Atlas): restore a stashed guest area/snapshots a later command buffer's
        // `taking` kept for this held batch.
        if state.held_guest.is_some() {
            state.guest = joined(state.guest, state.held_guest.take());
            // The oldest snapshot is the baseline for every write before this batch.
            for (page, snapshot) in std::mem::take(&mut state.held_snapshots) {
                state.snapshots.insert(page, snapshot);
            }
        }
        let Some(area) = state.guest else {
            state.held_guest = None;
            state.held_snapshots.clear();
            return Vec::new();
        };
        let ahead = |state: &State, rects: &[[u32; 4]]| {
            (state.open.iter().chain(&state.running))
                .filter(|record| left || record.id != id)
                .any(|record| rects.iter().any(|rect| meet(record.area, *rect)))
        };
        let behind = ahead(&state, &[area]);
        let mut busy = (state.flushing != 0 || !state.owed.is_empty()) && !state.snapshots.is_empty();
        let mut why = if busy { 2 } else { 0 };
        let mut rects = vec![area];
        if behind && cut && !state.snapshots.is_empty() {
            self.sync_done(&mut state, SyncBy::CopyIn);
            let list: Vec<u64> = state.snapshots.keys().copied().collect();
            let came = pages().map(|mark| mark.hold(&list, true)).unwrap_or_default();
            let comparing = Instant::now();
            let (changed, whole) = self.changed(&state, area);
            let ns = comparing.elapsed().as_nanos() as u64;
            self.counts.late_compares.fetch_add(1, Ordering::Relaxed);
            self.counts.late_compare_ns.fetch_add(ns, Ordering::Relaxed);
            self.counts.late_compare_ns_max.fetch_max(ns, Ordering::Relaxed);
            LATE_COMPARES.fetch_add(1, Ordering::Relaxed);
            LATE_COMPARE_NS.fetch_add(ns, Ordering::Relaxed);
            LATE_COMPARE_NS_MAX.fetch_max(ns, Ordering::Relaxed);
            rects = changed;
            if why == 0 && whole && ahead(&state, &rects) {
                why = 4;
            }
            busy |= whole && ahead(&state, &rects);
            state.guest = None;
            // A page the guest reached as the marks moved came with no snapshot: its rectangle
            // goes to the next copy in, as `take_guest`'s does.
            self.note_came(&mut state, came);
            state.snapshots.clear();
            state.opened = false;
        } else {
            if why == 0 && behind {
                why = 3;
            }
            busy |= behind;
            self.take_guest(&mut state);
        }
        if busy {
            self.counts.overwrite_risk.fetch_add(1, Ordering::Relaxed);
            self.counts.risk_by[why].fetch_add(1, Ordering::Relaxed);
            self.counts.late_busy.fetch_add(1, Ordering::Relaxed);
            count(Fallback::LateCopyInBusy);
        }
        if !rects.is_empty() {
            self.counts.late_copies.fetch_add(1, Ordering::Relaxed);
            count(Fallback::LateCopyIn);
        }
        state.held_guest = None;
        state.held_snapshots.clear();
        rects
    }

    /// LOCAL (Atlas): the rectangle of the surface's bytes `[from, to)`, counted from its first
    /// texel: its rows, or the texels of one row. `None` where it holds no texel.
    pub(crate) fn area_of_bytes(&self, from: u64, to: u64) -> Option<[u32; 4]> {
        let Layout { row, texel, width, height, .. } = self.layout;
        if row == 0 || texel == 0 || to <= from {
            return None;
        }
        let (y0, y1) = ((from / row) as u32, (to.div_ceil(row) as u32).min(height));
        if y0 >= y1 {
            return None;
        }
        let area = match y1 - y0 {
            1 => {
                let start = from - u64::from(y0) * row;
                let end = to - u64::from(y0) * row;
                let x0 = ((start / texel) as u32).min(width);
                let x1 = (end.div_ceil(texel) as u32).min(width);
                [x0, y0, x1, y1]
            }
            _ => [0, y0, width, y1],
        };
        (area[0] < area[2]).then_some(area)
    }

    /// Every texel of the surface.
    pub(crate) fn whole(&self) -> [u32; 4] {
        self.layout.whole()
    }

    /// LOCAL (Atlas): a held batch of the command buffer `id` is about to copy in `areas`, which
    /// other command buffers wrote through another import of the bytes after its encoder took
    /// the image's standing, planned before it, so the tracker orders the copy after them
    /// (`shadow_lazy::late_copy_in`). What is done goes to the pages first. A record still open
    /// or running over them (another command buffer's, or this one's where it left writes ahead
    /// before the wait, `left`) holds texels the pages may lack: counted busy, as in
    /// [`taking_late`](Self::taking_late). `areas` as they go, none where the surface no longer
    /// traps.
    pub(crate) fn taking_beside(&self, id: u64, left: bool, areas: Vec<[u32; 4]>) -> Vec<[u32; 4]> {
        let mut state = self.lock();
        if !state.tracked || state.closed || areas.is_empty() {
            return Vec::new();
        }
        self.sync_done(&mut state, SyncBy::CopyIn);
        let busy = (state.open.iter().chain(&state.running))
            .filter(|record| left || record.id != id)
            .filter(|record| {
                record.seq == 0
                    || record.seq > state.flushed_to
                    || state.kept.contains(&record.seq)
                    || record.id == id
            })
            .any(|record| areas.iter().any(|area| meet(record.area, *area)));
        if busy {
            self.counts.overwrite_risk.fetch_add(1, Ordering::Relaxed);
            self.counts.risk_by[5].fetch_add(1, Ordering::Relaxed);
            self.counts.late_busy.fetch_add(1, Ordering::Relaxed);
            count(Fallback::LateCopyInBusy);
        }
        self.counts.late_beside.fetch_add(areas.len() as u64, Ordering::Relaxed);
        for _ in &areas {
            count(Fallback::LateBeside);
        }
        areas
    }

    /// The rectangles of `area`'s texels the guest changed against its open pages' snapshots,
    /// and whether they are coarser than that: a page in `area` with no snapshot takes its whole
    /// rectangle, and past [`LATE_RECTS`] each band of rows changed takes its bounds, then
    /// `area` alone.
    fn changed(&self, state: &State, area: [u32; 4]) -> (Vec<[u32; 4]>, bool) {
        let layout = &self.layout;
        let texel = layout.texel;
        let mut coarse = false;
        // Whether the bytes `[from, to)` are as their pages' snapshots hold them: `None` where a
        // page has none.
        let same = |from: u64, to: u64| -> Option<bool> {
            let mut at = from;
            while at < to {
                let page = at & !(PAGE - 1);
                let end = to.min(page + PAGE);
                let was = state.snapshots.get(&page)?;
                let was = &was[(at - page) as usize..(end - page) as usize];
                // SAFETY: `[at, end)` lies in the surface's mapping, in pages held: no write of
                // the guest moves them meanwhile.
                let now = unsafe { std::slice::from_raw_parts(at as *const u8, was.len()) };
                if was != now {
                    return Some(false);
                }
                at = end;
            }
            Some(true)
        };
        // Per row, the runs of texels changed: `(y, x0, x1)`, ascending.
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        for y in area[1]..area[3] {
            let row = layout.at(0, y);
            let mut run: Option<u32> = None;
            let mut x = area[0];
            while x < area[2] {
                // The texels that start in this texel's page.
                let page = layout.at(x, y) & !(PAGE - 1);
                let past = ((page + PAGE - row).div_ceil(texel) as u32).clamp(x + 1, area[2]);
                let span = same(layout.at(x, y), layout.at(past - 1, y) + texel);
                for tx in x..past {
                    let changed = match span {
                        Some(true) => false,
                        Some(false) => {
                            let at = layout.at(tx, y);
                            same(at, at + texel) != Some(true)
                        }
                        None => {
                            coarse = true;
                            true
                        }
                    };
                    match (changed, run) {
                        (true, None) => run = Some(tx),
                        (false, Some(from)) => {
                            runs.push((y, from, tx));
                            run = None;
                        }
                        _ => {}
                    }
                }
                x = past;
            }
            if let Some(from) = run {
                runs.push((y, from, area[2]));
            }
        }
        // Runs of one span on consecutive rows join.
        let mut rects: Vec<[u32; 4]> = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        let mut row = None;
        for (y, x0, x1) in runs.iter().copied() {
            if row != Some(y) {
                open.retain(|at| rects[*at][3] == y);
                row = Some(y);
            }
            match (open.iter()).find(|at| rects[**at][0] == x0 && rects[**at][2] == x1 && rects[**at][3] == y) {
                Some(at) => rects[*at][3] = y + 1,
                None => {
                    open.push(rects.len());
                    rects.push([x0, y, x1, y + 1]);
                }
            }
        }
        if rects.len() > LATE_RECTS {
            coarse = true;
            let mut bands: Vec<[u32; 4]> = Vec::new();
            for (y, x0, x1) in runs {
                match bands.last_mut() {
                    Some(band) if band[3] >= y => {
                        *band = [band[0].min(x0), band[1], band[2].max(x1), band[3].max(y + 1)];
                    }
                    _ => bands.push([x0, y, x1, y + 1]),
                }
            }
            rects = bands;
            if rects.len() > LATE_RECTS {
                rects = vec![area];
            }
        }
        (rects, coarse)
    }

    /// A GPU copy back of what ran is about to record: everything done went on the CPU, and what
    /// is still running goes by the copy, up to the sequence given. `None` where nothing runs. The
    /// lock is not held while it records.
    ///
    /// LOCAL (Atlas): `Some((mark, through))`: `mark` names the copy in flight, and the copy moves
    /// the records up to `through` alone. A record whose command buffer still has a batch the
    /// scheduler has not planned (one held for an event, `shadow_lazy::planned`) is not covered,
    /// nor is any after it: the tracker orders the copy after what was planned before it, so the
    /// held batch runs after the copy, and that record lands at its completion as ever. Before,
    /// the copy covered it, its completion then armed nothing, and its writes never reached the
    /// pages (lane `surface_coherent_a_standing_after_a_wait_keeps_a_later_buffer_write_before_the_signal`).
    pub(crate) fn before_flush(&self, by: SyncBy) -> Option<(u64, u64)> {
        let mut state = self.lock();
        self.sync_done(&mut state, by);
        if state.running.is_empty() {
            return None;
        }
        // Nothing a copy back could cover: every running record is held for an event, or its
        // command buffer is not taken in by the scheduler yet. A reader's commit then leaves the
        // copy back to its own batch's planning (`shadow::ShadowCarry::plans_copy_back`).
        if state.running.iter().all(|record| super::shadow_lazy::unplanned(record.id)) {
            count(Fallback::FlushHeldBack);
            return None;
        }
        if !state.snapshots.is_empty() {
            let area = state.guest.unwrap_or(self.layout.whole());
            let (settled, clear) = self.wait_settled(state, Some(area), true);
            state = settled;
            self.sync_done(&mut state, by);
            if state.running.is_empty() {
                return None;
            }
            if !clear {
                self.counts.overwrite_risk.fetch_add(1, Ordering::Relaxed);
                self.counts.risk_by[6].fetch_add(1, Ordering::Relaxed);
            }
        }
        let held = (state.running.iter())
            .filter(|record| super::shadow_lazy::unplanned(record.id))
            .map(|record| record.seq)
            .min();
        if held.is_some() {
            count(Fallback::FlushHeldBack);
        }
        let mark = state.seq;
        state.flushing = mark;
        Some((mark, held.map_or(mark, |seq| seq - 1)))
    }

    /// LOCAL (Atlas): a batch of the command buffer `id` planned after its commit (it waited for an
    /// event, under the scheduler's lock) meets the surface's bytes, which its commit's copy back
    /// (`shadow_lazy::met_by`) covered only as far as what ran then: what completed since syncs
    /// now, on the CPU (complete, nothing to wait for), so the batch's writes of the pages stay
    /// after it; what runs, planned, the batch copies back first (`Some((mark, through))`, landed at
    /// its completion). What runs held for an event is not ordered before the batch by Metal
    /// either, and lands at its completion as ever; open snapshots ask a wait, which the
    /// scheduler's lock cannot take: both left, counted.
    pub(crate) fn before_late_batch(&self, id: u64, writes: Writes) -> LateBatch {
        let mut late = LateBatch::default();
        let mut state = self.lock();
        if state.closed || !state.tracked {
            return late;
        }
        if !state.done.is_empty() {
            count(Fallback::PlanSync);
            self.sync_done(&mut state, SyncBy::GpuReader);
        }
        let flushed_to = state.flushed_to;
        let kept = state.kept.clone();
        let others = |record: &&Record| {
            record.id != id && (record.seq > flushed_to || kept.contains(&record.seq))
        };
        if !state.running.iter().any(|record| others(&record)) {
            return late;
        }
        // Open snapshots, or ones kept for a held batch (`held_snapshots`): the pages hold CPU
        // writes the image lacks, which a copy back would put the image's older texels over.
        if !state.snapshots.is_empty() || !state.held_snapshots.is_empty() || state.held_guest.is_some() {
            count(match writes {
                Writes::None => Fallback::PlanLeft,
                _ => Fallback::PlanLeftPlanned,
            });
            return late;
        }
        // The copy covers every record running, ordered after what of each the scheduler planned.
        // One held for an event (its command buffer has a batch not planned) is kept: it lands at
        // its completion as ever, and as that lands its whole area after the batch's writes of
        // the bytes, its next batch first copies in what other command buffers wrote through
        // other imports since `since` (the batch's first kept write), as path 4 does
        // (`shadow_lazy::owed_copies_in`); not known, it is counted and left.
        let held: Vec<(u64, u64)> = (state.running.iter())
            .filter(others)
            .filter(|record| super::shadow_lazy::unplanned(record.id))
            .map(|record| (record.id, record.seq))
            .collect();
        if !held.is_empty() {
            count(match writes {
                Writes::Unknown => Fallback::PlanLeftPlanned,
                _ => Fallback::PlanLeft,
            });
        }
        for (record, seq) in &held {
            if !state.kept.contains(seq) {
                state.kept.push(*seq);
            }
            let Writes::Since(since) = writes else {
                continue;
            };
            match state.owed_in.iter_mut().find(|owed| owed.0 == *record) {
                Some(owed) => owed.1 = owed.1.min(since),
                None => {
                    state.owed_in.push((*record, since));
                    OWED_IN.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let mark = state.seq;
        // In flight beside any copy back of `flushing`: `owed` keeps the surface busy meanwhile.
        count(Fallback::PlanCopyBack);
        state.owed.push((id, mark, mark));
        late.flush = Some((mark, mark));
        late
    }

    /// LOCAL (Atlas): the write count after which the next batch of the command buffer `id` copies
    /// in other imports' writes ([`State::owed_in`]), taken.
    pub(crate) fn take_owed_in(&self, id: u64) -> Option<u64> {
        let mut state = self.lock();
        let at = state.owed_in.iter().position(|owed| owed.0 == id)?;
        let (_, since) = state.owed_in.swap_remove(at);
        OWED_IN.fetch_sub(1, Ordering::Relaxed);
        Some(since)
    }

    /// LOCAL (Atlas): the copy back [`before_late_batch`](Self::before_late_batch) asked of the
    /// batch of the command buffer `id` was not recorded after all.
    pub(crate) fn late_batch_failed(&self, id: u64, mark: u64) {
        let mut state = self.lock();
        state.owed.retain(|owed| (owed.0, owed.1) != (id, mark));
        self.moved.notify_all();
    }

    /// The copy back of everything up to `through`, of `bytes`, recorded and committed.
    pub(crate) fn flush_recorded(&self, bytes: u64) {
        self.counts.flushes.fetch_add(1, Ordering::Relaxed);
        self.counts.flushed_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.charge(&mut self.lock(), self.by_gpu(bytes));
    }

    /// The copy back was not made after all.
    pub(crate) fn flush_failed(&self) {
        self.lock().flushing = 0;
        self.moved.notify_all();
    }

    /// That copy back, `mark` of [`before_flush`](Self::before_flush), completed: the records up
    /// to `through` are in the pages.
    pub(crate) fn flushed(&self, mark: u64, through: u64) {
        let mut state = self.lock();
        if state.flushing == mark {
            state.flushing = 0;
        }
        state.flushed_to = state.flushed_to.max(through);
        let (gone, kept): (Vec<_>, Vec<_>) = (state.done.iter())
            .partition(|r| r.seq <= through && !state.kept.contains(&r.seq));
        state.done = kept;
        if let Some(mark) = pages() {
            let mut list: Vec<u64> =
                gone.iter().flat_map(|record| self.layout.pages_of(record.area)).collect();
            list.sort_unstable();
            list.dedup();
            let still: Vec<u64> = (state.done.iter())
                .flat_map(|record| self.layout.pages_of(record.area))
                .collect();
            list.retain(|page| !still.contains(page));
            if !list.is_empty() {
                let came = mark.hold(&list, false);
                self.note_came(&mut state, came);
                state.armed.clear();
            }
        }
        self.moved.notify_all();
        self.settle_pending(&state);
    }

    /// A probe: every held page armed, so the write that started it names its page.
    fn probe(&self) {
        let mut state = self.lock();
        if !state.tracked || state.closed {
            return;
        }
        state.probing += 1;
        state.probed_at = Some(Instant::now());
        self.counts.probes.fetch_add(1, Ordering::Relaxed);
        if let Some(mark) = pages() {
            // A refused page stays held, read-only: the write in flight reruns, and names it.
            let refused = mark.probe(&self.all_pages());
            self.note_refused(&refused);
        }
    }

    /// Everything done into the pages and the markers off: it goes on as `surface_lazy_present`
    /// alone, what is running copied back by the clock.
    pub(crate) fn abandon(&self) {
        let mut state = self.lock();
        self.sync_done(&mut state, SyncBy::Unmap);
        self.close(&mut state, true);
    }

    fn close(&self, state: &mut State, untrack: bool) {
        state.closed = true;
        if state.tracked {
            state.tracked = false;
            if let (true, Some(mark)) = (untrack, pages()) {
                mark.untrack(self.layout.first_page());
            }
            let me = std::ptr::from_ref(self);
            all().write().unwrap().retain(|other| !std::ptr::eq(Arc::as_ptr(other), me));
        }
        state.done.clear();
        state.snapshots.clear();
        state.held_snapshots.clear();
        state.held_guest = None;
        state.late_waiters.clear();
        state.frozen.clear();
        self.moved.notify_all();
        if self.counts.defers.load(Ordering::Relaxed) + self.counts.traps.load(Ordering::Relaxed) > 0 {
            let mut ended = ended().lock().unwrap_or_else(|e| e.into_inner());
            if ended.len() < ENDED_KEPT {
                ended.push(self.line("closed", state));
            }
        }
    }

    /// Before an unmap: whether it may go on. Everything done goes to the pages while they are
    /// still the guest's, and what the pending writes hold goes, so the surface's references fall;
    /// a surface with work running stays busy.
    fn unmapping(&self) -> bool {
        let mut state = self.lock();
        self.sync_done(&mut state, SyncBy::Unmap);
        if !state.running.is_empty() || state.flushing != 0 || !state.owed.is_empty() {
            return false;
        }
        state.open.clear();
        self.settle_pending(&state);
        true
    }

    /// Whether writes are pending in records yet: the texture's image must live on.
    fn has_records(&self, state: &State) -> bool {
        !(state.open.is_empty() && state.running.is_empty() && state.done.is_empty())
    }

    /// What the plain path's [`Lazy`] holds of this: the bounding rectangle of what ran.
    fn settle_pending(&self, state: &State) {
        let Some(lazy) = self.lazy.upgrade() else {
            return;
        };
        let mut settled = None;
        for record in state.running.iter().chain(&state.done) {
            settled = Some(match settled {
                Some(area) => bounding(Some(area), Some(record.area)).unwrap_or(area),
                None => record.area,
            });
        }
        lazy.settled_coherently(settled, self.has_records(state));
    }

    pub(crate) fn copied_in(&self, texels: u64) {
        self.counts.copy_ins.fetch_add(1, Ordering::Relaxed);
        let bytes = texels * self.layout.texel;
        self.counts.copy_in_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.charge(&mut self.lock(), self.by_gpu(bytes));
    }

    /// A present: whether the display may sample the image instead of the pages.
    pub(crate) fn presented(&self) -> bool {
        self.counts.presents.fetch_add(1, Ordering::Relaxed);
        let state = self.lock();
        state.tracked
            && !state.closed
            && state.eager_until.is_none_or(|until| Instant::now() >= until)
            && crate::live::on(DISPLAY, true)
    }

    fn timed(&self, ns: u64) {
        self.counts.trap_ns.fetch_add(ns, Ordering::Relaxed);
        self.counts.timed.fetch_add(1, Ordering::Relaxed);
        self.counts.trap_ns_max.fetch_max(ns, Ordering::Relaxed);
        let mut state = self.lock();
        let synced = std::mem::take(&mut state.synced_ns);
        self.charge(&mut state, ns.saturating_sub(synced));
    }

    fn line(&self, label: &str, state: &State) -> String {
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        let c = &self.counts;
        let by_gpu = |bytes: u64| self.by_gpu(bytes) as f64;
        let presents = read(&c.presents).max(1) as f64;
        let trap = read(&c.trap_ns) as f64;
        let sync = read(&c.sync_ns) as f64;
        let detect = (read(&c.arm_ns) as f64 + (trap - sync).max(0.0)) / presents;
        let sync = sync / presents;
        let fetch = by_gpu(read(&c.copy_in_bytes) + read(&c.flushed_bytes)) / presents;
        let eager = by_gpu(read(&c.deferred_bytes)) / presents;
        let total = detect + sync + fetch;
        let seconds = self.made.elapsed().as_secs_f64().max(0.001);
        format!(
            "{{\"label\":\"{label}\",\"at\":\"{:#x}\",\"w\":{},\"h\":{},\"tracked\":{},\"closed\":{},\
             \"presents\":{},\"defers\":{},\"traps\":{},\"writes\":{},\"unique_pages\":{},\
             \"traps_per_s\":{:.2},\"regions\":{},\"bytes_detiled\":{},\"sync_ns\":{},\
             \"copy_ns\":{},\"track_ns\":{},\"sync_by\":{{{}}},\"spent_ns\":{},\"saved_ns\":{},\
             \"trap_ns\":{},\"trap_ns_max\":{},\"resumes\":{},\"arm_ns\":{},\"arms\":{},\
             \"hold_ns\":{},\"demotions\":{},\"eager_frames\":{},\"merges\":{},\"came\":{},\
             \"refused_reads\":{},\"probes\":{},\"flushes\":{},\"flushed_bytes\":{},\"copy_ins\":{},\"copy_in_bytes\":{},\
             \"overwrite_risk\":{},\"sync_errors\":{},\"late_copies\":{},\"late_busy\":{},\
             \"late_compares\":{},\"late_compare_ns\":{},\"late_compare_ns_max\":{},\
             \"late_beside\":{},\"risk_by\":[{}],\"pending_done\":{},\"open_pages\":{},\
             \"per_present_ns\":{{\"detect\":{detect:.0},\"sync\":{sync:.0},\"fetch\":{fetch:.0},\
             \"total\":{total:.0},\"eager_would\":{eager:.0}}},\"pays\":{}}}\n",
            self.layout.first_page(),
            self.layout.width,
            self.layout.height,
            state.tracked,
            state.closed,
            read(&c.presents),
            read(&c.defers),
            read(&c.traps),
            read(&c.writes),
            read(&c.unique_pages),
            read(&c.traps) as f64 / seconds,
            read(&c.regions),
            read(&c.bytes_detiled),
            read(&c.sync_ns),
            read(&c.copy_ns),
            read(&c.track_ns),
            (SYNC_BY.iter().zip(&c.sync_by))
                .map(|(by, count)| format!("\"{by}\":{}", read(count)))
                .collect::<Vec<_>>()
                .join(","),
            read(&c.spent_ns),
            read(&c.saved_ns),
            read(&c.trap_ns),
            read(&c.trap_ns_max),
            read(&c.timed),
            read(&c.arm_ns),
            read(&c.arms),
            read(&c.hold_ns),
            read(&c.demotions),
            read(&c.eager),
            read(&c.merges),
            read(&c.came),
            read(&c.refused_reads),
            read(&c.probes),
            read(&c.flushes),
            read(&c.flushed_bytes),
            read(&c.copy_ins),
            read(&c.copy_in_bytes),
            read(&c.overwrite_risk),
            read(&c.sync_errors),
            read(&c.late_copies),
            read(&c.late_busy),
            read(&c.late_compares),
            read(&c.late_compare_ns),
            read(&c.late_compare_ns_max),
            read(&c.late_beside),
            c.risk_by.iter().map(|n| read(n).to_string()).collect::<Vec<_>>().join(","),
            state.done.len(),
            state.snapshots.len(),
            read(&c.spent_ns) < read(&c.saved_ns),
        )
    }
}

fn find(addr: u64) -> Option<Arc<Coherent>> {
    (all().read().unwrap().iter()).find(|one| one.range().contains(&addr)).cloned()
}

fn tracked() -> Vec<Arc<Coherent>> {
    all().read().unwrap().clone()
}

/// The guest touched the page at `addr`, of a surface's mapping: answered once its bytes are
/// current. A write leaves it open.
pub fn fault(addr: u64, write: bool) {
    let page = addr & !(PAGE - 1);
    match find(addr) {
        Some(surface) => surface.fault(page, write),
        None => {
            count(Fallback::OrphanFault);
            if let Some(mark) = pages() {
                mark.untrack(addr);
            }
        }
    }
}

/// A host outside any command buffer is about to read the bytes `bytes` of the library's mapping
/// of a surface (Reims' video encoder, scaler, JPEG and the like read them so): each trapping
/// surface over them brings them up to date first. Call it before the read, with no lock a GPU
/// completion needs.
pub fn host_reads(bytes: Range<u64>) {
    count(Fallback::HostRead);
    for surface in over(&bytes) {
        surface.host_reads();
    }
}

/// A host outside any command buffer is about to write the bytes `bytes` (Reims' video decoder,
/// scaler, JPEG): each trapping surface over them takes it as a CPU write of the whole surface, so
/// the next command that uses its image copies the bytes in. Call it before the write.
pub fn host_writes(bytes: Range<u64>) {
    count(Fallback::HostWrite);
    for surface in over(&bytes) {
        surface.host_writes();
    }
}

/// The tracked surfaces whose pages meet `bytes`.
fn over(bytes: &Range<u64>) -> Vec<Arc<Coherent>> {
    if !surfaces_tracked() {
        return Vec::new();
    }
    let meets = |s: &&Arc<Coherent>| s.range().start < bytes.end && bytes.start < s.range().end;
    all().read().unwrap().iter().filter(meets).cloned().collect()
}

/// From a stop at `addr` to the access's rerun.
pub fn timed(addr: u64, ns: u64) {
    if let Some(surface) = find(addr) {
        surface.timed(ns);
    }
}

/// A write hit a held page no one named: every held page armed, to name it.
pub fn probe() {
    for surface in tracked() {
        surface.probe();
    }
}

/// Everything back in its pages and untracked: the markers are about to go.
pub fn abandon() {
    for surface in tracked() {
        surface.abandon();
    }
}

/// The guest resets: every surface goes, nothing written. The vCPUs are stopped.
pub fn reset() {
    for surface in tracked() {
        let mut state = surface.lock();
        surface.close(&mut state, false);
        state.running.clear();
        state.open.clear();
        surface.settle_pending(&state);
    }
}

/// Before an unmap of the surface over `bytes`: whether it may go on (the module docs).
pub fn unmapping(bytes: Range<u64>) -> bool {
    tracked().iter().filter(|s| s.range().start < bytes.end && bytes.start < s.range().end).all(|s| s.unmapping())
}

/// The surface over `bytes` was unmapped: QEMU already dropped the marks.
pub fn unmapped(bytes: Range<u64>) {
    for surface in tracked() {
        if surface.range().start < bytes.end && bytes.start < surface.range().end {
            let mut state = surface.lock();
            surface.close(&mut state, false);
        }
    }
}

/// Whether any surface is tracked, one lock: while none is, a completion does nothing here.
pub(crate) fn surfaces_tracked() -> bool {
    !all().read().unwrap().is_empty()
}

/// Whether a tracked surface holds writes of a command buffer not completed yet, open or running,
/// which its pages show only once that completion arms them: a signal submitted now is seen at
/// its completion turn alone (`event_timeline.rs`). Called by a submission, under the scheduler's
/// lock: it waits for no lock, and a lock another thread holds answers yes.
pub(crate) fn unarmed() -> bool {
    let Ok(all) = all().try_read() else {
        return true;
    };
    let holds = |state: &State| {
        state.tracked && !state.closed && !(state.open.is_empty() && state.running.is_empty())
    };
    all.iter().any(|surface| match surface.state.try_lock() {
        Ok(state) => holds(&state),
        Err(std::sync::TryLockError::Poisoned(state)) => holds(&state.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => true,
    })
}

/// One line a surface: what [`Coherent::line`] says, under `label`. A surface that went comes once.
pub fn report(label: &str) -> String {
    let ended: String = std::mem::take(&mut *ended().lock().unwrap_or_else(|e| e.into_inner())).concat();
    let surfaces = tracked();
    let mut lines = String::new();
    // The process's counts first, where any surface traps or went: a surface's line stays last.
    if !ended.is_empty() || !surfaces.is_empty() {
        lines.push_str(&process_line(label));
    }
    lines.push_str(&ended);
    for surface in surfaces {
        lines.push_str(&surface.line(label, &surface.lock()));
    }
    lines
}

/// [`report`]'s line of the process's counts: [`fallback_counts`]' silent fallbacks, and the
/// late copies in's compares (count, ns in all, ns at most).
fn process_line(label: &str) -> String {
    let c = fallback_counts();
    let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
    format!(
        "{{\"process\":\"{label}\",\"late_copies_in\":{},\"late_copies_in_busy\":{},\
         \"late_compares\":{},\"late_compare_ns\":{},\"late_compare_ns_max\":{},\
         \"late_beside\":{},\"late_beside_unplanned\":{},\"late_beside_held\":{},\
         \"late_beside_uncommitted\":{},\"plan_syncs\":{},\"plan_copies_back\":{},\
         \"plan_left\":{},\"plan_left_planned\":{},\
         \"plan_owed_copies_in\":{},\"flushes_held_back\":{},\
         \"signals_behind_arm\":{},\"met_untracked\":{},\"flush_nothing_left\":{},\
         \"host_reads\":{},\"host_reads_synced\":{},\"host_writes\":{},\"host_writes_opened\":{},\
         \"demotions\":{},\"closed_by_overlap\":{},\"closed_by_marks\":{},\"retired_dead\":{},\
         \"orphan_faults\":{},\"defer_refused_closed\":{},\"defer_refused_eager\":{},\
         \"defer_refused_wrote\":{}}}\n",
        c.late_copies_in,
        c.late_copies_in_busy,
        read(&LATE_COMPARES),
        read(&LATE_COMPARE_NS),
        read(&LATE_COMPARE_NS_MAX),
        c.late_beside,
        c.late_beside_unplanned,
        c.late_beside_held,
        c.late_beside_uncommitted,
        c.plan_syncs,
        c.plan_copies_back,
        c.plan_left,
        c.plan_left_planned,
        c.plan_owed_copies_in,
        c.flushes_held_back,
        c.signals_behind_arm,
        c.met_untracked,
        c.flush_nothing_left,
        c.host_reads,
        c.host_reads_synced,
        c.host_writes,
        c.host_writes_opened,
        c.demotions,
        c.closed_by_overlap,
        c.closed_by_marks,
        c.retired_dead,
        c.orphan_faults,
        c.defer_refused_closed,
        c.defer_refused_eager,
        c.defer_refused_wrote,
    )
}
