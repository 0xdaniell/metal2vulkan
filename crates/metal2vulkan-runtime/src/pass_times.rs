//! LOCAL (Atlas) diagnostic: the pass timer, `M2V_PASS_TIMES=<dir>`. GPU timestamps around each
//! unit of GPU work the runtime records, read once its command buffer completed, one CSV line per
//! unit appended to `<dir>/passes-<pid>.csv`. Default off; the whole module can be dropped with its
//! hooks (each marked `LOCAL (Atlas) diagnostic`).
//!
//! - **The switch** is read once. Unset (or empty), nothing changes: no query pool, no command,
//!   no line; each hook is one check of a `OnceLock`.
//! - **The window.** Set, a command buffer is captured only where the file `<dir>/on` exists, or
//!   the live switch `pass_times` is on (`live.rs`: `pass_times=1` in the file `M2V_LIVE` names,
//!   which it re-reads at most once a second), as the runtime begins recording it (its first
//!   encoder's opening, or its first `VkCommandBuffer` handed out): checked once per command
//!   buffer. `touch <dir>/on` (or `pass_times=1`) opens a window, `rm` (or `pass_times=0`) closes
//!   it; the first command buffer begun after the close flushes the lines held.
//! - **Where the timestamps go.** Every routed command passes the recorder's entry points
//!   (`recorder/thunks.rs`), whatever the runtime records it from (an encoder, its own kernels, a
//!   pass's steps, a commit's work, the lowering thread), so the units are cut there, on each
//!   `VkCommandBuffer` the captured command buffer handed out: a render pass instance
//!   (`vkCmdBeginRenderPass` to `vkCmdEndRenderPass`, each instance of a split pass its own); a run
//!   of dispatches; a run of transfer commands (copies, blits, clears, fills, updates, query result
//!   copies). A run goes on while the commands are of its class and its label (below) and the
//!   barriers and binds between are part of it; another unit, or the `VkCommandBuffer`'s end, ends
//!   it. Each unit writes a `vkCmdWriteTimestamp` at `ALL_COMMANDS` before its first command and
//!   after its last, into two queries of a block of the diagnostic's own pools ([`BLOCK`] queries,
//!   [`POOL_BLOCKS`] blocks a pool), each block reset on the host as a command buffer takes it
//!   (`hostQueryReset`, which every device the runtime made enables), else by a
//!   `vkCmdResetQueryPool` before the unit's start. The scheduler's own command buffers of
//!   barriers (and the runtime's GPU-time timestamps) are no unit.
//! - **Labels**, all known where the unit is recorded:
//!   - `kind`: `render-pass` (an instance of a render encoder's pass: inline first, inline after a
//!     split, or in secondaries; `render/inline_first.rs`, `inline_splits.rs`, `pass_steps.rs`),
//!     `render-pass-resolve` (the pass's instance of no draws that resolves it), `pass:<site>`
//!     (another render pass the runtime records, at the place it began it where that goes through
//!     the device's `Vk` door, else where its `VkRenderPass` was made); `guest-<encoder>` (a
//!     command of the program's encoder: `EncoderCore::command_*`, a pending dispatch), suffixed
//!     with its class where that is not the encoder's own (`guest-blit:compute`); else
//!     `internal:<site>/<command>`, the place that recorded its first command where it went
//!     through the device's `Vk` door (`device/functions.rs`), else the command alone.
//!   - `cb_label`: the command queue's label (no program's label reaches the runtime: Metal's
//!     `label` of a command buffer and of an encoder are not part of Reims's guest protocol, and
//!     the runtime keeps neither). `encoder_label`: the encoder's kind and place in its command
//!     buffer (`render#3`), for the `VkCommandBuffer`s handed out while it was the last opened.
//!   - `attachments`, for a render pass instance: each attachment's role in subpass 0
//!     (`c0`, `r0`, `ds`, `dsr`, `in0`), format, extent, samples, load/store ops (the stencil's
//!     too), `memoryless` where its image is a transient attachment, and `@` its image's purpose
//!     (`image_log.rs`: the program's call that made it, else the place inside the runtime).
//!   - `split`, for a render encoder's instance: `i/n` among the encoder's instances, the split
//!     cause that began it (`work_counts::Split`; `first` for the first, `run` past the causes
//!     counted), how it records (`inline`, `inline-split`, `secondary`), and for the first, why
//!     the pass's first instance did not record inline (`work_counts::NotInline`).
//!   - `draws`: the draws of a render pass instance (its secondaries' too), the dispatches of a
//!     run of them, the commands of a run of transfers.
//! - **Read as it completed**, in the completion turn after its GPU times (`completion.rs`):
//!   `vkGetQueryPoolResults` per block, without waiting, a unit whose timestamps are not both
//!   available (a command buffer that failed or never ran) has no `gpu_ns`. `host_ns` is the
//!   unit's start on the host's clock (`CLOCK_MONOTONIC_RAW`): placed by the calibration pair the
//!   command buffer's GPU times took where the device has one, else from its placed GPU start.
//!   The lines are held and appended every [`FLUSH_LINES`] lines or [`FLUSH_AFTER`] at the next
//!   completion, as a window closes, and as the device drops.

use crate::command_buffer::CommandBuffer;
use crate::exit_guard::{self, Call};
use crate::gpu_time::{GpuClock, Pair};
use crate::image_log::{self, PassLabel};
use crate::used_resources::EncoderKind;
use crate::work_counts::{NotInline, Split};
use crate::{CommandQueue, Device};
use ash::vk;
use ash::vk::Handle;
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::Location;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

/// Queries of a block a command buffer takes at once: 32 units.
const BLOCK: u32 = 64;

/// Blocks of a query pool.
const POOL_BLOCKS: u32 = 64;

/// Lines held before they are appended.
const FLUSH_LINES: usize = 256;

/// Time after which the next completion appends the lines held.
const FLUSH_AFTER: Duration = Duration::from_millis(500);

/// The CSV's columns, its first line.
const HEADER: &str =
    "host_ns,cb_seq,unit_seq,kind,cb_label,encoder_label,attachments,split,draws,gpu_ns\n";

/// The directory `M2V_PASS_TIMES` names: read once.
fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var_os("M2V_PASS_TIMES")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    })
    .as_deref()
}

/// Whether the pass timer is on.
#[inline]
pub(crate) fn on() -> bool {
    dir().is_some()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The captures alive: the entry points do nothing more while there is none.
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// The next captured command buffer's number.
static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Each `VkCommandBuffer` a captured command buffer handed out, to its capture.
static RAWS: LazyLock<Mutex<HashMap<u64, Weak<Capture>>>> = LazyLock::new(Mutex::default);

/// Each captured command buffer, by its address, to its capture.
static BY_KEY: LazyLock<Mutex<HashMap<usize, Weak<Capture>>>> = LazyLock::new(Mutex::default);

/// What the code recording a unit says it is, on its thread ([`scope`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tag {
    /// A command of the program's encoder.
    Guest,
    /// A render pass instance of a render encoder's pass, begun at the given place.
    Pass(PassAt),
}

/// Where a render encoder's pass instance began.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassAt {
    /// Its first instance, inline (`render/inline_first.rs`).
    Inline,
    /// An instance after a split, inline (`render/inline_splits.rs`).
    InlineSplit,
    /// An instance whose draws a secondary holds (`render/pass_steps.rs`).
    Instance,
    /// The instance of no draws that resolves the pass (`render/pass_steps.rs`).
    Resolve,
}

thread_local! {
    /// A copy's description for the unit it opens (`hook!`'s copies), taken by [`work`].
    static COPY_NOTE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// LOCAL (Atlas) diagnostic: the compute pipeline last bound on this thread, for a dispatch's note.
    pub(crate) static LAST_COMPUTE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SCOPE: Cell<Option<Tag>> = const { Cell::new(None) };
    static SITE: Cell<Option<&'static Location<'static>>> = const { Cell::new(None) };
}

/// A tag set on this thread until dropped ([`scope`]).
pub(crate) struct Scope(Option<Option<Tag>>);

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            SCOPE.with(|scope| scope.set(previous));
        }
    }
}

/// Tag what this thread records with `tag` until the scope drops: the innermost holds.
pub(crate) fn scope(tag: Tag) -> Scope {
    if !on() {
        return Scope(None);
    }
    Scope(Some(SCOPE.with(|scope| scope.replace(Some(tag)))))
}

/// The place `at` records the next command on this thread (`Vk`'s commands,
/// `device/functions.rs`); the command's entry point takes it.
#[inline]
pub(crate) fn site(at: &'static Location<'static>) {
    if on() {
        SITE.with(|site| site.set(Some(at)));
    }
}

/// A unit's class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Pass,
    Compute,
    Transfer,
    /// One draw, where the capture times draws (`pass_draws`).
    Draw,
}

/// A slot's own timestamp commands (`recorder/thunks.rs`), which the units record through: into a
/// deferred command buffer's log as any command, else the driver's.
#[derive(Clone, Copy)]
pub(crate) struct Stamps {
    pub(crate) write:
        unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineStageFlags, vk::QueryPool, u32),
    pub(crate) reset: unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, u32),
}

/// A block of queries.
#[derive(Clone, Copy)]
struct Block {
    pool: vk::QueryPool,
    first: u32,
}

#[derive(Default)]
struct Blocks {
    pools: Vec<vk::QueryPool>,
    free: Vec<Block>,
    /// The device refused a pool: no more are asked for.
    refused: bool,
}

/// The lines held, and where they go.
struct Out {
    path: PathBuf,
    file: Option<std::fs::File>,
    held: String,
    lines: usize,
    flushed: Instant,
}

impl Out {
    fn flush(&mut self) {
        self.flushed = Instant::now();
        if self.held.is_empty() {
            return;
        }
        if self.file.is_none() {
            let opened = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path);
            match opened {
                Ok(mut file) => {
                    if file.metadata().map(|m| m.len() == 0).unwrap_or(false) {
                        let _ = file.write_all(HEADER.as_bytes());
                    }
                    self.file = Some(file);
                }
                Err(error) => {
                    eprintln!(
                        "metal2vulkan: M2V_PASS_TIMES: cannot open {:?}: {error}",
                        self.path
                    );
                    self.held.clear();
                    self.lines = 0;
                    return;
                }
            }
        }
        if let Some(file) = self.file.as_mut() {
            let _ = file.write_all(self.held.as_bytes());
        }
        self.held.clear();
        self.lines = 0;
    }
}

/// A device's pass timer: its query pools and its lines (`DeviceShared::pass_times`).
pub(crate) struct DeviceTimes {
    host_reset: bool,
    blocks: Mutex<Blocks>,
    out: Mutex<Out>,
}

impl DeviceTimes {
    /// The pass timer of a device whose queue family writes timestamps where `timestamps`, which
    /// resets queries on the host where `host_reset`: `None` while the switch is off.
    pub(crate) fn new(timestamps: bool, host_reset: bool) -> Option<Arc<DeviceTimes>> {
        let dir = dir()?;
        if !timestamps {
            eprintln!("metal2vulkan: M2V_PASS_TIMES: the device's queue writes no timestamps");
            return None;
        }
        let path = dir.join(format!("passes-{}.csv", std::process::id()));
        Some(Arc::new(DeviceTimes {
            host_reset,
            blocks: Mutex::default(),
            out: Mutex::new(Out {
                path,
                file: None,
                held: String::new(),
                lines: 0,
                flushed: Instant::now(),
            }),
        }))
    }

    /// A block of queries, reset: a free one, else one of a pool made now; `None` once the device
    /// refused a pool.
    ///
    /// # Safety
    ///
    /// `device` is the live device of this timer.
    unsafe fn take(&self, device: &ash::Device) -> Option<Block> {
        let mut blocks = lock(&self.blocks);
        let block = match blocks.free.pop() {
            Some(block) => block,
            None => {
                if blocks.refused {
                    return None;
                }
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(BLOCK * POOL_BLOCKS);
                // SAFETY: the caller's; `info` is valid.
                let made = unsafe { device.create_query_pool(&info, None) };
                exit_guard::called(Call::CreateQueryPool);
                let Ok(pool) = made else {
                    blocks.refused = true;
                    eprintln!("metal2vulkan: M2V_PASS_TIMES: the device refused a query pool");
                    return None;
                };
                blocks.pools.push(pool);
                let rest = (1..POOL_BLOCKS).rev().map(|i| Block {
                    pool,
                    first: i * BLOCK,
                });
                blocks.free.extend(rest);
                Block { pool, first: 0 }
            }
        };
        drop(blocks);
        if self.host_reset {
            // SAFETY: the device enables `hostQueryReset`; the block is free: its last holder's
            // work completed, or never ran, and nothing else uses it.
            unsafe { device.reset_query_pool(block.pool, block.first, BLOCK) };
            exit_guard::called(Call::ResetQueryPool);
        }
        Some(block)
    }

    fn give_back(&self, blocks: Vec<Block>) {
        if !blocks.is_empty() {
            lock(&self.blocks).free.extend(blocks);
        }
    }

    fn append(&self, text: &str, lines: usize) {
        let mut out = lock(&self.out);
        out.held.push_str(text);
        out.lines += lines;
        if out.lines >= FLUSH_LINES || out.flushed.elapsed() >= FLUSH_AFTER {
            out.flush();
        }
    }

    /// Append the lines held.
    pub(crate) fn flush(&self) {
        lock(&self.out).flush();
    }

    /// Release the pools, at the device's teardown, its lines appended first.
    ///
    /// # Safety
    ///
    /// `device` is the live device of this timer, and none of its command buffers is pending.
    pub(crate) unsafe fn release(&self, device: &ash::Device) {
        self.flush();
        let pools = {
            let mut blocks = lock(&self.blocks);
            blocks.free.clear();
            blocks.refused = true;
            std::mem::take(&mut blocks.pools)
        };
        for pool in pools {
            // SAFETY: the caller's.
            unsafe { crate::release::object(device, pool) };
        }
    }
}

impl Drop for DeviceTimes {
    fn drop(&mut self) {
        self.flush();
    }
}

/// A command buffer's capture, its state's (`State::pass_times`): undecided until it begins
/// recording, then captured or not.
#[derive(Default)]
pub(crate) struct CbSlot {
    decided: bool,
    capture: Option<Arc<Capture>>,
}

impl CbSlot {
    /// Its capture, taken to be read.
    pub(crate) fn take(&mut self) -> Option<Arc<Capture>> {
        self.capture.take()
    }
}

/// What an encoder of a captured command buffer told.
struct EncoderNote {
    kind: EncoderKind,
    causes: Vec<Split>,
    not_inline: Option<NotInline>,
}

/// A `VkCommandBuffer` of a captured command buffer.
#[derive(Default)]
struct RawState {
    /// The encoder last opened as it was handed out.
    encoder: Option<u32>,
    /// Its unit open.
    open: Option<usize>,
    /// A secondary's draws not yet in a unit.
    pending_draws: u32,
    /// The render pass instance that executed it, a secondary.
    parent: Option<usize>,
    /// Its draw unit open, where the capture times draws.
    draw_open: Option<usize>,
    /// The graphics pipeline last bound, and the first scissor last set (x, y, w, h).
    pipeline: u64,
    scissor: Option<[i64; 4]>,
}

/// A unit of work.
struct Unit {
    class: Class,
    tag: Option<Tag>,
    site: Option<&'static Location<'static>>,
    command: &'static str,
    encoder: Option<u32>,
    label: Option<PassLabel>,
    count: u32,
    /// Its block's index in the capture's and its start query's offset in it.
    block: usize,
    offset: u32,
    /// A draw unit's description, the `VkCommandBuffer` it was recorded on, and the unit open
    /// there as it was recorded.
    note: Option<String>,
    raw: u64,
    parent: Option<usize>,
}

#[derive(Default)]
struct CaptureState {
    units: Vec<Unit>,
    blocks: Vec<Block>,
    used: u32,
    out_of_queries: bool,
    encoders: Vec<EncoderNote>,
    current: Option<u32>,
    raws: HashMap<u64, RawState>,
}

/// A captured command buffer.
pub(crate) struct Capture {
    times: Arc<DeviceTimes>,
    device: Device,
    seq: u64,
    key: usize,
    queue_label: String,
    /// Whether each draw is its own unit too (the live switch `pass_draws`, read as it began).
    draws: bool,
    state: Mutex<CaptureState>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        let me: *const Capture = self;
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut raws = lock(&RAWS);
            for raw in state.raws.keys() {
                if raws.get(raw).is_some_and(|w| std::ptr::eq(w.as_ptr(), me)) {
                    raws.remove(raw);
                }
            }
        }
        {
            let mut keys = lock(&BY_KEY);
            if keys
                .get(&self.key)
                .is_some_and(|w| std::ptr::eq(w.as_ptr(), me))
            {
                keys.remove(&self.key);
            }
        }
        self.times.give_back(std::mem::take(&mut state.blocks));
        LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

impl CaptureState {
    /// Two queries for a unit: its block's index and the start's offset.
    fn queries(&mut self, capture: &Capture) -> Option<(usize, u32)> {
        if self.out_of_queries {
            return None;
        }
        if self.blocks.is_empty() || self.used + 2 > BLOCK {
            let device = capture.device.shared().vk();
            // SAFETY: the capture's device is live.
            match unsafe { capture.times.take(device) } {
                Some(block) => {
                    self.blocks.push(block);
                    self.used = 0;
                }
                None => {
                    self.out_of_queries = true;
                    return None;
                }
            }
        }
        let offset = self.used;
        self.used += 2;
        Some((self.blocks.len() - 1, offset))
    }
}

/// Begin `slot`'s capture where it is undecided: a capture where the device's timer is on and
/// `<dir>/on` exists.
fn decide<'a>(
    slot: &'a mut CbSlot,
    device: &Device,
    queue: &CommandQueue,
    key: usize,
) -> Option<&'a Arc<Capture>> {
    if !slot.decided {
        slot.decided = true;
        slot.capture = start(device, queue, key);
    }
    slot.capture.as_ref()
}

fn start(device: &Device, queue: &CommandQueue, key: usize) -> Option<Arc<Capture>> {
    let times = device.shared().pass_times.as_ref()?;
    let dir = dir()?;
    // The window: `<dir>/on`, or the live switch `pass_times=1` (`live.rs`, `M2V_LIVE`).
    if !dir.join("on").exists() && !crate::live::on("pass_times", false) {
        times.flush();
        return None;
    }
    let label = queue.label().unwrap_or_else(|| "-".to_owned());
    let capture = Arc::new(Capture {
        times: Arc::clone(times),
        device: device.clone(),
        seq: NEXT_SEQ.fetch_add(1, Ordering::Relaxed),
        key,
        queue_label: label.replace(',', ";"),
        draws: times.host_reset && crate::live::on("pass_draws", false),
        state: Mutex::default(),
    });
    LIVE.fetch_add(1, Ordering::Relaxed);
    lock(&BY_KEY).insert(key, Arc::downgrade(&capture));
    Some(capture)
}

/// An encoder of `kind` opens on the command buffer at `key` of `device` and `queue`, whose capture
/// `slot` holds (`EncoderCore::open`): `VkCommandBuffer`s handed out from now on are its.
pub(crate) fn encoder_opened(
    device: &Device,
    queue: &CommandQueue,
    key: usize,
    slot: &mut CbSlot,
    kind: EncoderKind,
) {
    if !on() {
        return;
    }
    let Some(capture) = decide(slot, device, queue, key) else {
        return;
    };
    let mut state = lock(&capture.state);
    state.current = Some(state.encoders.len() as u32);
    state.encoders.push(EncoderNote {
        kind,
        causes: Vec::new(),
        not_inline: None,
    });
}

/// The command buffer at `key` of `device` and `queue`, whose capture `slot` holds, handed out
/// `raw` (`CommandBufferShared::allocate_deferred` and kin).
pub(crate) fn handed_out(
    device: &Device,
    queue: &CommandQueue,
    key: usize,
    slot: &mut CbSlot,
    raw: vk::CommandBuffer,
) {
    if !on() {
        return;
    }
    let Some(capture) = decide(slot, device, queue, key) else {
        // A handle a capture still alive handed out before goes to no capture now.
        if LIVE.load(Ordering::Relaxed) > 0 {
            lock(&RAWS).remove(&raw.as_raw());
        }
        return;
    };
    {
        let mut state = lock(&capture.state);
        let encoder = state.current;
        state.raws.insert(
            raw.as_raw(),
            RawState {
                encoder,
                ..RawState::default()
            },
        );
    }
    lock(&RAWS).insert(raw.as_raw(), Arc::downgrade(capture));
}

/// The capture of the command buffer at `key`.
fn by_key(key: usize) -> Option<Arc<Capture>> {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    lock(&BY_KEY).get(&key)?.upgrade()
}

/// A render encoder of `command_buffer` split its pass for `cause` (`render.rs`).
pub(crate) fn note_split(command_buffer: &CommandBuffer, cause: Split) {
    if !on() {
        return;
    }
    let Some(capture) = by_key(command_buffer.pass_times_key()) else {
        return;
    };
    let mut state = lock(&capture.state);
    if let Some(at) = state.current {
        if let Some(note) = state.encoders.get_mut(at as usize) {
            note.causes.push(cause);
        }
    }
}

/// A render encoder of `command_buffer` did not record its pass's first instance inline, for
/// `why` (`render.rs`, `render/inline_first.rs`).
pub(crate) fn note_not_inline(command_buffer: &CommandBuffer, why: NotInline) {
    if !on() {
        return;
    }
    let Some(capture) = by_key(command_buffer.pass_times_key()) else {
        return;
    };
    let mut state = lock(&capture.state);
    if let Some(at) = state.current {
        if let Some(note) = state.encoders.get_mut(at as usize) {
            note.not_inline.get_or_insert(why);
        }
    }
}

/// The capture `raw` was handed out by.
fn capture_of(raw: vk::CommandBuffer) -> Option<Arc<Capture>> {
    lock(&RAWS).get(&raw.as_raw())?.upgrade()
}

/// Open a unit on `cb`: its start written.
///
/// # Safety
///
/// `cb` is recording outside a render pass instance, by the caller alone; `st` are its slot's.
unsafe fn open(
    st: Stamps,
    cb: vk::CommandBuffer,
    capture: &Capture,
    state: &mut CaptureState,
    mut unit: Unit,
) -> Option<usize> {
    let (block, offset) = state.queries(capture)?;
    let Block { pool, first } = state.blocks[block];
    // SAFETY: the caller's; the queries are the capture's, reset on the host or here.
    unsafe {
        if !capture.times.host_reset {
            (st.reset)(cb, pool, first + offset, 2);
        }
        (st.write)(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            pool,
            first + offset,
        );
    }
    unit.block = block;
    unit.offset = offset;
    state.units.push(unit);
    Some(state.units.len() - 1)
}

/// Close unit `index` on `cb`: its end written.
///
/// # Safety
///
/// As [`open`]'s.
unsafe fn close(st: Stamps, cb: vk::CommandBuffer, state: &CaptureState, index: usize) {
    let unit = &state.units[index];
    let Block { pool, first } = state.blocks[unit.block];
    // SAFETY: the caller's.
    unsafe {
        (st.write)(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            pool,
            first + unit.offset + 1,
        )
    };
}

/// Before `vkCmdBeginRenderPass` of `begin` on `cb`: the open run closed, a render pass unit
/// opened.
///
/// # Safety
///
/// As the command's: `cb` recording outside a render pass, `begin` valid; `st` are its slot's.
pub(crate) unsafe fn begin_pass(
    st: Stamps,
    cb: vk::CommandBuffer,
    begin: *const vk::RenderPassBeginInfo<'_>,
) {
    let site = SITE.with(Cell::take);
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let tag = SCOPE.with(Cell::get);
    // SAFETY: the caller's.
    let label = unsafe { begin.as_ref() }.map(|begin| {
        image_log::pass_label(
            begin.render_pass,
            begin.framebuffer,
            begin.render_area.extent,
        )
    });
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    let Some(raw) = state.raws.get_mut(&cb.as_raw()) else {
        return;
    };
    let encoder = raw.encoder;
    if let Some(open) = raw.open.take() {
        // SAFETY: the caller's.
        unsafe { close(st, cb, state, open) };
    }
    let unit = Unit {
        class: Class::Pass,
        tag,
        site,
        command: "vkCmdBeginRenderPass",
        encoder,
        label,
        count: 0,
        block: 0,
        offset: 0,
        note: None,
        raw: 0,
        parent: None,
    };
    // SAFETY: the caller's.
    let opened = unsafe { open(st, cb, &capture, state, unit) };
    if let Some(raw) = state.raws.get_mut(&cb.as_raw()) {
        raw.open = opened;
    }
}

/// After `vkCmdEndRenderPass` on `cb`: its render pass unit closed.
///
/// # Safety
///
/// As the command's; `st` are its slot's.
pub(crate) unsafe fn end_pass(st: Stamps, cb: vk::CommandBuffer) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    let Some(open) = state.raws.get_mut(&cb.as_raw()).and_then(|r| r.open.take()) else {
        return;
    };
    // SAFETY: the caller's: the pass ended.
    unsafe { close(st, cb, state, open) };
}

/// Before `vkEndCommandBuffer` of `cb`: its open unit closed.
///
/// # Safety
///
/// As the command's; `st` are its slot's.
pub(crate) unsafe fn end(st: Stamps, cb: vk::CommandBuffer) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    // SAFETY: the caller's.
    unsafe { close_draw(st, cb, state) };
    let Some(open) = state.raws.get_mut(&cb.as_raw()).and_then(|r| r.open.take()) else {
        return;
    };
    // SAFETY: the caller's.
    unsafe { close(st, cb, state, open) };
}

/// Before a dispatch or transfer `command` of `class` on `cb`: counted in the open run where it
/// is of its class and label, else the run closed and another opened.
///
/// # Safety
///
/// As the command's: `cb` recording outside a render pass instance; `st` are its slot's.
pub(crate) unsafe fn work(st: Stamps, cb: vk::CommandBuffer, class: Class, command: &'static str) {
    let site = SITE.with(Cell::take);
    // A copy's description reaches only a unit this command opens.
    let _drop_note = DropNote;
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let tag = SCOPE.with(Cell::get);
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    let Some(raw) = state.raws.get_mut(&cb.as_raw()) else {
        return;
    };
    let encoder = raw.encoder;
    // The program's own commands of its encoder's class run on whatever records them; other
    // work runs by its place.
    let kind = encoder
        .and_then(|e| state.encoders.get(e as usize))
        .map(|n| n.kind);
    let natural = tag == Some(Tag::Guest) && natural(kind, class);
    if let Some(at) = raw.open {
        let unit = &mut state.units[at];
        let same = unit.class == class
            && unit.tag == tag
            && unit.encoder == encoder
            && (natural || (unit.site == site && unit.command == command));
        // A command inside a render pass instance (none of these may be) counts in it.
        if same || unit.class == Class::Pass {
            unit.count += 1;
            return;
        }
        raw.open = None;
        // SAFETY: the caller's.
        unsafe { close(st, cb, state, at) };
    }
    let unit = Unit {
        class,
        tag,
        site,
        command,
        encoder,
        label: None,
        count: 1,
        block: 0,
        offset: 0,
        note: COPY_NOTE.with(|n| n.borrow_mut().take()),
        raw: 0,
        parent: None,
    };
    // SAFETY: the caller's.
    let opened = unsafe { open(st, cb, &capture, state, unit) };
    if let Some(raw) = state.raws.get_mut(&cb.as_raw()) {
        raw.open = opened;
    }
}

/// Clears a copy's description that no unit took.
struct DropNote;

impl Drop for DropNote {
    fn drop(&mut self) {
        COPY_NOTE.with(|n| n.borrow_mut().take());
    }
}

/// Close the draw unit open on `cb`, where one is.
///
/// # Safety
///
/// `cb` is recording, by the caller alone; `st` are its slot's.
unsafe fn close_draw(st: Stamps, cb: vk::CommandBuffer, state: &mut CaptureState) {
    if let Some(open) = state.raws.get_mut(&cb.as_raw()).and_then(|r| r.draw_open.take()) {
        // SAFETY: the caller's.
        unsafe { close(st, cb, state, open) };
    }
}

/// Before `vkCmdEndRenderPass` or `vkCmdExecuteCommands` on `cb`: its draw unit closed.
///
/// # Safety
///
/// As the command's; `st` are its slot's.
pub(crate) unsafe fn draws_end(st: Stamps, cb: vk::CommandBuffer) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let mut guard = lock(&capture.state);
    // SAFETY: the caller's.
    unsafe { close_draw(st, cb, &mut guard) };
}

/// Before `vkCmdBindPipeline` of a graphics `pipeline`, or `vkCmdSetScissor` of `scissor`, on
/// `cb`: kept for its next draws' descriptions.
pub(crate) fn draw_state(cb: vk::CommandBuffer, pipeline: Option<u64>, scissor: Option<[i64; 4]>) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    if !capture.draws {
        return;
    }
    let mut state = lock(&capture.state);
    if let Some(raw) = state.raws.get_mut(&cb.as_raw()) {
        if let Some(pipeline) = pipeline {
            raw.pipeline = pipeline;
        }
        if scissor.is_some() {
            raw.scissor = scissor;
        }
    }
}

/// Before a draw `what` of `count` vertices, indices or indirect draws and `instances` on `cb`:
/// counted as [`draw`], and where the capture times draws, its own unit opened (the last one on
/// `cb` closed).
///
/// # Safety
///
/// As the command's: `cb` recording inside a render pass instance (or a secondary of one), by the
/// caller alone; `st` are its slot's.
pub(crate) unsafe fn draw_at(st: Stamps, cb: vk::CommandBuffer, what: &'static str, count: u32, instances: u32) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    let Some(raw) = state.raws.get_mut(&cb.as_raw()) else {
        return;
    };
    match raw.open.or(raw.parent) {
        Some(at) => state.units[at].count += 1,
        None => raw.pending_draws += 1,
    }
    if !capture.draws {
        return;
    }
    let scissor = raw.scissor.map_or_else(|| "-".to_owned(), |[x, y, w, h]| format!("{x}+{y}+{w}x{h}"));
    let note = format!("{what}:{count}x{instances};pipe={:#x};sc={scissor}", raw.pipeline);
    let (encoder, parent) = (raw.encoder, raw.open);
    // SAFETY: the caller's.
    unsafe { close_draw(st, cb, state) };
    let unit = Unit {
        class: Class::Draw,
        tag: None,
        site: None,
        command: what,
        encoder,
        label: None,
        count: 1,
        block: 0,
        offset: 0,
        note: Some(note),
        raw: cb.as_raw(),
        parent,
    };
    // SAFETY: the caller's; the capture times draws only where the device resets its queries on
    // the host, so `open` records no reset inside the render pass instance.
    let opened = unsafe { open(st, cb, &capture, state, unit) };
    if let Some(raw) = state.raws.get_mut(&cb.as_raw()) {
        raw.draw_open = opened;
    }
}

/// Before a copy into `dst` (from `src`, an image or null) of `count` regions, the first of
/// `extent`: its description, for the unit it opens, where any capture is live.
pub(crate) fn copy_note(src: vk::Image, dst: vk::Image, count: u32, extent: Option<(u32, u32)>) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let (w, h) = extent.unwrap_or((0, 0));
    let from = match src == vk::Image::null() {
        true => "buffer".to_owned(),
        false => image_log::image_note(src),
    };
    let note = format!("{count}r:{w}x{h}:{from}>{}", image_log::image_note(dst));
    COPY_NOTE.with(|n| *n.borrow_mut() = Some(note));
}

/// Before a draw on `cb`: counted in its render pass instance, or the one that executes it.
pub(crate) fn draw(cb: vk::CommandBuffer) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    let Some(raw) = state.raws.get_mut(&cb.as_raw()) else {
        return;
    };
    match raw.open.or(raw.parent) {
        Some(at) => state.units[at].count += 1,
        None => raw.pending_draws += 1,
    }
}

/// Before `vkCmdExecuteGeneratedCommandsEXT` on `cb`: a draw inside a render pass instance, else a
/// dispatch.
///
/// # Safety
///
/// As [`work`]'s.
pub(crate) unsafe fn generated(st: Stamps, cb: vk::CommandBuffer, command: &'static str) {
    let in_pass = LIVE.load(Ordering::Relaxed) > 0
        && capture_of(cb).is_some_and(|capture| {
            let state = lock(&capture.state);
            let open = state.raws.get(&cb.as_raw()).and_then(|r| r.open);
            let in_pass = open.is_some_and(|at| state.units[at].class == Class::Pass);
            in_pass
        });
    match in_pass {
        true => {
            SITE.with(Cell::take);
            draw(cb);
        }
        // SAFETY: the caller's.
        false => unsafe { work(st, cb, Class::Compute, command) },
    }
}

/// Before `vkCmdExecuteCommands` of `count` secondaries at `buffers` on `cb`: their draws counted
/// in its render pass instance, and their later ones.
///
/// # Safety
///
/// `buffers` points at `count` command buffers.
pub(crate) unsafe fn execute(cb: vk::CommandBuffer, count: u32, buffers: *const vk::CommandBuffer) {
    if LIVE.load(Ordering::Relaxed) == 0 || buffers.is_null() {
        return;
    }
    let Some(capture) = capture_of(cb) else {
        return;
    };
    let mut guard = lock(&capture.state);
    let state = &mut *guard;
    let Some(at) = state.raws.get(&cb.as_raw()).and_then(|r| r.open) else {
        return;
    };
    // SAFETY: the caller's.
    let secondaries = unsafe { std::slice::from_raw_parts(buffers, count as usize) };
    let mut draws = 0;
    for secondary in secondaries {
        if let Some(raw) = state.raws.get_mut(&secondary.as_raw()) {
            draws += std::mem::take(&mut raw.pending_draws);
            raw.parent = Some(at);
        }
    }
    state.units[at].count += draws;
}

/// The routed commands' hooks (`recorder/thunks.rs`): `before` a command is logged or called, and
/// `after`; a command named nowhere here has none.
macro_rules! hook {
    (before cmd_begin_render_pass, $st:expr, $cb:ident, $begin:ident, $contents:ident) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::begin_pass($st, $cb, $begin) }
        }
    };
    (after cmd_end_render_pass, $st:expr, $cb:ident) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::end_pass($st, $cb) }
        }
    };
    (before end_command_buffer, $st:expr, $cb:ident) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::end($st, $cb) }
        }
    };
    (before cmd_execute_commands, $st:expr, $cb:ident, $count:ident, $buffers:ident) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::draws_end($st, $cb) };
            unsafe { $crate::pass_times::execute($cb, $count, $buffers) }
        }
    };
    (before cmd_execute_generated_commands, $st:expr, $cb:ident $(, $a:ident)*) => {
        if $crate::pass_times::on() {
            unsafe {
                $crate::pass_times::generated($st, $cb, "vkCmdExecuteGeneratedCommandsEXT")
            }
        }
    };
    (before cmd_draw, $st:expr, $cb:ident, $v:ident, $i:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw_at $st, $cb, "draw", $v, $i)
    };
    (before cmd_draw_indexed, $st:expr, $cb:ident, $v:ident, $i:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw_at $st, $cb, "indexed", $v, $i)
    };
    (before cmd_draw_indirect, $st:expr, $cb:ident, $b:ident, $o:ident, $n:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw_at $st, $cb, "indirect", $n, 0)
    };
    (before cmd_draw_indexed_indirect, $st:expr, $cb:ident, $b:ident, $o:ident, $n:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw_at $st, $cb, "indexed-indirect", $n, 0)
    };
    (before cmd_bind_pipeline, $st:expr, $cb:ident, $point:ident, $pipeline:ident) => {
        if $crate::pass_times::on() && $point == ash::vk::PipelineBindPoint::GRAPHICS {
            $crate::pass_times::draw_state($cb, Some(ash::vk::Handle::as_raw($pipeline)), None)
        } else if $crate::pass_times::on() && $point == ash::vk::PipelineBindPoint::COMPUTE {
            $crate::pass_times::LAST_COMPUTE.with(|c| c.set(ash::vk::Handle::as_raw($pipeline)))
        }
    };
    (before cmd_set_scissor, $st:expr, $cb:ident, $first:ident, $count:ident, $scissors:ident) => {
        if $crate::pass_times::on() && $first == 0 && $count > 0 && !$scissors.is_null() {
            // SAFETY: the command's: `count` rectangles at `scissors`.
            let r = unsafe { *$scissors };
            $crate::pass_times::draw_state(
                $cb,
                None,
                Some([r.offset.x.into(), r.offset.y.into(), r.extent.width.into(), r.extent.height.into()]),
            )
        }
    };
    (before cmd_end_render_pass, $st:expr, $cb:ident) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::draws_end($st, $cb) }
        }
    };
    (before cmd_draw_mesh_tasks, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw $cb)
    };
    (before cmd_draw_mesh_tasks_indirect, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw $cb)
    };
    (before cmd_draw_mesh_tasks_indirect_count, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@draw $cb)
    };
    (before cmd_dispatch, $st:expr, $cb:ident, $x:ident, $y:ident, $z:ident) => {{
        if $crate::pass_times::on() {
            $crate::pass_times::dispatch_note($x, $y, $z);
        }
        $crate::pass_times::hook!(@work $st, $cb, Compute, "vkCmdDispatch")
    }};
    (before cmd_dispatch_indirect, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Compute, "vkCmdDispatchIndirect")
    };
    (before cmd_preprocess_generated_commands, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Compute, "vkCmdPreprocessGeneratedCommandsEXT")
    };
    (before cmd_copy_buffer, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdCopyBuffer")
    };
    (before cmd_copy_image, $st:expr, $cb:ident, $src:ident, $sl:ident, $dst:ident, $dl:ident, $count:ident, $regions:ident) => {
        if $crate::pass_times::on() {
            $crate::pass_times::copy_note($src, $dst, $count, if $count > 0 && !$regions.is_null() {
                // SAFETY: the command's: `count` regions.
                let r = unsafe { *$regions };
                Some((r.extent.width, r.extent.height))
            } else {
                None
            });
        }
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdCopyImage")
    };
    (before cmd_blit_image, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdBlitImage")
    };
    (before cmd_copy_buffer_to_image, $st:expr, $cb:ident, $src:ident, $dst:ident, $dl:ident, $count:ident, $regions:ident) => {
        if $crate::pass_times::on() {
            $crate::pass_times::copy_note(ash::vk::Image::null(), $dst, $count, if $count > 0 && !$regions.is_null() {
                // SAFETY: the command's: `count` regions.
                let r = unsafe { *$regions };
                Some((r.image_extent.width, r.image_extent.height))
            } else {
                None
            });
        }
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdCopyBufferToImage")
    };
    (before cmd_copy_image_to_buffer, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdCopyImageToBuffer")
    };
    (before cmd_update_buffer, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdUpdateBuffer")
    };
    (before cmd_fill_buffer, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdFillBuffer")
    };
    (before cmd_clear_color_image, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdClearColorImage")
    };
    (before cmd_clear_depth_stencil_image, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdClearDepthStencilImage")
    };
    (before cmd_copy_query_pool_results, $st:expr, $cb:ident $(, $a:ident)*) => {
        $crate::pass_times::hook!(@work $st, $cb, Transfer, "vkCmdCopyQueryPoolResults")
    };
    (@draw $cb:ident) => {
        if $crate::pass_times::on() {
            $crate::pass_times::draw($cb)
        }
    };
    (@draw_at $st:expr, $cb:ident, $what:literal, $n:expr, $i:expr) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::draw_at($st, $cb, $what, $n, $i) }
        }
    };
    (@work $st:expr, $cb:ident, $class:ident, $name:literal) => {
        if $crate::pass_times::on() {
            unsafe { $crate::pass_times::work($st, $cb, $crate::pass_times::Class::$class, $name) }
        }
    };
    ($phase:ident $command:ident, $($rest:tt)*) => {};
}
pub(crate) use hook;

/// Where a completed command buffer's units are placed on the host's clock ([`read`]).
pub(crate) struct Placement<'a> {
    /// The device's clock.
    pub(crate) clock: Option<&'a GpuClock>,
    /// The calibration pair its GPU times took.
    pub(crate) pair: Option<Pair>,
    /// Its GPU start's timestamp and host time, where read and placed.
    pub(crate) start: Option<(u64, u64)>,
    /// The host time its completion was seen.
    pub(crate) completed: u64,
}

/// Whether a command of `class` is one an encoder of `kind` is made for.
fn natural(kind: Option<EncoderKind>, class: Class) -> bool {
    matches!(
        (kind, class),
        (Some(EncoderKind::Compute), Class::Compute) | (Some(EncoderKind::Blit), Class::Transfer)
    )
}

/// The encoder kind's name.
fn kind_name(kind: EncoderKind) -> &'static str {
    match kind {
        EncoderKind::Blit => "blit",
        EncoderKind::Compute => "compute",
        EncoderKind::Render => "render",
        EncoderKind::ResourceState => "resource-state",
    }
}

/// Read `capture`'s units, its command buffer completed, and append their lines: in the
/// completion turn, inside its section (`command_buffer/mod.rs`, `read_pass_times`).
pub(crate) fn read(capture: Arc<Capture>, placement: Placement<'_>) {
    let state = lock(&capture.state);
    if state.units.is_empty() {
        return;
    }
    let device = capture.device.shared().vk();
    // Each block's queries: value and availability.
    let mut values: Vec<Vec<[u64; 2]>> = Vec::with_capacity(state.blocks.len());
    for block in &state.blocks {
        let mut results = vec![[0u64; 2]; BLOCK as usize];
        // SAFETY: the block's queries were reset, and those written were written by work that
        // completed; 64-bit values with availability, two words each.
        let read = unsafe {
            device.get_query_pool_results(
                block.pool,
                block.first,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        exit_guard::called(Call::GetQueryPoolResults);
        if !matches!(read, Ok(()) | Err(vk::Result::NOT_READY)) {
            results.iter_mut().for_each(|r| *r = [0, 0]);
        }
        values.push(results);
    }
    let value = |block: usize, query: u32| {
        let [value, available] = values[block][query as usize];
        (available != 0).then_some(value)
    };
    let place = |ticks: u64| match (placement.clock, placement.pair, placement.start) {
        (Some(clock), Some(pair), _) => clock.place(pair, ticks),
        (Some(clock), None, Some((start, host))) => host + clock.duration(start, ticks),
        _ => placement.completed,
    };
    // Each encoder's render pass instances, for `i/n`.
    let instance = |unit: &Unit| match unit.tag {
        Some(Tag::Pass(at)) => unit.class == Class::Pass && at != PassAt::Resolve,
        _ => false,
    };
    let mut totals: HashMap<Option<u32>, u32> = HashMap::new();
    for unit in state.units.iter().filter(|u| instance(u)) {
        *totals.entry(unit.encoder).or_default() += 1;
    }
    let mut counted: HashMap<Option<u32>, u32> = HashMap::new();
    let mut out = String::with_capacity(state.units.len() * 160);
    for (index, unit) in state.units.iter().enumerate() {
        let begin = value(unit.block, unit.offset);
        let end = value(unit.block, unit.offset + 1);
        let gpu = match (begin, end, placement.clock) {
            (Some(begin), Some(end), Some(clock)) => clock.duration(begin, end).to_string(),
            _ => String::new(),
        };
        let host = begin.map_or(placement.completed, place);
        let note = unit.encoder.and_then(|e| state.encoders.get(e as usize));
        let encoder = match (unit.encoder, note) {
            (Some(e), Some(note)) => format!("{}#{e}", kind_name(note.kind)),
            _ => "-".to_owned(),
        };
        let kind = match (unit.class, unit.tag) {
            (Class::Draw, _) => "draw".to_owned(),
            (Class::Pass, Some(Tag::Pass(PassAt::Resolve))) => "render-pass-resolve".to_owned(),
            (Class::Pass, Some(Tag::Pass(_))) => "render-pass".to_owned(),
            (Class::Pass, _) => {
                let made = unit.label.as_ref().and_then(PassLabel::site);
                let at = unit.site.map(image_log::short).or(made);
                format!("pass:{}", at.as_deref().unwrap_or("?"))
            }
            (class, Some(Tag::Guest)) => {
                let encoder = note.map_or("?", |n| kind_name(n.kind));
                let what = match class {
                    Class::Compute => "compute",
                    _ => "transfer",
                };
                match (natural(note.map(|n| n.kind), class), unit.site) {
                    (true, _) => format!("guest-{encoder}"),
                    (false, Some(at)) => format!(
                        "guest-{encoder}:{what}@{}/{}",
                        image_log::short(at),
                        unit.command
                    ),
                    (false, None) => format!("guest-{encoder}:{what}/{}", unit.command),
                }
            }
            (_, _) => match unit.site {
                Some(at) => format!("internal:{}/{}", image_log::short(at), unit.command),
                None => format!("internal:{}", unit.command),
            },
        };
        let attachments = match &unit.note {
            Some(note) => note.replace(',', ";"),
            None => unit
                .label
                .as_ref()
                .map_or_else(|| "-".to_owned(), PassLabel::format),
        };
        let split = match unit.tag {
            _ if instance(unit) => {
                let n = totals.get(&unit.encoder).copied().unwrap_or(1);
                let i = {
                    let i = counted.entry(unit.encoder).or_default();
                    *i += 1;
                    *i
                };
                let cause = match i {
                    1 => "first".to_owned(),
                    _ => note
                        .and_then(|n| n.causes.get(i as usize - 2))
                        .map_or_else(|| "run".to_owned(), |c| format!("{c:?}")),
                };
                let records = match unit.tag {
                    Some(Tag::Pass(PassAt::Inline)) => "inline",
                    Some(Tag::Pass(PassAt::InlineSplit)) => "inline-split",
                    _ => "secondary",
                };
                let not_inline = match (i, note.and_then(|n| n.not_inline)) {
                    (1, Some(why)) => format!(";not-inline={why:?}"),
                    _ => String::new(),
                };
                format!("{i}/{n}:{cause};{records}{not_inline}")
            }
            Some(Tag::Pass(PassAt::Resolve)) => "resolve".to_owned(),
            _ if unit.class == Class::Draw => {
                let parent = unit
                    .parent
                    .or_else(|| state.raws.get(&unit.raw).and_then(|r| r.parent));
                parent.map_or_else(|| "in=?".to_owned(), |p| format!("in={p}"))
            }
            _ => "-".to_owned(),
        };
        let _ = writeln!(
            out,
            "{host},{},{index},{kind},{},{encoder},{attachments},{},{},{gpu}",
            capture.seq,
            capture.queue_label,
            split.replace(',', ";"),
            unit.count,
        );
    }
    let lines = state.units.len();
    drop(state);
    capture.times.append(&out, lines);
}

/// LOCAL (Atlas) diagnostic: the pipeline census, while the pass timer is on: one line per
/// graphics pipeline made, appended to `<dir>/pipes-<pid>.csv` (its handle, which the draw units
/// name, its color blend states, its pass's shape and its stages' SPIR-V digests), and each stage's
/// SPIR-V written once to `<dir>/spv/<digest>.spv`.
/// LOCAL (Atlas) diagnostic: a dispatch of `x`x`y`x`z` groups of the compute pipeline last bound on
/// this thread, as the note of the unit it opens.
pub(crate) fn dispatch_note(x: u32, y: u32, z: u32) {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    let pipe = LAST_COMPUTE.with(std::cell::Cell::get);
    COPY_NOTE.with(|n| *n.borrow_mut() = Some(format!("pipe={pipe:#x};groups={x}x{y}x{z}")));
}

/// LOCAL (Atlas) diagnostic: a compute pipeline made, of `entry` in `module`: a census line.
pub(crate) fn compute_made(raw: vk::Pipeline, entry: &str, module: vk::ShaderModule) {
    let Some(dir) = dir() else {
        return;
    };
    let line = format!("compute,{:#x},{entry},m{:x}\n", raw.as_raw(), module.as_raw());
    let path = dir.join(format!("pipes-{}.csv", std::process::id()));
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// LOCAL (Atlas) diagnostic: a shader module made of `spirv`, kept as `spv/m<handle>.spv`.
pub(crate) fn module_made(module: vk::ShaderModule, spirv: &[u32]) {
    let Some(dir) = dir() else {
        return;
    };
    let spv = dir.join("spv");
    let _ = std::fs::create_dir_all(&spv);
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let _ = std::fs::write(spv.join(format!("m{:x}.spv", module.as_raw())), bytes);
}

pub(crate) fn pipeline_made(
    raw: vk::Pipeline,
    blends: &[vk::PipelineColorBlendAttachmentState],
    pass: &dyn std::fmt::Debug,
    topology: &dyn std::fmt::Debug,
    stages: &[(&str, &str, &[u32])],
) {
    let Some(dir) = dir() else {
        return;
    };
    static OUT: LazyLock<Mutex<Option<std::fs::File>>> = LazyLock::new(Mutex::default);
    static WRITTEN: LazyLock<Mutex<std::collections::HashSet<u64>>> = LazyLock::new(Mutex::default);
    let fnv = |words: &[u32]| {
        words.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, w| {
            w.to_le_bytes()
                .iter()
                .fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
        })
    };
    let mut line = format!("{:#x},{:?}", raw.as_raw(), topology);
    line.push(',');
    for (i, b) in blends.iter().enumerate() {
        let _ = write!(
            line,
            "{}{i}:{}/m{:x}/{}-{}-{}/{}-{}-{}",
            if i > 0 { "|" } else { "" },
            b.blend_enable,
            b.color_write_mask.as_raw(),
            b.src_color_blend_factor.as_raw(),
            b.dst_color_blend_factor.as_raw(),
            b.color_blend_op.as_raw(),
            b.src_alpha_blend_factor.as_raw(),
            b.dst_alpha_blend_factor.as_raw(),
            b.alpha_blend_op.as_raw(),
        );
    }
    let _ = write!(line, ",{}", format!("{pass:?}").replace(',', ";").replace('\n', " "));
    let spv = dir.join("spv");
    for (stage, entry, words) in stages {
        let digest = fnv(words);
        let _ = write!(line, ",{stage}:{entry}:{digest:016x}");
        if lock(&WRITTEN).insert(digest) {
            let _ = std::fs::create_dir_all(&spv);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(spv.join(format!("{digest:016x}.spv")), bytes);
        }
    }
    line.push('\n');
    let mut out = lock(&OUT);
    if out.is_none() {
        let path = dir.join(format!("pipes-{}.csv", std::process::id()));
        *out = std::fs::OpenOptions::new().create(true).append(true).open(path).ok();
    }
    if let Some(file) = out.as_mut() {
        let _ = file.write_all(line.as_bytes());
    }
}
