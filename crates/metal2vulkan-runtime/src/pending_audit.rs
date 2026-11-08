//! LOCAL (Atlas, diagnostic): command buffers begun or reset while a submission that runs them
//! is pending, and primaries submitted with a secondary begun again since they executed it.
//!
//! With `M2V_PENDING_AUDIT=1` (read once per process), every `vkBeginCommandBuffer` and
//! `vkCmdExecuteCommands` that reaches the driver (through the recorder's thunks or a replay),
//! every `vkResetCommandPool` of a spare (with the pool's command buffers) and every
//! `vkQueueSubmit` the runtime makes pass here first. A begin or reset of a command buffer whose
//! last submission (its own, or that of a primary that executed it since its last begin) has not
//! reached its timeline signal is written to stderr (at most [`MOST_LINES`]) with the sites, the
//! time since the submission, and the semaphore's value against the signal. On ANV (Mesa 26.2.4)
//! such a begin rewrites batch buffers the GPU has yet to run: a secondary run by
//! `CALL_AND_RETURN` ends at its new recording's return jump, whose address the primary never
//! patched (0), and the command streamer runs into the general state pool (the MULTI2 hang of
//! 2026-11-08, IPEHR 0x3f800000 at 0x200024). Off, each call is one relaxed load.
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

/// Submissions a semaphore must have signalled before it is read.
const LONG_LIVED: u64 = 64;

/// The most lines written.
const MOST_LINES: u64 = 300;

static ON: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("M2V_PENDING_AUDIT").is_some_and(|v| v == "1"));
static LINES: AtomicU64 = AtomicU64::new(0);
static FOUND: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);

/// Whether the audit is on.
pub(crate) fn on() -> bool {
    *ON
}

/// The devices that submitted, each read through its own (a semaphore read through another
/// device reads 0).
static DEVICES: LazyLock<Mutex<Vec<ash::Device>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// A primary's last submission.
struct Sub {
    /// The index of its device in [`DEVICES`].
    device: usize,
    site: &'static str,
    at: Instant,
    /// The timeline signals of its info or the first later info of the same call with any.
    signals: Vec<(vk::Semaphore, u64)>,
    fence: vk::Fence,
}

#[derive(Default)]
struct State {
    /// How many submissions signalled each semaphore: only one seen in [`LONG_LIVED`] is read
    /// (a queue's timeline, which lives with its device).
    seen: HashMap<u64, u64>,
    /// Each command buffer's begins so far.
    generation: HashMap<u64, u64>,
    /// A primary's executed secondaries since its last begin, with each one's generation then.
    executes: HashMap<u64, Vec<(u64, u64)>>,
    /// A secondary's executing primaries since its last begin.
    executed_by: HashMap<u64, Vec<u64>>,
    /// A primary's last submission since its last begin.
    subs: HashMap<u64, Sub>,
    /// Each command pool's command buffers, as allocated.
    pools: HashMap<u64, Vec<u64>>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));

fn key(buffer: vk::CommandBuffer) -> u64 {
    vk::Handle::as_raw(buffer)
}

fn line(text: String) {
    if LINES.fetch_add(1, Ordering::Relaxed) < MOST_LINES {
        eprintln!("m2v-pending-audit: {text}");
    }
}

/// Why `sub` is still pending, or `None` where it completed (or nothing tells).
fn pending(seen: &HashMap<u64, u64>, sub: &Sub) -> Option<String> {
    let devices = DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let dead = DEAD.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    if dead.contains(&sub.device) {
        return None;
    }
    let device = devices.get(sub.device)?;
    for &(semaphore, value) in &sub.signals {
        // Only a semaphore still live and long-lived: a destroyed one is out of `seen`
        // ([`released`]), and one made again at its handle starts its count over.
        if seen.get(&vk::Handle::as_raw(semaphore)).copied().unwrap_or(0) < LONG_LIVED {
            continue;
        }
        // SAFETY: a semaphore of the device a submission signalled; read only.
        if let Ok(now) = unsafe { device.get_semaphore_counter_value(semaphore) } {
            // A read of 0 under a signal value seen 64 times or more is a binary semaphore in the
            // signal list (its values are ignored, and its counter reads 0): not a timeline.
            if now == 0 {
                continue;
            }
            if now < value {
                // Each device's read of it, to tell a wrong device (another fd's syncobj) apart.
                let others: Vec<String> = devices
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !dead.contains(i))
                    .map(|(i, d)| {
                        // SAFETY: as above; a read through another device only reads.
                        match unsafe { d.get_semaphore_counter_value(semaphore) } {
                            Ok(v) => format!("{i}:{v}"),
                            Err(e) => format!("{i}:{e:?}"),
                        }
                    })
                    .collect();
                return Some(format!(
                    "timeline {:#x} at {now} < {value} (device {} of {}; reads {})",
                    vk::Handle::as_raw(semaphore),
                    sub.device,
                    devices.len(),
                    others.join(",")
                ));
            }
        }
    }
    // No fence is read: the runtime destroys its fences, and a read of a destroyed one
    // crashed the driver (PAUD 2026-11-08).
    let _ = sub.fence;
    None
}

/// Check `buffer` about to be begun or reset at `site`, then forget what it recorded.
fn check_and_forget(state: &mut State, buffer: u64, site: &'static str) {
    CHECKED.fetch_add(1, Ordering::Relaxed);
    if let Some(sub) = state.subs.get(&buffer) {
        if let Some(why) = pending(&state.seen, sub) {
            let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
            line(format!(
                "#{n} {site}: command buffer {buffer:#x} itself, submitted at {} {:.2} ms ago, is pending ({why})",
                sub.site,
                sub.at.elapsed().as_secs_f64() * 1000.0
            ));
        }
    }
    if let Some(primaries) = state.executed_by.get(&buffer) {
        for primary in primaries {
            match state.subs.get(primary) {
                Some(sub) => {
                    if let Some(why) = pending(&state.seen, sub) {
                        let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
                        line(format!(
                            "#{n} {site}: secondary {buffer:#x} executed by primary {primary:#x}, submitted at {} {:.2} ms ago, is pending ({why})",
                            sub.site,
                            sub.at.elapsed().as_secs_f64() * 1000.0
                        ));
                    }
                }
                // Not submitted yet: its submission finds the secondary begun again.
                None => {}
            }
        }
    }
    *state.generation.entry(buffer).or_insert(0) += 1;
    state.subs.remove(&buffer);
    if let Some(secondaries) = state.executes.remove(&buffer) {
        for (secondary, _) in secondaries {
            if let Some(by) = state.executed_by.get_mut(&secondary) {
                by.retain(|p| *p != buffer);
            }
        }
    }
    // A secondary begun again: the primaries that executed it keep their record, and a
    // submission of one of them finds the generation changed.
    if let Some(by) = state.executed_by.get_mut(&buffer) {
        by.clear();
    }
}

/// A `vkBeginCommandBuffer` of `buffer` at `site`, before the call.
pub(crate) fn begin(buffer: vk::CommandBuffer, site: &'static str) {
    if !*ON {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    check_and_forget(&mut state, key(buffer), site);
}

/// A `vkResetCommandPool` of a pool holding `buffers`, at `site`, before the call.
pub(crate) fn reset_pool(buffers: &[vk::CommandBuffer], site: &'static str) {
    if !*ON {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for &buffer in buffers {
        check_and_forget(&mut state, key(buffer), site);
    }
}

/// A `vkCmdExecuteCommands` of `secondaries` in `primary`.
///
/// # Safety
/// `count` handles at `secondaries`.
pub(crate) unsafe fn executes(
    primary: vk::CommandBuffer,
    count: u32,
    secondaries: *const vk::CommandBuffer,
) {
    if !*ON || secondaries.is_null() || count == 0 {
        return;
    }
    // SAFETY: the caller's.
    let list = unsafe { std::slice::from_raw_parts(secondaries, count as usize) };
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let p = key(primary);
    for &secondary in list {
        let s = key(secondary);
        let generation = state.generation.get(&s).copied().unwrap_or(0);
        state.executes.entry(p).or_default().push((s, generation));
        let by = state.executed_by.entry(s).or_default();
        if !by.contains(&p) {
            by.push(p);
        }
    }
}

/// The timeline info in a `pNext` chain, if any.
///
/// # Safety
/// `next` is a valid Vulkan `pNext` chain.
unsafe fn timeline(
    mut next: *const std::ffi::c_void,
) -> Option<&'static vk::TimelineSemaphoreSubmitInfo<'static>> {
    while !next.is_null() {
        // SAFETY: every Vulkan structure starts with sType and pNext.
        let base = unsafe { &*next.cast::<vk::BaseInStructure<'static>>() };
        if base.s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
            // SAFETY: its type says so.
            return Some(unsafe { &*next.cast::<vk::TimelineSemaphoreSubmitInfo<'static>>() });
        }
        next = base.p_next.cast();
    }
    None
}

/// A `vkQueueSubmit` of `infos` with `fence` on `device` at `site`, before the call.
pub(crate) fn submits(
    device: &ash::Device,
    site: &'static str,
    infos: &[vk::SubmitInfo<'_>],
    fence: vk::Fence,
) {
    if !*ON {
        return;
    }
    let device_index = {
        let mut devices = DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let dead = DEAD.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        match (devices.iter().enumerate())
            .position(|(i, d)| !dead.contains(&i) && d.handle() == device.handle())
        {
            Some(at) => at,
            None => {
                devices.push(device.clone());
                devices.len() - 1
            }
        }
    };
    // Each info's timeline signals, nonzero.
    let signals: Vec<Vec<(vk::Semaphore, u64)>> = infos
        .iter()
        .map(|info| {
            // SAFETY: a submission the caller is about to make, so its pointers are valid.
            let Some(t) = (unsafe { timeline(info.p_next) }) else {
                return Vec::new();
            };
            let n = info.signal_semaphore_count as usize;
            if info.p_signal_semaphores.is_null()
                || t.p_signal_semaphore_values.is_null()
                || (t.signal_semaphore_value_count as usize) < n
            {
                return Vec::new();
            }
            // SAFETY: as above.
            let (s, v) = unsafe {
                (
                    std::slice::from_raw_parts(info.p_signal_semaphores, n),
                    std::slice::from_raw_parts(t.p_signal_semaphore_values, n),
                )
            };
            s.iter().copied().zip(v.iter().copied()).filter(|&(_, v)| v != 0).collect()
        })
        .collect();
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let at = Instant::now();
    for list in &signals {
        for &(semaphore, _) in list {
            *state.seen.entry(vk::Handle::as_raw(semaphore)).or_insert(0) += 1;
        }
    }
    let signals: Vec<Vec<(vk::Semaphore, u64)>> = signals
        .into_iter()
        .map(|list| {
            list.into_iter()
                .filter(|&(s, _)| {
                    state.seen.get(&vk::Handle::as_raw(s)).copied().unwrap_or(0) >= LONG_LIVED
                })
                .collect()
        })
        .collect();
    for (index, info) in infos.iter().enumerate() {
        if info.p_command_buffers.is_null() || info.command_buffer_count == 0 {
            continue;
        }
        // SAFETY: as above.
        let buffers = unsafe {
            std::slice::from_raw_parts(info.p_command_buffers, info.command_buffer_count as usize)
        };
        let mine = signals[index..]
            .iter()
            .find(|s| !s.is_empty())
            .cloned()
            .unwrap_or_default();
        for &buffer in buffers {
            let p = key(buffer);
            // A secondary begun again since this primary executed it.
            if let Some(executed) = state.executes.get(&p) {
                for &(s, generation) in executed {
                    let now = state.generation.get(&s).copied().unwrap_or(0);
                    if now != generation {
                        let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
                        line(format!(
                            "#{n} {site}: primary {p:#x} submitted with secondary {s:#x} begun {} time(s) since it executed it",
                            now - generation
                        ));
                    }
                }
            }
            if let Some(previous) = state.subs.get(&p) {
                if let Some(why) = pending(&state.seen, previous) {
                    let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
                    line(format!(
                        "#{n} {site}: primary {p:#x} submitted again while its submission at {} {:.2} ms ago is pending ({why})",
                        previous.site,
                        previous.at.elapsed().as_secs_f64() * 1000.0
                    ));
                }
            }
            state.subs.insert(
                p,
                Sub {
                    device: device_index,
                    site,
                    at,
                    signals: mine.clone(),
                    fence,
                },
            );
        }
    }
    let checked = CHECKED.load(Ordering::Relaxed);
    if checked > 0 && checked.is_power_of_two() && checked >= 1024 {
        line(format!(
            "summary: {checked} begins/resets checked, {} found",
            FOUND.load(Ordering::Relaxed)
        ));
    }
}

/// A `vkDestroyDevice` of `device`, before it: it is no longer read through, and what it
/// submitted is forgotten.
pub(crate) fn device_destroyed(device: &ash::Device) {
    if !*ON {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut devices = DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut dead = DEAD.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let found = (devices.iter().enumerate())
        .position(|(i, d)| !dead.contains(&i) && d.handle() == device.handle());
    if let Some(at) = found {
        // Keep the indices of the others: a destroyed device's slot reads nothing.
        state.subs.retain(|_, sub| sub.device != at);
        dead.push(at);
    }
    drop(dead);
    drop(devices);
}

/// The indices in [`DEVICES`] of devices destroyed.
static DEAD: LazyLock<Mutex<Vec<usize>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// A `vkAllocateCommandBuffers` from `pool` that made `buffers`.
pub(crate) fn allocated(pool: vk::CommandPool, buffers: &[vk::CommandBuffer]) {
    if !*ON {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let list = state.pools.entry(vk::Handle::as_raw(pool)).or_default();
    list.extend(buffers.iter().map(|&b| key(b)));
}

/// A release (`release.rs`) of the object `raw` by `call`, before it: a command pool's command
/// buffers are checked as by a reset and forgotten (their handles may be made again); a
/// semaphore is no longer read.
pub(crate) fn released(call: crate::exit_guard::Call, raw: u64) {
    if !*ON {
        return;
    }
    use crate::exit_guard::Call;
    let mut state = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match call {
        Call::DestroyCommandPool => {
            let Some(buffers) = state.pools.remove(&raw) else {
                return;
            };
            for buffer in buffers {
                check_and_forget(&mut state, buffer, "pool destroy");
                state.generation.remove(&buffer);
                state.executed_by.remove(&buffer);
                state.executes.remove(&buffer);
                state.subs.remove(&buffer);
            }
        }
        Call::DestroySemaphore => {
            state.seen.remove(&raw);
        }
        _ => {}
    }
}

/// The routed commands' hook (`recorder/thunks.rs`), for a command that reaches the driver.
macro_rules! hook {
    (begin_command_buffer, $cb:ident, $info:ident) => {
        if $crate::pending_audit::on() {
            $crate::pending_audit::begin($cb, "begin")
        }
    };
    (cmd_execute_commands, $cb:ident, $count:ident, $buffers:ident) => {
        if $crate::pending_audit::on() {
            // SAFETY: the driver call's own arguments.
            unsafe { $crate::pending_audit::executes($cb, $count, $buffers) }
        }
    };
    ($f:ident, $cb:ident $(, $a:ident)*) => {};
}
pub(crate) use hook;
