//! A device's lowering threads (`render/deferral.rs`): they lower the batches of logged calls the
//! device's render encoders hand them, while the program goes on.
//!
//! - **Lanes.** LOCAL (Atlas, DEEP-CPU): the device lowers on up to [`lanes`] threads, one per
//!   lane. A command queue takes a lane at its first render lowering and keeps it for its
//!   life (`DeferredEncoders::next_queue_lane`); paging and AtCall-only queues take none.
//!   Its encoders' slots are handed to that
//!   lane alone. So one queue's slots are lowered one at a time, in the order they were handed, as
//!   on the single thread before; only slots of queues on different lanes are lowered at once, as
//!   the program's threads of different queues lower theirs at once under
//!   `RenderLoweringPolicy::AtCall`. A lane's thread starts with the first slot handed to it.
//!   The commits that wait stay in the device's one commit order (`render/queued_commits.rs`),
//!   whichever lane lowers their ends.
//!
//! - **Order.** It takes the slots it is handed in the order they were handed, and each slot's
//!   batches in the order the program logged them, one at a time: a slot's calls are lowered in
//!   their order whichever thread lowers them, since a drain on the program's thread waits for the
//!   batch the thread is lowering and takes the rest (`LoweringSlot::drain`).
//! - **The program's calls.** Each batch is lowered as the calls it holds
//!   (`exit_guard::lowering_program_calls`): the notices it announces, the device's maps it
//!   changes and the pipelines it waits for are those calls', which the program made in that
//!   order on its own thread.
//! - **Exit.** Each batch is lowered inside a section of the exit guard, which an exit waits for.
//!   Once the process exits it lowers none: the program's thread lowers what it was handed at its
//!   next drain, or not at all.
//! - **A panic** while lowering ends the thread: the slot it was lowering refuses every later
//!   drain with that panic, on the program's thread, as the call would have panicked under
//!   `RenderLoweringPolicy::AtCall`, and from then on the program's threads lower every slot's
//!   calls themselves: every lane leaves the slots waiting in it, takes no more, and its thread
//!   ends once the slot it lowers, if any, is done. So does a lane whose thread fails to start.
//! - **Ends bounded.** At most [`ENDS_IN_FLIGHT`] encoders' ends are handed to a lane and not
//!   yet lowered: the next of that lane waits in `end_encoding` until its thread lowers one
//!   (`WorkCounts::render_log_waits`). So a program that outruns the thread holds that many
//!   encoders' logs, command buffers and the runtime's pools for them, not a queue's every command
//!   buffer, which the thread lowers without the program, so the wait ends.
//! - **Commits.** The device's commits that wait for its render encoders' ends lie here too
//!   (`render/queued_commits.rs`): the thread that lowers such an end runs them.
//! - **Started**, the first lane's thread with the device's first encoder that logs its calls and
//!   each other's with the first slot handed to it, at the user-interactive class
//!   (`exit_guard::spawn_user_interactive`), as the threads command buffers' work waits for; all
//!   stopped and joined with the device (`DeviceShared`'s drop). No slot handed to it holds the
//!   device by then: an encoder holds its device until it ends or goes, and its slot lets go of
//!   its lowering then.

use super::deferral::LoweringSlot;
use super::queued_commits::QueuedCommits;
use crate::device::lock;
use crate::exit_guard;
use crate::recorder::take_leaving_room;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// The encoders' ends handed to a lane and not yet lowered at which the lane's next end waits
/// (the module docs): a few passes' lead over its thread, enough to keep it busy while the
/// program encodes the next pass, each end holding at most its encoder's batches
/// (`render/deferral.rs`).
pub(crate) const ENDS_IN_FLIGHT: usize = 4;

/// The most lanes a device lowers on (the module docs).
pub(crate) const MAX_LANES: usize = 4;

/// LOCAL (Atlas, DEEP-CPU): the lanes a device lowers on, on a host of `threads` hardware
/// threads: one for every four, one to [`MAX_LANES`]. Each lane's thread is busy only while its
/// queues' programs outrun it, and the rest of the host's threads are left to those programs
/// (Reims's task threads, a VM's virtual CPUs) and to the device's scheduler and handlers.
pub(crate) fn lanes_for(threads: usize) -> usize {
    (threads / 4).clamp(1, MAX_LANES)
}

/// The lanes of this process's devices: [`lanes_for`] of the host's hardware threads, read once.
pub(crate) fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        lanes_for(threads)
    })
}

/// The device's lowering threads (the module docs).
pub(crate) struct LoweringWorker {
    shared: Arc<WorkerShared>,
    /// The lanes' threads started, to join.
    threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

/// What the threads and the encoders that hand them their slots share.
struct WorkerShared {
    lanes: Box<[Lane]>,
    /// A thread ended by a panic, or one failed to start: no lane lowers (the module docs).
    ended: AtomicBool,
    /// The device's commits that wait for its render encoders' ends (the module docs).
    commits: QueuedCommits,
}

/// A lane: its queue of slots, its thread's wake and its ends in flight (the module docs).
struct Lane {
    queue: Mutex<Queue>,
    wake: Condvar,
    /// The ends handed to the lane, or about to be, and not yet lowered.
    ends: Mutex<usize>,
    /// Signalled as one of them is lowered.
    end_lowered: Condvar,
}

struct Queue {
    /// The slots handed to the lane, in order.
    slots: VecDeque<Arc<LoweringSlot>>,
    /// Its thread waits for a slot.
    parked: bool,
    /// Its thread was started.
    started: bool,
    /// The device is torn down: the thread ends.
    stop: bool,
}

impl LoweringWorker {
    /// The device's lowering threads, the first lane's started now; `None` where the host starts
    /// no thread, where the program's threads lower every logged call at their drains.
    pub(super) fn start() -> Option<LoweringWorker> {
        let lanes = (0..lanes()).map(|_| Lane {
            queue: Mutex::new(Queue {
                slots: VecDeque::new(),
                parked: false,
                started: false,
                stop: false,
            }),
            wake: Condvar::new(),
            ends: Mutex::new(0),
            end_lowered: Condvar::new(),
        });
        let worker = LoweringWorker {
            shared: Arc::new(WorkerShared {
                lanes: lanes.collect(),
                ended: AtomicBool::new(false),
                commits: QueuedCommits::new(),
            }),
            threads: Mutex::new(Vec::new()),
        };
        lock(&worker.shared.lanes[0].queue).started = true;
        worker.spawn(0).then_some(worker)
    }

    /// Start lane `lane`'s thread: whether it started.
    fn spawn(&self, lane: usize) -> bool {
        let running = Arc::clone(&self.shared);
        let builder = std::thread::Builder::new().name("metal2vulkan-lowering".to_owned());
        match exit_guard::spawn_user_interactive(builder, move || running.run(lane)) {
            Ok(thread) => {
                lock(&self.threads).push(thread);
                true
            }
            Err(_) => false,
        }
    }

    /// The lane of the queue that took the lanes' turn `turn` (the module docs).
    fn lane(&self, turn: usize) -> &Lane {
        &self.shared.lanes[turn % self.shared.lanes.len()]
    }

    /// Hand `slot`, which has batches handed and is in no queue, to lane `turn`'s thread (the
    /// module docs), started now where it was not: whether the lane takes it (no thread ended).
    pub(super) fn hand(&self, slot: &Arc<LoweringSlot>, turn: usize) -> bool {
        let lane = self.lane(turn);
        let mut queue = lock(&lane.queue);
        if self.shared.ended.load(Ordering::Acquire) {
            return false;
        }
        queue.slots.push_back(Arc::clone(slot));
        if queue.parked {
            lane.wake.notify_one();
        }
        let starts = !queue.started;
        queue.started = true;
        drop(queue);
        if starts && !self.spawn(turn % self.shared.lanes.len()) {
            // No lane lowers from now on: the slot, and every other waiting, is the program's.
            self.shared.abandon(None);
            return false;
        }
        true
    }

    /// The device's commits that wait for its render encoders' ends (the module docs).
    pub(super) fn commits(&self) -> &QueuedCommits {
        &self.shared.commits
    }

    /// Room for an end to hand to lane `turn` (the module docs): wait while [`ENDS_IN_FLIGHT`]
    /// ends are handed to it and not lowered, unless a thread ended or the process exits.
    /// Whether the caller waited.
    pub(super) fn reserve_end(&self, turn: usize) -> bool {
        let lane = self.lane(turn);
        let mut ends = lock(&lane.ends);
        let mut waited = false;
        while *ends >= ENDS_IN_FLIGHT && self.runs() && !exit_guard::closed() {
            waited = true;
            ends = (lane.end_lowered.wait_timeout(ends, exit_guard::WAKE))
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        *ends += 1;
        waited
    }

    /// An end [`reserve_end`](Self::reserve_end) of lane `turn` made room for was lowered, or
    /// will never be: room for the next.
    pub(super) fn end_done(&self, turn: usize) {
        let lane = self.lane(turn);
        let mut ends = lock(&lane.ends);
        debug_assert!(*ends > 0, "an end lowered that was not handed");
        *ends = ends.saturating_sub(1);
        drop(ends);
        lane.end_lowered.notify_one();
    }

    /// Whether the threads lower what they are handed: none ended.
    pub(super) fn runs(&self) -> bool {
        !self.shared.ended.load(Ordering::Acquire)
    }

    /// End the threads and wait for them, as the device is torn down. Not one on its own thread
    /// (a device whose last handle went there), which ends as it returns.
    pub(super) fn stop(&self) {
        for lane in &self.shared.lanes {
            lock(&lane.queue).stop = true;
            lane.wake.notify_all();
        }
        let threads = std::mem::take(&mut *lock(&self.threads));
        let me = std::thread::current().id();
        for thread in threads {
            if thread.thread().id() != me {
                let _ = thread.join();
            }
        }
    }
}

/// A device test's view of the lanes (`tests::deferred_calls`).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl LoweringWorker {
    /// The lanes' threads started so far.
    pub(crate) fn threads_started(&self) -> usize {
        lock(&self.threads).len()
    }
}

impl WorkerShared {
    /// Lane `lane`'s thread's loop: each slot handed lowered, until [`LoweringWorker::stop`], or
    /// until a thread ended (the module docs).
    fn run(&self, lane: usize) {
        let mut running = Running {
            shared: self,
            slot: None,
        };
        let lane = &self.lanes[lane];
        loop {
            let slot = {
                let mut queue = lock(&lane.queue);
                loop {
                    if queue.stop || self.ended.load(Ordering::Acquire) {
                        return;
                    }
                    if let Some(slot) = take_leaving_room(&mut queue.slots) {
                        break slot;
                    }
                    queue.parked = true;
                    queue =
                        (lane.wake.wait(queue)).unwrap_or_else(std::sync::PoisonError::into_inner);
                    queue.parked = false;
                }
            };
            running.slot = Some(slot);
            if let Some(slot) = &running.slot {
                slot.lower_handed();
            }
            running.slot = None;
        }
    }

    /// No lane lowers from now on (the module docs): each leaves the slots waiting in it, which
    /// their programs' threads lower at their drains, `lost` (the slot a panic unwound) refusing
    /// every later drain. A lane's thread that lowers a slot now goes on with it, then ends.
    fn abandon(&self, lost: Option<&LoweringSlot>) {
        // Before the lanes are swept: a hand after the sweep of its lane finds it set.
        self.ended.store(true, Ordering::Release);
        let mut waiting: Vec<Arc<LoweringSlot>> = Vec::new();
        for lane in &self.lanes {
            let mut queue = lock(&lane.queue);
            waiting.extend(queue.slots.drain(..));
            lane.wake.notify_all();
            drop(queue);
            // A program that waits for room for an end has it now (`reserve_end`).
            lane.end_lowered.notify_all();
        }
        if let Some(slot) = lost {
            slot.lost_to_panic();
        }
        for slot in waiting {
            slot.left_by_thread();
        }
    }
}

/// A lane's loop as it runs: a panic that unwinds it ends every lane (the module docs).
struct Running<'a> {
    shared: &'a WorkerShared,
    /// The slot it lowers now.
    slot: Option<Arc<LoweringSlot>>,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        self.shared.abandon(self.slot.as_deref());
    }
}

#[cfg(test)]
mod tests {
    use super::{lanes_for, MAX_LANES};

    /// One lane for every four hardware threads, at least one and at most [`MAX_LANES`].
    #[test]
    fn lanes_follow_the_hosts_threads_within_their_bound() {
        let lanes: Vec<usize> = [0, 1, 4, 7, 8, 12, 16, 20, 64].map(lanes_for).into();
        assert_eq!(lanes, [1, 1, 1, 1, 2, 3, 4, MAX_LANES, MAX_LANES]);
    }
}
