//! LOCAL (Atlas): a surface whose pages trap (`shadow_coherent.rs`). [`Fake`] stands for QEMU's
//! marks over the pages, and each lane plays the guest through it: a read or a write of a marked
//! page faults first, as the guest's CPU would. Beside them, a lane pins down what loses writes
//! under `surface_lazy_present` alone, and the same steps under the traps.

use super::attachment_reads::function;
use super::first_use_writes::CHECK_WAIT;
use super::host_memory::{gpu_read, run, Mapping};
use super::host_rt_frames::{pass, surface_buffer};
use super::no_copy_textures::{rects, staged};
use super::{validated_device_with, Messages, ScratchCache};
use crate::gpu::TEST_DEVICE;
use metal2vulkan::device::HostPageTexturePolicy;
use super::pitched_surfaces::{bgra8_sampling, drawn_small, sampled_bgra8};
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, TextureSwizzle, TextureSwizzleChannels, TextureUsage,
};
use metal2vulkan::pipeline::{ColorAttachmentDescriptor, RenderPipelineDescriptor};
use metal2vulkan_runtime::shadow_coherent::{self, Pages};
use metal2vulkan_runtime::shadow_lazy;
use metal2vulkan_runtime::{
    live, BlitOption, Buffer, CommandBuffer, CommandQueue, CpuCacheMode, Device,
    HazardTrackingMode, HostMemory, IoSurfacePlane, LoadAction, Origin, PipelineOptions, Region,
    RenderPassDescriptor, RenderPipelineState, ResourceOptions, ScissorRect, SharedEvent,
    SharedEventListener, Size, StorageMode, StoreAction, Texture, TextureDescriptor,
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const WIDTH: u64 = 1024;
const HEIGHT: u64 = 256;
const ROW: u64 = 4096;
const BEFORE: u8 = 0x55;
const PAGE: u64 = 4096;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const RED_TEXEL: [u8; 4] = [0, 0, 255, 255];
const GREEN_TEXEL: [u8; 4] = [0, 255, 0, 255];
const SOON: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    Held,
    Armed,
    Open,
    Frozen,
}

/// QEMU's page states, without the guest: each track a range of its own, as the census holds them.
#[derive(Default)]
struct Fake {
    pages: Mutex<BTreeMap<u64, Mark>>,
    /// The ranges tracked: a page outside them has no mark.
    ranges: Mutex<Vec<std::ops::Range<u64>>>,
    /// Pages to answer as reached while their markers moved.
    came: Mutex<Vec<u64>>,
    /// Pages the next `arm` answers as reached, and leaves held.
    refused: Mutex<Vec<u64>>,
    /// Every page each `arm` and `hold` moved, for the counts of what moved.
    armed: Mutex<u64>,
}

impl Pages for Fake {
    fn track(&self, start: u64, len: u64) -> bool {
        let mut ranges = self.ranges.lock().unwrap();
        let range = start..start + len;
        if ranges.contains(&range) {
            return true;
        }
        if ranges.iter().any(|other| other.start < range.end && range.start < other.end) {
            return false;
        }
        let mut pages = self.pages.lock().unwrap();
        for page in range.clone().step_by(PAGE as usize) {
            pages.entry(page).or_insert(Mark::Held);
        }
        ranges.push(range);
        true
    }

    fn untrack(&self, start: u64) {
        let mut ranges = self.ranges.lock().unwrap();
        let Some(at) = ranges.iter().position(|range| range.contains(&start)) else {
            return;
        };
        let range = ranges.swap_remove(at);
        self.pages.lock().unwrap().retain(|page, _| !range.contains(page));
    }

    fn arm(&self, list: &[u64]) -> Vec<u64> {
        let mut pages = self.pages.lock().unwrap();
        let mut refused = self.refused.lock().unwrap();
        for page in list {
            if pages.get(page) == Some(&Mark::Held) && !refused.contains(page) {
                pages.insert(*page, Mark::Armed);
                *self.armed.lock().unwrap() += 1;
            }
        }
        std::mem::take(&mut *refused)
    }

    fn hold(&self, list: &[u64], open_too: bool) -> Vec<u64> {
        let mut pages = self.pages.lock().unwrap();
        for page in list {
            let at = pages.get(page).copied();
            if at == Some(Mark::Armed) || (open_too && at == Some(Mark::Open)) {
                pages.insert(*page, Mark::Held);
            }
        }
        std::mem::take(&mut *self.came.lock().unwrap())
    }

    fn probe(&self, list: &[u64]) -> Vec<u64> {
        self.arm(list)
    }

    fn open(&self, list: &[u64]) {
        let mut pages = self.pages.lock().unwrap();
        for page in list {
            if pages.get(page) == Some(&Mark::Held) {
                pages.insert(*page, Mark::Open);
            }
        }
    }

    fn freeze(&self, list: &[u64]) {
        let mut pages = self.pages.lock().unwrap();
        for page in list {
            if pages.get(page) == Some(&Mark::Open) {
                pages.insert(*page, Mark::Frozen);
            }
        }
    }

    fn thaw(&self, list: &[u64]) {
        let mut pages = self.pages.lock().unwrap();
        for page in list {
            if pages.get(page) == Some(&Mark::Frozen) {
                pages.insert(*page, Mark::Open);
            }
        }
    }
}

impl Fake {
    fn mark(&self, page: u64) -> Option<Mark> {
        self.pages.lock().unwrap().get(&page).copied()
    }

    fn armed_pages(&self) -> usize {
        (self.pages.lock().unwrap().values()).filter(|mark| **mark == Mark::Armed).count()
    }

    /// QEMU's unmap of the surface: every mark goes (`census_surface_unmapped`).
    fn unmapped(&self) {
        self.pages.lock().unwrap().clear();
        self.ranges.lock().unwrap().clear();
    }
}

struct Case<'d> {
    device: &'d Device,
    queue: CommandQueue,
    mapping: Mapping,
    len: usize,
    row: u64,
    buffer: Buffer,
    texture: Option<Texture>,
    opaque: RenderPipelineState,
    rect: Buffer,
    fake: Arc<Fake>,
}

impl Case<'_> {
    fn base(&self) -> u64 {
        self.mapping.pointer().as_ptr() as u64
    }

    fn range(&self) -> std::ops::Range<u64> {
        self.base()..self.base() + self.len as u64
    }

    fn texture(&self) -> &Texture {
        self.texture.as_ref().unwrap()
    }

    fn draw(&self, color: [f32; 4], damage: Option<ScissorRect>) {
        let command_buffer = self.queue.command_buffer().unwrap();
        self.pass(&command_buffer, color, damage);
        run(&command_buffer);
    }

    fn pass(&self, command_buffer: &CommandBuffer, color: [f32; 4], damage: Option<ScissorRect>) {
        let color = staged(self.device, &floats4(color));
        let rects = std::slice::from_ref(&self.rect);
        pass(command_buffer, self.texture(), &self.opaque, rects, &color, damage);
    }

    /// The pages' bytes at `x`, `y`, with no guest in the way: what an untrapped read would see.
    fn behind(&self, x: u64, y: u64) -> [u8; 4] {
        let at = (y * self.row + x * 4) as usize;
        self.mapping.read(at..at + 4).try_into().unwrap()
    }

    /// The guest reads the texel: a marked page stops it first.
    fn read(&self, x: u64, y: u64) -> [u8; 4] {
        let addr = self.base() + y * self.row + x * 4;
        self.touch(addr, false);
        self.behind(x, y)
    }

    /// The guest writes the texel, as the page's marks let it.
    fn write(&self, x: u64, y: u64, texel: [u8; 4]) {
        let addr = self.base() + y * ROW + x * 4;
        self.touch(addr, false);
        self.touch(addr, true);
        let at = (y * ROW + x * 4) as usize;
        self.mapping.write(at, &texel);
    }

    fn touch(&self, addr: u64, write: bool) {
        let page = addr & !(PAGE - 1);
        match (self.fake.mark(page), write) {
            (Some(Mark::Armed | Mark::Frozen), false) => shadow_coherent::fault(addr, false),
            (Some(Mark::Armed | Mark::Frozen | Mark::Held), true) => {
                shadow_coherent::fault(addr, true);
            }
            _ => {}
        }
    }

    /// What the texture's image holds at `x`, `y`, its alpha gone: a pass that blends nothing over
    /// every texel loads the image and stores it, and the guest's read then fetches that.
    fn through_image(&self, x: u64, y: u64) -> [u8; 4] {
        let color = staged(self.device, &floats4([0.0; 4]));
        let rects = std::slice::from_ref(&self.rect);
        let blending = rects_blending(self.device);
        let command_buffer = self.queue.command_buffer().unwrap();
        pass(&command_buffer, self.texture(), &blending, rects, &color, None);
        run(&command_buffer);
        self.read(x, y)
    }

    /// A count of the surface's report line.
    fn count(&self, name: &str) -> u64 {
        let report = shadow_coherent::report("lane");
        let key = format!("\"{name}\":");
        let line = report.lines().last().unwrap_or_default();
        let at = line.find(&key).map_or(line.len(), |at| at + key.len());
        let digits: String = line[at..].chars().take_while(char::is_ascii_digit).collect();
        digits.parse().unwrap_or(0)
    }
}

/// The bytes reach `texel` at `x`, `y` once the clock copied them back.
fn wait_for_pages(case: &Case<'_>, x: u64, y: u64, texel: [u8; 4]) {
    let start = Instant::now();
    while case.behind(x, y) != texel && start.elapsed() < SOON {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(case.behind(x, y), texel);
}

fn rects_blending(device: &Device) -> RenderPipelineState {
    rects(device, PixelFormat::BGRA8Unorm, true)
}

fn floats4(values: [f32; 4]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn switches(coherent: bool) {
    live::set("surface_lazy", Some("1"));
    live::set("surface_lazy_min_texels", Some("1"));
    live::set("surface_lazy_resync_ms", Some("0"));
    live::set("surface_lazy_scoped", Some("1"));
    live::set("surface_coherent", coherent.then_some("1"));
    live::set("surface_coherent_hold_s", Some("1"));
    live::set("surface_lazy_present", (!coherent).then_some("1"));
    live::set("surface_lazy_present_all", (!coherent).then_some("1"));
    live::set("surface_lazy_present_max_ms", Some("10"));
}

fn scissor(x: u64, y: u64, width: u64, height: u64) -> Option<ScissorRect> {
    Some(ScissorRect { x, y, width, height })
}

/// Leaves no surface or switch behind, whatever a lane did.
struct Clean;

impl Drop for Clean {
    fn drop(&mut self) {
        shadow_coherent::reset();
        shadow_coherent::set_pages(None);
        for switch in [
            "surface_lazy",
            "surface_lazy_min_texels",
            "surface_lazy_resync_ms",
            "surface_lazy_scoped",
            "surface_coherent",
            "surface_coherent_hold_s",
            "surface_coherent_demote",
            "surface_coherent_copy_ns_per_mib",
            "surface_lazy_present",
            "surface_lazy_present_all",
            "surface_lazy_present_max_ms",
        ] {
            live::set(switch, None);
        }
    }
}

/// `test` on a surface whose bytes are [`BEFORE`], marks in place where `coherent`.
fn on_surface(coherent: bool, test: impl FnOnce(Case<'_>)) {
    on_surface_of([WIDTH, HEIGHT, ROW], coherent, true, test);
}

fn on_surface_of(
    [width, height, row]: [u64; 3],
    coherent: bool,
    lazy: bool,
    test: impl FnOnce(Case<'_>),
) {
    let fake = Arc::new(Fake::default());
    shadow_coherent::set_pages(coherent.then(|| fake.clone() as Arc<dyn Pages>));
    switches(coherent);
    live::set("surface_lazy", lazy.then_some("1"));
    let _clean = Clean;
    let cache = ScratchCache::new().unwrap();
    let messages = Messages::default();
    {
        let device = validated_device_with(TEST_DEVICE, &messages, cache.path(), |o| {
            o.policy.host_page_textures = HostPageTexturePolicy::InPlace;
        })
        .unwrap();
        assert!(device.settle_in_place_checks(CHECK_WAIT));
        let len = ((row * height) as usize).next_multiple_of(16384);
        let mapping = Mapping::anonymous(len);
        mapping.fill(BEFORE);
        let buffer = surface_buffer(&device, &mapping, len);
        let mut d = TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, width, height, false);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.resource_options = buffer.resource_options();
        let texture = buffer
            .new_texture_with_iosurface_plane(&d, IoSurfacePlane::new(0, row, false))
            .unwrap();
        let rect = [-1.0f32, -1.0, 1.0, 1.0].iter().flat_map(|v| v.to_ne_bytes());
        test(Case {
            device: &device,
            queue: device.new_command_queue().unwrap(),
            len,
            row,
            buffer,
            texture: Some(texture),
            opaque: rects(&device, PixelFormat::BGRA8Unorm, false),
            rect: staged(&device, &rect.collect::<Vec<_>>()),
            mapping,
            fake,
        });
    }
    let reported = messages.take();
    assert!(reported.is_empty(), "the layer reported: {reported:#?}");
}

#[test]
fn surface_coherent_a_stale_page_traps_and_reads_the_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "nothing copied");
        assert!(case.fake.armed_pages() > 0, "armed at completion");
        assert_eq!(case.read(5, 5), RED_TEXEL);
        assert_eq!(case.behind(WIDTH - 1, HEIGHT - 1), RED_TEXEL, "one trap brings all of it");
        assert_eq!(case.fake.armed_pages(), 0);
        assert_eq!(case.count("traps"), 1);
        assert_eq!(case.count("regions"), 1);
        assert_eq!(case.count("flushes"), 0, "no GPU work");
    });
}

#[test]
fn surface_coherent_no_reader_copies_nothing() {
    on_surface(true, |case| {
        for frame in 0..20 {
            case.draw(if frame % 2 == 0 { RED } else { GREEN }, None);
        }
        assert_eq!(case.behind(5, 5), [BEFORE; 4]);
        assert_eq!(case.count("traps"), 0);
        assert_eq!(case.count("flushes"), 0);
        assert_eq!(case.count("copy_ins"), 1, "the first use's alone");
        assert_eq!(case.read(5, 5), GREEN_TEXEL);
    });
}

#[test]
fn surface_coherent_a_partial_region_moves_that_alone() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        let bytes = case.count("bytes_detiled");
        case.draw(GREEN, scissor(100, 100, 16, 8));
        assert_eq!(case.fake.armed_pages(), 8, "the rectangle's rows' pages");
        assert_eq!(case.behind(100, 100), RED_TEXEL);
        assert_eq!(case.read(104, 104), GREEN_TEXEL);
        assert_eq!(case.count("bytes_detiled") - bytes, 16 * 8 * 4);
        assert_eq!(case.behind(99, 100), RED_TEXEL);
        assert_eq!(case.behind(116, 100), RED_TEXEL);
    });
}

/// Each sync reads the image through the host's caches, so the next reads what the GPU wrote since
/// or a line kept from the last: a read after every write, in the worst order, reads the write.
#[test]
fn surface_coherent_no_sync_reads_a_line_of_an_earlier_one() {
    on_surface(true, |case| {
        live::set("surface_coherent_demote", Some("0"));
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        for frame in 0..600u64 {
            let (color, texel) = match frame % 2 {
                0 => (GREEN, GREEN_TEXEL),
                _ => (RED, RED_TEXEL),
            };
            // A rectangle moved each frame: small, whole-row and tile-crossing ones.
            let (x, y) = (frame * 37 % (WIDTH - 64), frame * 13 % (HEIGHT - 40));
            let (width, height) = (1 + frame * 7 % 64, 1 + frame * 3 % 40);
            case.draw(color, scissor(x, y, width, height));
            assert_eq!(case.read(x, y), texel, "frame {frame}'s first texel");
            let (last_x, last_y) = (x + width - 1, y + height - 1);
            assert_eq!(case.read(last_x, last_y), texel, "frame {frame}'s last texel");
        }
    });
}

#[test]
fn surface_coherent_a_screenshot_reads_every_texel_at_its_truth() {
    on_surface(true, |case| {
        case.draw(RED, None);
        for at in 0..8 {
            case.draw(GREEN, scissor(at * 100, at * 30, 40, 10));
        }
        for y in 0..HEIGHT {
            for x in (0..WIDTH).step_by(7) {
                let inside = (0..8).any(|at| {
                    (at * 100..at * 100 + 40).contains(&x) && (at * 30..at * 30 + 10).contains(&y)
                });
                let want = if inside { GREEN_TEXEL } else { RED_TEXEL };
                assert_eq!(case.read(x, y), want, "at {x}, {y}");
            }
        }
        assert!(case.count("traps") <= 2, "{} traps", case.count("traps"));
        assert_eq!(case.fake.armed_pages(), 0);
    });
}

#[test]
fn surface_coherent_cpu_write_then_gpu_read() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.write(7, 7, [1, 2, 3, 4]);
        assert_eq!(case.fake.mark(case.base() + 7 * PAGE), Some(Mark::Open));
        assert_eq!(case.through_image(7, 7), [1, 2, 3, 0], "the image took the write");
        assert_eq!(case.through_image(8, 7), [0, 0, 255, 0], "and the page's other texels hold");
        // A later write opens it again.
        case.write(7, 7, [5, 6, 7, 8]);
        assert_eq!(case.through_image(7, 7), [5, 6, 7, 0]);
        assert_eq!(case.count("copy_ins"), 3);
    });
}

/// Two textures over one surface: a CPU read traps, and what the second made is in the pages.
#[test]
fn surface_coherent_a_cpu_read_gets_what_a_second_texture_made() {
    on_surface(true, |case| {
        let second = case.second_texture();
        case.draw(RED, None);
        case.draw_on(&second, GREEN);
        assert_eq!(case.read(9, 9), GREEN_TEXEL);
    });
}

/// A trap reaches one surface, and a second texture's image over the pages must hear of the write.
/// The lanes' clock is off, as it is for any texture that trusts the traps.
#[test]
fn surface_coherent_a_second_texture_reads_each_cpu_write() {
    on_surface(true, |case| {
        let second = case.second_texture();
        case.draw(RED, None);
        assert_eq!(case.through(&second, 7, 7), [0, 0, 255, 0], "its image holds the bytes");
        case.write(7, 7, [1, 2, 3, 4]);
        assert_eq!(case.through(&second, 7, 7), [1, 2, 3, 0]);
        // That read held the pages again: this write traps too, and it hears.
        case.write(7, 7, [5, 6, 7, 8]);
        assert_eq!(case.through(&second, 7, 7), [5, 6, 7, 0]);
    });
}

/// A draw that reads the surface it renders reads a copy of the image, not of the pages: what lies
/// ahead in the image stays there, though the draw reads it, and comes back at the guest's read.
#[test]
fn surface_coherent_a_draw_that_reads_its_surface_leaves_it_ahead() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(5, 5), RED_TEXEL);
        for _ in 0..3 {
            case.draw(GREEN, None);
            case.reads_itself(LoadAction::Load, [0, 0, 8, 8]);
            assert_eq!(case.behind(1, 1), RED_TEXEL, "nothing went through the pages");
        }
        assert_eq!(case.count("flushes"), 0, "no GPU work for the pages");
        assert_eq!(case.read(1, 1), GREEN_TEXEL, "the draw read what lay ahead");
        assert_eq!(case.read(100, 100), GREEN_TEXEL);
    });
}

/// A pass that clears the surface and reads it reads it as it was, a CPU write of it among that:
/// its image takes the write though the clear would need no copy in.
#[test]
fn surface_coherent_a_clear_that_reads_its_surface_reads_a_cpu_write() {
    on_surface(true, |case| {
        case.draw(GREEN, None);
        case.read(0, 0);
        case.write(7, 7, [1, 2, 3, 4]);
        case.reads_itself(LoadAction::Clear, [0, 0, 16, 16]);
        assert_eq!(case.read(7, 7), [1, 2, 3, 4]);
        assert_eq!(case.read(1, 1), GREEN_TEXEL);
        assert_eq!(case.read(100, 100), [0, 0, 0, 255], "cleared outside the draw");
    });
}

/// Without traps the image holds only what its commands asked for: a draw that reads past what its
/// pass loads gets it all the same.
#[test]
fn surface_lazy_a_draw_that_reads_its_surface_reads_past_its_scissor() {
    on_surface(false, |case| {
        case.draw(GREEN, None);
        wait_for_pages(&case, 1, 1, GREEN_TEXEL);
        case.reads_itself(LoadAction::Load, [4, 4, 8, 8]);
        case.draw(RED, scissor(4, 4, 4, 4));
        wait_for_pages(&case, 5, 5, RED_TEXEL);
        assert_eq!(case.behind(3, 3), GREEN_TEXEL);
    });
}

/// A CPU writer down the whole surface stops once: a probe per page would stall it for a surface
/// this size, and on a real guest every probe walks every tracked surface.
#[test]
fn surface_coherent_a_cpu_writer_stops_once() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        case.draw(GREEN, None);
        for y in 0..HEIGHT {
            case.write(1, y, [1, 2, 3, 4]);
        }
        assert_eq!(case.count("writes"), 1);
        assert_eq!(case.through_image(1, 0), [1, 2, 3, 0], "the image took the writes");
        assert_eq!(case.through_image(1, HEIGHT - 1), [1, 2, 3, 0]);
        assert_eq!(case.through_image(0, HEIGHT - 1), [0, 255, 0, 0], "and what the GPU made holds");
    });
}

#[test]
fn surface_coherent_gpu_write_then_cpu_read_then_gpu_again() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(1, 1), RED_TEXEL);
        case.draw(GREEN, scissor(0, 0, 8, 8));
        assert_eq!(case.read(1, 1), GREEN_TEXEL);
        case.draw(RED, scissor(0, 0, 4, 4));
        assert_eq!(case.read(1, 1), RED_TEXEL);
        assert_eq!(case.read(5, 5), GREEN_TEXEL);
    });
}

/// A write before the command buffer that holds a GPU write completes: the merge keeps it.
#[test]
fn surface_coherent_a_cpu_write_outlasts_a_write_in_flight() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        let command_buffer = case.queue.command_buffer().unwrap();
        case.pass(&command_buffer, GREEN, scissor(0, 7, 64, 1));
        case.write(9, 7, [1, 2, 3, 4]);
        assert_eq!(case.fake.mark(case.base() + 7 * PAGE), Some(Mark::Open));
        run(&command_buffer);
        assert_eq!(case.fake.mark(case.base() + 7 * PAGE), Some(Mark::Frozen), "merged at a touch");
        assert_eq!(case.read(9, 7), [1, 2, 3, 4], "the CPU's texel");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the GPU's around it");
        assert_eq!(case.count("merges"), 1);
    });
}

/// A write followed by a GPU reader of the bytes through another import: no flush over it.
#[test]
fn surface_coherent_a_cpu_write_outlives_a_copy_back() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        case.draw(GREEN, scissor(0, 0, 64, 16));
        case.write(9, 7, [1, 2, 3, 4]);
        let read = gpu_read(&case.queue, &case.other_import(), 7 * ROW + 32..7 * ROW + 40);
        assert_eq!(read[..4], GREEN_TEXEL);
        assert_eq!(read[4..], [1, 2, 3, 4]);
        assert_eq!(case.count("overwrite_risk"), 0);
    });
}

#[test]
fn surface_coherent_a_page_reached_as_its_markers_moved_goes_back_to_the_image() {
    on_surface(true, |case| {
        case.draw(RED, None);
        let page = case.base() + 3 * PAGE;
        case.fake.came.lock().unwrap().push(page);
        case.read(0, 0);
        // The guest's write landed unseen in the window.
        case.mapping.write((3 * ROW) as usize, &[9, 9, 9, 9]);
        assert_eq!(case.through_image(0, 3), [9, 9, 9, 0]);
        assert_eq!(case.count("came"), 1);
    });
}

#[test]
fn surface_coherent_a_page_refused_its_arm_syncs_at_once_and_goes_back_to_the_image() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        case.fake.refused.lock().unwrap().push(case.base() + 3 * PAGE);
        case.draw(GREEN, scissor(0, 0, 16, 16));
        assert_eq!(case.behind(0, 3), GREEN_TEXEL, "no trap comes for that page");
        assert_eq!(case.fake.armed_pages(), 0, "the rectangle went with it");
        // A refused page was read, and stays held (read-only in QEMU's census): no write of the
        // guest's to take, so nothing goes back to the image.
        assert_eq!(case.count("came"), 0);
        assert_eq!(case.count("refused_reads"), 1);
        assert_eq!(case.through_image(100, 3), [0, 0, 255, 0], "the older texels");
    });
}

/// Production 2026-11-13 (a Device panel capture reading an iPhone's screen): a batch held for a
/// signal, a write of another queue's committed over row 7, then an arm refused a page the guest
/// was reading, as a third command buffer's draw beside it completed. A refused page counted as
/// the guest's (`came`) gave the held batch's late copy in that page's rows, with the write still
/// running there: where it had run first, the page's older bytes would land over it
/// (overwrite_risk, risk_by 3). It holds no write: nothing copies in.
#[test]
fn surface_coherent_a_page_refused_by_a_read_keeps_a_write_in_flight() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let writer = other.command_buffer().unwrap();
        writer.encode_wait_for_event((&gate).into(), 1).unwrap();
        case.pass(&writer, GREEN, scissor(0, 7, 64, 1));
        writer.commit().unwrap();
        // A draw beside it, over row 7's page, completes while the guest reads that page.
        case.fake.refused.lock().unwrap().push(case.base() + (7 * ROW / PAGE) * PAGE);
        let third = case.device.new_command_queue().unwrap();
        let beside = third.command_buffer().unwrap();
        case.pass(&beside, RED, scissor(128, 0, 64, 16));
        run(&beside);
        hold.set_signaled_value(1);
        waiting.wait_until_completed_for(SOON).unwrap();
        gate.set_signaled_value(1);
        writer.wait_until_completed_for(SOON).unwrap();
        eprintln!("REFUSED-READ report {}", shadow_coherent::report("refused"));
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the write in flight");
        assert_eq!(case.read(0, 100), [0, 0, 255, 0], "the older texels");
        assert_eq!(case.count("overwrite_risk"), 0);
        assert_eq!(case.count("came"), 0);
        assert_eq!(case.count("refused_reads"), 1);
    });
}

#[test]
fn surface_coherent_a_reader_through_another_import_reads_the_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(gpu_read(&case.queue, &case.other_import(), 0..4), RED_TEXEL);
        assert_eq!(case.count("flushes"), 0, "done work goes on the CPU");
        assert_eq!(case.fake.armed_pages(), 0);
    });
}

#[test]
fn surface_coherent_a_later_encoder_of_the_writer_reads_the_writes() {
    on_surface(true, |case| {
        let other = case.other_import();
        let copy = case.device.new_buffer(4, ResourceOptions::shared()).unwrap();
        let command_buffer = case.queue.command_buffer().unwrap();
        case.pass(&command_buffer, RED, None);
        let mut blit = command_buffer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&other, 0, &copy, 0, 4).unwrap();
        blit.end_encoding().unwrap();
        run(&command_buffer);
        // SAFETY: a `Shared` buffer no command uses now.
        let read = unsafe { std::slice::from_raw_parts(copy.contents().unwrap().as_ptr(), 4) };
        assert_eq!(read, RED_TEXEL);
    });
}

#[test]
fn surface_coherent_passes_of_one_command_buffer_stay_ahead() {
    on_surface(true, |case| {
        let command_buffer = case.queue.command_buffer().unwrap();
        case.pass(&command_buffer, RED, None);
        case.pass(&command_buffer, GREEN, scissor(0, 0, WIDTH / 2, HEIGHT));
        run(&command_buffer);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "no copy at the second encoder");
        assert_eq!(case.read(5, 5), GREEN_TEXEL);
        assert_eq!(case.read(WIDTH - 5, 5), RED_TEXEL);
    });
}

#[test]
fn surface_coherent_the_display_samples_the_image() {
    on_surface(true, |case| {
        case.draw(RED, None);
        let other = {
            let mut d = TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, WIDTH, HEIGHT, false);
            d.usage = TextureUsage::SHADER_READ;
            d.resource_options = case.buffer.resource_options();
            let plane = IoSurfacePlane::new(0, ROW, false);
            case.other_import().new_texture_with_iosurface_plane(&d, plane).unwrap()
        };
        let shown = other.surface_presented().expect("the surface's own texture");
        assert_eq!(case.behind(5, 5), [BEFORE; 4]);
        let read = sampled_bgra8(&case.queue, &shown, WIDTH, HEIGHT);
        assert_eq!(read[..4], RED_TEXEL);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "and it copied nothing");
        // The next writer still takes the image.
        let copies = case.count("copy_ins");
        case.draw(GREEN, scissor(0, 0, 1, 1));
        assert_eq!(case.count("copy_ins"), copies, "the display cost it no standing");
        let read = sampled_bgra8(&case.queue, &shown, WIDTH, HEIGHT);
        assert_eq!(read[..4], GREEN_TEXEL);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "still");
        assert_eq!(case.read(0, 0), GREEN_TEXEL);
    });
}

/// A compositor's texture over the surface it reads, made after the texture that renders it: one
/// image for the bytes (`surface_twin.rs`), so its read meets no bytes.
#[test]
fn surface_twin_a_reader_takes_the_surfaces_image() {
    on_surface(true, |case| {
        let twins = shadow_lazy::ahead_counts().twins;
        let reader = case.reader(PixelFormat::BGRA8Unorm);
        assert_eq!(shadow_lazy::ahead_counts().twins, twins + 1);
        case.draw(RED, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], RED_TEXEL);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "nothing went back for the read");
        assert_eq!(case.count("flushes"), 0);
        case.draw(GREEN, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], GREEN_TEXEL);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "still");
        assert_eq!(case.read(5, 5), GREEN_TEXEL, "and the guest reads what lay ahead");
    });
}

/// The reader on a queue of its own, as a compositor's task has, while the write it reads is in
/// flight: the one image's key orders them.
#[test]
fn surface_twin_a_read_waits_for_a_write_on_another_queue() {
    on_surface(true, |case| {
        let reader = case.reader(PixelFormat::BGRA8Unorm);
        let other = case.device.new_command_queue().unwrap();
        for (color, texel) in [(RED, RED_TEXEL), (GREEN, GREEN_TEXEL), (RED, RED_TEXEL)] {
            let command_buffer = case.queue.command_buffer().unwrap();
            case.pass(&command_buffer, color, None);
            command_buffer.commit().unwrap();
            assert_eq!(sampled_bgra8(&other, &reader, WIDTH, HEIGHT)[..4], texel);
        }
    });
}

/// What the guest writes reaches a reader of the image through its traps.
#[test]
fn surface_twin_a_reader_reads_a_cpu_write() {
    on_surface(true, |case| {
        let reader = case.reader(PixelFormat::BGRA8Unorm);
        case.draw(RED, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], RED_TEXEL);
        case.write(0, 0, [1, 2, 3, 255]);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], [1, 2, 3, 255]);
    });
}

/// A reader's format is its own view of the image: the sRGB twin decodes what the first stored.
#[test]
fn surface_twin_a_reader_views_the_image_in_its_own_format() {
    on_surface(true, |case| {
        let twins = shadow_lazy::ahead_counts().twins;
        let reader = case.reader(PixelFormat::BGRA8UnormSRGB);
        assert_eq!(shadow_lazy::ahead_counts().twins, twins + 1);
        case.draw([0.5, 0.5, 0.5, 1.0], None);
        let read = sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT);
        // 0x80 decodes to 0.2158.
        assert!(read[0].abs_diff(55) <= 1, "decoded to {}", read[0]);
        assert_eq!(read[3], 255);
    });
}

/// A reader's swizzle is its own too: the texture that renders keeps its channels.
#[test]
fn surface_twin_a_reader_keeps_its_swizzle() {
    on_surface(true, |case| {
        let mut d = case.reader_descriptor(PixelFormat::BGRA8Unorm);
        d.swizzle = TextureSwizzleChannels {
            red: TextureSwizzle::Blue,
            green: TextureSwizzle::Green,
            blue: TextureSwizzle::Red,
            alpha: TextureSwizzle::Alpha,
        };
        let reader = case.over_other_import(&d);
        case.draw(RED, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], [255, 0, 0, 255]);
        assert_eq!(sampled_bgra8(&case.queue, case.texture(), WIDTH, HEIGHT)[..4], RED_TEXEL);
    });
}

/// The display finds the image through the reader once the texture it was made for went.
#[test]
fn surface_twin_the_display_finds_the_image_through_a_reader() {
    on_surface(true, |case| {
        let mapping = Mapping::anonymous(case.len);
        mapping.fill(BEFORE);
        let first_bytes = surface_buffer(case.device, &mapping, case.len);
        let mut d = case.reader_descriptor(PixelFormat::BGRA8Unorm);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let plane = IoSurfacePlane::new(0, ROW, false);
        let first = first_bytes.new_texture_with_iosurface_plane(&d, plane).unwrap();
        d.usage = TextureUsage::SHADER_READ;
        let other = surface_buffer(case.device, &mapping, case.len);
        let reader = other.new_texture_with_iosurface_plane(&d, plane).unwrap();
        case.draw_on(&first, RED);
        drop(first);
        let shown = reader.surface_presented().expect("the reader stands for the first");
        assert_eq!(sampled_bgra8(&case.queue, &shown, WIDTH, HEIGHT)[..4], RED_TEXEL);
        assert_eq!(mapping.read(0..4), [BEFORE; 4], "and it copied nothing");
    });
}

/// A format the image takes no view of keeps a texture of its own, and reads the right texels.
#[test]
fn surface_twin_a_format_the_image_does_not_list_stays_apart() {
    on_surface(true, |case| {
        let twins = shadow_lazy::ahead_counts().twins;
        let reader = case.reader(PixelFormat::RGBA8Unorm);
        assert_eq!(shadow_lazy::ahead_counts().twins, twins);
        case.draw(RED, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], [255, 0, 0, 255]);
    });
}

/// A reader outlives the texture and the buffer the image was made for: the image, its standing
/// and its way back to the pages stay.
#[test]
fn surface_twin_a_reader_outlives_the_first_texture() {
    on_surface(true, |case| {
        let mapping = Mapping::anonymous(case.len);
        mapping.fill(BEFORE);
        let first_bytes = surface_buffer(case.device, &mapping, case.len);
        let mut d = case.reader_descriptor(PixelFormat::BGRA8Unorm);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let plane = IoSurfacePlane::new(0, ROW, false);
        let first = first_bytes.new_texture_with_iosurface_plane(&d, plane).unwrap();
        d.usage = TextureUsage::SHADER_READ;
        let other = surface_buffer(case.device, &mapping, case.len);
        let reader = other.new_texture_with_iosurface_plane(&d, plane).unwrap();
        case.draw_on(&first, RED);
        drop(first);
        drop(first_bytes);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], RED_TEXEL);
        assert_eq!(mapping.read(0..4), [BEFORE; 4], "it stays ahead");
        shadow_coherent::fault(mapping.pointer().as_ptr() as u64, false);
        assert_eq!(mapping.read(0..4), RED_TEXEL, "and comes back through the reader's hold");
        // A guest's write goes in through the first texture's buffer, which the reader holds.
        shadow_coherent::fault(mapping.pointer().as_ptr() as u64, true);
        mapping.write(0, &[1, 2, 3, 255]);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], [1, 2, 3, 255]);
    });
}

/// What a copy back's GPU time is taken to be: 1 ns a MiB leaves nothing a surface's traps can pay
/// for, so every sync costs more than it saved; a second a MiB, the other way.
const COPIES_COST_NOTHING: &str = "1";
const COPIES_COST_A_SECOND: &str = "1000000000";

#[test]
fn surface_coherent_a_frequent_reader_goes_back_to_copies() {
    on_surface(true, |case| {
        live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_NOTHING));
        live::set("surface_coherent_hold_s", Some("60"));
        for _ in 0..12 {
            case.draw(RED, None);
            case.read(0, 0);
            case.draw(GREEN, None);
            case.read(0, 0);
        }
        assert!(case.count("demotions") >= 1);
        // Copied back per frame now: no trap, no armed page.
        case.draw(RED, None);
        assert_eq!(case.fake.armed_pages(), 0);
        assert_eq!(case.behind(5, 5), RED_TEXEL);
    });
}

/// The signature of a window on real macOS: a sync of the whole surface per frame, with no trap, no
/// copy back and no copy in, from a compositor sampling the surface through its own import.
#[test]
fn surface_coherent_a_compositor_syncs_every_frame_with_no_trap() {
    on_surface(true, |case| {
        live::set("surface_coherent_demote", Some("0"));
        let other = case.other_import();
        for frame in 0..8u64 {
            let (color, texel) = if frame % 2 == 0 { (RED, RED_TEXEL) } else { (GREEN, GREEN_TEXEL) };
            case.draw(color, None);
            assert_eq!(gpu_read(&case.queue, &other, 0..4), texel, "frame {frame}");
        }
        assert_eq!(case.count("defers"), case.count("regions"), "a whole sync a defer");
        assert_eq!(case.count("gpu_read"), 8, "the reader's commit asked each of them");
        for none in ["traps", "flushes", "presents"] {
            assert_eq!(case.count(none), 0, "{none}");
        }
        assert!(case.count("copy_ins") <= 1, "the first use's alone");
    });
}

/// A window under a compositor, below the frame rate a window of frames would see, with no trap:
/// out after two syncs, and what it shows stays right.
#[test]
fn surface_coherent_a_compositor_alone_demotes_a_slow_window() {
    on_surface(true, |case| {
        live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_NOTHING));
        live::set("surface_coherent_hold_s", Some("60"));
        let other = case.other_import();
        for frame in 0..6u64 {
            let (color, texel) = if frame % 2 == 0 { (RED, RED_TEXEL) } else { (GREEN, GREEN_TEXEL) };
            case.draw(color, None);
            assert_eq!(gpu_read(&case.queue, &other, 0..4), texel, "frame {frame}");
            std::thread::sleep(Duration::from_millis(40));
        }
        assert_eq!(case.count("traps"), 0);
        assert_eq!(case.count("demotions"), 1, "by the ledger alone");
        assert!(case.count("regions") <= 3, "out quickly: {} syncs", case.count("regions"));
        assert_eq!(case.fake.armed_pages(), 0, "eager from there");
    });
}

/// The same reader where the copies it replaces cost more: trapping pays, so it stays.
#[test]
fn surface_coherent_a_surface_that_pays_stays() {
    on_surface(true, |case| {
        live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_A_SECOND));
        let other = case.other_import();
        for _ in 0..8 {
            case.draw(RED, None);
            gpu_read(&case.queue, &other, 0..4);
        }
        assert_eq!(case.count("demotions"), 0);
    });
}

/// A display surface no one reads: defers with no sync, nothing to judge at any copy cost.
#[test]
fn surface_coherent_a_surface_nothing_reads_stays() {
    on_surface(true, |case| {
        live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_NOTHING));
        for _ in 0..64 {
            case.draw(RED, None);
        }
        assert_eq!(case.count("demotions"), 0);
        assert_eq!(case.count("regions"), 0);
        assert!(case.fake.armed_pages() > 0, "still ahead");
    });
}

/// Back from a time out and still costing: the next one is longer.
#[test]
fn surface_coherent_a_surface_back_too_soon_stays_out_longer() {
    on_surface(true, |case| {
        live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_NOTHING));
        live::set("surface_coherent_hold_s", Some("1"));
        let other = case.other_import();
        let frame = |color| {
            case.draw(color, None);
            gpu_read(&case.queue, &other, 0..4);
        };
        (0..4).for_each(|_| frame(RED));
        assert_eq!(case.count("demotions"), 1);
        std::thread::sleep(Duration::from_millis(1100));
        (0..4).for_each(|_| frame(GREEN));
        assert_eq!(case.count("demotions"), 2, "it came back, and it does not pay yet");
        std::thread::sleep(Duration::from_millis(1100));
        let eager = case.count("eager_frames");
        frame(RED);
        assert_eq!(case.count("eager_frames"), eager + 1, "two seconds, this time");
        assert_eq!(case.count("demotions"), 2);
    });
}

/// A demoted surface keeps every guarantee: a stale byte is no cheaper for being out.
#[test]
fn surface_coherent_a_demoted_surface_stays_correct() {
    on_surface(true, |case| {
        live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_NOTHING));
        live::set("surface_coherent_hold_s", Some("60"));
        let other = case.other_import();
        for _ in 0..4 {
            case.draw(RED, None);
            gpu_read(&case.queue, &other, 0..4);
        }
        assert_eq!(case.count("demotions"), 1);
        case.draw(GREEN, None);
        assert_eq!(gpu_read(&case.queue, &other, 0..4), GREEN_TEXEL, "a GPU reader");
        assert_eq!(case.read(9, 9), GREEN_TEXEL, "the guest's CPU");
        case.write(0, 0, RED_TEXEL);
        assert_eq!(case.read(0, 0), RED_TEXEL, "and its own write");
        case.draw(GREEN, scissor(4, 4, 4, 4));
        assert_eq!(case.read(0, 0), RED_TEXEL, "a later draw beside it keeps the write");
        assert_eq!(case.read(5, 5), GREEN_TEXEL);
    });
}

#[test]
fn surface_coherent_unmap_during_deferred_syncs_and_lets_go() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.behind(5, 5), [BEFORE; 4]);
        assert!(shadow_coherent::unmapping(case.range()), "no work runs");
        assert_eq!(case.behind(5, 5), RED_TEXEL, "landed while the pages are the guest's");
        assert_eq!(case.fake.armed_pages(), 0);
        shadow_coherent::unmapped(case.range());
        assert_eq!(shadow_coherent::report("after").matches("\"tracked\":true").count(), 0);
    });
}

#[test]
fn surface_coherent_unmap_with_work_running_is_busy() {
    on_surface(true, |case| {
        case.draw(RED, None);
        let hold = case.device.new_shared_event().unwrap();
        let command_buffer = case.queue.command_buffer().unwrap();
        command_buffer.encode_wait_for_event((&hold).into(), 1).unwrap();
        case.pass(&command_buffer, GREEN, None);
        command_buffer.commit().unwrap();
        let start = Instant::now();
        assert!(!shadow_coherent::unmapping(case.range()), "work runs");
        assert_eq!(case.behind(5, 5), RED_TEXEL, "what is done landed");
        assert!(start.elapsed() < Duration::from_millis(500), "nothing waited");
        hold.set_signaled_value(1);
        command_buffer.wait_until_completed_for(SOON).unwrap();
        assert!(shadow_coherent::unmapping(case.range()));
        assert_eq!(case.behind(5, 5), GREEN_TEXEL);
    });
}

#[test]
fn surface_coherent_a_remap_over_deferred_writes_lands_them_first() {
    on_surface(true, |case| {
        case.draw(RED, None);
        let start = std::ptr::NonNull::new(case.mapping.pointer().as_ptr().cast()).unwrap();
        case.device.host_range_remapped(start, case.len as u64);
        assert_eq!(case.behind(5, 5), RED_TEXEL);
        assert_eq!(case.fake.armed_pages(), 0, "and it stops trapping");
        // On as a plain lazy surface: nothing left ahead.
        case.draw(GREEN, None);
        assert_eq!(case.behind(5, 5), GREEN_TEXEL);
    });
}

#[test]
fn surface_coherent_a_reset_writes_nothing() {
    on_surface(true, |case| {
        case.draw(RED, None);
        shadow_coherent::reset();
        assert_eq!(case.behind(5, 5), [BEFORE; 4]);
        assert_eq!(shadow_coherent::report("after").matches("\"tracked\":true").count(), 0);
    });
}

#[test]
fn surface_coherent_switched_off_lands_everything() {
    on_surface(true, |case| {
        case.draw(RED, None);
        live::set("surface_coherent", None);
        let start = Instant::now();
        // The report waits for a sync under way, as an unmap does.
        while shadow_coherent::report("off").contains("\"tracked\":true") {
            assert!(start.elapsed() < SOON, "the clock lands it");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(case.behind(5, 5), RED_TEXEL);
        assert_eq!(case.behind(WIDTH - 1, HEIGHT - 1), RED_TEXEL);
    });
}

/// A texture of a mapped surface that goes while ahead: `surface_lazy_present` drops what it left
/// (`shadow_lazy::Lazy::flush`), and nothing writes those pages again.
#[test]
fn surface_lazy_present_loses_writes_of_a_released_texture() {
    on_surface(false, |mut case| {
        case.draw(RED, None);
        case.texture = None;
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "the writes went with the texture");
    });
}

#[test]
fn surface_coherent_keeps_writes_of_a_released_texture() {
    on_surface(true, |mut case| {
        case.draw(RED, None);
        case.texture = None;
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(case.read(5, 5), RED_TEXEL);
    });
}

#[test]
fn surface_coherent_copies_back_no_texel_it_does_not_hold() {
    on_surface(true, |case| {
        case.draw_replacing(RED, scissor(0, 0, 8, 8));
        case.draw_replacing(GREEN, scissor(WIDTH - 8, HEIGHT - 8, 8, 8));
        gpu_read(&case.queue, &case.other_import(), 0..4);
        assert_eq!(case.read(WIDTH / 2, HEIGHT / 2), [BEFORE; 4]);
        assert_eq!(case.read(1, 1), RED_TEXEL);
        assert_eq!(case.read(WIDTH - 1, HEIGHT - 1), GREEN_TEXEL);
    });
}

/// With the switch off and marks installed, a surface runs as `surface_lazy` alone.
/// What a frame costs at 3200x1800, with the display sampling the surface and, where `read`, the
/// guest's CPU reading what changed: eager copies, `surface_lazy_present_all`, and this.
#[test]
fn surface_coherent_cost_of_a_frame() {
    const W: u64 = 3200;
    const H: u64 = 1800;
    const R: u64 = 12800;
    const WARM: usize = 30;
    const FRAMES: usize = 120;
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Mode {
        Eager,
        LazyPresent,
        Coherent,
    }
    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }
    for (name, damage, read) in [
        ("1x1", scissor(1000, 700, 1, 1), false),
        ("400x300", scissor(1000, 700, 400, 300), false),
        ("1600x900", scissor(400, 400, 1600, 900), false),
        ("whole", None, false),
        ("400x300 cpu read", scissor(1000, 700, 400, 300), true),
    ] {
        for mode in [Mode::Eager, Mode::LazyPresent, Mode::Coherent] {
            on_surface_of([W, H, R], mode == Mode::Coherent, mode != Mode::Eager, |case| {
                let mut d = TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, W, H, false);
                d.usage = TextureUsage::SHADER_READ;
                d.resource_options = case.buffer.resource_options();
                let plane = IoSurfacePlane::new(0, R, false);
                let other = case.other_import().new_texture_with_iosurface_plane(&d, plane).unwrap();
                let (samples, nearest) = bgra8_sampling(case.device);
                let [mut drew, mut shown, mut gpu] = [Vec::new(), Vec::new(), Vec::new()];
                for i in 0..WARM + FRAMES {
                    let color = if i % 2 == 0 { RED } else { GREEN };
                    let start = Instant::now();
                    let command_buffer = case.queue.command_buffer().unwrap();
                    case.pass(&command_buffer, color, damage);
                    run(&command_buffer);
                    let middle = Instant::now();
                    let display = other.surface_presented().unwrap_or_else(|| other.clone());
                    drawn_small(&case.queue, &samples, &nearest, &display);
                    if read {
                        let [x, y] = damage.map_or([0, 0], |d| [d.x, d.y]);
                        assert_eq!(case.read(x, y), if color == RED { RED_TEXEL } else { GREEN_TEXEL });
                    }
                    if i >= WARM {
                        drew.push((middle - start).as_secs_f64() * 1e3);
                        shown.push(middle.elapsed().as_secs_f64() * 1e3);
                        let ends = command_buffer.gpu_end_time().unwrap();
                        gpu.push((ends - command_buffer.gpu_start_time().unwrap()) * 1e3);
                    }
                }
                let [drew, shown, gpu] = [median(drew), median(shown), median(gpu)];
                eprintln!("cost {name}: {mode:?} draw {drew:.2} ms (gpu {gpu:.2}), then {shown:.2} ms");
                if mode == Mode::Coherent {
                    let report = shadow_coherent::report("cost");
                    eprintln!("cost {name}: {}", report.lines().last().unwrap_or_default());
                }
            });
        }
    }
}

/// A window: its whole surface drawn and a compositor sampling it through its own import, each
/// frame. What a demoted surface costs beside a surface that never trapped: its image stays in
/// memory placed for host reads. `--nocapture`.
#[test]
fn surface_coherent_cost_of_a_window() {
    const W: u64 = 3160;
    const H: u64 = 1680;
    const R: u64 = 12640;
    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }
    let modes = [
        ("demoted", true, true, "1"),
        ("off", false, true, "1"),
        ("eager", false, false, "1"),
        ("stays", true, true, "0"),
        ("demoted again", true, true, "1"),
        ("off again", false, true, "1"),
    ];
    for (name, coherent, lazy, demote) in modes {
        on_surface_of([W, H, R], coherent, lazy, |case| {
            live::set("surface_coherent_demote", Some(demote));
            live::set("surface_coherent_copy_ns_per_mib", Some(COPIES_COST_NOTHING));
            live::set("surface_coherent_hold_s", Some("60"));
            let other = case.other_import();
            let [mut frames, mut gpu] = [Vec::new(), Vec::new()];
            for i in 0..150 {
                let start = Instant::now();
                let command_buffer = case.queue.command_buffer().unwrap();
                case.pass(&command_buffer, if i % 2 == 0 { RED } else { GREEN }, None);
                run(&command_buffer);
                gpu_read(&case.queue, &other, 0..4);
                if i >= 30 {
                    frames.push(start.elapsed().as_secs_f64() * 1e3);
                    let ends = command_buffer.gpu_end_time().unwrap();
                    gpu.push((ends - command_buffer.gpu_start_time().unwrap()) * 1e3);
                }
            }
            let [frames, gpu] = [median(frames), median(gpu)];
            let (demotions, syncs) = (case.count("demotions"), case.count("regions"));
            eprintln!("\nwindow {name}: frame {frames:.2} ms, gpu {gpu:.2} ms, demotions {demotions}, syncs {syncs}");
        });
    }
}

#[test]
fn surface_coherent_off_touches_no_page() {
    on_surface(true, |case| {
        live::set("surface_coherent", None);
        let buffer = case.other_import();
        let mut d = TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, WIDTH, HEIGHT, false);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.resource_options = buffer.resource_options();
        let plane = IoSurfacePlane::new(0, ROW, false);
        let texture = buffer.new_texture_with_iosurface_plane(&d, plane).unwrap();
        let color = staged(case.device, &floats4(RED));
        let command_buffer = case.queue.command_buffer().unwrap();
        pass(&command_buffer, &texture, &case.opaque, std::slice::from_ref(&case.rect), &color, None);
        run(&command_buffer);
        assert_eq!(case.behind(5, 5), RED_TEXEL);
        assert!(case.fake.pages.lock().unwrap().is_empty());
    });
}

impl Case<'_> {
    /// Another texture over the surface's pages, as a second `MTLTexture` over an IOSurface is.
    fn second_texture(&self) -> Texture {
        let mut d =
            TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, WIDTH, HEIGHT, false);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.resource_options = self.buffer.resource_options();
        self.buffer
            .new_texture_with_iosurface_plane(&d, IoSurfacePlane::new(0, self.row, false))
            .unwrap()
    }

    /// A descriptor of a texture that only reads, at the surface's size.
    fn reader_descriptor(&self, format: PixelFormat) -> TextureDescriptor {
        let mut d = TextureDescriptor::texture_2d(format, WIDTH, HEIGHT, false);
        d.usage = TextureUsage::SHADER_READ;
        d.resource_options = self.buffer.resource_options();
        d
    }

    /// A texture of `descriptor` over a buffer of its own of the surface's pages.
    fn over_other_import(&self, descriptor: &TextureDescriptor) -> Texture {
        let plane = IoSurfacePlane::new(0, self.row, false);
        self.other_import().new_texture_with_iosurface_plane(descriptor, plane).unwrap()
    }

    fn reader(&self, format: PixelFormat) -> Texture {
        self.over_other_import(&self.reader_descriptor(format))
    }

    fn draw_on(&self, texture: &Texture, color: [f32; 4]) {
        let color = staged(self.device, &floats4(color));
        let rects = std::slice::from_ref(&self.rect);
        let command_buffer = self.queue.command_buffer().unwrap();
        pass(&command_buffer, texture, &self.opaque, rects, &color, None);
        run(&command_buffer);
    }

    /// What `texture`'s image holds at `x`, `y`, as [`Self::through_image`] finds it.
    fn through(&self, texture: &Texture, x: u64, y: u64) -> [u8; 4] {
        let color = staged(self.device, &floats4([0.0; 4]));
        let rects = std::slice::from_ref(&self.rect);
        let blending = rects_blending(self.device);
        let command_buffer = self.queue.command_buffer().unwrap();
        pass(&command_buffer, texture, &blending, rects, &color, None);
        run(&command_buffer);
        self.read(x, y)
    }

    /// One command buffer of a pass, loaded as `load` and stored, whose one draw over the pixels
    /// `[x0, y0, x1, y1)` writes what it reads of the surface at its own pixel.
    fn reads_itself(&self, load: LoadAction, [x0, y0, x1, y1]: [u64; 4]) {
        let mut d = RenderPipelineDescriptor::new(function(self.device, "tob_rect", "tob_renders.ll"));
        d.fragment = Some(function(self.device, "tob_read", "tob_renders.ll"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm));
        let state = (self.device.new_render_pipeline_state(&d, &PipelineOptions::default())).unwrap();
        let mut descriptor = RenderPassDescriptor::new();
        let attachment = &mut descriptor.color_attachments[0];
        attachment.texture = self.texture.clone();
        attachment.load_action = load;
        attachment.store_action = StoreAction::Store;
        let (x, y) = (
            |p: u64| p as f32 / WIDTH as f32 * 2.0 - 1.0,
            |p: u64| 1.0 - p as f32 / HEIGHT as f32 * 2.0,
        );
        let command_buffer = self.queue.command_buffer().unwrap();
        let mut encoder = command_buffer.render_command_encoder(&descriptor).unwrap();
        encoder.set_render_pipeline_state(&state).unwrap();
        encoder.set_vertex_bytes(&floats4([x(x0), y(y1), x(x1), y(y0)]), 0).unwrap();
        encoder.set_fragment_texture(self.texture.as_ref(), 0).unwrap();
        encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0).unwrap();
        encoder.end_encoding().unwrap();
        run(&command_buffer);
    }

    fn other_import(&self) -> Buffer {
        surface_buffer(self.device, &self.mapping, self.len)
    }

    /// One command buffer of a pass that loads nothing, as a pass that replaces what it draws does.
    fn draw_replacing(&self, color: [f32; 4], damage: Option<ScissorRect>) {
        let color = staged(self.device, &floats4(color));
        let mut descriptor = RenderPassDescriptor::new();
        let attachment = &mut descriptor.color_attachments[0];
        attachment.texture = self.texture.clone();
        attachment.load_action = LoadAction::DontCare;
        attachment.store_action = StoreAction::Store;
        let command_buffer = self.queue.command_buffer().unwrap();
        let mut encoder = command_buffer.render_command_encoder(&descriptor).unwrap();
        encoder.set_render_pipeline_state(&self.opaque).unwrap();
        encoder.set_fragment_buffer(Some(&color), 0, 0).unwrap();
        if let Some(damage) = damage {
            encoder.set_scissor_rect(damage).unwrap();
        }
        encoder.set_vertex_buffer(Some(&self.rect), 0, 0).unwrap();
        encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0).unwrap();
        encoder.end_encoding().unwrap();
        run(&command_buffer);
    }
}

/// Audit B1, the library's side: QEMU holds a texture's rows alone, and a touch of a page past them
/// names no surface. The marks it lets go of are that page's range's, none: the surface still traps.
#[test]
fn surface_coherent_a_touch_past_the_rows_leaves_the_surface_trapping() {
    on_surface_of([WIDTH, 250, ROW], true, true, |case| {
        case.draw(RED, None);
        let past = case.base() + 250 * ROW;
        assert!(past + PAGE <= case.base() + case.len as u64, "the mapping has pages past the rows");
        assert_eq!(case.fake.mark(past), None, "the marks hold the rows' pages alone");
        let armed = case.fake.armed_pages();
        assert!(armed > 0);
        let orphans = shadow_coherent::fallback_counts().orphan_faults;
        shadow_coherent::fault(past, true);
        assert_eq!(shadow_coherent::fallback_counts().orphan_faults, orphans + 1);
        assert_eq!(case.fake.armed_pages(), armed, "the surface's pages stay armed");
        assert_eq!(case.read(5, 5), RED_TEXEL);
        assert_eq!(case.count("traps"), 1);
    });
}

/// Audit P1: a host reader outside any command buffer (Reims' video encoder, scaler, JPEG) reads
/// the pages. Unasked, they are stale; asked first ([`shadow_coherent::host_reads`]), current.
#[test]
fn surface_coherent_a_host_reader_reads_the_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.behind(5, 5), [BEFORE; 4], "the pages lack the write until asked");
        let before = shadow_coherent::fallback_counts();
        shadow_coherent::host_reads(case.range());
        assert_eq!(case.behind(5, 5), RED_TEXEL);
        assert_eq!(case.behind(WIDTH - 1, HEIGHT - 1), RED_TEXEL);
        let after = shadow_coherent::fallback_counts();
        assert_eq!(after.host_reads, before.host_reads + 1);
        assert_eq!(after.host_reads_synced, before.host_reads_synced + 1);
        assert_eq!(case.count("host_read"), 1);
        assert_eq!(case.fake.armed_pages(), 0, "held after the sync");
        case.draw(GREEN, None);
        assert_eq!(case.read(5, 5), GREEN_TEXEL, "and a later write traps as ever");
    });
}

/// A host read over pages no surface traps changes nothing, and counts.
#[test]
fn surface_coherent_a_host_reader_elsewhere_costs_nothing() {
    on_surface(true, |case| {
        case.draw(RED, None);
        let before = shadow_coherent::fallback_counts();
        let end = case.range().end;
        shadow_coherent::host_reads(end..end + PAGE);
        let after = shadow_coherent::fallback_counts();
        assert_eq!(after.host_reads, before.host_reads + 1);
        assert_eq!(after.host_reads_synced, before.host_reads_synced);
        assert_eq!(case.behind(5, 5), [BEFORE; 4]);
    });
}

/// A host read while a write runs, which the guest may have heard of through a shared event: the
/// read waits for it, a bounded time.
#[test]
fn surface_coherent_a_host_read_waits_for_a_write_in_flight() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        let hold = case.device.new_shared_event().unwrap();
        let command_buffer = case.queue.command_buffer().unwrap();
        command_buffer.encode_wait_for_event((&hold).into(), 1).unwrap();
        case.pass(&command_buffer, GREEN, None);
        command_buffer.commit().unwrap();
        let release = {
            let hold = hold.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(10));
                hold.set_signaled_value(1);
            })
        };
        shadow_coherent::host_reads(case.range());
        assert_eq!(case.behind(5, 5), GREEN_TEXEL);
        release.join().unwrap();
        command_buffer.wait_until_completed_for(SOON).unwrap();
    });
}

/// Audit P1, the other way: a host writer (Reims' video decoder) writes the pages through its own
/// mapping, no trap. Told first ([`shadow_coherent::host_writes`]), the next command takes it.
#[test]
fn surface_coherent_a_host_writer_reaches_the_image() {
    on_surface(true, |case| {
        case.draw(RED, None);
        let before = shadow_coherent::fallback_counts();
        shadow_coherent::host_writes(case.range());
        assert_eq!(shadow_coherent::fallback_counts().host_writes_opened, before.host_writes_opened + 1);
        case.mapping.write((7 * ROW + 7 * 4) as usize, &[1, 2, 3, 4]);
        assert_eq!(case.through_image(7, 7), [1, 2, 3, 0], "the next command took it");
        assert_eq!(case.through_image(8, 7), [0, 0, 255, 0], "and the GPU's texels around it");
    });
}

/// Audit P2: a texture over the pages with untracked hazards, made apart from the image, reads them
/// in place: its command buffer must bring what lies ahead first.
#[test]
fn surface_coherent_an_untracked_reader_reads_the_writes() {
    on_surface(true, |case| {
        let untracked = ResourceOptions::new(
            StorageMode::Managed,
            CpuCacheMode::DefaultCache,
            HazardTrackingMode::Untracked,
        );
        // SAFETY: the mapping outlives the buffer (the case drops it first).
        let memory = unsafe { HostMemory::new(case.mapping.pointer()) };
        // SAFETY: as above.
        let bytes = unsafe {
            case.device.new_buffer_with_bytes_no_copy(memory, case.len as u64, untracked, None)
        }
        .unwrap();
        let mut d = case.reader_descriptor(PixelFormat::BGRA8Unorm);
        d.resource_options = untracked;
        let plane = IoSurfacePlane::new(0, ROW, false);
        let reader = bytes.new_texture_with_iosurface_plane(&d, plane).unwrap();
        let before = shadow_coherent::fallback_counts().met_untracked;
        case.draw(RED, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], RED_TEXEL);
        assert_eq!(shadow_coherent::fallback_counts().met_untracked, before + 1);
        case.draw(GREEN, None);
        assert_eq!(sampled_bgra8(&case.queue, &reader, WIDTH, HEIGHT)[..4], GREEN_TEXEL);
    });
}

/// A CPU read after the GPU signalled a shared event past the write, before its command buffer
/// completes: the signal promises the write (audit Q4).
#[test]
fn surface_coherent_a_cpu_read_after_a_signal_reads_the_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        case.read(0, 0);
        let signal = case.device.new_shared_event().unwrap();
        let hold = case.device.new_shared_event().unwrap();
        let command_buffer = case.queue.command_buffer().unwrap();
        case.pass(&command_buffer, GREEN, None);
        command_buffer.encode_signal_event((&signal).into(), 1).unwrap();
        command_buffer.encode_wait_for_event((&hold).into(), 1).unwrap();
        command_buffer.commit().unwrap();
        assert!(signal.wait_until_signaled_value(1, SOON), "the GPU reached the signal");
        let read = case.read(5, 5);
        hold.set_signaled_value(1);
        command_buffer.wait_until_completed_for(SOON).unwrap();
        assert_eq!(read, GREEN_TEXEL, "what the signal promised");
    });
}

/// A texture made over the pages after the first one went with writes ahead: what holds those
/// writes holds the first's image, which the new one binds (`surface_twin.rs`), and it reads them.
#[test]
fn surface_coherent_a_texture_made_after_the_first_went_reads_its_writes() {
    on_surface(true, |mut case| {
        case.draw(RED, None);
        case.texture = None;
        case.texture = Some(case.second_texture());
        case.draw(GREEN, scissor(0, 0, 8, 8));
        assert_eq!(case.read(100, 100), RED_TEXEL, "what the first left");
        assert_eq!(case.read(1, 1), GREEN_TEXEL, "what the second drew");
        case.draw(RED, scissor(0, 0, 4, 4));
        assert_eq!(case.read(1, 1), RED_TEXEL);
        assert_eq!(case.read(5, 5), GREEN_TEXEL);
    });
}

/// A texture made over the pages after the first one went with nothing ahead, so that nothing holds
/// its image: the first's surface stays tracked until the unmap, and the new one found it there and
/// never trapped, copying back per encoder for good, and its image missed the guest's writes. Now
/// the old one lets go of the pages, and the new one traps.
#[test]
fn surface_coherent_a_texture_made_after_the_first_went_traps() {
    on_surface(true, |mut case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        case.texture = None;
        case.texture = Some(case.second_texture());
        let before = shadow_coherent::fallback_counts();
        case.draw(GREEN, scissor(0, 0, 8, 8));
        let after = shadow_coherent::fallback_counts();
        assert_eq!(after.closed_by_overlap, before.closed_by_overlap, "the new one traps");
        assert_eq!(after.retired_dead, before.retired_dead + 1, "the old one went");
        assert!(case.fake.armed_pages() > 0, "and leaves its writes ahead");
        assert_eq!(case.read(1, 1), GREEN_TEXEL);
        assert_eq!(case.read(100, 100), RED_TEXEL);
        case.write(9, 9, [1, 2, 3, 4]);
        assert_eq!(case.through_image(9, 9), [1, 2, 3, 0], "its image takes the guest's writes");
    });
}

/// Pages unmapped, then mapped again for a new surface: it traps, with no claim of the old.
#[test]
fn surface_coherent_pages_mapped_again_trap_for_the_new_surface() {
    on_surface(true, |mut case| {
        case.draw(RED, None);
        assert!(shadow_coherent::unmapping(case.range()));
        shadow_coherent::unmapped(case.range());
        case.fake.unmapped();
        case.texture = None;
        case.mapping.fill(BEFORE);
        let bytes = case.other_import();
        let mut d = TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, WIDTH, HEIGHT, false);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.resource_options = bytes.resource_options();
        let plane = IoSurfacePlane::new(0, ROW, false);
        case.texture = Some(bytes.new_texture_with_iosurface_plane(&d, plane).unwrap());
        let before = shadow_coherent::fallback_counts();
        case.draw(GREEN, scissor(0, 0, 8, 8));
        let after = shadow_coherent::fallback_counts();
        assert_eq!(after.closed_by_overlap, before.closed_by_overlap, "the old one left no claim");
        assert!(case.fake.armed_pages() > 0, "the new surface traps");
        assert_eq!(case.read(1, 1), GREEN_TEXEL);
        assert_eq!(case.read(100, 100), [BEFORE; 4], "and none of the old one's writes came back");
    });
}

/// A reader of the pages on another device (another task's, as `device_lend` makes): its commit
/// must bring what lies ahead, as one on the writer's device does.
#[test]
fn surface_coherent_a_reader_on_another_device_reads_the_writes() {
    on_surface(true, |case| {
        let cache = ScratchCache::new().unwrap();
        let messages = Messages::default();
        let other = validated_device_with(TEST_DEVICE, &messages, cache.path(), |o| {
            o.policy.host_page_textures = HostPageTexturePolicy::InPlace;
        })
        .unwrap();
        case.draw(RED, None);
        let bytes = surface_buffer(&other, &case.mapping, case.len);
        let queue = other.new_command_queue().unwrap();
        assert_eq!(gpu_read(&queue, &bytes, 0..4), RED_TEXEL);
        drop(bytes);
        drop(queue);
        drop(other);
        let reported = messages.take();
        assert!(reported.is_empty(), "the layer reported: {reported:#?}");
    });
}

/// The guest reads the texel at `offset` of the pages from `base` on another thread (a listener's):
/// a marked page stops it first, as [`Case::read`]'s.
fn guest_read_at(fake: &Fake, base: u64, offset: u64) -> [u8; 4] {
    let addr = base + offset;
    if matches!(
        fake.mark(addr & !(PAGE - 1)),
        Some(Mark::Armed | Mark::Frozen)
    ) {
        shadow_coherent::fault(addr, false);
    }
    // SAFETY: the case's mapping outlives every listener the lanes post (each waits for it).
    unsafe { std::ptr::read_volatile(addr as *const [u8; 4]) }
}

/// E1: a shared event signalled by a command buffer after the one that wrote, on the queue, whose
/// completion has not been seen yet (a completed handler of an earlier command buffer holds the
/// completions back): once the value is seen, by a read of the counter, a host wait or a listener,
/// the writes are in the pages. Before, the value rose with the semaphore and the completion turn
/// saw the signal before it armed the writer's pages, which stayed held with the older bytes.
#[test]
fn surface_coherent_a_signal_after_the_writer_reads_its_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(5, 5), RED_TEXEL);
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let first = case.queue.command_buffer().unwrap();
        (first.add_completed_handler(Box::new(move |_: &CommandBuffer| {
            let _ = gate.recv_timeout(SOON);
        })))
        .unwrap();
        first.commit().unwrap();
        let writer = case.queue.command_buffer().unwrap();
        case.pass(&writer, GREEN, None);
        writer.commit().unwrap();
        let signal = case.device.new_shared_event().unwrap();
        let listener = SharedEventListener::new();
        let (heard, hear) = std::sync::mpsc::channel();
        let (fake, base) = (case.fake.clone(), case.base());
        signal.notify_listener(
            &listener,
            1,
            Box::new(move |_: &SharedEvent, _| {
                let _ = heard.send(guest_read_at(&fake, base, 5 * ROW + 5 * 4));
            }),
        );
        let signaller = case.queue.command_buffer().unwrap();
        signaller.encode_signal_event((&signal).into(), 1).unwrap();
        signaller.commit().unwrap();
        let start = Instant::now();
        let mut early = None;
        while start.elapsed() < Duration::from_millis(300) {
            if signal.signaled_value() >= 1 {
                early = Some(case.read(5, 5));
                break;
            }
            std::thread::yield_now();
        }
        let _ = go.send(());
        assert!(
            signal.wait_until_signaled_value(1, SOON),
            "the GPU reached the signal"
        );
        let late = case.read(5, 5);
        let listened = hear.recv_timeout(SOON).unwrap();
        for command_buffer in [&first, &writer, &signaller] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        assert_eq!(
            early.unwrap_or(GREEN_TEXEL),
            GREEN_TEXEL,
            "the counter showed the signal"
        );
        assert_eq!(listened, GREEN_TEXEL, "the listener heard the signal");
        assert_eq!(late, GREEN_TEXEL, "a host wait returned for the signal");
    });
}

/// E1 through a plain event: the writer signals an `MTLEvent` after its pass and then waits; a
/// command buffer on another queue waits for that event and signals a shared one. The shared
/// event's value promises the writer's pass, whose command buffer has not completed.
#[test]
fn surface_coherent_a_plain_event_chain_reads_the_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(5, 5), RED_TEXEL);
        let plain = case.device.new_event().unwrap();
        let signal = case.device.new_shared_event().unwrap();
        let hold = case.device.new_shared_event().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = case.queue.command_buffer().unwrap();
        case.pass(&writer, GREEN, None);
        writer.encode_signal_event((&plain).into(), 1).unwrap();
        writer.encode_wait_for_event((&hold).into(), 1).unwrap();
        writer.commit().unwrap();
        let relay = other.command_buffer().unwrap();
        relay.encode_wait_for_event((&plain).into(), 1).unwrap();
        relay.encode_signal_event((&signal).into(), 1).unwrap();
        relay.commit().unwrap();
        let seen = signal.wait_until_signaled_value(1, SOON);
        let read = case.read(5, 5);
        hold.set_signaled_value(1);
        writer.wait_until_completed_for(SOON).unwrap();
        relay.wait_until_completed_for(SOON).unwrap();
        assert!(seen, "the relay signalled");
        assert_eq!(read, GREEN_TEXEL, "what the chain promised");
    });
}

/// E1, the other way: a command buffer committed to wait for a shared event before it draws over
/// the surface; the guest writes a texel, then sets the event. Metal's draw sees the write, so its
/// copy in must come after the wait, not as the command was encoded: the encoder took the image's
/// standing, and the held batch copies in what the CPU wrote as it goes (`shadow::LateCopies`).
#[test]
fn surface_coherent_a_cpu_write_before_a_signal_reaches_a_waiting_command() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let color = staged(case.device, &floats4([0.0; 4]));
        let rects = std::slice::from_ref(&case.rect);
        let blending = rects_blending(case.device);
        let command_buffer = case.queue.command_buffer().unwrap();
        command_buffer
            .encode_wait_for_event((&hold).into(), 1)
            .unwrap();
        pass(
            &command_buffer,
            case.texture(),
            &blending,
            rects,
            &color,
            None,
        );
        command_buffer.commit().unwrap();
        let late = shadow_coherent::fallback_counts().late_copies_in;
        case.write(0, 0, [1, 2, 3, 4]);
        hold.set_signaled_value(1);
        command_buffer.wait_until_completed_for(SOON).unwrap();
        assert_eq!(
            shadow_coherent::fallback_counts().late_copies_in,
            late + 1,
            "the held batch copied in as it went"
        );
        assert_eq!(
            case.read(0, 0),
            [1, 2, 3, 0],
            "the draw blended over the guest's write"
        );
        assert_eq!(
            case.read(1, 0),
            [0, 0, 255, 0],
            "and over the GPU's texels beside it"
        );
    });
}

/// Wait, a bounded time, until a held batch went with a copy in (`late_copies_in` past `from`).
fn wait_for_late_copy(from: u64) {
    let start = Instant::now();
    while shadow_coherent::fallback_counts().late_copies_in <= from && start.elapsed() < SOON {
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A blend of nothing over the case's texture (within `damage`), after a wait for `hold` at 1.
fn blend_after(
    case: &Case<'_>,
    command_buffer: &CommandBuffer,
    hold: &SharedEvent,
    damage: Option<ScissorRect>,
) {
    let color = staged(case.device, &floats4([0.0; 4]));
    let rects = std::slice::from_ref(&case.rect);
    let blending = rects_blending(case.device);
    command_buffer.encode_wait_for_event(hold.into(), 1).unwrap();
    pass(command_buffer, case.texture(), &blending, rects, &color, damage);
}

/// A held batch's copy in (`shadow::LateCopies`) while another command buffer's write over the
/// surface ran on the GPU and its command buffer had not completed (it waits for an event after
/// its pass): the guest wrote beside that write, then set the event the reader waited for. The
/// copy in takes the guest's texels alone, so the write in flight stays in the image.
#[test]
fn surface_coherent_a_late_copy_in_keeps_a_write_in_flight() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let other = case.device.new_command_queue().unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let writer = other.command_buffer().unwrap();
        case.pass(&writer, GREEN, scissor(0, 7, 64, 1));
        writer.encode_wait_for_event((&gate).into(), 1).unwrap();
        writer.commit().unwrap();
        // Its pass runs on the GPU meanwhile; nothing the guest can see says when.
        std::thread::sleep(Duration::from_millis(100));
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        let late = shadow_coherent::fallback_counts().late_copies_in;
        case.write(9, 100, [1, 2, 3, 4]);
        hold.set_signaled_value(1);
        wait_for_late_copy(late);
        gate.set_signaled_value(1);
        for command_buffer in [&writer, &waiting] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        assert_eq!(shadow_coherent::fallback_counts().late_copies_in, late + 1);
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "the guest's write");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the write in flight");
        assert_eq!(case.read(0, 100), [0, 0, 255, 0], "the older texels");
    });
}

/// Two waits for shared events in one command buffer, each before a draw over the surface: the
/// guest writes before each signal, the second time after the first batch went and beside its
/// draw, and each draw sees the write before its own signal, the first draw's texels kept. Each
/// wait notes the surface again (`shadow::LateCopies`): one note per surface left the second
/// batch with no copy in.
#[test]
fn surface_coherent_each_wait_copies_in_what_came_before_its_signal() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let one = case.device.new_shared_event().unwrap();
        let two = case.device.new_shared_event().unwrap();
        let command_buffer = case.queue.command_buffer().unwrap();
        blend_after(&case, &command_buffer, &one, scissor(0, 0, WIDTH, 1));
        blend_after(&case, &command_buffer, &two, scissor(0, 3, WIDTH, 1));
        command_buffer.commit().unwrap();
        let late = shadow_coherent::fallback_counts().late_copies_in;
        case.write(5, 0, [1, 2, 3, 4]);
        one.set_signaled_value(1);
        wait_for_late_copy(late);
        case.write(5, 3, [5, 6, 7, 8]);
        two.set_signaled_value(1);
        command_buffer.wait_until_completed_for(SOON).unwrap();
        assert_eq!(case.read(5, 0), [1, 2, 3, 0], "the write before the first signal");
        assert_eq!(case.read(5, 3), [5, 6, 7, 0], "the write before the second");
        assert_eq!(case.read(6, 3), [0, 0, 255, 0], "the older texels");
    });
}

/// A command buffer draws over a part of the surface, waits for a shared event, then draws over
/// all of it: the guest writes beside the first draw and sets the event. The second draw sees
/// both, so the copy in takes the guest's texels and keeps the first draw's in the image. Before,
/// the wait let the second draw take no standing (its own command buffer's), and its copy in of
/// the whole surface from the pages lost the first draw's texels, CPU write or not.
#[test]
fn surface_coherent_a_late_copy_in_keeps_the_command_buffers_own_writes() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let command_buffer = case.queue.command_buffer().unwrap();
        case.pass(&command_buffer, GREEN, scissor(0, 7, 64, 1));
        blend_after(&case, &command_buffer, &hold, None);
        command_buffer.commit().unwrap();
        let late = shadow_coherent::fallback_counts().late_copies_in;
        case.write(9, 100, [1, 2, 3, 4]);
        hold.set_signaled_value(1);
        command_buffer.wait_until_completed_for(SOON).unwrap();
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "the guest's write");
        assert_eq!(case.read(8, 7), [0, 255, 0, 0], "the first draw");
        assert_eq!(case.read(0, 0), [0, 0, 255, 0], "the older texels");
        assert_eq!(shadow_coherent::fallback_counts().late_copies_in, late + 1);
    });
}


/// What writes the surface's bytes through another import in [`gpu_write_through_another_import`].
#[derive(Clone, Copy, Debug)]
enum OtherImport {
    /// A second `MTLTexture` over the IOSurface, which draws.
    Texture,
    /// An `MTLBuffer` of its own over the pages, which a blit writes.
    Buffer,
}

/// The fourth path the late copies in left (`shadow::LateCopies`): a command buffer waits for a
/// shared event and then blends nothing over the whole surface, so its encoder took the image's
/// standing as it was encoded (`own`: after a pass of its own over a row, whose standing it then
/// takes). Encoded after it, on another queue, a command buffer writes texels of the surface
/// through another import; the event is set after that write (`by_gpu`: signalled by the writer
/// on the GPU, else by the CPU once the writer completed). Metal orders the write before the
/// blend through the event alone, so the blend keeps it, and the pass before the wait stays too.
fn gpu_write_through_another_import(import: OtherImport, own: bool, by_gpu: bool) {
    on_surface(true, |case| {
        let second = matches!(import, OtherImport::Texture).then(|| case.second_texture());
        let other_buffer = matches!(import, OtherImport::Buffer).then(|| case.other_import());
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        if own {
            case.pass(&waiting, GREEN, scissor(0, 7, 64, 1));
        }
        blend_after(&case, &waiting, &hold, None);
        waiting.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        let wrote = match import {
            OtherImport::Texture => {
                let blue = staged(case.device, &floats4([0.0, 0.0, 1.0, 1.0]));
                let rects = std::slice::from_ref(&case.rect);
                let second = second.as_ref().unwrap();
                pass(&writer, second, &case.opaque, rects, &blue, scissor(0, 100, 16, 1));
                [255, 0, 0, 0]
            }
            OtherImport::Buffer => {
                let bytes: Vec<u8> = (0..16).flat_map(|_| [1u8, 2, 3, 4]).collect();
                let source = staged(case.device, &bytes);
                let mut blit = writer.blit_command_encoder().unwrap();
                let to = other_buffer.as_ref().unwrap();
                blit.copy_from_buffer_to_buffer(&source, 0, to, 100 * ROW, 64).unwrap();
                blit.end_encoding().unwrap();
                [1, 2, 3, 0]
            }
        };
        if by_gpu {
            writer.encode_signal_event((&hold).into(), 1).unwrap();
        }
        writer.commit().unwrap();
        let mut writer_first = true;
        if !by_gpu {
            writer_first = writer.wait_until_completed_for(SOON).is_ok();
            hold.set_signaled_value(1);
        }
        for command_buffer in [&writer, &waiting] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        let counts = shadow_coherent::fallback_counts();
        eprintln!("PATH4 report {}", shadow_coherent::report("p4"));
        eprintln!(
            "PATH4 {import:?} own={own} by_gpu={by_gpu} writer_first={writer_first} \
             late={} busy={} (9,100)={:?} (8,7)={:?} (0,0)={:?} behind(9,100)={:?}",
            counts.late_copies_in,
            counts.late_copies_in_busy,
            case.read(9, 100),
            case.read(8, 7),
            case.read(0, 0),
            case.behind(9, 100),
        );
        assert!(writer_first, "Metal orders nothing between the two but the event");
        assert_eq!(case.read(9, 100), wrote, "the write through the other import");
        let first = if own { [0, 255, 0, 0] } else { [0, 0, 255, 0] };
        assert_eq!(case.read(8, 7), first, "the pass before the wait");
        assert_eq!(case.read(0, 0), [0, 0, 255, 0], "the older texels");
    });
}

#[test]
fn surface_coherent_a_standing_after_a_wait_keeps_a_later_texture_write_before_the_signal() {
    gpu_write_through_another_import(OtherImport::Texture, false, false);
}

#[test]
fn surface_coherent_a_standing_after_a_wait_keeps_a_later_texture_write_signalled_by_the_gpu() {
    gpu_write_through_another_import(OtherImport::Texture, false, true);
}

#[test]
fn surface_coherent_an_own_standing_after_a_wait_keeps_a_later_texture_write() {
    gpu_write_through_another_import(OtherImport::Texture, true, false);
}

#[test]
fn surface_coherent_a_standing_after_a_wait_keeps_a_later_buffer_write_before_the_signal() {
    gpu_write_through_another_import(OtherImport::Buffer, false, false);
}

#[test]
fn surface_coherent_a_standing_after_a_wait_keeps_a_later_buffer_write_signalled_by_the_gpu() {
    gpu_write_through_another_import(OtherImport::Buffer, false, true);
}

#[test]
fn surface_coherent_an_own_standing_after_a_wait_keeps_a_later_buffer_write() {
    gpu_write_through_another_import(OtherImport::Buffer, true, true);
}

/// Where the writer through another import holds back, in [`held_writer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriterHeld {
    /// It writes, signals the reader's event, then waits for `gate` before more work: its last
    /// batch is not planned as the reader's batch goes. Metal orders the write before the reader.
    AfterItsSignal,
    /// It waits for `gate` before its write, which comes only after the reader completed: Metal
    /// orders the write after the reader, whose blend it then replaces.
    BeforeItsWrite,
    /// As `BeforeItsWrite`, the gate set by the reader's own signal after its blend: the writer's
    /// batch goes while the reader runs.
    BeforeItsWriteAfterTheReadersSignal,
}

/// The writer of [`gpu_write_through_another_import`] through a buffer of its own, with a batch
/// held for `gate` (`held`). The reader waits for `hold`: set by the writer's signal (after its
/// write), or by the CPU (before the write, which waits for the gate the CPU sets once the reader
/// completed).
fn held_writer(held: WriterHeld) {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, None);
        if held == WriterHeld::BeforeItsWriteAfterTheReadersSignal {
            waiting.encode_signal_event((&gate).into(), 1).unwrap();
        }
        waiting.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        let bytes: Vec<u8> = (0..16).flat_map(|_| [1u8, 2, 3, 4]).collect();
        let source = staged(case.device, &bytes);
        let blit_write = |writer: &CommandBuffer| {
            let mut blit = writer.blit_command_encoder().unwrap();
            blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 100 * ROW, 64).unwrap();
            blit.end_encoding().unwrap();
        };
        let elsewhere = staged(case.device, &[9u8; 64]);
        match held {
            WriterHeld::AfterItsSignal => {
                blit_write(&writer);
                writer.encode_signal_event((&hold).into(), 1).unwrap();
                writer.encode_wait_for_event((&gate).into(), 1).unwrap();
                // Later work of its own, past the surface's rows.
                let mut blit = writer.blit_command_encoder().unwrap();
                blit.copy_from_buffer_to_buffer(&elsewhere, 0, &other_buffer, 255 * ROW + 4032, 64)
                    .unwrap();
                blit.end_encoding().unwrap();
                writer.commit().unwrap();
                waiting.wait_until_completed_for(SOON).unwrap();
                gate.set_signaled_value(1);
            }
            WriterHeld::BeforeItsWrite => {
                writer.encode_wait_for_event((&gate).into(), 1).unwrap();
                blit_write(&writer);
                writer.commit().unwrap();
                hold.set_signaled_value(1);
                waiting.wait_until_completed_for(SOON).unwrap();
                gate.set_signaled_value(1);
            }
            WriterHeld::BeforeItsWriteAfterTheReadersSignal => {
                writer.encode_wait_for_event((&gate).into(), 1).unwrap();
                blit_write(&writer);
                writer.commit().unwrap();
                hold.set_signaled_value(1);
                waiting.wait_until_completed_for(SOON).unwrap();
            }
        }
        writer.wait_until_completed_for(SOON).unwrap();
        let counts = shadow_coherent::fallback_counts();
        eprintln!(
            "HELD {held:?} late_beside={} unplanned={} held={} uncommitted={} held_back={} busy={} \
             plan sync/back/left={}/{}/{} (9,100)={:?} (0,0)={:?} behind(9,100)={:?}",
            counts.late_beside,
            counts.late_beside_unplanned,
            counts.late_beside_held,
            counts.late_beside_uncommitted,
            counts.flushes_held_back,
            counts.late_copies_in_busy,
            counts.plan_syncs,
            counts.plan_copies_back,
            counts.plan_left,
            case.read(9, 100),
            case.read(0, 0),
            case.behind(9, 100),
        );
        let wrote = match held {
            WriterHeld::AfterItsSignal => [1, 2, 3, 0],
            WriterHeld::BeforeItsWrite | WriterHeld::BeforeItsWriteAfterTheReadersSignal => {
                [1, 2, 3, 4]
            }
        };
        assert_eq!(case.read(9, 100), wrote, "the write through the other import, in its order");
        assert_eq!(case.read(0, 0), [0, 0, 255, 0], "the blend");
    });
}

#[test]
fn surface_coherent_a_standing_after_a_wait_keeps_a_write_whose_writer_holds_after_its_signal() {
    held_writer(WriterHeld::AfterItsSignal);
}

#[test]
fn surface_coherent_a_standing_after_a_wait_leaves_a_write_held_past_the_reader() {
    held_writer(WriterHeld::BeforeItsWrite);
}

#[test]
fn surface_coherent_a_standing_after_a_wait_leaves_a_write_held_past_the_readers_signal() {
    held_writer(WriterHeld::BeforeItsWriteAfterTheReadersSignal);
}

/// A writer through another import whose batch waits for an event the CPU sets while a held
/// reader runs (nothing orders the two, so Metal allows either result): its batch goes planned
/// after the reader's, and carries the copy back of the reader's record first
/// (`shadow_lazy::before_late_batch`), so the pages hold one order or the other, whole.
#[test]
fn surface_coherent_a_late_batch_through_another_import_copies_back_what_runs_first() {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let before = shadow_coherent::fallback_counts();
        let hold = case.device.new_shared_event().unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, None);
        // Long enough to still run as the writer's batch goes.
        for _ in 0..64 {
            case.pass(&waiting, GREEN, scissor(0, 200, WIDTH, 1));
        }
        waiting.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        writer.encode_wait_for_event((&gate).into(), 1).unwrap();
        let bytes: Vec<u8> = (0..16).flat_map(|_| [1u8, 2, 3, 4]).collect();
        let source = staged(case.device, &bytes);
        let mut blit = writer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 100 * ROW, 64).unwrap();
        blit.end_encoding().unwrap();
        writer.commit().unwrap();
        hold.set_signaled_value(1);
        gate.set_signaled_value(1);
        for command_buffer in [&writer, &waiting] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        let after = shadow_coherent::fallback_counts();
        let read = case.read(9, 100);
        eprintln!(
            "LATEBATCH sync/back/left={}/{}/{} (9,100)={read:?} (0,200)={:?}",
            after.plan_syncs - before.plan_syncs,
            after.plan_copies_back - before.plan_copies_back,
            after.plan_left - before.plan_left,
            case.read(0, 200),
        );
        assert!(read == [1, 2, 3, 4] || read == [0, 0, 255, 0], "one order, whole: {read:?}");
        assert_eq!(case.read(0, 0), [0, 0, 255, 0], "the blend");
        assert_eq!(case.read(0, 200), GREEN_TEXEL, "the reader's passes");
        let report = shadow_coherent::report("late-batch");
        assert!(!report.contains("\"sync_errors\":1"), "{report}");
    });
}

/// A reader's record left out of a late batch's copy back while its command buffer is planned in
/// part (`shadow_coherent::Fallback::PlanLeftPlanned`): it draws over a row, signals the writer,
/// then waits for a gate before more work. The writer, released by that signal, writes the row
/// through another import: Metal orders the write after the draw, and the reader's later work
/// (another row) after the gate leaves it.
#[test]
fn surface_coherent_a_late_batch_keeps_its_write_past_a_reader_planned_in_part() {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let before = shadow_coherent::fallback_counts();
        let first = case.device.new_shared_event().unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let reader = case.queue.command_buffer().unwrap();
        case.pass(&reader, GREEN, scissor(0, 100, 16, 1));
        reader.encode_signal_event((&first).into(), 1).unwrap();
        reader.encode_wait_for_event((&gate).into(), 1).unwrap();
        case.pass(&reader, GREEN, scissor(0, 200, 16, 1));
        reader.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        writer.encode_wait_for_event((&first).into(), 1).unwrap();
        let bytes: Vec<u8> = (0..16).flat_map(|_| [1u8, 2, 3, 4]).collect();
        let source = staged(case.device, &bytes);
        let mut blit = writer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 100 * ROW, 64).unwrap();
        blit.end_encoding().unwrap();
        writer.commit().unwrap();
        writer.wait_until_completed_for(SOON).unwrap();
        gate.set_signaled_value(1);
        reader.wait_until_completed_for(SOON).unwrap();
        let after = shadow_coherent::fallback_counts();
        eprintln!(
            "PARTLY sync/back/left/left_planned/owed={}/{}/{}/{}/{} busy={} risk {} (9,100)={:?} (9,200)={:?}",
            after.plan_syncs - before.plan_syncs,
            after.plan_copies_back - before.plan_copies_back,
            after.plan_left - before.plan_left,
            after.plan_left_planned - before.plan_left_planned,
            after.plan_owed_copies_in - before.plan_owed_copies_in,
            after.late_copies_in_busy - before.late_copies_in_busy,
            shadow_coherent::report("partly").contains("\"overwrite_risk\":0"),
            case.read(9, 100),
            case.read(9, 200),
        );
        assert_eq!(case.read(9, 100), [1, 2, 3, 4], "the write, after the reader's draw");
        assert_eq!(case.read(9, 200), GREEN_TEXEL, "the reader's work after the gate");
    });
}

/// As above, the reader's work after the gate leaving the surface: no copy in after its wait
/// takes the write, and the record would land its draw over it at its completion; the writer's
/// late batch keeps the record and owes its next batch the copy in
/// (`shadow_lazy::owed_copies_in`).
#[test]
fn surface_coherent_a_late_batch_keeps_its_write_past_a_reader_planned_in_part_elsewhere_after() {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let before = shadow_coherent::fallback_counts();
        let first = case.device.new_shared_event().unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let reader = case.queue.command_buffer().unwrap();
        case.pass(&reader, GREEN, scissor(0, 100, 16, 1));
        reader.encode_signal_event((&first).into(), 1).unwrap();
        reader.encode_wait_for_event((&gate).into(), 1).unwrap();
        // Its work after the gate leaves the surface: no copy in after the wait.
        let (from, to) = (staged(case.device, &[7u8; 64]), staged(case.device, &[0u8; 64]));
        let mut blit = reader.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&from, 0, &to, 0, 64).unwrap();
        blit.end_encoding().unwrap();
        reader.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        writer.encode_wait_for_event((&first).into(), 1).unwrap();
        let bytes: Vec<u8> = (0..16).flat_map(|_| [1u8, 2, 3, 4]).collect();
        let source = staged(case.device, &bytes);
        let mut blit = writer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 100 * ROW, 64).unwrap();
        blit.end_encoding().unwrap();
        writer.commit().unwrap();
        writer.wait_until_completed_for(SOON).unwrap();
        gate.set_signaled_value(1);
        reader.wait_until_completed_for(SOON).unwrap();
        let after = shadow_coherent::fallback_counts();
        eprintln!(
            "PARTLY-ELSEWHERE sync/back/left/left_planned/owed={}/{}/{}/{}/{} busy={} risk {} (9,100)={:?} (9,200)={:?}",
            after.plan_syncs - before.plan_syncs,
            after.plan_copies_back - before.plan_copies_back,
            after.plan_left - before.plan_left,
            after.plan_left_planned - before.plan_left_planned,
            after.plan_owed_copies_in - before.plan_owed_copies_in,
            after.late_copies_in_busy - before.late_copies_in_busy,
            shadow_coherent::report("partly").contains("\"overwrite_risk\":0"),
            case.read(9, 100),
            case.read(9, 200),
        );
        assert_eq!(case.read(9, 100), [1, 2, 3, 4], "the write, after the reader's draw");
    });
}

/// LOCAL (Atlas): found by lane B (`surface_inherit_a_held_batch_...`, inheritance off): a
/// guest CPU write made while a held batch waits for its signal is lost where another command
/// buffer of the same queue, over the surface, is committed after the write and before the
/// signal.
#[test]
fn surface_coherent_a_cpu_write_reaches_a_held_batch_past_a_later_command_buffer_of_its_queue() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        let late = shadow_coherent::fallback_counts().late_copies_in;
        case.write(9, 100, [1, 2, 3, 4]);
        let after = case.queue.command_buffer().unwrap();
        case.pass(&after, GREEN, scissor(0, 7, 64, 1));
        after.commit().unwrap();
        hold.set_signaled_value(1);
        wait_for_late_copy(late);
        for command_buffer in [&waiting, &after] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        let lates = shadow_coherent::fallback_counts().late_copies_in - late;
        eprintln!("HELD-PAST-LATER late copies in {lates}, (9,100) {:?}", case.read(9, 100));
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "the guest's write, under the held blend");
        assert_eq!(case.read(8, 7), GREEN_TEXEL);
    });
}

/// A GPU write through another import invalidates the standing before a later command buffer
/// of the held batch's queue is encoded. Both writes precede the held batch's signal.
#[test]
fn surface_coherent_a_cpu_write_reaches_a_held_batch_when_the_later_standing_was_invalidated() {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        case.write(9, 100, [1, 2, 3, 4]);
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        let source = staged(case.device, &[9u8, 8, 7, 6]);
        let mut blit = writer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 200 * ROW + 9 * 4, 4).unwrap();
        blit.end_encoding().unwrap();
        writer.commit().unwrap();
        writer.wait_until_completed_for(SOON).unwrap();
        let after = case.queue.command_buffer().unwrap();
        case.pass(&after, GREEN, scissor(0, 7, 64, 1));
        after.commit().unwrap();
        hold.set_signaled_value(1);
        waiting.wait_until_completed_for(SOON).unwrap();
        after.wait_until_completed_for(SOON).unwrap();
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "CPU write under the blend");
        assert_eq!(case.read(9, 200), [9, 8, 7, 0], "other import under the blend");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the later draw");
    });
}

/// Another import must reach a held blend even when no guest CPU write opened the pages.
#[test]
fn surface_coherent_a_gpu_write_reaches_a_held_batch_past_a_later_command_buffer() {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let writer = other.command_buffer().unwrap();
        let source = staged(case.device, &[9u8, 8, 7, 6]);
        let mut blit = writer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 200 * ROW + 9 * 4, 4).unwrap();
        blit.end_encoding().unwrap();
        writer.commit().unwrap();
        writer.wait_until_completed_for(SOON).unwrap();
        let after = case.queue.command_buffer().unwrap();
        case.pass(&after, GREEN, scissor(0, 7, 64, 1));
        after.commit().unwrap();
        hold.set_signaled_value(1);
        waiting.wait_until_completed_for(SOON).unwrap();
        after.wait_until_completed_for(SOON).unwrap();
        assert_eq!(case.read(9, 200), [9, 8, 7, 0], "import write under the blend");
        assert_eq!(case.read(0, 100), [0, 0, 255, 0], "untouched blend");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "later draw");
    });
}

/// Two CPU writes before the signal must both reach the held blend.
#[test]
fn surface_coherent_two_cpu_writes_reach_a_held_batch_past_a_later_command_buffer() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        case.write(9, 100, [1, 2, 3, 4]);
        let after = case.queue.command_buffer().unwrap();
        case.pass(&after, GREEN, scissor(0, 7, 64, 1));
        after.commit().unwrap();
        case.write(10, 100, [5, 6, 7, 8]);
        hold.set_signaled_value(1);
        waiting.wait_until_completed_for(SOON).unwrap();
        after.wait_until_completed_for(SOON).unwrap();
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "first CPU write under the blend");
        assert_eq!(case.read(10, 100), [5, 6, 7, 0], "second CPU write under the blend");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "later draw");
    });
}

/// The event separates the GPU write from a CPU write that restores its original value.
#[test]
fn surface_coherent_a_cpu_write_restoring_the_old_value_after_a_gpu_signal_is_visible() {
    on_surface(true, |case| {
        live::set("surface_coherent_hold_s", Some("0"));
        live::set("surface_coherent_demote", Some("0"));
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let old = [1, 2, 3, 4];
        case.write(9, 100, old);
        let signal = case.device.new_shared_event().unwrap();
        let hold = case.device.new_shared_event().unwrap();
        let command = case.queue.command_buffer().unwrap();
        let deferred = shadow_lazy::ahead_counts().deferred;
        case.pass(&command, GREEN, scissor(9, 100, 1, 1));
        assert!(shadow_lazy::ahead_counts().deferred > deferred, "GPU write must stay in the shadow");
        command.encode_signal_event((&signal).into(), 1).unwrap();
        blend_after(&case, &command, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        command.commit().unwrap();
        assert!(signal.wait_until_signaled_value(1, SOON), "GPU write reached the signal");
        case.write(9, 100, old);
        hold.set_signaled_value(1);
        command.wait_until_completed_for(SOON).unwrap();
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "the later CPU write under the blend");
    });
}

/// The bytes at `at` of a `Shared` buffer no command uses now.
fn shared_texel(buffer: &Buffer, at: usize) -> [u8; 4] {
    // SAFETY: a `Shared` buffer of at least `at + 4` bytes, no command using it.
    let bytes = unsafe { std::slice::from_raw_parts(buffer.contents().unwrap().as_ptr(), at + 4) };
    bytes[at..at + 4].try_into().unwrap()
}

/// A held batch whose encoder left no record: a CPU write just before it, within the hold, makes
/// the surface keep and merge instead of deferring (`Coherent::wants_merge`; else
/// `Fallback::DeferWrote`), so the blend copies back as it goes. A
/// second CPU write made while the batch waits, then a later command buffer of its queue over
/// another row, committed before the signal: the blend sees both writes, under it, not lost to
/// the eager copy back or to the later command buffer's take.
#[test]
fn surface_coherent_a_cpu_write_reaches_a_held_batch_whose_blend_left_no_record() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        case.write(9, 100, [1, 2, 3, 4]);
        let defers = case.count("defers");
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        let records = case.count("defers") - defers;
        case.write(9, 101, [5, 6, 7, 8]);
        let after = case.queue.command_buffer().unwrap();
        case.pass(&after, GREEN, scissor(8, 7, 1, 1));
        after.commit().unwrap();
        hold.set_signaled_value(1);
        for command_buffer in [&waiting, &after] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        eprintln!(
            "NO-RECORD records {records} (9,100)={:?} (9,101)={:?} (8,7)={:?}",
            case.read(9, 100),
            case.read(9, 101),
            case.read(8, 7)
        );
        assert_eq!(records, 0, "the write within the hold left the blend no record");
        assert_eq!(case.read(9, 101), [5, 6, 7, 0], "the write while held, under the blend");
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "the write before, under the blend");
        assert_eq!(case.read(0, 100), [0, 0, 255, 0], "the older texels, blended");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the later draw");
    });
}

/// A done record whose rectangle bounds texels it never wrote: one encoder on another queue
/// draws at (0,100) and (20,100), the CPU wrote (9,100) before. A held command buffer of that
/// queue keeps a record of its own running, so the next take on the first queue (a draw at
/// (8,7)) syncs the done record while another batch is held: its copy back of the rectangle must
/// not put the image's older bytes over the CPU write between the two draws.
#[test]
fn surface_coherent_a_cpu_write_survives_a_done_record_synced_by_a_later_take() {
    on_surface(true, |case| {
        // Defer at once, a CPU write just before or not: the draws leave records.
        live::set("surface_coherent_hold_s", Some("0"));
        live::set("surface_coherent_demote", Some("0"));
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        case.write(9, 100, [1, 2, 3, 4]);
        let other = case.device.new_command_queue().unwrap();
        let green = staged(case.device, &floats4(GREEN));
        let two = other.command_buffer().unwrap();
        let mut descriptor = RenderPassDescriptor::new();
        let attachment = &mut descriptor.color_attachments[0];
        attachment.texture = case.texture.clone();
        attachment.load_action = LoadAction::Load;
        attachment.store_action = StoreAction::Store;
        let mut encoder = two.render_command_encoder(&descriptor).unwrap();
        encoder.set_render_pipeline_state(&case.opaque).unwrap();
        encoder.set_fragment_buffer(Some(&green), 0, 0).unwrap();
        encoder.set_vertex_buffer(Some(&case.rect), 0, 0).unwrap();
        for x in [0, 20] {
            encoder.set_scissor_rect(ScissorRect { x, y: 100, width: 1, height: 1 }).unwrap();
            encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0).unwrap();
        }
        encoder.end_encoding().unwrap();
        two.commit().unwrap();
        two.wait_until_completed_for(SOON).unwrap();
        let gate = case.device.new_shared_event().unwrap();
        let held = other.command_buffer().unwrap();
        held.encode_wait_for_event((&gate).into(), 1).unwrap();
        case.pass(&held, GREEN, scissor(0, 200, 16, 1));
        held.commit().unwrap();
        let later = case.queue.command_buffer().unwrap();
        case.pass(&later, GREEN, scissor(8, 7, 1, 1));
        later.commit().unwrap();
        gate.set_signaled_value(1);
        for command_buffer in [&held, &later] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        eprintln!(
            "DONE-RECORD (9,100)={:?} behind={:?} (0,100)={:?} (20,100)={:?}",
            case.read(9, 100),
            case.behind(9, 100),
            case.read(0, 100),
            case.read(20, 100)
        );
        assert_eq!(case.read(9, 100), [1, 2, 3, 4], "the CPU write between the two draws");
        assert_eq!(case.read(0, 100), GREEN_TEXEL, "the first draw");
        assert_eq!(case.read(20, 100), GREEN_TEXEL, "the second draw");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the later take's draw");
        assert_eq!(case.read(9, 200), GREEN_TEXEL, "the held draw");
    });
}

/// A read through another import, on another queue, of a texel a draw of that queue wrote just
/// before, while a batch of the first queue is held for an event with a blend over the surface:
/// nothing waits for the held batch, so the read completes before the signal and sees the draw.
/// The planned write's copy back must not wait behind, or be lost to, the held record.
#[test]
fn surface_coherent_an_import_read_past_a_held_batch_sees_a_planned_write() {
    on_surface(true, |case| {
        let other_buffer = case.other_import();
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, None);
        waiting.commit().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let drawn = other.command_buffer().unwrap();
        case.pass(&drawn, GREEN, scissor(0, 7, 1, 1));
        let staging = case.device.new_buffer(4, ResourceOptions::shared()).unwrap();
        let reader = other.command_buffer().unwrap();
        let mut blit = reader.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&other_buffer, 7 * ROW, &staging, 0, 4).unwrap();
        blit.end_encoding().unwrap();
        drawn.commit().unwrap();
        reader.commit().unwrap();
        let before_signal = reader.wait_until_completed_for(SOON).is_ok();
        let read = shared_texel(&staging, 0);
        hold.set_signaled_value(1);
        for command_buffer in [&drawn, &reader, &waiting] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        eprintln!("IMPORT-READ before_signal={before_signal} staging={read:?}");
        assert!(before_signal, "the read waits for nothing held");
        assert_eq!(read, GREEN_TEXEL, "the read saw the draw before it on its queue");
        assert_eq!(case.read(0, 7), [0, 255, 0, 0], "the blend after the signal, over the draw");
        assert_eq!(case.read(1, 7), [0, 0, 255, 0], "the older texels, blended");
    });
}

/// A held batch's blend has a record running; then the standing is refused for a reason other
/// than a write (`shadow_lazy`'s `EPOCH` moved: a CPU upload into an unrelated texture, the
/// switch `surface_lazy_scoped` off), with a CPU write open. The next encoder of the queue copies
/// in the whole surface: it must neither wait out the held record (a bounded wait of ~50 ms)
/// nor lose the blend or the CPU write (the guest area kept for the held batch, `held_guest`).
#[test]
fn surface_coherent_a_refused_standing_past_a_held_batch_keeps_its_blend() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let waiting = case.queue.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        case.write(9, 100, [1, 2, 3, 4]);
        // Refuse the standing by the epoch: an upload into a texture over no surface, unscoped.
        let unrelated = case
            .device
            .new_texture(&TextureDescriptor::texture_2d(PixelFormat::BGRA8Unorm, 4, 4, false))
            .unwrap();
        live::set("surface_lazy_scoped", None);
        unrelated.replace_region(Region::new_2d(0, 0, 1, 1), 0, 0, &[7u8; 4], 4, 0).unwrap();
        live::set("surface_lazy_scoped", Some("1"));
        let green = staged(case.device, &floats4(GREEN));
        let rects = std::slice::from_ref(&case.rect);
        let after = case.queue.command_buffer().unwrap();
        let start = Instant::now();
        pass(&after, case.texture(), &case.opaque, rects, &green, scissor(0, 7, 64, 1));
        after.commit().unwrap();
        let spent = start.elapsed();
        hold.set_signaled_value(1);
        for command_buffer in [&waiting, &after] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        eprintln!(
            "REFUSED-PAST-HELD spent={spent:?} (9,100)={:?} (0,100)={:?} (8,7)={:?} report {}",
            case.read(9, 100),
            case.read(0, 100),
            case.read(8, 7),
            shadow_coherent::report("refused")
        );
        assert_eq!(case.read(9, 100), [1, 2, 3, 0], "the CPU write, under the blend");
        assert_eq!(case.read(0, 100), [0, 0, 255, 0], "the held blend");
        assert_eq!(case.read(8, 7), GREEN_TEXEL, "the later draw");
        assert!(spent < Duration::from_millis(25), "the later encoder waited {spent:?}");
    });
}

/// A take is ordered (`Coherent::needs_ordered_take`) while a batch of another queue is held with
/// a record over the surface: the standing is taken though a write came since, and its copy in
/// is left to the batch. A CPU write made after that held batch was committed, then a command
/// buffer of the first queue whose encoder (a blit of the texture) reuses the standing: what it
/// reads holds the CPU write, which Metal shows to any command buffer committed after it.
#[test]
fn surface_coherent_a_cpu_write_after_a_standing_is_not_hidden_by_an_ordered_take() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let hold = case.device.new_shared_event().unwrap();
        let other = case.device.new_command_queue().unwrap();
        let waiting = other.command_buffer().unwrap();
        blend_after(&case, &waiting, &hold, scissor(0, 64, WIDTH, HEIGHT - 64));
        waiting.commit().unwrap();
        case.write(9, 7, [1, 2, 3, 4]);
        let staging = case.device.new_buffer(4, ResourceOptions::shared()).unwrap();
        let reader = case.queue.command_buffer().unwrap();
        let mut blit = reader.blit_command_encoder().unwrap();
        blit.copy_from_texture_to_buffer(
            case.texture(),
            0,
            0,
            Origin::new(9, 7, 0),
            Size::new(1, 1, 1),
            &staging,
            0,
            4,
            4,
            BlitOption::None,
        )
        .unwrap();
        blit.end_encoding().unwrap();
        reader.commit().unwrap();
        let before_signal = reader.wait_until_completed_for(SOON).is_ok();
        let read = shared_texel(&staging, 0);
        hold.set_signaled_value(1);
        for command_buffer in [&reader, &waiting] {
            command_buffer.wait_until_completed_for(SOON).unwrap();
        }
        eprintln!("ORDERED-TAKE before_signal={before_signal} staging={read:?}");
        assert!(before_signal, "the read waits for nothing held");
        assert_eq!(read, [1, 2, 3, 4], "the CPU write, in what the blit read");
        assert_eq!(case.read(9, 7), [1, 2, 3, 4], "the CPU write, in the pages");
        assert_eq!(case.read(0, 100), [0, 0, 255, 0], "the held blend");
    });
}

/// Two partially planned readers overlap the same row. A writer, ordered after both readers'
/// first passes, writes through another import. Releasing only one reader leaves the other's
/// record potentially busy while the first takes its owed copy-in. The final guest bytes test
/// whether the ordered write survived; the counters report whether this run reached the risk path.
#[test]
fn surface_coherent_two_held_readers_preserve_an_ordered_other_import_write() {
    on_surface(true, |case| {
        case.draw(RED, None);
        assert_eq!(case.read(0, 0), RED_TEXEL);
        let other_buffer = case.other_import();
        let before = shadow_coherent::fallback_counts();
        let first_a = case.device.new_shared_event().unwrap();
        let first_b = case.device.new_shared_event().unwrap();
        let gate_a = case.device.new_shared_event().unwrap();
        let gate_b = case.device.new_shared_event().unwrap();
        let queue_b = case.device.new_command_queue().unwrap();
        let writer_queue = case.device.new_command_queue().unwrap();
        let reader_a = case.queue.command_buffer().unwrap();
        let reader_b = queue_b.command_buffer().unwrap();
        let from = staged(case.device, &[7u8; 64]);
        let to_a = staged(case.device, &[0u8; 64]);
        let to_b = staged(case.device, &[0u8; 64]);
        for (reader, first, gate, to) in [
            (&reader_a, &first_a, &gate_a, &to_a),
            (&reader_b, &first_b, &gate_b, &to_b),
        ] {
            case.pass(reader, GREEN, scissor(0, 100, 16, 1));
            reader.encode_signal_event(first.into(), 1).unwrap();
            reader.encode_wait_for_event(gate.into(), 1).unwrap();
            let mut blit = reader.blit_command_encoder().unwrap();
            blit.copy_from_buffer_to_buffer(&from, 0, to, 0, 64)
                .unwrap();
            blit.end_encoding().unwrap();
            reader.commit().unwrap();
        }
        let writer = writer_queue.command_buffer().unwrap();
        writer.encode_wait_for_event((&first_a).into(), 1).unwrap();
        writer.encode_wait_for_event((&first_b).into(), 1).unwrap();
        let bytes: Vec<u8> = (0..16).flat_map(|_| [1u8, 2, 3, 4]).collect();
        let source = staged(case.device, &bytes);
        let mut blit = writer.blit_command_encoder().unwrap();
        blit.copy_from_buffer_to_buffer(&source, 0, &other_buffer, 100 * ROW, 64)
            .unwrap();
        blit.end_encoding().unwrap();
        writer.commit().unwrap();
        let written = writer.wait_until_completed_for(SOON).is_ok();
        gate_a.set_signaled_value(1);
        let a_done = reader_a.wait_until_completed_for(SOON).is_ok();
        gate_b.set_signaled_value(1);
        let b_done = reader_b.wait_until_completed_for(SOON).is_ok();
        let after = shadow_coherent::fallback_counts();
        assert!(
            written && a_done && b_done,
            "the event chain completed"
        );
        let actual = case.read(9, 100);
        eprintln!("TWO-READERS owed={} busy={} actual={actual:?}",
            after.plan_owed_copies_in - before.plan_owed_copies_in,
            after.late_copies_in_busy - before.late_copies_in_busy);
        assert_eq!(actual, [1, 2, 3, 4], "the later ordered write survives both readers");
    });
}
