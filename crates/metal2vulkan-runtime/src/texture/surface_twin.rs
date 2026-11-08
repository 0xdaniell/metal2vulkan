//! LOCAL (Atlas): one image for one surface's bytes. A program's textures of one IOSurface plane
//! (each over a no-copy buffer of the surface's pages, `host_aliases.rs`) were one image each: the
//! surface's first texture, which renders, a shadow that holds its writes ahead (`shadow_lazy.rs`),
//! and a later texture that only reads, a linear image in place over the pages. A compositor that
//! samples such a texture meets the bytes every frame, so the first one's writes went back whole
//! every frame. Sim 3x: 1 such read a frame, of one of three surfaces in turn, and the Sim's own
//! rate on Tahoe rose to 60 fps with it gone.
//!
//! - **Which.** A texture made over the same host pages as the live first shadow of a lazy
//!   surface ([`Twins`]), at the same offset and rows, of the same extent, levels, layers, sample
//!   count, type and hazard tracking, whose declared usage the image has, and of a pixel format
//!   the image takes a view of (`Device::image_takes_view`: the same one, its sRGB twin, one of
//!   its list). Any other keeps today's path: an image of its own, in place or a shadow.
//! - **What it binds.** The first texture's image and copies, under its own record: its format,
//!   swizzle and usage are its views' (`binding_view`), the image's flags and usage are fixed by
//!   the first texture's plan, which is why the check above stands. Its own texels stay, for what
//!   the CPU and the program ask of it. To every encoder it is that image: one resource key for
//!   the tracker's barriers across textures, one entry of `ShadowSync`, one standing, no
//!   `beside_another`.
//! - **Lifetime.** It holds the image, the copies and the first texture's texels (the copies name
//!   that buffer): the first texture may go first, and the surface's trapping and standing go on
//!   as they did. The display finds any live one ([`Lazy::owned_by`]).
//! - **One device.** The tasks of a guest share one `VkDevice`; a table is a device's, so a task
//!   on another device keeps today's path.
//! - **Order.** Only what comes after the first shadow binds it: a reader made first stays in
//!   place, and the shadow made after it stays beside it, as before.

use super::*;

/// The live switch.
const SWITCH: &str = "surface_twin";

/// LOCAL (Atlas): held while a texture of a lazy surface is made, from the look for its first
/// shadow to its own noting as one (`surface_twin_make_once`): textures of one surface are made one
/// at a time, those of other surfaces meanwhile. `None` where it is not held.
pub(super) struct Making(Option<(usize, u64)>);

/// The surfaces a texture is being made of, and the wait for one to end.
static MAKING_OF: (Mutex<Vec<(usize, u64)>>, std::sync::Condvar) =
    (Mutex::new(Vec::new()), std::sync::Condvar::new());

impl Drop for Making {
    fn drop(&mut self) {
        if let Some(key) = self.0.take() {
            let mut making = MAKING_OF.0.lock().unwrap_or_else(|e| e.into_inner());
            making.retain(|one| *one != key);
            MAKING_OF.1.notify_all();
            MAKING.with(|making| making.set(false));
        }
    }
}

thread_local! {
    static MAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// LOCAL (Atlas): make textures of one lazy surface one at a time (`surface_twin_make_once`); a
/// texture made while this thread makes one (an attachment's twin) goes on as before.
pub(super) fn making_one(texels: &Texels) -> Making {
    let Some(key) = texels.surface_key() else {
        return Making(None);
    };
    if !crate::live::on("surface_twin_make_once", false)
        || !texels.lies_lazily()
        || MAKING.with(std::cell::Cell::get)
    {
        return Making(None);
    }
    // LOCAL (Atlas, lab diagnostics): textures made under the switch, and those that waited.
    static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static WAITED_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let made = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let start = std::time::Instant::now();
    let mut making = MAKING_OF.0.lock().unwrap_or_else(|e| e.into_inner());
    if making.contains(&key) {
        while making.contains(&key) {
            making = MAKING_OF.1.wait(making).unwrap_or_else(|e| e.into_inner());
        }
        WAITED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        WAITED_NS.fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    if made.is_power_of_two() || made % 1024 == 0 {
        eprintln!(
            "m2v-make-once: made {made} waited {} for {} us",
            WAITED.load(std::sync::atomic::Ordering::Relaxed),
            WAITED_NS.load(std::sync::atomic::Ordering::Relaxed) / 1000
        );
    }
    making.push(key);
    drop(making);
    MAKING.with(|making| making.set(true));
    Making(Some(key))
}

/// A surface's first shadow, weakly: it goes with its last texture.
struct First {
    image: Weak<Image>,
    texels: Weak<Texels>,
    copies: Weak<ShadowCopies>,
}

/// A device's first shadow of each surface plane, by the first host address of its bytes and its
/// offset in them.
#[derive(Default)]
pub(super) struct Twins(Mutex<HashMap<(usize, u64), First>>);

impl Device {
    /// The storage of a texture of `descriptor` (checked as `layout`) over `texels` that binds a
    /// lazy surface's first shadow (the module docs), where one takes it.
    pub(super) fn surface_twin(
        &self,
        texels: &Arc<Texels>,
        descriptor: &TextureDescriptor,
        layout: &TextureLayout,
    ) -> Option<Storage> {
        if !crate::live::on(SWITCH, true) || !texels.lies_lazily() || texels.buffer.detached() {
            return None;
        }
        if surface_depth_unit(layout.pixel_format).is_some() {
            return None;
        }
        let found = {
            let twins = lock(&self.shared().textures.twins.0);
            twins.get(&texels.surface_key()?).and_then(|found| {
                Some((found.image.upgrade()?, found.texels.upgrade()?, found.copies.upgrade()?))
            })
        };
        let Some((image, first, copies)) = found else {
            if std::env::var_os("M2V_TWIN_LOG").is_some() {
                static M: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if M.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 80 {
                    eprintln!(
                        "m2v-twin-first: {:?} usage {:?} {}x{} at {:?} (no first shadow yet)",
                        layout.pixel_format,
                        descriptor.usage,
                        layout.extent[0],
                        layout.extent[1],
                        texels.surface_key(),
                    );
                }
            }
            return None;
        };
        let facts = self.shared().textures.facts(self.compile_device().profile());
        let usage = texture_usage(descriptor.usage, descriptor.swizzle);
        let plan = plan_image(layout, usage, false, &facts).ok()?;
        let theirs = image.plan();
        let same = plan.extent == theirs.extent
            && plan.levels == theirs.levels
            && plan.layers == theirs.layers
            && plan.samples == theirs.samples
            && plan.image_type == theirs.image_type
            && plan.unavailable == theirs.unavailable
            && theirs.usage.contains(plan.usage)
            && theirs.flags.contains(plan.flags);
        let takes = same
            && first.same_place(texels)
            && !copies.converts()
            && self.image_takes_view(&image, layout.pixel_format);
        // LOCAL (Atlas) diagnostic: why a texture over a lazy surface's pages binds no image of
        // its own surface's, where `M2V_TWIN_LOG` is set (the first 80).
        if !takes && std::env::var_os("M2V_TWIN_LOG").is_some() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 80 {
                eprintln!(
                    "m2v-twin-refused: {:?} usage {:?} (plan usage {:?} flags {:?} extent {:?} levels {} layers {} samples {:?}) vs first {:?} usage {:?} flags {:?} extent {:?} levels {} layers {} views {:?}: same {same} place {} converts {} view {}",
                    layout.pixel_format,
                    descriptor.usage,
                    plan.usage,
                    plan.flags,
                    plan.extent,
                    plan.levels,
                    plan.layers,
                    plan.samples,
                    theirs.pixel_format,
                    theirs.usage,
                    theirs.flags,
                    theirs.extent,
                    theirs.levels,
                    theirs.layers,
                    theirs.view_formats,
                    first.same_place(texels),
                    copies.converts(),
                    self.image_takes_view(&image, layout.pixel_format),
                );
            }
        }
        takes.then(|| {
            crate::shadow_lazy::twin_bound();
            Storage::Shadow {
                image,
                texels: Arc::clone(texels),
                copies,
                first: Some(first),
            }
        })
    }

    /// Whether a texture of `usage` (checked as `layout`) over `texels` is a lazy surface's reader
    /// made before any shadow of it: with the live switch `surface_twin_reader_first` on, it is
    /// made the surface's first shadow, planned with a writer's usage too, so the writer made
    /// after it binds it as a later reader binds a writer's ([`surface_twin`](Self::surface_twin))
    /// instead of making a shadow beside the reader's image in place, whose bytes the writer's
    /// copies would bring back every frame. Off: the module's order.
    pub(super) fn surface_reader_first(
        &self,
        texels: &Texels,
        layout: &TextureLayout,
        usage: TextureUsage,
    ) -> bool {
        if !crate::live::on(SWITCH, true) || !crate::live::on("surface_twin_reader_first", false) {
            return false;
        }
        if usage.intersects(TextureUsage::RENDER_TARGET | TextureUsage::SHADER_WRITE | TextureUsage::SHADER_ATOMIC)
            || !texels.lies_lazily()
            || texels.buffer.detached()
            || crate::in_place::checking()
            || surface_depth_unit(layout.pixel_format).is_some()
        {
            return false;
        }
        let Some(key) = texels.surface_key() else {
            return false;
        };
        let twins = lock(&self.shared().textures.twins.0);
        let first = twins.get(&key).is_some_and(|first| first.texels.strong_count() > 0);
        if !first {
            crate::shadow_lazy::reader_first();
        }
        !first
    }

    /// Note `storage`, a new texture's, where it is the first shadow of a lazy surface.
    pub(super) fn note_surface_first(&self, storage: &Storage) {
        let Storage::Shadow { image, texels, copies, first: None } = storage else {
            return;
        };
        let Some(key) = texels.surface_key().filter(|_| copies.lazy.is_some()) else {
            return;
        };
        let mut twins = lock(&self.shared().textures.twins.0);
        twins.retain(|_, first| first.texels.strong_count() > 0);
        // LOCAL (Atlas, lab diagnostics): a second first shadow of one surface, made while the
        // first was made (`surface_twin_make_once`).
        if twins.contains_key(&key) {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 16 {
                eprintln!("m2v-twin-second-first: {key:?} extent {:?} ({} so far)", image.plan().extent, n + 1);
            }
        }
        twins.entry(key).or_insert_with(|| First {
            image: Arc::downgrade(image),
            texels: Arc::downgrade(texels),
            copies: Arc::downgrade(copies),
        });
    }
}
