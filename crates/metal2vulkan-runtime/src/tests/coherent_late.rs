//! LOCAL (Atlas): the pieces of a held batch's copy in (`shadow::LateCopies`) that need no GPU:
//! the rectangle a write of a trapping surface's bytes through another import covers
//! (`shadow_coherent::Coherent::area_of_bytes`), and the plans a GPU copy back reads to leave a
//! record whose command buffer still has a batch unplanned (`shadow_lazy::planned`).

use crate::shadow_coherent::{Coherent, Layout};
use std::sync::Weak;

fn surface() -> std::sync::Arc<Coherent> {
    let layout = Layout { base: 0x10_0000, row: 4096, texel: 4, width: 1000, height: 64 };
    Coherent::new(layout, Box::new(|_, _, _| true), Weak::new())
}

#[test]
fn a_write_inside_one_row_covers_its_texels() {
    let surface = surface();
    assert_eq!(surface.area_of_bytes(4096 * 3 + 36, 4096 * 3 + 100), Some([9, 3, 25, 4]));
    // A texel's part takes the texel.
    assert_eq!(surface.area_of_bytes(4096 * 3 + 37, 4096 * 3 + 38), Some([9, 3, 10, 4]));
}

#[test]
fn a_write_over_rows_covers_them_whole() {
    let surface = surface();
    assert_eq!(surface.area_of_bytes(4096 * 2 + 8, 4096 * 5 + 4), Some([0, 2, 1000, 6]));
    assert_eq!(surface.area_of_bytes(0, 4096 * 64), Some([0, 0, 1000, 64]));
}

#[test]
fn a_write_past_the_texels_covers_none() {
    let surface = surface();
    // The row's padding past the texels, and past the last row.
    assert_eq!(surface.area_of_bytes(4000 + 4096, 4096 * 2), None);
    assert_eq!(surface.area_of_bytes(4096 * 64, 4096 * 65), None);
    assert_eq!(surface.area_of_bytes(8, 8), None);
}

#[test]
fn a_command_buffer_is_unplanned_from_its_commit_to_its_last_batch() {
    // Identities no command buffer of the test process takes (`ShadowCarry::id` counts up).
    let id = u64::MAX - 7;
    assert!(!crate::shadow_lazy::unplanned(id));
    crate::shadow_lazy::committed(id);
    assert!(crate::shadow_lazy::unplanned(id));
    crate::shadow_lazy::planned(id);
    assert!(!crate::shadow_lazy::unplanned(id));
}

#[test]
fn a_write_is_ordered_before_once_its_parts_are_planned() {
    use crate::shadow_lazy::{ordered, Order};
    let id = u64::MAX - 9;
    assert_eq!(ordered(id, 1), Order::Uncommitted);
    crate::shadow_lazy::committed(id);
    assert_eq!(ordered(id, 1), Order::Held);
    assert_eq!(ordered(id, usize::MAX), Order::Held, "its encoder still open");
    crate::shadow_lazy::planned_through(id, 1);
    assert_eq!(ordered(id, 1), Order::Before);
    assert_eq!(ordered(id, 2), Order::Held, "a part after the wait");
    crate::shadow_lazy::planned(id);
    assert_eq!(ordered(id, 2), Order::Before);
}
