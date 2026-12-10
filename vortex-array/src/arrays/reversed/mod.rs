// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Reverse encoding — yields the elements of the inner array in reverse order.
//!
//! [`ReversedArray`] is a lazy wrapper created by [`ArrayRef::reverse`].  The
//! optimizer collapses common patterns when the array is optimized or executed,
//! before any data is read:
//!
//! * **Double-reversal cancellation**: `Reversed(Reversed(x)) → x` — both wrappers
//!   are eliminated with zero data movement.
//! * **Dict codes reversal**: `Reversed(Dict(codes, values)) → Dict(Reversed(codes), values)` —
//!   only the codes array (typically `u8`/`u16`) is reversed; the values dictionary is
//!   reused unchanged.  This is the primary optimisation: most real-world columns are
//!   dictionary-encoded, so the per-chunk reversal cost is O(n_codes) rather than O(n_rows).
//!
//! For encodings that have no reduce rule the `ReversedArray` wrapper survives to
//! decode time, where `execute.rs` reverses the canonical form
//! directly:
//!
//! * `Primitive`: iterates the typed buffer backwards — O(n), fully sequential.
//! * `Struct`: calls [`ArrayRef::reverse`] on every child field, enabling per-field
//!   optimisations (e.g. the Dict rule fires on dict-encoded struct fields).
//! * Everything else: falls back to a reversed-index `take`.
//!
//! ## Implementing a custom optimisation
//!
//! Encodings that can be reversed more efficiently than `take(reversed_indices)` should
//! implement [`ReverseReduce`] and register [`ReverseReduceAdaptor`] as a parent rule with the
//! session.  See `dict/compute/reverse.rs` for a worked example.

mod array;
pub(crate) mod execute;
mod rules;
#[cfg(test)]
mod tests;
mod vtable;

pub use array::ReversedArraySlotsExt;
pub use array::ReversedSlots;
pub use array::ReversedSlotsView;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
pub use vtable::Reversed;
pub use vtable::ReversedArray;

use crate::ArrayRef;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::matcher::Matcher;
use crate::optimizer::rules::ArrayParentReduceRule;

pub(crate) fn initialize(session: &VortexSession) {
    rules::register_parent_rules(session);
}

/// Metadata-only reversal for encodings that can avoid a full `take`.
///
/// Implement this for your encoding and register [`ReverseReduceAdaptor`] as a parent rule
/// to enable structural reversal optimisation.  The most important
/// case is [`Dict`](crate::arrays::Dict): reversing only requires reversing the
/// codes array; the values dictionary is reused unchanged.
///
/// # Contract
///
/// The returned array, when decoded, must yield the same elements as `array` in
/// reverse order.  Return `None` to fall back to the default execution path.
pub trait ReverseReduce: VTable {
    /// Returns an array equivalent to reversing `array`, or `None` to fall back.
    fn reverse(array: ArrayView<'_, Self>) -> VortexResult<Option<ArrayRef>>;
}

/// Adaptor that wraps a [`ReverseReduce`] implementation as an
/// [`ArrayParentReduceRule`].
///
/// Register a `ReverseReduceAdaptor(YourEncoding)` for the [`Reversed`] parent with the session's
/// kernels to enable the structural reversal optimisation.
#[derive(Default, Debug)]
pub struct ReverseReduceAdaptor<V>(pub V);

impl<V: ReverseReduce> ArrayParentReduceRule<V> for ReverseReduceAdaptor<V> {
    type Parent = Reversed;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        _parent: <Self::Parent as Matcher>::Match<'_>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        debug_assert_eq!(child_idx, 0, "ReversedArray has exactly one child");
        // A one-element (or empty) array is already its own reverse.
        if array.len() <= 1 {
            return Ok(Some(array.array().clone()));
        }
        V::reverse(array)
    }
}
