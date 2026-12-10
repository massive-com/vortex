// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect as _;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::EmptyArrayData;
use crate::array::Array;
use crate::array::ArrayParts;
use crate::array_slots;
use crate::arrays::Reversed;

/// The child slots of a [`ReversedArray`](crate::arrays::ReversedArray).
#[array_slots(Reversed)]
pub struct ReversedSlots {
    /// The array whose elements are yielded in reverse order.
    #[slot(0)]
    pub child: ArrayRef,
}

impl Array<Reversed> {
    /// Wraps `child` in a [`ReversedArray`](crate::arrays::ReversedArray).
    pub fn try_new(child: ArrayRef) -> VortexResult<Self> {
        let dtype = child.dtype().clone();
        let len = child.len();
        Array::try_from_parts(ArrayParts::new(
            Reversed,
            dtype,
            len,
            EmptyArrayData,
            ReversedSlots { child }.into_slots(),
        ))
    }

    /// Wraps `child` in a [`ReversedArray`](crate::arrays::ReversedArray).
    pub fn new(child: ArrayRef) -> Self {
        Self::try_new(child).vortex_expect("failed to construct ReversedArray")
    }
}
