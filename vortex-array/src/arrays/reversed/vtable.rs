// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_session::registry::CachedId;

use crate::ArrayRef;
use crate::EmptyArrayData;
use crate::ExecutionCtx;
use crate::ExecutionResult;
use crate::array::Array;
use crate::array::ArrayId;
use crate::array::ArrayParts;
use crate::array::ArrayView;
use crate::array::OperationsVTable;
use crate::array::VTable;
use crate::array::ValidityVTable;
use crate::array::with_empty_buffers;
use crate::arrays::reversed::ReversedArraySlotsExt;
use crate::arrays::reversed::ReversedSlots;
use crate::arrays::reversed::execute::reverse_canonical;
use crate::arrays::reversed::execute::reverse_validity;
use crate::buffer::BufferHandle;
use crate::dtype::DType;
use crate::scalar::Scalar;
use crate::validity::Validity;

/// A [`Reversed`]-encoded Vortex array.
pub type ReversedArray = Array<Reversed>;

/// Encoding tag for [`ReversedArray`].
#[derive(Clone, Debug)]
pub struct Reversed;

impl VTable for Reversed {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;

    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.reversed");
        *ID
    }

    fn validate(
        &self,
        _data: &EmptyArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure_eq!(slots.len(), ReversedSlots::COUNT);
        let child = slots[ReversedSlots::CHILD]
            .as_ref()
            .ok_or_else(|| vortex_err!("ReversedArray child slot must be present"))?;
        vortex_ensure_eq!(
            child.dtype(),
            dtype,
            "ReversedArray dtype does not match child dtype",
        );
        vortex_ensure_eq!(
            child.len(),
            len,
            "ReversedArray length does not match child length",
        );
        Ok(())
    }

    fn nbuffers(_array: ArrayView<'_, Self>) -> usize {
        0
    }

    fn buffer(_array: ArrayView<'_, Self>, idx: usize) -> BufferHandle {
        vortex_panic!("ReversedArray buffer index {idx} out of bounds")
    }

    fn buffer_name(_array: ArrayView<'_, Self>, _idx: usize) -> Option<String> {
        None
    }

    fn with_buffers(
        &self,
        array: ArrayView<'_, Self>,
        buffers: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, array, buffers)
    }

    fn slot_name(_array: ArrayView<'_, Self>, idx: usize) -> String {
        ReversedSlots::NAMES[idx].to_string()
    }

    fn execute(array: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        Ok(ExecutionResult::done(reverse_canonical(
            array.child(),
            ctx,
        )?))
    }
}

impl OperationsVTable<Reversed> for Reversed {
    type ProbeState = ();

    fn scalar_at(
        array: ArrayView<'_, Reversed>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let reversed_index = array.len() - 1 - index;
        array.child().execute_scalar(reversed_index, ctx)
    }
}

impl ValidityVTable<Reversed> for Reversed {
    fn validity(array: ArrayView<'_, Reversed>) -> VortexResult<Validity> {
        reverse_validity(array.child().validity()?)
    }
}
