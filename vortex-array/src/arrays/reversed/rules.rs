// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;
use vortex_session::VortexSession;

use crate::ArrayRef;
use crate::array::ArrayView;
use crate::arrays::Reversed;
use crate::arrays::reversed::ReversedArraySlotsExt;
use crate::optimizer::kernels::ArrayKernelsExt;
use crate::optimizer::rules::ArrayParentReduceRule;

pub(crate) fn register_parent_rules(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_reduce_parent_rule(Reversed, Reversed, const { &DoubleReversalCancelRule });
}

/// Cancels two nested reversals: `Reversed(Reversed(x)) → x`.
#[derive(Debug)]
struct DoubleReversalCancelRule;

impl ArrayParentReduceRule<Reversed> for DoubleReversalCancelRule {
    type Parent = Reversed;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Reversed>,
        _parent: ArrayView<'_, Reversed>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        debug_assert_eq!(child_idx, 0, "ReversedArray has exactly one child");
        Ok(Some(array.child().clone()))
    }
}
