// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pruning of the whole scan range before the scan builds its split tasks.

use std::ops::Range;

use vortex_array::expr::BoundExpression;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::LayoutReader;
use crate::scan::filter::bound_conjuncts;

/// The rows of a scan range that the filter can match, after pruning with statistics.
///
/// The scan computes this once, before it builds the split tasks. A split without such rows gets
/// no task. The scan then does not register the projection reads of that split, and
/// it does not spend CPU time on it.
#[derive(Clone, Debug)]
pub struct PrunedRows {
    /// The first row of the pruned range.
    start: u64,
    /// One bit for each row of the pruned range. A false bit marks a row that cannot match.
    mask: Mask,
}

impl PrunedRows {
    /// Prunes `row_range` with each conjunct of `filter`, in the order of the conjuncts.
    ///
    /// Each conjunct only prunes the rows that the previous conjuncts kept, as in a split task.
    pub async fn evaluate(
        reader: &dyn LayoutReader,
        row_range: Range<u64>,
        filter: &BoundExpression,
    ) -> VortexResult<Self> {
        let len = usize::try_from(row_range.end.saturating_sub(row_range.start))
            .map_err(|_| vortex_err!("scan row range {row_range:?} does not fit in usize"))?;
        let mut mask = Mask::new_true(len);
        for conjunct in bound_conjuncts(filter) {
            if mask.all_false() {
                break;
            }
            // The readers return a subset of the input mask, so the result replaces the mask
            // without another AND over all rows. The contract of `pruning_evaluation` allows a
            // reader to return more rows. Such a reader only keeps more splits, and the split
            // tasks prune and filter their rows again.
            mask = reader
                .pruning_evaluation(&row_range, &conjunct, mask)?
                .await?;
        }
        Ok(Self {
            start: row_range.start,
            mask,
        })
    }

    /// Returns false if no row of `range` can match the filter.
    ///
    /// Returns true for a range that is not inside the pruned range, because pruning did not
    /// check its rows.
    pub fn may_match(&self, range: &Range<u64>) -> bool {
        let (Some(start), Some(end)) = (
            range
                .start
                .checked_sub(self.start)
                .and_then(|s| usize::try_from(s).ok()),
            range
                .end
                .checked_sub(self.start)
                .and_then(|e| usize::try_from(e).ok()),
        ) else {
            return true;
        };
        if end > self.mask.len() {
            return true;
        }
        if start >= end {
            return false;
        }
        // Count the true bits of the range in place. `Mask::slices` would build a vector of all
        // runs of true bits in the pruned range.
        match self.mask.bit_buffer() {
            AllOr::All => true,
            AllOr::None => false,
            AllOr::Some(bits) => bits.count_range(start, end) > 0,
        }
    }

    /// Returns true if no row of the pruned range can match the filter.
    pub fn all_pruned(&self) -> bool {
        self.mask.all_false()
    }
}

#[cfg(test)]
mod tests {
    use vortex_mask::Mask;

    use super::PrunedRows;

    fn pruned(start: u64, len: usize, kept: &[(usize, usize)]) -> PrunedRows {
        PrunedRows {
            start,
            mask: Mask::from_slices(len, kept.to_vec()),
        }
    }

    #[test]
    fn may_match_finds_kept_rows_in_the_range() {
        // Rows 110..120 and 135..140 of the scan range 100..150 can match.
        let rows = pruned(100, 50, &[(10, 20), (35, 40)]);

        assert!(!rows.may_match(&(100..110)));
        assert!(rows.may_match(&(100..111)));
        assert!(rows.may_match(&(119..125)));
        assert!(!rows.may_match(&(120..135)));
        assert!(rows.may_match(&(130..150)));
        assert!(!rows.may_match(&(140..150)));
        assert!(!rows.may_match(&(110..110)));
    }

    #[test]
    fn may_match_keeps_ranges_outside_the_pruned_range() {
        let rows = pruned(100, 50, &[]);

        assert!(rows.all_pruned());
        assert!(!rows.may_match(&(100..150)));
        assert!(rows.may_match(&(90..110)));
        assert!(rows.may_match(&(140..160)));
    }

    #[test]
    fn may_match_with_all_rows_kept() {
        let rows = PrunedRows {
            start: 0,
            mask: Mask::new_true(10),
        };

        assert!(!rows.all_pruned());
        assert!(rows.may_match(&(3..4)));
    }
}
