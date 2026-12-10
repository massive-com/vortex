// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Pruning of the whole scan range before the scan builds its split tasks.

use std::ops::Range;

use vortex_error::VortexResult;
use vortex_expr::BoundExpression;

use crate::LayoutReader;
use crate::scan::filter::FilterExpr;

/// The row ranges of a scan range that the filter can match, after pruning with statistics.
///
/// The scan computes this once, before it builds the split tasks. A split without such rows gets
/// no task. The scan then does not register the projection reads of that split, and
/// it does not spend CPU time on it.
///
/// The ranges come from [`LayoutReader::pruning_row_ranges`], so they have the granularity of
/// the statistics (for example one zone of rows), not of single rows. The split tasks prune and
/// filter the rows of each kept split again.
#[derive(Clone, Debug)]
pub struct PrunedRows {
    /// The pruned range.
    range: Range<u64>,
    /// The sorted, disjoint ranges inside `range` that can hold matching rows.
    kept: Vec<Range<u64>>,
}

impl PrunedRows {
    /// Prunes `row_range` with each conjunct of `filter`.
    ///
    /// A row is kept only if every conjunct keeps it.
    pub async fn evaluate(
        reader: &dyn LayoutReader,
        row_range: Range<u64>,
        filter: &BoundExpression,
    ) -> VortexResult<Self> {
        let mut kept = if row_range.is_empty() {
            Vec::new()
        } else {
            vec![row_range.clone()]
        };
        for conjunct in FilterExpr::new(filter.clone()).conjuncts() {
            if kept.is_empty() {
                break;
            }
            let conjunct_ranges = reader.pruning_row_ranges(&row_range, conjunct)?.await?;
            kept = intersect(&kept, &normalize(conjunct_ranges, &row_range));
        }
        Ok(Self {
            range: row_range,
            kept,
        })
    }

    /// Returns false if no row of `range` can match the filter.
    ///
    /// Returns true for a range that is not inside the pruned range, because pruning did not
    /// check its rows.
    pub fn may_match(&self, range: &Range<u64>) -> bool {
        if range.start < self.range.start || range.end > self.range.end {
            return true;
        }
        if range.start >= range.end {
            return false;
        }
        let first_candidate = self.kept.partition_point(|kept| kept.end <= range.start);
        self.kept
            .get(first_candidate)
            .is_some_and(|kept| kept.start < range.end)
    }

    /// Returns true if no row of the pruned range can match the filter.
    pub fn all_pruned(&self) -> bool {
        self.kept.is_empty()
    }
}

/// Clips `ranges` to `bounds`, drops empty ranges, sorts them, and merges ranges that overlap or
/// touch.
///
/// The readers return sorted, disjoint ranges. This step keeps the pruning correct if a reader
/// does not: [`intersect`] needs sorted, disjoint input, or it can drop rows.
fn normalize(ranges: Vec<Range<u64>>, bounds: &Range<u64>) -> Vec<Range<u64>> {
    let mut clipped: Vec<Range<u64>> = ranges
        .into_iter()
        .map(|r| r.start.max(bounds.start)..r.end.min(bounds.end))
        .filter(|r| r.start < r.end)
        .collect();
    clipped.sort_unstable_by_key(|r| r.start);
    let mut merged: Vec<Range<u64>> = Vec::with_capacity(clipped.len());
    for r in clipped {
        match merged.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    merged
}

/// Returns the rows that are in both lists. Both lists must be sorted and disjoint.
pub(crate) fn intersect(left: &[Range<u64>], right: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while let (Some(l), Some(r)) = (left.get(i), right.get(j)) {
        let start = l.start.max(r.start);
        let end = l.end.min(r.end);
        if start < end {
            out.push(start..end);
        }
        // Advance the range that ends first. The other range can still overlap the next one.
        if l.end <= r.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::slice::from_ref;

    use super::PrunedRows;
    use super::intersect;
    use super::normalize;

    fn pruned(range: Range<u64>, kept: &[Range<u64>]) -> PrunedRows {
        PrunedRows {
            range,
            kept: kept.to_vec(),
        }
    }

    #[test]
    fn may_match_finds_kept_rows_in_the_range() {
        // Rows 110..120 and 135..140 of the scan range 100..150 can match.
        let rows = pruned(100..150, &[110..120, 135..140]);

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
        let rows = pruned(100..150, &[]);

        assert!(rows.all_pruned());
        assert!(!rows.may_match(&(100..150)));
        assert!(rows.may_match(&(90..110)));
        assert!(rows.may_match(&(140..160)));
    }

    #[test]
    fn may_match_with_all_rows_kept() {
        let rows = pruned(0..10, &[Range { start: 0, end: 10 }]);

        assert!(!rows.all_pruned());
        assert!(rows.may_match(&(3..4)));
    }

    #[test]
    fn intersect_keeps_rows_in_both_lists() {
        assert_eq!(
            intersect(&[0..10, 20..30, 40..50], &[5..25, 28..45]),
            vec![5..10, 20..25, 28..30, 40..45]
        );
        let first = Range { start: 0, end: 10 };
        let next = Range { start: 10, end: 20 };
        let all = Range { start: 0, end: 100 };
        assert_eq!(intersect(&[first], &[next]), Vec::<Range<u64>>::new());
        assert_eq!(intersect(from_ref(&all), &[]), Vec::<Range<u64>>::new());
        assert_eq!(intersect(from_ref(&all), from_ref(&all)), vec![all]);
    }

    #[test]
    fn normalize_clips_sorts_and_merges() {
        assert_eq!(
            normalize(
                vec![30..40, 0..10, 5..15, 15..20, 90..120, 50..50],
                &(2..100)
            ),
            vec![2..20, 30..40, 90..100]
        );
        assert_eq!(
            normalize(vec![0..1, 200..300], &(10..100)),
            Vec::<Range<u64>>::new()
        );
    }
}
