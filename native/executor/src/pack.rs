#[cfg(feature = "native-gpu")]
use sgl_device::Dispatch;
use sgl_device::{Layout, Row};

/// Six contiguous int32 sections for native CUDA dispatch.
/// Sizes and offsets count words. No pointers are transferred over SGL3.
pub struct Batch {
    pub bytes: Vec<u8>,
    pub sizes: [usize; 6],
}

impl Batch {
    #[cfg(feature = "native-gpu")]
    pub fn pipeline(
        layout: Layout,
        plan: &Dispatch,
        context: usize,
        vocab: u32,
    ) -> Result<Self, String> {
        if layout != plan.layout() {
            return Err("dispatch layout changed".into());
        }
        let rows = plan.rows();
        Self::pack(
            layout,
            rows,
            std::iter::repeat_n(0, rows.len()),
            context,
            vocab,
            Some(plan.slots()),
        )
    }

    /// Wire validation has already fenced aliases, identities and page bounds.
    pub fn new(
        layout: Layout,
        rows: &[Row],
        widths: &[usize],
        context: usize,
        vocab: u32,
    ) -> Result<Self, String> {
        Self::pack(layout, rows, widths.iter().copied(), context, vocab, None)
    }

    fn pack(
        layout: Layout,
        rows: &[Row],
        widths: impl ExactSizeIterator<Item = usize> + Clone,
        context: usize,
        vocab: u32,
        slots: Option<&[u32]>,
    ) -> Result<Self, String> {
        let n = rows.len();
        if n == 0 || widths.len() != n {
            return Err("invalid prediction widths".into());
        }
        let (mut count, mut pages, mut outputs) = (0, 0, 0);
        for (row, width) in rows.iter().zip(widths.clone()) {
            let end = row
                .start
                .checked_add(row.tokens.len())
                .ok_or("row span overflow")?;
            if end > context || width >= row.tokens.len() {
                return Err("invalid model span".into());
            }
            let used = end.div_ceil(layout.width);
            if used > row.pages.len() {
                return Err("short model page table".into());
            }
            count += row.tokens.len();
            pages += used;
            outputs += width + 1;
        }
        // Fill the final buffer in place instead of allocating six temporary
        // vectors. The two cumulative offsets both begin with a zero.
        let sizes = [3 * count, n + 1, n + 1, pages, n, outputs];
        let mut bytes = vec![0; 4 * sizes.iter().sum::<usize>()];
        let (words, _) = bytes.as_chunks_mut::<4>();
        let (inputs, rest) = words.split_at_mut(sizes[0]);
        let (qo, rest) = rest.split_at_mut(sizes[1]);
        let (kv, rest) = rest.split_at_mut(sizes[2]);
        let (indices, rest) = rest.split_at_mut(sizes[3]);
        let (last, tails) = rest.split_at_mut(sizes[4]);
        let (mut offset, mut index, mut tail) = (0, 0, 0);
        for (i, (row, width)) in rows.iter().zip(widths).enumerate() {
            let end = row.start + row.tokens.len();
            for (j, &token) in row.tokens.iter().enumerate() {
                if token >= vocab {
                    return Err("token outside vocabulary".into());
                }
                let pos = row.start + j;
                let slot = match slots {
                    Some(bound) => bound[offset],
                    None => {
                        (row.pages[pos / layout.width] * layout.width + pos % layout.width) as u32
                    }
                };
                inputs[offset] = token.to_ne_bytes();
                inputs[count + offset] = (pos as u32).to_ne_bytes();
                inputs[2 * count + offset] = slot.to_ne_bytes();
                offset += 1;
            }
            for &page in &row.pages[..end.div_ceil(layout.width)] {
                indices[index] = (page as u32).to_ne_bytes();
                index += 1;
            }
            qo[i + 1] = (offset as u32).to_ne_bytes();
            kv[i + 1] = (index as u32).to_ne_bytes();
            last[i] = (((end - 1) % layout.width + 1) as u32).to_ne_bytes();
            for selected in offset - width - 1..offset {
                tails[tail] = (selected as u32).to_ne_bytes();
                tail += 1;
            }
        }
        Ok(Self { bytes, sizes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_suffixes_with_shared_prefix_and_nonmonotonic_pages() {
        let layout = Layout {
            pages: 8,
            width: 4,
            limit: 2,
        };
        let rows = [
            Row {
                rid: 7,
                ticket: 10,
                start: 6,
                pages: vec![4, 6, 2, 5],
                tokens: vec![99, 10, 11],
            },
            Row {
                rid: 8,
                ticket: 11,
                start: 4,
                pages: vec![4, 1],
                tokens: vec![12],
            },
        ];
        let batch = Batch::new(layout, &rows, &[1, 0], 9, 100).unwrap();
        assert_eq!(batch.sizes, [12, 3, 3, 5, 2, 3]);
        let words: Vec<_> = batch
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_ne_bytes(b))
            .collect();
        assert_eq!(
            words,
            [
                99, 10, 11, 12, 6, 7, 8, 4, 26, 27, 8, 4, 0, 3, 4, 0, 3, 5, 4, 6, 2, 4, 1, 1, 1, 1,
                2, 3,
            ]
        );
        assert!(Batch::new(layout, &rows, &[1, 0], 8, 100).is_err());
        assert!(Batch::new(layout, &rows, &[1, 0], 9, 99).is_err());
        assert!(Batch::new(layout, &rows, &[1, 1], 9, 100).is_err());
    }
}
