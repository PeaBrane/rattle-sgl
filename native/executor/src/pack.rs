use sgl_device::{Layout, Row};

/// Contiguous int32 payload, consumed as views by the model. The first three
/// slices form the decoder input. The last slice selects the logits to return.
pub struct Batch {
    pub bytes: Vec<u8>,
    pub sizes: [usize; 6],
}

impl Batch {
    /// Wire validation has already fenced aliases, identities and page bounds.
    pub fn new(
        layout: Layout,
        rows: &[Row],
        widths: &[usize],
        context: usize,
        vocab: u32,
    ) -> Result<Self, String> {
        if rows.is_empty() || widths.len() != rows.len() {
            return Err("invalid prediction widths".into());
        }
        let count = rows.iter().map(|r| r.tokens.len()).sum::<usize>();
        let mut inputs = vec![0u32; count * 3];
        let mut qo = vec![0];
        let mut kv = vec![0];
        let mut indices = Vec::new();
        let mut last = Vec::with_capacity(rows.len());
        let mut tails = Vec::with_capacity(rows.len());
        let mut offset = 0;
        for (row, &width) in rows.iter().zip(widths) {
            let end = row.start + row.tokens.len();
            if end > context || width >= row.tokens.len() {
                return Err("invalid model span".into());
            }
            let pages = end.div_ceil(layout.width);
            for (i, &token) in row.tokens.iter().enumerate() {
                if token >= vocab {
                    return Err("token outside vocabulary".into());
                }
                let pos = row.start + i;
                let slot = row.pages[pos / layout.width] * layout.width + pos % layout.width;
                inputs[offset] = token;
                inputs[count + offset] = pos as u32;
                inputs[count * 2 + offset] = slot as u32;
                offset += 1;
            }
            indices.extend(row.pages[..pages].iter().map(|&p| p as u32));
            qo.push(offset as u32);
            kv.push(indices.len() as u32);
            last.push(((end - 1) % layout.width + 1) as u32);
            tails.extend((offset - width - 1..offset).map(|t| t as u32));
        }
        let slices = [inputs, qo, kv, indices, last, tails];
        let sizes = slices.each_ref().map(Vec::len);
        let bytes = slices
            .into_iter()
            .flatten()
            .flat_map(u32::to_ne_bytes)
            .collect();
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
