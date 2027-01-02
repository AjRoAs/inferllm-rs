//! What the scores of attention get for how far apart two tokens are, in place of positions that rotate.

use forja::{Device, Tensor};

/// How much each head loses or wins with the distance between a query and a key.
#[derive(Clone, Debug, PartialEq)]
pub enum Distance {
    /// ALiBi: each head loses its slope for every token between them, before or after.
    Slopes(Vec<f32>),
    /// T5: `[buckets, heads]` learned values, for exact distances if they are short and for ranges of them if they are long,
    /// up to `most` tokens. Half of the buckets are for the keys after the query, if it sees them.
    Buckets { values: Vec<f32>, buckets: usize, most: usize },
}

impl Distance {
    /// `[1, heads, rows, columns]`, for a key that is `from + column - row` tokens after its query.
    pub(super) fn bias(&self, heads: usize, rows: usize, from: i64, columns: usize, causal: bool, device: &Device) -> Tensor {
        // One value for each distance that there is.
        let first = from - (rows as i64 - 1);
        let count = rows + columns - 1;
        let apart = (0..count as i64).map(|i| first + i);
        let each: Vec<f32> = match self {
            Distance::Slopes(slopes) => {
                slopes.iter().flat_map(|slope| apart.clone().map(move |d| -slope * d.unsigned_abs() as f32)).collect()
            }
            Distance::Buckets { values, buckets, most } => {
                let of: Vec<usize> = apart.map(|d| bucket(d, *buckets, *most, causal)).collect();
                (0..heads).flat_map(|h| of.iter().map(move |b| values[b * heads + h])).collect()
            }
        };
        let all: Vec<f32> = each
            .chunks(count)
            .flat_map(|each| (0..rows).flat_map(move |row| each[rows - 1 - row..][..columns].iter().copied()))
            .collect();
        Tensor::from_vec(all, &[1, heads, rows, columns], device)
    }
}

/// The bucket of a key that is `d` tokens after its query, as in Mesh TensorFlow.
fn bucket(d: i64, buckets: usize, most: usize, causal: bool) -> usize {
    let (first, buckets) = match causal {
        true => (0, buckets),
        false => (if d > 0 { buckets / 2 } else { 0 }, buckets / 2),
    };
    let d = if causal { (-d).max(0) } else { d.abs() } as usize;
    let exact = buckets / 2;
    first + if d < exact {
        d
    } else {
        // In F32, as the original.
        let far = (d as f32 / exact as f32).ln() / (most as f64 / exact as f64).ln() as f32 * (buckets - exact) as f32;
        (exact + far as usize).min(buckets - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where each one starts in `T5Attention._relative_position_bucket` of transformers 5.27.
    #[test]
    fn buckets_of_t5() {
        let both = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 23, 32, 46, 64, 91];
        let causal = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 21, 24, 27, 31, 35, 40, 46, 52, 59, 67, 77, 87, 99, 113];
        for (only, starts) in [(false, &both[..]), (true, &causal)] {
            for d in 0..1000 {
                let want = starts.iter().filter(|&&s| s <= d).count();
                assert_eq!(bucket(-d, 32, 128, only), want, "{d} before");
                assert_eq!(bucket(d, 32, 128, only), if only || d == 0 { 0 } else { 16 + want }, "{d} after");
            }
        }
    }

    #[test]
    fn a_value_for_each_pair() {
        let slopes = Distance::Slopes(vec![0.5, 0.25]);
        let got = slopes.bias(2, 2, -1, 3, false, &Device::cpu()).to_vec();
        assert_eq!(got, [-0.5, 0.0, -0.5, -1.0, -0.5, 0.0, -0.25, 0.0, -0.25, -0.5, -0.25, 0.0]);
    }
}
