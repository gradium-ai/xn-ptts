//! Small, reproducible float weights for the two encoder comparisons.
use safetensors::tensor::{Dtype, TensorView, serialize};

/// Keep the mel energies positive, the norms at unit gain and the projections nonuniform.
pub fn weights(shapes: &[(&str, &[usize])]) -> Vec<u8> {
    let mut seed = 42u32;
    let mut data = Vec::new();
    for &(name, shape) in shapes {
        let mut bytes = Vec::new();
        for _ in 0..shape.iter().product::<usize>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = seed as f32 / u32::MAX as f32;
            let value = match name {
                "frontend.mel_filters" | "frontend.window" => x,
                _ if name.ends_with("bias") => 0.0,
                _ if shape.len() == 1 => 1.0,
                _ => (x - 0.5) * 0.5,
            };
            bytes.extend(value.to_le_bytes());
        }
        data.push(bytes);
    }
    let views = shapes.iter().zip(&data).map(|(&(name, shape), bytes)| {
        (name, TensorView::new(Dtype::F32, shape.to_vec(), bytes).unwrap())
    });
    serialize(views, None).unwrap()
}
