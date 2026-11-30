//! DeepSeek V4.1 image geometry and placeholder expansion, matching the Python
//! `deepseek_v41_image_processing` processor. Pixels use the shared PIL kernel.
use super::{ImagePlan, resize_patchify};
use crate::common::token_layout;
use crate::pipeline::{
    DecodedMedia, Geometry, MmFamilyProcessor, ProcessedItem, Tensor, TensorData, TokenLayout,
};

#[derive(Clone, Debug, serde::Deserialize)]
pub struct Dsv41Spec {
    pub image_token_id: i64,
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub min_pixels: usize,
    pub max_image_tokens: usize,
    pub max_wh_ratio: Option<f64>,
}

pub struct Dsv41Processor {
    spec: Dsv41Spec,
}

impl Dsv41Processor {
    pub fn new(spec: Dsv41Spec) -> Result<Self, String> {
        if spec.patch_size == 0
            || spec.patch_size > 128
            || spec.downsample_ratio == 0
            || spec.downsample_ratio > 128
            || !(4..=1_048_576).contains(&spec.max_image_tokens)
            || spec.min_pixels > 512 * 1024 * 1024
            || spec.max_wh_ratio.is_some_and(|r| !r.is_finite() || r < 1.0)
        {
            return Err("invalid dsv41 image processor geometry".into());
        }
        Ok(Self { spec })
    }

    fn token_count(&self, h: usize, w: usize) -> usize {
        h.div_ceil(self.spec.downsample_ratio) * (w.div_ceil(self.spec.downsample_ratio) + 1) + 2
    }

    pub fn plan(&self, original_h: usize, original_w: usize) -> Result<ImagePlan, String> {
        if original_h == 0 || original_w == 0 {
            return Err("dsv41: empty image".into());
        }
        let s = &self.spec;
        let p = s.patch_size as f64;
        let (mut h, mut w) = (original_h as f64, original_w as f64);
        if let Some(ratio) = s.max_wh_ratio {
            w = w.min(h * ratio);
        }
        if w * h < s.min_pixels as f64 {
            let ratio = (s.min_pixels as f64 / (w * h)).sqrt();
            w = (w * ratio).trunc();
            h = (h * ratio).trunc();
        }
        let (mut out_h, mut out_w) = (((h / p).ceil() * p) as usize, ((w / p).ceil() * p) as usize);
        if self.token_count(out_h / s.patch_size, out_w / s.patch_size) > s.max_image_tokens {
            let ratio = h / w;
            let max_w = ((s.max_image_tokens - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
            let max_h = max_w * ratio;
            let cell = s.patch_size * s.downsample_ratio;
            (out_h, out_w) = if max_w < 1.0 {
                ((s.max_image_tokens - 2) / 2 * cell, cell)
            } else if max_h < 1.0 {
                (cell, (s.max_image_tokens - 3) * cell)
            } else {
                let beta = (max_w.floor() * cell as f64 / w).min(max_h.floor() * cell as f64 / h);
                (
                    ((h * beta / p).floor() * p) as usize,
                    ((w * beta / p).floor() * p) as usize,
                )
            };
        }
        if out_h == 0
            || out_w == 0
            || self.token_count(out_h / s.patch_size, out_w / s.patch_size) > s.max_image_tokens
        {
            return Err("dsv41: image grid exceeds token budget".into());
        }
        let (mut resize_h, mut resize_w) = (out_h, out_w);
        let stretch = s
            .max_wh_ratio
            .is_some_and(|r| original_w as f64 >= r * original_h as f64);
        if !stretch {
            let aspect = original_w as f64 / original_h as f64;
            let target = out_w as f64 / out_h as f64;
            if aspect > target {
                resize_h = (original_h as f64 / original_w as f64 * out_w as f64).round_ties_even()
                    as usize;
            } else if aspect < target {
                resize_w = (original_w as f64 / original_h as f64 * out_h as f64).round_ties_even()
                    as usize;
            }
        }
        Ok(ImagePlan {
            out_h,
            out_w,
            resize_h,
            resize_w,
            top: ((out_h - resize_h) as f64 / 2.0).round_ties_even() as usize,
            left: ((out_w - resize_w) as f64 / 2.0).round_ties_even() as usize,
            patch_size: s.patch_size,
        })
    }
}

impl MmFamilyProcessor for Dsv41Processor {
    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem, String> {
        let DecodedMedia::Image { rgb, height, width } = media;
        let plan = self.plan(*height, *width)?;
        let (h, w, p) = (
            plan.out_h / plan.patch_size,
            plan.out_w / plan.patch_size,
            plan.patch_size,
        );
        let data = resize_patchify(rgb, *height, *width, plan)?;
        Ok(ProcessedItem {
            feature: Tensor {
                shape: vec![h * w, 3, p, p],
                data: TensorData::Bf16(data),
            },
            aux: [("n_vit_h", h), ("n_vit_w", w)]
                .into_iter()
                .map(|(name, n)| {
                    (
                        name.into(),
                        Tensor {
                            shape: vec![],
                            data: TensorData::I64(vec![n as i64]),
                        },
                    )
                })
                .collect(),
            geometry: Geometry::Grid([1, h as u32, w as u32]),
        })
    }

    fn layout(&self, input_ids: &[i64], items: &[Geometry]) -> Result<TokenLayout, String> {
        let counts = items
            .iter()
            .map(|Geometry::Grid([_, h, w])| self.token_count(*h as usize, *w as usize))
            .collect::<Vec<_>>();
        token_layout::layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_and_image_spans() {
        let p = Dsv41Processor::new(Dsv41Spec {
            image_token_id: 129264,
            patch_size: 14,
            downsample_ratio: 3,
            min_pixels: 295936,
            max_image_tokens: 1024,
            max_wh_ratio: None,
        })
        .unwrap();
        let plan = p.plan(32, 32).unwrap();
        assert_eq!((plan.out_h, plan.out_w), (546, 546));
        let layout = p
            .layout(
                &[1, 129264, 2, 129264, 3],
                &[Geometry::Grid([1, 39, 39]), Geometry::Grid([1, 3, 6])],
            )
            .unwrap();
        let expanded = token_layout::apply_layout(&[1, 129264, 2, 129264, 3], &layout, 2).unwrap();
        assert_eq!(expanded.offsets, vec![(1, 184), (186, 190)]);
        assert!(p.layout(&[1, 2], &[Geometry::Grid([1, 3, 6])]).is_err());
        for (h, w) in [(1, 10000), (10000, 1), (4000, 6000), (777, 1023)] {
            let plan = p.plan(h, w).unwrap();
            assert!(p.token_count(plan.out_h / 14, plan.out_w / 14) <= 1024);
        }
    }
}
