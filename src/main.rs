use anyhow::{Result, anyhow};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{sigmoid, softmax};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

// ═══════════════════════════════════════════════════════════════════════════
// KV Cache & Linear Attention State
// ═══════════════════════════════════════════════════════════════════════════

/// Cached key/value tensors for full attention layers.
/// Persists across autoregressive steps so we don't recompute.
struct KVCache {
    key_cache: Tensor,   // [max_seq, num_kv_heads, head_dim]
    value_cache: Tensor, // [max_seq, num_kv_heads, head_dim]
    seq_len: usize,      // current filled length
    capacity: usize,     // max sequence length
}

impl KVCache {
    fn new(max_seq: usize, num_kv_heads: usize, head_dim: usize, device: &Device) -> Result<Self> {
        let dtype = DType::F32;
        Ok(Self {
            key_cache: Tensor::zeros((max_seq, num_kv_heads, head_dim), dtype, device)?,
            value_cache: Tensor::zeros((max_seq, num_kv_heads, head_dim), dtype, device)?,
            seq_len: 0,
            capacity: max_seq,
        })
    }

    /// Append new key/value tensors and return the full cache up to current seq_len.
    fn append(&mut self, new_key: &Tensor, new_value: &Tensor) -> Result<()> {
        let k_sliced = new_key.squeeze(0)?.squeeze(0)?; // [heads, head_dim]
        let v_sliced = new_value.squeeze(0)?.squeeze(0)?;

        // Place at current position
        let k_pos = self.key_cache.narrow(0, self.seq_len, 1)?;
        let v_pos = self.value_cache.narrow(0, self.seq_len, 1)?;

        // Use scatter-like pattern: create mask and blend
        let k_reshaped = k_sliced.unsqueeze(0)?;
        let v_reshaped = v_sliced.unsqueeze(0)?;

        // For now, rebuild the slice we need
        self.key_cache = if self.seq_len == 0 {
            k_reshaped.contiguous()?
        } else {
            let existing = self.key_cache.narrow(0, 0, self.seq_len)?;
            Tensor::cat(&[existing, k_reshaped], 0)?.contiguous()?
        };

        self.value_cache = if self.seq_len == 0 {
            v_reshaped.contiguous()?
        } else {
            let existing = self.value_cache.narrow(0, 0, self.seq_len)?;
            Tensor::cat(&[existing, v_reshaped], 0)?.contiguous()?
        };

        self.seq_len += 1;
        Ok(())
    }

    /// Get the full cached keys/values for attention computation.
    fn get_cache(&self) -> Result<(Tensor, Tensor)> {
        let k = self.key_cache.narrow(0, 0, self.seq_len)?;
        let v = self.value_cache.narrow(0, 0, self.seq_len)?;
        Ok((k, v))
    }

    /// Clear cache for new sequence.
    fn clear(&mut self) {
        self.seq_len = 0;
    }
}

/// State cache for linear attention (Gated Delta Net) layers.
/// The recurrence state replaces the O(n) scan with O(1) per token.
struct LinearCache {
    /// Running weighted sum: [num_value_heads, key_head_dim, value_head_dim]
    /// Represents: Σ_{s≤t} (cum_decay[s→t] * beta[s] * k[s]ᵀ * v[s])
    state: Tensor,
    /// Conv1d state: [channels, kernel_dim] — maintains temporal context
    conv_state: Tensor,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
}

impl LinearCache {
    fn new(
        num_value_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
        conv_kernel_dim: usize,
        conv_channels: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            state: Tensor::zeros(
                (num_value_heads, key_head_dim, value_head_dim),
                DType::F32,
                device,
            )?,
            conv_state: Tensor::zeros((conv_channels, conv_kernel_dim), DType::F32, device)?,
            num_value_heads,
            key_head_dim,
            value_head_dim,
        })
    }

    fn clear(&mut self, device: &Device) -> Result<()> {
        self.state = Tensor::zeros(
            (self.num_value_heads, self.key_head_dim, self.value_head_dim),
            DType::F32,
            device,
        )?;
        Ok(())
    }
}

/// Unified cache for a single layer (either KV or Linear).
enum LayerCache {
    FullAttn(KVCache),
    Linear(LinearCache),
}

// ═══════════════════════════════════════════════════════════════════════════
// Configuration Structures
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub mrope_interleaved: bool,
    pub mrope_section: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct QwenTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: Option<f32>,
    pub rope_parameters: Option<RopeParameters>,
    pub head_dim: Option<usize>,
    pub linear_conv_kernel_dim: Option<usize>,
    pub linear_key_head_dim: Option<usize>,
    pub linear_num_key_heads: Option<usize>,
    pub linear_num_value_heads: Option<usize>,
    pub linear_value_head_dim: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    pub attn_output_gate: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct QwenRootConfig {
    pub text_config: QwenTextConfig,
}

// ═══════════════════════════════════════════════════════════════════════════
// Tensor Loading Infrastructure
// ═══════════════════════════════════════════════════════════════════════════

struct TensorIndex {
    mmaps: Vec<MmapedSafetensors>,
    map: HashMap<String, usize>,
}

impl TensorIndex {
    fn new(model_dir: &Path) -> Result<Self> {
        let mut shard_paths = Vec::<PathBuf>::new();
        for entry in std::fs::read_dir(model_dir)? {
            let path = entry?.path();
            if path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .eq_ignore_ascii_case("safetensors")
            {
                shard_paths.push(path);
            }
        }
        shard_paths.sort();

        let mmaps: Vec<MmapedSafetensors> = shard_paths
            .iter()
            .map(|p| unsafe { MmapedSafetensors::new(p) })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut map = HashMap::new();
        for (idx, mmap) in mmaps.iter().enumerate() {
            for (k, _) in mmap.tensors() {
                map.insert(k.to_string(), idx);
            }
        }
        Ok(Self { mmaps, map })
    }

    fn load(&self, key: &str, device: &Device) -> Result<Tensor> {
        let mmap_idx = *self
            .map
            .get(key)
            .ok_or_else(|| anyhow!("Missing tensor: {}", key))?;
        let raw_tensor = self.mmaps[mmap_idx].load(key, device)?;
        Ok(raw_tensor.to_dtype(DType::F32)?.contiguous()?)
    }

    fn contains(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }
}

fn load_first_match(tensors: &TensorIndex, keys: &[&str], device: &Device) -> Result<Tensor> {
    for key in keys {
        if let Ok(t) = tensors.load(key, device) {
            return Ok(t);
        }
    }
    Err(anyhow!("None of the tensor names were found"))
}

// ═══════════════════════════════════════════════════════════════════════════
// Core Operations
// ═══════════════════════════════════════════════════════════════════════════

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let weight = weight.to_dtype(DType::F32)?;
    let weight_dim = weight.dim(0)?;
    let last_dim = x.dim(x.rank() - 1)?;

    if last_dim == weight_dim {
        let variance = x.sqr()?.mean_keepdim(x.rank() - 1)?;
        let x_norm = x.broadcast_div(&(variance + eps)?.sqrt()?)?;
        Ok(x_norm.broadcast_mul(&weight)?)
    } else {
        let original_shape = x.shape().clone();
        let bsz = x.dim(0)?;
        let seq_len = x.dim(1)?;
        let num_groups = last_dim / weight_dim;
        let x_reshaped = x.reshape((bsz, seq_len, num_groups, weight_dim))?;
        let variance = x_reshaped.sqr()?.mean_keepdim(3)?;
        let x_norm = x_reshaped.broadcast_div(&(variance + eps)?.sqrt()?)?;
        let x_scaled = x_norm.broadcast_mul(&weight)?;
        Ok(x_scaled.reshape(original_shape)?)
    }
}

fn silu(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    Ok(x.broadcast_mul(&sigmoid(&x)?)?)
}

// ═══════════════════════════════════════════════════════════════════════════
// RoPE Implementation (Qwen3.5 style with partial rotary + M-RoPE sections)
// ═══════════════════════════════════════════════════════════════════════════

fn apply_rope(
    q: &Tensor,
    k: &Tensor,
    positions: &[u32],
    rope_theta: f32,
    partial_rotary_factor: f32,
    _mrope_section: &[usize],
) -> Result<(Tensor, Tensor)> {
    let seq_len = q.dim(1)?;
    let num_heads = q.dim(2)?;
    let head_dim = q.dim(3)?;

    let num_kv_heads = k.dim(2)?;

    // Partial rotary: only apply to first rotary_dim dimensions
    let rotary_dim = (head_dim as f32 * partial_rotary_factor) as usize;
    let half_rotary = rotary_dim / 2;

    let device = q.device();

    // Compute inverse frequencies
    let inv_freq: Vec<f32> = (0..half_rotary)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32))
        .collect();
    let inv_freq_t = Tensor::new(inv_freq.as_slice(), device)?.reshape((1, 1, half_rotary))?;

    // Position tensor
    let pos = Tensor::new(positions, device)?
        .to_dtype(DType::F32)?
        .reshape((1, seq_len, 1))?;

    // Compute angles
    let freqs = pos.broadcast_mul(&inv_freq_t)?; // [1, seq_len, half_rotary]
    let cos = freqs.cos()?.to_dtype(q.dtype())?;
    let sin = freqs.sin()?.to_dtype(q.dtype())?;

    // Expand for heads
    let cos_q = cos.unsqueeze(2)?.repeat((1, 1, num_heads, 1))?; // [1, seq, heads, half]
    let sin_q = sin.unsqueeze(2)?.repeat((1, 1, num_heads, 1))?;
    let cos_k = cos.unsqueeze(2)?.repeat((1, 1, num_kv_heads, 1))?;
    let sin_k = sin.unsqueeze(2)?.repeat((1, 1, num_kv_heads, 1))?;

    // Apply rotation to rotary portion
    let apply_rotation = |x: &Tensor, cos: &Tensor, sin: &Tensor| -> Result<Tensor> {
        let rotary_dim = half_rotary * 2;
        let non_rotary_dim = head_dim - rotary_dim;

        // Split into rotary and non-rotary parts
        let x_rotary = x.narrow(3, 0, rotary_dim)?;
        let x_non_rotary = if non_rotary_dim > 0 {
            Some(x.narrow(3, rotary_dim, non_rotary_dim)?)
        } else {
            None
        };

        // Split rotary into two halves for rotation
        let x1 = x_rotary.narrow(3, 0, half_rotary)?;
        let x2 = x_rotary.narrow(3, half_rotary, half_rotary)?;

        // Apply rotation: [x1*cos - x2*sin, x1*sin + x2*cos]
        let rotated_x1 = x1.broadcast_mul(cos)?.sub(&x2.broadcast_mul(sin)?)?;
        let rotated_x2 = x1.broadcast_mul(sin)?.add(&x2.broadcast_mul(cos)?)?;

        // Concatenate
        let rotated = Tensor::cat(&[&rotated_x1, &rotated_x2], 3)?;

        if let Some(non_rot) = x_non_rotary {
            Ok(Tensor::cat(&[&rotated, &non_rot], 3)?)
        } else {
            Ok(rotated)
        }
    };

    let q_rotated = apply_rotation(q, &cos_q, &sin_q)?;
    let k_rotated = apply_rotation(k, &cos_k, &sin_k)?;

    Ok((q_rotated, k_rotated))
}

// ═══════════════════════════════════════════════════════════════════════════
// Full Attention (Standard Multi-Head with QK Norm)
// ═══════════════════════════════════════════════════════════════════════════

fn full_attention(
    x: &Tensor,
    q_proj: &Tensor,
    k_proj: &Tensor,
    v_proj: &Tensor,
    o_proj: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    num_kv_heads: usize,
    rope_theta: f32,
    partial_rotary_factor: f32,
    mrope_section: &[usize],
    positions: &[u32],
) -> Result<Tensor> {
    let bsz = x.dim(0)?;
    let seq_len = x.dim(1)?;
    let hidden = x.dim(2)?;

    // Qwen3.5 packs full-attn query + linear-attn query into q_proj (4096 + 4096 = 8192).
    // Slice to just the full-attention portion.
    let q_proj = if q_proj.dim(0)? > hidden {
        q_proj.narrow(0, 0, hidden)?.contiguous()?
    } else {
        q_proj.clone()
    };

    // Derive head counts from weight shapes
    let kv_out_dim = k_proj.dim(0)?;
    let head_dim = kv_out_dim / num_kv_heads;
    let num_heads = hidden / head_dim;
    let num_kv_heads = num_kv_heads;

    // Project Q, K, V
    let q = x.broadcast_matmul(&q_proj.t()?.contiguous()?)?;
    let k = x.broadcast_matmul(&k_proj.t()?.contiguous()?)?;
    let v = x.broadcast_matmul(&v_proj.t()?.contiguous()?)?;

    // Reshape to [bsz, seq_len, heads, head_dim]
    let mut q = q.reshape((bsz, seq_len, num_heads, head_dim))?;
    let mut k = k.reshape((bsz, seq_len, num_kv_heads, head_dim))?;
    let v = v.reshape((bsz, seq_len, num_kv_heads, head_dim))?;

    // Apply QK norm if present
    if let Some(qn) = q_norm {
        q = rms_norm(&q, qn, 1e-6)?;
    }
    if let Some(kn) = k_norm {
        k = rms_norm(&k, kn, 1e-6)?;
    }

    // Apply RoPE
    let (q, k) = apply_rope(
        &q,
        &k,
        positions,
        rope_theta,
        partial_rotary_factor,
        mrope_section,
    )?;

    // Transpose to [bsz, heads, seq_len, head_dim]
    let q = q.transpose(1, 2)?.contiguous()?;
    let k = k.transpose(1, 2)?.contiguous()?;
    let v = v.transpose(1, 2)?.contiguous()?;

    // Repeat KV for GQA
    let repeat_factor = num_heads / num_kv_heads;
    let k = if repeat_factor > 1 {
        k.repeat((1, repeat_factor, 1, 1))?
    } else {
        k
    };
    let v = if repeat_factor > 1 {
        v.repeat((1, repeat_factor, 1, 1))?
    } else {
        v
    };

    // Attention scores
    let scale = (head_dim as f64).sqrt();
    let attn = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
    let mut attn = (attn / scale)?;

    // Causal mask
    let mask_data: Vec<f32> = (0..seq_len)
        .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    let mask = Tensor::new(mask_data.as_slice(), x.device())?.reshape((1, 1, seq_len, seq_len))?;
    attn = attn.broadcast_add(&mask)?;

    let attn = softmax(&attn, 3)?;
    let out = attn.matmul(&v)?;

    // Reshape back
    let out = out.transpose(1, 2)?.contiguous()?;
    let out = out.reshape((bsz, seq_len, hidden))?;

    // Output projection
    Ok(out.broadcast_matmul(&o_proj.t()?.contiguous()?)?)
}

/// Full attention with KV cache for incremental single-token inference.
/// Appends new K/V to cache, then computes attention using the full cache.
fn full_attention_cached(
    x: &Tensor, // [bsz, 1, hidden] — single token
    q_proj: &Tensor,
    k_proj: &Tensor,
    v_proj: &Tensor,
    o_proj: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    num_kv_heads: usize,
    rope_theta: f32,
    partial_rotary_factor: f32,
    mrope_section: &[usize],
    position: usize, // current token position (absolute)
    cache: &mut KVCache,
) -> Result<Tensor> {
    let bsz = x.dim(0)?;
    let hidden = x.dim(2)?;
    let device = x.device();

    let q_proj = if q_proj.dim(0)? > hidden {
        q_proj.narrow(0, 0, hidden)?.contiguous()?
    } else {
        q_proj.clone()
    };

    let kv_out_dim = k_proj.dim(0)?;
    let head_dim = kv_out_dim / num_kv_heads;
    let num_heads = hidden / head_dim;
    let num_kv_heads = num_kv_heads;

    // Project Q, K, V for single token
    let q = x.broadcast_matmul(&q_proj.t()?.contiguous()?)?;
    let k = x.broadcast_matmul(&k_proj.t()?.contiguous()?)?;
    let v = x.broadcast_matmul(&v_proj.t()?.contiguous()?)?;

    // Reshape to [bsz, 1, heads, head_dim]
    let mut q = q.reshape((bsz, 1, num_heads, head_dim))?;
    let mut k = k.reshape((bsz, 1, num_kv_heads, head_dim))?;
    let v = v.reshape((bsz, 1, num_kv_heads, head_dim))?;

    // Apply QK norm
    if let Some(qn) = q_norm {
        q = rms_norm(&q, qn, 1e-6)?;
    }
    if let Some(kn) = k_norm {
        k = rms_norm(&k, kn, 1e-6)?;
    }

    // Apply RoPE for this position
    let positions = vec![position as u32];
    let (q_rope, k_rope) = apply_rope(
        &q,
        &k,
        &positions,
        rope_theta,
        partial_rotary_factor,
        mrope_section,
    )?;

    // Append new K/V to cache
    let new_k = k_rope.squeeze(0)?; // [1, num_kv_heads, head_dim]
    let new_v = v.squeeze(0)?; // [1, num_kv_heads, head_dim]
    cache.append(&new_k, &new_v)?;

    // Get full cache including the newly appended K/V
    let (cached_k, cached_v) = cache.get_cache()?;
    // cached_k: [seq_len, num_kv_heads, head_dim]
    let total_seq = cache.seq_len;

    // Reshape to [bsz, seq_len, heads, head_dim]
    let k_full = cached_k.unsqueeze(0)?; // [1, seq_len, num_kv_heads, head_dim]
    let v_full = cached_v.unsqueeze(0)?;

    // Transpose to [bsz, heads, seq_len, head_dim]
    let q_t = q_rope.transpose(1, 2)?.contiguous()?;
    let k_t = k_full.transpose(1, 2)?.contiguous()?;
    let v_t = v_full.transpose(1, 2)?.contiguous()?;

    // Repeat KV for GQA
    let repeat_factor = num_heads / num_kv_heads;
    let k_t = if repeat_factor > 1 {
        k_t.repeat((1, repeat_factor, 1, 1))?
    } else {
        k_t
    };
    let v_t = if repeat_factor > 1 {
        v_t.repeat((1, repeat_factor, 1, 1))?
    } else {
        v_t
    };

    // Attention: Q @ K^T / sqrt(d)
    let scale = (head_dim as f64).sqrt();
    let attn = q_t.matmul(&k_t.transpose(2, 3)?.contiguous()?)?;
    let attn = (attn / scale)?;

    // Causal mask for single token: all cached positions are visible
    let mask_data: Vec<f32> = vec![0.0; total_seq];
    let mask = Tensor::new(mask_data.as_slice(), device)?.reshape((1, 1, 1, total_seq))?;
    let attn = attn.broadcast_add(&mask)?;

    let attn = softmax(&attn, 3)?;
    let out = attn.matmul(&v_t)?;

    // Reshape back
    let out = out.transpose(1, 2)?.contiguous()?;
    let out = out.reshape((bsz, 1, hidden))?;

    Ok(out.broadcast_matmul(&o_proj.t()?.contiguous()?)?)
}

/// Full attention that optionally populates KV cache during prefill.
/// When `cache` is Some, appends all K/V tensors to the cache.
fn full_attention_with_cache(
    x: &Tensor,
    q_proj: &Tensor,
    k_proj: &Tensor,
    v_proj: &Tensor,
    o_proj: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    num_kv_heads: usize,
    rope_theta: f32,
    partial_rotary_factor: f32,
    mrope_section: &[usize],
    positions: &[u32],
    mut cache: Option<&mut KVCache>,
) -> Result<Tensor> {
    let bsz = x.dim(0)?;
    let seq_len = x.dim(1)?;
    let hidden = x.dim(2)?;

    let q_proj = if q_proj.dim(0)? > hidden {
        q_proj.narrow(0, 0, hidden)?.contiguous()?
    } else {
        q_proj.clone()
    };

    let kv_out_dim = k_proj.dim(0)?;
    let head_dim = kv_out_dim / num_kv_heads;
    let num_heads = hidden / head_dim;
    let num_kv_heads = num_kv_heads;

    // Project Q, K, V
    let q = x.broadcast_matmul(&q_proj.t()?.contiguous()?)?;
    let k = x.broadcast_matmul(&k_proj.t()?.contiguous()?)?;
    let v = x.broadcast_matmul(&v_proj.t()?.contiguous()?)?;

    // Reshape to [bsz, seq_len, heads, head_dim]
    let mut q = q.reshape((bsz, seq_len, num_heads, head_dim))?;
    let mut k = k.reshape((bsz, seq_len, num_kv_heads, head_dim))?;
    let v = v.reshape((bsz, seq_len, num_kv_heads, head_dim))?;

    // Apply QK norm
    if let Some(qn) = q_norm {
        q = rms_norm(&q, qn, 1e-6)?;
    }
    if let Some(kn) = k_norm {
        k = rms_norm(&k, kn, 1e-6)?;
    }

    // Apply RoPE
    let (q, k) = apply_rope(
        &q,
        &k,
        positions,
        rope_theta,
        partial_rotary_factor,
        mrope_section,
    )?;

    // Append K/V to cache during prefill
    if let Some(cache) = &mut cache {
        for pos in 0..seq_len {
            let k_at_pos = k.narrow(1, pos, 1)?.squeeze(0)?.squeeze(0)?;
            let v_at_pos = v.narrow(1, pos, 1)?.squeeze(0)?.squeeze(0)?;
            cache.append(&k_at_pos, &v_at_pos)?;
        }
    }

    // Transpose to [bsz, heads, seq_len, head_dim]
    let q = q.transpose(1, 2)?.contiguous()?;
    let k = k.transpose(1, 2)?.contiguous()?;
    let v = v.transpose(1, 2)?.contiguous()?;

    // Repeat KV for GQA
    let repeat_factor = num_heads / num_kv_heads;
    let k = if repeat_factor > 1 {
        k.repeat((1, repeat_factor, 1, 1))?
    } else {
        k
    };
    let v = if repeat_factor > 1 {
        v.repeat((1, repeat_factor, 1, 1))?
    } else {
        v
    };

    // Attention scores
    let scale = (head_dim as f64).sqrt();
    let attn = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
    let mut attn = (attn / scale)?;

    // Causal mask
    let mask_data: Vec<f32> = (0..seq_len)
        .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    let mask = Tensor::new(mask_data.as_slice(), x.device())?.reshape((1, 1, seq_len, seq_len))?;
    attn = attn.broadcast_add(&mask)?;

    let attn = softmax(&attn, 3)?;
    let out = attn.matmul(&v)?;

    // Reshape back
    let out = out.transpose(1, 2)?.contiguous()?;
    let out = out.reshape((bsz, seq_len, hidden))?;

    Ok(out.broadcast_matmul(&o_proj.t()?.contiguous()?)?)
}

// ═══════════════════════════════════════════════════════════════════════════
// Linear Attention (Gated Delta Net / Mamba2-style SSM)
// ═══════════════════════════════════════════════════════════════════════════

fn linear_attention(
    x: &Tensor,
    in_proj_qkv: &Tensor,
    in_proj_z: &Tensor,
    in_proj_a: &Tensor,
    in_proj_b: &Tensor,
    a_log: &Tensor,
    conv1d_weight: &Tensor,
    _dt_bias: &Tensor,
    norm_weight: &Tensor,
    out_proj: &Tensor,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    conv_kernel_dim: usize,
) -> Result<Tensor> {
    let bsz = x.dim(0)?;
    let seq_len = x.dim(1)?;

    let key_dim = linear_num_key_heads * linear_key_head_dim;
    let value_dim = linear_num_value_heads * linear_value_head_dim;

    // Project to QKV
    let qkv = x.broadcast_matmul(&in_proj_qkv.t()?.contiguous()?)?;

    // Split Q, K, V
    let q = qkv.narrow(2, 0, key_dim)?.contiguous()?;
    let k = qkv.narrow(2, key_dim, key_dim)?.contiguous()?;
    let v = qkv.narrow(2, key_dim * 2, value_dim)?.contiguous()?;

    // Apply 1D convolution (depthwise, causal)
    // conv1d_weight is [channels, 1, kernel] — middle dim is groups, must be squeezed
    let apply_conv1d = |t: &Tensor, weight: &Tensor| -> Result<Tensor> {
        let dim = t.dim(2)?;
        let dtype = t.dtype();
        let device = t.device();
        let pad = conv_kernel_dim - 1;

        // Pad left: [bsz, seq, dim] -> [bsz, seq+pad, dim]
        let padding = Tensor::zeros((bsz, pad, dim), dtype, device)?;
        let t_padded = Tensor::cat(&[&padding, t], 1)?;

        // Apply conv via loop over positions (vectorized over dim)
        let mut outputs = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let mut sum = Tensor::zeros((bsz, dim), dtype, device)?;
            for k_idx in 0..conv_kernel_dim {
                let t_pos = pos + k_idx;
                // weight is [dim, 1, kernel] — squeeze BOTH groups and kernel dims to get [dim]
                let w = weight
                    .narrow(0, 0, dim)?
                    .narrow(2, k_idx, 1)?
                    .squeeze(2)?
                    .squeeze(1)?; // [dim]
                let val = t_padded.narrow(1, t_pos, 1)?.squeeze(1)?; // [bsz, dim]
                sum = sum.add(&val.broadcast_mul(&w)?)?;
            }
            outputs.push(sum.unsqueeze(1)?); // [bsz, 1, dim]
        }
        Ok(Tensor::cat(&outputs, 1)?) // [bsz, seq, dim]
    };

    // Slice conv1d weights
    let conv_w_q = conv1d_weight.narrow(0, 0, key_dim)?.contiguous()?;
    let conv_w_k = conv1d_weight.narrow(0, key_dim, key_dim)?.contiguous()?;
    let conv_w_v = conv1d_weight
        .narrow(0, key_dim * 2, value_dim)?
        .contiguous()?;

    let q_conv = apply_conv1d(&q, &conv_w_q)?;
    let k_conv = apply_conv1d(&k, &conv_w_k)?;
    let v_conv = apply_conv1d(&v, &conv_w_v)?;

    // Reshape to heads
    let q_conv = q_conv.reshape((bsz, seq_len, linear_num_key_heads, linear_key_head_dim))?;
    let k_conv = k_conv.reshape((bsz, seq_len, linear_num_key_heads, linear_key_head_dim))?;
    let v_conv = v_conv.reshape((bsz, seq_len, linear_num_value_heads, linear_value_head_dim))?;

    // Norm Q and K
    let q_normed = rms_norm(&q_conv, norm_weight, 1e-6)?;
    let k_normed = rms_norm(&k_conv, norm_weight, 1e-6)?;
    // Gating (per value head)
    let beta = x.broadcast_matmul(&in_proj_b.t()?.contiguous()?)?;
    let beta = sigmoid(&beta)?.reshape((bsz, seq_len, linear_num_value_heads, 1))?;

    // Decay - incorporate dt_bias for proper discretization
    // Decay - incorporate dt_bias for proper discretization
    // dt = softplus(dt_bias), A = -exp(A_log), decay = exp(dt * A)
    let dt = (_dt_bias.exp()? + 1.0)?.log()?; // softplus(dt_bias)
    let a_log_val = a_log.exp()?;
    let a_val = dt.broadcast_mul(&a_log_val)?.neg()?.exp()?; // exp(-softplus(dt_bias) * exp(A_log))

    let alpha = x.broadcast_matmul(&in_proj_a.t()?.contiguous()?)?;
    let alpha = sigmoid(&alpha)?.reshape((bsz, seq_len, linear_num_value_heads, 1))?;

    let a_val_broadcast = a_val.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(3)?;
    let decay = alpha.broadcast_mul(&a_val_broadcast)?;

    // Clamp decay to prevent overflow
    let decay = decay.minimum(&Tensor::ones_like(&decay)?)?;

    // Expand Q/K to match V heads (GQA-style)
    let q_h = q_normed.transpose(1, 2)?.contiguous()?; // [bsz, key_heads, seq, d_k]
    let k_h = k_normed.transpose(1, 2)?.contiguous()?;
    let v_h = v_conv.transpose(1, 2)?.contiguous()?; // [bsz, val_heads, seq, d_v]
    let beta_h = beta.transpose(1, 2)?.contiguous()?;
    let decay_h = decay.transpose(1, 2)?.contiguous()?;

    let kv_repeat = linear_num_value_heads / linear_num_key_heads;
    let q_h = if kv_repeat > 1 {
        q_h.unsqueeze(2)?
            .repeat((1, 1, kv_repeat, 1, 1))?
            .reshape((bsz, linear_num_value_heads, seq_len, linear_key_head_dim))?
    } else {
        q_h
    };
    let k_h = if kv_repeat > 1 {
        k_h.unsqueeze(2)?
            .repeat((1, 1, kv_repeat, 1, 1))?
            .reshape((bsz, linear_num_value_heads, seq_len, linear_key_head_dim))?
    } else {
        k_h
    };

    // Gated Delta Net: out[t] = Σ_{s≤t} (cum_decay[s→t] * beta[s] * (q[t]·k[s]) * v[s])
    let mut outputs = Vec::with_capacity(seq_len);

    for t in 0..seq_len {
        let q_t = q_h.narrow(2, t, 1)?.squeeze(2)?; // [bsz, val_heads, d_k]

        let mut weighted_kv = Tensor::zeros(
            (bsz, linear_num_value_heads, linear_value_head_dim),
            q_t.dtype(),
            q_t.device(),
        )?;

        for s in 0..=t {
            let k_s = k_h.narrow(2, s, 1)?.squeeze(2)?;
            let v_s = v_h.narrow(2, s, 1)?.squeeze(2)?;
            let beta_s = beta_h.narrow(2, s, 1)?.squeeze(2)?;

            // q·k dot product
            let qk = q_t.broadcast_mul(&k_s)?.sum_keepdim(2)?; // [bsz, val_heads, 1]

            // Cumulative decay
            let mut cum_decay =
                Tensor::ones((bsz, linear_num_value_heads, 1), q_t.dtype(), q_t.device())?;
            for d in (s + 1)..=t {
                let decay_d = decay_h.narrow(2, d, 1)?.squeeze(2)?;
                cum_decay = cum_decay.broadcast_mul(&decay_d)?;
            }

            // Weighted contribution
            let scale = qk.broadcast_mul(&beta_s)?.broadcast_mul(&cum_decay)?;
            weighted_kv = weighted_kv.add(&v_s.broadcast_mul(&scale)?)?;
        }

        outputs.push(weighted_kv.unsqueeze(2)?);
    }

    let out = Tensor::cat(&outputs, 2)?;
    let out = out.transpose(1, 2)?.contiguous()?;
    let out = out.reshape((bsz, seq_len, value_dim))?;

    // Output gate
    let z = x.broadcast_matmul(&in_proj_z.t()?.contiguous()?)?;
    let gate = silu(&z)?;
    let gated_out = out.broadcast_mul(&gate.narrow(2, 0, value_dim)?)?;

    // Output projection
    Ok(gated_out.broadcast_matmul(&out_proj.t()?.contiguous()?)?)
}

/// Incremental linear attention using cached recurrence state (O(1) per token).
/// The Gated Delta Net recurrence:
///   state[t] = decay[t] * state[t-1] + beta[t] * k[t]^T @ v[t]
///   output[t] = q[t] @ state[t]
fn linear_attention_incremental(
    x: &Tensor,
    in_proj_qkv: &Tensor,
    in_proj_z: &Tensor,
    in_proj_a: &Tensor,
    in_proj_b: &Tensor,
    a_log: &Tensor,
    conv1d_weight: &Tensor,
    _dt_bias: &Tensor,
    norm_weight: &Tensor,
    out_proj: &Tensor,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    conv_kernel_dim: usize,
    cache: &mut LinearCache,
) -> Result<Tensor> {
    let bsz = x.dim(0)?;
    let device = x.device();

    let key_dim = linear_num_key_heads * linear_key_head_dim;
    let value_dim = linear_num_value_heads * linear_value_head_dim;

    // Project to QKV (single token)
    let qkv = x.broadcast_matmul(&in_proj_qkv.t()?.contiguous()?)?;
    let q = qkv.narrow(2, 0, key_dim)?.contiguous()?;
    let k = qkv.narrow(2, key_dim, key_dim)?.contiguous()?;
    let v = qkv.narrow(2, key_dim * 2, value_dim)?.contiguous()?;

    // Apply 1D convolution (causal, incremental)
    // conv_state is [linear_channels, conv_kernel_dim] = [8192, 4]
    // Each call (q/k/v) uses its own channel slice
    let apply_conv1d_incremental =
        |t: &Tensor, weight: &Tensor, cache: &Tensor, ch_offset: usize| -> Result<Tensor> {
            let dim = t.dim(2)?;
            let dtype = t.dtype();
            let device = t.device();

            // Slice cache to only the channels for this tensor
            let cache_slice = cache.narrow(0, ch_offset, dim)?; // [dim, kernel_dim]

            // t is [bsz, 1, dim], cache_slice is [dim, kernel_dim]
            // Output = w[0]*t + sum(w[i]*cache_slice[i-1] for i in 1..kernel)
            let w0 = weight
                .narrow(0, 0, dim)?
                .narrow(2, 0, 1)?
                .squeeze(2)?
                .squeeze(1)?; // [dim]
            let mut out = t.squeeze(1)?.broadcast_mul(&w0)?; // [bsz, dim]

            for i in 1..conv_kernel_dim {
                let wi = weight
                    .narrow(0, 0, dim)?
                    .narrow(2, i, 1)?
                    .squeeze(2)?
                    .squeeze(1)?;
                let cached = cache_slice.narrow(1, i - 1, 1)?.squeeze(1)?; // [dim]
                out = out.add(&cached.broadcast_mul(&wi)?)?;
            }

            Ok(out.unsqueeze(1)?) // [bsz, 1, dim]
        };

    let conv_w_q = conv1d_weight.narrow(0, 0, key_dim)?.contiguous()?;
    let conv_w_k = conv1d_weight.narrow(0, key_dim, key_dim)?.contiguous()?;
    let conv_w_v = conv1d_weight
        .narrow(0, key_dim * 2, value_dim)?
        .contiguous()?;

    // DEBUG
    println!(
        "  conv1d_weight: {:?}, w_q: {:?}, w_k: {:?}, w_v: {:?}",
        conv1d_weight.shape(),
        conv_w_q.shape(),
        conv_w_k.shape(),
        conv_w_v.shape()
    );
    println!(
        "  qkv: {:?}, in_proj_a: {:?}, in_proj_b: {:?}, q: {:?}, k: {:?}, v: {:?}",
        in_proj_qkv.shape(),
        in_proj_a.shape(),
        in_proj_b.shape(),
        q.shape(),
        k.shape(),
        v.shape()
    );
    println!(
        "  key_dim={}, value_dim={}, conv_kernel={}",
        key_dim, value_dim, conv_kernel_dim
    );

    let q_conv = apply_conv1d_incremental(&q, &conv_w_q, &cache.conv_state, 0)?;
    let k_conv = apply_conv1d_incremental(&k, &conv_w_k, &cache.conv_state, key_dim)?;
    let v_conv = apply_conv1d_incremental(&v, &conv_w_v, &cache.conv_state, key_dim * 2)?;

    // Reshape to heads: [bsz, 1, heads, head_dim]
    let q_normed = q_conv.reshape((bsz, 1, linear_num_key_heads, linear_key_head_dim))?;
    let k_normed = k_conv.reshape((bsz, 1, linear_num_key_heads, linear_key_head_dim))?;
    let v_h = v_conv.reshape((bsz, 1, linear_num_value_heads, linear_value_head_dim))?;

    // Apply RMS norm
    let q_normed = rms_norm(&q_normed, norm_weight, 1e-6)?;
    let k_normed = rms_norm(&k_normed, norm_weight, 1e-6)?;

    // Gating
    let beta = x.broadcast_matmul(&in_proj_b.t()?.contiguous()?)?;
    let beta = sigmoid(&beta)?.reshape((bsz, 1, linear_num_value_heads, 1))?;

    // Decay
    let dt = (_dt_bias.exp()? + 1.0)?.log()?;
    let a_val = a_log.exp()?;
    let a_val = dt.broadcast_mul(&a_val)?.neg()?.exp()?;
    let alpha = x.broadcast_matmul(&in_proj_a.t()?.contiguous()?)?;
    let alpha = sigmoid(&alpha)?.reshape((bsz, 1, linear_num_value_heads, 1))?;
    let a_val_broadcast = a_val.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(3)?;
    let decay = alpha.broadcast_mul(&a_val_broadcast)?;
    let decay = decay.minimum(&Tensor::ones_like(&decay)?)?;

    // Expand Q/K to match V heads
    let q_t = if linear_num_value_heads > linear_num_key_heads {
        let kv_repeat = linear_num_value_heads / linear_num_key_heads;
        q_normed
            .unsqueeze(2)?
            .repeat((1, 1, kv_repeat, 1, 1))?
            .reshape((bsz, 1, linear_num_value_heads, linear_key_head_dim))?
    } else {
        q_normed
    };
    let k_t = if linear_num_value_heads > linear_num_key_heads {
        let kv_repeat = linear_num_value_heads / linear_num_key_heads;
        k_normed
            .unsqueeze(2)?
            .repeat((1, 1, kv_repeat, 1, 1))?
            .reshape((bsz, 1, linear_num_value_heads, linear_key_head_dim))?
    } else {
        k_normed
    };

    // Incremental state update:
    // state = decay * state + beta * (k^T @ v)
    // output = q @ state
    //
    // state: [num_value_heads, key_head_dim, value_head_dim]
    // q_t: [bsz, 1, num_value_heads, key_head_dim]
    // k_t: [bsz, 1, num_value_heads, key_head_dim]
    // v_h: [bsz, 1, num_value_heads, value_head_dim]
    // beta: [bsz, 1, num_value_heads, 1]
    // decay: [bsz, 1, num_value_heads, 1]

    let q_t = q_t.squeeze(1)?; // [bsz, num_value_heads, key_head_dim]
    let k_t = k_t.squeeze(1)?; // [bsz, num_value_heads, key_head_dim]
    let v_h = v_h.squeeze(1)?; // [bsz, num_value_heads, value_head_dim]
    let beta_s = beta.squeeze(1)?.squeeze(2)?; // [bsz, num_value_heads]
    let decay_s = decay.squeeze(1)?.squeeze(2)?; // [bsz, num_value_heads]

    // k^T @ v: [num_value_heads, key_head_dim, value_head_dim]
    // For each value head: outer product of k and v
    // cache.state: [num_value_heads, key_head_dim, value_head_dim]
    let v_h_unsq = v_h.unsqueeze(2)?;
    let outer = k_t.unsqueeze(3)?.broadcast_mul(&v_h_unsq)?; // [bsz, heads, key_dim, val_dim]

    // Update state: decay * old_state + beta * outer
    // We need to handle bsz=1 specially
    let decay_expanded = decay_s.unsqueeze(2)?.unsqueeze(3)?; // [bsz, heads, 1, 1]
    let beta_expanded = beta_s.unsqueeze(2)?.unsqueeze(3)?; // [bsz, heads, 1, 1]

    let new_state = cache
        .state
        .unsqueeze(0)?
        .broadcast_mul(&decay_expanded)?
        .add(&outer.broadcast_mul(&beta_expanded)?)?; // [bsz, heads, key_dim, val_dim]

    // Output: q @ state -> [bsz, heads, val_dim]
    let out = q_t.unsqueeze(3)?.broadcast_mul(&new_state)?.sum(2)?; // [bsz, heads, val_dim]

    // Update cache state for next token
    cache.state = new_state.squeeze(0)?.contiguous()?;

    // Update conv state: shift left and append new token values
    // conv_state shape: [key_dim*2+value_dim, conv_kernel_dim-1]
    // For next token, drop col 0, append new values at end
    let q_val = q.squeeze(0)?.squeeze(0)?; // [key_dim]
    let k_val = k.squeeze(0)?.squeeze(0)?; // [key_dim]
    let v_val = v.squeeze(0)?.squeeze(0)?; // [value_dim]
    let new_conv = Tensor::cat(&[&q_val, &k_val, &v_val], 0)?; // [total_channels]
    let total_channels = key_dim * 2 + value_dim;
    if conv_kernel_dim > 1 {
        let shifted = cache.conv_state.narrow(1, 0, conv_kernel_dim - 2)?; // [channels, kernel-2]
        cache.conv_state = Tensor::cat(&[shifted, new_conv.unsqueeze(1)?], 1)?.contiguous()?;
    }

    // Reshape and apply output gate
    let out = out.reshape((bsz, 1, value_dim))?;
    let z = x.broadcast_matmul(&in_proj_z.t()?.contiguous()?)?;
    let gate = silu(&z)?;
    let gated_out = out.broadcast_mul(&gate.narrow(2, 0, value_dim)?)?;

    // NOTE: Cache state is NOT updated here because cache is immutable (&LinearCache).
    // Use linear_attention_with_cache for prefill which properly populates the cache.

    Ok(gated_out.broadcast_matmul(&out_proj.t()?.contiguous()?)?)
}

/// Linear attention for prefill (batch mode) that optionally populates the state cache.
fn linear_attention_with_cache(
    x: &Tensor,
    in_proj_qkv: &Tensor,
    in_proj_z: &Tensor,
    in_proj_a: &Tensor,
    in_proj_b: &Tensor,
    a_log: &Tensor,
    conv1d_weight: &Tensor,
    dt_bias: &Tensor,
    norm_weight: &Tensor,
    out_proj: &Tensor,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    conv_kernel_dim: usize,
    mut cache: Option<&mut LinearCache>,
) -> Result<Tensor> {
    let bsz = x.dim(0)?;
    let seq_len = x.dim(1)?;
    let key_dim = linear_num_key_heads * linear_key_head_dim;
    let value_dim = linear_num_value_heads * linear_value_head_dim;

    let qkv = x.broadcast_matmul(&in_proj_qkv.t()?.contiguous()?)?;
    let q = qkv.narrow(2, 0, key_dim)?.contiguous()?;
    let k = qkv.narrow(2, key_dim, key_dim)?.contiguous()?;
    let v = qkv.narrow(2, key_dim * 2, value_dim)?.contiguous()?;

    let apply_conv1d = |t: &Tensor, weight: &Tensor| -> Result<Tensor> {
        let dim = t.dim(2)?;
        let dtype = t.dtype();
        let device = t.device();
        let pad = conv_kernel_dim - 1;
        let padding = Tensor::zeros((bsz, pad, dim), dtype, device)?;
        let t_padded = Tensor::cat(&[&padding, t], 1)?;
        let mut outputs = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let mut sum = Tensor::zeros((bsz, dim), dtype, device)?;
            for k_idx in 0..conv_kernel_dim {
                let t_pos = pos + k_idx;
                let w = weight
                    .narrow(0, 0, dim)?
                    .narrow(2, k_idx, 1)?
                    .squeeze(2)?
                    .squeeze(1)?;
                let val = t_padded.narrow(1, t_pos, 1)?.squeeze(1)?;
                sum = sum.add(&val.broadcast_mul(&w)?)?;
            }
            outputs.push(sum.unsqueeze(1)?);
        }
        Ok(Tensor::cat(&outputs, 1)?)
    };

    let conv_w_q = conv1d_weight.narrow(0, 0, key_dim)?.contiguous()?;
    let conv_w_k = conv1d_weight.narrow(0, key_dim, key_dim)?.contiguous()?;
    let conv_w_v = conv1d_weight
        .narrow(0, key_dim * 2, value_dim)?
        .contiguous()?;

    let q_conv = apply_conv1d(&q, &conv_w_q)?;
    let k_conv = apply_conv1d(&k, &conv_w_k)?;
    let v_conv = apply_conv1d(&v, &conv_w_v)?;

    let q_conv = q_conv.reshape((bsz, seq_len, linear_num_key_heads, linear_key_head_dim))?;
    let k_conv = k_conv.reshape((bsz, seq_len, linear_num_key_heads, linear_key_head_dim))?;
    let v_conv = v_conv.reshape((bsz, seq_len, linear_num_value_heads, linear_value_head_dim))?;

    let q_normed = rms_norm(&q_conv, norm_weight, 1e-6)?;
    let k_normed = rms_norm(&k_conv, norm_weight, 1e-6)?;

    let beta = x.broadcast_matmul(&in_proj_b.t()?.contiguous()?)?;
    let beta = sigmoid(&beta)?.reshape((bsz, seq_len, linear_num_value_heads, 1))?;

    let dt = (dt_bias.exp()? + 1.0)?.log()?;
    let a_val = a_log.exp()?;
    let a_val = dt.broadcast_mul(&a_val)?.neg()?.exp()?;
    let alpha = x.broadcast_matmul(&in_proj_a.t()?.contiguous()?)?;
    let alpha = sigmoid(&alpha)?.reshape((bsz, seq_len, linear_num_value_heads, 1))?;
    let a_val_broadcast = a_val.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(3)?;
    let decay = alpha.broadcast_mul(&a_val_broadcast)?;
    let decay = decay.minimum(&Tensor::ones_like(&decay)?)?;

    let q_h = q_normed.transpose(1, 2)?.contiguous()?;
    let k_h = k_normed.transpose(1, 2)?.contiguous()?;
    let v_h = v_conv.transpose(1, 2)?.contiguous()?;
    let beta_h = beta.transpose(1, 2)?.contiguous()?;
    let decay_h = decay.transpose(1, 2)?.contiguous()?;

    let kv_repeat = linear_num_value_heads / linear_num_key_heads;
    let q_h = if kv_repeat > 1 {
        q_h.unsqueeze(2)?
            .repeat((1, 1, kv_repeat, 1, 1))?
            .reshape((bsz, linear_num_value_heads, seq_len, linear_key_head_dim))?
    } else {
        q_h
    };
    let k_h = if kv_repeat > 1 {
        k_h.unsqueeze(2)?
            .repeat((1, 1, kv_repeat, 1, 1))?
            .reshape((bsz, linear_num_value_heads, seq_len, linear_key_head_dim))?
    } else {
        k_h
    };

    let mut outputs = Vec::with_capacity(seq_len);
    let mut state = Tensor::zeros(
        (
            bsz,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
        ),
        q_h.dtype(),
        q_h.device(),
    )?;

    for t in 0..seq_len {
        let q_t = q_h.narrow(2, t, 1)?.squeeze(2)?;
        let k_t = k_h.narrow(2, t, 1)?.squeeze(2)?;
        let v_t = v_h.narrow(2, t, 1)?.squeeze(2)?;
        let beta_t = beta_h.narrow(2, t, 1)?.squeeze(2)?;
        let decay_t = decay_h.narrow(2, t, 1)?.squeeze(2)?;
        let outer = {
            let v_t_unsq = v_t.unsqueeze(2)?;
            k_t.unsqueeze(3)?.broadcast_mul(&v_t_unsq)?
        };
        let decay_expanded = decay_t.unsqueeze(2)?; // [bsz, heads, 1, 1] to match 4D state
        let beta_expanded = beta_t.unsqueeze(2)?;
        state = state
            .broadcast_mul(&decay_expanded)?
            .add(&outer.broadcast_mul(&beta_expanded)?)?;
        let out = q_t.unsqueeze(3)?.broadcast_mul(&state)?.sum(2)?;
        outputs.push(out.unsqueeze(2)?);
    }

    if let Some(cache) = &mut cache {
        let final_state = state.squeeze(0)?;
        cache.state = final_state.contiguous()?;
    }

    let out = Tensor::cat(&outputs, 2)?.transpose(1, 2)?.contiguous()?;
    let out = out.reshape((bsz, seq_len, value_dim))?;
    let z = x.broadcast_matmul(&in_proj_z.t()?.contiguous()?)?;
    let gate = silu(&z)?;
    let gated_out = out.broadcast_mul(&gate.narrow(2, 0, value_dim)?)?;
    Ok(gated_out.broadcast_matmul(&out_proj.t()?.contiguous()?)?)
}

// ═══════════════════════════════════════════════════════════════════════════
// MLP
// ═══════════════════════════════════════════════════════════════════════════

fn mlp(x: &Tensor, gate_proj: &Tensor, up_proj: &Tensor, down_proj: &Tensor) -> Result<Tensor> {
    let gate = x.broadcast_matmul(&gate_proj.t()?.contiguous()?)?;
    let up = x.broadcast_matmul(&up_proj.t()?.contiguous()?)?;
    let act = silu(&gate)?;
    let fused = act.broadcast_mul(&up)?;
    Ok(fused.broadcast_matmul(&down_proj.t()?.contiguous()?)?)
}

// ═══════════════════════════════════════════════════════════════════════════
// Model Structure for Autoregressive Generation
// ═══════════════════════════════════════════════════════════════════════════

struct Model {
    config: QwenTextConfig,
    tensors: TensorIndex,
    embed_tokens: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
    tokenizer: Tokenizer,
    gpu: Device,
    cpu: Device,
    rope_theta: f32,
    partial_rotary: f32,
    mrope_section: Vec<usize>,
    layer_types: Vec<String>,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    conv_kernel_dim: usize,
    // Per-layer caches for incremental (O(1) per token) inference
    layer_caches: Vec<LayerCache>,
    max_seq_len: usize,
}

impl Model {
    /// Forward pass with cache support.
    /// Runs forward pass with cache support.
    /// For seq_len==1: incremental single-token inference (O(1) per token).
    /// For seq_len>1: batch prefill with cache population.
    fn forward(&mut self, input_ids: &[u32], position_offset: usize) -> Result<Tensor> {
        let seq_len = input_ids.len();
        let positions: Vec<u32> = (position_offset as u32..).take(seq_len).collect();

        // Embed
        let input_tensor = Tensor::new(input_ids, &self.cpu)?.to_dtype(DType::U32)?;
        let hidden_states_cpu = self.embed_tokens.index_select(&input_tensor, 0)?;
        let mut hidden_states = hidden_states_cpu
            .unsqueeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&self.gpu)?;

        // Run through layers
        for layer_idx in 0..self.config.num_hidden_layers {
            let layer_type = &self.layer_types[layer_idx];
            let prefix = format!("model.language_model.layers.{}", layer_idx);

            match layer_type.as_str() {
                "full_attention" => {
                    let q_proj = self
                        .tensors
                        .load(&format!("{}.self_attn.q_proj.weight", prefix), &self.gpu)?;
                    let k_proj = self
                        .tensors
                        .load(&format!("{}.self_attn.k_proj.weight", prefix), &self.gpu)?;
                    let v_proj = self
                        .tensors
                        .load(&format!("{}.self_attn.v_proj.weight", prefix), &self.gpu)?;
                    let o_proj = self
                        .tensors
                        .load(&format!("{}.self_attn.o_proj.weight", prefix), &self.gpu)?;
                    let input_norm = self
                        .tensors
                        .load(&format!("{}.input_layernorm.weight", prefix), &self.gpu)?;

                    let q_norm = self
                        .tensors
                        .contains(&format!("{}.self_attn.q_norm.weight", prefix))
                        .then(|| {
                            self.tensors
                                .load(&format!("{}.self_attn.q_norm.weight", prefix), &self.gpu)
                                .ok()
                        })
                        .flatten();
                    let k_norm = self
                        .tensors
                        .contains(&format!("{}.self_attn.k_norm.weight", prefix))
                        .then(|| {
                            self.tensors
                                .load(&format!("{}.self_attn.k_norm.weight", prefix), &self.gpu)
                                .ok()
                        })
                        .flatten();

                    let normed = rms_norm(&hidden_states, &input_norm, self.config.rms_norm_eps)?;

                    // Get mutable cache reference
                    let cache_opt = self.layer_caches.get_mut(layer_idx);

                    let attn_out = match cache_opt {
                        Some(LayerCache::FullAttn(kv_cache)) => {
                            if seq_len == 1 {
                                // Incremental mode
                                full_attention_cached(
                                    &normed,
                                    &q_proj,
                                    &k_proj,
                                    &v_proj,
                                    &o_proj,
                                    q_norm.as_ref(),
                                    k_norm.as_ref(),
                                    self.config.num_key_value_heads,
                                    self.rope_theta,
                                    self.partial_rotary,
                                    &self.mrope_section,
                                    position_offset,
                                    kv_cache,
                                )?
                            } else {
                                // Prefill: compute attention and populate cache
                                full_attention_with_cache(
                                    &normed,
                                    &q_proj,
                                    &k_proj,
                                    &v_proj,
                                    &o_proj,
                                    q_norm.as_ref(),
                                    k_norm.as_ref(),
                                    self.config.num_key_value_heads,
                                    self.rope_theta,
                                    self.partial_rotary,
                                    &self.mrope_section,
                                    &positions,
                                    Some(kv_cache),
                                )?
                            }
                        }
                        Some(_) => {
                            return Err(anyhow!("Cache type mismatch at layer {}", layer_idx));
                        }
                        None => {
                            // Batch mode, no cache
                            full_attention(
                                &normed,
                                &q_proj,
                                &k_proj,
                                &v_proj,
                                &o_proj,
                                q_norm.as_ref(),
                                k_norm.as_ref(),
                                self.config.num_key_value_heads,
                                self.rope_theta,
                                self.partial_rotary,
                                &self.mrope_section,
                                &positions,
                            )?
                        }
                    };
                    hidden_states = hidden_states.add(&attn_out)?;
                }
                "linear_attention" => {
                    let in_proj_qkv = self.tensors.load(
                        &format!("{}.linear_attn.in_proj_qkv.weight", prefix),
                        &self.gpu,
                    )?;
                    let in_proj_z = self.tensors.load(
                        &format!("{}.linear_attn.in_proj_z.weight", prefix),
                        &self.gpu,
                    )?;
                    let in_proj_a = self.tensors.load(
                        &format!("{}.linear_attn.in_proj_a.weight", prefix),
                        &self.gpu,
                    )?;
                    let in_proj_b = self.tensors.load(
                        &format!("{}.linear_attn.in_proj_b.weight", prefix),
                        &self.gpu,
                    )?;
                    let a_log = self
                        .tensors
                        .load(&format!("{}.linear_attn.A_log", prefix), &self.gpu)?;
                    let conv1d_weight = self
                        .tensors
                        .load(&format!("{}.linear_attn.conv1d.weight", prefix), &self.gpu)?;
                    let dt_bias = self
                        .tensors
                        .load(&format!("{}.linear_attn.dt_bias", prefix), &self.gpu)?;
                    let norm_weight = self
                        .tensors
                        .load(&format!("{}.linear_attn.norm.weight", prefix), &self.gpu)?;
                    let out_proj = self.tensors.load(
                        &format!("{}.linear_attn.out_proj.weight", prefix),
                        &self.gpu,
                    )?;
                    let input_norm = self
                        .tensors
                        .load(&format!("{}.input_layernorm.weight", prefix), &self.gpu)?;

                    let normed = rms_norm(&hidden_states, &input_norm, self.config.rms_norm_eps)?;

                    // Get mutable cache reference
                    let cache_opt = self.layer_caches.get_mut(layer_idx);

                    let lin_attn_out = match cache_opt {
                        Some(LayerCache::Linear(linear_cache)) => {
                            if seq_len == 1 {
                                // Incremental mode
                                linear_attention_incremental(
                                    &normed,
                                    &in_proj_qkv,
                                    &in_proj_z,
                                    &in_proj_a,
                                    &in_proj_b,
                                    &a_log,
                                    &conv1d_weight,
                                    &dt_bias,
                                    &norm_weight,
                                    &out_proj,
                                    self.linear_key_head_dim,
                                    self.linear_num_key_heads,
                                    self.linear_num_value_heads,
                                    self.linear_value_head_dim,
                                    self.conv_kernel_dim,
                                    linear_cache,
                                )?
                            } else {
                                // Prefill: compute attention and populate state cache
                                linear_attention_with_cache(
                                    &normed,
                                    &in_proj_qkv,
                                    &in_proj_z,
                                    &in_proj_a,
                                    &in_proj_b,
                                    &a_log,
                                    &conv1d_weight,
                                    &dt_bias,
                                    &norm_weight,
                                    &out_proj,
                                    self.linear_key_head_dim,
                                    self.linear_num_key_heads,
                                    self.linear_num_value_heads,
                                    self.linear_value_head_dim,
                                    self.conv_kernel_dim,
                                    Some(linear_cache),
                                )?
                            }
                        }
                        Some(_) => {
                            return Err(anyhow!("Cache type mismatch at layer {}", layer_idx));
                        }
                        None => {
                            // Batch mode, no cache
                            linear_attention(
                                &normed,
                                &in_proj_qkv,
                                &in_proj_z,
                                &in_proj_a,
                                &in_proj_b,
                                &a_log,
                                &conv1d_weight,
                                &dt_bias,
                                &norm_weight,
                                &out_proj,
                                self.linear_key_head_dim,
                                self.linear_num_key_heads,
                                self.linear_num_value_heads,
                                self.linear_value_head_dim,
                                self.conv_kernel_dim,
                            )?
                        }
                    };
                    hidden_states = hidden_states.add(&lin_attn_out)?;
                }
                _ => {}
            }

            // MLP
            let post_norm = self.tensors.load(
                &format!("{}.post_attention_layernorm.weight", prefix),
                &self.gpu,
            )?;
            let gate_proj = self
                .tensors
                .load(&format!("{}.mlp.gate_proj.weight", prefix), &self.gpu)?;
            let up_proj = self
                .tensors
                .load(&format!("{}.mlp.up_proj.weight", prefix), &self.gpu)?;
            let down_proj = self
                .tensors
                .load(&format!("{}.mlp.down_proj.weight", prefix), &self.gpu)?;

            let normed = rms_norm(&hidden_states, &post_norm, self.config.rms_norm_eps)?;
            let mlp_out = mlp(&normed, &gate_proj, &up_proj, &down_proj)?;
            hidden_states = hidden_states.add(&mlp_out)?;
        }

        // Final norm + logits
        let final_norm_gpu = self.final_norm.to_device(&self.gpu)?;
        let hidden_states = rms_norm(&hidden_states, &final_norm_gpu, self.config.rms_norm_eps)?;

        // For incremental mode, we already have only the last token
        // For batch mode, extract the last token
        let last_token = if seq_len == 1 {
            hidden_states
        } else {
            hidden_states.narrow(1, seq_len - 1, 1)?
        };

        let lm_head_gpu = self.lm_head.to_device(&self.gpu)?;
        let logits = last_token.broadcast_matmul(&lm_head_gpu.t()?)?;

        Ok(logits.squeeze(1)?)
    }

    fn generate(
        &mut self,
        input_ids: &[u32],
        max_new_tokens: usize,
        temperature: f64,
    ) -> Result<Vec<u32>> {
        let mut generated = input_ids.to_vec();
        let prompt_len = input_ids.len();

        println!("🚀 Starting autoregressive generation...");
        print!("📝 Generating: ");

        // Phase 1: Process prompt (batch mode, no cache)
        // This pre-fills the KV caches with the prompt
        let prompt_logits = self.forward(input_ids, 0)?;
        let prompt_logits_cpu = prompt_logits.to_device(&self.cpu)?;
        let prompt_logits_flat = prompt_logits_cpu.flatten_all()?.to_vec1::<f32>()?;
        let mut prompt_next_token = sample_token(&prompt_logits_flat, temperature);
        generated.push(prompt_next_token);

        // Decode and print first generated token
        let token_text = self
            .tokenizer
            .decode(&[prompt_next_token], false)
            .map_err(|e| anyhow!("Decode error: {}", e))?;
        print!("{}", token_text);
        std::io::Write::flush(&mut std::io::stdout())?;

        // Phase 2: Autoregressive generation (incremental mode, O(1) per token)
        for i in 0..max_new_tokens {
            let pos = prompt_len + 1 + i;
            let logits = self.forward(&[prompt_next_token], pos)?;

            let logits_cpu = logits.to_device(&self.cpu)?;
            let logits_flat = logits_cpu.flatten_all()?.to_vec1::<f32>()?;
            let next_token_id = sample_token(&logits_flat, temperature);
            generated.push(next_token_id);

            // Decode and print
            let token_text = self
                .tokenizer
                .decode(&[next_token_id], false)
                .map_err(|e| anyhow!("Decode error: {}", e))?;
            print!("{}", token_text);
            std::io::Write::flush(&mut std::io::stdout())?;

            // Check for EOS token (Qwen EOS tokens)
            if next_token_id == 151643 || next_token_id == 151645 {
                break;
            }

            prompt_next_token = next_token_id;

            if (i + 1) % 50 == 0 {
                println!("\n   ({} tokens generated)", i + 1);
            }
        }

        println!(
            "\n✅ Generation complete. Total tokens: {}",
            generated.len() - input_ids.len()
        );
        Ok(generated)
    }
}

/// Sample a token from logits with temperature scaling.
fn sample_token(logits: &[f32], temperature: f64) -> u32 {
    // Apply temperature
    let logits_temp: Vec<f32> = logits
        .iter()
        .map(|&x| (x as f64 / temperature) as f32)
        .collect();

    // Softmax
    let max_logit = logits_temp.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exp_logits: Vec<f32> = logits_temp.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum_exp: f32 = exp_logits.iter().sum();
    let probs: Vec<f32> = exp_logits.iter().map(|&x| x / sum_exp).collect();

    // Sample from distribution
    let rand_val: f32 = rand::random();
    let mut cumsum = 0.0;
    for (idx, &p) in probs.iter().enumerate() {
        cumsum += p;
        if rand_val < cumsum {
            return idx as u32;
        }
    }
    (probs.len() - 1) as u32
}

// ═══════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════

fn main() -> Result<()> {
    println!("═══ RACK: Hyper-Optimized Qwen3.5 Inference Engine ═══\n");

    let gpu = Device::new_cuda(0)?;
    let cpu = Device::Cpu;

    let model_dir = Path::new("models/Qwen3.5-9B");
    let tokenizer =
        Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| anyhow!(e))?;

    let config_file = File::open(model_dir.join("config.json"))?;
    let root_config: QwenRootConfig = serde_json::from_reader(config_file)?;
    let config = root_config.text_config;

    // Extract RoPE parameters
    let rope_params = config.rope_parameters.as_ref();
    let rope_theta = rope_params
        .map(|p| p.rope_theta)
        .or(config.rope_theta)
        .unwrap_or(1_000_000.0);
    let partial_rotary = rope_params.map(|p| p.partial_rotary_factor).unwrap_or(1.0);
    let mrope_section = rope_params
        .map(|p| p.mrope_section.clone())
        .unwrap_or_default();

    // Extract linear attention config
    let linear_key_head_dim = config.linear_key_head_dim.unwrap_or(128);
    let linear_num_key_heads = config.linear_num_key_heads.unwrap_or(16);
    let linear_num_value_heads = config.linear_num_value_heads.unwrap_or(32);
    let linear_value_head_dim = config.linear_value_head_dim.unwrap_or(128);
    let conv_kernel_dim = config.linear_conv_kernel_dim.unwrap_or(4);

    // Get layer types
    let layer_types = config.layer_types.clone().unwrap_or_else(|| {
        (0..config.num_hidden_layers)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
                .to_string()
            })
            .collect()
    });

    println!("📦 Building tensor index...");
    let tensors = TensorIndex::new(model_dir)?;
    println!("   Indexed {} tensors", tensors.map.len());

    println!("📋 Model Configuration:");
    println!("   Hidden size: {}", config.hidden_size);
    println!(
        "   Layers: {} ({} linear, {} full attention)",
        config.num_hidden_layers,
        layer_types.iter().filter(|t| t.contains("linear")).count(),
        layer_types.iter().filter(|t| t.contains("full")).count()
    );
    println!(
        "   RoPE theta: {}, partial_rotary: {}",
        rope_theta, partial_rotary
    );
    println!(
        "   Linear attn: {} key heads x {} dim, {} value heads x {} dim",
        linear_num_key_heads, linear_key_head_dim, linear_num_value_heads, linear_value_head_dim
    );
    println!("   Conv kernel: {}\n", conv_kernel_dim);

    // Load embeddings and final layers to CPU (will transfer to GPU as needed)
    println!("⚡ Loading embeddings...");
    let embed_tokens = load_first_match(
        &tensors,
        &[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ],
        &cpu,
    )?;
    let final_norm = load_first_match(
        &tensors,
        &[
            "model.language_model.norm.weight",
            "model.language_model.layers.{}.norm.weight",
        ],
        &cpu,
    )?;
    let lm_head = load_first_match(&tensors, &["lm_head.weight"], &cpu)?;

    // Create per-layer caches for incremental inference
    let max_seq_len = 4096;
    let num_kv_heads = config.num_key_value_heads;
    let kv_out_dim = config.hidden_size / config.num_attention_heads; // head_dim
    let mut layer_caches: Vec<LayerCache> = Vec::with_capacity(config.num_hidden_layers);

    for (layer_idx, layer_type) in layer_types.iter().enumerate() {
        let cache = match layer_type.as_str() {
            "full_attention" => {
                LayerCache::FullAttn(KVCache::new(max_seq_len, num_kv_heads, kv_out_dim, &gpu)?)
            }
            "linear_attention" => LayerCache::Linear(LinearCache::new(
                linear_num_value_heads,
                linear_key_head_dim,
                linear_value_head_dim,
                conv_kernel_dim,
                key_dim * 2 + value_dim, // conv_channels = q + k + v
                &gpu,
            )?),
            _ => continue,
        };
        layer_caches.push(cache);
    }

    println!(
        "🧠 Initialized {} layer caches (max_seq={})\n",
        layer_caches.len(),
        max_seq_len
    );

    // Create model
    let mut model = Model {
        config: config,
        tensors,
        embed_tokens,
        final_norm,
        lm_head,
        tokenizer: tokenizer.clone(),
        gpu,
        cpu,
        rope_theta,
        partial_rotary,
        mrope_section,
        layer_types: layer_types.clone(),
        linear_key_head_dim,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_value_head_dim,
        conv_kernel_dim,
        layer_caches,
        max_seq_len,
    };

    // Prepare input
    let prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello! Tell me a story.<|im_end|>\n<|im_start|>assistant\n";
    println!("👤 Prompt: \"Hello! Tell me a story.\"\n");

    let encoding = tokenizer.encode(prompt, true).map_err(|e| anyhow!(e))?;
    let input_ids = encoding.get_ids();

    println!("🔤 Input tokens: {}", input_ids.len());
    println!("🚀 Starting autoregressive generation...\n");

    // Generate with temperature 0.7 for some creativity
    let generated_tokens = model.generate(input_ids, 100, 0.7)?;

    let full_output = tokenizer
        .decode(&generated_tokens, true)
        .map_err(|e| anyhow!("Final decode failed: {}", e))?;

    println!("\n\n📄 Full generated text:");
    println!("{}", full_output);
    println!(
        "\n✅ Inference complete. Generated {} new tokens.",
        generated_tokens.len() - input_ids.len()
    );

    Ok(())
}
