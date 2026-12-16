//! Exclusive Rust owner of operation work pricing, dot-product mode selection, and tiled
//! warp-shuffle reduction pricing (retiring Python pricing math in `op_work.py`).
//!
//! Pure safe sequential Rust (`#![forbid(unsafe_code)]`, Aeneas-extractable) sharing the single
//! `Work` / `TargetSpec` vocabulary across `rime-facts`, `rime-algebra`, and `rime-schedule`.

use crate::FactsError;
use crate::catalog::TargetSpec;
use crate::work::{
    KernelFormsKind, Work, conversion_form, ieee_division, kernel_form, mode_work_field,
    multiplied, polynomial_form, software_division_work, tpu_algorithm_precision, tpu_passes,
    xla_form,
};

/// Kind of kernel-form pricing table active for an equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormsTable {
    /// No kernel forms table (`forms=None` — XLA lowering pricing).
    None,
    /// `APPROXIMATE_FORMS` (fast default GPU kernel forms).
    Approximate,
    /// `ACCURATE_FORMS` (opt-in accurate GPU kernel forms).
    Accurate,
    /// Caller-supplied custom forms mapping (explicit override passed per op if present).
    Custom,
}

impl FormsTable {
    pub fn from_name(name: Option<&str>) -> Self {
        match name {
            None | Some("none") => Self::None,
            Some("approximate") => Self::Approximate,
            Some("accurate") => Self::Accurate,
            Some(_) => Self::Custom,
        }
    }

    pub const fn kernel_kind(self) -> Option<KernelFormsKind> {
        match self {
            Self::None => Some(KernelFormsKind::None),
            Self::Approximate => Some(KernelFormsKind::Approximate),
            Self::Accurate => Some(KernelFormsKind::Accurate),
            Self::Custom => None,
        }
    }
}

/// Optional explicit dot-algorithm arithmetic parameters supplied by JAX's `dot_arithmetic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DotArithmeticSpec {
    pub tf32: bool,
    pub lhs_bits: u8,
    pub rhs_bits: u8,
    pub operations: u32,
}

/// Float format metadata for `reduce_precision` pricing.
pub fn float_format_bits(dtype_name: &str) -> Option<(u32, u32)> {
    // Returns (nexp, nmant) matching jnp.finfo(dtype).
    match dtype_name {
        "float64" => Some((11, 52)),
        "float32" => Some((8, 23)),
        "bfloat16" => Some((8, 7)),
        "float16" => Some((5, 10)),
        "float8_e5m2" | "float8_e5m2fnuz" => Some((5, 2)),
        "float8_e4m3fn" | "float8_e4m3fnuz" | "float8_e4m3b11fnuz" => Some((4, 3)),
        "float8_e3m4" => Some((3, 4)),
        "float8_e8m0fnu" => Some((8, 0)),
        "float4_e2m1fn" => Some((2, 1)),
        _ => None,
    }
}

/// Complete physical storage byte width per element matching JAX/NumPy `.itemsize` and
/// `rime_algebra::proofs::DtypeInfo::from_name` (single source of truth across pricing & proofs).
pub fn dtype_itemsize(dtype_name: &str) -> Option<u32> {
    match dtype_name {
        "float0" | "void" | "token" => Some(0),
        "bool"
        | "bool_"
        | "int2"
        | "uint2"
        | "int4"
        | "uint4"
        | "int8"
        | "uint8"
        | "float8_e4m3fn"
        | "float8_e5m2"
        | "float8_e4m3fnuz"
        | "float8_e5m2fnuz"
        | "float8_e8m0fnu"
        | "float8_e4m3b11fnuz"
        | "float8_e3m4"
        | "float4_e2m1fn" => Some(1),
        "int16" | "uint16" | "float16" | "bfloat16" => Some(2),
        "int32" | "uint32" | "float32" => Some(4),
        "int64" | "uint64" | "float64" | "complex64" => Some(8),
        "complex128" => Some(16),
        _ => None,
    }
}

pub fn is_integer_or_bool_dtype(dtype_name: &str) -> bool {
    matches!(dtype_name, "bool" | "bool_") || is_integer_dtype(dtype_name)
}

pub fn is_integer_dtype(dtype_name: &str) -> bool {
    matches!(
        dtype_name,
        "int2"
            | "int4"
            | "int8"
            | "int16"
            | "int32"
            | "int64"
            | "uint2"
            | "uint4"
            | "uint8"
            | "uint16"
            | "uint32"
            | "uint64"
    )
}

pub fn is_half_dtype(dtype_name: &str) -> bool {
    matches!(dtype_name, "float16" | "bfloat16")
}

pub fn is_fp8_dtype(dtype_name: &str) -> bool {
    matches!(
        dtype_name,
        "float8_e4m3fn"
            | "float8_e5m2"
            | "float8_e4m3fnuz"
            | "float8_e5m2fnuz"
            | "float8_e4m3b11fnuz"
            | "float8_e3m4"
    )
}

pub fn is_divided_dtype(dtype_name: &str) -> bool {
    matches!(dtype_name, "float32" | "bfloat16" | "float16")
}

pub fn is_operation_prim(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "add"
            | "and"
            | "ceil"
            | "clamp"
            | "div"
            | "eq"
            | "floor"
            | "ge"
            | "gt"
            | "le"
            | "lt"
            | "max"
            | "min"
            | "mul"
            | "ne"
            | "neg"
            | "not"
            | "or"
            | "rem"
            | "select_n"
            | "shift_left"
            | "shift_right_logical"
            | "shift_right_arithmetic"
            | "sign"
            | "sub"
            | "xor"
            | "integer_pow"
            | "square"
            | "round"
            | "one_minus_square"
            | "add_any"
            | "clz"
            | "is_finite"
            | "erf"
            | "expm1"
            | "nextafter"
            | "correctly_rounded_divide"
    )
}

pub fn is_reduction_prim(name: &str) -> bool {
    matches!(
        name,
        "reduce_max"
            | "reduce_min"
            | "reduce_sum"
            | "reduce_prod"
            | "reduce_and"
            | "reduce_or"
            | "reduce_xor"
    )
}

pub fn is_special_prim(name: &str) -> bool {
    matches!(
        name,
        "exp"
            | "exp2"
            | "log"
            | "log2"
            | "log1p"
            | "tanh"
            | "logistic"
            | "sin"
            | "cos"
            | "sqrt"
            | "rsqrt"
            | "pow"
    )
}

pub fn is_free_prim(name: &str) -> bool {
    matches!(
        name,
        "axis_index"
            | "barrier_arrive"
            | "barrier_wait"
            | "bitcast_convert_type"
            | "broadcast_in_dim"
            | "commit_smem"
            | "commit_tmem"
            | "griddepcontrol_launch_dependents"
            | "griddepcontrol_wait"
            | "iota"
            | "layout_cast"
            | "optimization_barrier"
            | "set_max_registers"
            | "slice"
            | "squeeze"
            | "reshape"
            | "transpose"
            | "tcgen05_commit_arrive"
            | "wgmma_wait"
            | "wait_smem_to_gmem"
            | "wait_load_tmem"
            | "wgmma_accumulator_deref"
            | "wgmma_accumulator_store"
            | "load"
            | "store"
            | "swap"
            // `jax._src.pallas.mosaic_gpu.primitives.async_load_tmem_p` has `.name == "async_load"`.
            | "async_load"
            | "async_store_tmem"
            | "get"
            | "program_id"
            | "dma_wait"
            | "wait_gmem_to_smem"
            | "reshard"
            | "gather"
            | "dynamic_slice"
            | "dynamic_update_slice"
            | "concatenate"
            | "pad"
            | "rev"
            // A TPU core's rotation of a value's rows or lanes (Pallas TPU's `roll`), its XLU's, as a
            // `transpose` is.
            | "roll"
            | "split"
            | "copy"
            | "stack"
            | "tile"
            | "unstack"
            | "commit_group"
            | "stop_gradient"
            | "pvary"
            | "reduced_vary_cast"
            | "get_global"
            | "async_prefetch"
    )
}

/// Exclusive Rust product-mode rule returning `(work_field, passes)` for `dot_general`.
pub fn product_mode_rules(
    target: &TargetSpec,
    dot_arith: Option<DotArithmeticSpec>,
    tpu_preset_name: Option<&str>,
    lhs_dtype: &str,
    rhs_dtype: &str,
    precision_names: &[&str],
    asks_default: bool,
) -> Result<(&'static str, i64), FactsError> {
    let is_tpu = target.is_tpu();
    if let Some(arith) = dot_arith {
        if is_tpu {
            if let Some(preset) = tpu_preset_name
                && let Some(prec) = tpu_algorithm_precision(preset)
                && let Some(passes) = tpu_passes(prec)
            {
                return Ok((mode_work_field("16bit"), passes));
            }
            return Ok((mode_work_field("unrun"), 1));
        }
        let mode = if arith.tf32 {
            "tf32"
        } else if arith.lhs_bits == 16 && arith.rhs_bits == 16 {
            "16bit"
        } else if arith.lhs_bits == 8 && arith.rhs_bits == 8 {
            "8bit"
        } else {
            "fp32"
        };
        return Ok((mode_work_field(mode), arith.operations as i64));
    }

    if is_half_dtype(lhs_dtype) && is_half_dtype(rhs_dtype) {
        return Ok((mode_work_field("16bit"), 1));
    }
    if is_fp8_dtype(lhs_dtype) && is_fp8_dtype(rhs_dtype) {
        return Ok((mode_work_field("8bit"), 1));
    }
    let both_f32 = lhs_dtype == "float32" && rhs_dtype == "float32";
    if both_f32 && is_tpu {
        let mut max_passes = 1i64;
        if precision_names.is_empty() {
            max_passes = tpu_passes("DEFAULT").unwrap_or(1);
        } else {
            let mut i = 0usize;
            while i < precision_names.len() {
                let p = tpu_passes(precision_names[i]).ok_or_else(|| {
                    FactsError::UnknownWorkField(format!(
                        "unknown TPU precision {}",
                        precision_names[i]
                    ))
                })?;
                if p > max_passes {
                    max_passes = p;
                }
                i += 1;
            }
        }
        return Ok((mode_work_field("16bit"), max_passes));
    }
    let tf32 = precision_names.len() == 1 && precision_names[0] == "HIGH";
    if both_f32 && (tf32 || asks_default) {
        return Ok((mode_work_field("tf32"), 1));
    }
    Ok((mode_work_field("fp32"), 1))
}

/// Elementwise operation work for a single primitive given output element count and last-input dtype.
pub fn operated_work(prim_name: &str, last_input_dtype: &str, out_elements: f64) -> Work {
    let count = if prim_name == "clamp" {
        2.0 * out_elements
    } else {
        out_elements
    };
    if !is_integer_or_bool_dtype(last_input_dtype) {
        Work {
            operations: count,
            ..Work::default()
        }
    } else if prim_name == "mul" {
        Work {
            integer_multiply_adds: count,
            ..Work::default()
        }
    } else {
        Work {
            integer_operations: count,
            ..Work::default()
        }
    }
}

/// Exact integer-op work per element for `lax.reduce_precision` matching `reduced_precision`.
pub fn reduce_precision_per_element(
    src_dtype: &str,
    exponent_bits: u32,
    mantissa_bits: u32,
) -> Result<Work, FactsError> {
    let (nexp, nmant) = float_format_bits(src_dtype)
        .ok_or_else(|| FactsError::UnknownWorkField(format!("non-float reduce_precision dtype {src_dtype}")))?;
    let dropped = nmant.saturating_sub(mantissa_bits);
    if dropped == 0 && exponent_bits >= nexp {
        return Ok(Work::default());
    }
    let mut int_ops = 3u32; // NaN mask + gt + final select
    if dropped > 0 {
        int_ops += 5; // shift_right_logical + and + add + add + and
    }
    if exponent_bits < nexp {
        int_ops += 7; // 2x and + gt + or + select + le + select
    }
    Ok(Work {
        integer_operations: int_ops as f64,
        ..Work::default()
    })
}

fn form_lookup(
    prim_name: &str,
    forms_table: FormsTable,
    custom_override: Option<&Work>,
) -> Option<Work> {
    match forms_table {
        FormsTable::None => None,
        FormsTable::Approximate => kernel_form(KernelFormsKind::Approximate, prim_name),
        FormsTable::Accurate => kernel_form(KernelFormsKind::Accurate, prim_name),
        FormsTable::Custom => custom_override.cloned(),
    }
}

/// Complete equation-level pricing inputs passed across the thin Python boundary.
pub struct OpWorkRequest<'a> {
    pub prim_name: &'a str,
    pub in_dtypes: &'a [&'a str],
    pub in_elements: &'a [f64],
    pub out_dtypes: &'a [&'a str],
    pub out_elements: &'a [f64],
    pub forms_table: FormsTable,
    pub custom_form_override: Option<&'a Work>,
    pub fp32_override: Option<bool>,
    pub reduce_precision_bits: Option<(u32, u32)>,
    pub int_pow_exponent: Option<i64>,
    pub convert_new_dtype: Option<&'a str>,
    pub dot_contracted_elements: Option<f64>,
    pub dot_arith: Option<DotArithmeticSpec>,
    pub dot_tpu_preset: Option<&'a str>,
    pub dot_precision_names: &'a [&'a str],
    pub dot_asks_default: bool,
}

fn all_outputs_fp32(out_dtypes: &[&str], fp32_override: Option<bool>) -> bool {
    match fp32_override {
        Some(v) => v,
        None => {
            let mut i = 0usize;
            while i < out_dtypes.len() {
                if out_dtypes[i] != "float32" {
                    return false;
                }
                i += 1;
            }
            true
        }
    }
}

fn sum_f64(xs: &[f64]) -> f64 {
    let mut total = 0.0;
    let mut i = 0usize;
    while i < xs.len() {
        total += xs[i];
        i += 1;
    }
    total
}

/// Exclusive Rust equation work pricing rule (replaces `op_work.py:operation_work`).
pub fn operation_work_rules(
    req: &OpWorkRequest<'_>,
    target: &TargetSpec,
) -> Result<Work, FactsError> {
    let is_cuda_mp = target.architecture().multiprocessor.is_some();
    let is_fp32 = all_outputs_fp32(req.out_dtypes, req.fp32_override);
    let is_fp32_cuda = is_cuda_mp && is_fp32;
    let total_out = sum_f64(req.out_elements);

    if req.prim_name == "reduce_precision" {
        let (exp_bits, mant_bits) = req.reduce_precision_bits.ok_or_else(|| {
            FactsError::UnknownWorkField("reduce_precision missing exponent/mantissa bits".into())
        })?;
        let src_dt = req.in_dtypes.first().copied().unwrap_or("float32");
        let per_elem = reduce_precision_per_element(src_dt, exp_bits, mant_bits)?;
        let out0 = req.out_elements.first().copied().unwrap_or(0.0);
        return Ok(per_elem.repeated(out0));
    }

    if req.prim_name == "correctly_rounded_divide" {
        if let Some(native) = form_lookup("correctly_rounded_divide", req.forms_table, req.custom_form_override) {
            return Ok(native.repeated(total_out));
        }
        let kind = req.forms_table.kernel_kind().ok_or_else(|| {
            FactsError::UnknownWorkField(format!(
                "no stated software division for custom forms on {}",
                target.generation
            ))
        })?;
        let mut i = 0usize;
        while i < req.in_dtypes.len() {
            if !is_divided_dtype(req.in_dtypes[i]) {
                return Err(FactsError::UnknownWorkField(format!(
                    "no stated software division on {} over dtype {}",
                    target.generation, req.in_dtypes[i]
                )));
            }
            i += 1;
        }
        let stated = software_division_work(is_cuda_mp, kind);
        let mut acc = stated.repeated(total_out);
        let mut idx = 0usize;
        while idx < req.in_dtypes.len() {
            let dt = req.in_dtypes[idx];
            if dt != "float32" {
                let elems = req.in_elements.get(idx).copied().unwrap_or(0.0);
                let conv = convert_work(dt, "float32", elems, req.forms_table);
                acc = acc.add_parallel(&conv);
            }
            idx += 1;
        }
        return Ok(acc);
    }

    if req.prim_name == "div" && is_fp32_cuda {
        let div_form = match req.forms_table {
            FormsTable::None => Some(ieee_division()),
            _ => form_lookup("div", req.forms_table, req.custom_form_override),
        };
        if let Some(form) = div_form {
            return Ok(form.repeated(total_out));
        }
    }

    if req.prim_name == "integer_pow" {
        let y = req.int_pow_exponent.unwrap_or(1);
        let power = y.unsigned_abs();
        let last_dt = req.in_dtypes.last().copied().unwrap_or("float32");
        let squared = operated_work("mul", last_dt, total_out);
        let bit_len = 64 - power.leading_zeros();
        let popcount = power.count_ones();
        let mults = (bit_len + popcount).saturating_sub(2);
        let squarings = squared.repeated(mults as f64);
        if y >= 0 {
            return Ok(squarings);
        }
        // Negative integer power adds one `div` work.
        let div_work = if is_fp32_cuda {
            let div_form = match req.forms_table {
                FormsTable::None => Some(ieee_division()),
                _ => form_lookup("div", req.forms_table, req.custom_form_override),
            };
            match div_form {
                Some(form) => form.repeated(total_out),
                None => operated_work("div", last_dt, total_out),
            }
        } else {
            operated_work("div", last_dt, total_out)
        };
        return Ok(squarings.add_parallel(&div_work));
    }

    if matches!(req.prim_name, "erf" | "atan2")
        && is_fp32
        && polynomial_form(req.prim_name).is_some()
        && let Some(form) = form_lookup(req.prim_name, req.forms_table, req.custom_form_override)
    {
        return Ok(form.repeated(total_out));
    }

    if is_operation_prim(req.prim_name) {
        let last_dt = req.in_dtypes.last().copied().unwrap_or("float32");
        return Ok(operated_work(req.prim_name, last_dt, total_out));
    }

    if is_reduction_prim(req.prim_name) {
        let in0 = req.in_elements.first().copied().unwrap_or(0.0);
        return Ok(Work {
            operations: in0,
            ..Work::default()
        });
    }

    if is_special_prim(req.prim_name) {
        if req.forms_table == FormsTable::None {
            let measured = if is_fp32_cuda {
                xla_form(req.prim_name)
            } else {
                None
            };
            return Ok(match measured {
                Some(form) => form.repeated(total_out),
                None => Work {
                    exponentials: total_out,
                    ..Work::default()
                },
            });
        }
        return Ok(match form_lookup(req.prim_name, req.forms_table, req.custom_form_override) {
            Some(form) => form.repeated(total_out),
            None => Work {
                unpriced_operations: total_out,
                ..Work::default()
            },
        });
    }

    if req.prim_name == "convert_element_type" {
        let src_dt = req.in_dtypes.first().copied().unwrap_or("float32");
        let dst_dt = req
            .convert_new_dtype
            .or_else(|| req.out_dtypes.first().copied())
            .unwrap_or(src_dt);
        return Ok(convert_work(src_dt, dst_dt, total_out, req.forms_table));
    }

    if req.prim_name == "dot_general" {
        let lhs_dt = req.in_dtypes.first().copied().unwrap_or("float32");
        let rhs_dt = req.in_dtypes.get(1).copied().unwrap_or(lhs_dt);
        let (field, passes) = product_mode_rules(
            target,
            req.dot_arith,
            req.dot_tpu_preset,
            lhs_dt,
            rhs_dt,
            req.dot_precision_names,
            req.dot_asks_default,
        )?;
        let out0 = req.out_elements.first().copied().unwrap_or(0.0);
        let contracted = req.dot_contracted_elements.unwrap_or(1.0);
        let flops = 2.0 * out0 * contracted * (passes as f64);
        return multiplied(field, flops);
    }

    if is_free_prim(req.prim_name) {
        return Ok(Work::default());
    }

    Ok(Work {
        unpriced_operations: total_out,
        ..Work::default()
    })
}

fn convert_work(src_dt: &str, dst_dt: &str, elements: f64, forms_table: FormsTable) -> Work {
    if src_dt == dst_dt {
        return Work::default();
    }
    if matches!(forms_table, FormsTable::Approximate | FormsTable::Accurate)
        && let Some(form) = conversion_form(src_dt, dst_dt)
    {
        return form.repeated(elements);
    }
    Work {
        conversions: elements,
        ..Work::default()
    }
}

/// Whether `prim_name` uses hardware `redux.sync` across all 32 warp lanes on `capability`.
pub fn supports_warp_redux(
    prim_name: &str,
    dtype_name: &str,
    capability: Option<(u8, u8)>,
) -> bool {
    let itemsize = match dtype_itemsize(dtype_name) {
        Some(sz) => sz,
        None => 0,
    };
    if itemsize == 4 && is_integer_dtype(dtype_name) {
        return matches!(prim_name, "reduce_sum" | "reduce_max" | "reduce_min");
    }
    let blackwell = match capability {
        Some((major, _)) => major == 10,
        None => false,
    };
    blackwell
        && matches!(dtype_name, "float32")
        && matches!(prim_name, "reduce_max" | "reduce_min")
}

/// Exclusive Rust warp-shuffle reduction pricing (`op_work.py:laid_reduction`).
#[allow(clippy::too_many_arguments)]
pub fn laid_reduction_work(
    prim_name: &str,
    dtype_name: &str,
    capability: Option<(u8, u8)>,
    warp_spread_in: u64,
    warp_spread_out: u64,
    lane_spread_in: u64,
    lane_spread_out: u64,
    every_lane: bool,
    given_elements: u64,
    kept_elements: u64,
    kept_registers: u64,
    reduced_vector_length: u64,
    threads: u64,
) -> Option<Work> {
    if warp_spread_out > warp_spread_in {
        return None;
    }
    if every_lane && supports_warp_redux(prim_name, dtype_name, capability) {
        return None;
    }
    if lane_spread_in == 0 || lane_spread_out < lane_spread_in {
        return None;
    }
    let ratio = lane_spread_out / lane_spread_in;
    let rounds = if ratio <= 1 { 0 } else { ratio.ilog2() as u64 };
    let itemsize = dtype_itemsize(dtype_name)? as u64;
    let bytes_per_vec = reduced_vector_length * itemsize;
    let words_per_reg = bytes_per_vec.div_ceil(4);
    let words = kept_registers * words_per_reg;
    let ops = (given_elements.saturating_sub(kept_elements) + rounds * kept_elements) * threads;
    let shuffles = rounds * words * threads;
    Some(Work {
        operations: ops as f64,
        shuffles: shuffles as f64,
        ..Work::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::target_by_generation;

    #[test]
    fn reduce_precision_op_counts_match_jax_lowering() {
        assert_eq!(reduce_precision_per_element("float32", 8, 23).unwrap(), Work::default());
        assert_eq!(
            reduce_precision_per_element("float32", 8, 7).unwrap().integer_operations,
            8.0
        );
        assert_eq!(
            reduce_precision_per_element("float32", 5, 10).unwrap().integer_operations,
            15.0
        );
    }

    #[test]
    fn operation_work_prices_div_dot_pow_and_laid_reduction() {
        let h100 = target_by_generation("sm90").unwrap();
        let div_req = OpWorkRequest {
            prim_name: "div",
            in_dtypes: &["float32", "float32"],
            in_elements: &[1024.0, 1024.0],
            out_dtypes: &["float32"],
            out_elements: &[1024.0],
            forms_table: FormsTable::None,
            custom_form_override: None,
            fp32_override: None,
            reduce_precision_bits: None,
            int_pow_exponent: None,
            convert_new_dtype: None,
            dot_contracted_elements: None,
            dot_arith: None,
            dot_tpu_preset: None,
            dot_precision_names: &[],
            dot_asks_default: false,
        };
        let div_w = operation_work_rules(&div_req, &h100).unwrap();
        assert_eq!(div_w.exponentials, 1024.0);
        assert_eq!(div_w.operations, 6144.0);

        let pow_req = OpWorkRequest {
            prim_name: "integer_pow",
            int_pow_exponent: Some(-3),
            ..div_req
        };
        let pow_w = operation_work_rules(&pow_req, &h100).unwrap();
        // |-3| = 3 -> bit_len=2, popcount=2 -> 2 squarings + 1 IEEE div (6 ops + 1 exp)
        assert_eq!(pow_w.exponentials, 1024.0);
        assert_eq!(pow_w.operations, 8192.0);

        let red = laid_reduction_work(
            "reduce_sum",
            "float32",
            Some((9, 0)),
            1,
            1,
            1,
            32,
            true,
            16,
            4,
            2,
            2,
            128,
        )
        .unwrap();
        // rounds=5, words=2*ceil(8/4)=4, ops=(16-4 + 5*4)*128=4096, shuffles=5*4*128=2560
        assert_eq!(red.operations, 4096.0);
        assert_eq!(red.shuffles, 2560.0);

        // Complete physical-width dtype table covers narrow ints, FP8/FP4 variants, and opaque zero-byte types.
        assert_eq!(dtype_itemsize("float0"), Some(0));
        assert_eq!(dtype_itemsize("int2"), Some(1));
        assert_eq!(dtype_itemsize("uint2"), Some(1));
        assert_eq!(dtype_itemsize("int4"), Some(1));
        assert_eq!(dtype_itemsize("uint4"), Some(1));
        assert_eq!(dtype_itemsize("float8_e8m0fnu"), Some(1));
        assert_eq!(dtype_itemsize("float8_e4m3b11fnuz"), Some(1));
        assert_eq!(dtype_itemsize("float8_e3m4"), Some(1));
        assert_eq!(dtype_itemsize("float4_e2m1fn"), Some(1));
        assert_eq!(dtype_itemsize("bogus_dtype"), None);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_reduce_precision_and_laid_reduction_no_panic() {
        let exp: u32 = kani::any();
        let mant: u32 = kani::any();
        kani::assume(exp <= 16 && mant <= 64);
        let w = reduce_precision_per_element("float32", exp, mant).unwrap();
        assert!(w.integer_operations >= 0.0 && w.integer_operations <= 15.0);

        let lane_in_pow: u32 = kani::any();
        let lane_out_pow: u32 = kani::any();
        kani::assume(lane_in_pow <= 5 && lane_out_pow >= lane_in_pow && lane_out_pow <= 5);
        let lane_in = 1u64 << lane_in_pow;
        let lane_out = 1u64 << lane_out_pow;
        let given: u64 = kani::any();
        let kept: u64 = kani::any();
        kani::assume(given <= 64 && kept <= given);
        let _ = laid_reduction_work(
            "reduce_sum",
            "float32",
            Some((9, 0)),
            1,
            1,
            lane_in,
            lane_out,
            false,
            given,
            kept,
            4,
            2,
            128,
        );
    }
}
