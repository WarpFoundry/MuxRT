use tvm_ffi::{Result, Tensor, tvm_ffi_dll_export_typed_func};
// Rust 插件算子: y[i] = x[i] + k
fn add_const(x: Tensor, y: Tensor, k: f64) -> Result<()> {
    let xs = x.data_as_slice::<f32>()?;
    let ys = unsafe { std::slice::from_raw_parts_mut(y.data_ptr() as *mut f32, xs.len()) };
    for (o, i) in ys.iter_mut().zip(xs) { *o = *i + k as f32; }
    Ok(())
}
tvm_ffi_dll_export_typed_func!(add_const, add_const);
