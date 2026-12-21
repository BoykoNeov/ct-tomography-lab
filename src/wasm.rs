//! Hand-written WASM exports: zero imports, no wasm-bindgen.
//! The browser calls `ct_sim(...)`, then reads `ct_len()` f64 values
//! from the returned pointer (layout: see `flatten` in lib.rs).

use crate::{flatten, simulate, Input};

// Worst case: header 64 + 2*192^2 images + 360*320 sinogram + rest
// + v0.2 extras (3 images up to 192^2) = ~320k f64. Buffer 524288.
static mut BUFFER: [f64; 524288] = [0.0; 524288];
static mut LEN: usize = 0;

/// # Safety
/// Single-threaded WASM; the returned pointer is valid until the next call.
#[no_mangle]
pub extern "C" fn ct_sim(
    phantom: f64,
    geometry: f64,
    method: f64,
    views: f64,
    rays: f64,
    grid: f64,
    filter: f64,
    cutoff: f64,
    iterations: f64,
    prior: f64,
    log10_i0: f64,
    kvp: f64,
    mono: f64,
    motion_mm: f64,
    motion_type: f64,
    range_deg: f64,
    mar: f64,
    bhc: f64,
    seed: f64,
    views_used: f64,
    // v0.2 expansions, appended (order fixed; see ui.html)
    mode: f64,
    kvp_low: f64,
    kvp_high: f64,
    vmi_kev: f64,
    de_view: f64,
    cone_deg: f64,
    slice_z: f64,
    scatter_frac: f64,
    scatter_corr: f64,
    bowtie: f64,
    pitch: f64,
    helical_interp: f64,
    slice_mm: f64,
    perf_view: f64,
    perf_time: f64,
    mono_kev: f64,
    // v0.3 expansions, appended (order fixed; see ui.html)
    pcd_bins: f64,
    charge_sharing: f64,
    pileup: f64,
    heart_rate: f64,
    gate_phase: f64,
    gate_width: f64,
    tcm_strength: f64,
    organ_sparing: f64,
    mocomp: f64,
    // campaign game, appended: -1 free scan, 0..7 case id
    campaign_case: f64,
    // phase-contrast / dark-field (mode 9), appended
    emphysema: f64,
    grating_visibility: f64,
    // 4D cone-beam / respiratory gating (mode 10), appended
    resp_amp_mm: f64,
    resp_bins: f64,
    resp_phase: f64,
    // longitudinal TCM stack (mode 7), appended
    tcm_longitudinal: f64,
    tcm_slice: f64,
) -> *const f64 {
    let input = Input {
        phantom: phantom as usize,
        geometry: geometry as usize,
        method: method as usize,
        views: views as usize,
        rays: rays as usize,
        grid: grid as usize,
        filter: filter as usize,
        cutoff,
        iterations: iterations as usize,
        prior,
        log10_i0,
        kvp,
        mono: mono > 0.5,
        motion_mm,
        motion_type: motion_type as usize,
        range_deg,
        mar: mar > 0.5,
        bhc: bhc > 0.5,
        seed: seed as u64,
        views_used: views_used as usize,
        mode: mode as usize,
        kvp_low,
        kvp_high,
        vmi_kev,
        de_view: de_view as usize,
        cone_deg,
        slice_z,
        scatter_frac,
        scatter_corr: scatter_corr > 0.5,
        bowtie,
        pitch,
        helical_interp: helical_interp as usize,
        slice_mm,
        perf_view: perf_view as usize,
        perf_time,
        mono_kev,
        pcd_bins: pcd_bins as usize,
        charge_sharing,
        pileup,
        heart_rate,
        gate_phase,
        gate_width,
        tcm_strength,
        organ_sparing,
        mocomp: mocomp > 0.5,
        campaign_case: campaign_case as i32,
        emphysema,
        grating_visibility,
        resp_amp_mm,
        resp_bins: resp_bins as usize,
        resp_phase,
        tcm_longitudinal,
        tcm_slice: tcm_slice as usize,
    };
    let out = simulate(&input);
    unsafe {
        *std::ptr::addr_of_mut!(LAST_RECON) =
            Some((out.recon_img.clone(), out.input.grid, out.input.seed));
    }
    let flat = flatten(&out);
    unsafe {
        let buf = std::ptr::addr_of_mut!(BUFFER);
        let n = flat.len().min((*buf).len());
        std::ptr::copy_nonoverlapping(flat.as_ptr(), (*buf).as_mut_ptr(), n);
        *std::ptr::addr_of_mut!(LEN) = n;
        (*buf).as_ptr()
    }
}

#[no_mangle]
pub extern "C" fn ct_len() -> usize {
    unsafe { *std::ptr::addr_of!(LEN) }
}

// ------------------------------------------------------------ DICOM
// Byte buffer shared with JS: export writes DICOM bytes here,
// import reads bytes JS wrote here. 1 MiB covers 192x192x2 + tags
// and typical single-slice imports.
static mut BYTES: [u8; 1048576] = [0; 1048576];
static mut BYTES_LEN: usize = 0;
static mut LAST_RECON: Option<(Vec<f64>, usize, u64)> = None;

#[no_mangle]
pub extern "C" fn ct_bytes_ptr() -> *mut u8 {
    std::ptr::addr_of_mut!(BYTES) as *mut u8
}

/// Export the most recent ct_sim reconstruction as DICOM.
/// Returns byte length (read from ct_bytes_ptr), 0 if no sim yet.
#[no_mangle]
pub extern "C" fn ct_dicom_export(window_center: f64, window_width: f64) -> usize {
    unsafe {
        let last = &*std::ptr::addr_of!(LAST_RECON);
        match last {
            Some((hu, n, seed)) => {
                let bytes = crate::dicom::write_dicom(
                    hu, *n, *seed, window_center, window_width,
                    "CT Tomography Lab reconstruction");
                let buf = std::ptr::addr_of_mut!(BYTES);
                let m = bytes.len().min((*buf).len());
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(), (*buf).as_mut_ptr(), m);
                *std::ptr::addr_of_mut!(BYTES_LEN) = m;
                m
            }
            None => 0,
        }
    }
}

/// Import DICOM bytes JS wrote into ct_bytes_ptr (length `len`).
/// Returns flat layout: header (mode 8, grid=cols, aux[0]=rows,
/// aux[1]=window centre, aux[2]=window width, aux[3]=spacing mm)
/// followed by HU pixels rows*cols. On parse error header mode=-1.
#[no_mangle]
pub extern "C" fn ct_dicom_import(len: usize) -> *const f64 {
    let bytes = unsafe {
        let buf = std::ptr::addr_of!(BYTES) as *const u8;
        std::slice::from_raw_parts(buf, len.min(1048576)).to_vec()
    };
    let mut flat = vec![0.0; 64];
    match crate::dicom::read_dicom(&bytes) {
        Ok(img) => {
            flat[5] = img.cols as f64;
            flat[36] = 8.0;
            flat[43] = img.rows as f64;
            flat[44] = img.window_center;
            flat[45] = img.window_width;
            flat[46] = img.pixel_spacing_mm;
            flat.extend_from_slice(&img.hu);
        }
        Err(_) => {
            flat[36] = -1.0;
        }
    }
    unsafe {
        let buf = std::ptr::addr_of_mut!(BUFFER);
        let n = flat.len().min((*buf).len());
        std::ptr::copy_nonoverlapping(flat.as_ptr(), (*buf).as_mut_ptr(), n);
        *std::ptr::addr_of_mut!(LEN) = n;
        (*buf).as_ptr()
    }
}
