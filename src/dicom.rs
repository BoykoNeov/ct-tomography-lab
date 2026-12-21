//! Minimal DICOM writer/reader: Explicit VR Little Endian,
//! uncompressed, CT Image Storage. This is a subset implementation
//! for exporting reconstructions and reading them back — not a PACS
//! toolkit. It has NOT been tested against Romexis or any clinical
//! viewer; opening an exported file there is the real test.
//!
//! Writer: 128-byte preamble + "DICM", File Meta Information group
//! (0002) with transfer syntax 1.2.840.10008.1.2.1, then the dataset:
//! SOP class/instance, patient/study/series placeholders, modality,
//! geometry (rows/columns/pixel spacing/slice thickness), window
//! centre/width, rescale slope/intercept, and 16-bit signed
//! PixelData holding HU directly (slope 1, intercept 0).
//!
//! Reader: tolerant Explicit-VR-LE parser — skips unknown elements
//! (including sequences with undefined length), extracts the tags
//! above plus PixelData, applies rescale to get HU. Other transfer
//! syntaxes (implicit VR, big endian, compressed) are rejected with
//! a clear error rather than misread.

pub struct DicomImage {
    pub rows: usize,
    pub cols: usize,
    pub hu: Vec<f64>,
    pub patient_name: String,
    pub modality: String,
    pub window_center: f64,
    pub window_width: f64,
    pub pixel_spacing_mm: f64,
    pub slice_thickness_mm: f64,
    pub transfer_syntax: String,
    pub sop_class_uid: String,
}

const TS_EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";
const CT_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.2";
// Private root for generated UIDs (not registered; fine for a lab
// simulator, documented as such).
const UID_ROOT: &str = "1.2.826.0.1.3680043.10.543";

fn uid(seed: u64, kind: u64) -> String {
    // Deterministic pseudo-UID from seed (splitmix64 mixing).
    let mut z = seed ^ kind.wrapping_mul(0x9E3779B97F4A7C15);
    let mut parts = Vec::new();
    for _ in 0..3 {
        z = z.wrapping_add(0x9E3779B97F4A7C15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
        x ^= x >> 31;
        parts.push(format!("{}", x % 1_000_000_000));
    }
    format!("{}.{}", UID_ROOT, parts.join("."))
}

fn pad_even(v: &mut Vec<u8>, pad: u8) {
    if v.len() % 2 == 1 {
        v.push(pad);
    }
}

fn elem(out: &mut Vec<u8>, group: u16, element: u16, vr: &str, value: &[u8]) {
    out.extend_from_slice(&group.to_le_bytes());
    out.extend_from_slice(&element.to_le_bytes());
    out.extend_from_slice(vr.as_bytes());
    // Long-form VRs use 2 reserved bytes + u32 length.
    if matches!(vr, "OB" | "OW" | "OF" | "SQ" | "UC" | "UR" | "UT" | "UN") {
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
    } else {
        out.extend_from_slice(&(value.len() as u16).to_le_bytes());
    }
    out.extend_from_slice(value);
}

fn elem_str(out: &mut Vec<u8>, group: u16, element: u16, vr: &str, s: &str) {
    let mut v = s.as_bytes().to_vec();
    pad_even(&mut v, if vr == "UI" { 0 } else { b' ' });
    elem(out, group, element, vr, &v);
}

fn elem_us(out: &mut Vec<u8>, group: u16, element: u16, val: u16) {
    elem(out, group, element, "US", &val.to_le_bytes());
}

/// Write an HU image (n x n) as a DICOM CT slice.
/// `seed` makes SOP/study/series UIDs deterministic per scan.
pub fn write_dicom(hu: &[f64], n: usize, seed: u64,
                   window_center: f64, window_width: f64,
                   description: &str) -> Vec<u8> {
    let sop_uid = uid(seed, 1);
    let study_uid = uid(seed, 2);
    let series_uid = uid(seed, 3);
    let pixel_spacing = 250.0 / n as f64; // 25 cm FOV

    // ---- File Meta Information (group 0002), built first so its
    // group length can be written.
    let mut meta = Vec::new();
    elem(&mut meta, 0x0002, 0x0001, "OB", &[0, 1]); // version
    elem_str(&mut meta, 0x0002, 0x0002, "UI", CT_IMAGE_STORAGE);
    elem_str(&mut meta, 0x0002, 0x0003, "UI", &sop_uid);
    elem_str(&mut meta, 0x0002, 0x0010, "UI", TS_EXPLICIT_LE);
    elem_str(&mut meta, 0x0002, 0x0012, "UI", UID_ROOT);
    elem_str(&mut meta, 0x0002, 0x0013, "SH", "CT_LAB_0_3");

    let mut out = vec![0u8; 128];
    out.extend_from_slice(b"DICM");
    elem(&mut out, 0x0002, 0x0000, "UL", &(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta);

    // ---- Dataset (Explicit VR Little Endian)
    let d = &mut out;
    elem_str(d, 0x0008, 0x0016, "UI", CT_IMAGE_STORAGE); // SOP Class
    elem_str(d, 0x0008, 0x0018, "UI", &sop_uid);         // SOP Instance
    elem_str(d, 0x0008, 0x0020, "DA", "20261215");       // Study Date
    elem_str(d, 0x0008, 0x0030, "TM", "120000");         // Study Time
    elem_str(d, 0x0008, 0x0060, "CS", "CT");             // Modality
    elem_str(d, 0x0008, 0x1030, "LO", description);      // Study Description
    elem_str(d, 0x0010, 0x0010, "PN", "CT^LAB");         // Patient Name
    elem_str(d, 0x0010, 0x0020, "LO", "CTLAB-001");      // Patient ID
    elem_str(d, 0x0020, 0x000D, "UI", &study_uid);       // Study UID
    elem_str(d, 0x0020, 0x000E, "UI", &series_uid);      // Series UID
    elem_str(d, 0x0020, 0x0011, "IS", "1");              // Series Number
    elem_str(d, 0x0020, 0x0013, "IS", "1");              // Instance Number
    elem_str(d, 0x0020, 0x0032, "DS", "-125\\-125\\0");  // Image Position
    elem_str(d, 0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"); // Orientation
    elem_us(d, 0x0028, 0x0002, 1);                       // Samples/Pixel
    elem_str(d, 0x0028, 0x0004, "CS", "MONOCHROME2");    // Photometric
    elem_us(d, 0x0028, 0x0010, n as u16);                // Rows
    elem_us(d, 0x0028, 0x0011, n as u16);                // Columns
    elem_str(d, 0x0028, 0x0030, "DS",
             &format!("{:.4}\\{:.4}", pixel_spacing, pixel_spacing));
    elem_us(d, 0x0028, 0x0100, 16);                      // Bits Allocated
    elem_us(d, 0x0028, 0x0101, 16);                      // Bits Stored
    elem_us(d, 0x0028, 0x0102, 15);                      // High Bit
    elem_us(d, 0x0028, 0x0103, 1);                       // Pixel Rep (signed)
    elem_str(d, 0x0028, 0x1050, "DS", &format!("{:.0}", window_center));
    elem_str(d, 0x0028, 0x1051, "DS", &format!("{:.0}", window_width));
    elem_str(d, 0x0028, 0x1052, "DS", "0");              // Rescale Intercept
    elem_str(d, 0x0028, 0x1053, "DS", "1");              // Rescale Slope
    elem_str(d, 0x0018, 0x0050, "DS", "5");              // Slice Thickness
    // PixelData: signed 16-bit HU, clamped.
    let mut pixels = Vec::with_capacity(n * n * 2);
    for v in hu.iter().take(n * n) {
        let s = v.round().clamp(-32768.0, 32767.0) as i16;
        pixels.extend_from_slice(&s.to_le_bytes());
    }
    elem(d, 0x7FE0, 0x0010, "OW", &pixels);
    out
}

// ---------------------------------------------------------------- reader
fn read_u16(b: &[u8], pos: usize) -> Option<u16> {
    b.get(pos..pos + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
}
fn read_u32(b: &[u8], pos: usize) -> Option<u32> {
    b.get(pos..pos + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn trim_str(b: &[u8]) -> String {
    String::from_utf8_lossy(b).trim_end_matches([' ', '\0']).trim().to_string()
}

/// Parse one Explicit-VR-LE element at `pos`; returns
/// (group, element, vr, value_start, value_len, next_pos).
/// Undefined-length values (sequences / encapsulated pixel data) are
/// skipped to their delimitation item where possible.
fn parse_element(b: &[u8], pos: usize)
    -> Result<(u16, u16, String, usize, usize, usize), String>
{
    let group = read_u16(b, pos).ok_or("unexpected end of file")?;
    let element = read_u16(b, pos + 2).ok_or("unexpected end of file")?;
    if group == 0xFFFE {
        // Item / delimitation tags: u32 length follows.
        let len = read_u32(b, pos + 4).ok_or("unexpected end of file")? as usize;
        if len == 0xFFFF_FFFF {
            return Err("undefined-length item in dataset".to_string());
        }
        return Ok((group, element, "ITEM".to_string(), pos + 8, len,
                   pos + 8 + len));
    }
    let vr_bytes = b.get(pos + 4..pos + 6).ok_or("unexpected end of file")?;
    let vr = String::from_utf8_lossy(vr_bytes).to_string();
    if !vr.bytes().all(|c| c.is_ascii_uppercase()) {
        return Err(format!(
            "invalid VR {:?} at offset {} — not Explicit VR Little Endian?",
            vr, pos));
    }
    let (vstart, vlen) = if matches!(vr.as_str(),
        "OB" | "OW" | "OF" | "SQ" | "UC" | "UR" | "UT" | "UN")
    {
        let len = read_u32(b, pos + 8).ok_or("unexpected end of file")?;
        (pos + 12, len)
    } else {
        let len = read_u16(b, pos + 6).ok_or("unexpected end of file")? as u32;
        (pos + 8, len)
    };
    if vlen == 0xFFFF_FFFF {
        // Undefined length: scan for sequence delimitation item
        // (FFFE,E0DD) — adequate for skipping sequences we ignore;
        // encapsulated (compressed) pixel data is rejected upstream
        // by transfer syntax, so this path is for sequences only.
        let mut p = vstart;
        loop {
            if p + 8 > b.len() {
                return Err("unterminated undefined-length element".to_string());
            }
            let g = read_u16(b, p).unwrap();
            let e = read_u16(b, p + 2).unwrap();
            if g == 0xFFFE && e == 0xE0DD {
                return Ok((group, element, vr, vstart, p - vstart, p + 8));
            }
            // Skip one item (defined length) or step forward.
            if g == 0xFFFE && e == 0xE000 {
                let ilen = read_u32(b, p + 4).unwrap_or(0) as usize;
                if ilen == 0xFFFF_FFFF {
                    p += 8;
                } else {
                    p += 8 + ilen;
                }
            } else {
                p += 2;
            }
        }
    }
    let vlen = vlen as usize;
    if vstart + vlen > b.len() {
        return Err(format!(
            "element ({:04X},{:04X}) overruns file ({} bytes claimed)",
            group, element, vlen));
    }
    Ok((group, element, vr, vstart, vlen, vstart + vlen))
}

/// Read a DICOM file (Explicit VR Little Endian subset).
pub fn read_dicom(b: &[u8]) -> Result<DicomImage, String> {
    if b.len() < 132 || &b[128..132] != b"DICM" {
        return Err("not a DICOM file (missing 128-byte preamble + DICM magic)"
            .to_string());
    }
    let mut pos = 132usize;
    let mut img = DicomImage {
        rows: 0, cols: 0, hu: Vec::new(),
        patient_name: String::new(), modality: String::new(),
        window_center: 40.0, window_width: 400.0,
        pixel_spacing_mm: 0.0, slice_thickness_mm: 0.0,
        transfer_syntax: String::new(), sop_class_uid: String::new(),
    };
    let mut bits_allocated = 16u16;
    let mut pixel_representation = 0u16;
    let mut rescale_slope = 1.0f64;
    let mut rescale_intercept = 0.0f64;
    let mut pixel_data: Option<(usize, usize)> = None;
    let mut in_meta = true;
    while pos + 8 <= b.len() {
        let (group, element, _vr, vstart, vlen, next) =
            parse_element(b, pos)?;
        let value = &b[vstart..vstart + vlen];
        if group != 0x0002 {
            if in_meta {
                in_meta = false;
                // Transfer syntax gate: only Explicit VR LE is read.
                if img.transfer_syntax != TS_EXPLICIT_LE {
                    return Err(format!(
                        "unsupported transfer syntax {} (this reader handles \
                         Explicit VR Little Endian {} only; implicit VR / \
                         big-endian / compressed DICOM is rejected, not misread)",
                        if img.transfer_syntax.is_empty() {
                            "<missing>".to_string()
                        } else {
                            img.transfer_syntax.clone()
                        },
                        TS_EXPLICIT_LE));
                }
            }
        }
        match (group, element) {
            (0x0002, 0x0010) => img.transfer_syntax = trim_str(value),
            (0x0008, 0x0016) => img.sop_class_uid = trim_str(value),
            (0x0008, 0x0060) => img.modality = trim_str(value),
            (0x0010, 0x0010) => img.patient_name = trim_str(value),
            (0x0028, 0x0010) => img.rows =
                read_u16(value, 0).unwrap_or(0) as usize,
            (0x0028, 0x0011) => img.cols =
                read_u16(value, 0).unwrap_or(0) as usize,
            (0x0028, 0x0030) => {
                let s = trim_str(value);
                img.pixel_spacing_mm = s.split('\\').next()
                    .and_then(|v| v.parse().ok()).unwrap_or(0.0);
            }
            (0x0028, 0x0100) => bits_allocated =
                read_u16(value, 0).unwrap_or(16),
            (0x0028, 0x0103) => pixel_representation =
                read_u16(value, 0).unwrap_or(0),
            (0x0028, 0x1050) => img.window_center =
                trim_str(value).split('\\').next()
                    .and_then(|v| v.parse().ok()).unwrap_or(40.0),
            (0x0028, 0x1051) => img.window_width =
                trim_str(value).split('\\').next()
                    .and_then(|v| v.parse().ok()).unwrap_or(400.0),
            (0x0028, 0x1052) => rescale_intercept =
                trim_str(value).parse().unwrap_or(0.0),
            (0x0028, 0x1053) => rescale_slope =
                trim_str(value).parse().unwrap_or(1.0),
            (0x0018, 0x0050) => img.slice_thickness_mm =
                trim_str(value).parse().unwrap_or(0.0),
            (0x7FE0, 0x0010) => pixel_data = Some((vstart, vlen)),
            _ => {}
        }
        pos = next;
        if group == 0x7FE0 && element == 0x0010 {
            break;
        }
    }
    if img.rows == 0 || img.cols == 0 {
        return Err("missing Rows/Columns tags".to_string());
    }
    let (pstart, plen) = pixel_data.ok_or("missing PixelData (7FE0,0010)")?;
    let npix = img.rows * img.cols;
    let bytes_per = match bits_allocated {
        8 => 1,
        16 => 2,
        other => return Err(format!(
            "unsupported BitsAllocated {} (8 or 16 only)", other)),
    };
    if plen < npix * bytes_per {
        return Err(format!(
            "PixelData too short: {} bytes for {}x{}x{} bits",
            plen, img.rows, img.cols, bits_allocated));
    }
    img.hu = (0..npix).map(|k| {
        let raw = if bytes_per == 1 {
            if pixel_representation == 1 {
                b[pstart + k] as i8 as f64
            } else {
                b[pstart + k] as f64
            }
        } else if pixel_representation == 1 {
            i16::from_le_bytes([b[pstart + 2 * k], b[pstart + 2 * k + 1]])
                as f64
        } else {
            u16::from_le_bytes([b[pstart + 2 * k], b[pstart + 2 * k + 1]])
                as f64
        };
        raw * rescale_slope + rescale_intercept
    }).collect();
    Ok(img)
}
