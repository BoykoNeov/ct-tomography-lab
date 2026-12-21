//! Desktop GUI: serves the embedded interactive UI on 127.0.0.1 and
//! answers /api/sim with the native Rust core. Fully offline, zero crates.
//! Closing this console window stops the simulator.

use ct::{dicom, simulate, to_json, Input};
use std::io::{Read, Write};
use std::net::TcpListener;

const UI: &str = include_str!("../ui.html");

fn query_param(query: &str, key: &str) -> Option<f64> {
    for pair in query.split('&') {
        let mut it = pair.splitn(2, '=');
        if it.next() == Some(key) {
            return it.next().and_then(|v| v.parse().ok());
        }
    }
    None
}

fn input_from_query(q: &str) -> Input {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        Input {
            phantom: g("phantom", 1.0) as usize,
            geometry: g("geometry", 1.0) as usize,
            method: g("method", 0.0) as usize,
            views: g("views", 180.0) as usize,
            rays: g("rays", 256.0) as usize,
            grid: g("grid", 128.0) as usize,
            filter: g("filter", 2.0) as usize,
            cutoff: g("cutoff", 1.0),
            iterations: g("iter", 15.0) as usize,
            prior: g("prior", 0.15),
            log10_i0: g("i0", 5.3),
            kvp: g("kvp", 120.0),
            mono: g("mono", 0.0) > 0.5,
            motion_mm: g("motion", 0.0),
            motion_type: g("mtype", 0.0) as usize,
            range_deg: g("range", 360.0),
            mar: g("mar", 0.0) > 0.5,
            bhc: g("bhc", 0.0) > 0.5,
            seed: g("seed", 42.0) as u64,
            views_used: g("used", 0.0) as usize,
            mode: g("mode", 0.0) as usize,
            kvp_low: g("kvplow", 80.0),
            kvp_high: g("kvphigh", 140.0),
            vmi_kev: g("vmi", 70.0),
            de_view: g("deview", 0.0) as usize,
            cone_deg: g("cone", 10.0),
            slice_z: g("slicez", 0.0),
            scatter_frac: g("scatter", 0.0),
            scatter_corr: g("scorr", 0.0) > 0.5,
            bowtie: g("bowtie", 0.0),
            pitch: g("pitch", 1.0),
            helical_interp: g("hinterp", 0.0) as usize,
            slice_mm: g("slicemm", 5.0),
            perf_view: g("perfview", 0.0) as usize,
            perf_time: g("perftime", 20.0),
            mono_kev: g("monokev", 65.0),
            pcd_bins: g("pcdbins", 4.0) as usize,
            charge_sharing: g("chargesharing", 0.0),
            pileup: g("pileup", 0.0),
            heart_rate: g("heartrate", 70.0),
            gate_phase: g("gatephase", 0.75),
            gate_width: g("gatewidth", 0.15),
            tcm_strength: g("tcm", 0.0),
            organ_sparing: g("organsparing", 0.0),
            mocomp: g("mocomp", 0.0) > 0.5,
            campaign_case: g("campaign", -1.0) as i32,
            emphysema: g("emphysema", 0.0),
            grating_visibility: g("visibility", 0.30),
            resp_amp_mm: g("respamp", 10.0),
            resp_bins: g("respbins", 6.0) as usize,
            resp_phase: g("respphase", 0.25),
            tcm_longitudinal: g("tcmlong", 0.0),
            tcm_slice: g("tcmslice", 6.0) as usize,
        }
}

fn handle(mut stream: std::net::TcpStream) {
    // Read headers, then body (DICOM import POST) per Content-Length.
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0u8; 16384];
    let header_end;
    loop {
        match stream.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => {
                data.extend_from_slice(&buf[..n]);
                if let Some(p) = data.windows(4)
                    .position(|w| w == b"\r\n\r\n")
                {
                    header_end = p + 4;
                    break;
                }
                if data.len() > 65536 { return; }
            }
            Err(_) => return,
        }
    }
    let head = String::from_utf8_lossy(&data[..header_end]).to_string();
    let content_length: usize = head.lines()
        .find_map(|l| {
            let mut it = l.splitn(2, ':');
            if it.next()?.trim().eq_ignore_ascii_case("content-length") {
                it.next()?.trim().parse().ok()
            } else { None }
        }).unwrap_or(0);
    while data.len() < header_end + content_length {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
        if data.len() > 16 * 1024 * 1024 { return; }
    }
    let body = &data[header_end..];
    let path = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_string();
    if path.starts_with("/api/dicom-import") {
        let flat_json = match dicom::read_dicom(body) {
            Ok(img) => {
                let mut flat = vec![0.0; 64];
                flat[5] = img.cols as f64;
                flat[36] = 8.0;
                flat[43] = img.rows as f64;
                flat[44] = img.window_center;
                flat[45] = img.window_width;
                flat[46] = img.pixel_spacing_mm;
                flat.extend_from_slice(&img.hu);
                let mut s = String::from("{\"flat\":[");
                for (i, v) in flat.iter().enumerate() {
                    if i > 0 { s.push(','); }
                    s.push_str(&format!("{:.3}", v));
                }
                s.push_str("]}");
                s
            }
            Err(e) => format!("{{\"error\":{:?}}}", e),
        };
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
            flat_json.len(), flat_json);
        let _ = stream.write_all(resp.as_bytes());
        return;
    }
    if let Some(q) = path.strip_prefix("/api/dicom?") {
        let input = input_from_query(q);
        let out = simulate(&input);
        let bytes = dicom::write_dicom(&out.recon_img, out.input.grid,
            out.input.seed, 40.0, 400.0,
            "CT Tomography Lab reconstruction");
        let head_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/dicom\r\n\
             Content-Disposition: attachment; filename=\"ct-recon.dcm\"\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            bytes.len());
        let _ = stream.write_all(head_resp.as_bytes());
        let _ = stream.write_all(&bytes);
        return;
    }
    let (content_type, body) = if let Some(q) = path.strip_prefix("/api/sim?") {
        let input = input_from_query(q);
        ("application/json", to_json(&simulate(&input)))
    } else {
        ("text/html; charset=utf-8", UI.to_string())
    };
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        content_type,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn main() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1");
    let port = listener.local_addr().unwrap().port();
    let url = format!("http://127.0.0.1:{}/", port);
    println!("CT Tomography Lab running at {}", url);
    println!("Close this window to stop.");
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", &url])
            .spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
    }
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            std::thread::spawn(move || handle(s));
        }
    }
}
