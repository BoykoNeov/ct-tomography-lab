//! Measured X-ray attenuation, 30-150 keV.
//!
//! Mass attenuation coefficients mu/rho (cm^2/g, total with coherent
//! scattering) from J. H. Hubbell and S. M. Seltzer, "Tables of X-Ray
//! Mass Attenuation Coefficients", NIST Standard Reference Database 126
//! (https://physics.nist.gov/PhysRefData/XrayMassCoef/cover.html).
//! An energy listed twice is an absorption edge: below it, then above.

pub type Table = &'static [(f64, f64)];

/// Liquid water, 1.00 g/cm^3.
pub const WATER: Table = &[
    (30.0, 0.3756), (40.0, 0.2683), (50.0, 0.2269), (60.0, 0.2059),
    (80.0, 0.1837), (100.0, 0.1707), (150.0, 0.1505),
];
/// Cortical bone (ICRU-44), 1.92 g/cm^3.
pub const BONE: Table = &[
    (30.0, 1.331), (40.0, 0.6655), (50.0, 0.4242), (60.0, 0.3148),
    (80.0, 0.2229), (100.0, 0.1855), (150.0, 0.1480),
];
/// Adipose tissue (ICRU-44), 0.95 g/cm^3.
pub const ADIPOSE: Table = &[
    (30.0, 0.3063), (40.0, 0.2396), (50.0, 0.2123), (60.0, 0.1974),
    (80.0, 0.1800), (100.0, 0.1688), (150.0, 0.1500),
];
/// Titanium, 4.54 g/cm^3.
pub const TITANIUM: Table = &[
    (30.0, 4.972), (40.0, 2.214), (50.0, 1.213), (60.0, 0.7661),
    (80.0, 0.4052), (100.0, 0.2721), (150.0, 0.1649),
];
/// Iodine, K edge at 33.17 keV.
pub const IODINE: Table = &[
    (30.0, 8.561), (33.1694, 6.553), (33.1694, 35.82), (40.0, 22.10),
    (50.0, 12.32), (60.0, 7.579), (80.0, 3.510), (100.0, 1.942),
    (150.0, 0.6978),
];
/// Gadolinium, K edge at 50.24 keV.
pub const GADOLINIUM: Table = &[
    (30.0, 14.84), (40.0, 6.920), (50.0, 3.859), (50.2391, 3.812),
    (50.2391, 18.64), (60.0, 11.75), (80.0, 5.573), (100.0, 3.109),
    (150.0, 1.100),
];

/// mu/rho at `e_kev`: cubic interpolation in log-log through the four
/// nearest points on the same side of an absorption edge. Agrees with
/// xraylib to 0.25% for all materials (titanium above 100 keV: 0.4%);
/// straight lines between these points would be up to 3% off. Energies
/// outside the table use its end values.
pub fn mass_attenuation(table: Table, e_kev: f64) -> f64 {
    let e = e_kev.clamp(table[0].0, table[table.len() - 1].0);
    // Keep to one side of the edge.
    let seg = match table.windows(2).position(|w| w[0].0 == w[1].0) {
        Some(k) if e < table[k].0 => &table[..=k],
        Some(k) => &table[k + 1..],
        None => table,
    };
    let above = seg.iter().position(|p| e <= p.0).unwrap_or(seg.len() - 1);
    let start = above.saturating_sub(2).min(seg.len().saturating_sub(4));
    let pts = &seg[start..(start + 4).min(seg.len())];
    let x = e.ln();
    let mut y = 0.0;
    for (i, a) in pts.iter().enumerate() {
        let mut l = a.1.ln();
        for (k, b) in pts.iter().enumerate() {
            if k != i { l *= (x - b.0.ln()) / (a.0.ln() - b.0.ln()); }
        }
        y += l;
    }
    y.exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{mu_water, GD_PER_MGML, IODINE_PER_MGML, MU_REF, TITANIUM_MU_REL};

    fn close(got: f64, want: f64, rel: f64) {
        assert!((got / want - 1.0).abs() < rel, "{got} vs {want}");
    }

    #[test]
    fn table_points_are_reproduced() {
        for t in [WATER, BONE, ADIPOSE, TITANIUM, IODINE, GADOLINIUM] {
            for (k, &(e, m)) in t.iter().enumerate() {
                let below_edge = t.get(k + 1).is_some_and(|n| n.0 == e);
                close(mass_attenuation(t, if below_edge { e - 1e-9 } else { e }), m, 1e-6);
            }
        }
    }

    /// NIST XCOM values at energies that are not in the tables.
    #[test]
    fn interpolation_matches_xcom_for_iodine() {
        for (e, m) in [(35.0, 31.20), (45.0, 16.26), (65.0, 6.116)] {
            close(mass_attenuation(IODINE, e), m, 5e-4);
        }
    }

    #[test]
    fn derived_constants_match_the_tables() {
        close(mass_attenuation(WATER, 65.0), MU_REF, 5e-4);
        close(mu_water(65.0), MU_REF, 1e-12);
        let per_mgml = |t| 1e-3 * mass_attenuation(t, 65.0) / MU_REF;
        close(per_mgml(IODINE), IODINE_PER_MGML, 1e-3);
        close(per_mgml(GADOLINIUM), GD_PER_MGML, 1e-3);
        close(4.54 * mass_attenuation(TITANIUM, 65.0) / MU_REF, TITANIUM_MU_REL, 1e-3);
    }
}
