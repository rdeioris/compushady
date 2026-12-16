//! The HUD page of the html tests and the 33 values that drive it; shared by the `html_hud`
//! and `html_hud_bench` examples.
#![allow(dead_code)]

use std::time::Duration;

use compushady::html::{NodeHandle, Page, Result};
use compushady::BackendKind;

const PAGE: &str = include_str!("../../tests/fixtures/html/hud.html");
const ROWS: usize = 24;

/// The value of `--name value`: `None` when the flag is absent, an error when its value is
/// missing (the end of the arguments, or another flag).
pub fn flag<'a>(args: &'a [String], name: &str) -> std::result::Result<Option<&'a str>, String> {
    let Some(at) = args.iter().position(|a| a == name) else { return Ok(None) };
    match args.get(at + 1) {
        Some(value) if !value.starts_with("--") => Ok(Some(value)),
        _ => Err(format!("{name} needs a value")),
    }
}

/// `--backend`: the platform's default when the flag is absent, an error when its name is
/// unknown.
pub fn backend(args: &[String]) -> std::result::Result<BackendKind, String> {
    match flag(args, "--backend")? {
        None => Ok(BackendKind::platform_default()),
        Some(name) => BackendKind::from_name(name).ok_or_else(|| {
            format!("--backend {name:?} is not a backend; use vulkan, d3d12, metal or wgpu")
        }),
    }
}

/// `--frames`: `default` when absent, else a number of at least 1.
pub fn frames(args: &[String], default: u64) -> std::result::Result<u64, String> {
    match flag(args, "--frames")? {
        None => Ok(default),
        Some(n) => match n.parse::<u64>() {
            Ok(n) if n >= 1 => Ok(n),
            _ => Err(format!("--frames {n:?} is not a number of frames of at least 1")),
        },
    }
}

/// `--hz`: 0 (not paced) when absent, else a finite rate of at least 1.
pub fn hz(args: &[String]) -> std::result::Result<f64, String> {
    match flag(args, "--hz")? {
        None => Ok(0.0),
        Some(n) => match n.parse::<f64>() {
            Ok(n) if n.is_finite() && n >= 1.0 => Ok(n),
            _ => Err(format!("--hz {n:?} is not a finite rate of at least 1")),
        },
    }
}

/// The nodes whose content changes, looked up once.
pub struct Hud {
    /// Speed, altitude, heading, clock, load factor, warning line.
    texts: Vec<NodeHandle>,
    /// Heading, throttle and fuel bars.
    bars: Vec<NodeHandle>,
    /// The telemetry values.
    rows: Vec<NodeHandle>,
}

impl Hud {
    /// How many values the HUD has.
    pub const VALUES: usize = 6 + 3 + ROWS;

    /// Loads the page and fills in the telemetry rows. Call `update` before drawing.
    pub fn load(page: &mut Page) -> Result<Hud> {
        page.load_html(PAGE);
        page.update(Duration::ZERO);
        let node = |page: &Page, selector: &str| -> Result<NodeHandle> {
            Ok(page.query(selector)?.expect("the HUD page has this node"))
        };
        let html: String = (0..ROWS)
            .map(|i| {
                format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>")
            })
            .collect();
        let rows = node(page, "#rows")?;
        page.set_inner_html(rows, &html)?;
        Ok(Hud {
            texts: ["#speed", "#alt", "#hdg", "#clock", "#g", "#warn"]
                .iter()
                .map(|s| node(page, s))
                .collect::<Result<_>>()?,
            bars: ["#hdgbar", "#thr", "#fuel"]
                .iter()
                .map(|s| node(page, s))
                .collect::<Result<_>>()?,
            rows: (0..ROWS)
                .map(|i| node(page, &format!("#t{i}")))
                .collect::<Result<_>>()?,
        })
    }

    /// Changes the first `values` values (texts, then bars, then rows) to those of `frame`:
    /// each one differs from the frame before.
    pub fn set(&self, page: &mut Page, values: usize, frame: u64) -> Result<()> {
        let texts = [
            format!("{:03}", 100 + frame % 800),
            format!("{:05}", 10000 + frame * 7 % 80000),
            format!("{:03}", frame % 360),
            format!("{:02}:{:02}.{}", frame / 600 % 60, frame / 10 % 60, frame % 10),
            format!("{:.1}", 1.0 + (frame % 60) as f32 / 10.0),
            if frame % 2 == 0 { "SYSTEMS NOMINAL" } else { "CHECK SENSOR 07" }.to_string(),
        ];
        for (node, text) in self.texts.iter().zip(&texts).take(values) {
            page.set_text(*node, text)?;
        }
        let left = values.saturating_sub(self.texts.len());
        for (i, node) in self.bars.iter().enumerate().take(left) {
            let percent = (frame + 30 * i as u64) % 101;
            page.set_style(*node, "width", &format!("{percent}%"))?;
        }
        let left = left.saturating_sub(self.bars.len());
        for (i, node) in self.rows.iter().enumerate().take(left) {
            let value = (frame * 7 + i as u64 * 13) % 1000;
            page.set_text(*node, &format!("0.{value:03}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compushady::html::PageDesc;

    /// What the values look like: the texts, and the widths of the bars.
    fn state(hud: &Hud, page: &Page) -> Vec<String> {
        let mut out: Vec<String> = hud.texts.iter().map(|n| page.text(*n).unwrap()).collect();
        for bar in &hud.bars {
            out.push(format!("{:?}", page.bounds(*bar).unwrap().unwrap()[2]));
        }
        out.extend(hud.rows.iter().map(|n| page.text(*n).unwrap()));
        out
    }

    #[test]
    fn as_many_values_change_as_asked() {
        let mut page = Page::new(PageDesc { width: 1920, height: 1080, ..Default::default() });
        let hud = Hud::load(&mut page).unwrap();
        // Pairs of frames: across the wraps of the values (heading 360, speed 800, load factor
        // 60, the bars 101) and elsewhere.
        for (a, b) in [(10, 11), (359, 360), (799, 800), (100, 101), (59, 60)] {
            for values in [0, 3, 7, Hud::VALUES] {
                hud.set(&mut page, Hud::VALUES, a).unwrap();
                page.update(Duration::ZERO);
                let before = state(&hud, &page);
                assert_eq!(before.len(), Hud::VALUES);
                hud.set(&mut page, values, b).unwrap();
                assert_eq!(page.update(Duration::ZERO), values > 0, "frames {a}, {b}, values {values}");
                let after = state(&hud, &page);
                let changed = before.iter().zip(&after).filter(|(x, y)| x != y).count();
                assert_eq!(changed, values, "frames {a}, {b}, values {values}");
            }
        }
    }

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_arguments() {
        assert_eq!(backend(&args(&["--backend", "metal"])).unwrap(), BackendKind::Metal);
        assert_eq!(backend(&args(&[])).unwrap(), BackendKind::platform_default());
        for bad in [args(&["--backend", "metl"]), args(&["--backend"]), args(&["--backend", "--frames", "3"])] {
            let error = backend(&bad).unwrap_err();
            assert!(error.contains("--backend"), "{error}");
        }
        assert!(backend(&args(&["--backend", "metl"])).unwrap_err().contains("\"metl\""));
        assert!(backend(&args(&["--backend", "metl"])).unwrap_err().contains("vulkan"));

        assert_eq!(frames(&args(&["--frames", "20"]), 300).unwrap(), 20);
        assert_eq!(frames(&args(&[]), 300).unwrap(), 300);
        for bad in [&["--frames"][..], &["--frames", "x"], &["--frames", "-1"], &["--frames", "0"], &["--frames", "2.5"]] {
            assert!(frames(&args(bad), 300).unwrap_err().contains("--frames"), "{bad:?}");
        }

        assert_eq!(hz(&args(&["--hz", "90"])).unwrap(), 90.0);
        assert_eq!(hz(&args(&["--backend", "wgpu"])).unwrap(), 0.0);
        for bad in [&["--hz"][..], &["--hz", "0"], &["--hz", "0.5"], &["--hz", "-3"], &["--hz", "nan"], &["--hz", "inf"], &["--hz", "fast"]] {
            assert!(hz(&args(bad)).unwrap_err().contains("--hz"), "{bad:?}");
        }
    }
}
