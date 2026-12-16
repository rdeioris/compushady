//! The HUD page of the html tests and the 33 values that drive it; shared by the `html_hud`
//! and `html_hud_bench` examples.
#![allow(dead_code)]

use std::time::Duration;

use compushady::html::{NodeHandle, Page, Result};

const PAGE: &str = include_str!("../../tests/fixtures/html/hud.html");
const ROWS: usize = 24;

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
        for values in [0, 3, 7, Hud::VALUES] {
            hud.set(&mut page, Hud::VALUES, 10).unwrap();
            page.update(Duration::ZERO);
            let before = state(&hud, &page);
            assert_eq!(before.len(), Hud::VALUES);
            hud.set(&mut page, values, 11).unwrap();
            assert_eq!(page.update(Duration::ZERO), values > 0);
            let after = state(&hud, &page);
            let changed = before.iter().zip(&after).filter(|(a, b)| a != b).count();
            assert_eq!(changed, values);
        }
    }
}
