//! What a HUD drawn with `compushady::html` costs, without a window: the HUD page over a
//! target that keeps its contents, at 1920 x 1080 and 3840 x 2160, with 0, 3 and 33 values
//! changed per frame.
//!
//! `cargo run --release -p compushady --features html --example html_hud_bench -- [--backend
//! vulkan|d3d12|metal|wgpu] [--frames N] [--hz N]`. `--hz` starts a frame at that rate, as a
//! display would (phones and headsets clock down between frames); without it the next frame
//! starts when the GPU has finished the last one.
//!
//! Times are milliseconds per frame, median and 95th percentile. *update*: setting the values,
//! style and layout. *draw*: making the command list and `HtmlView::draw`, which paints and
//! uploads when the page changed and records the draw; with 0 values it only records. With
//! timestamps, *draw* includes writing and resolving them. *gpu*: between two timestamps
//! around the draw. *wait*: from the submission to the end of the GPU's work, as the CPU sees it.

#[path = "html_hud/hud.rs"]
mod hud;

use std::error::Error;
use std::time::{Duration, Instant};

use compushady::html::{DrawDesc, HtmlDesc, HtmlView};
use compushady::*;
use hud::Hud;

/// Frames run before measuring: they make the masks and grow the atlases.
const WARM_UP: u64 = 60;

/// Median and 95th percentile.
fn summary(samples: &mut [f64]) -> Option<(f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    Some((at(0.5), at(0.95)))
}

fn cell(samples: &mut [f64]) -> String {
    summary(samples).map_or("-".into(), |(median, high)| format!("{median:.2} / {high:.2}"))
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let backend = hud::backend(&args)?;
    let frames = hud::frames(&args, 300)?;
    let hz = hud::hz(&args)?;
    let period = (hz > 0.0).then(|| Duration::from_secs_f64(1.0 / hz));
    let device = Device::best(backend)?;
    println!("{} on {}, {} frames, {}", backend.name(), device.info().name, frames, if hz > 0.0 { format!("{hz} Hz") } else { "unpaced".into() });

    let queries = match device.capabilities().timestamps {
        true => Some(device.create_timestamps(2)?),
        false => None,
    };
    let ticks = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() })?;

    println!("| size | values | update | draw | gpu | wait |");
    println!("|---|---|---|---|---|---|");
    for (width, height, scale) in [(1920, 1080, 1.0), (3840, 2160, 2.0)] {
        let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
        let mut view = HtmlView::new(&device, HtmlDesc { width, height, scale, ..Default::default() })?;
        let hud = Hud::load(&mut view)?;
        let mut frame = 0u64;
        for values in [0, 3, Hud::VALUES] {
            let (mut update, mut draw, mut gpu, mut wait) = (vec![], vec![], vec![], vec![]);
            let mut next = Instant::now();
            for i in 0..WARM_UP + frames {
                if let Some(period) = period {
                    std::thread::sleep(next.saturating_duration_since(Instant::now()));
                    next = (next + period).max(Instant::now());
                }
                frame += 1;
                let start = Instant::now();
                hud.set(&mut view, values, frame)?;
                view.update(Duration::from_millis(16 * frame));
                let update_ms = ms(start);

                let start = Instant::now();
                let mut list = device.create_command_list()?;
                if let Some(queries) = &queries {
                    list.write_timestamp(queries, 0)?;
                }
                view.draw(&mut list, &target, DrawDesc::default())?;
                if let Some(queries) = &queries {
                    list.write_timestamp(queries, 1)?;
                    list.resolve_timestamps(queries, 0..2, &ticks, 0)?;
                }
                let draw_ms = ms(start);

                let start = Instant::now();
                device.submit(list)?.wait()?;
                let wait_ms = ms(start);
                if i < WARM_UP {
                    continue;
                }
                update.push(update_ms);
                draw.push(draw_ms);
                wait.push(wait_ms);
                if queries.is_some() {
                    let bytes = ticks.readback(16, 0)?;
                    let tick = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                    gpu.push(tick(8).saturating_sub(tick(0)) as f64 * device.timestamp_period_ns() / 1e6);
                }
            }
            println!("| {width} x {height} | {values} | {} | {} | {} | {} |", cell(&mut update), cell(&mut draw), cell(&mut gpu), cell(&mut wait));
        }
    }
    for message in device.debug_messages() {
        eprintln!("{message}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_and_the_95th_percentile() {
        let mut samples: Vec<f64> = (0..=100).rev().map(f64::from).collect();
        assert_eq!(summary(&mut samples), Some((50.0, 95.0)));
        assert_eq!(summary(&mut []), None);
    }
}
