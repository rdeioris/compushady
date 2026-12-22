//! Times an ONNX model on the best device: `cargo run --release -p compushady --features onnx
//! --example onnx_bench -- model.onnx 1 3 224 224` (the input shape; needed when it has free
//! dimensions).
use std::time::Instant;

use compushady::onnx::{Model, Options, Session};
use compushady::*;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: onnx_bench model.onnx [input shape]");
    let shape: Vec<usize> = args.map(|d| d.parse().expect("a dimension")).collect();
    let model = Model::load(&std::fs::read(&path).map_err(|e| Error::Io(format!("{path}: {e}")))?)?;
    let device = Device::best(BackendKind::platform_default())?;
    let mut options = Options::default();
    if !shape.is_empty() {
        options = options.shape(&model.inputs()[0].name, shape);
    }
    let start = Instant::now();
    let session = Session::new(&device, &model, options)?;
    session.run()?.wait()?;
    println!(
        "{path} on {} ({:?}): {} dispatches, built and first run in {:.2} s",
        device.info().name,
        device.backend(),
        session.kernel_labels().len(),
        start.elapsed().as_secs_f64()
    );
    let mut times: Vec<f64> = (0..50)
        .map(|_| {
            let start = Instant::now();
            session
                .run()
                .and_then(|fence| fence.wait())
                .map(|_| start.elapsed().as_secs_f64() * 1000.0)
        })
        .collect::<Result<_>>()?;
    times.sort_by(f64::total_cmp);
    println!(
        "run: median {:.2} ms, best {:.2} ms",
        times[times.len() / 2],
        times[0]
    );
    Ok(())
}
