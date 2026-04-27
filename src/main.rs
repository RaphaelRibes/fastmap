use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use flate2::read::MultiGzDecoder;

fn encode_read(seq: &str) -> (u32, u32) {
    let mut x = 0u32;
    let mut y = 0u32;
    for b in seq.bytes() {
        let (b0, b1) = match b {
            b'A' => (0, 0),
            b'T' => (1, 1),
            b'G' => (0, 1),
            b'C' => (1, 0),
            _ => continue,
        };
        x += b0;
        y += b1;
    }
    (x, y)
}

fn mean_quality(qual: &str) -> f64 {
    if qual.is_empty() {
        return 0.0;
    }
    let sum: f64 = qual.bytes().map(|b| (b.saturating_sub(33)) as f64).sum();
    sum / qual.len() as f64
}

fn get_reader(path: &str) -> std::io::Result<Box<dyn BufRead>> {
    let file = File::open(path)?;
    if path.ends_with(".gz") {
        let decoder = MultiGzDecoder::new(file);
        Ok(Box::new(BufReader::new(decoder)))
    } else {
        Ok(Box::new(BufReader::new(file)))
    }
}

// value: (count, cumulative_mean_quality)
fn process_fastq(path: &str, counts: &mut HashMap<(u32, u32), (u64, f64)>) -> std::io::Result<()> {
    let reader = get_reader(path)?;
    let mut lines = reader.lines();
    
    while let (Some(Ok(_header)), Some(Ok(seq)), Some(Ok(_plus)), Some(Ok(qual))) =
        (lines.next(), lines.next(), lines.next(), lines.next())
    {
        let coord = encode_read(&seq);
        let mq = mean_quality(&qual);
        let entry = counts.entry(coord).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += mq;
    }
    Ok(())
}

fn heat_color(t: f64) -> [u8; 3] {
    let stops: &[[f64; 3]] = &[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    ];
    let n = (stops.len() - 1) as f64;
    let pos = t.clamp(0.0, 1.0) * n;
    let i = pos.floor() as usize;
    let f = pos - pos.floor();
    let a = stops[i.min(stops.len() - 1)];
    let b = stops[(i + 1).min(stops.len() - 1)];
    [
        ((a[0] + f * (b[0] - a[0])) * 255.0) as u8,
        ((a[1] + f * (b[1] - a[1])) * 255.0) as u8,
        ((a[2] + f * (b[2] - a[2])) * 255.0) as u8,
    ]
}

fn write_png(counts: &HashMap<(u32, u32), (u64, f64)>) {
    let max_x = counts.keys().map(|(x, _)| *x).max().unwrap() as usize;
    let max_y = counts.keys().map(|(_, y)| *y).max().unwrap() as usize;
    let max_count = counts.values().map(|(c, _)| *c).max().unwrap();

    let w = max_x + 1;
    let h = max_y + 1;
    let mut pixels = vec![[0u8; 3]; w * h];

    for (&(x, y), &(count, _)) in counts {
        let t = (count as f64).ln() / (max_count as f64).ln();
        pixels[y as usize * w + x as usize] = heat_color(t);
    }

    let mut rgb: Vec<u8> = Vec::with_capacity(w * h * 3);
    for row in (0..h).rev() {
        for col in 0..w {
            rgb.extend_from_slice(&pixels[row * w + col]);
        }
    }

    let file = BufWriter::new(File::create("heatmap.png").unwrap());
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&rgb).unwrap();
    println!("Saved heatmap.png  ({}x{} px)", w, h);
}

fn write_html(counts: &HashMap<(u32, u32), (u64, f64)>) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new(); // mean quality
    let mut cs = Vec::new(); // log count for color

    let max_count = counts.values().map(|(c, _)| *c).max().unwrap() as f64;

    for (&(x, y), &(count, cum_qual)) in counts {
        xs.push(x);
        ys.push(y);
        zs.push(cum_qual / count as f64);
        cs.push((count as f64).ln() / max_count.ln());
    }

    let xs_str = xs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    let ys_str = ys.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    let zs_str = zs.iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>().join(",");
    let cs_str = cs.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>().join(",");
    let total_reads: u64 = counts.values().map(|(c, _)| c).sum();

    let html = format!(r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>FASTQ heatmap 3D</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ margin: 0; background: #0e1117; font-family: sans-serif; color: #eee; }}
  #info {{ padding: 12px 20px; font-size: 13px; color: #aaa; }}
  #plot {{ width: 100vw; height: calc(100vh - 40px); }}
</style>
</head>
<body>
<div id="info">{} unique coordinates &nbsp;|&nbsp; {} total reads &nbsp;|&nbsp; z = mean Phred quality &nbsp;|&nbsp; color = log(count)</div>
<div id="plot"></div>
<script>
const trace = {{
  type: 'scatter3d',
  mode: 'markers',
  x: [{}],
  y: [{}],
  z: [{}],
  marker: {{
    size: 4,
    color: [{}],
    colorscale: 'Jet',
    showscale: true,
    colorbar: {{ title: 'log count', thickness: 14, len: 0.6 }},
    opacity: 0.85
  }},
  hovertemplate: 'x: %{{x}}<br>y: %{{y}}<br>mean qual: %{{z:.1f}}<extra></extra>'
}};

const layout = {{
  paper_bgcolor: '#0e1117',
  scene: {{
    bgcolor: '#0e1117',
    xaxis: {{ title: 'x (T+C)', color: '#aaa', gridcolor: '#333' }},
    yaxis: {{ title: 'y (T+G)', color: '#aaa', gridcolor: '#333' }},
    zaxis: {{ title: 'mean Phred quality', color: '#aaa', gridcolor: '#333' }},
  }},
  margin: {{ l: 0, r: 0, t: 0, b: 0 }}
}};

Plotly.newPlot('plot', [trace], layout, {{responsive: true}});
</script>
</body>
</html>
"#, counts.len(), total_reads, xs_str, ys_str, zs_str, cs_str);

    let mut f = File::create("heatmap_3d.html").unwrap();
    f.write_all(html.as_bytes()).unwrap();
    println!("Saved heatmap_3d.html");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: fastq_heatmap <file1.fastq> [file2.fastq.gz ...]");
        std::process::exit(1);
    }

    let total_files = args.len();
    let num_workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(total_files);

    let queue = Arc::new(Mutex::new(args));
    let done = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..num_workers)
        .map(|_| {
            let queue = Arc::clone(&queue);
            let done = Arc::clone(&done);
            thread::spawn(move || {
                let mut local: HashMap<(u32, u32), (u64, f64)> = HashMap::new();
                loop {
                    let path = queue.lock().unwrap().pop();
                    let Some(path) = path else { break };
                    if let Err(e) = process_fastq(&path, &mut local) {
                        eprintln!("Error reading {path}: {e}");
                        std::process::exit(1);
                    }
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    eprintln!("[{}/{}] {}", n, total_files, path);
                }
                local
            })
        })
        .collect();

    let mut counts: HashMap<(u32, u32), (u64, f64)> = HashMap::new();
    for h in handles {
        let local = h.join().unwrap();
        for (k, (c, q)) in local {
            let entry = counts.entry(k).or_insert((0, 0.0));
            entry.0 += c;
            entry.1 += q;
        }
    }

    if counts.is_empty() {
        eprintln!("No reads found.");
        std::process::exit(1);
    }

    let total: u64 = counts.values().map(|(c, _)| c).sum();
    println!("{} unique coordinates, {} total reads", counts.len(), total);

    write_png(&counts);
    write_html(&counts);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_all_a() {
        assert_eq!(encode_read("AAAA"), (0, 0));
    }

    #[test]
    fn test_encode_all_t() {
        assert_eq!(encode_read("TTTT"), (4, 4));
    }

    #[test]
    fn test_encode_mixed() {
        assert_eq!(encode_read("ATGC"), (2, 2));
    }

    #[test]
    fn test_skips_n() {
        assert_eq!(encode_read("ANNN"), (0, 0));
    }

    #[test]
    fn test_mean_quality() {
        // '!' = 33, so Phred 0; 'I' = 73, so Phred 40
        assert_eq!(mean_quality("!"), 0.0);
        assert_eq!(mean_quality("I"), 40.0);
        assert!((mean_quality("!I") - 20.0).abs() < 1e-9);
    }
}
