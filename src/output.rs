use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn heat_color(t: f64) -> [u8; 3] {
    const STOPS: &[[f64; 3]] = &[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    ];
    let n = (STOPS.len() - 1) as f64;
    let pos = t.clamp(0.0, 1.0) * n;
    let i = pos.floor() as usize;
    let f = pos.fract();
    let a = STOPS[i.min(STOPS.len() - 1)];
    let b = STOPS[(i + 1).min(STOPS.len() - 1)];
    [
        ((a[0] + f * (b[0] - a[0])) * 255.0) as u8,
        ((a[1] + f * (b[1] - a[1])) * 255.0) as u8,
        ((a[2] + f * (b[2] - a[2])) * 255.0) as u8,
    ]
}

/// Write a log-scaled heatmap PNG to `output_dir/heatmap.png`.
pub fn write_png(counts: &HashMap<(u32, u32), (u64, f64)>, output_dir: &Path) {
    let max_x = counts.keys().map(|(x, _)| *x).max().unwrap() as usize;
    let max_y = counts.keys().map(|(_, y)| *y).max().unwrap() as usize;
    let max_count = counts.values().map(|(c, _)| *c).max().unwrap();

    let w = max_x + 1;
    let h = max_y + 1;
    let mut pixels = vec![[0u8; 3]; w * h];
    for (&(x, y), &(c, _)) in counts {
        let t = (c as f64).ln() / (max_count as f64).ln();
        pixels[y as usize * w + x as usize] = heat_color(t);
    }

    let mut rgb: Vec<u8> = Vec::with_capacity(w * h * 3);
    for row in (0..h).rev() {
        for col in 0..w {
            rgb.extend_from_slice(&pixels[row * w + col]);
        }
    }

    let f = BufWriter::new(File::create(output_dir.join("heatmap.png")).unwrap());
    let mut enc = png::Encoder::new(f, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&rgb).unwrap();
    println!("Saved heatmap.png  ({w}×{h} px)");
}

/// Write an interactive Plotly 3-D scatter HTML to `output_dir/heatmap_3d.html`.
/// z = mean Phred quality, colour = log(count).
pub fn write_html(counts: &HashMap<(u32, u32), (u64, f64)>, output_dir: &Path) {
    let max_count = counts.values().map(|(c, _)| *c).max().unwrap() as f64;
    let total: u64 = counts.values().map(|(c, _)| c).sum();

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    let mut cs = Vec::new();

    for (&(x, y), &(c, cq)) in counts {
        xs.push(x);
        ys.push(y);
        zs.push(cq / c as f64);
        cs.push((c as f64).ln() / max_count.ln());
    }

    let fmt_vec = |v: &[f64]| v.iter().map(|n| format!("{n:.4}")).collect::<Vec<_>>().join(",");
    let fmt_u32 = |v: &[u32]| v.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",");

    let html = format!(
        r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>FASTQ heatmap 3D</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ margin:0; background:#0e1117; font-family:sans-serif; color:#eee; }}
  #info {{ padding:12px 20px; font-size:13px; color:#aaa; }}
  #plot {{ width:100vw; height:calc(100vh - 40px); }}
</style>
</head>
<body>
<div id="info">{} unique coordinates &nbsp;|&nbsp; {} total reads &nbsp;|&nbsp; z = mean Phred quality &nbsp;|&nbsp; colour = log(count)</div>
<div id="plot"></div>
<script>
const trace = {{
  type: 'scatter3d', mode: 'markers',
  x: [{}], y: [{}], z: [{}],
  marker: {{
    size: 4, color: [{}], colorscale: 'Jet', showscale: true,
    colorbar: {{ title: 'log count', thickness: 14, len: 0.6 }}, opacity: 0.85
  }},
  hovertemplate: 'x: %{{x}}<br>y: %{{y}}<br>mean qual: %{{z:.1f}}<extra></extra>'
}};
const layout = {{
  paper_bgcolor: '#0e1117',
  scene: {{
    bgcolor: '#0e1117',
    xaxis: {{ title: 'x (T+C)', color: '#aaa', gridcolor: '#333', dtick: 5, tick0: 0 }},
    yaxis: {{ title: 'y (T+G)', color: '#aaa', gridcolor: '#333', dtick: 5, tick0: 0 }},
    zaxis: {{ title: 'mean Phred quality', color: '#aaa', gridcolor: '#333' }},
  }},
  margin: {{ l:0, r:0, t:0, b:0 }}
}};
Plotly.newPlot('plot', [trace], layout, {{responsive: true}});
</script>
</body>
</html>
"#,
        counts.len(), total,
        fmt_u32(&xs), fmt_u32(&ys),
        fmt_vec(&zs), fmt_vec(&cs),
    );

    let mut f = File::create(output_dir.join("heatmap_3d.html")).unwrap();
    f.write_all(html.as_bytes()).unwrap();
    println!("Saved heatmap_3d.html");
}
