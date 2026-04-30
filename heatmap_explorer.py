import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Intro & loading                                                       ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        # FASTQ heatmap explorer

        Each read is plotted at `(x = T+C count, y = T+G count)`. Outliers such as
        polyG/polyC tails or tandem-repeat artifacts cluster in characteristic corners.

        **How to use:**

        1. Pick `heatmap.json` produced by `fastq_heatmap`.
        2. **Combined** mode shows all reads. **Split R1 vs R2** shows the two side-by-side.
        3. Brush the heatmap(s) to define selections — coordinate inputs update in real time.
        4. Inspect preview reads, export selected reads, build the per-file histogram.
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    picker = mo.ui.file_browser(
        selection_mode="file",
        filetypes=[".json"],
        multiple=False,
        label="Pick `heatmap.json`",
    )
    picker
    return (picker,)


@app.cell(hide_code=True)
def _(mo, picker):
    from pathlib import Path

    if not picker.value:
        heatmap_dir = None
        mo.stop(True, mo.md("*Pick `heatmap.json` above to load a heatmap.*"))
    else:
        _chosen = Path(picker.value[0].path)
        if _chosen.name != "heatmap.json":
            mo.stop(True, mo.md(f"**Expected `heatmap.json`**, got `{_chosen.name}`."))
        heatmap_dir = _chosen.parent

    if not (heatmap_dir / "heatmap.json").exists():
        mo.stop(True, mo.md("**`heatmap.json` not found.**"))
    return (heatmap_dir,)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Decoders & file I/O helpers                                           ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _():
    def varint_read(buf, pos):
        result, shift = 0, 0
        while True:
            b = buf[pos]; pos += 1
            result |= (b & 0x7F) << shift
            if not (b & 0x80):
                return result, pos
            shift += 7

    def read_row(path, offsets, y):
        """Seek to row y and read exactly its bytes."""
        start, end = offsets[y], offsets[y + 1]
        if start >= end:
            return b""
        with open(path, "rb") as _f:
            _f.seek(start)
            return _f.read(end - start)

    def decode_data_row(row_bytes):
        """Yield (x, file_id, read_num) from one encoded data row."""
        if not row_bytes:
            return
        pos = 0
        n_pixels, pos = varint_read(row_bytes, pos)
        for _ in range(n_pixels):
            x, pos = varint_read(row_bytes, pos)
            n_groups, pos = varint_read(row_bytes, pos)
            for _ in range(n_groups):
                fid, pos = varint_read(row_bytes, pos)
                n_reads, pos = varint_read(row_bytes, pos)
                prev = 0
                for i in range(n_reads):
                    v, pos = varint_read(row_bytes, pos)
                    rn = v if i == 0 else prev + v
                    yield x, fid, rn
                    prev = rn

    def decode_preview_row(row_bytes):
        """Yield read dicts from one encoded preview row."""
        if not row_bytes:
            return
        pos = 0
        n_pixels, pos = varint_read(row_bytes, pos)
        for _ in range(n_pixels):
            x, pos = varint_read(row_bytes, pos)
            n_stored, pos = varint_read(row_bytes, pos)
            for _ in range(n_stored):
                fid, pos = varint_read(row_bytes, pos)
                rn, pos = varint_read(row_bytes, pos)
                hdr_len, pos = varint_read(row_bytes, pos)
                hdr = bytes(row_bytes[pos:pos + hdr_len]).decode("utf-8", "replace")
                pos += hdr_len
                seq_len, pos = varint_read(row_bytes, pos)
                seq = bytes(row_bytes[pos:pos + seq_len]).decode("ascii", "replace")
                pos += seq_len
                qual = bytes(row_bytes[pos:pos + seq_len]).decode("ascii", "replace")
                pos += seq_len
                yield {"x": x, "file_id": fid, "read_num": rn,
                       "header": hdr, "seq": seq, "qual": qual}

    return decode_data_row, decode_preview_row, read_row


@app.cell(hide_code=True)
def _(heatmap_dir, mo):
    import json
    import numpy as np

    with open(heatmap_dir / "heatmap.json") as _f:
        meta = json.load(_f)

    size = meta["size"]
    files = meta["files"]
    counts = np.array(meta["counts"], dtype=np.uint64).reshape(size, size)
    # Split counts. If older JSON without these fields, fall back to zeros so
    # split mode renders blank (we don't worry about backward-compat warnings).
    counts_r1 = np.array(
        meta.get("counts_r1", [0] * (size * size)), dtype=np.uint64
    ).reshape(size, size)
    counts_r2 = np.array(
        meta.get("counts_r2", [0] * (size * size)), dtype=np.uint64
    ).reshape(size, size)

    file_kinds = meta.get("file_kinds", ["unknown"] * len(files))
    data_offsets = meta["data_row_offsets"]
    preview_offsets = meta["preview_row_offsets"]
    per_file_totals = meta.get("per_file_counts", [0] * len(files))

    has_data = (heatmap_dir / "heatmap.data").exists()
    has_preview = (heatmap_dir / "heatmap.preview").exists()
    data_path = heatmap_dir / "heatmap.data"
    preview_path = heatmap_dir / "heatmap.preview"

    _n_r1 = sum(1 for k in file_kinds if k == "R1")
    _n_r2 = sum(1 for k in file_kinds if k == "R2")
    _n_un = sum(1 for k in file_kinds if k == "unknown")

    _parts = [
        f"**{meta['total_reads']:,}** reads · **{len(files)}** file(s) "
        f"({_n_r1} R1, {_n_r2} R2, {_n_un} unknown) · grid {size}×{size}"
    ]
    if not has_data:
        _parts.append("⚠️ `heatmap.data` missing — selection histogram and export unavailable.")
    if not has_preview:
        _parts.append("⚠️ `heatmap.preview` missing — read previews unavailable.")
    mo.md("  \n".join(_parts))
    return (
        counts, counts_r1, counts_r2, data_offsets, data_path,
        file_kinds, files, has_data, has_preview, meta, np,
        per_file_totals, preview_offsets, preview_path, size,
    )


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Mode toggle (Combined / Split) and tick spacing                       ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo):
    mode = mo.ui.radio(
        options=["Combined", "Split R1 vs R2"],
        value="Combined",
        label="View",
        inline=True,
    )
    tick_spacing = mo.ui.number(
        start=0, step=1, value=5,
        label="Tick spacing (0 = no labels)",
    )
    mo.hstack([mode, tick_spacing], justify="start", gap=2)
    return mode, tick_spacing


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Coordinate state — one per box (combined / r1 / r2)                   ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo):
    get_coords_combined, set_coords_combined = mo.state(
        {"x_lo": 0, "x_hi": 0, "y_lo": 0, "y_hi": 0}
    )
    get_coords_r1, set_coords_r1 = mo.state(
        {"x_lo": 0, "x_hi": 0, "y_lo": 0, "y_hi": 0}
    )
    get_coords_r2, set_coords_r2 = mo.state(
        {"x_lo": 0, "x_hi": 0, "y_lo": 0, "y_hi": 0}
    )
    return (
        get_coords_combined, get_coords_r1, get_coords_r2,
        set_coords_combined, set_coords_r1, set_coords_r2,
    )


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Helper for chart construction                                         ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _():
    def make_heatmap_chart(alt, pd, np, counts_arr, size, tick_spacing_value,
                           title, side, brush=None):
        """Build a single altair heatmap.
        If brush is None a new selection_interval is created.
        Pass a shared brush instance for linked mode so both charts use
        the exact same parameter — one brush, no duplicates, visual sync free."""
        ys, xs = np.nonzero(counts_arr)
        if len(xs) == 0:
            df = pd.DataFrame({"x": [0], "y": [0], "count": [0], "log_count": [0.0]})
        else:
            df = pd.DataFrame({
                "x": xs.astype(int),
                "y": ys.astype(int),
                "count": counts_arr[ys, xs].astype(int),
            })
            df["log_count"] = np.log1p(df["count"])

        n = int(tick_spacing_value or 0)
        if n <= 0:
            xax = alt.Axis(labels=False, ticks=False, title="x = T + C")
            yax = alt.Axis(labels=False, ticks=False, title="y = T + G")
        else:
            expr = f"datum.value % {n} === 0 ? datum.value : ''"
            xax = alt.Axis(labelExpr=expr, title="x = T + C")
            yax = alt.Axis(labelExpr=expr, title="y = T + G")

        if brush is None:
            brush = alt.selection_interval(encodings=["x", "y"])

        chart = (
            alt.Chart(df)
            .mark_rect()
            .encode(
                x=alt.X("x:O", axis=xax),
                y=alt.Y("y:O", sort="descending", axis=yax),
                color=alt.Color(
                    "log_count:Q",
                    scale=alt.Scale(scheme="viridis"),
                    title="log(count+1)",
                ),
                tooltip=["x", "y", "count"],
            )
            .add_params(brush)
            .properties(width=side, height=side, title=title)
        )
        return chart, brush

    return (make_heatmap_chart,)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Heatmap rendering — branches on mode                                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _():
    import altair as alt
    import pandas as pd
    return alt, pd


@app.cell(hide_code=True)
def _(alt, counts, make_heatmap_chart, mo, mode, np, pd, size, tick_spacing):
    if mode.value == "Combined":
        _side = min(800, max(450, size * 6))
        _chart, _ = make_heatmap_chart(
            alt, pd, np, counts, size, tick_spacing.value,
            "Brush to select — coordinates update in real time",
            _side,
        )
        heatmap_combined_ui = mo.ui.altair_chart(_chart)
        _display = heatmap_combined_ui
    else:
        heatmap_combined_ui = None
        _display = mo.md("")
    _display
    return (heatmap_combined_ui,)


@app.cell(hide_code=True)
def _(
    alt, counts_r1, counts_r2, get_coords_r1, get_coords_r2,
    link_toggle, make_heatmap_chart,
    mo, mode, np, pd, size, tick_spacing,
):
    if mode.value == "Split R1 vs R2":
        _side = min(440, max(300, size * 3))
        _linked = link_toggle is not None and link_toggle.value

        _c_r1_base, _ = make_heatmap_chart(
            alt, pd, np, counts_r1, size, tick_spacing.value, "R1", _side,
        )
        _c_r2_base, _ = make_heatmap_chart(
            alt, pd, np, counts_r2, size, tick_spacing.value, "R2", _side,
        )

        # Source DataFrames needed for apply_selection on layered charts.
        _ys1, _xs1 = np.nonzero(counts_r1)
        _ys2, _xs2 = np.nonzero(counts_r2)
        df_r1_src = pd.DataFrame({"x": _xs1.astype(int), "y": _ys1.astype(int)})
        df_r2_src = pd.DataFrame({"x": _xs2.astype(int), "y": _ys2.astype(int)})

        if _linked:
            # Draw an annotation rectangle on each chart showing the OTHER's
            # current selection. Vega-Lite cannot visually share a brush
            # across independent views, so we draw the rect explicitly.
            def _annotation(coords, s):
                _xlo, _xhi = coords["x_lo"], coords["x_hi"]
                _ylo, _yhi = coords["y_lo"], coords["y_hi"]
                # Only draw if the selection is non-degenerate.
                if _xhi <= _xlo and _yhi <= _ylo:
                    return None
                _d = pd.DataFrame([{
                    "x": _xlo, "x2": _xhi,
                    "y": _ylo, "y2": _yhi,
                }])
                return (
                    alt.Chart(_d)
                    .mark_rect(
                        fill="rgba(255,255,255,0.08)",
                        stroke="white",
                        strokeWidth=2,
                        strokeDash=[4, 2],
                    )
                    .encode(
                        x=alt.X("x:O"),
                        x2="x2:O",
                        y=alt.Y("y:O", sort="descending"),
                        y2="y2:O",
                    )
                    .properties(width=s, height=s)
                )

            _ann_r1 = _annotation(get_coords_r2(), _side)
            _ann_r2 = _annotation(get_coords_r1(), _side)

            _c_r1 = alt.layer(_c_r1_base, _ann_r1) if _ann_r1 is not None else _c_r1_base
            _c_r2 = alt.layer(_c_r2_base, _ann_r2) if _ann_r2 is not None else _c_r2_base
        else:
            _c_r1 = _c_r1_base
            _c_r2 = _c_r2_base
            df_r1_src = None
            df_r2_src = None

        heatmap_r1_ui = mo.ui.altair_chart(_c_r1)
        heatmap_r2_ui = mo.ui.altair_chart(_c_r2)
    else:
        df_r1_src = None
        df_r2_src = None
        heatmap_r1_ui = None
        heatmap_r2_ui = None

    df_linked = None  # kept for layout cell compat
    return df_linked, df_r1_src, df_r2_src, heatmap_r1_ui, heatmap_r2_ui


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ 🔗 Link toggle (split mode only)                                      ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo, mode):
    if mode.value == "Split R1 vs R2":
        link_toggle = mo.ui.checkbox(value=False, label="🔗 Link selections (R1 → R2)")
        _display = link_toggle
    else:
        link_toggle = None
        _display = mo.md("")
    _display
    return (link_toggle,)


# When link toggle goes False→True, snap R2's coords to match R1's.
# We track previous state with another mo.state to detect the rising edge.
@app.cell(hide_code=True)
def _(mo, mode):
    if mode.value == "Split R1 vs R2":
        get_link_prev, set_link_prev = mo.state(False)
    else:
        get_link_prev, set_link_prev = None, None
    return get_link_prev, set_link_prev


@app.cell(hide_code=True)
def _(get_coords_r1, get_link_prev, link_toggle, mode, set_coords_r2, set_link_prev):
    # Detect the False→True transition on link_toggle and snap R2 to R1.
    if mode.value == "Split R1 vs R2" and link_toggle is not None:
        _now = bool(link_toggle.value)
        _was = bool(get_link_prev())
        if _now and not _was:
            set_coords_r2(dict(get_coords_r1()))
        if _now != _was:
            set_link_prev(_now)
    return


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Brush reactors — one per heatmap                                      ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(heatmap_combined_ui, mode, set_coords_combined):
    if mode.value == "Combined" and heatmap_combined_ui is not None:
        _df = heatmap_combined_ui.value
        if _df is not None and len(_df) > 0:
            set_coords_combined({
                "x_lo": int(_df["x"].min()), "x_hi": int(_df["x"].max()),
                "y_lo": int(_df["y"].min()), "y_hi": int(_df["y"].max()),
            })
    return


@app.cell(hide_code=True)
def _(df_r1_src, heatmap_r1_ui, link_toggle, mode, set_coords_r1, set_coords_r2):
    _linked = link_toggle is not None and link_toggle.value
    if mode.value == "Split R1 vs R2" and heatmap_r1_ui is not None:
        if _linked and df_r1_src is not None:
            # Layered chart: apply_selection. On a fresh chart with no brush
            # this returns the FULL df, not None — guard with strict-subset check.
            _selected = heatmap_r1_ui.apply_selection(df_r1_src)
            _n = len(_selected) if hasattr(_selected, "__len__") else 0
            _ok = 0 < _n < len(df_r1_src)
        else:
            _selected = heatmap_r1_ui.value
            _ok = _selected is not None and hasattr(_selected, "__len__") and len(_selected) > 0
        if _ok:
            _new = {
                "x_lo": int(_selected["x"].min()), "x_hi": int(_selected["x"].max()),
                "y_lo": int(_selected["y"].min()), "y_hi": int(_selected["y"].max()),
            }
            set_coords_r1(_new)
            if _linked:
                set_coords_r2(dict(_new))
    return


@app.cell(hide_code=True)
def _(df_r2_src, heatmap_r2_ui, link_toggle, mode, set_coords_r1, set_coords_r2):
    _linked = link_toggle is not None and link_toggle.value
    if mode.value == "Split R1 vs R2" and heatmap_r2_ui is not None:
        if _linked and df_r2_src is not None:
            _selected = heatmap_r2_ui.apply_selection(df_r2_src)
            _n = len(_selected) if hasattr(_selected, "__len__") else 0
            _ok = 0 < _n < len(df_r2_src)
        else:
            _selected = heatmap_r2_ui.value
            _ok = _selected is not None and hasattr(_selected, "__len__") and len(_selected) > 0
        if _ok:
            _new = {
                "x_lo": int(_selected["x"].min()), "x_hi": int(_selected["x"].max()),
                "y_lo": int(_selected["y"].min()), "y_hi": int(_selected["y"].max()),
            }
            set_coords_r2(_new)
            if _linked:
                set_coords_r1(dict(_new))
    return


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Coord inputs — 2×2 grid, one box per active mode                      ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _():
    def coord_box(mo, label, c, s):
        """2×2 grid of coordinate inputs. Returns (xlo, xhi, ylo, yhi, layout)."""
        xlo = mo.ui.number(0, s, step=1, value=c["x_lo"], label=r"$x_{min}$")
        ylo = mo.ui.number(0, s, step=1, value=c["y_lo"], label=r"$y_{min}$")
        xhi = mo.ui.number(0, s, step=1, value=c["x_hi"], label=r"$x_{max}$")
        yhi = mo.ui.number(0, s, step=1, value=c["y_hi"], label=r"$y_{max}$")
        layout = mo.vstack([
            mo.md(f"**{label}**") if label else mo.md(""),
            mo.hstack([xlo, ylo], justify="start", gap=1),
            mo.hstack([xhi, yhi], justify="start", gap=1),
        ], gap=0.25)
        return xlo, xhi, ylo, yhi, layout
    return (coord_box,)


@app.cell(hide_code=True)
def _(coord_box, get_coords_combined, mo, mode, size):
    if mode.value == "Combined":
        x_lo_inp_c, x_hi_inp_c, y_lo_inp_c, y_hi_inp_c, _layout = coord_box(
            mo, "", get_coords_combined(), size - 1
        )
        _display = _layout
    else:
        x_lo_inp_c = x_hi_inp_c = y_lo_inp_c = y_hi_inp_c = None
        _display = mo.md("")
    _display
    return x_hi_inp_c, x_lo_inp_c, y_hi_inp_c, y_lo_inp_c


@app.cell(hide_code=True)
def _(coord_box, get_coords_r1, get_coords_r2, mo, mode, size):
    if mode.value == "Split R1 vs R2":
        x_lo_r1, x_hi_r1, y_lo_r1, y_hi_r1, layout_r1 = coord_box(
            mo, "R1", get_coords_r1(), size - 1
        )
        x_lo_r2, x_hi_r2, y_lo_r2, y_hi_r2, layout_r2 = coord_box(
            mo, "R2", get_coords_r2(), size - 1
        )
    else:
        x_lo_r1 = x_hi_r1 = y_lo_r1 = y_hi_r1 = None
        x_lo_r2 = x_hi_r2 = y_lo_r2 = y_hi_r2 = None
        layout_r1 = layout_r2 = None
    # Render is handled by the split layout cell.
    return (
        layout_r1, layout_r2,
        x_hi_r1, x_hi_r2, x_lo_r1, x_lo_r2,
        y_hi_r1, y_hi_r2, y_lo_r1, y_lo_r2,
    )


@app.cell(hide_code=True)
def _(
    heatmap_r1_ui, heatmap_r2_ui,
    layout_r1, layout_r2, mo, mode,
):
    # Unlinked and linked both use two separate charts now.
    if mode.value == "Split R1 vs R2":
        if heatmap_r1_ui is not None and heatmap_r2_ui is not None:
            _layout = mo.hstack([
                mo.vstack([heatmap_r1_ui, layout_r1], gap=0.25),
                mo.vstack([heatmap_r2_ui, layout_r2], gap=0.25),
            ], justify="start", gap=2)
        else:
            _layout = mo.md("")
    else:
        _layout = mo.md("")
    _layout
    return


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Active-kind toggle (split mode only)                                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo, mode):
    if mode.value == "Split R1 vs R2":
        active_kind_radio = mo.ui.radio(
            options=["R1", "R2"], value="R1",
            label="Filter table / export / histogram by",
            inline=True,
        )
        _display = active_kind_radio
    else:
        active_kind_radio = None
        _display = mo.md("")
    _display
    return (active_kind_radio,)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Active selection — resolves to single (xs/ys/kind) for downstream     ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(
    active_kind_radio, counts, counts_r1, counts_r2, mode, np, size,
    x_hi_inp_c, x_hi_r1, x_hi_r2, x_lo_inp_c, x_lo_r1, x_lo_r2,
    y_hi_inp_c, y_hi_r1, y_hi_r2, y_lo_inp_c, y_lo_r1, y_lo_r2,
):
    def _clamp(lo_inp, hi_inp, s):
        lo = max(0, min(int(lo_inp.value), s - 1))
        hi = max(lo, min(int(hi_inp.value), s - 1))
        return lo, hi

    if mode.value == "Combined":
        active_kind = "combined"
        x_lo, x_hi = _clamp(x_lo_inp_c, x_hi_inp_c, size)
        y_lo, y_hi = _clamp(y_lo_inp_c, y_hi_inp_c, size)
        # Pixels are non-zero in the combined view.
        _src = counts
    elif active_kind_radio is not None and active_kind_radio.value == "R1":
        active_kind = "R1"
        x_lo, x_hi = _clamp(x_lo_r1, x_hi_r1, size)
        y_lo, y_hi = _clamp(y_lo_r1, y_hi_r1, size)
        _src = counts_r1
    else:
        active_kind = "R2"
        x_lo, x_hi = _clamp(x_lo_r2, x_hi_r2, size)
        y_lo, y_hi = _clamp(y_lo_r2, y_hi_r2, size)
        _src = counts_r2

    _ys, _xs = np.nonzero(_src[y_lo:y_hi + 1, x_lo:x_hi + 1])
    _ys = (_ys + y_lo).tolist()
    _xs = (_xs + x_lo).tolist()
    pixel_set        = set(zip(_xs, _ys))
    selected_x_set   = set(_xs)
    selected_y_set   = set(_ys)
    n_selected_pixels = len(pixel_set)
    return (
        active_kind, n_selected_pixels, pixel_set,
        selected_x_set, selected_y_set,
        x_hi, x_lo, y_hi, y_lo,
    )


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Preview table                                                         ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(
    active_kind, decode_preview_row, file_kinds, files, has_preview,
    mo, n_selected_pixels, pd, pixel_set,
    preview_offsets, preview_path, read_row,
    selected_y_set, x_hi, x_lo, y_hi, y_lo,
):
    if not has_preview:
        preview_table = pd.DataFrame(columns=["file", "x", "y", "header", "seq", "qual"])
        _pmsg = mo.md(
            "*`heatmap.preview` not available.*"
            + (f"  {n_selected_pixels} pixel(s) selected." if n_selected_pixels else "")
        )
    elif n_selected_pixels == 0:
        preview_table = pd.DataFrame(columns=["file", "x", "y", "header", "seq", "qual"])
        _pmsg = mo.md("*Set coordinates or brush the heatmap to define a selection.*")
    else:
        _rows = []
        for _y in range(y_lo, y_hi + 1):
            if _y not in selected_y_set:
                continue
            for _e in decode_preview_row(read_row(preview_path, preview_offsets, _y)):
                if (_e["x"], _y) not in pixel_set:
                    continue
                # Filter by active kind in split mode.
                if active_kind in ("R1", "R2") and file_kinds[_e["file_id"]] != active_kind:
                    continue
                _rows.append({
                    "file": files[_e["file_id"]],
                    "x": _e["x"], "y": _y,
                    "header": _e["header"],
                    "seq": _e["seq"],
                    "qual": _e["qual"],
                })
        preview_table = pd.DataFrame(
            _rows, columns=["file", "x", "y", "header", "seq", "qual"]
        )
        _scope = "" if active_kind == "combined" else f" — filtered to **{active_kind}**"
        _pmsg = mo.md(
            f"**{len(preview_table)}** preview read(s) in "
            f"**{n_selected_pixels}** pixel(s){_scope}  "
            f"(x∈[{x_lo},{x_hi}], y∈[{y_lo},{y_hi}])."
        )
    _pmsg
    return (preview_table,)


@app.cell(hide_code=True)
def _(mo, preview_table):
    mo.ui.table(preview_table, page_size=20, selection=None)
    return


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Threads control                                                       ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo):
    import os as _os
    n_threads = mo.ui.number(
        start=1, stop=64, step=1,
        value=min(8, _os.cpu_count() or 4),
        label="Threads",
    )
    mo.hstack(
        [n_threads, mo.md("*used for export and histogram row reading*")],
        justify="start", gap=1,
    )
    return (n_threads,)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Export                                                                ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo):
    export_folder = mo.ui.text(
        value="selected_reads",
        label="Output folder:",
        full_width=False,
    )
    export_btn = mo.ui.run_button(label="Export all reads in selection to FASTQ")
    mo.hstack([export_folder, export_btn], justify="start", gap=1)
    return export_btn, export_folder


@app.cell(hide_code=True)
def _(
    active_kind, data_offsets, data_path, decode_data_row,
    export_btn, export_folder,
    file_kinds, files, has_data, heatmap_dir, mo,
    n_selected_pixels, n_threads, read_row,
    selected_x_set, selected_y_set,
    x_hi, x_lo, y_hi, y_lo,
):
    import shlex as _shlex
    import sys as _sys
    from concurrent.futures import ProcessPoolExecutor as _PPE, as_completed as _ac
    from pathlib import Path as _Path

    _sys.path.insert(0, str(heatmap_dir))
    from heatmap_workers import export_one as _export_one

    def _resolve(src):
        p = _Path(src)
        if p.is_absolute():
            return p if p.exists() else None
        if p.exists():
            return p
        c = heatmap_dir / p.name
        return c if c.exists() else None

    def _out_name(src_str):
        p = _Path(src_str)
        return p.stem if p.suffix == ".gz" else p.name

    if not export_btn.value:
        export_status = mo.md("*Make a selection and click Export.*")
    elif not has_data:
        _q = " ".join(_shlex.quote(f) for f in files)
        export_status = mo.md(
            f"**`heatmap.data` not available locally.**\n\n"
            f"Run on HPC:\n```bash\n"
            f"fastq_heatmap --corners {x_lo},{y_lo}:{x_hi},{y_hi} {_q}\n```"
        )
    elif n_selected_pixels == 0:
        export_status = mo.md("**No selection** — set coordinates first.")
    else:
        # Build (file_id → wanted set) from .data — only selected rows.
        # In split mode, restrict to files of the active kind.
        _wanted = {}
        with mo.status.spinner(title="Loading read coordinates…"):
            for _y in range(y_lo, y_hi + 1):
                if _y not in selected_y_set:
                    continue
                for _x, _fid, _rn in decode_data_row(read_row(data_path, data_offsets, _y)):
                    if _x not in selected_x_set:
                        continue
                    if active_kind in ("R1", "R2") and file_kinds[_fid] != active_kind:
                        continue
                    _wanted.setdefault(_fid, set()).add(_rn)

        _total_wanted = sum(len(s) for s in _wanted.values())

        _out_dir = _Path(export_folder.value or "selected_reads")
        if not _out_dir.is_absolute():
            _out_dir = heatmap_dir / _out_dir
        _out_dir.mkdir(parents=True, exist_ok=True)

        _tasks, _missing_src = [], []
        for _fid, _wset in _wanted.items():
            _src = files[_fid]
            _rp = _resolve(_src)
            if _rp is None:
                _missing_src.append(_src)
            else:
                _tasks.append((str(_rp), list(_wset), str(_out_dir / _out_name(str(_rp)))))

        if not _tasks:
            _q2 = " ".join(_shlex.quote(f) for f in files)
            export_status = mo.md(
                f"**No matching files accessible here.**\n\n"
                f"```bash\nfastq_heatmap --corners {x_lo},{y_lo}:{x_hi},{y_hi} {_q2}\n```\n\n"
                + "\n".join(f"- `{s}`" for s in _missing_src)
            )
        else:
            _scope = "" if active_kind == "combined" else f" — {active_kind} only"
            _results = []
            with mo.status.progress_bar(
                total=len(_tasks),
                title=f"Exporting {_total_wanted:,} reads — {n_threads.value} process(es){_scope}",
                show_rate=True,
                show_eta=True,
            ) as _bar:
                with _PPE(max_workers=n_threads.value) as _pool:
                    _futures = {
                        _pool.submit(_export_one, src, wlist, out): src
                        for src, wlist, out in _tasks
                    }
                    for _fut in _ac(_futures):
                        _name, _n = _fut.result()
                        _results.append((_name, _n))
                        _bar.update(increment=1)

            _written = sum(n for _, n in _results)
            _lines = [
                f"**Exported {_written:,} / {_total_wanted:,} reads → `{_out_dir}/`**"
            ]
            for _name, _n in sorted(_results):
                _lines.append(f"  - `{_name}`: {_n:,} reads")
            if _missing_src:
                _qm = " ".join(_shlex.quote(f) for f in _missing_src)
                _lines += [
                    "", "**Skipped (not found locally):**",
                    *[f"  - `{s}`" for s in _missing_src],
                    "",
                    f"```bash\nfastq_heatmap --corners {x_lo},{y_lo}:{x_hi},{y_hi} {_qm}\n```",
                ]
            export_status = mo.md("\n".join(_lines))

    export_status
    return (export_status,)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║ Histogram                                                             ║
# ╚═══════════════════════════════════════════════════════════════════════╝

@app.cell(hide_code=True)
def _(mo):
    mo.md("## Distribution across files")
    return


@app.cell(hide_code=True)
def _(mo):
    hist_mode = mo.ui.radio(
        options=["count", "percentage"],
        value="count",
        label="Y-axis",
        inline=True,
    )
    hist_btn = mo.ui.run_button(label="📊 Build histogram")
    mo.hstack([hist_mode, hist_btn], justify="start", gap=2)
    return hist_btn, hist_mode


@app.cell(hide_code=True)
def _(
    active_kind, alt, data_offsets, data_path, decode_data_row,
    file_kinds, files, has_data,
    hist_btn, hist_mode, mo,
    n_selected_pixels, n_threads, pd, per_file_totals,
    read_row, selected_x_set, selected_y_set,
    y_hi, y_lo,
):
    from pathlib import Path as _Path3
    from concurrent.futures import ThreadPoolExecutor as _HTPE, as_completed as _hac

    if not hist_btn.value:
        mo.stop(True, mo.md("*Click **📊 Build histogram** to compute.*"))

    # Decide which (file, count) pairs to display:
    # • combined + no selection → per_file_totals over all files
    # • combined + selection    → reads in selection per file (no kind filter)
    # • split    + no selection → per_file_totals over kind-matching files
    # • split    + selection    → reads in selection per kind-matching file
    if n_selected_pixels == 0:
        _per = list(per_file_totals)
    elif not has_data:
        mo.stop(True, mo.md(
            "*Per-file breakdown for a selection requires `heatmap.data`.*"
        ))
    else:
        def _count_row(hy):
            if hy not in selected_y_set:
                return None
            row_counts = {}
            for hx, hfid, _hrn in decode_data_row(
                read_row(data_path, data_offsets, hy)
            ):
                if hx in selected_x_set:
                    row_counts[hfid] = row_counts.get(hfid, 0) + 1
            return row_counts

        _per = [0] * len(files)
        _rows = list(range(y_lo, y_hi + 1))
        with mo.status.progress_bar(
            total=len(_rows),
            title=f"Reading {len(_rows)} rows — {n_threads.value} thread(s)",
            show_rate=True,
            show_eta=True,
        ) as _hbar:
            with _HTPE(max_workers=n_threads.value) as _pool:
                _futures = {_pool.submit(_count_row, hy): hy for hy in _rows}
                for _fut in _hac(_futures):
                    _rc = _fut.result()
                    if _rc:
                        for _fid, _cnt in _rc.items():
                            _per[_fid] += _cnt
                    _hbar.update(increment=1)

    # Keep only files with reads > 0 in scope. In split mode, also restrict to
    # the active kind.
    _hdf = pd.DataFrame({"file": files, "kind": file_kinds, "reads": _per})
    if active_kind in ("R1", "R2"):
        _hdf = _hdf[_hdf["kind"] == active_kind]
    _hdf = _hdf[_hdf["reads"] > 0].reset_index(drop=True)

    if len(_hdf) == 0:
        mo.stop(True, mo.md(
            f"*No files contributed reads to this selection"
            f"{' for ' + active_kind if active_kind != 'combined' else ''}.*"
        ))

    _hdf["short"] = _hdf["file"].apply(lambda p: _Path3(p).name)
    _htotal = int(_hdf["reads"].sum())

    if hist_mode.value == "percentage":
        _hdf["value"] = (_hdf["reads"] / _htotal * 100.0) if _htotal else 0.0
        _ytitle, _yfmt = "% of reads", ".2f"
    else:
        _hdf["value"] = _hdf["reads"].astype(float)
        _ytitle, _yfmt = "reads", ","

    _scope_label = "All reads" if n_selected_pixels == 0 else f"Selection ({n_selected_pixels} pixel(s))"
    _kind_label = "" if active_kind == "combined" else f" — {active_kind}"
    _htitle = f"{_scope_label}{_kind_label} — {_htotal:,} reads"

    mo.ui.altair_chart(
        alt.Chart(_hdf)
        .mark_bar()
        .encode(
            x=alt.X("short:N", title="file", sort="-y"),
            y=alt.Y("value:Q", title=_ytitle, axis=alt.Axis(format=_yfmt)),
            tooltip=[
                alt.Tooltip("file:N", title="file"),
                alt.Tooltip("kind:N", title="kind"),
                alt.Tooltip("reads:Q", title="reads", format=","),
                alt.Tooltip("value:Q", title=_ytitle, format=_yfmt),
            ],
        )
        .properties(
            width=min(1000, max(300, 60 * len(_hdf))),
            height=300,
            title=_htitle,
        )
    )
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


if __name__ == "__main__":
    app.run()