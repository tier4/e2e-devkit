"""Lay pictures or video clips out in a grid, each with its label, under header lines.

Example:
  t4e2e tile --panel recorded=recorded.mp4 --panel model-a=a.mp4 --panel model-b=b.mp4 \\
    --columns 3 --cell-width 600 --cell-height 600 --header "Lane change, scene 12" \\
    --highlight model-b --start-offset -5 --output compared.mp4

Each --panel is LABEL=PATH, all of them .png pictures or all .mp4 clips. They fill the rows left to
right in the order given, each fitted into its cell with its aspect ratio kept, and the last row
is filled up with empty cells. --highlight outlines one panel. --header lines are wrapped to the
grid's width. Pictures give a .png --output; clips give an .mp4 --output whose header ends with the
time, counted from --start-offset seconds at the clips' first frame. A shorter clip holds its last
frame, and the video is as long as the longest clip.
"""

from __future__ import annotations

import argparse
from io import BytesIO

from e2e_devkit.cli.options import fail, output_path, parse_named_paths
from e2e_devkit.common.artifact_io import write_bytes_atomic

#: The outline of the --highlight panel.
HIGHLIGHT = "#f59f00"
HIGHLIGHT_PX = 6
#: The colour around a picture or clip that does not fill its cell.
LETTERBOX = "#000000"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--panel", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--columns", type=int, required=True)
    parser.add_argument("--cell-width", type=int, required=True, help="pixels")
    parser.add_argument("--cell-height", type=int, required=True, help="pixels")
    parser.add_argument(
        "--header", action="append", default=[], help="a header line; the first one is bold"
    )
    parser.add_argument("--highlight", metavar="LABEL", help="the panel to outline")
    parser.add_argument(
        "--start-offset",
        type=float,
        default=0.0,
        help="clips only: the time shown at their first frame, in seconds",
    )
    parser.add_argument("--output", type=output_path, required=True, help=".png or .mp4")


def run(args: argparse.Namespace) -> int:
    from PIL import Image

    from e2e_devkit.viz.render.grid import PAGE_MARGIN, Cell, Text, grid, grid_video, wrap_text
    from e2e_devkit.viz.render.style import Fill, Pen

    panels = parse_named_paths(args.panel, "--panel")
    kinds = {path.suffix.lower() for path in panels.values()}
    if len(kinds) != 1 or kinds - {".png", ".mp4"}:
        fail(f"--panel paths must be all .png or all .mp4, got {sorted(kinds)}")
    (kind,) = kinds
    if args.output.suffix.lower() != kind:
        fail(f"--output must end in {kind}, as the panels do")
    if args.columns < 1 or args.cell_width < 1 or args.cell_height < 1:
        fail("--columns, --cell-width and --cell-height must be at least 1")
    if args.highlight is not None and args.highlight not in panels:
        fail(f"--highlight {args.highlight!r} is not a --panel label")
    if kind == ".png" and args.start_offset != 0.0:
        fail("--start-offset is for clips: the panels are pictures")
    for path in panels.values():
        if not path.is_file():
            fail(f"--panel {path} does not exist")
    columns = min(args.columns, len(panels))
    room = columns * args.cell_width - 2 * PAGE_MARGIN
    header = [
        wrapped
        for index, line in enumerate(args.header)
        for wrapped in wrap_text(Text(line, 20 if index == 0 else 16, bold=index == 0), room)
    ]
    cells = []
    for label, path in panels.items():
        cells.append(
            Cell(
                image=Image.open(path).convert("RGB") if kind == ".png" else None,
                clip=path if kind == ".mp4" else None,
                fill=LETTERBOX,
                label=Text(label, 16, "#ffffff", bold=True, box=Fill("#263238", 0.85)),
                outline=Pen(HIGHLIGHT, HIGHLIGHT_PX) if label == args.highlight else None,
            )
        )
    cells += [Cell(fill=LETTERBOX)] * (-len(cells) % columns)
    rows = [cells[start : start + columns] for start in range(0, len(cells), columns)]
    widths, heights = [args.cell_width] * columns, [args.cell_height] * len(rows)
    try:
        if kind == ".png":
            buffer = BytesIO()
            grid(rows, widths, heights, header=header).save(buffer, format="PNG")
            write_bytes_atomic(args.output, buffer.getvalue())
        else:
            start = args.start_offset
            args.output.parent.mkdir(parents=True, exist_ok=True)
            grid_video(
                args.output,
                rows,
                widths,
                heights,
                header=lambda seconds: [*header, Text(f"t = {start + seconds:+.1f} s", 16)],
            )
    except (ValueError, FileNotFoundError) as problem:
        fail(str(problem))
    print(args.output)
    return 0
