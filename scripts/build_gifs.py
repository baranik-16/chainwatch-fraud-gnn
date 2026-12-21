"""Stitch captured Playwright PNG sequences into lightweight animated GIFs in docs/screenshots/."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from chainwatch.utils.config import get_project_root


def build_gif(frame_dir: Path, out_gif: Path, duration_ms: list[int], width: int = 960) -> None:
    pngs = sorted(frame_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No frames found in {frame_dir}")

    frames: list[Image.Image] = []
    for p in pngs:
        im = Image.open(p).convert("RGB")
        h = int(im.height * (width / im.width))
        im_resized = im.resize((width, h), Image.Resampling.LANCZOS)
        frames.append(im_resized.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    durs = duration_ms if len(duration_ms) == len(frames) else [duration_ms[0]] * len(frames)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durs,
        loop=0,
        optimize=True,
    )
    print(f"[GIF] Saved {out_gif.name} ({out_gif.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")


def main() -> None:
    root = get_project_root()
    frames_root = root / "tmp" / "gif_frames"
    out_dir = root / "docs" / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dark mode wipe GIF: hold light -> fast wipe frames -> hold dark
    wipe_pngs = sorted((frames_root / "wipe").glob("frame_*.png"))
    wipe_durs = [550, 350] + [110] * max(0, len(wipe_pngs) - 4) + [650, 900]
    build_gif(frames_root / "wipe", out_dir / "dark_mode_wipe.gif", wipe_durs, width=960)

    # Node investigation flow GIF: deliberate pacing so each transition reads crisply
    flow_pngs = sorted((frames_root / "flow").glob("frame_*.png"))
    flow_durs = [700] * len(flow_pngs)
    if len(flow_durs) >= 10:
        flow_durs[0] = 800
        flow_durs[2] = 450
        flow_durs[4] = 600
        flow_durs[7] = 1000
        flow_durs[-1] = 1200
    build_gif(frames_root / "flow", out_dir / "node_investigation_flow.gif", flow_durs, width=960)


if __name__ == "__main__":
    main()
