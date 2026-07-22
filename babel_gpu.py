"""
The Image Library of Babel — GPU explorer
=========================================

The Library contains every possible image of a given size. At the default
128x128 RGB (256 values per channel) that's 256^49152 ~ 10^118371 images.
You can shrink the canvas with --size (e.g. --size 16 for a 16x16 library)
to make runs faster and addresses smaller. This script:

  mine    Churn through random volumes on the GPU for N seconds, score each
          image on "randomness", and save the top-5 LEAST random ones found.
  locate  Upload your own image and find its EXACT location (address) in the
          Library. (Spoiler: every image is its own address.)
  fetch   Walk to a given address and retrieve the image stored there,
          proving it was in the Library all along.

Usage:
  python babel_gpu.py mine   [--seconds 60] [--size 128] [--batch 4096] [--out found_images]
  python babel_gpu.py locate my_image.png [--size 128] [--resize]
  python babel_gpu.py fetch  my_image.babel.txt [--out fetched.png]

--size accepts a single number for a square canvas (e.g. 16 -> 16x16) or
WxH (e.g. 32x24). Channels are always 3 (RGB).
"""

import argparse
import heapq
import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image

# Library addresses can have >100,000 decimal digits; lift Python's int->str cap.
sys.set_int_max_str_digits(0)

C = 3  # RGB, always

# Expected stats for a uniformly random image, used to normalize the score.
# E|X - Y| for two independent uniform bytes -> ~85.33 (255/3 * ... ≈ 85).
RAND_ABS_DIFF = 2 * 255 / 3  # ~85.0


# ---------------------------------------------------------------------------
# Size handling
# ---------------------------------------------------------------------------

def parse_size(s: str):
    """'16' -> (16, 16); '32x24' -> (h=24, w=32). Returns (H, W)."""
    s = s.lower().replace(" ", "")
    if "x" in s:
        parts = s.split("x")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError("size must be N or WxH, e.g. 16 or 32x24")
        w, h = int(parts[0]), int(parts[1])
    else:
        w = h = int(s)
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("size dimensions must be positive")
    return h, w


def library_stats(h: int, w: int):
    n_pixels = h * w * C
    log10_library = n_pixels * math.log10(256)
    return n_pixels, log10_library


# ---------------------------------------------------------------------------
# Randomness score (lower = less random = more structured)
# ---------------------------------------------------------------------------

def randomness_score(imgs: torch.Tensor) -> torch.Tensor:
    """imgs: (B, H, W, C) uint8 on GPU -> (B,) float score in ~[0, 1].

    0.0 = a flat single-color image (maximum order)
    1.0 = statistically indistinguishable from noise
    Combines global structure (histogram entropy) with local structure
    (how different neighboring pixels are).
    """
    B = imgs.shape[0]
    flat = imgs.view(B, -1)
    n_pixels = flat.shape[1]
    # A histogram of P samples over 256 bins can't exceed log2(min(P, 256)) bits.
    max_entropy = min(8.0, math.log2(n_pixels))

    # Batched 256-bin histogram entropy via offset bincount
    offsets = torch.arange(B, device=imgs.device, dtype=torch.long).unsqueeze(1) * 256
    hist = torch.bincount((flat.long() + offsets).view(-1), minlength=B * 256)
    p = hist.view(B, 256).float() / n_pixels
    entropy = -(p * torch.log2(p.clamp_min(1e-12))).sum(dim=1)  # bits

    # Local smoothness: mean abs difference between horizontal/vertical neighbors
    f = imgs.to(torch.float16)
    local_terms = []
    if imgs.shape[2] > 1:  # width > 1 -> horizontal neighbors exist
        local_terms.append((f[:, :, 1:, :] - f[:, :, :-1, :]).abs().float().mean(dim=(1, 2, 3)))
    if imgs.shape[1] > 1:  # height > 1 -> vertical neighbors exist
        local_terms.append((f[:, 1:, :, :] - f[:, :-1, :, :]).abs().float().mean(dim=(1, 2, 3)))
    if local_terms:
        local = torch.stack(local_terms).mean(dim=0)
    else:
        local = torch.zeros(B, device=imgs.device)  # 1x1 image: no neighbors

    return 0.5 * (entropy / max_entropy) + 0.5 * (local / RAND_ABS_DIFF)


# ---------------------------------------------------------------------------
# Library addressing: an image IS a number in base 256 with n_pixels digits
# ---------------------------------------------------------------------------

def image_to_address(img_bytes: bytes) -> int:
    return int.from_bytes(img_bytes, "big")


def address_to_image(address: int, n_pixels: int) -> bytes:
    return address.to_bytes(n_pixels, "big")


def write_address_file(path: Path, address: int, h: int, w: int):
    """Self-describing address file: a header line + the hex digits."""
    path.write_text(f"# babel {w}x{h}x{C}\n{format(address, 'x')}\n")


def read_address_file(path: Path):
    """Returns (address, h, w). Falls back to 128x128 for headerless files."""
    h = w = None
    hex_parts = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            token = line.split()[-1]  # e.g. "128x128x3"
            dims = token.split("x")
            w, h = int(dims[0]), int(dims[1])
        else:
            hex_parts.append(line)
    if h is None:
        h = w = 128  # legacy headerless files
    return int("".join(hex_parts), 16), h, w


def whimsical_location(address: int) -> str:
    """Decompose the address into Borges-style library coordinates."""
    n, page = divmod(address, 410)
    n, volume = divmod(n, 32)
    n, shelf = divmod(n, 5)
    hexagon, wall = divmod(n, 6)
    hex_name = format(hexagon, "x")
    if len(hex_name) > 24:
        hex_name = f"{hex_name[:12]}...{hex_name[-12:]} ({len(hex_name)} hex digits)"
    return (f"Hexagon {hex_name}, wall {wall + 1}, shelf {shelf + 1}, "
            f"volume {volume + 1}, page {page + 1}")


# ---------------------------------------------------------------------------
# mine: random exploration on the GPU
# ---------------------------------------------------------------------------

def cmd_mine(args):
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available — install a CUDA build of PyTorch "
                 "(pip install torch --index-url https://download.pytorch.org/whl/cu130)")
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(dev)
    H, W = args.size
    n_pixels, log10_library = library_stats(H, W)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Canvas: {W}x{H}x{C}. The Library contains 256^{n_pixels} "
          f"≈ 10^{log10_library:,.0f} images.")
    print(f"Exploring at random on {gpu} for {args.seconds}s "
          f"(batch={args.batch})...\n")

    # Global top-5 least random: min-heap keyed on -score, so the WORST kept
    # image sits at the root and is the first to be evicted.
    heap = []
    counter = 0
    total = 0
    gen = torch.Generator(device=dev)
    gen.seed()

    t0 = time.perf_counter()
    last_report = t0
    while True:
        imgs = torch.randint(0, 256, (args.batch, H, W, C),
                             dtype=torch.uint8, device=dev, generator=gen)
        scores = randomness_score(imgs)

        k = min(5, args.batch)
        best_scores, best_idx = torch.topk(scores, k, largest=False)
        best_scores = best_scores.cpu()
        best_imgs = imgs[best_idx].cpu()

        for s, im in zip(best_scores.tolist(), best_imgs):
            if len(heap) < 5:
                heapq.heappush(heap, (-s, counter, im))
            elif -s > heap[0][0]:
                heapq.heapreplace(heap, (-s, counter, im))
            counter += 1

        total += args.batch
        now = time.perf_counter()
        if now - last_report >= 5:
            rate = total / (now - t0)
            frac_exp = math.log10(total) - log10_library
            best = -heap[0][0] if len(heap) == 5 else min(-h[0] for h in heap)
            print(f"  {total:>14,} images | {rate:>12,.0f} img/s | "
                  f"best score {best:.6f} | library explored: 10^{frac_exp:,.0f} %")
            last_report = now
        if now - t0 >= args.seconds:
            break

    elapsed = time.perf_counter() - t0
    rate = total / elapsed
    print(f"\nDone: {total:,} images in {elapsed:.1f}s ({rate:,.0f} img/s).")

    years_exp = log10_library - math.log10(rate) - math.log10(86400 * 365.25)
    print(f"At this rate, a full sweep of the Library takes ~10^{years_exp:,.0f} years.")
    print("(The universe is ~10^10 years old. Keep at it.)\n")

    results = sorted(((-neg, im) for neg, _, im in heap), key=lambda x: x[0])
    print(f"Top {len(results)} LEAST random images (score: 0=flat color, 1=pure noise):")
    for rank, (score, im) in enumerate(results, start=1):
        arr = im.numpy()
        img = Image.fromarray(arr, mode="RGB")
        stem = f"rank{rank}_score{score:.6f}"
        png_path = out_dir / f"{stem}.png"
        img.save(png_path)

        address = image_to_address(arr.tobytes())
        addr_path = out_dir / f"{stem}.babel.txt"
        write_address_file(addr_path, address, H, W)

        print(f"  #{rank}  score={score:.6f}  -> {png_path.name} "
              f"(+ its Library address in {addr_path.name})")
        print(f"       shelved at: {whimsical_location(address)}")

    print(f"\nSaved to {out_dir.resolve()}")
    print("Honesty note: uniformly random images are all nearly identical noise —")
    print("the 'least random' ones win by microscopic statistical flukes. That IS the")
    print("Library of Babel experience: almost everything on the shelves is gibberish.")


# ---------------------------------------------------------------------------
# locate: find the exact address of an uploaded image
# ---------------------------------------------------------------------------

def cmd_locate(args):
    H, W = args.size
    n_pixels, log10_library = library_stats(H, W)
    path = Path(args.image)
    img = Image.open(path).convert("RGB")
    if img.size != (W, H):
        if args.resize:
            img = img.resize((W, H), Image.LANCZOS)
            print(f"Resized {path.name} to {W}x{H}.")
        else:
            sys.exit(f"{path.name} is {img.size[0]}x{img.size[1]}, not {W}x{H}. "
                     f"Pass --resize (and/or --size) to fit it first.")

    data = img.tobytes()
    t0 = time.perf_counter()
    address = image_to_address(data)
    dt = time.perf_counter() - t0

    n_digits = len(str(address))
    addr_path = path.with_suffix(".babel.txt")
    write_address_file(addr_path, address, H, W)

    print(f"\nFound it! Your {W}x{H} image is in the Library. "
          f"(Search time: {dt * 1e6:.0f} µs —")
    print(f"random search would have averaged ~10^{log10_library - math.log10(2):,.0f} attempts.)")
    print(f"\nIts address is a {n_digits:,}-digit number, saved to: {addr_path}")
    print(f"Location: {whimsical_location(address)}")
    print(f"\nVerify with:  python {Path(sys.argv[0]).name} fetch \"{addr_path}\"")


# ---------------------------------------------------------------------------
# fetch: retrieve the image stored at an address
# ---------------------------------------------------------------------------

def cmd_fetch(args):
    addr_path = Path(args.address)
    address, h, w = read_address_file(addr_path)
    if args.size is not None:  # explicit override
        h, w = args.size
    n_pixels, _ = library_stats(h, w)
    if address >= 256 ** n_pixels:
        sys.exit(f"That address is beyond the last shelf of the {w}x{h} Library. "
                 f"(Wrong --size? The file's header says {w}x{h}.)")

    data = address_to_image(address, n_pixels)
    img = Image.frombytes("RGB", (w, h), data)
    out = Path(args.out) if args.out else addr_path.with_suffix(".fetched.png")
    img.save(out)
    print(f"Retrieved the {w}x{h} volume at {whimsical_location(address)}")
    print(f"Image saved to: {out}")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mine", help="randomly explore the Library on the GPU")
    m.add_argument("--seconds", type=float, default=60)
    m.add_argument("--size", type=parse_size, default="128",
                   help="canvas size: N for NxN, or WxH (default 128)")
    m.add_argument("--batch", type=int, default=4096)
    m.add_argument("--out", default="found_images")
    m.set_defaults(func=cmd_mine)

    l = sub.add_parser("locate", help="find the exact address of your own image")
    l.add_argument("image")
    l.add_argument("--size", type=parse_size, default="128",
                   help="expected/target canvas size (default 128)")
    l.add_argument("--resize", action="store_true",
                   help="resize the image to the canvas size instead of erroring")
    l.set_defaults(func=cmd_locate)

    f = sub.add_parser("fetch", help="retrieve the image at a given address")
    f.add_argument("address", help="path to a .babel.txt address file")
    f.add_argument("--size", type=parse_size, default=None,
                   help="override the size (normally read from the file header)")
    f.add_argument("--out", default=None)
    f.set_defaults(func=cmd_fetch)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
