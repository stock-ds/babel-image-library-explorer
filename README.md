# The Image Library of Babel — GPU Explorer

A fun, GPU-accelerated tribute to Borges' *Library of Babel*, for images instead of books.

The **Image Library of Babel** is the theoretical library of *every possible* 128×128 RGB image — every photo ever taken, every one never taken, your face, my face, and roughly 10^118,370 frames of pure static in between. Formally it contains **256^49152 ≈ 10^118,370** images (49,152 bytes per image, 256 possible values each).

You can shrink the canvas with `--size` (e.g. `--size 16` for a 16×16 library) to make runs dramatically faster and addresses much smaller — a fun way to actually *watch* the numbers change.

This project lets you:

- 🎲 **`mine`** — churn through *millions* of random volumes on your GPU, score each on how "random" it looks, and keep the top-5 **least** random images found.
- 📍 **`locate`** — upload your own 128×128 image and instantly find its **exact address** in the Library.
- 📖 **`fetch`** — walk to any address and retrieve the image shelved there, proving it was in the Library all along.

![A "least random" image found after 6 million random draws — still, unmistakably, noise.](docs/sample_least_random.png)

> The champion above scored **0.7469** for randomness (0 = flat color, 1 = pure noise) after sifting ~6 million images. It's still noise. That's the whole point: almost everything on the shelves is gibberish.

## The trick behind it

Searching the Library is hopeless, but **addressing** it is trivial — because *every image is its own address*.

An image's 49,152 bytes, read as a single base-256 number, form a 118,369-digit integer. That integer **is** its shelf location. So `locate` doesn't search at all — it just reinterprets your pixels as a number (in ~20 microseconds), and `fetch` reverses the process byte-for-byte. Random `mine`-ing, by contrast, would need ~10^118,370 draws to find any specific image.

## Try it in 10 seconds (no GPU needed)

The [`examples/`](examples/) folder has ready-made images and their Library addresses. Pull a real picture straight out of the Library:

```bash
python babel_gpu.py fetch examples/heart_16.babel.txt --out heart.png
```

Out comes a heart — proof that meaningful images are in there; you just can't find them by chance. See [examples/README.md](examples/README.md) for more.

## Requirements

- **NVIDIA GPU with CUDA** (developed on an RTX 5070 / Blackwell, CUDA 13). `mine` requires CUDA; `locate` and `fetch` run fine on CPU.
- **Python 3.9+**
- **PyTorch** (CUDA build) and **Pillow**

## Install

Install the CUDA build of PyTorch matching your setup — **not** the default PyPI wheel, which is CPU-only:

```bash
# CUDA 13 (RTX 50-series). For other versions see https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install pillow
```

Verify the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Usage

### Mine the Library (random GPU expedition)

```bash
python babel_gpu.py mine --seconds 60
```

Generates random images in batches directly on the GPU, scores each, and saves the 5 least-random finds to `found_images/` — each as a PNG (score in the filename) plus a `.babel.txt` holding its full Library address.

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--seconds` | `60` | How long to explore |
| `--size` | `128` | Canvas size — `N` for `N×N`, or `WxH` (e.g. `16`, `32x24`) |
| `--batch` | `4096` | Images generated per GPU batch (tune for your VRAM) |
| `--out` | `found_images` | Output directory |

On an RTX 5070 this sustains **~99,000 images/sec** at 128×128 (~6M/minute) — and **~4.7 million images/sec** at 16×16, where the whole library is a mere 10^1,850 images.

```bash
python babel_gpu.py mine --seconds 60 --size 16   # a tiny, fast 16x16 library
```

### Locate your own image

```bash
python babel_gpu.py locate my_image.png              # must be exactly 128x128
python babel_gpu.py locate my_photo.jpg --resize     # resize anything to 128x128 first
python babel_gpu.py locate tiny.png --size 16        # locate in a 16x16 library
```

Writes `my_image.babel.txt` — the exact address of your image in the Library. The file carries a small header (e.g. `# babel 128x128x3`) so `fetch` always knows the canvas size.

### Fetch an image from an address

```bash
python babel_gpu.py fetch my_image.babel.txt --out recovered.png
```

Reconstructs the image at that address, byte-for-byte identical to the original.

## The randomness score

Each image gets a score in roughly `[0, 1]`, computed on the GPU:

- **0.0** — a flat, single-color image (maximum order)
- **1.0** — statistically indistinguishable from noise

It's the average of two terms:

1. **Global structure** — Shannon entropy of the image's 256-bin pixel histogram (a whole batch at once via an offset `bincount`).
2. **Local structure** — mean absolute difference between neighboring pixels (how "smooth" the image is).

Truly uniform noise sits near ~0.748, so the "least random" winners beat that only by tiny statistical flukes — exactly what you'd expect when fishing structured images out of an ocean of static.

## A note on scale

At ~99k images/sec, a complete sweep of the Library would take about **10^118,357 years**. The universe is roughly 10^10 years old. You will not find a cat photo by mining. But you *can* address one instantly. 🐈

## License

Released into the **public domain** under [The Unlicense](LICENSE) — no copyright, no attribution required. Do whatever you like with it.
