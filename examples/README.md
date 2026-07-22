# Examples

Ready-made images and their Library addresses so you can try every mode
immediately — `fetch` and `locate` need **no GPU**, so these work anywhere.

| File | Size | What it shows |
|------|------|---------------|
| `logo_128.png` | 128×128 | A hand-made image to `locate` at the default size |
| `logo_128.babel.txt` | — | Its exact Library address (a ~118,369-digit number) |
| `heart_16.png` | 16×16 | A recognizable image, for the `--size 16` library |
| `heart_16.babel.txt` | — | Its address (only ~1,846 digits) |

Each `.babel.txt` starts with a header like `# babel 16x16x3`, so `fetch`
knows the canvas size automatically.

## Try it

**Fetch a real picture straight out of "the Library" (no GPU needed):**

```bash
python ../babel_gpu.py fetch heart_16.babel.txt --out heart.png
```

Out comes the exact heart — proof that meaningful images really are in there,
you just can't stumble onto them at random.

**Locate an image (find its address):**

```bash
python ../babel_gpu.py locate logo_128.png              # 128x128
python ../babel_gpu.py locate heart_16.png --size 16    # 16x16
```

This rewrites the matching `.babel.txt`. It's instant — the pixels *are* the
address.

**Round-trip your own image:**

```bash
python ../babel_gpu.py locate my_photo.jpg --resize          # -> my_photo.babel.txt
python ../babel_gpu.py fetch  my_photo.babel.txt --out back.png
```

`back.png` is byte-for-byte identical to the resized input.

> Tip: the two `.babel.txt` files here are the smallest interesting thing in
> the repo to open in a text editor — `heart_16.babel.txt` is a single 1,846-digit
> number that *is* a picture of a heart.
