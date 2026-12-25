# Estimating personality from a facial photo: web app

An interactive, in-browser version of the experimental Python script from
[Estimating-personality-from-a-facial-photo](https://github.com/lstehlik2809/Estimating-personality-from-a-facial-photo).

Upload a photo or take one with your camera. The app compares the face with composite faces that average
people high and low in each Big Five trait, from
[Little & Perrett (2007)](https://bpspsychub.onlinelibrary.wiley.com/doi/10.1348/000712606X109648), and reports
which composite of each pair the face is closer to, together with the signed difference in cosine similarity (high minus low). The first view shows the automatic crop of the
[public test photo](https://github.com/lstehlik2809/Estimating-personality-from-a-facial-photo/tree/main/photo).
Switch between reference sets without downloading the model. Choose **Try your own photo** for local inference.
Clearing a photo stops the camera, clears the input canvases and returns to the example.

**Caveat: This app is intended strictly for experimental and educational purposes. It does not provide a valid,
reliable, or scientifically endorsed method for inferring personality traits from facial images. Personality is a
complex, multi-dimensional construct that cannot be accurately assessed from appearance alone. Any apparent
patterns or outputs should be interpreted as illustrative artifacts of the dataset and method, not as diagnostic
or predictive insights. Use responsibly and with critical awareness of ethical and scientific limitations.**

The composites are also a narrow reference group. In Little & Perrett (2007), each one averages just 15 faces of
students around 20 years old (68 men and 123 women were photographed) who, judging by the images, look white; the
paper does not report ethnicity. The further a face is from that group, the less the comparison means.

## How it works

Everything runs in the browser; the photo never leaves the device.

1. Uploading or capturing a photo runs MediaPipe BlazeFace and displays **Auto** immediately.
   Drag the white frame or resize it by a corner to switch to **My crop**. Arrow keys move it,
   Shift + arrows resize it, and **Reset to Auto** restores the original frame. When detection
   fails, frame the face manually. The app checks for a face before running the comparison.
   Both the frame and preview use the same eye alignment as the model. Non-square frames
   are padded to fit the input. The dashed line marks the inner crop when selected.
   **Tighter** trims 5% from each edge of either frame automatically. **Both** compares
   the two versions to see how sensitive the result is to framing. Only selected crops are embedded.
2. FaceNet-512, the model the original script uses through DeepFace, converted to ONNX and run with ONNX Runtime Web, turns the crop into a 512-number embedding.
3. Each reference composite uses the standard crop. Cosine similarities are compared
   within each pair. The sign indicates the closer reference. A zero is a tie. Emotional stability reverses neuroticism.

The example contains the two 160 × 160 model inputs and precomputed similarities in `js/example.js`,
generated in Chrome with the same model and preprocessing as the live comparison. It contains no embedding.
For the male set the standard gaps are −0.031, +0.067, −0.100, +0.085 and −0.065 in display order.
Upload the original test file without manual cropping to reproduce the comparison. Image decoding and
resizing can vary slightly across browsers. Run `node --test tests/comparison.test.mjs` to check the calculations.

## Differences from the Python script

- The script uses DeepFace's default OpenCV face detector; the app uses MediaPipe, with a crop sized to match
  the OpenCV boxes. Similarities therefore differ a little from the script's output. On the sample photo from the original repo, all
  five verdicts are the same and the similarity gaps are of similar size.
- Model weights are stored in half precision to halve the download (see `tools/convert_model.py`).

## Run locally

```bash
python -m http.server 8765
```

Then open http://localhost:8765. Camera capture needs `localhost` or HTTPS.

## Files

- `index.html`, `css/`, `js/`: the app
- `images/`: composite faces and the two example crops from the original project
- `models/`: FaceNet-512 (ONNX) and the face detector
- `tools/convert_model.py`: recreates `models/facenet512.onnx` from DeepFace's weights
