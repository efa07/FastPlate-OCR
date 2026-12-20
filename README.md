# FastPlate OCR web demo

Use a close crop of one license plate. This app does not locate plates in full vehicle photos.

## Install and run

Use Python 3.12 with venv, Git and an internet connection for the initial installation.

```sh
./setup.sh
.venv/bin/python server.py
```

The script clones [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) into `upstream/`, builds and installs the package with the CPU ONNX runtime, downloads the global CCT-S v2 model and prints its prediction for the first sample. Subsequent runs only require the server command.

Open http://127.0.0.1:8000 and select a sample or drop an image. To change ports, set the PORT environment variable. The page shows the active engine below the samples. The server accepts JPEG, PNG and WebP files up to 10 MiB and 20 megapixels. It removes temporary images after recognition.

To skip Amharic text along an edge, open **Adjust reading area** and move the sliders until only the desired characters are highlighted. The server crops before recognition. Settings persist until reset or page reload. This is a manual crop and cannot distinguish scripts mixed within the selected area.

## Offline fallback and tests

When the Python package is absent, the server can use the Tesseract executable with English language data and Pillow. This fallback assumes a single line of Latin letters and digits. Its results may differ from FastPlateOCR.

Run `.venv/bin/python -m unittest` to test the HTTP handlers in memory. The adapter test mocks the model. The sample test uses real Tesseract when installed.

## Automatic edge trimming

Auto-trim is enabled by default with OpenCV and NumPy installed. It finds a single row of 4–10 similarly sized, aligned characters on light or dark plates, even without a flag. A green outline marks the area passed to OCR. Smaller edge labels, including Amharic text and regional identifiers, can fall outside this area. The serial alone may match multiple vehicles.

Selection uses character size and alignment. It cannot reliably separate scripts of similar size within the same row. If there is no clear row, the server reads the full plate and masks a detected Ethiopian flag when possible. Check the preview and adjust the crop or draw boxes if necessary.

Disable automatic selection with the checkbox or pass `auto=0` to `/api/read`. A manual crop or symbol box overrides automatic processing. Faded flags, unusual layouts and other logos may require manual selection.

## Manual masks

Drag over a flag, seal or other symbol in the preview. Leave a small margin of plain background around it and avoid covering letters or digits. The server fills each box using the median color of its surrounding border before cropping and running OCR again. Use Undo or Clear boxes to correct a selection.

Up to eight boxes are supported. Enable **Reuse boxes on the next image** for matching layouts. Boxes use relative positions and stay active until cleared or the page reloads. Check alignment when the angle or framing changes. This feature requires manual selection.
