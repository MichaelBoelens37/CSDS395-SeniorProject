# Face detection smoke test

This standalone webcam test uses MTCNN, the face detector included with
`facenet-pytorch`. It draws a box and confidence score around detected faces.
It checks whether a face is present; it does not identify or verify a person,
and it does not use YOLO.

From PowerShell in the repository root:

```powershell
cd personDetect
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python facenet_webcam.py
```

Press `Q` or `Esc` in the camera window to quit. If the default camera does not
open, specify another device index with `python facenet_webcam.py --camera 1`.
Lower the confidence threshold in a difficult lighting setup with, for example,
`python facenet_webcam.py --threshold 0.75`.