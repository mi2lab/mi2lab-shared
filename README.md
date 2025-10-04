# Simple-Passthrough-Detection

README — Quest Pro Passthrough + Object-Detection Starter Project  
=================================================================

This repo contains everything you need to:

1. Grab live passthrough frames on a Meta Quest Pro  
2. Send those frames to a Python object-detection server  
3. Receive the annotated result (red dot at gaze, masks, etc.) and display it in-headset

--------------------------------------------------
1. Quick-Start (TL;DR)
--------------------------------------------------
1. Install requirements (Unity 2022.3.42f1 LTS, requirements should exist through clone of this repo).  
2. Clone / open the Unity project.  
3. Put your Quest Pro in developer mode and enable USB debugging.  
4. Open `Assets/Scenes/Passthrough Demo.unity`, press Build & Run.  
5. On the PC, start the Python server  →  `python .\server\detect.py`.  
6. *With cable plugged in and app launched** run  
   `adb reverse tcp:5000 tcp:5000` in terminal *(re-run every time you plug the cable or reboot)*.  This is how I find the adb exe:
   ```
     & "C:\Program Files\Unity\Hub\Editor\2021.3.11f1\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe" reverse tcp:5000 tcp:5000
   ```
   OR set the server’s LAN IP in the Unity Inspector (see §5).  
7. Look through the headset – you should see passthrough plus red-dot eye tracking.
8. If you want to display the segmented mask of the currently gazed-at object in the peripheral instead of the full passthrough, uncheck ```Passthrough Peripheral Show Manager``` from the Unity Editor and check ```Gaze Object Peripheral Show Manager```

--------------------------------------------------
2. /Assets/Scripts Folder & Code Map
--------------------------------------------------
• **PassthroughPeripheralShowManager.cs**  
  – Displays *raw* passthrough in a quad at the edge of your FOV.  
  – Subscribes to QuestScreenCaptureTextureManager’s `OnNewFrame`.

• **GazeObjectPeripheralShowManager.cs**  
  – Displays the *processed* frame returned by the server (object mask + gaze).  
  – Listens to `DataCommunicator.OnTextureReceived`.

• **QuestScreenCaptureTextureManager.cs**  
  – Java bridge that starts the Android Media-Projection API, grabs 640×640 RGBA frames, converts to RGB24, and raises `OnNewFrame (byte[])`.

• **DataCommunicator.cs**  
  – Throttles outgoing frames (default ≤2 fps), POSTs them to the server, raises `OnTextureReceived(Texture2D)` on success.

• **/AndroidPlugin/** (AAR + Java)  
  – Tiny helper class that actually calls `startScreenCaptureWithPermission(...)` and exposes a direct `ByteBuffer`.

--------------------------------------------------
3. Unity Setup
--------------------------------------------------
• Hopefully, should come set up with cloned repo

--------------------------------------------------
4. Quest Pro Setup
--------------------------------------------------
1. toggle *Developer Mode* ON.  
2. Headset → Settings → System → Developer → USB Debugging = ON.  
3. First connection will ask to “Allow USB Debugging?” – tick *Always allow*.
4. Enable eye tracking, calibrate
5. Do not open quest link, the passthrough workaround requires building the app through ADB (android)

--------------------------------------------------
5. Connecting Unity ⇄ Python
--------------------------------------------------
Two options:

A) **USB cable, no IP config (preferred while coding)**  
   ```
   adb reverse tcp:5000 tcp:5000          # map Quest→PC port 5000
   ```
   • Run this **after** the headset is plugged in *and* every time it reboots / cable reconnects.  
   • Leave `DataCommunicator.serverUrl` as the default `http://127.0.0.1:5000/objectDetection`.

B) **Wi-Fi / LAN (no cable needed at runtime)**  
   1. Python flask server spits out IP when it is first run, copy and paste that into the serverUrl field of the DataCommunicator
   2. OR Get your PC’s IP:  
      • Windows: `ipconfig` → IPv4 Address (e.g., 192.168.0.42)  
      • macOS/Linux: `ifconfig` or `ip addr`  
   3. In Unity, select `DataCommunicator` in the scene and set  
      `Server Url = http://<PC_IP>:5000/objectDetection`  
   4. Make sure both PC and Quest are on the same Wi-Fi and port 5000 is allowed through the firewall.

--------------------------------------------------
6. Python Server (Object Detection)
--------------------------------------------------
server/  
└── detect.py  
   *Uses Flask + ultralytics YOLOv8 (but swap in any model you like).*

Prereqs:

You will need to pip install the requirements for
```
import io
import cv2
import time
import numpy as np
from PIL import Image
from flask import Flask, request, send_file, jsonify
from ultralytics import YOLO
from PIL import Image
```

Run:
```
python .\server\detect.py        # default listens on 0.0.0.0:5000
```

• The server expects raw RGB24 bytes (640×640×3).  
• It returns a PNG with the segmentation overlay and a red dot at the gaze pixel; Unity displays it as-is.
• yolo11n-seg.pt is used for object segmentation, yolo11n.pt will perform object detection but the masking bits of code needed for segmentation will need to be removed
• Only the segmented image is sent back to the headset, you can send back more info such as detected object labels if you prefer    