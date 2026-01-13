Dependencies



opencv-contrib-python==4.8.0.76



numpy==1.26.4



PyYAML==6.0.3

Stryker 1588 AIM CCU connected to an advantech edge device via DVI capture card 

```bash
 v4l2-ctl --list-devices
```

 /dev/video0 is generally the only one connected to the edge device
 
```bash
 v4l2-ctl -d /dev/video0 -i 1 
```
 allows v4l2 to access capture card as a video source 
 
 ```bash
gst-launch-1.0 v4l2src device=/dev/video0 ! videoconvert ! ximagesink
```

allows us in base environment to see the scope output 

``` bash
python3
     /home/kaliber/Downloads/Scope-Calibration-ToolKit/
     Scope-Calibration-ToolKit/calibrateScope.py
     --device 0 --preview
```

starts the script collects 20 frames, shows the preview and so for 1/3 of a second it'll show the image. 
It saves the intrinsics as K.yaml 

```bash
source /home/kaliber/scope-env/bin/activate && python calibrateScope.py --preview --format UYVY --samples 300

```
this line allows for 300 frames so 5 seconds


it will look like this 

camera_matrix:
- - 906.1216900194278
  - 0.0
  - 1010.9090785727257
- - 0.0
  - 906.0939791686548
  - 501.55093131908075
- - 0.0
  - 0.0
  - 1.0
dist_coeff:
- - -0.2222722873788749
  - -0.46335045346651454
  - -0.004536605265888028
  - -0.020737419854244692
  - -0.8133519732048629
reprojection_error: 1.0649887190764429
