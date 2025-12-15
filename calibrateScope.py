#!/usr/bin/env python3
import cv2
import numpy as np
import yaml
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Charuco-based endoscope calibration")
    parser.add_argument("--gstreamer", type=str, help="GStreamer pipeline string")
    parser.add_argument("--video", type=str, help="Video file instead of device")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--rows", type=int, default=7, help="Charuco rows")
    parser.add_argument("--cols", type=int, default=9, help="Charuco columns")
    parser.add_argument("--square_size", type=float, default=15.0, help="Charuco square size mm")
    parser.add_argument("--marker_size", type=float, default=11.0, help="Marker size mm")
    parser.add_argument("--samples", type=int, default=20, help="Frames to collect")
    parser.add_argument("--preview", action="store_true", help="Show preview window")
    parser.add_argument("--output", type=str, default="K.yaml", help="Calibration output file")
    parser.add_argument("--format", type=str, default="YUYV", help="Capture format: YUYV or UYVY")
    return parser.parse_args()

def convert_capture_card_frame(frame, fmt):
    """
    Converts flat capture card frame to BGR image.
    Frame is expected as 1D or (1,N) array.
    """
    if frame.ndim == 2 and frame.shape[0] == 1:
        size = frame.size
        if size % 2 != 0:
            raise ValueError(f"[ERROR] Frame size not divisible by 2: {size}")
        total_pixels = size // 2
        # Assume width=1920 if divisible
        if total_pixels % 1920 == 0:
            height = total_pixels // 1920
            width = 1920
        elif total_pixels % 1280 == 0:
            height = total_pixels // 1280
            width = 1280
        else:
            raise ValueError(f"[ERROR] Cannot deduce width/height from frame size {size}")
        frame = frame.reshape((height, width, 2))
        if fmt.upper() == "YUYV":
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUY2)
        elif fmt.upper() == "UYVY":
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_UYVY)
        else:
            raise ValueError(f"[ERROR] Unknown format: {fmt}")
        return frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        return frame
    else:
        raise ValueError(f"[ERROR] Unknown frame shape: {frame.shape}")

def refine_corners(gray, corners):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    win_size = (5, 5)
    zero_zone = (-1, -1)
    return cv2.cornerSubPix(gray, corners, win_size, zero_zone, criteria)

def calculate_avg_corner_motion(prev, curr):
    if prev is None or curr is None or len(prev) != len(curr):
        return np.inf
    diff = np.linalg.norm(prev - curr, axis=2)
    return np.mean(diff)

def main():
    args = parse_args()
    if args.gstreamer:
        cap = cv2.VideoCapture(args.gstreamer, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open GStreamer pipeline")
            return
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video file {args.video}")
            return
    else:
        cap = cv2.VideoCapture(args.device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open device {args.device}")
            return

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    try:
        detector = cv2.aruco.ArucoDetector(aruco_dict)
    except AttributeError:
        detector = None  # Old API
    try:
        board = cv2.aruco.CharucoBoard(
            size=(args.cols, args.rows),
            squareLength=args.square_size,
            markerLength=args.marker_size,
            dictionary=aruco_dict
        )
    except AttributeError:
        board = cv2.aruco.CharucoBoard_create(
            squaresX=args.cols,
            squaresY=args.rows,
            squareLength=args.square_size,
            markerLength=args.marker_size,
            dictionary=aruco_dict
        )
    expected_corners = args.rows * args.cols
    all_corners, all_ids = [], []
    prev_charuco_corners = None

    print("[INFO] Auto-capture enabled. Press 'q' to quit early.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            if args.video:
                print("[INFO] End of video file.")
            else:
                print("[ERROR] Failed to read frame")
            break

        if not args.gstreamer:
            try:
                frame = convert_capture_card_frame(frame, args.format)
            except ValueError as e:
                print(e)
                continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if detector:
            corners, ids, _ = detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict)
        display = frame.copy()

        if ids is not None and len(ids) > 3:
            cv2.aruco.drawDetectedMarkers(display, corners, ids)
            retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                markerCorners=corners,
                markerIds=ids,
                image=gray,
                board=board
            )
            if retval > 0 and charuco_corners is not None and len(charuco_corners) > 4:
                refined = refine_corners(gray, charuco_corners)
                cv2.aruco.drawDetectedCornersCharuco(display, refined, charuco_ids)
                motion = calculate_avg_corner_motion(prev_charuco_corners, refined)
                prev_charuco_corners = refined.copy()

                if len(refined) >= 0.5 * expected_corners:
                    all_corners.append(refined)
                    all_ids.append(charuco_ids)
                    print(f"[INFO] Collected frame {len(all_corners)}/{args.samples}")
                    if len(all_corners) >= args.samples:
                        print("[INFO] Collected all required frames.")
                        break

        if args.preview:
            preview = cv2.resize(display, (960, 540))
            cv2.imshow("Charuco Calibration Preview", preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] User requested quit.")
                break

    cap.release()
    cv2.destroyAllWindows()

    if len(all_corners) < 5:
        print("[ERROR] Not enough valid frames for calibration.")
        return

    print("\n[INFO] Performing final calibration...")
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        charucoCorners=all_corners,
        charucoIds=all_ids,
        board=board,
        imageSize=(frame.shape[1], frame.shape[0]),
        cameraMatrix=None,
        distCoeffs=None
    )

    print(f"[FINAL] Reprojection Error: {ret:.4f}")
    calib = {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeff": dist_coeffs.tolist(),
        "reprojection_error": float(ret)
    }
    with open(args.output, "w") as f:
        yaml.dump(calib, f)
    print(f"[INFO] Calibration saved to {args.output}")

if __name__ == "__main__":
    main()
