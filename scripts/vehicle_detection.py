#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""车载交通标志实时检测与语音提醒系统"""

import argparse, cv2, numpy as np, subprocess, time, os, sys
from pathlib import Path
from threading import Thread
from ultralytics import YOLO

SIGN_DATA = [
    (0, '限速20公里', 'speed', 3),
    (1, '限速30公里', 'speed', 3),
    (2, '限速50公里', 'speed', 3),
    (3, '限速60公里', 'speed', 3),
    (4, '限速70公里', 'speed', 3),
    (5, '限速80公里', 'speed', 3),
    (6, '解除限速80', 'speed_end', 3),
    (7, '限速100公里', 'speed', 3),
    (8, '限速120公里', 'speed', 3),
    (9, '禁止超车', 'prohibition', 1),
    (10, '货车禁止超车', 'prohibition', 2),
    (11, '前方优先通行', 'warning', 4),
    (12, '优先道路', 'info', 4),
    (13, '减速让行', 'prohibition', 1),
    (14, '停车让行', 'prohibition', 1),
    (15, '禁止机动车', 'prohibition', 2),
    (16, '禁止货车', 'prohibition', 2),
    (17, '禁止驶入', 'prohibition', 1),
    (18, '注意危险', 'warning', 2),
    (19, '左急弯', 'warning', 2),
    (20, '右急弯', 'warning', 2),
    (21, '连续弯道', 'warning', 2),
    (22, '路面不平', 'warning', 3),
    (23, '路面湿滑', 'warning', 2),
    (24, '右侧变窄', 'warning', 3),
    (25, '前方施工', 'warning', 2),
    (26, '前方信号灯', 'warning', 3),
    (27, '注意行人', 'warning', 2),
    (28, '注意儿童', 'warning', 2),
    (29, '注意自行车', 'warning', 3),
    (30, '注意结冰', 'warning', 2),
    (31, '注意野生动物', 'warning', 3),
    (32, '解除所有限制', 'end', 3),
    (33, '前方右转', 'mandatory', 3),
    (34, '前方左转', 'mandatory', 3),
    (35, '直行', 'mandatory', 3),
    (36, '直行或右转', 'mandatory', 3),
    (37, '直行或左转', 'mandatory', 3),
    (38, '靠右行驶', 'mandatory', 3),
    (39, '靠左行驶', 'mandatory', 3),
    (40, '前方环岛', 'mandatory', 3),
    (41, '解除禁止超车', 'end', 3),
    (42, '货车解除禁止超车', 'end', 3),
]

SIGN_MAP = {s[0]: {"cn": s[1], "cat": s[2], "pri": s[3]} for s in SIGN_DATA}

CAT_COLORS = {
    "speed": (0,200,255), "prohibition": (0,0,255), "warning": (0,165,255),
    "mandatory": (255,200,0), "info": (200,200,0), "end": (0,255,0),
    "speed_end": (0,255,0)}

SPEAKER = os.path.join(os.path.dirname(__file__), "_speak.ps1")

def speak(text):
    if not os.path.exists(SPEAKER): return
    try:
        subprocess.Popen(["powershell", "-ExecutionPolicy", "Bypass", "-File",
            SPEAKER, "-text", text],
            creationflags=subprocess.CREATE_NO_WINDOW)
    except: pass

def find_model():
    rd = Path("runs/detect")
    if not rd.exists(): return None
    for d in sorted([d for d in rd.iterdir() if d.is_dir() and d.name.startswith("gtsrb_cbam")], reverse=True):
        p = d / "weights" / "best.pt"
        if p.exists(): return str(p)
    return None

def draw_frame(frame, dets, fps, speed_limit, alerts):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (w,95), (0,0,0), -1)
    frame = cv2.addWeighted(ov, 0.7, frame, 0.3, 0)
    if speed_limit:
        cv2.rectangle(frame, (15,20), (100,70), (255,255,255), 2)
        cv2.putText(frame, str(speed_limit)+" km/h", (22,58),
            cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,220,255), 3)
    yo = 25
    for a in alerts[-5:]:
        c = CAT_COLORS.get(a["cat"], (255,255,255))
        cv2.putText(frame, a["text"], (w-350, yo+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        yo += 27
    cv2.putText(frame, "FPS: %d  N: %d" % (int(fps), len(dets)),
        (w-200, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    for d in dets:
        x1,y1,x2,y2 = d["bbox"]
        info = d["info"]
        col = CAT_COLORS.get(info["cat"], (0,255,0))
        cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2)
        (tw,th),_ = cv2.getTextSize(info["cn"], cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+6, y1), col, -1)
        cv2.putText(frame, info["cn"], (x1+3, y1-5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    return frame

def main():
    p = argparse.ArgumentParser(description="Vehicle Sign Detection")
    p.add_argument("--source", default="0")
    p.add_argument("--model", default=None)
    p.add_argument("--conf", type=float, default=0.6)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--no-voice", action="store_true")
    p.add_argument("--cooldown", type=float, default=5.0)
    args = p.parse_args()

    mp = args.model or find_model()
    if not mp or not os.path.exists(mp):
        print("[ERROR] No trained model found. Train first: python train.py")
        sys.exit(1)
    model = YOLO(mp)
    print("[Model] Classes:", len(model.names))

    cap = cv2.VideoCapture(0 if args.source=="0" else args.source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cooldowns, alerts = {}, []
    speed_limit = None
    fc = 0
    fs, ft = 0.0, time.time()
    use_voice = not args.no_voice
    cd = args.cooldown

    if use_voice: speak("车载交通标志检测系统已启动")
    print("[Control] q=quit v=toggle voice")

    while True:
        ret, frame = cap.read()
        if not ret: break
        fc += 1; now = time.time()
        if fc % 30 == 0:
            fs = 30.0 / (now - ft); ft = now
        results = model(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
        dets = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cid = int(box.cls[0])
                info = SIGN_MAP.get(cid)
                if not info: continue
                dets.append({"bbox":(x1,y1,x2,y2),"conf":conf,"cls":cid,"info":info})
                cat = info["cat"]
                if cat == "speed" and use_voice:
                    v = info["cn"].replace("限速","").replace("公里","").strip()
                    try: speed_limit = int(v)
                    except: pass
                    if cid not in cooldowns or now-cooldowns[cid] > cd:
                        cooldowns[cid] = now
                        t = "限速" + v + "公里"
                        Thread(target=speak, args=(t,), daemon=True).start()
                        alerts.append({"text":t,"cat":"speed","time":now,"cls":cid})
                elif cat == "speed_end" and use_voice:
                    speed_limit = None
                    if cid not in cooldowns or now-cooldowns[cid] > cd:
                        cooldowns[cid] = now
                        Thread(target=speak, args=(info["cn"],), daemon=True).start()
                        alerts.append({"text":info["cn"],"cat":"end","time":now,"cls":cid})
                elif info["pri"] <= 2 and use_voice:
                    if cid not in cooldowns or now-cooldowns[cid] > cd:
                        cooldowns[cid] = now
                        Thread(target=speak, args=(info["cn"],), daemon=True).start()
                        alerts.append({"text":info["cn"],"cat":cat,"time":now,"cls":cid})
        alerts = [a for a in alerts if now - a["time"] < 8.0]
        frame = draw_frame(frame, dets, fs, speed_limit, alerts)
        cv2.imshow("Traffic Sign Detection - Vehicle System", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        elif k == ord("v"):
            use_voice = not use_voice
            speak("语音已开启" if use_voice else "语音已关闭")
    cap.release(); cv2.destroyAllWindows()
    print("[Done] Processed", fc, "frames")

if __name__ == "__main__":
    main()