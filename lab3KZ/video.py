import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from algorithms import grow, mean_shift


def match_segments(previous, current, min_iou):
    valid = (previous >= 0) & (current >= 0)
    intersections, counts = np.unique(
        np.column_stack((previous[valid], current[valid])), axis=0, return_counts=True)
    previous_ids, previous_counts = np.unique(previous[previous >= 0], return_counts=True)
    current_ids, current_counts = np.unique(current[current >= 0], return_counts=True)
    old_areas = dict(zip(previous_ids, previous_counts))
    new_areas = dict(zip(current_ids, current_counts))
    scores = []
    for (track, segment), overlap in zip(intersections, counts):
        score = float(overlap/(old_areas[track] + new_areas[segment] - overlap))
        if score >= min_iou:
            scores.append((score, int(track), int(segment)))
    used = set()
    matches = {}
    for score, track, segment in sorted(scores, key=lambda item: (-item[0], item[1], item[2])):
        if track not in used and segment not in matches:
            used.add(track)
            matches[segment] = (track, score)
    return matches


def make_demo(path):
    writer = open_writer(path, 12, (144, 96))
    y, x = np.indices((96, 144))
    rng = np.random.default_rng(7)
    try:
        for i in range(36):
            frame = np.full((96, 144, 3), [45, 38, 32], dtype=np.uint8)
            frame[(x-24-i)**2+(y-26)**2 < 14**2] = [42, 145, 230]
            frame[(x >= 106-i) & (x < 132-i) & (y >= 58) & (y < 82)] = [200, 135, 45]
            if 12 <= i < 25:
                frame[(x-119)**2+(y-22)**2 < 9**2] = [45, 205, 75]
            noise = rng.integers(-3, 4, frame.shape)
            writer.write(np.clip(frame.astype(int)+noise, 0, 255).astype(np.uint8))
    finally:
        writer.release()


def open_writer(path, fps, size):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Не вдалося відкрити MP4 для запису: {path}")
    return writer


def track_video(source, output, max_size, min_area, min_iou, limit):
    if source.resolve() in {(output/"tracked.mp4").resolve(), (output/"tracks.csv").resolve()}:
        raise ValueError("Вибери окрему теку для результату відео.")
    capture = cv2.VideoCapture(str(source))
    writer = None
    previous = None
    palette = {}
    rng = np.random.default_rng(42)
    next_id, number = 0, 0
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Не вдалося відкрити відео: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Відео не містить доступних кадрів.")
        h, w = frame.shape[:2]
        scale = min(1, max_size/max(h, w))
        w, h = max(2, int(w*scale)//2*2), max(2, int(h*scale)//2*2)
        writer = open_writer(output/"tracked.mp4", fps, (2*w, h))
        with (output/"tracks.csv").open("w", newline="", encoding="utf-8") as log:
            rows = csv.writer(log)
            rows.writerow(["frame", "time_s", "track_id", "area_px", "center_x", "center_y",
                           "iou_to_previous", "new_track"])
            while ok and (limit is None or number < limit):
                frame = cv2.resize(frame, (w,h), interpolation=cv2.INTER_AREA)
                rgb = frame[..., ::-1]
                classes, _ = mean_shift(rgb, bins=8, bandwidth=35, merge=15)
                segments = grow(classes)
                areas = np.bincount(segments.ravel())
                active = np.flatnonzero(areas >= min_area)
                eligible = np.where(areas[segments] >= min_area, segments, -1)
                matches = {} if previous is None else match_segments(previous, eligible, min_iou)
                ids = np.full(areas.size, -1, dtype=np.int32)
                overlay = frame.copy()
                annotations = []
                for segment in active:
                    new = segment not in matches
                    if new:
                        track, score = next_id, None
                        next_id += 1
                        palette[track] = rng.integers(45, 256, 3, dtype=np.uint8)
                    else:
                        track, score = matches[segment]
                    ids[segment] = track
                    mask = segments == segment
                    y, x = np.nonzero(mask)
                    cy, cx = float(y.mean()), float(x.mean())
                    anchor = int(np.argmin((y-cy)**2 + (x-cx)**2))
                    annotations.append((int(x[anchor]), int(y[anchor]), track))
                    overlay[mask] = palette[track]
                    rows.writerow([number, f"{number/fps:.6f}", track, int(areas[segment]),
                                   f"{cx:.2f}", f"{cy:.2f}",
                                   "" if score is None else f"{score:.6f}", int(new)])
                tracked = cv2.addWeighted(frame, .35, overlay, .65, 0)
                for x, y, track in annotations:
                    position = (max(0, min(x-6, w-18)), max(10, min(y, h-2)))
                    cv2.putText(tracked, str(track), position, cv2.FONT_HERSHEY_SIMPLEX,
                                .42, (0,0,0), 3, cv2.LINE_AA)
                    cv2.putText(tracked, str(track), position, cv2.FONT_HERSHEY_SIMPLEX,
                                .42, (255,255,255), 1, cv2.LINE_AA)
                writer.write(np.concatenate((frame, tracked), axis=1))
                previous = ids[segments]
                palette = {int(track): palette[track] for track in ids[ids >= 0]}
                number += 1
                if limit is not None and number >= limit:
                    break
                ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return number, next_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output", default="video_results")
    parser.add_argument("--max-size", type=int, default=160)
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--min-iou", type=float, default=.2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if bool(args.video) == args.demo:
        parser.error("Вкажи шлях до відео або --demo.")
    if (args.max_size < 2 or args.min_area < 1 or not 0 < args.min_iou <= 1
            or (args.limit is not None and args.limit < 1)):
        parser.error("Перевір значення --max-size, --min-area, --min-iou та --limit.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    source = output/"demo_input.mp4" if args.demo else Path(args.video)
    if args.demo:
        make_demo(source)
    frames, tracks = track_video(source, output, args.max_size, args.min_area,
                                 args.min_iou, args.limit)
    print(f"{output.resolve()}: {frames} кадрів, {tracks} міток за весь запис")


if __name__ == "__main__":
    main()
