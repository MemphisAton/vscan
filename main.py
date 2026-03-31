import argparse
import os
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from constants import (
    MODEL_PATH,
    OUTPUT_PATH,
    EVENTS_PATH,
    SUMMARY_PATH,
    MIN_APPROACH_SECONDS,
    GRACE_SECONDS,
    EMPTY_CONFIRM_SECONDS,
    FRAME_STEP,
    MAX_MINUTES, MAX_TABLES, MOTION_AREA_THRESHOLD, MOTION_HISTORY_SIZE,
)
from loggers import global_logger as logger

BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    track_id: int
    bbox: BBox
    confidence: float
    center: Tuple[int, int]


@dataclass
class Event:
    video_name: str
    frame_idx: int
    timestamp_sec: float
    event_type: str
    state: str
    table_idx: int  # номер стола


@dataclass
class TableZone:
    table_polygon: np.ndarray
    context_polygon: np.ndarray
    context_bbox: Tuple[int, int, int, int]  # кеш bbox для ускорения
    table_mask: np.ndarray
    motion_history: deque[bool]  # хранит историю движения
    per_track_frames_in_context: Dict[int, int]
    attached_tracks: Dict[int, int]
    last_seen_frame: Dict[int, int]
    last_no_attached_frame: Optional[int]
    current_state: str
    active_tracks: List[int]


class TableTracker:
    def __init__(self, tables: List[TableZone]):  # хранит все столы
        self.tables = tables

    def update(
            self,
            frame_idx: int,
            detections: List[Detection],
            motion_mask: np.ndarray,
            min_frames_for_attachment: int,
            grace_frames: int,
            empty_confirm_frames: int,
            events: List[Event],
            video_name: str,
            fps: float,
    ) -> None:  # обновляет состояние всех столов

        table_detections = assign_detections_to_tables(detections, self.tables)  # распределяет людей

        for idx, table in enumerate(self.tables):
            detections_for_table = table_detections[idx]

            motion_now = detect_motion_from_mask(
                motion_mask,
                table.table_mask,
            )

            table.motion_history.append(motion_now)
            motion_detected = table.motion_history.count(True) >= 2  # фильтр шума

            previous_state = table.current_state  # запоминает состояние

            table.current_state, approach_frame, table_empty_frame, table.active_tracks, table.last_no_attached_frame = resolve_table_state(
                frame_idx=frame_idx,
                detections=detections_for_table,
                motion_detected=motion_detected,
                per_track_frames_in_context=table.per_track_frames_in_context,
                attached_tracks=table.attached_tracks,
                last_seen_frame=table.last_seen_frame,
                current_state=table.current_state,
                min_frames_for_attachment=min_frames_for_attachment,
                grace_frames=grace_frames,
                empty_confirm_frames=empty_confirm_frames,
                last_no_attached_frame=table.last_no_attached_frame,
            )

            if approach_frame is not None:
                log_event(events, video_name, approach_frame, fps, "approach", "occupied", idx)

            if table_empty_frame is not None:
                log_event(events, video_name, table_empty_frame, fps, "table_empty", "empty", idx)

            if previous_state != table.current_state:
                logger.debug(
                    f"STATE | frame={frame_idx} table={idx} {previous_state}->{table.current_state}"
                )  # лог смены состояния

            if previous_state != "occupied" and table.current_state == "occupied":
                log_event(events, video_name, frame_idx, fps, "occupied", "occupied", idx)


# UTILS
def bbox_center(bbox: BBox) -> Tuple[int, int]:
    """Вычисляет центр bbox."""
    x1, y1, x2, y2 = bbox
    return (x1 + x2) // 2, (y1 + y2) // 2


def point_in_polygon(point: Tuple[int, int], polygon: np.ndarray) -> bool:  # проверяет попадание в полигон
    return cv2.pointPolygonTest(polygon, point, False) >= 0


# GEOMETRY
def select_table_roi(video_path: str) -> Tuple[np.ndarray, Tuple[int, int]]:  # выбор произвольного полигона

    points = []
    context_poly_cached = None  # кеш контекста
    points_changed = True  # флаг обновления

    def mouse_callback(event, x, y, flags, param):
        nonlocal points_changed, context_poly_cached

        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            points_changed = True  # помечает что надо пересчитать

        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
            points_changed = True  # помечает что надо пересчитать

    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Не удалось прочитать первый кадр")

    frame_h, frame_w = frame.shape[:2]

    clone = frame.copy()
    cv2.namedWindow("Select polygon")
    cv2.setMouseCallback("Select polygon", mouse_callback)

    print("ЛКМ - добавить точку | ПКМ - удалить последнюю | ENTER - завершить")

    while True:
        temp = clone.copy()

        if len(points) >= 3:
            poly = np.array(points, dtype=np.int32)

            # пересчет только при изменении точек
            if points_changed:
                context_poly_cached = expand_polygon(poly, 0.3, frame_w, frame_h)
                points_changed = False  # сбрасывает флаг

            # стол
            overlay = temp.copy()
            cv2.fillPoly(overlay, [poly], (0, 255, 0))
            temp = cv2.addWeighted(overlay, 0.3, temp, 0.7, 0)

            # контекст (используем кеш)
            if context_poly_cached is not None:
                overlay_ctx = temp.copy()
                cv2.fillPoly(overlay_ctx, [context_poly_cached], (255, 0, 0))
                temp = cv2.addWeighted(overlay_ctx, 0.15, temp, 0.85, 0)

        for p in points:
            cv2.circle(temp, p, 5, (0, 0, 255), -1)  # точки поверх всего

        cv2.imshow("Select polygon", temp)
        key = cv2.waitKey(1) & 0xFF

        if key == 13 and len(points) >= 3:  # минимум 3 точки для полигона
            break

    cv2.destroyAllWindows()

    polygon = np.array(points, dtype=np.int32)

    return polygon, (frame_w, frame_h)


def expand_polygon(polygon: np.ndarray, scale_from_longest_edge: float, frame_w: int, frame_h: int) -> np.ndarray:
    # 1. ищем самую длинную грань
    max_len = 0.0
    for i in range(len(polygon)):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % len(polygon)]
        edge_len = np.linalg.norm(p2 - p1)
        if edge_len > max_len:
            max_len = edge_len

    # 2. считаем offset от самой длинной стороны
    offset = int(max_len * scale_from_longest_edge)  # вычисляет пиксельный отступ

    # 3. расширяем через дилатацию
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (offset * 2 + 1, offset * 2 + 1),
    )

    dilated = cv2.dilate(mask, kernel)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return polygon

    return contours[0]  # возвращает увеличенный контур


def create_polygon_mask(shape: Tuple[int, int], polygon: np.ndarray) -> np.ndarray:  # создаёт маску полигона

    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


# DETECTION
def init_model(model_path: str) -> YOLO:
    """Загружает YOLO модель."""
    return YOLO(model_path)


def run_tracking(model: YOLO, frame: np.ndarray, device: str) -> list:
    """Запускает трекинг объектов на кадре."""
    return model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.25,
        iou=0.45,
        verbose=False,
        device=device,
    )


def extract_detections(results: list) -> List[Detection]:
    """Преобразует результаты YOLO в список Detection."""
    detections: List[Detection] = []

    # проверка результатов
    if not results:
        return detections

    result = results[0]
    boxes = getattr(result, "boxes", None)

    if boxes is None or boxes.id is None:
        return detections

    # извлечение данных
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()

    for bbox, track_id, conf in zip(xyxy, ids, confs):
        bbox_tuple: BBox = tuple(map(int, bbox))

        detections.append(
            Detection(
                track_id=int(track_id),
                bbox=bbox_tuple,
                confidence=float(conf),
                center=bbox_center(bbox_tuple),
            )
        )

    return detections


def update_detections(
        frame_idx: int,
        frame: np.ndarray,
        model: YOLO,
        device: str,
        frame_step: int,
        last_detections: List[Detection],
) -> List[Detection]:
    """Обновляет detections раз в N кадров."""

    # запуск YOLO
    if frame_idx % frame_step == 0:
        results = run_tracking(model, frame, device)
        return extract_detections(results)

    return last_detections


# MOTION
def compute_motion_mask(frame: np.ndarray, bg_subtractor) -> np.ndarray:
    """Вычисляет бинарную маску движения для кадра."""

    # предобработка
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # fg mask
    fg_mask = bg_subtractor.apply(gray)

    # бинаризация
    _, thresh = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)

    return thresh


def detect_motion_from_mask(motion_mask: np.ndarray, table_mask: np.ndarray,
                            motion_area_threshold: float = MOTION_AREA_THRESHOLD, ) -> bool:
    """Определяет наличие движения внутри стола."""

    # применяем маску стола
    masked = cv2.bitwise_and(motion_mask, motion_mask, mask=table_mask)

    # считаем долю движения
    motion_ratio = np.sum(masked > 0) / np.sum(table_mask > 0)

    return motion_ratio > motion_area_threshold


def update_motion_mask(frame: np.ndarray, bg_subtractor, ) -> np.ndarray:
    """Обновляет маску движения для кадра."""

    return compute_motion_mask(frame, bg_subtractor)


# DOMAIN LOGIC (ЯДРО)
def resolve_table_state(
        frame_idx: int,
        detections: List[Detection],
        motion_detected: bool,
        per_track_frames_in_context: Dict[int, int],
        attached_tracks: Dict[int, int],
        last_seen_frame: Dict[int, int],
        current_state: str,
        min_frames_for_attachment: int,
        grace_frames: int,
        empty_confirm_frames: int,
        last_no_attached_frame: Optional[int],
) -> Tuple[str, Optional[int], Optional[int], List[int], Optional[int]]:
    """Обновляет состояние стола на основе треков и движения."""

    visible_track_ids: set[int] = set()

    # обновление треков в контексте
    for detection in detections:
        track_id = detection.track_id

        visible_track_ids.add(track_id)
        per_track_frames_in_context[track_id] += 1
        last_seen_frame[track_id] = frame_idx

        if per_track_frames_in_context[track_id] >= min_frames_for_attachment:
            attached_tracks[track_id] = frame_idx

    active_attached_tracks: List[int] = []

    # очистка и актуализация attached_tracks
    for track_id in list(attached_tracks.keys()):
        last_seen = last_seen_frame.get(track_id)

        if last_seen is None:
            attached_tracks.pop(track_id, None)
            continue

        if track_id not in visible_track_ids:
            if frame_idx - last_seen > 3:
                attached_tracks.pop(track_id, None)
            continue

        if frame_idx - last_seen > grace_frames:
            attached_tracks.pop(track_id, None)
        else:
            active_attached_tracks.append(track_id)

    # определение состояния
    has_active = len(active_attached_tracks) > 0
    has_motion = motion_detected
    next_state = "occupied" if (has_active or has_motion) else "empty"

    approach_frame: Optional[int] = None
    table_empty_frame: Optional[int] = None

    # переход empty -> occupied
    if current_state == "empty" and next_state == "occupied":
        approach_frame = frame_idx

    # подтверждение empty
    if next_state == "empty":
        if last_no_attached_frame is None:
            last_no_attached_frame = frame_idx
        elif frame_idx - last_no_attached_frame >= empty_confirm_frames and current_state == "occupied":
            table_empty_frame = frame_idx
    else:
        last_no_attached_frame = None

    # финальное обновление состояния
    if table_empty_frame is not None:
        current_state = "empty"
    elif approach_frame is not None:
        current_state = "occupied"

    return current_state, approach_frame, table_empty_frame, active_attached_tracks, last_no_attached_frame


def assign_detections_to_tables(detections: List[Detection], tables: List[TableZone], ) -> List[List[Detection]]:
    """Распределяет detections по столам через bbox + polygon."""

    table_detections: List[List[Detection]] = [[] for _ in tables]

    # распределение детекций
    for det in detections:
        cx, cy = det.center

        for idx, table in enumerate(tables):
            x, y, w, h = table.context_bbox

            # быстрый bbox фильтр
            if not (x <= cx <= x + w and y <= cy <= y + h):
                continue

            # точная проверка
            if point_in_polygon(det.center, table.context_polygon):
                table_detections[idx].append(det)
                break

    return table_detections


# STORAGE / ANALYTICS
def log_event(
        events: List[Event],
        video_name: str,
        frame_idx: int,
        fps: float,
        event_type: str,
        state: str,
        table_idx: int,
) -> None:
    timestamp = frame_idx / fps

    logger.info(f"EVENT | t={timestamp:.2f}s table={table_idx} type={event_type} state={state}")  # событие

    events.append(
        Event(
            video_name=video_name,
            frame_idx=frame_idx,
            timestamp_sec=timestamp,
            event_type=event_type,
            state=state,
            table_idx=table_idx,
        )
    )


def save_events(events: List[Event], path: str) -> pd.DataFrame:
    df = pd.DataFrame([event.__dict__ for event in events])
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df  # сохранение событий в CSV


def compute_analytics(events_df: pd.DataFrame) -> Tuple[List[float], Optional[float]]:
    if events_df.empty:
        return [], None

    events_df = events_df.sort_values("timestamp_sec").reset_index(drop=True)

    delays: List[float] = []

    for table_idx in events_df["table_idx"].unique():
        table_events = events_df[events_df["table_idx"] == table_idx]

        last_empty_time = None

        for _, row in table_events.iterrows():
            if row["event_type"] == "table_empty":
                last_empty_time = row["timestamp_sec"]  # запоминает момент освобождения

            elif row["event_type"] == "approach" and last_empty_time is not None:
                delays.append(row["timestamp_sec"] - last_empty_time)  # считает задержку
                last_empty_time = None  # сбрасывает, чтобы не было дублей

    average_delay = float(np.mean(delays)) if delays else None
    return delays, average_delay  # считает задержку по каждому столу отдельно


def write_summary(
        summary_path: str,
        video_name: str,
        table_polygons: List[np.ndarray],
        context_polygons: List[np.ndarray],
        events_df: pd.DataFrame,
        delays: List[float],
        average_delay: Optional[float],
) -> None:  # запись отчёта с полигонами

    lines = [
        f"Video: {video_name}",
        f"Table polygons: {[p.tolist() for p in table_polygons]}",  # сохраняет все столы
        f"Context polygons: {[p.tolist() for p in context_polygons]}",  # сохраняет все контексты
        f"Total events: {len(events_df)}",
        f"Approach events: {int((events_df['event_type'] == 'approach').sum()) if not events_df.empty else 0}",
        f"Table empty events: {int((events_df['event_type'] == 'table_empty').sum()) if not events_df.empty else 0}",
        f"Delays after empty: {[round(x, 2) for x in delays]}",
        f"Average delay: {round(average_delay, 2) if average_delay is not None else 'N/A'} seconds",
    ]

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))  # запись текстового отчета


# SETUP
def setup_tables(video_path: str) -> Tuple[List[TableZone], int, int]:
    """Инициализирует столы и их контекстные зоны."""

    tables: List[TableZone] = []

    print("Выделите столы. После каждого - ENTER.")

    while True:
        polygon, (frame_w, frame_h) = select_table_roi(video_path)

        # геометрия
        context_polygon = expand_polygon(polygon, 0.3, frame_w, frame_h)
        context_bbox = cv2.boundingRect(context_polygon)
        table_mask = create_polygon_mask((frame_h, frame_w), polygon)

        # создание TableZone
        tables.append(
            TableZone(
                table_polygon=polygon,
                context_polygon=context_polygon,
                context_bbox=context_bbox,
                table_mask=table_mask,
                motion_history=deque(maxlen=MOTION_HISTORY_SIZE),
                per_track_frames_in_context=defaultdict(int),
                attached_tracks={},
                last_seen_frame={},
                last_no_attached_frame=None,
                current_state="empty",
                active_tracks=[],
            )
        )

        # лимит столов
        if len(tables) >= MAX_TABLES:
            break

        # пользовательский ввод
        answer = input("Добавить ещё стол? (y/n): ")
        if answer.lower() != "y":
            break

    if not tables:
        raise RuntimeError("Не выбрано ни одного стола")

    return tables, frame_w, frame_h


def init_writer(output_path: str, fps: float, frame_size: Tuple[int, int]) -> cv2.VideoWriter:
    """Создаёт VideoWriter для записи видео."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, fps, frame_size)


# RENDERING
def draw_detections(frame: np.ndarray, detections: List[Detection], active_tracks: List[int]) -> None:
    """Отрисовывает bbox и track_id."""
    for det in detections:
        color = (0, 255, 255) if det.track_id in active_tracks else (255, 255, 255)
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"id={det.track_id}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )


def collect_active_tracks(tables: List[TableZone], ) -> List[int]:
    """Собирает уникальные активные track_id."""

    return list({tid for table in tables for tid in table.active_tracks})


def render_frame(frame: np.ndarray, tables: List[TableZone], detections: List[Detection], ) -> None:
    """Отрисовывает detections и состояние столов."""

    active_tracks = collect_active_tracks(tables)

    # отрисовка людей
    draw_detections(frame, detections, active_tracks)

    # отрисовка столов
    for idx, table in enumerate(tables):
        color = (0, 0, 255) if table.current_state == "occupied" else (0, 255, 0)

        cv2.polylines(frame, [table.table_polygon], True, color, 3)
        cv2.polylines(frame, [table.context_polygon], True, (255, 0, 0), 2)

        cv2.putText(
            frame,
            f"Table {idx}: {table.current_state}",
            (20, 40 + idx * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )


# PIPELINE
def process_frame(
        frame_idx: int,
        frame: np.ndarray,
        model: YOLO,
        device: str,
        frame_step: int,
        last_detections: List[Detection],
        bg_subtractor,
        tracker: TableTracker,
        min_frames_for_attachment: int,
        grace_frames: int,
        empty_confirm_frames: int,
        events: List[Event],
        video_name: str,
        fps: float,
) -> List[Detection]:
    """Обрабатывает один кадр пайплайна."""

    # detections
    detections = update_detections(
        frame_idx,
        frame,
        model,
        device,
        frame_step,
        last_detections,
    )

    # движение
    motion_mask = update_motion_mask(frame, bg_subtractor)

    # обновление трекера
    tracker.update(
        frame_idx,
        detections,
        motion_mask,
        min_frames_for_attachment,
        grace_frames,
        empty_confirm_frames,
        events,
        video_name,
        fps,
    )

    # отрисовка
    render_frame(frame, tracker.tables, detections)

    return detections


def process_video(args: argparse.Namespace) -> None:
    """Основной цикл обработки видео."""

    # конфиг
    model_path = MODEL_PATH
    output_path = OUTPUT_PATH
    events_path = EVENTS_PATH
    summary_path = SUMMARY_PATH

    min_approach_seconds = MIN_APPROACH_SECONDS
    grace_seconds = GRACE_SECONDS
    empty_confirm_seconds = EMPTY_CONFIRM_SECONDS
    frame_step = FRAME_STEP
    max_minutes = MAX_MINUTES

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    logger.info(f"Старт обработки | device={device}")

    # инициализация
    tables, frame_w, frame_h = setup_tables(args.video)
    tracker = TableTracker(tables)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    max_frames = int(fps * 60 * max_minutes)

    writer = init_writer(output_path, fps, (frame_w, frame_h))
    model = init_model(model_path)

    # перевод в кадры
    min_frames_for_attachment = max(1, int(min_approach_seconds * fps / frame_step))
    grace_frames = max(1, int(grace_seconds * fps))
    empty_confirm_frames = max(1, int(empty_confirm_seconds * fps))

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25)

    events: List[Event] = []
    frame_idx = 0
    video_name = os.path.basename(args.video)
    last_detections: List[Detection] = []

    logger.info("Начинаем обработку")
    logger.info(
        f"CONFIG | fps={fps} frame_step={frame_step} "
        f"min_attach={min_frames_for_attachment} grace={grace_frames} empty_confirm={empty_confirm_frames}"
    )

    # основной цикл
    while True:
        if frame_idx >= max_frames:
            break

        ok, frame = cap.read()
        if not ok:
            break

        # обработка кадра
        last_detections = process_frame(
            frame_idx=frame_idx,
            frame=frame,
            model=model,
            device=device,
            frame_step=frame_step,
            last_detections=last_detections,
            bg_subtractor=bg_subtractor,
            tracker=tracker,
            min_frames_for_attachment=min_frames_for_attachment,
            grace_frames=grace_frames,
            empty_confirm_frames=empty_confirm_frames,
            events=events,
            video_name=video_name,
            fps=fps,
        )

        # запись
        writer.write(frame)

        # прогресс
        if frame_idx % int(fps * 10) == 0:
            logger.info(f"PROGRESS | t={frame_idx / fps:.1f}s")

        # отображение
        if args.show:
            display_frame = cv2.resize(frame, (1280, 720))
            cv2.imshow("Table occupancy", display_frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

        frame_idx += 1

    # завершение
    cap.release()
    writer.release()

    if args.show:
        cv2.destroyAllWindows()

    # аналитика
    events_df = save_events(events, events_path)
    delays, average_delay = compute_analytics(events_df)

    write_summary(
        summary_path,
        video_name,
        [t.table_polygon for t in tables],
        [t.context_polygon for t in tables],
        events_df,
        delays,
        average_delay,
    )

    logger.info("Готово")


# ENTRYPOINT
def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(description="Table occupancy prototype")

    # аргументы CLI
    parser.add_argument("--video", required=True, help="Путь к видео")
    parser.add_argument("--show", action="store_true", help="Показывать окно обработки")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_video(args)  # точка входа


if __name__ == "__main__":
    main()
