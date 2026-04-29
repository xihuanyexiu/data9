from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from .config import API_TIMEOUT_SECONDS
from .database import (
    fetch_students,
    insert_activity,
    insert_attendance,
    upsert_student,
)
from .face_engine import (
    analyze_emotion,
    crop_face_with_margin,
    decode_base64_image,
    decode_upload_image,
    detect_faces,
    face_embedding,
    liveness_check,
    match_student,
)
from .models import AttendanceResult, GroupRecognitionItem, GroupRecognitionResponse


def with_timeout(func, *args, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(func, *args, **kwargs)
        try:
            return future.result(timeout=API_TIMEOUT_SECONDS)
        except FuturesTimeoutError as exc:
            raise TimeoutError("Recognition timeout") from exc


def register_student(student_id: str, name: str, image_base64: str) -> dict:
    image = decode_base64_image(image_base64)
    faces = detect_faces(image)
    if len(faces) != 1:
        raise ValueError("Registration image must contain exactly one face")

    x, y, w, h = faces[0]
    face = crop_face_with_margin(image, x, y, w, h)
    embedding = face_embedding(face)
    upsert_student(student_id=student_id, name=name, embedding=embedding)

    return {"success": True, "student_id": student_id, "name": name}


def check_attendance(classroom_id: str, image_base64: str) -> AttendanceResult:
    image = with_timeout(decode_base64_image, image_base64)
    faces = with_timeout(detect_faces, image)

    if len(faces) == 0:
        time_value = insert_attendance(
            classroom_id=classroom_id,
            success=False,
            reason="No face detected",
            liveness_passed=False,
            emotion="unknown",
        )
        return AttendanceResult(
            success=False,
            reason="No face detected",
            liveness_passed=False,
            emotion="unknown",
            attendance_time=time_value,
        )

    x, y, w, h = faces[0]
    face = crop_face_with_margin(image, x, y, w, h)
    liveness_passed, liveness_message = with_timeout(liveness_check, face)
    emotion, emotion_confidence, emotion_source = with_timeout(analyze_emotion, face)

    if not liveness_passed:
        time_value = insert_attendance(
            classroom_id=classroom_id,
            success=False,
            reason=liveness_message,
            liveness_passed=False,
            emotion=emotion,
        )
        return AttendanceResult(
            success=False,
            reason=liveness_message,
            liveness_passed=False,
            emotion=emotion,
            emotion_confidence=emotion_confidence,
            emotion_source=emotion_source,
            attendance_time=time_value,
        )

    emb = with_timeout(face_embedding, face)
    students = fetch_students()
    
    from .face_engine import embedding_distance
    debug_scores = [(s["student_id"], float(embedding_distance(emb, s["embedding"]))) for s in students]
    
    matched = with_timeout(match_student, emb, students)

    if matched is None:
        time_value = insert_attendance(
            classroom_id=classroom_id,
            success=False,
            reason="No matched student",
            liveness_passed=True,
            emotion=emotion,
        )
        return AttendanceResult(
            success=False,
            reason="No matched student",
            liveness_passed=True,
            emotion=emotion,
            emotion_confidence=emotion_confidence,
            emotion_source=emotion_source,
            debug_scores=debug_scores,
            attendance_time=time_value,
        )

    time_value = insert_attendance(
        classroom_id=classroom_id,
        success=True,
        reason="Attendance success",
        student_id=matched.student_id,
        student_name=matched.student_name,
        score=matched.score,
        liveness_passed=True,
        emotion=emotion,
    )
    return AttendanceResult(
        success=True,
        reason="Attendance success",
        student_id=matched.student_id,
        student_name=matched.student_name,
        score=matched.score,
        liveness_passed=True,
        emotion=emotion,
        emotion_confidence=emotion_confidence,
        emotion_source=emotion_source,
        debug_scores=debug_scores,
        attendance_time=time_value,
    )


def recognize_group_photo(activity_name: str, raw: bytes) -> GroupRecognitionResponse:
    image = with_timeout(decode_upload_image, raw)
    faces = with_timeout(detect_faces, image)
    students = fetch_students()

    matched_items: list[GroupRecognitionItem] = []
    for x, y, w, h in faces:
        face = crop_face_with_margin(image, x, y, w, h)
        emb = with_timeout(face_embedding, face)
        matched = with_timeout(match_student, emb, students)
        if matched is None:
            continue
        emotion, emotion_confidence, emotion_source = with_timeout(analyze_emotion, face)
        insert_activity(activity_name, matched.student_id, matched.student_name)
        matched_items.append(
            GroupRecognitionItem(
                student_id=matched.student_id,
                student_name=matched.student_name,
                score=matched.score,
                emotion=emotion,
                emotion_confidence=emotion_confidence,
                emotion_source=emotion_source,
            )
        )

    return GroupRecognitionResponse(
        success=True,
        total_faces=len(faces),
        matched_count=len(matched_items),
        matched_students=matched_items,
    )
