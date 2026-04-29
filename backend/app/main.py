from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .database import get_activity_report, get_emotion_report, init_db
from .models import AttendanceRequest, RegisterStudentRequest
from .services import check_attendance, recognize_group_photo, register_student

app = FastAPI(title="Class Attendance Secure CV System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/students/register")
def api_register_student(payload: RegisterStudentRequest) -> dict:
    try:
        return register_student(payload.student_id, payload.name, payload.image_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Register failed: {exc}") from exc


@app.post("/api/attendance/check")
def api_attendance(payload: AttendanceRequest):
    try:
        return check_attendance(payload.classroom_id, payload.image_base64)
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Attendance failed: {exc}") from exc


@app.post("/api/group-photo/recognize")
async def api_group_photo_recognize(
    activity_name: str = Form(default="default_activity"), file: UploadFile = File(...)
):
    try:
        raw = await file.read()
        return recognize_group_photo(activity_name, raw)
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Group recognition failed: {exc}") from exc


@app.get("/api/reports/activity")
def api_activity_report() -> dict:
    return {"items": get_activity_report()}


@app.get("/api/reports/emotion")
def api_emotion_report() -> dict:
    return {"items": get_emotion_report()}
