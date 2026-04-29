const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const apiBaseInput = document.getElementById('apiBase');
let activeStream = null;
let capturedImageBase64 = null;

function apiBase() {
  return apiBaseInput.value.trim().replace(/\/$/, '');
}

function setText(id, obj) {
  document.getElementById(id).textContent =
    typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2);
}

async function toBase64FromVideo() {
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.9);
}

function stopCamera() {
  if (activeStream) {
    activeStream.getTracks().forEach((track) => track.stop());
    activeStream = null;
  }
  video.srcObject = null;
}

document.getElementById('btnOpenCam').addEventListener('click', async () => {
  try {
    stopCamera();
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    activeStream = stream;
    video.srcObject = stream;
    capturedImageBase64 = null;
    setText('attendanceText', '摄像头已开启，请拍照后再注册或考勤');
  } catch (err) {
    setText('attendanceText', `摄像头调用失败: ${err.message}`);
  }
});

document.getElementById('btnCapture').addEventListener('click', async () => {
  try {
    if (!activeStream) {
      throw new Error('请先开启摄像头');
    }
    capturedImageBase64 = await toBase64FromVideo();
    stopCamera();
    setText('attendanceText', '拍照成功，摄像头已自动关闭。注册/考勤将使用这张拍照图像。');
  } catch (err) {
    setText('attendanceText', `拍照失败: ${err.message}`);
  }
});

document.getElementById('btnHealth').addEventListener('click', async () => {
  try {
    const resp = await fetch(`${apiBase()}/api/health`);
    const body = await resp.json();
    setText('healthText', body.ok ? '服务正常' : '服务异常');
  } catch (err) {
    setText('healthText', `请求失败: ${err.message}`);
  }
});

document.getElementById('btnRegister').addEventListener('click', async () => {
  const studentId = document.getElementById('studentId').value.trim();
  const studentName = document.getElementById('studentName').value.trim();
  if (!studentId || !studentName) {
    setText('registerText', '请填写学号和姓名');
    return;
  }

  try {
    if (!capturedImageBase64) {
      throw new Error('请先点击“拍照”，注册只使用拍照后的冻结图像');
    }
    const image_base64 = capturedImageBase64;
    const resp = await fetch(`${apiBase()}/api/students/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ student_id: studentId, name: studentName, image_base64 })
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || '注册失败');
    setText('registerText', body);
  } catch (err) {
    setText('registerText', `注册失败: ${err.message}`);
  }
});

document.getElementById('btnAttendance').addEventListener('click', async () => {
  try {
    if (!capturedImageBase64) {
      throw new Error('请先点击“拍照”，考勤只使用拍照后的冻结图像');
    }
    const image_base64 = capturedImageBase64;
    const classroom_id = document.getElementById('classroomId').value.trim() || 'default';
    const resp = await fetch(`${apiBase()}/api/attendance/check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ classroom_id, image_base64 })
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || '考勤失败');
    setText('attendanceText', body);
  } catch (err) {
    setText('attendanceText', `考勤失败: ${err.message}`);
  }
});

document.getElementById('btnGroup').addEventListener('click', async () => {
  const file = document.getElementById('groupFile').files[0];
  if (!file) {
    setText('groupText', '请选择图片文件');
    return;
  }
  try {
    const form = new FormData();
    form.append('activity_name', document.getElementById('activityName').value || 'default_activity');
    form.append('file', file);

    const resp = await fetch(`${apiBase()}/api/group-photo/recognize`, {
      method: 'POST',
      body: form
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || '合照识别失败');
    setText('groupText', body);
  } catch (err) {
    setText('groupText', `合照识别失败: ${err.message}`);
  }
});

document.getElementById('btnActivityReport').addEventListener('click', async () => {
  try {
    const resp = await fetch(`${apiBase()}/api/reports/activity`);
    const body = await resp.json();
    setText('activityReportText', body);
  } catch (err) {
    setText('activityReportText', `获取失败: ${err.message}`);
  }
});

document.getElementById('btnEmotionReport').addEventListener('click', async () => {
  try {
    const resp = await fetch(`${apiBase()}/api/reports/emotion`);
    const body = await resp.json();
    setText('emotionReportText', body);
  } catch (err) {
    setText('emotionReportText', `获取失败: ${err.message}`);
  }
});
